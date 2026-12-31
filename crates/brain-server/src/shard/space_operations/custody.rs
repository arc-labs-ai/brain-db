//! Generation key custody for one namespace on this shard.
//!
//! A namespace has exactly one keystore writer per shard. [`CustodyCache`] is
//! the only place that opens it, at most once per namespace, and hands out
//! [`NamespaceCustody`] handles that share it. Every lock here is held only
//! inside a synchronous closure and no guard is returned, so no custody lock
//! can be held across an `.await`. Custody work runs on the blocking pool: a
//! write can persist the keystore and its replica while it holds the lock.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use brain_core::NamespaceId;
use brain_crypto::{
    FileReplica, GenerationBindingId, GenerationKeyNames, GenerationKeyReader, GenerationKeystore,
    KeyPersistenceError, KeyRing, KeystoreError, NameTagMacKey, ReplicaError,
};
use brain_metadata::entity::rotation::RotationTurns;
use brain_metadata::{GenerationKeyError, GenerationReadKeys};
use brain_ops::OpError;
use brain_planner::executor::context::StoreGate;
use brain_storage::{NamespacePaths, NamespaceUuid, SpaceIdentity};
use parking_lot::{Mutex, RwLock};

use super::unavailable;
use crate::shard::keys::{KeystoreKeySources, NamespaceGenerationCustody, NamespaceKeystoreError};

type Keystore = GenerationKeystore<Arc<FileReplica>>;

/// The one keystore writer for a namespace on this shard.
///
/// Once a write reports that custody publication is uncertain, the keystore
/// refuses every later write until it is reopened from its persisted file;
/// keys it already admitted stay readable.
pub struct SharedKeystore {
    keystore: RwLock<Keystore>,
    uncertain: OnceLock<String>,
}

impl GenerationKeyReader for SharedKeystore {
    fn payload_ring(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        subject: Option<&str>,
    ) -> Result<KeyRing, KeystoreError> {
        self.keystore
            .read()
            .payload_ring(ring, names, binding, subject)
    }

    fn root_generation(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
    ) -> Result<u32, KeystoreError> {
        self.keystore.read().root_generation(ring, names, binding)
    }

    fn name_tag_mac_key(
        &self,
        ring: &KeyRing,
        names: &GenerationKeyNames,
        binding: GenerationBindingId,
        generation: u32,
    ) -> Result<NameTagMacKey, KeystoreError> {
        self.keystore
            .read()
            .name_tag_mac_key(ring, names, binding, generation)
    }
}

/// A refused custody access.
#[derive(Debug, thiserror::Error)]
pub enum CustodyError {
    /// An earlier write left this namespace's custody uncertain; no write is
    /// admitted until custody is reopened.
    #[error("namespace key custody needs reconciliation: {0}")]
    Faulted(String),
    /// This write left custody uncertain and latched the fault.
    #[error("namespace key custody publication is uncertain: {0}")]
    Uncertain(GenerationKeyError),
    /// A destruction needed a replica that check_custody found lost; the namespace is quarantined.
    #[error(transparent)]
    Lost(NamespaceKeystoreError),
    /// The write was refused and custody is unchanged.
    #[error(transparent)]
    Key(GenerationKeyError),
}

/// Why a namespace's existing custody did not open.
#[derive(Debug, thiserror::Error)]
pub enum CustodyOpenError {
    /// This deployment holds no key material.
    #[error("generation custody is unavailable")]
    NoKeyMaterial,
    /// The namespace's keystore, or its destruction-log replica, refused to
    /// open. The cause names the path and the refusal.
    #[error(transparent)]
    Keystore(#[from] NamespaceKeystoreError),
}

impl From<CustodyOpenError> for OpError {
    fn from(error: CustodyOpenError) -> Self {
        match error {
            CustodyOpenError::Keystore(
                e @ NamespaceKeystoreError::ReplicaLost { namespace, .. },
            ) => OpError::NamespaceCustodyLost {
                namespace: namespace.to_string(),
                detail: e.to_string(),
            },
            error => unavailable(error),
        }
    }
}

/// A replica missing at the generation reopen is custody loss only when
/// `check_custody` says so; otherwise it is a transient replica error.
fn custody_lost_or(
    sources: &KeystoreKeySources,
    paths: &NamespacePaths,
    error: NamespaceKeystoreError,
) -> NamespaceKeystoreError {
    if matches!(
        error,
        NamespaceKeystoreError::Replica {
            source: ReplicaError::Missing { .. },
            ..
        }
    ) {
        if let Err(lost @ NamespaceKeystoreError::ReplicaLost { .. }) = sources.check_custody(paths)
        {
            return lost;
        }
    }
    error
}

struct LossProbe {
    sources: Arc<KeystoreKeySources>,
    gate: Option<Arc<dyn StoreGate>>,
    namespace: NamespaceId,
    paths: NamespacePaths,
}

impl LossProbe {
    fn confirm(&self) -> Option<NamespaceKeystoreError> {
        match self.sources.check_custody(&self.paths) {
            Err(lost @ NamespaceKeystoreError::ReplicaLost { .. }) => {
                enter_lost(self.gate.as_ref(), self.namespace, &self.paths, &lost);
                Some(lost)
            }
            _ => None,
        }
    }
}

fn enter_lost(
    gate: Option<&Arc<dyn StoreGate>>,
    namespace: NamespaceId,
    paths: &NamespacePaths,
    lost: &NamespaceKeystoreError,
) {
    if let Some(gate) = gate {
        gate.enter(namespace, paths.uuid(), &lost.to_string());
    }
}

/// A shared handle onto one namespace's keystore and deployment ring, and
/// the rotation turns of its spaces. Clones share all three.
#[derive(Clone)]
pub struct NamespaceCustody {
    namespace: NamespaceUuid,
    shared: Arc<SharedKeystore>,
    ring: Arc<KeyRing>,
    loss: Arc<LossProbe>,
    turns: RotationTurns,
}

impl NamespaceCustody {
    fn new(custody: NamespaceGenerationCustody, loss: Arc<LossProbe>) -> Self {
        let (namespace, keystore, ring) = custody.into_parts();
        Self {
            namespace,
            shared: Arc::new(SharedKeystore {
                keystore: RwLock::new(keystore),
                uncertain: OnceLock::new(),
            }),
            ring,
            loss,
            turns: RotationTurns::default(),
        }
    }

    #[must_use]
    pub fn namespace(&self) -> NamespaceUuid {
        self.namespace
    }

    /// The shard-local id of the namespace this custody keys.
    #[must_use]
    pub fn local_namespace(&self) -> NamespaceId {
        self.loss.namespace
    }

    /// The rotation turns of the namespace's spaces: one holder per space
    /// stages, applies or settles its rotation at a time.
    #[must_use]
    pub fn rotation_turns(&self) -> &RotationTurns {
        &self.turns
    }

    /// Read keys for one generation binding. Opening derives the name-tag key,
    /// which proves the generation root is live under `binding`; payload keys
    /// are read from this shared keystore on a cache miss and never minted.
    pub fn read_keys(
        &self,
        identity: SpaceIdentity,
        binding: GenerationBindingId,
        cache: NonZeroUsize,
    ) -> Result<GenerationReadKeys, GenerationKeyError> {
        let reader: Arc<dyn GenerationKeyReader + Send + Sync> = self.shared.clone();
        GenerationReadKeys::open(identity, binding, Arc::clone(&self.ring), reader, cache)
    }

    /// Why a key access refused: a replica failure that `check_custody`
    /// confirms as lost answers `Lost` and quarantines the namespace; any other
    /// refusal leaves custody unchanged.
    pub fn refusal(&self, error: GenerationKeyError) -> CustodyError {
        if replica_failed(&error) {
            if let Some(lost) = self.loss.confirm() {
                return CustodyError::Lost(lost);
            }
        }
        CustodyError::Key(error)
    }

    /// Mutating custody access for the duration of `f` only. An uncertain
    /// outcome latches so later writes answer [`CustodyError::Faulted`] without running.
    /// A failed replica append that `check_custody` confirms as lost answers
    /// `Lost`, quarantines the namespace and latches like an uncertain outcome.
    pub fn write<T>(
        &self,
        f: impl FnOnce(&mut Keystore, &KeyRing) -> Result<T, GenerationKeyError>,
    ) -> Result<T, CustodyError> {
        if let Some(fault) = self.faulted() {
            return Err(CustodyError::Faulted(fault.to_owned()));
        }
        let outcome = {
            let mut keystore = self.shared.keystore.write();
            if let Some(fault) = self.faulted() {
                return Err(CustodyError::Faulted(fault.to_owned()));
            }
            f(&mut keystore, &self.ring)
        };
        match outcome {
            Ok(value) => Ok(value),
            Err(error) if custody_uncertain(&error) => {
                // The first latched cause is kept; a racing writer's cause is
                // the same uncertainty about the same file.
                let _ = self.shared.uncertain.set(error.to_string());
                Err(CustodyError::Uncertain(error))
            }
            Err(error) if replica_failed(&error) => match self.loss.confirm() {
                Some(lost) => {
                    // The first latched cause is kept.
                    let _ = self.shared.uncertain.set(lost.to_string());
                    Err(CustodyError::Lost(lost))
                }
                None => Err(CustodyError::Key(error)),
            },
            Err(error) => Err(CustodyError::Key(error)),
        }
    }

    /// Confirm every custody replica is present before a change custody must
    /// record. A latched fault answers `Faulted`; a replica that
    /// `check_custody` finds lost answers `Lost`, quarantines the namespace
    /// and latches like a failed write.
    pub fn require_intact(&self) -> Result<(), CustodyError> {
        if let Some(fault) = self.faulted() {
            return Err(CustodyError::Faulted(fault.to_owned()));
        }
        match self.loss.confirm() {
            Some(lost) => {
                // The first latched cause is kept.
                let _ = self.shared.uncertain.set(lost.to_string());
                Err(CustodyError::Lost(lost))
            }
            None => Ok(()),
        }
    }

    /// The latched cause when custody publication is uncertain.
    #[must_use]
    pub fn faulted(&self) -> Option<&str> {
        self.shared.uncertain.get().map(String::as_str)
    }
}

/// Whether a key error leaves the persisted keystore in an unknown state.
fn custody_uncertain(error: &GenerationKeyError) -> bool {
    matches!(
        error,
        GenerationKeyError::Custody(
            KeystoreError::GenerationUnreconciled
                | KeystoreError::GenerationStateChanged
                | KeystoreError::Persistence(
                    KeyPersistenceError::PublishedUncertain(_)
                        | KeyPersistenceError::ReopenRequired
                ),
        ),
    )
}

fn replica_failed(error: &GenerationKeyError) -> bool {
    matches!(
        error,
        GenerationKeyError::Custody(KeystoreError::ReplicaUnavailable(_))
    )
}

/// The namespace custody this shard holds open, at most one per namespace.
pub struct CustodyCache {
    sources: Option<Arc<KeystoreKeySources>>,
    gate: Option<Arc<dyn StoreGate>>,
    cells: Mutex<HashMap<NamespaceUuid, Arc<CustodyCell>>>,
    opens: AtomicU64,
}

/// One namespace's slot. Its lock is held across that namespace's single
/// keystore open, so concurrent openers wait for one open.
#[derive(Default)]
struct CustodyCell {
    custody: Mutex<Option<NamespaceCustody>>,
}

impl CustodyCache {
    #[must_use]
    pub fn new(sources: Option<Arc<KeystoreKeySources>>) -> Self {
        Self {
            sources,
            gate: None,
            cells: Mutex::new(HashMap::new()),
            opens: AtomicU64::new(0),
        }
    }

    #[must_use]
    pub fn with_gate(mut self, gate: Arc<dyn StoreGate>) -> Self {
        self.gate = Some(gate);
        self
    }

    /// This deployment's key material, when it holds any.
    #[must_use]
    pub fn sources(&self) -> Option<&Arc<KeystoreKeySources>> {
        self.sources.as_ref()
    }

    /// The namespace's existing custody. Refused when the namespace has no
    /// persisted keystore. Blocking pool only.
    ///
    /// A custody loss confirmed at this reopen enters the namespace into the
    /// shard's quarantine gate, when the cache has one.
    pub fn existing(
        &self,
        namespace: NamespaceId,
        paths: &NamespacePaths,
    ) -> Result<NamespaceCustody, CustodyOpenError> {
        self.resolve(namespace, paths, |sources| {
            sources
                .open_generation_custody_existing(paths)
                .map_err(|error| {
                    let error = custody_lost_or(sources, paths, error);
                    if matches!(error, NamespaceKeystoreError::ReplicaLost { .. }) {
                        enter_lost(self.gate.as_ref(), namespace, paths, &error);
                    }
                    CustodyOpenError::Keystore(error)
                })
        })
    }

    /// SPACE_CREATE: the namespace's custody, initialized when the namespace
    /// has neither a keystore nor any placement. `has_placements` is asked
    /// only when the keystore file is absent; a namespace with placements and
    /// no keystore is refused by the existing-only open. Blocking pool only.
    pub fn open_or_initialize(
        &self,
        namespace: NamespaceId,
        paths: &NamespacePaths,
        has_placements: impl FnOnce() -> Result<bool, OpError>,
    ) -> Result<NamespaceCustody, OpError> {
        self.resolve(namespace, paths, |sources| {
            let custody_path = paths.spaces_keystore();
            let initialize = match std::fs::symlink_metadata(&custody_path) {
                Ok(_) => false,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => !has_placements()?,
                Err(error) => {
                    return Err(unavailable(format!(
                        "inspect generation custody at {}: {error}",
                        custody_path.display()
                    )))
                }
            };
            if initialize {
                sources
                    .initialize_generation_custody(paths)
                    .map_err(|e| OpError::from(CustodyOpenError::Keystore(e)))
            } else {
                sources
                    .open_generation_custody_existing(paths)
                    .map_err(|error| custody_lost_or(sources, paths, error))
                    .map_err(|e| OpError::from(CustodyOpenError::Keystore(e)))
            }
        })
    }

    /// Reopen the namespace's custody on its next access.
    pub fn forget(&self, namespace: NamespaceUuid) {
        let removed = self.cells.lock().remove(&namespace);
        drop(removed);
    }

    /// Drop every cell whose keystore no handle still references. A later
    /// open reads the persisted keystore, so nothing admitted is lost.
    pub fn release_idle(&self) {
        self.cells.lock().retain(|_, cell| {
            // A cell an opener still holds stays: that opener may be about to
            // store custody in it. Only an opener holding the cell locks it,
            // so an unheld cell's lock is free.
            if Arc::strong_count(cell) > 1 {
                return true;
            }
            cell.custody
                .lock()
                .as_ref()
                .is_some_and(|custody| Arc::strong_count(&custody.shared) > 1)
        });
    }

    /// Keystore opens this cache has performed.
    #[must_use]
    pub fn opens(&self) -> u64 {
        self.opens.load(Ordering::Relaxed)
    }

    fn resolve<E: From<CustodyOpenError>>(
        &self,
        namespace: NamespaceId,
        paths: &NamespacePaths,
        open: impl FnOnce(&KeystoreKeySources) -> Result<NamespaceGenerationCustody, E>,
    ) -> Result<NamespaceCustody, E> {
        let sources = self
            .sources
            .as_ref()
            .ok_or(CustodyOpenError::NoKeyMaterial)?;
        let cell = Arc::clone(self.cells.lock().entry(paths.uuid()).or_default());
        let mut slot = cell.custody.lock();
        if let Some(custody) = slot.as_ref() {
            return Ok(custody.clone());
        }
        let loss = Arc::new(LossProbe {
            sources: Arc::clone(sources),
            gate: self.gate.clone(),
            namespace,
            paths: paths.clone(),
        });
        let custody = NamespaceCustody::new(open(sources)?, loss);
        self.opens.fetch_add(1, Ordering::Relaxed);
        *slot = Some(custody.clone());
        Ok(custody)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use brain_core::{SpaceId, SubjectId};
    use brain_metadata::GenerationRootKeys;

    use super::*;

    const READ_CACHE: NonZeroUsize = NonZeroUsize::new(4).unwrap();

    const fn assert_send_sync<T: Send + Sync + ?Sized>() {}
    const _: () = assert_send_sync::<GenerationKeystore<Arc<FileReplica>>>();
    const _: () = assert_send_sync::<SharedKeystore>();
    const _: () = assert_send_sync::<NamespaceCustody>();
    const _: () = assert_send_sync::<CustodyCache>();

    struct Fixture {
        _root: tempfile::TempDir,
        cache: CustodyCache,
        paths: NamespacePaths,
        identity: SpaceIdentity,
    }

    impl Fixture {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let config = crate::config::KeystoreConfig {
                dir: Some(root.path().join("keys")),
                replica_dir: Some(root.path().join("replica")),
                signing_seed: None,
            };
            let sources = Arc::new(crate::shard::keys::open(&config, root.path(), None).unwrap());
            let shard_root = root.path().join("0");
            brain_storage::ensure_dirs(&shard_root).unwrap();
            let paths = NamespacePaths::at(&shard_root, NamespaceUuid::allocate());
            brain_storage::ensure_namespace_dirs_at(&paths).unwrap();
            let identity = SpaceIdentity::new(
                paths.uuid(),
                SpaceId::from([2; 16]),
                SpaceId::from([3; 16]).0,
            )
            .unwrap();
            Self {
                _root: root,
                cache: CustodyCache::new(Some(sources)),
                paths,
                identity,
            }
        }

        /// Initialized custody with a live generation root.
        fn minted(&self) -> (NamespaceCustody, GenerationBindingId) {
            let custody = self
                .cache
                .open_or_initialize(NamespaceId::from(1), &self.paths, || Ok(false))
                .unwrap();
            let binding = custody
                .write(|keystore, ring| {
                    GenerationRootKeys::new(self.identity, keystore, ring)?.mint_root()
                })
                .unwrap()
                .binding();
            (custody, binding)
        }
    }

    fn admit(
        custody: &NamespaceCustody,
        identity: SpaceIdentity,
        binding: GenerationBindingId,
        subject: Option<SubjectId>,
    ) -> Result<(), CustodyError> {
        custody
            .write(|keystore, ring| {
                GenerationRootKeys::new(identity, keystore, ring)?
                    .admit_payload_key(binding, subject)
            })
            .map(drop)
    }

    #[test]
    fn concurrent_openers_share_one_open() {
        let fixture = Fixture::new();
        let (custody, _) = fixture.minted();
        drop(custody);
        fixture.cache.release_idle();
        assert_eq!(fixture.cache.opens(), 1);

        let start = Barrier::new(8);
        let opened: Vec<NamespaceCustody> = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        fixture
                            .cache
                            .existing(NamespaceId::from(1), &fixture.paths)
                            .unwrap()
                    })
                })
                .collect();
            workers.into_iter().map(|w| w.join().unwrap()).collect()
        });

        assert_eq!(fixture.cache.opens(), 2);
        let first = &opened[0].shared;
        assert!(opened
            .iter()
            .all(|custody| Arc::ptr_eq(&custody.shared, first)));
        assert!(opened
            .iter()
            .all(|custody| custody.namespace() == fixture.paths.uuid()));
    }

    #[test]
    fn read_keys_reads_a_key_admitted_through_write() {
        let fixture = Fixture::new();
        let (custody, binding) = fixture.minted();
        let subject = Some(SubjectId::from_bytes([9; 16]));
        let keys = custody
            .read_keys(fixture.identity, binding, READ_CACHE)
            .unwrap();
        assert!(keys.payload_key(subject).is_err());

        admit(&custody, fixture.identity, binding, subject).unwrap();

        assert!(keys.payload_key(subject).is_ok());
        let reopened = custody
            .read_keys(fixture.identity, binding, READ_CACHE)
            .unwrap();
        assert!(reopened.payload_key(subject).is_ok());
    }

    #[test]
    fn uncertain_write_latches_and_refuses_later_writes() {
        let fixture = Fixture::new();
        let (custody, binding) = fixture.minted();
        admit(&custody, fixture.identity, binding, None).unwrap();
        let sibling = custody.clone();

        let uncertain = custody.write(|_, _| -> Result<(), _> {
            Err(GenerationKeyError::Custody(
                KeystoreError::GenerationStateChanged,
            ))
        });
        assert!(matches!(uncertain, Err(CustodyError::Uncertain(_))));
        assert!(sibling.faulted().is_some());

        let mut ran = false;
        let refused = sibling.write(|_, _| {
            ran = true;
            Ok(())
        });
        assert!(matches!(refused, Err(CustodyError::Faulted(_))));
        assert!(!ran);
        assert!(matches!(
            admit(&sibling, fixture.identity, binding, None),
            Err(CustodyError::Faulted(_))
        ));
        let keys = sibling
            .read_keys(fixture.identity, binding, READ_CACHE)
            .unwrap();
        assert!(keys.payload_key(None).is_ok());
    }

    #[test]
    fn refused_write_does_not_latch() {
        let fixture = Fixture::new();
        let (custody, _) = fixture.minted();
        let refused =
            custody.write(|_, _| -> Result<(), _> { Err(GenerationKeyError::ScopeMismatch) });
        assert!(matches!(refused, Err(CustodyError::Key(_))));
        assert!(custody.faulted().is_none());
        assert!(custody.write(|_, _| Ok(())).is_ok());
    }

    #[test]
    fn forget_reopens_namespace_custody_while_a_handle_is_held() {
        let fixture = Fixture::new();
        let (custody, _) = fixture.minted();
        assert_eq!(fixture.cache.opens(), 1);

        fixture.cache.forget(fixture.paths.uuid());
        let _reopened = fixture
            .cache
            .existing(NamespaceId::from(1), &fixture.paths)
            .unwrap();

        assert_eq!(fixture.cache.opens(), 2);
        drop(custody);
    }

    #[test]
    fn release_idle_drops_only_unreferenced_cells() {
        let fixture = Fixture::new();
        let (custody, binding) = fixture.minted();
        let keys = custody
            .read_keys(fixture.identity, binding, READ_CACHE)
            .unwrap();
        drop(custody);

        fixture.cache.release_idle();
        let held = fixture
            .cache
            .existing(NamespaceId::from(1), &fixture.paths)
            .unwrap();
        assert_eq!(fixture.cache.opens(), 1, "read keys keep the cell");

        drop(held);
        fixture.cache.release_idle();
        assert_eq!(
            fixture.cache.cells.lock().len(),
            1,
            "read keys keep the cell"
        );

        drop(keys);
        fixture.cache.release_idle();
        assert!(fixture.cache.cells.lock().is_empty());

        let reopened = fixture
            .cache
            .existing(NamespaceId::from(1), &fixture.paths)
            .unwrap();
        assert_eq!(fixture.cache.opens(), 2);
        assert!(reopened
            .read_keys(fixture.identity, binding, READ_CACHE)
            .is_ok());
    }
}
