//! The erase of one retired space generation, shared by the live delete and
//! by WAL replay of its `SpaceRetire` record.
//!
//! A retirement names one exact generation G and runs five steps in a fixed
//! order: destroy G's root key (D), remove G's repair intent (A), remove G's
//! placement row and its space's pending-work hints (B), remove G's files (E),
//! then collect the dead key slots beneath G's destroyed root (F). The key is
//! destroyed before anything else, so a crash at any later point leaves
//! nothing of G readable, in this store or in any backup of it. Every step is
//! idempotent and touches nothing but G, so a rerun after a crash at any step
//! converges on the same end state, and a sibling space or a later generation
//! of the same space is never touched.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::NamespaceId;
use brain_crypto::{LogError, SpaceStorageReleased};
use brain_metadata::{
    finish_space_retirement, GenerationKeyError, GenerationKeyScope, GenerationReadKeys,
    MetadataDbError, PlacementRemoval, SpaceRepairJournal, SpaceRepairJournalError,
    SpaceRetirementError,
};
use brain_ops::OpError;
use brain_planner::executor::context::NamespaceStores;
use brain_storage::wal::payload::SpaceRetirePayload;
use brain_storage::wal::Lsn;
use brain_storage::{
    remove_retired_generation, SpaceGenerationPaths, SpaceIdentity, SpaceLayoutError,
};
use tracing::{debug, info, warn};
use uuid::Uuid;

use super::space_operations::{CustodyCache, CustodyError, NamespaceCustody};
use crate::erasure_access::DestructionSigner as _;

/// One step of a retirement. [`RetireStep::ORDER`] is the only order the
/// steps run in.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetireStep {
    /// Resolve the generation's namespace, control store, files and custody.
    Resolve,
    /// D: record the destruction of the generation's root key.
    DestroyRoot,
    LexicalClose,
    /// A: remove the generation's pending repair intent.
    RepairIntent,
    /// B: remove the generation's placement row and its space's work hints.
    Placement,
    /// E: remove the generation's final and staged directories.
    Files,
    /// F: drop the dead key slots beneath the destroyed root.
    CollectRoot,
}

impl RetireStep {
    pub const ORDER: [RetireStep; 5] = [
        RetireStep::DestroyRoot,
        RetireStep::RepairIntent,
        RetireStep::Placement,
        RetireStep::Files,
        RetireStep::CollectRoot,
    ];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            RetireStep::Resolve => "resolve",
            RetireStep::DestroyRoot => "destroy_root",
            RetireStep::LexicalClose => "lexical_close",
            RetireStep::RepairIntent => "repair_intent",
            RetireStep::Placement => "placement",
            RetireStep::Files => "files",
            RetireStep::CollectRoot => "collect_root",
        }
    }
}

impl std::fmt::Display for RetireStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a step refused. The generation stays as the earlier steps left it,
/// and a rerun resumes from there.
#[derive(Debug, thiserror::Error)]
pub enum RetireCause {
    #[error("namespace {0} is not in this shard's catalog")]
    UnknownNamespace(u32),
    #[error("the shard holds no generation custody")]
    NoCustody,
    #[error(transparent)]
    Unavailable(#[from] OpError),
    #[error("generation paths: {0}")]
    Layout(#[from] SpaceLayoutError),
    #[error("generation key names: {0}")]
    Names(#[from] GenerationKeyError),
    #[error("destruction log signer: {0}")]
    Signer(#[from] LogError),
    #[error(transparent)]
    Custody(#[from] CustodyError),
    #[error("namespace control store: {0}")]
    Store(#[from] MetadataDbError),
    #[error(transparent)]
    Repair(#[from] SpaceRepairJournalError),
    #[error(transparent)]
    Placement(#[from] SpaceRetirementError),
    #[error("lexical close: {0}")]
    LexicalClose(brain_ops::index::text_indexer::IndexerClosed),
    #[error("generation files: {0}")]
    Files(#[from] std::io::Error),
}

#[derive(Debug, thiserror::Error)]
#[error("space retirement step {step}: {cause}")]
pub struct RetireError {
    step: RetireStep,
    #[source]
    cause: Box<RetireCause>,
}

impl RetireError {
    fn at(step: RetireStep) -> impl FnOnce(RetireCause) -> Self {
        move |cause| Self {
            step,
            cause: Box::new(cause),
        }
    }

    /// The shard's repair journal could not be opened, so the generation
    /// could not be resolved.
    #[must_use]
    pub fn journal(error: SpaceRepairJournalError) -> Self {
        Self::at(RetireStep::Resolve)(RetireCause::Repair(error))
    }

    pub fn lexical_close(error: brain_ops::index::text_indexer::IndexerClosed) -> Self {
        Self::at(RetireStep::LexicalClose)(RetireCause::LexicalClose(error))
    }

    #[cfg(test)]
    #[must_use]
    pub fn step(&self) -> RetireStep {
        self.step
    }

    #[cfg(test)]
    #[must_use]
    pub fn cause(&self) -> &RetireCause {
        &self.cause
    }
}

/// What one retirement did. A rerun after completion reports no live root,
/// no files, no collected keys and nothing removed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetireReport {
    generation: Uuid,
    memories: Option<u64>,
    drain_ms: Option<u64>,
    root_was_live: bool,
    intent_removed: bool,
    placement_removed: bool,
    files: u64,
    bytes: u64,
    keys_collected: u64,
    retire_ms: u64,
}

impl RetireReport {
    fn new(generation: Uuid) -> Self {
        Self {
            generation,
            memories: None,
            drain_ms: None,
            root_was_live: false,
            intent_removed: false,
            placement_removed: false,
            files: 0,
            bytes: 0,
            keys_collected: 0,
            retire_ms: 0,
        }
    }

    /// The live delete's count of memory rows in the generation and the time
    /// its readers took to drain before the erase.
    #[must_use]
    pub fn drained(mut self, memories: u64, drain: Duration) -> Self {
        self.memories = Some(memories);
        self.drain_ms = Some(millis(drain));
        self
    }

    #[cfg(test)]
    #[must_use]
    pub fn generation(&self) -> Uuid {
        self.generation
    }
    #[cfg(test)]
    #[must_use]
    pub fn memories(&self) -> Option<u64> {
        self.memories
    }
    #[cfg(test)]
    #[must_use]
    pub fn root_was_live(&self) -> bool {
        self.root_was_live
    }
    #[cfg(test)]
    #[must_use]
    pub fn intent_removed(&self) -> bool {
        self.intent_removed
    }
    #[cfg(test)]
    #[must_use]
    pub fn placement_removed(&self) -> bool {
        self.placement_removed
    }
    #[cfg(test)]
    #[must_use]
    pub fn files(&self) -> u64 {
        self.files
    }
    #[cfg(test)]
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    #[cfg(test)]
    #[must_use]
    pub fn keys_collected(&self) -> u64 {
        self.keys_collected
    }

    /// The operator's erasure evidence: one INFO line per retired
    /// generation, inside the caller's slot span.
    pub fn log(&self) {
        info!(
            generation = %self.generation,
            memories = self.memories,
            drain_ms = self.drain_ms,
            root_was_live = self.root_was_live,
            intent_removed = self.intent_removed,
            placement_removed = self.placement_removed,
            files = self.files,
            bytes = self.bytes,
            keys_collected = self.keys_collected,
            retire_ms = self.retire_ms,
            "space retired"
        );
    }
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// The shard's stores, custody and repair journal a retirement erases from.
/// Blocking pool only: steps commit redb transactions, write the keystore and
/// its replica, and remove directories.
pub struct GenerationRetirement<'a> {
    stores: &'a NamespaceStores,
    custody: &'a CustodyCache,
    repairs: Option<&'a SpaceRepairJournal<'a>>,
}

/// One resolved generation: where its rows, files and keys live.
struct RetireTarget {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    at_unix_ms: u64,
    names: GenerationKeyScope,
    files: SpaceGenerationPaths,
    custody: NamespaceCustody,
}

impl<'a> GenerationRetirement<'a> {
    /// `repairs` is the shard's repair journal; `None` for a shard that keeps
    /// none, where no repair intent can exist.
    #[must_use]
    pub fn new(
        stores: &'a NamespaceStores,
        custody: &'a CustodyCache,
        repairs: Option<&'a SpaceRepairJournal<'a>>,
    ) -> Self {
        Self {
            stores,
            custody,
            repairs,
        }
    }

    /// Erase the generation `order` retires, at the WAL position `lsn` of its
    /// record. `keys`, the caller's handle on the generation's read keys, is
    /// released as soon as the root's destruction is recorded. On success the
    /// root's destruction record is replicated, the repair intent, placement
    /// row and hints are gone, and the generation's files are removed with
    /// their parents fsynced. A failed step logs one WARN and leaves the
    /// generation for a rerun.
    pub fn run(
        &self,
        order: &SpaceRetirePayload,
        lsn: Lsn,
        keys: Option<Arc<GenerationReadKeys>>,
    ) -> Result<RetireReport, RetireError> {
        let started = Instant::now();
        let outcome = self.erase(order, keys);
        match outcome {
            Ok(mut report) => {
                report.retire_ms = millis(started.elapsed());
                Ok(report)
            }
            Err(error) => {
                warn!(
                    wal_lsn = lsn.raw(),
                    step = error.step.as_str(),
                    generation = %order.identity().generation(),
                    error = %error.cause,
                    "space retirement step failed"
                );
                Err(error)
            }
        }
    }

    fn erase(
        &self,
        order: &SpaceRetirePayload,
        mut keys: Option<Arc<GenerationReadKeys>>,
    ) -> Result<RetireReport, RetireError> {
        let target = self
            .resolve(order)
            .map_err(RetireError::at(RetireStep::Resolve))?;
        let mut report = RetireReport::new(target.identity.generation());
        for step in RetireStep::ORDER {
            self.apply(&target, step, &mut report)
                .map_err(RetireError::at(step))?;
            if step == RetireStep::DestroyRoot {
                drop(keys.take());
            }
            #[cfg(feature = "wal-crash-test-hooks")]
            crash::stop_if_requested(self.stores, target.identity, step.as_str());
        }
        Ok(report)
    }

    fn resolve(&self, order: &SpaceRetirePayload) -> Result<RetireTarget, RetireCause> {
        let identity = order.identity();
        let namespace = order.local_namespace();
        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or(RetireCause::UnknownNamespace(namespace.raw()))?;
        let _control = self.stores.get(namespace).map_err(OpError::from)?;
        let files = SpaceGenerationPaths::new(catalog.shard_root(), &paths, identity)?;
        let custody = self
            .custody
            .existing(namespace, &paths)
            .map_err(OpError::from)?;
        Ok(RetireTarget {
            identity,
            namespace,
            at_unix_ms: order.at_unix_nanos() / 1_000_000,
            names: GenerationKeyScope::new(identity)?,
            files,
            custody,
        })
    }

    fn apply(
        &self,
        target: &RetireTarget,
        step: RetireStep,
        report: &mut RetireReport,
    ) -> Result<(), RetireCause> {
        match step {
            RetireStep::Resolve | RetireStep::LexicalClose => {}
            RetireStep::DestroyRoot => {
                let signer = self
                    .custody
                    .sources()
                    .ok_or(RetireCause::NoCustody)?
                    .signer()?;
                let purged = target.custody.write(|keystore, _ring| {
                    keystore
                        .destroy_root(&signer, target.names.names(), target.at_unix_ms)
                        .map_err(GenerationKeyError::Custody)
                })?;
                report.root_was_live = purged.space_key.key_was_live;
                debug!(
                    root_was_live = report.root_was_live,
                    keys_orphaned = purged.keys_orphaned,
                    "generation root destroyed"
                );
            }
            RetireStep::RepairIntent => {
                report.intent_removed = self.remove_repair_intent(target)?;
                debug!(
                    intent_removed = report.intent_removed,
                    "generation repair intent removed"
                );
            }
            RetireStep::Placement => {
                let control = self.stores.get(target.namespace)?;
                let removal = finish_space_retirement(control.db(), target.identity)?;
                report.placement_removed = matches!(removal, PlacementRemoval::Removed(_));
                debug!(
                    placement_removed = report.placement_removed,
                    "generation placement removed"
                );
            }
            RetireStep::Files => {
                // A backup copying the shard finishes before the files go.
                let control = self.stores.get(target.namespace)?;
                let _permit = control.checkpoint_durability().capture_fence().remove();
                let removed = remove_retired_generation(&target.files)?;
                report.files = removed.files();
                report.bytes = removed.bytes();
                debug!(
                    files = report.files,
                    bytes = report.bytes,
                    "generation files removed"
                );
            }
            RetireStep::CollectRoot => {
                let collected = target.custody.write(|keystore, _ring| {
                    keystore
                        .collect_retired_root(target.names.names(), &SpaceStorageReleased)
                        .map_err(GenerationKeyError::Custody)
                })?;
                report.keys_collected =
                    u64::try_from(collected.slots_collected).unwrap_or(u64::MAX);
                debug!(
                    keys_collected = report.keys_collected,
                    "generation root collected"
                );
            }
        }
        Ok(())
    }

    /// Remove the pending repair intent of exactly this generation. An intent
    /// for another generation of the same space stays.
    fn remove_repair_intent(&self, target: &RetireTarget) -> Result<bool, RetireCause> {
        let Some(journal) = self.repairs else {
            return Ok(false);
        };
        let Some(intent) = journal.pending_all()?.into_iter().find(|intent| {
            intent.target().namespace() == target.namespace
                && intent.target().identity() == target.identity
        }) else {
            return Ok(false);
        };
        journal.complete(intent)?;
        Ok(true)
    }
}

/// Crash-test markers for a space's retirement. A request file in the
/// namespace root names one point of the delete; the shard that reaches that
/// point consumes the request, records the point beside it and stops the
/// delete there forever, as if the process died at that point.
#[cfg(feature = "wal-crash-test-hooks")]
pub mod crash {
    use brain_planner::executor::context::NamespaceStores;
    use brain_storage::{NamespacePaths, SpaceIdentity};

    /// The point after the placement and the slot are marked `Retiring` and
    /// before the delete's record is appended.
    pub const MARKED: &str = "marked";
    /// The point after the delete's record is synced and before its erase.
    pub const SYNCED: &str = "synced";

    /// Stop here when the request file for `identity`'s space names `point`.
    pub fn stop_if_requested(stores: &NamespaceStores, identity: SpaceIdentity, point: &str) {
        let root = NamespacePaths::at(stores.catalog().shard_root(), identity.namespace())
            .root()
            .to_path_buf();
        let space = identity.space().0;
        let request = root.join(format!("retire-crash-{space}"));
        match std::fs::read_to_string(&request) {
            Ok(requested) if requested == point => {}
            Ok(_) => return,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("read retirement crash request: {error}"),
        }
        std::fs::remove_file(&request).expect("consume retirement crash request");
        std::fs::write(root.join(format!("retire-crashed-{space}")), point)
            .expect("record retirement crash point");
        loop {
            std::thread::park();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::hash::{Hash, Hasher};
    use std::num::{NonZeroU64, NonZeroUsize};
    use std::path::{Path, PathBuf};

    use brain_core::{RequestId, SpaceId};
    use brain_crypto::{GenerationBindingId, KeyId};
    use brain_metadata::{
        begin_space_retirement, work_pending_get, work_pending_mark, GenerationKeyState,
        GenerationRootKeys, MetadataDb, SpacePlacement, SpacePlacements, SpaceProvisionOutcome,
        SpacePublicationContinuation, SpaceRepairIntent, SpaceRepairTarget, SpaceWork,
        SpaceWorkHint, StagedSpaceRegistration,
    };
    use brain_storage::ShardPaths;

    use super::*;

    const CACHE: NonZeroUsize = NonZeroUsize::new(4 * 1024 * 1024).unwrap();
    const PENDING_LIMIT: NonZeroU64 = NonZeroU64::new(2).unwrap();
    const REPAIRS: NonZeroUsize = NonZeroUsize::new(4).unwrap();
    const SHARD: [u8; 16] = [0x5A; 16];
    const DELETE: [u8; 16] = [0xD1; 16];
    const AT_UNIX_NANOS: u64 = 1_700_000_000_123_456_789;

    /// One namespace with two published spaces: the retired target and its
    /// sibling. Each has a live root, files, work hints and a repair intent;
    /// the target's placement is `Retiring` under the delete request.
    struct Fixture {
        _root: tempfile::TempDir,
        shard_root: PathBuf,
        stores: NamespaceStores,
        custody: CustodyCache,
        namespace: NamespaceId,
        target: SpaceIdentity,
        sibling: SpaceIdentity,
    }

    impl Fixture {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let shard_root = root.path().join("0");
            brain_storage::ensure_dirs(&shard_root).unwrap();
            let config = crate::config::KeystoreConfig {
                dir: Some(root.path().join("keys")),
                replica_dir: Some(root.path().join("replica")),
                signing_seed: None,
            };
            let keys = Arc::new(crate::shard::keys::open(&config, root.path(), None).unwrap());
            let shared =
                Arc::new(MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap());
            let txn = shared.write_txn().unwrap();
            let namespace =
                brain_metadata::namespace::namespace_intern_or_get(&txn, "retire_fixture", 1)
                    .unwrap();
            txn.commit().unwrap();
            let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
            let paths = stores.catalog().lookup(namespace).unwrap();
            std::fs::create_dir_all(paths.root()).unwrap();
            let control = stores.get(namespace).unwrap();
            SpacePlacements::new(control.db(), paths.uuid(), PENDING_LIMIT)
                .unwrap()
                .initialize()
                .unwrap();
            let custody = CustodyCache::new(Some(keys));
            custody
                .open_or_initialize(namespace, &paths, || Ok(false))
                .unwrap();
            let target = publish(&stores, &custody, namespace, 1);
            let sibling = publish(&stores, &custody, namespace, 2);
            let fixture = Self {
                _root: root,
                shard_root,
                stores,
                custody,
                namespace,
                target,
                sibling,
            };
            for identity in [fixture.target, fixture.sibling] {
                fixture.prepare(identity);
            }
            begin_space_retirement(control.db(), fixture.target, namespace, DELETE).unwrap();
            fixture
        }

        /// Publish the generation after a retirement of space `number`.
        fn publish(&self, number: u8) -> SpaceIdentity {
            publish(&self.stores, &self.custody, self.namespace, number)
        }

        /// Give an active generation work hints, a repair intent and a
        /// payload key.
        fn prepare(&self, identity: SpaceIdentity) {
            self.mark_hints(identity.space());
            let placement = self.placement(identity).unwrap();
            let target = SpaceRepairTarget::from_active(self.namespace, placement).unwrap();
            self.journal().begin(target, Lsn(7)).unwrap();
            self.admit_payload_key(identity);
        }

        /// Admit the space payload key beneath the generation's root.
        fn admit_payload_key(&self, identity: SpaceIdentity) {
            let KeyState::Live { binding, .. } = self.key(identity) else {
                panic!("a published generation has a live root");
            };
            let paths = self.stores.catalog().lookup(self.namespace).unwrap();
            self.custody
                .existing(self.namespace, &paths)
                .unwrap()
                .write(|keystore, ring| {
                    GenerationRootKeys::new(identity, keystore, ring)?
                        .admit_payload_key(binding, None)
                })
                .unwrap();
        }

        fn journal(&self) -> SpaceRepairJournal<'_> {
            SpaceRepairJournal::new(
                self.stores.shared(),
                &ShardPaths::at(&self.shard_root),
                SHARD,
                REPAIRS,
            )
            .unwrap()
        }

        fn order(&self) -> SpaceRetirePayload {
            SpaceRetirePayload::new(
                self.target,
                self.namespace,
                RequestId(Uuid::from_bytes(DELETE)),
                [3; 32],
                AT_UNIX_NANOS,
            )
            .unwrap()
        }

        fn mark_hints(&self, space: SpaceId) {
            let control = self.stores.get(self.namespace).unwrap();
            let txn = control.write_txn().unwrap();
            for kind in SpaceWork::ALL {
                work_pending_mark(&txn, space, kind, 5).unwrap();
            }
            txn.commit().unwrap();
        }

        fn placement(&self, identity: SpaceIdentity) -> Option<SpacePlacement> {
            let control = self.stores.get(self.namespace).unwrap();
            SpacePlacements::new(control.db(), identity.namespace(), PENDING_LIMIT)
                .unwrap()
                .lookup(identity.space())
                .unwrap()
        }

        fn hints(&self, space: SpaceId) -> Option<SpaceWorkHint> {
            let control = self.stores.get(self.namespace).unwrap();
            work_pending_get(&control.read_txn().unwrap(), space).unwrap()
        }

        fn intent(&self, identity: SpaceIdentity) -> Option<SpaceRepairIntent> {
            self.journal()
                .pending_all()
                .unwrap()
                .into_iter()
                .find(|intent| intent.target().identity() == identity)
        }

        fn key(&self, identity: SpaceIdentity) -> KeyState {
            let paths = self.stores.catalog().lookup(self.namespace).unwrap();
            let state = self
                .custody
                .existing(self.namespace, &paths)
                .unwrap()
                .write(|keystore, ring| {
                    GenerationRootKeys::new(identity, keystore, ring)?.lookup_existing()
                })
                .unwrap();
            match state {
                GenerationKeyState::Live(snapshot) => KeyState::Live {
                    key: snapshot.key_id(),
                    binding: snapshot.binding(),
                    rotation: snapshot.rotation(),
                },
                GenerationKeyState::Absent => KeyState::Absent,
                GenerationKeyState::Destroyed(destruction) => KeyState::Destroyed {
                    sequence: destruction.sequence(),
                    at_unix_ms: destruction.recorded_at_unix_ms(),
                },
            }
        }

        fn generation_paths(&self, identity: SpaceIdentity) -> SpaceGenerationPaths {
            let paths = self.stores.catalog().lookup(self.namespace).unwrap();
            SpaceGenerationPaths::new(&self.shard_root, &paths, identity).unwrap()
        }

        /// Every file beneath the space's directory, with its bytes.
        fn files(&self, identity: SpaceIdentity) -> Vec<StoredFile> {
            let generation = self.generation_paths(identity);
            let space = generation.root().parent().unwrap().parent().unwrap();
            let mut files = Vec::new();
            collect(space, space, &mut files);
            files.sort();
            files
        }

        fn state(&self, identity: SpaceIdentity) -> SpaceState {
            SpaceState {
                placement: self.placement(identity),
                key: self.key(identity),
                hints: self.hints(identity.space()),
                intent: self.intent(identity),
                files: self.files(identity),
            }
        }

        fn retirement<'a>(
            &'a self,
            journal: &'a SpaceRepairJournal<'a>,
        ) -> GenerationRetirement<'a> {
            GenerationRetirement::new(&self.stores, &self.custody, Some(journal))
        }

        fn run(&self) -> RetireReport {
            let journal = self.journal();
            self.retirement(&journal)
                .run(&self.order(), Lsn(9), None)
                .unwrap()
        }

        /// The first `steps` steps of a retirement, as a crash after them
        /// leaves the generation.
        fn run_prefix(&self, steps: usize) {
            let journal = self.journal();
            let retirement = self.retirement(&journal);
            let target = retirement.resolve(&self.order()).unwrap();
            let mut report = RetireReport::new(self.target.generation());
            for step in &RetireStep::ORDER[..steps] {
                retirement.apply(&target, *step, &mut report).unwrap();
            }
        }

        /// The target generation is erased everywhere it lived.
        fn assert_retired(&self) {
            let state = self.state(self.target);
            assert_eq!(state.placement, None);
            assert_eq!(state.hints, None);
            assert_eq!(state.intent, None);
            assert!(state.files.is_empty(), "{:?}", state.files);
            assert!(matches!(
                state.key,
                KeyState::Destroyed { at_unix_ms, .. } if at_unix_ms == AT_UNIX_NANOS / 1_000_000
            ));
            let generation = self.generation_paths(self.target);
            assert!(!generation.root().exists());
            assert!(!generation.staged_root().exists());
        }
    }

    /// Publish a new generation of space `number`.
    fn publish(
        stores: &NamespaceStores,
        custody: &CustodyCache,
        namespace: NamespaceId,
        number: u8,
    ) -> SpaceIdentity {
        let paths = stores.catalog().lookup(namespace).unwrap();
        let control = stores.get(namespace).unwrap();
        custody
            .existing(namespace, &paths)
            .unwrap()
            .write(|keystore, ring| {
                let mut publish = SpacePublicationContinuation::new(
                    &control,
                    stores.catalog(),
                    namespace,
                    keystore,
                    ring,
                    CACHE,
                    PENDING_LIMIT,
                )
                .unwrap();
                let registration = StagedSpaceRegistration::new(
                    paths.uuid(),
                    SpaceId::from([number; 16]),
                    [number; 16],
                    10,
                    format!("space-{number}"),
                    None,
                )
                .unwrap();
                let SpaceProvisionOutcome::Published(receipt) =
                    publish.provision_first(registration).unwrap()
                else {
                    panic!("an unplaced space publishes a generation");
                };
                Ok(receipt.identity())
            })
            .unwrap()
    }

    fn collect(base: &Path, directory: &Path, files: &mut Vec<StoredFile>) {
        let Ok(entries) = std::fs::read_dir(directory) else {
            return;
        };
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect(base, &path, files);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                let mut digest = std::collections::hash_map::DefaultHasher::new();
                bytes.hash(&mut digest);
                files.push(StoredFile {
                    path: path.strip_prefix(base).unwrap().to_path_buf(),
                    len: bytes.len() as u64,
                    digest: digest.finish(),
                });
            }
        }
    }

    /// One file's path below its space directory, size and content digest.
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct StoredFile {
        path: PathBuf,
        len: u64,
        digest: u64,
    }

    #[derive(Debug, PartialEq, Eq)]
    enum KeyState {
        Live {
            key: KeyId,
            binding: GenerationBindingId,
            rotation: u32,
        },
        Absent,
        Destroyed {
            sequence: u64,
            at_unix_ms: u64,
        },
    }

    #[derive(Debug, PartialEq, Eq)]
    struct SpaceState {
        placement: Option<SpacePlacement>,
        key: KeyState,
        hints: Option<SpaceWorkHint>,
        intent: Option<SpaceRepairIntent>,
        files: Vec<StoredFile>,
    }

    #[test]
    fn a_run_erases_the_generation_and_leaves_its_sibling_unchanged() {
        let fixture = Fixture::new();
        let before = fixture.state(fixture.target);
        assert!(matches!(before.key, KeyState::Live { .. }));
        assert!(before.intent.is_some() && before.hints.is_some());
        assert!(!before.files.is_empty());
        let sibling = fixture.state(fixture.sibling);

        let report = fixture.run();

        fixture.assert_retired();
        assert_eq!(fixture.state(fixture.sibling), sibling);
        assert_eq!(report.generation(), fixture.target.generation());
        assert!(report.root_was_live());
        assert!(report.intent_removed());
        assert!(report.placement_removed());
        assert_eq!(report.files(), before.files.len() as u64);
        assert_eq!(
            report.bytes(),
            before.files.iter().map(|file| file.len).sum::<u64>()
        );
        assert!(report.keys_collected() >= 1);
        assert_eq!(report.memories(), None);
        report.drained(12, Duration::from_millis(3)).log();
    }

    #[test]
    fn a_rerun_after_any_completed_prefix_converges() {
        for steps in 0..=RetireStep::ORDER.len() {
            let fixture = Fixture::new();
            let sibling = fixture.state(fixture.sibling);
            fixture.run_prefix(steps);
            fixture.run();
            fixture.assert_retired();
            assert_eq!(fixture.state(fixture.sibling), sibling, "prefix {steps}");
        }
    }

    #[test]
    fn a_rerun_after_completion_changes_nothing() {
        let fixture = Fixture::new();
        fixture.run();
        let target = fixture.state(fixture.target);
        let sibling = fixture.state(fixture.sibling);

        let report = fixture.run();

        assert_eq!(fixture.state(fixture.target), target);
        assert_eq!(fixture.state(fixture.sibling), sibling);
        assert!(!report.root_was_live());
        assert!(!report.intent_removed());
        assert!(!report.placement_removed());
        assert_eq!((report.files(), report.bytes()), (0, 0));
        assert_eq!(report.keys_collected(), 0);
    }

    #[test]
    fn a_retirement_in_an_unknown_namespace_is_refused_before_any_step() {
        let fixture = Fixture::new();
        let sibling = fixture.state(fixture.sibling);
        let journal = fixture.journal();
        let order = SpaceRetirePayload::new(
            fixture.target,
            NamespaceId(fixture.namespace.raw() + 1),
            RequestId(Uuid::from_bytes(DELETE)),
            [3; 32],
            AT_UNIX_NANOS,
        )
        .unwrap();

        let error = fixture
            .retirement(&journal)
            .run(&order, Lsn(9), None)
            .unwrap_err();

        assert_eq!(error.step(), RetireStep::Resolve);
        assert!(matches!(error.cause(), RetireCause::UnknownNamespace(_)));
        assert!(matches!(fixture.key(fixture.target), KeyState::Live { .. }));
        assert_eq!(fixture.state(fixture.sibling), sibling);
    }

    #[test]
    fn a_rerun_leaves_a_later_generation_of_the_same_space_unchanged() {
        let fixture = Fixture::new();
        fixture.run();
        let later = fixture.publish(1);
        assert_eq!(later.space(), fixture.target.space());
        assert_ne!(later.generation(), fixture.target.generation());
        fixture.prepare(later);
        let before = fixture.state(later);
        assert!(matches!(before.key, KeyState::Live { .. }));
        assert!(before.placement.is_some() && before.intent.is_some());
        assert!(before.hints.is_some() && !before.files.is_empty());

        let report = fixture.run();

        assert_eq!(fixture.state(later), before);
        assert!(!report.intent_removed());
        assert!(!report.placement_removed());
        assert_eq!(report.files(), 0);
    }
}
