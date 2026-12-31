//! The handle bag passed to every `execute_*` function.
//!
//! Handles are cheap to clone (Arc-based). Each executor task gets its
//! own handles; no contention. Every field is shareable across tasks
//! (Send + Sync).
//!
//! Ships embedder + index + metadata (read side) + writer (write
//! side). An `arena: Arc<Arena>` field may be added later if a caller
//! needs raw arena access — current executors don't.

use parking_lot::{Condvar, Mutex};
use redb::ReadableTable;
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::future::Future;
use std::num::NonZeroUsize;
use std::ops::Bound;
use std::rc::Rc;
use std::sync::{Arc, Weak};
use std::time::Instant;

use brain_core::deadline::RequestDeadline;
use brain_core::{
    BackfillId, BackfillProgress, BackfillRequest, CacheConsumer, CacheGrant, EdgeKind,
    MemoryBudget, MemoryId, MemoryKind, NamespaceId, SessionId,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{SemanticRetriever, SharedHnsw, SpaceVectorSource};
use brain_metadata::db::{StoreAdmission, StoreLifecycle, StoreObserver};
use brain_metadata::{EntityKeySource, MetadataDb, MetadataDbError, SpaceKeys};

use super::writer::WriterHandle;

/// The key sources one namespace's rows are written under.
///
/// Resolved together because they are one key tree per space: the space key
/// a [`SpaceKeys`] mints is the key the [`EntityKeySource`] hands that space
/// its name-tag MAC from and wraps its subject data keys under. A store
/// holding one without the other could provision a space it cannot then write
/// an entity into.
pub struct NamespaceKeys {
    /// What each space's entity graph computes name tags with and seals
    /// mentions under.
    pub entity: Arc<dyn EntityKeySource>,
    /// What space provisioning mints from and a purge destroys first.
    pub space: Arc<dyn SpaceKeys + Send + Sync>,
}

/// Prints shape only. A `Debug` that rendered either source would put key
/// material in any log line that formats the pair.
impl std::fmt::Debug for NamespaceKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamespaceKeys").finish_non_exhaustive()
    }
}

/// Why a namespace's key sources could not be produced.
///
/// Opaque by design. The deployment key ring, the keystore replica and the
/// destruction-log signer all live above this crate, so their error types
/// cannot be named here, and a planner has nothing to do with a key failure
/// beyond refusing the write and saying why.
#[derive(Debug, thiserror::Error)]
#[error("no key sources for namespace {namespace}: {reason}")]
pub struct NamespaceKeyError {
    /// The tenant's globally unique name, which is how key material is
    /// addressed.
    pub namespace: String,
    pub reason: String,
    custody_lost: bool,
}

impl NamespaceKeyError {
    #[must_use]
    pub fn new(namespace: &str, reason: impl Into<String>) -> Self {
        Self {
            namespace: namespace.to_string(),
            reason: reason.into(),
            custody_lost: false,
        }
    }

    #[must_use]
    pub fn custody_lost(namespace: &str, reason: impl Into<String>) -> Self {
        Self {
            namespace: namespace.to_string(),
            reason: reason.into(),
            custody_lost: true,
        }
    }

    #[must_use]
    pub fn is_custody_lost(&self) -> bool {
        self.custody_lost
    }
}

/// Resolves a namespace to the key sources its store writes under.
///
/// Injected into [`NamespaceStores`] at construction, because the sources
/// cannot be built here: they need the deployment [`KeyRing`], a log verifier
/// and the destruction-log signer, none of which belong in a planner. The
/// implementor holds those; this crate holds only the point at which a store
/// asks for them.
///
/// **A namespace is addressed, never numbered, at this boundary.** The key
/// material behind it belongs to the deployment, while the interned
/// [`brain_core::NamespaceId`] is allocated by one shard's own registry and
/// starts again at `1` in every other shard, so two tenants routed to
/// different shards carry the same id. The namespace's storage address — the
/// uuid its directory is named by, allocated once in the shard's
/// `namespaces.catalog` — is unique across the deployment and does not move
/// when the tenant is renamed, so it is what key material hangs under.
///
/// One call per open of the namespace's store: [`NamespaceStores::get`] attaches
/// the result to the store it opens. The store is cached until it is released,
/// and [`NamespaceKeySources::release`] tells the source so.
///
/// Both sources answer per `(namespace, space)`: [`SpaceKeys`] and
/// [`EntityKeySource`] take the scope on every call, so one pair serves every
/// space of the namespace's store and no two spaces share key material.
///
/// [`KeyRing`]: https://docs.rs/brain-crypto
pub trait NamespaceKeySources: Send + Sync {
    /// The key sources for the namespace whose directory is `namespace`.
    ///
    /// A namespace's key material lives inside that directory, so this carries
    /// the whole address rather than a name: the implementor opens the
    /// keystore under it and keys its cache on the directory's uuid.
    ///
    /// # Errors
    /// [`NamespaceKeyError`] when the deployment holds no key material for this
    /// namespace, or when the keystore refuses. The store then opens with no
    /// sources attached, which refuses every write rather than operating blind.
    fn key_sources(
        &self,
        namespace: &brain_storage::NamespacePaths,
    ) -> Result<NamespaceKeys, NamespaceKeyError>;

    /// Drop any key material this source holds open for `namespace`; its next
    /// `key_sources` opens it again and re-decides custody. Called when the
    /// namespace's store is released. A source that caches nothing has nothing to drop.
    fn release(&self, _namespace: brain_storage::NamespaceUuid) {}
}

pub trait StoreGate: Send + Sync {
    /// The refusal for an operation on `namespace`, or `None` to admit it.
    /// Called on every resolution, so it is O(1) and takes no lock when nothing
    /// is quarantined.
    fn refusal(&self, namespace: brain_core::NamespaceId) -> Option<MetadataDbError>;

    /// `namespace`'s key custody was found lost when its store opened; refuse
    /// it from now on; the gate reports the entry once.
    fn enter(
        &self,
        namespace: brain_core::NamespaceId,
        address: brain_storage::NamespaceUuid,
        detail: &str,
    );
}

/// A prepared embedding for one exact query text.
#[derive(Clone)]
pub struct QueryCue {
    fingerprint: [u8; 16],
    vector: [f32; VECTOR_DIM],
}

impl QueryCue {
    /// Builds a cue from the embedding model's fingerprint and its vector; refuses a
    /// vector that is not exactly `VECTOR_DIM` finite components with `QueryCueInvalid`.
    pub fn new(fingerprint: [u8; 16], vector: Vec<f32>) -> Result<Self, super::error::ExecError> {
        let vector: [f32; VECTOR_DIM] =
            vector
                .try_into()
                .map_err(|_| super::error::ExecError::QueryCueInvalid {
                    reason: format!("expected {VECTOR_DIM} vector components"),
                })?;
        if vector.iter().any(|component| !component.is_finite()) {
            return Err(super::error::ExecError::QueryCueInvalid {
                reason: "vector contains a non-finite component".into(),
            });
        }
        Ok(Self {
            fingerprint,
            vector,
        })
    }

    /// The fingerprint of the model that produced the vector.
    #[must_use]
    pub fn fingerprint(&self) -> &[u8; 16] {
        &self.fingerprint
    }

    /// The prepared embedding vector.
    #[must_use]
    pub fn vector(&self) -> &[f32; VECTOR_DIM] {
        &self.vector
    }
}

/// Request-scoped prepared query embeddings keyed by their exact text.
#[derive(Clone, Default)]
pub struct QueryCues {
    cues: HashMap<String, QueryCue>,
}

impl QueryCues {
    /// An empty set of cues.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores the cue for its exact text, replacing any earlier cue for the same text;
    /// refuses empty text with `QueryCueInvalid`.
    pub fn insert(&mut self, text: String, cue: QueryCue) -> Result<(), super::error::ExecError> {
        if text.is_empty() {
            return Err(super::error::ExecError::QueryCueInvalid {
                reason: "empty text".into(),
            });
        }
        self.cues.insert(text, cue);
        Ok(())
    }

    /// The cue prepared for this exact text, or `None` when none was prepared.
    #[must_use]
    pub fn get(&self, text: &str) -> Option<&QueryCue> {
        self.cues.get(text)
    }

    /// The number of prepared cues.
    #[must_use]
    pub fn len(&self) -> usize {
        self.cues.len()
    }

    /// Whether no cue was prepared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cues.is_empty()
    }
}

#[cfg(test)]
mod query_cue_tests {
    use super::{QueryCue, VECTOR_DIM};
    use crate::executor::error::ExecError;

    #[test]
    fn query_cue_rejects_wrong_vector_length() {
        assert!(matches!(
            QueryCue::new([0; 16], vec![0.0]),
            Err(ExecError::QueryCueInvalid { .. })
        ));
    }

    #[test]
    fn query_cue_rejects_non_finite_components() {
        let mut vector = vec![0.0; VECTOR_DIM];
        vector[0] = f32::NAN;
        assert!(matches!(
            QueryCue::new([0; 16], vector),
            Err(ExecError::QueryCueInvalid { .. })
        ));
    }
}

/// A [`NamespaceKeySources`] that hands every namespace the in-process fixture
/// key sources.
///
/// **A test fixture, not a key source**, in the same sense as
/// [`brain_metadata::InMemoryEntityKeys`] and
/// [`brain_metadata::registry::keys::InMemorySpaceKeys`] that it is built from:
/// the material is held in process, so a destruction here is not a destruction
/// record and proves nothing. It exists because a keyless store refuses every
/// write, which is correct — and a test that needs a write to land therefore
/// has to supply something, rather than the resolver inventing a key when none
/// was attached.
///
/// Each namespace gets its own pair, and the entity half **mints a data key at
/// a subject's first seal**, which is what production's own key source does.
/// It previously admitted only
/// [`brain_metadata::tables::entity_mention::FIXTURE_SUBJECT`] and refused
/// every other subject — a claim that a mention sealed under any other subject
/// "is refused exactly as it would be in production", which was false: a real
/// deployment mints at the first seal. Once a memory's TEXT is a sealed payload
/// that refusal reached every write by a second credential, so the fixture now
/// models the minting instead of being stricter than the thing it stands in
/// for.
///
/// It is weaker than production in one stated respect: the pairs share
/// `fixture_entity_keys`' fixed tag key, so a tag computed in one namespace
/// equals the same name's tag in another. That is deliberate — a test that
/// computes an expected tag with `fixture_entity_keys` out of band has to get
/// the same answer — and it means this fixture proves nothing about
/// cross-namespace tag isolation.
#[derive(Debug, Default)]
pub struct FixtureKeySources;

impl NamespaceKeySources for FixtureKeySources {
    fn key_sources(
        &self,
        _namespace: &brain_storage::NamespacePaths,
    ) -> Result<NamespaceKeys, NamespaceKeyError> {
        Ok(NamespaceKeys {
            entity: Arc::new(brain_metadata::EveryScopeEntityKeys::new(Arc::new(
                brain_metadata::tables::entity_mention::MintingFixtureKeys::new(),
            ))),
            space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
        })
    }
}

/// Shared handle to the per-shard `MetadataDb`. Both reads and writes
/// flow through `&self` — redb's MVCC lets unbounded readers share
/// the handle without locking, and redb itself serialises writes per
/// database. The single-writer-per-shard invariant lives in the
/// shard's writer task discipline, not in a mutex; wrapping the DB
/// in `Arc<Mutex<...>>` previously serialised readers against
/// readers for no real safety win.
pub type SharedMetadataDb = Arc<MetadataDb>;

/// Resolves a namespace to the metadata store holding its rows.
///
/// **Every namespace resolves to its OWN database file**, under
/// `<root>/ns/<uuid>/` — the directory named by the address the shard's
/// `namespaces.catalog` allocated for it. The two accessors below are
/// therefore NOT interchangeable, and confusing them is the most common defect
/// this crate has produced: a row written through one is invisible through the
/// other, with no
/// error — the read simply finds nothing, or opens a table that store never
/// materialised. It has been found in six places across five crates, in
/// production code as often as in fixtures.
///
/// This doc previously said every namespace resolved to one shared database and
/// that "behaviour is identical", describing a split as a later phase. The split
/// has happened. That sentence is what made every one of those mix-ups look safe
/// to write, so it is recorded here rather than quietly deleted.
///
/// The seam exists because redb serialises writes *per database*: one store per
/// shard queued every tenant's writes behind every other tenant's.
///
/// Two accessors, and the difference is load-bearing:
///
/// - [`Self::get`] is for a **tenant's rows** — memories, entities, relations,
///   statements — and opens that namespace's own file. A worker sweeping
///   `sweep_targets()` visits these and NEVER the shared store.
/// - [`Self::shared`] is for **shard-level state that must never be split**:
///   the namespace name→id registry above all, since a store cannot be chosen
///   before the name is resolved, plus worker checkpoints and anything else a
///   boot must read before it knows which namespaces exist. Splitting the
///   registry would create a chicken-and-egg that the on-disk namespace
///   catalog (`spec/08_storage/00_purpose.md` §3a) exists to avoid.
///
/// Resolution is fallible, and deliberately so: a namespace whose database
/// cannot be opened yields an error, never another namespace's database.
/// Serving one tenant out of a different tenant's store is the single outcome
/// this type exists to make impossible, so there is no fallback path to audit.
#[derive(Clone)]
pub struct NamespaceStores {
    shared: SharedMetadataDb,
    registry: Arc<StoreRegistry>,
    partition: Arc<NamespaceStorePartition>,
    catalog: Arc<brain_storage::NamespaceCatalog>,
    /// What supplies each namespace's key sources, injected by whoever holds
    /// the deployment key material.
    ///
    /// `None` is the keyless state, and it **refuses** rather than defaulting:
    /// a store opened without sources computes no name tag, mints no space key
    /// and therefore admits no entity write. Nothing here invents a key for a
    /// store that was handed none — a name tag is only an index key for as long
    /// as every write in the space computes the same one.
    keys: Option<Arc<dyn NamespaceKeySources>>,
    gate: Option<Arc<dyn StoreGate>>,
    admitted: Option<brain_core::NamespaceId>,
}

/// Per-shard budget and limits for namespace metadata and aid caches.
pub struct NamespaceStorePartition {
    budget: MemoryBudget,
    metadata: NonZeroUsize,
    aids: NonZeroUsize,
    capacity: NonZeroUsize,
}

impl NamespaceStorePartition {
    #[must_use]
    pub fn new(budget: MemoryBudget, bounds: &brain_core::bounds::MachineBounds) -> Self {
        fn cache_size(bytes: u64) -> NonZeroUsize {
            let bytes = usize::try_from(bytes).expect("resolved cache size fits usize");
            NonZeroUsize::new(bytes).expect("resolved cache size is positive")
        }
        Self {
            budget,
            metadata: cache_size(bounds.namespace_metadata_cache_bytes_per_store),
            aids: cache_size(bounds.aids_cache_bytes_per_store),
            capacity: NonZeroUsize::new(bounds.open_namespace_stores_per_shard)
                .expect("resolved namespace store capacity is positive"),
        }
    }

    fn reserve(&self) -> Result<(CacheGrant, CacheGrant), StoreAdmission> {
        let metadata = self.budget.reserve(
            CacheConsumer::NamespaceMetadataPageCaches,
            self.metadata.get() as u64,
        )?;
        let aids = self
            .budget
            .reserve(CacheConsumer::AidsPageCaches, self.aids.get() as u64)?;
        Ok((metadata, aids))
    }
}

const MAX_VICTIM_PROBES: usize = 8;

#[derive(Default)]
struct StoreRegistry {
    state: Mutex<RegistryState>,
    /// Signalled whenever a slot leaves its opening or closing.
    released: Condvar,
    #[cfg(test)]
    before_open: Mutex<Option<Arc<std::sync::Barrier>>>,
}

#[derive(Default)]
struct RegistryState {
    slots: HashMap<NamespaceId, StoreSlot>,
    published: BTreeSet<NamespaceId>,
    idle: IdleOrder,
    /// Admissions waiting for a slot, in arrival order. Only the front one
    /// claims a free slot or evicts for one.
    slot_queue: VecDeque<u64>,
    next_ticket: u64,
    #[cfg(test)]
    victim_probes: usize,
    #[cfg(test)]
    closing_waiters: usize,
    #[cfg(test)]
    opening_waiters: usize,
    #[cfg(test)]
    slot_waiters: usize,
}

impl RegistryState {
    fn holds(&self, ticket: Option<&SlotTicket<'_>>) -> bool {
        match ticket {
            Some(ticket) => self.slot_queue.front() == Some(&ticket.id),
            None => self.slot_queue.is_empty(),
        }
    }

    fn any_slot(&self, test: impl Fn(&StoreSlot) -> bool) -> bool {
        self.slots.values().any(test)
    }
}

/// An admission's place in the slot queue. It leaves the queue, waking the
/// admissions behind it, when it is dropped or [`Self::leave`]s.
struct SlotTicket<'a> {
    registry: &'a StoreRegistry,
    id: u64,
}

impl<'a> SlotTicket<'a> {
    fn enqueue(registry: &'a StoreRegistry, state: &mut RegistryState) -> Self {
        let id = state.next_ticket;
        state.next_ticket += 1;
        state.slot_queue.push_back(id);
        Self { registry, id }
    }

    /// Leave the queue under the registry lock the caller already holds.
    fn leave(self, state: &mut RegistryState) {
        Self::dequeue(self.registry, state, self.id);
        std::mem::forget(self);
    }

    fn dequeue(registry: &StoreRegistry, state: &mut RegistryState, id: u64) {
        if let Some(position) = state.slot_queue.iter().position(|&queued| queued == id) {
            state.slot_queue.remove(position);
        }
        registry.released.notify_all();
    }
}

impl Drop for SlotTicket<'_> {
    fn drop(&mut self) {
        let mut state = self.registry.state.lock();
        Self::dequeue(self.registry, &mut state, self.id);
    }
}

/// The instant an admission stops waiting: its request's deadline, or the
/// service deadline from its first wait.
struct WaitBound {
    deadline: Option<RequestDeadline>,
}

impl WaitBound {
    fn until(&mut self) -> Instant {
        self.deadline
            .get_or_insert_with(|| RequestDeadline::from_service(Instant::now()))
            .expires_at()
    }
}

enum StoreSlot {
    Opening(Arc<OpeningStore>),
    Open(OpenNamespaceStore),
    Closing { remaining: u8 },
    CloseFailed { grants: Vec<CacheGrant> },
}

#[derive(Default)]
struct OpeningStore {
    outcome: Mutex<Option<Result<SharedMetadataDb, Arc<MetadataDbError>>>>,
    ready: Condvar,
}

impl OpeningStore {
    /// The open's outcome, or `None` when it has not ended by `until`.
    fn wait_until(&self, until: Instant) -> Option<Result<SharedMetadataDb, MetadataDbError>> {
        let mut outcome = self.outcome.lock();
        while outcome.is_none() {
            if self.ready.wait_until(&mut outcome, until).timed_out() && outcome.is_none() {
                return None;
            }
        }
        Some(match outcome.as_ref().expect("completed open") {
            Ok(store) => Ok(Arc::clone(store)),
            Err(error) => Err(shared_open_error(Arc::clone(error))),
        })
    }

    fn complete(&self, outcome: Result<SharedMetadataDb, Arc<MetadataDbError>>) {
        *self.outcome.lock() = Some(outcome);
        self.ready.notify_all();
    }
}

/// Whether an admission hands its caller the store it admitted.
#[derive(Clone, Copy)]
enum Handle {
    Held,
    Released,
}

impl Handle {
    fn of(self, store: &SharedMetadataDb) -> Option<SharedMetadataDb> {
        match self {
            Self::Held => Some(Arc::clone(store)),
            Self::Released => None,
        }
    }
}

fn shared_open_error(error: Arc<MetadataDbError>) -> MetadataDbError {
    match Arc::try_unwrap(error) {
        Ok(error) => error,
        Err(shared) => match shared.as_ref() {
            MetadataDbError::NamespaceAddress(
                brain_storage::NamespaceCatalogError::UnknownNamespace(id),
            ) => brain_storage::NamespaceCatalogError::UnknownNamespace(*id).into(),
            MetadataDbError::NamespaceAddress(_) => {
                brain_storage::NamespaceCatalogError::Io(std::io::Error::other(shared)).into()
            }
            MetadataDbError::KeyCustodyLost { namespace, detail } => {
                MetadataDbError::KeyCustodyLost {
                    namespace: namespace.clone(),
                    detail: detail.clone(),
                }
            }
            _ => {
                redb::DatabaseError::Storage(redb::StorageError::Io(std::io::Error::other(shared)))
                    .into()
            }
        },
    }
}

struct OpenNamespaceStore {
    store: SharedMetadataDb,
    paths: brain_storage::NamespacePaths,
    metadata: StoreLifecycle,
    aids: Option<StoreLifecycle>,
}

impl OpenNamespaceStore {
    fn is_active(&self) -> bool {
        self.metadata.is_active() || self.aids.as_ref().is_some_and(StoreLifecycle::is_active)
    }
}

#[derive(Default)]
struct IdleOrder {
    links: HashMap<NamespaceId, IdleLinks>,
    oldest: Option<NamespaceId>,
    newest: Option<NamespaceId>,
}

struct IdleLinks {
    previous: Option<NamespaceId>,
    next: Option<NamespaceId>,
}

impl IdleOrder {
    fn remove(&mut self, id: NamespaceId) {
        let Some(links) = self.links.remove(&id) else {
            return;
        };
        if let Some(previous) = links.previous {
            self.links
                .get_mut(&previous)
                .expect("previous idle slot")
                .next = links.next;
        } else {
            self.oldest = links.next;
        }
        if let Some(next) = links.next {
            self.links.get_mut(&next).expect("next idle slot").previous = links.previous;
        } else {
            self.newest = links.previous;
        }
    }

    fn touch(&mut self, id: NamespaceId) {
        self.remove(id);
        if let Some(newest) = self.newest {
            self.links.get_mut(&newest).expect("newest idle slot").next = Some(id);
        } else {
            self.oldest = Some(id);
        }
        self.links.insert(
            id,
            IdleLinks {
                previous: self.newest,
                next: None,
            },
        );
        self.newest = Some(id);
    }
}

impl RegistryState {
    fn open(&self, id: NamespaceId) -> Option<&OpenNamespaceStore> {
        match self.slots.get(&id) {
            Some(StoreSlot::Open(open)) => Some(open),
            _ => None,
        }
    }

    fn refresh_idle(&mut self, id: NamespaceId) {
        if self.open(id).is_some_and(|store| !store.is_active()) {
            self.idle.touch(id);
        } else {
            self.idle.remove(id);
        }
    }

    fn evict(&mut self) -> Option<OpenNamespaceStore> {
        for _ in 0..self.idle.links.len().min(MAX_VICTIM_PROBES) {
            let id = self.idle.oldest?;
            self.idle.remove(id);
            #[cfg(test)]
            {
                self.victim_probes += 1;
            }
            let opened = self.open(id).expect("idle slot is open");
            if Arc::strong_count(&opened.store) > 1 || opened.is_active() {
                self.refresh_idle(id);
                continue;
            }
            let remaining = 1 + u8::from(opened.aids.is_some());
            self.published.remove(&id);
            let Some(StoreSlot::Open(victim)) =
                self.slots.insert(id, StoreSlot::Closing { remaining })
            else {
                unreachable!("victim was open");
            };
            return Some(victim);
        }
        None
    }
}

struct NamespaceStoreObserver {
    registry: Weak<StoreRegistry>,
    id: NamespaceId,
}

impl StoreObserver for NamespaceStoreObserver {
    fn on_active(&self) {
        if let Some(registry) = self.registry.upgrade() {
            registry.state.lock().refresh_idle(self.id);
        }
    }

    fn on_quiet(&self) {
        self.on_active();
    }

    fn on_released(&self) {
        if let Some(registry) = self.registry.upgrade() {
            let mut state = registry.state.lock();
            if let Some(StoreSlot::Closing { remaining }) = state.slots.get_mut(&self.id) {
                *remaining -= 1;
                if *remaining == 0 {
                    state.slots.remove(&self.id);
                    registry.released.notify_all();
                }
            }
        }
    }

    fn on_close_failed(&self, grant: CacheGrant, cause: &'static str) {
        if let Some(registry) = self.registry.upgrade() {
            let mut state = registry.state.lock();
            if let Some(StoreSlot::CloseFailed { grants }) = state.slots.get_mut(&self.id) {
                grants.push(grant);
            } else {
                state.slots.insert(
                    self.id,
                    StoreSlot::CloseFailed {
                        grants: vec![grant],
                    },
                );
                registry.released.notify_all();
                drop(state);
                tracing::warn!(
                    namespace = self.id.raw(),
                    cause,
                    "namespace store close failed"
                );
            }
        }
    }
}

/// Prints shape only, including **whether** key sources are attached — the one
/// thing worth seeing in a log line, since a keyless store refuses every write.
/// Printing the sources themselves would put key material in that line.
impl std::fmt::Debug for NamespaceStores {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NamespaceStores")
            .field("shard_root", &self.catalog.shard_root())
            .field(
                "open_namespaces",
                &self.registry.state.lock().published.len(),
            )
            .field("has_key_sources", &self.keys.is_some())
            .field("quarantine_gate", &self.gate.is_some())
            .finish()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum NamespaceStoresError {
    #[error("namespace registry read failed")]
    Registry(#[source] redb::Error),
    #[error("namespace catalog activation failed")]
    Catalog(#[source] brain_storage::NamespaceCatalogError),
}

/// Why a namespace could not be admitted on this shard.
#[derive(Debug, thiserror::Error)]
pub enum NamespaceAdmissionError {
    /// An authenticated scope names no namespace.
    #[error("an authenticated scope must name a namespace")]
    Unnamed,
    /// The name resolves to the reserved system namespace, which holds no
    /// tenant data.
    #[error("the reserved system namespace holds no tenant data")]
    Reserved,
    #[error("namespace registry transaction: {0}")]
    Transaction(#[source] redb::Error),
    #[error("namespace registry: {0}")]
    Registry(#[source] brain_metadata::namespace::NamespaceOpError),
    #[error("namespace address: {0}")]
    Address(#[source] brain_storage::NamespaceCatalogError),
}

impl NamespaceStores {
    /// Bring the namespace called `name` into existence on this shard, or
    /// return it when it already exists.
    ///
    /// Admission is complete only when the name is interned in the shared
    /// registry, the shard catalog records its address under that name, and
    /// its directories exist. Every step is idempotent, so a retry after any
    /// partial failure completes the admission. The reserved system namespace
    /// is refused.
    ///
    /// # Errors
    /// [`NamespaceAdmissionError`] when the name is empty or reserved, or when
    /// the registry, catalog or directories cannot be written.
    pub fn admit_namespace(
        &self,
        name: &str,
    ) -> Result<brain_core::NamespaceId, NamespaceAdmissionError> {
        use brain_metadata::namespace::{namespace_intern_or_get, namespace_lookup_by_name};

        if name.is_empty() {
            return Err(NamespaceAdmissionError::Unnamed);
        }
        let interned = {
            let rtxn = self
                .shared
                .read_txn()
                .map_err(|error| NamespaceAdmissionError::Transaction(error.into()))?;
            namespace_lookup_by_name(&rtxn, name).map_err(NamespaceAdmissionError::Registry)?
        };
        let namespace = match interned {
            Some(namespace) => namespace,
            None => {
                let wtxn = self
                    .shared
                    .write_txn()
                    .map_err(|error| NamespaceAdmissionError::Transaction(error.into()))?;
                let namespace = namespace_intern_or_get(&wtxn, name, 0)
                    .map_err(NamespaceAdmissionError::Registry)?;
                wtxn.commit()
                    .map_err(|error| NamespaceAdmissionError::Transaction(error.into()))?;
                namespace
            }
        };
        if namespace.is_system() {
            return Err(NamespaceAdmissionError::Reserved);
        }
        let paths = self
            .catalog
            .admit(namespace, name)
            .map_err(NamespaceAdmissionError::Address)?;
        brain_storage::ensure_namespace_dirs_at(&paths)
            .map_err(|error| NamespaceAdmissionError::Address(error.into()))?;
        Ok(namespace)
    }

    /// `shared` keeps the namespace registry and anything else a boot must read
    /// before it knows which namespaces exist; `shard_root` is the shard
    /// directory whose per-namespace layout `brain_storage` defines.
    ///
    /// # Panics
    /// If the registry cannot be read or the shard catalog cannot be reconciled.
    #[must_use]
    pub fn new(shared: SharedMetadataDb, shard_root: std::path::PathBuf) -> Self {
        Self::try_new(shared, &shard_root).unwrap_or_else(|error| {
            panic!(
                "reconcile namespace catalog at {}: {error}",
                shard_root.display()
            )
        })
    }

    /// Resolve the registry and its durable catalog before opening tenant stores.
    pub fn try_new(
        shared: SharedMetadataDb,
        shard_root: &std::path::Path,
    ) -> Result<Self, NamespaceStoresError> {
        use brain_metadata::tables::namespace::NAMESPACE_BY_NAME_TABLE;
        use redb::ReadableTable;

        let registry = (|| -> Result<_, redb::Error> {
            let txn = shared.read_txn()?;
            let table = txn.open_table(NAMESPACE_BY_NAME_TABLE)?;
            let mut registry = Vec::new();
            for row in table.iter()? {
                let (name, id) = row?;
                registry.push((id.value(), name.value().to_owned()));
            }
            Ok(registry)
        })()
        .map_err(NamespaceStoresError::Registry)?;
        let catalog = brain_storage::NamespaceCatalog::reconcile(shard_root, &registry)
            .map_err(NamespaceStoresError::Catalog)?;
        Ok(Self::from_catalog(shared, catalog))
    }

    /// Build the store resolver over the shard's reconciled catalog.
    #[must_use]
    pub fn from_catalog(
        shared: SharedMetadataDb,
        catalog: Arc<brain_storage::NamespaceCatalog>,
    ) -> Self {
        Self {
            shared,
            registry: Arc::new(StoreRegistry::default()),
            partition: Arc::new(NamespaceStorePartition::new(
                MemoryBudget::from_sensed(None),
                &brain_core::bounds::MachineBounds::default(),
            )),
            catalog,
            keys: None,
            gate: None,
            admitted: None,
        }
    }

    /// Install the shard partition before opening stores or sharing the resolver.
    #[must_use]
    pub fn with_admission(mut self, partition: NamespaceStorePartition) -> Self {
        assert_eq!(
            Arc::strong_count(&self.registry),
            1,
            "resolver is already shared"
        );
        assert!(
            self.registry.state.lock().slots.is_empty(),
            "resolver has resident stores"
        );
        self.partition = Arc::new(partition);
        self
    }

    /// The catalog shared by all stores on this shard.
    #[must_use]
    pub fn catalog(&self) -> &Arc<brain_storage::NamespaceCatalog> {
        &self.catalog
    }

    /// Inject what supplies each namespace's key sources. Called once, by
    /// whoever holds the deployment key material — shard activation.
    ///
    /// Without it every store this resolver opens is keyless, and a keyless
    /// store refuses: it provisions no space and admits no entity write. That
    /// is the state to be in rather than one to discover later, so there is no
    /// fallback and no test-only default.
    #[must_use]
    pub fn with_key_sources(mut self, keys: Arc<dyn NamespaceKeySources>) -> Self {
        // The open-store cache is shared with every clone of this resolver, so
        // a store already opened keyless is not re-keyed by this call and
        // cannot be: redb refuses a second open of the same file. Attaching
        // late therefore leaves some namespaces refusing writes while others
        // accept them, which is worth a line in the log.
        let already_open = self.registry.state.lock().published.len();
        if already_open > 0 {
            tracing::warn!(
                already_open,
                "key sources attached after namespace stores were opened; those stores stay \
                 keyless and keep refusing writes",
            );
        }
        self.keys = Some(keys);
        self
    }

    /// Attach the gate once at shard activation, before WAL recovery opens any store.
    #[must_use]
    pub fn with_gate(mut self, gate: Arc<dyn StoreGate>) -> Self {
        self.gate = Some(gate);
        self
    }

    /// Whether an operation may resolve `namespace`: the gate's refusal,
    /// except for the lift's admitting view.
    pub fn check_admission(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<(), MetadataDbError> {
        if self.admitted == Some(namespace) {
            return Ok(());
        }
        match self.gate.as_deref().and_then(|g| g.refusal(namespace)) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// A resolver that admits `namespace` while it is quarantined.
    /// Only the quarantine lift holds one. It shares this resolver's open stores.
    #[must_use]
    pub fn admitting(&self, namespace: brain_core::NamespaceId) -> Self {
        Self {
            admitted: Some(namespace),
            ..self.clone()
        }
    }

    /// Whether a store this resolver opens can write. `false` means every
    /// entity write and every space provisioning in every namespace refuses.
    #[must_use]
    pub fn has_key_sources(&self) -> bool {
        self.keys.is_some()
    }

    /// The store holding `namespace`'s rows. A miss opens it synchronously.
    /// An outstanding handle keeps it resident. A failed close keeps the
    /// slot unavailable for the lifetime of the registry.
    ///
    /// With every slot taken, an idle store is evicted for the miss. A miss
    /// waits, no later than the service deadline, for a slot that is closing
    /// or still opening another namespace's store, and is admitted in arrival
    /// order among the misses waiting for a slot. It is refused
    /// [`StoreAdmission::Saturated`] only when no slot is closing or opening
    /// and no idle store can be evicted, or the store it evicted failed to
    /// close, and
    /// [`StoreAdmission::Deadline`] when no slot came free in time.
    ///
    /// Returns an owned handle, which is what lets a call site write
    /// `get(ns)?.read_txn()` in one expression: a redb transaction outlives the
    /// handle it came from, pinned by
    /// `brain_metadata::transaction_ownership::a_read_txn_outliving_its_arc_handle`.
    pub fn get(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        self.resident(namespace, Handle::Held, WaitBound { deadline: None })
            .map(|store| store.expect("a held admission hands out its store"))
    }

    /// [`Self::get`] for a request: a miss waits for a slot no later than
    /// the request's `deadline`.
    pub fn get_until(
        &self,
        namespace: brain_core::NamespaceId,
        deadline: RequestDeadline,
    ) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        let bound = WaitBound {
            deadline: Some(deadline),
        };
        self.resident(namespace, Handle::Held, bound)
            .map(|store| store.expect("a held admission hands out its store"))
    }

    /// Open `namespace`'s store when no slot holds it, and leave it resident
    /// and idle: no handle is handed out, so the next miss may evict it.
    /// Admission is refused as [`Self::get`] refuses it.
    pub fn open_idle(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<(), brain_metadata::MetadataDbError> {
        self.resident(namespace, Handle::Released, WaitBound { deadline: None })
            .map(drop)
    }

    fn saturated(&self) -> MetadataDbError {
        StoreAdmission::Saturated {
            capacity: self.partition.capacity,
        }
        .into()
    }

    fn slot_deadline(&self) -> MetadataDbError {
        StoreAdmission::Deadline {
            capacity: self.partition.capacity,
        }
        .into()
    }

    /// Wait for a slot to leave its opening or closing, no later than
    /// `bound`. A wait that starts past the bound is refused.
    fn wait_released(
        &self,
        state: &mut parking_lot::MutexGuard<'_, RegistryState>,
        bound: &mut WaitBound,
    ) -> Result<(), MetadataDbError> {
        let until = bound.until();
        if Instant::now() >= until {
            return Err(self.slot_deadline());
        }
        let _ = self.registry.released.wait_until(state, until);
        Ok(())
    }

    fn resident(
        &self,
        namespace: brain_core::NamespaceId,
        handle: Handle,
        mut bound: WaitBound,
    ) -> Result<Option<SharedMetadataDb>, brain_metadata::MetadataDbError> {
        self.check_admission(namespace)?;
        let mut ticket: Option<SlotTicket<'_>> = None;
        let mut state = self.registry.state.lock();
        // One eviction per probe of the slots: a victim whose close fails
        // refuses the miss rather than evicting the next one.
        let mut evicted = false;
        let (opening, grants) = loop {
            match state.slots.get(&namespace) {
                Some(StoreSlot::Open(opened)) => return Ok(handle.of(&opened.store)),
                Some(StoreSlot::Opening(opening)) => {
                    let opening = Arc::clone(opening);
                    if let Some(ticket) = ticket.take() {
                        ticket.leave(&mut state);
                    }
                    drop(state);
                    return match opening.wait_until(bound.until()) {
                        Some(opened) => opened.map(|store| handle.of(&store)),
                        None => Err(self.slot_deadline()),
                    };
                }
                Some(StoreSlot::Closing { .. }) => {
                    if let Some(ticket) = ticket.take() {
                        ticket.leave(&mut state);
                    }
                    #[cfg(test)]
                    {
                        state.closing_waiters += 1;
                    }
                    let waited = self.wait_released(&mut state, &mut bound);
                    #[cfg(test)]
                    {
                        state.closing_waiters -= 1;
                    }
                    waited?;
                    evicted = false;
                    continue;
                }
                Some(StoreSlot::CloseFailed { .. }) => return Err(self.saturated()),
                None => {}
            }
            let full = state.slots.len() >= self.partition.capacity.get();
            if ticket.is_none() && (full || !state.holds(None)) {
                ticket = Some(SlotTicket::enqueue(&self.registry, &mut state));
            }
            if state.holds(ticket.as_ref()) {
                if !full {
                    let grants = self.partition.reserve()?;
                    let opening = Arc::new(OpeningStore::default());
                    state
                        .slots
                        .insert(namespace, StoreSlot::Opening(Arc::clone(&opening)));
                    if let Some(ticket) = ticket.take() {
                        ticket.leave(&mut state);
                    }
                    break (opening, grants);
                }
                let closing = state.any_slot(|slot| matches!(slot, StoreSlot::Closing { .. }));
                if !closing {
                    if let Some(victim) = (!evicted).then(|| state.evict()).flatten() {
                        evicted = true;
                        drop(state);
                        let address = victim.paths.uuid();
                        if let Some(keys) = self.keys.as_deref() {
                            keys.release(address);
                        }
                        drop(victim);
                        state = self.registry.state.lock();
                        continue;
                    }
                    if !state.any_slot(|slot| matches!(slot, StoreSlot::Opening(_))) {
                        return Err(self.saturated());
                    }
                    #[cfg(test)]
                    {
                        state.opening_waiters += 1;
                    }
                    let waited = self.wait_released(&mut state, &mut bound);
                    #[cfg(test)]
                    {
                        state.opening_waiters -= 1;
                    }
                    waited?;
                    evicted = false;
                    continue;
                }
            }
            #[cfg(test)]
            {
                state.slot_waiters += 1;
            }
            let waited = self.wait_released(&mut state, &mut bound);
            #[cfg(test)]
            {
                state.slot_waiters -= 1;
            }
            waited?;
            evicted = false;
        };
        drop(state);
        #[cfg(test)]
        {
            let gate = self.registry.before_open.lock().take();
            if let Some(gate) = gate {
                gate.wait();
                gate.wait();
            }
        }
        let result = self.open_budgeted(namespace, grants);
        let mut state = self.registry.state.lock();
        // Callers waiting on an opening slot probe again once this open ends.
        self.registry.released.notify_all();
        match result {
            Ok(opened) => {
                let store = Arc::clone(&opened.store);
                state.slots.insert(namespace, StoreSlot::Open(opened));
                state.published.insert(namespace);
                state.refresh_idle(namespace);
                if Arc::strong_count(&opening) > 1 {
                    opening.complete(Ok(Arc::clone(&store)));
                }
                Ok(handle.of(&store))
            }
            Err(error) => {
                state.slots.remove(&namespace);
                if Arc::strong_count(&opening) == 1 {
                    return Err(error);
                }
                let error = Arc::new(error);
                opening.complete(Err(Arc::clone(&error)));
                Err(shared_open_error(error))
            }
        }
    }

    /// Admit a namespace, using the caller's blocking executor for a miss.
    pub async fn admit<F, Fut>(
        &self,
        namespace: NamespaceId,
        spawn_blocking: F,
    ) -> Result<SharedMetadataDb, MetadataDbError>
    where
        F: FnOnce(Box<dyn FnOnce() -> Result<SharedMetadataDb, MetadataDbError> + Send>) -> Fut,
        Fut: Future<Output = Result<SharedMetadataDb, MetadataDbError>>,
    {
        self.check_admission(namespace)?;
        let opening = {
            let state = self.registry.state.lock();
            match state.slots.get(&namespace) {
                Some(StoreSlot::Open(opened)) => return Ok(Arc::clone(&opened.store)),
                Some(StoreSlot::Opening(opening)) => Some(Arc::clone(opening)),
                _ => None,
            }
        };
        let stores = self.clone();
        let span = tracing::Span::current();
        spawn_blocking(Box::new(move || {
            span.in_scope(|| match opening {
                Some(opening) => {
                    let until = RequestDeadline::from_service(Instant::now()).expires_at();
                    opening
                        .wait_until(until)
                        .unwrap_or_else(|| Err(stores.slot_deadline()))
                }
                None => stores.get(namespace),
            })
        }))
        .await
    }

    fn open_budgeted(
        &self,
        namespace: NamespaceId,
        (metadata_grant, aids_grant): (CacheGrant, CacheGrant),
    ) -> Result<OpenNamespaceStore, MetadataDbError> {
        let lifecycle = || {
            StoreLifecycle::new(NamespaceStoreObserver {
                registry: Arc::downgrade(&self.registry),
                id: namespace,
            })
        };
        let paths = self.catalog.resolve(namespace)?;
        brain_storage::ensure_namespace_dirs_at(&paths)
            .map_err(brain_storage::NamespaceCatalogError::from)?;
        let keys: Option<NamespaceKeys> = match self.keys.as_deref() {
            Some(factory) => match factory.key_sources(&paths) {
                Ok(keys) => Some(keys),
                Err(error) if error.is_custody_lost() => {
                    match self.gate.as_deref() {
                        Some(gate) => gate.enter(namespace, paths.uuid(), &error.reason),
                        None => {
                            tracing::warn!(namespace = %paths.uuid(), %error, "namespace store refused: its key custody is lost; an operator re-anchor is required")
                        }
                    }
                    return Err(MetadataDbError::KeyCustodyLost {
                        namespace: error.namespace,
                        detail: error.reason,
                    });
                }
                Err(error) => {
                    tracing::error!(
                        namespace = %paths.uuid(),
                        %error,
                        "namespace store opened with no key sources; every entity write and \
                         every space provisioning in it will refuse",
                    );
                    None
                }
            },
            None => {
                tracing::warn!(
                    namespace = namespace.raw(),
                    "no key-source factory is attached to this resolver; the namespace store \
                     refuses every entity write and every space provisioning",
                );
                None
            }
        };
        let metadata = lifecycle();
        let mut db = MetadataDb::open_budgeted(
            paths.metadata_db(),
            self.partition.metadata,
            metadata_grant,
            metadata.clone(),
            self.shared.checkpoint_durability(),
        )?;
        if let Some(maintainers) = self.shared.statement_maintainers() {
            db = db.with_statement_maintainers(maintainers.clone());
        }
        let aids_lifecycle = lifecycle();
        let aids = match brain_metadata::AidsCache::open_budgeted(
            paths.aids_cache(),
            self.partition.aids,
            aids_grant,
            aids_lifecycle.clone(),
        ) {
            Ok(cache) => {
                db.set_aids(Arc::new(cache));
                Some(aids_lifecycle)
            }
            Err(error) => {
                tracing::warn!(namespace = namespace.raw(), %error, "namespace aid cache unavailable");
                None
            }
        };
        if let Some(keys) = keys {
            db.set_entity_key_source(keys.entity);
            db.set_space_keys(keys.space);
        }
        Ok(OpenNamespaceStore {
            store: Arc::new(db),
            paths,
            metadata,
            aids,
        })
    }

    #[cfg(test)]
    fn open_store(&self, namespace: NamespaceId) -> Option<SharedMetadataDb> {
        self.registry
            .state
            .lock()
            .open(namespace)
            .map(|opened| Arc::clone(&opened.store))
    }

    /// The directory `namespace` owns on this shard, and the address that
    /// names it.
    ///
    /// Every store, index and keystore a namespace owns hangs off this one
    /// path, so a caller that must reach one of them by itself asks here
    /// rather than spelling `ns/` a second time.
    ///
    /// # Errors
    /// When the shard's `namespaces.catalog` cannot be read or written. A
    /// namespace whose address is unknown has no directory, and this refuses
    /// rather than naming one by the interned id, which repeats on every other
    /// shard.
    pub fn namespace_paths(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<brain_storage::NamespacePaths, brain_metadata::MetadataDbError> {
        if let Some(opened) = self.registry.state.lock().open(namespace) {
            return Ok(opened.paths.clone());
        }
        Ok(self.catalog.resolve(namespace)?)
    }

    /// The shard-level store: the namespace registry and anything else that
    /// must be readable before a namespace is known. Never per-namespace.
    #[must_use]
    pub fn shared(&self) -> &SharedMetadataDb {
        &self.shared
    }

    /// The stores open on this shard, in namespace ID order.
    pub fn sweep_targets(&self) -> Vec<SharedMetadataDb> {
        let state = self.registry.state.lock();
        state
            .published
            .iter()
            .map(|&id| Arc::clone(&state.open(id).expect("published slot is open").store))
            .collect()
    }

    /// The stores open on this shard and the namespaces that own them.
    pub fn sweep_namespaces(&self) -> Vec<(NamespaceId, SharedMetadataDb)> {
        let state = self.registry.state.lock();
        state
            .published
            .iter()
            .map(|&id| {
                (
                    id,
                    Arc::clone(&state.open(id).expect("published slot is open").store),
                )
            })
            .collect()
    }

    /// Cataloged namespaces with no slot in the registry.
    pub fn unopened(&self) -> Vec<NamespaceId> {
        let catalog = self.catalog.snapshot();
        let state = self.registry.state.lock();
        catalog
            .keys()
            .copied()
            .filter(|id| !state.slots.contains_key(id))
            .collect()
    }

    /// Upper namespace ID among the stores published on this shard.
    pub fn last_open_namespace(&self) -> Option<NamespaceId> {
        self.registry.state.lock().published.last().copied()
    }

    /// First published store in the requested bounds and its canonical paths.
    /// This lookup opens no store and reads no catalog.
    pub fn next_open_namespace(
        &self,
        lower: Bound<brain_core::NamespaceId>,
        through: brain_core::NamespaceId,
    ) -> Option<(
        brain_core::NamespaceId,
        SharedMetadataDb,
        brain_storage::NamespacePaths,
    )> {
        match lower {
            Bound::Included(namespace) if namespace > through => return None,
            Bound::Excluded(namespace) if namespace >= through => return None,
            _ => {}
        }
        let state = self.registry.state.lock();
        let &namespace = state
            .published
            .range((lower, Bound::Included(through)))
            .next()?;
        let opened = state.open(namespace).expect("published slot is open");
        Some((namespace, Arc::clone(&opened.store), opened.paths.clone()))
    }
}

/// Read-your-writes snapshot of an in-flight transaction.
/// RECALL/PLAN/REASON within a txn must see the buffer's pending
/// writes layered on top of committed state. brain-ops builds this
/// from its `TxnBuffer` and attaches it to a cloned `ExecutorContext`
/// for the duration of the request.
#[derive(Clone, Debug, Default)]
pub struct TxnSnapshot {
    /// Pending edges added by the txn: `(source, kind, target, weight)`.
    pub pending_links: Vec<(MemoryId, EdgeKind, MemoryId, f32)>,
    /// Edges the txn has removed (canonical triple).
    pub pending_unlinks: HashSet<(MemoryId, EdgeKind, MemoryId)>,
    /// Pending memories created in the txn: vector + salience + kind +
    /// context + created_at. Used for the RECALL lens (cosine over
    /// pending vectors) and for REASON's base-resolution (a base
    /// memory id might point at a pending row).
    pub pending_memories: HashMap<MemoryId, PendingMemorySnapshot>,
    /// Memories tombstoned by an in-txn FORGET. Dropped from lens
    /// outputs in RECALL/PLAN/REASON.
    pub tombstoned: HashSet<MemoryId>,
}

#[derive(Clone, Debug)]
pub struct PendingMemorySnapshot {
    pub vector: [f32; VECTOR_DIM],
    pub salience: f32,
    pub kind: MemoryKind,
    pub session_id: SessionId,
    pub ingested_at: u64,
}

/// Control handle onto the per-shard backfill worker.
///
/// `brain_workers::BackfillWorker` lives above this crate in the
/// dependency graph, so the concrete worker can't be named here. The
/// shard registers one worker in its scheduler and threads the *same*
/// `Arc` onto the executor context as this trait object, giving the
/// HTTP backfill routes (`/v1/backfill`), via the shard's message loop,
/// a way to submit and cancel resumable runs without a back-dependency
/// on `brain-workers`.
///
/// The worker's `submit` / `cancel` / `progress` are all `&self` over
/// interior state (single-writer-per-shard; no new lock on a hot
/// path), so a shared `Arc` suffices — no `&mut` and no `Mutex` wrapper.
pub trait BackfillControl {
    /// Enqueue a backfill run; returns its id (the idempotency key).
    fn submit(&self, request: BackfillRequest) -> BackfillId;
    /// Flag the in-flight run matching `request_id` for cancellation.
    /// Returns `true` if a matching run was flagged.
    fn cancel(&self, request_id: BackfillId) -> bool;
    /// Snapshot the most-recent run's progress.
    fn progress(&self) -> BackfillProgress;
}

/// Executor-side context. Cheap to clone (every field is `Arc` or
/// already cheap-clone like `SharedHnsw`).
#[derive(Clone)]
pub struct ExecutorContext {
    pub embedder: Arc<dyn Dispatcher>,
    pub index: SharedHnsw,
    /// Namespace→store resolver. **The only way to reach a metadata store from
    /// here**, deliberately: there is no bare `metadata` field any more.
    ///
    /// A bare handle could not say whether an access was on behalf of one
    /// tenant or of the shard, so a new tenant-scoped read could silently take
    /// the shard store and nothing would complain. Now the choice is forced at
    /// the call site: [`Self::tenant_store`] for a caller's rows,
    /// [`NamespaceStores::shared`] for the namespace registry and shard paths,
    /// [`NamespaceStores::sweep_targets`] for a background sweep.
    pub stores: NamespaceStores,
    pub writer: Arc<dyn WriterHandle>,
    /// `Some` only inside the request scope of a txn-flagged op. Carries
    /// the in-flight buffer so the executor's edge / memory lookups can
    /// layer pending state on committed state.
    pub txn: Option<Arc<TxnSnapshot>>,
    /// Authenticated caller for **this request only**. The shared
    /// per-shard `ExecutorContext` carries the connection-less
    /// default; `brain-ops::dispatch` clones the ctx and stamps the
    /// per-request value via [`Self::with_caller_space`] before
    /// invoking handlers. The encode executor reads it to populate
    /// `EncodeOp.space_id`, which the writer then stamps onto the
    /// memory row + WAL payload + EventEnvelope so the subscribe
    /// `spaces` filter can isolate per-tenant.
    pub caller_space: brain_core::SpaceId,
    /// Authenticated caller's namespace (tenant) for **this request
    /// only**, the outer half of the `(namespace, space)` scope key.
    /// Stamped per-request by `brain-ops::dispatch` alongside
    /// `caller_space`; the encode executor passes it to the writer so
    /// every row is owned by the caller's tenant, and the read path
    /// scopes results to it. Defaults to [`brain_core::NamespaceId::SYSTEM`].
    pub caller_namespace: brain_core::NamespaceId,
    /// Authenticated caller's human-readable space string for **this
    /// request only** — the structured selector the wire `act_as` carried
    /// (empty for a raw key-bound space). Handlers stamp it onto space
    /// registry writes so `SPACE_LIST` surfaces the original string; the
    /// 16-byte `caller_space` is a non-invertible UUIDv5 of it.
    pub caller_space_string: String,
    /// Per-shard by-slot vector source, wired at shard construction over
    /// the arena. `Some` on the live shard read path; `None` in tests and
    /// non-arena callers. Feeds the single-space brute-force retrieval
    /// lane — an exact cosine scan of a small tenant's own vectors, which
    /// the filtered shared-HNSW walk misses at high selectivity. Held as
    /// `Rc<dyn _>` (the arena is `!Send`), which makes this context
    /// `!Send` — already true of the whole dispatch path (`OpsContext`),
    /// so no new constraint. `Clone` still holds (`Rc: Clone`).
    pub space_vectors: Option<Rc<dyn SpaceVectorSource>>,
    semantic: Option<Arc<dyn SemanticRetriever>>,
    /// Per-shard backfill worker handle, wired at shard construction
    /// from the registered `BackfillWorker` `Arc`. `None` on contexts
    /// that didn't provision the worker (unit tests, non-shard callers);
    /// a backfill request to the shard returns a clean "backfill worker
    /// not provisioned" error rather than panicking in that case. Held
    /// as `Arc<dyn BackfillControl>` (not the concrete type) to avoid a
    /// back-dependency on `brain-workers`.
    pub backfill_handle: Option<Rc<dyn BackfillControl>>,
    /// Prepared embeddings for the request's text cues; `None` refuses every text cue.
    query_cues: Option<Arc<QueryCues>>,
}

impl ExecutorContext {
    /// The store holding the authenticated caller's rows.
    ///
    /// Use this for any access made on behalf of one tenant: it follows the
    /// caller's namespace to that namespace's own database. A shard-level read
    /// — the namespace registry, worker checkpoints — uses `stores.shared()`
    /// deliberately, and the two are not interchangeable.
    pub fn tenant_store(&self) -> Result<SharedMetadataDb, brain_metadata::MetadataDbError> {
        self.stores.get(self.caller_namespace)
    }

    /// The prepared vector for this exact query text. Refuses with `QueryCueMissing`
    /// when no cue was prepared for the text, and with `QueryCueModelMismatch` when the
    /// space's semantic index is bound to a model other than the one that embedded the
    /// cue. An index bound to no model accepts a cue from any model. Never embeds.
    pub fn query_cue(&self, text: &str) -> Result<[f32; VECTOR_DIM], super::error::ExecError> {
        let cue = self
            .query_cues
            .as_deref()
            .and_then(|cues| cues.get(text))
            .ok_or_else(|| super::error::ExecError::QueryCueMissing {
                text_bytes: text.len(),
            })?;
        let space_model = self
            .semantic
            .as_deref()
            .and_then(|semantic| semantic.index_model_fingerprint());
        if let Some(space) = space_model.filter(|space| cue.fingerprint() != space) {
            return Err(super::error::ExecError::QueryCueModelMismatch {
                text_bytes: text.len(),
                cue: *cue.fingerprint(),
                space,
            });
        }
        Ok(*cue.vector())
    }

    /// Attaches the request's prepared query cues; text cues the executor reads must
    /// be present here, since the executor never embeds text itself.
    #[must_use]
    pub fn with_query_cues(mut self, cues: QueryCues) -> Self {
        self.query_cues = Some(Arc::new(cues));
        self
    }

    /// The `(namespace, space)` scope every row this request may read or write
    /// belongs to.
    ///
    /// Scope comes from the key, never the request (**I5**), and this is where
    /// the authenticated pair becomes the value a sealed payload's associated
    /// data is bound to: a payload read under another scope fails to open
    /// rather than decrypting as this caller's content.
    #[must_use]
    pub fn caller_scope(&self) -> brain_metadata::RowScope {
        brain_metadata::RowScope::new(self.caller_namespace, self.caller_space)
    }

    /// Reads through the supplied activated namespace stores without opening any stores.
    #[must_use]
    pub fn new(
        embedder: Arc<dyn Dispatcher>,
        index: SharedHnsw,
        stores: NamespaceStores,
        writer: Arc<dyn WriterHandle>,
    ) -> Self {
        Self {
            embedder,
            index,
            stores,
            writer,
            txn: None,
            caller_space: brain_core::SpaceId::default(),
            caller_namespace: brain_core::NamespaceId::SYSTEM,
            caller_space_string: String::new(),
            space_vectors: None,
            backfill_handle: None,
            semantic: None,
            query_cues: None,
        }
    }

    /// Sets the retriever used by PLAN and REASON text searches.
    #[must_use]
    pub fn with_semantic_retriever(mut self, semantic: Arc<dyn SemanticRetriever>) -> Self {
        self.semantic = Some(semantic);
        self
    }

    /// Returns the retriever used by PLAN and REASON text searches, or
    /// `ExecError::Unsupported` when no retriever is configured.
    pub fn semantic_retriever(&self) -> Result<&dyn SemanticRetriever, super::error::ExecError> {
        self.semantic
            .as_deref()
            .ok_or(super::error::ExecError::Unsupported(
                "semantic retriever not provisioned",
            ))
    }

    /// Wire the per-shard backfill worker handle. Called once at shard
    /// construction with the same `Arc` registered in the scheduler.
    #[must_use]
    pub fn with_backfill_handle(mut self, handle: Rc<dyn BackfillControl>) -> Self {
        self.backfill_handle = Some(handle);
        self
    }

    /// Wire the per-shard by-slot vector source (the arena) for the
    /// single-space brute-force lane. Called once at shard construction.
    #[must_use]
    pub fn with_space_vectors(mut self, src: Rc<dyn SpaceVectorSource>) -> Self {
        self.space_vectors = Some(src);
        self
    }

    #[must_use]
    pub fn with_txn(mut self, snapshot: Arc<TxnSnapshot>) -> Self {
        self.txn = Some(snapshot);
        self
    }

    /// Stamp the per-request authenticated space. Called by
    /// `brain-ops::dispatch` after cloning the shared ctx so the
    /// per-request flow doesn't mutate shared state.
    #[must_use]
    pub fn with_caller_space(mut self, space: brain_core::SpaceId) -> Self {
        self.caller_space = space;
        self
    }

    /// Stamp the per-request authenticated namespace (tenant). Called by
    /// `brain-ops::dispatch` alongside [`Self::with_caller_space`].
    #[must_use]
    pub fn with_caller_namespace(mut self, namespace: brain_core::NamespaceId) -> Self {
        self.caller_namespace = namespace;
        self
    }

    /// Stamp the per-request human-readable space string. Called by
    /// `brain-ops::dispatch` alongside [`Self::with_caller_space`].
    #[must_use]
    pub fn with_caller_space_string(mut self, space_string: String) -> Self {
        self.caller_space_string = space_string;
        self
    }

    /// Does memory `id` belong to the caller's `(namespace, space)`?
    ///
    /// The per-shard memory-edge graph and HNSW are keyed by id alone (tenant-
    /// blind), so any traversal/recall path that seeds or projects a raw memory
    /// id must re-verify its owner scope here — otherwise a caller could reach
    /// another tenant's memory by id. Reads the owner scope from
    /// `MEMORIES_TABLE` and compares BOTH halves. Fail-closed: a missing row or
    /// any read error returns `false` (deny), never a wrong-tenant true.
    #[must_use]
    pub fn memory_in_caller_scope(&self, id: MemoryId) -> bool {
        let Ok(store) = self.tenant_store() else {
            return false;
        };
        let Ok(rtxn) = store.read_txn() else {
            return false;
        };
        let Ok(table) = rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) else {
            return false;
        };
        let Ok(Some(guard)) = table.get(&id.to_be_bytes()) else {
            return false;
        };
        let row = guard.value();
        row.namespace_id == self.caller_namespace.raw()
            && row.space_id_bytes == <[u8; 16]>::from(self.caller_space)
    }
}

// ExecutorContext is intentionally `!Send + !Sync`: WriterHandle is
// per-shard (single-writer-per-shard). The per-shard Glommio executor
// is the containment boundary; no cross-thread sharing is required.

#[cfg(test)]
mod namespace_stores_tests {
    use super::*;
    use brain_core::NamespaceId;

    fn setup(
        capacity: usize,
        ceiling: Option<u64>,
    ) -> (
        tempfile::TempDir,
        NamespaceStores,
        MemoryBudget,
        Vec<NamespaceId>,
    ) {
        setup_tenants(capacity, capacity + 1, ceiling)
    }

    /// `tenants` namespaces behind `capacity` store slots.
    fn setup_tenants(
        capacity: usize,
        tenants: usize,
        ceiling: Option<u64>,
    ) -> (
        tempfile::TempDir,
        NamespaceStores,
        MemoryBudget,
        Vec<NamespaceId>,
    ) {
        let names: Vec<_> = (0..tenants).map(|n| format!("tenant-{n}")).collect();
        let refs: Vec<_> = names.iter().map(String::as_str).collect();
        let (dir, stores, _shared, ids) = shard(&refs);
        let budget = MemoryBudget::from_sensed(ceiling);
        let bounds = brain_core::bounds::MachineBounds {
            open_namespace_stores_per_shard: capacity,
            namespace_metadata_cache_bytes_per_store: 1 << 20,
            aids_cache_bytes_per_store: 1 << 20,
            ..Default::default()
        };
        let partition = NamespaceStorePartition::new(budget.clone(), &bounds);
        (dir, stores.with_admission(partition), budget, ids)
    }

    fn within(duration: std::time::Duration) -> RequestDeadline {
        RequestDeadline::at(Instant::now() + duration)
    }

    #[derive(Default)]
    struct CloseWarning {
        namespace: Option<u64>,
        cause: Option<String>,
    }

    impl tracing::field::Visit for CloseWarning {
        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            if field.name() == "namespace" {
                self.namespace = Some(value);
            }
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "cause" {
                self.cause = Some(value.to_owned());
            }
        }

        fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}
    }

    struct CloseWarnings(Arc<Mutex<Vec<CloseWarning>>>);

    impl tracing::Subscriber for CloseWarnings {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() == tracing::Level::WARN && metadata.fields().field("cause").is_some()
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            unreachable!("only close warnings are enabled")
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut warning = CloseWarning::default();
            event.record(&mut warning);
            self.0.lock().push(warning);
        }
    }

    #[test]
    fn namespace_failed_close_retains_charge_and_refuses_reopen() {
        const CACHE_BYTES: u64 = 1 << 20;
        for capacity in [1, 2] {
            for (fail_metadata, fail_aids) in [(true, false), (false, true), (true, true)] {
                let full_charge = 2 * capacity as u64 * CACHE_BYTES;
                let (_dir, stores, budget, ids) = setup(capacity, Some(full_charge));
                drop(stores.get(ids[0]).unwrap());
                {
                    let state = stores.registry.state.lock();
                    let opened = state.open(ids[0]).unwrap();
                    if fail_metadata {
                        opened.metadata.inject_close_failure();
                    }
                    if fail_aids {
                        opened.aids.as_ref().unwrap().inject_close_failure();
                    }
                }
                for &id in &ids[1..capacity] {
                    drop(stores.get(id).unwrap());
                }
                assert_eq!(budget.reserved_bytes(), full_charge);
                let warnings = Arc::new(Mutex::new(Vec::new()));
                let subscriber = CloseWarnings(Arc::clone(&warnings));
                let reserved =
                    (2 * (capacity - 1) as u64 + u64::from(fail_metadata) + u64::from(fail_aids))
                        * CACHE_BYTES;

                tracing::subscriber::with_default(subscriber, || {
                    // Another test's thread may have registered the close
                    // warning's callsite while no subscriber wanted it.
                    tracing::callsite::rebuild_interest_cache();
                    let assert_refused = |id| {
                        assert!(matches!(
                            stores.get(id),
                            Err(MetadataDbError::Admission(StoreAdmission::Saturated { .. }))
                        ));
                    };
                    assert_refused(ids[capacity]);
                    assert_eq!(budget.reserved_bytes(), reserved);
                    let probes = stores.registry.state.lock().victim_probes;
                    assert_eq!(probes, 1);
                    for _ in 0..3 {
                        assert_refused(ids[0]);
                    }
                    assert_eq!(stores.registry.state.lock().victim_probes, probes);
                    assert_eq!(budget.reserved_bytes(), reserved);
                    assert!(stores.open_store(ids[0]).is_none());
                });

                let warnings = warnings.lock();
                assert_eq!(warnings.len(), 1);
                assert_eq!(warnings[0].namespace, Some(u64::from(ids[0].raw())));
                assert_eq!(warnings[0].cause.as_deref(), Some("io"));
                drop(stores);
                assert_eq!(budget.reserved_bytes(), 0);
            }
        }
    }

    #[test]
    fn namespace_failed_close_wakes_a_waiting_opener() {
        use std::time::{Duration, Instant};

        const CACHE_BYTES: u64 = 1 << 20;
        let (_dir, stores, budget, ids) = setup(1, Some(2 * CACHE_BYTES));
        let id = ids[0];
        let writer = stores.get(id).unwrap().write_txn().unwrap();
        stores
            .registry
            .state
            .lock()
            .open(id)
            .unwrap()
            .metadata
            .inject_close_failure();
        // The evicted store's close waits for the writer, so the miss waits
        // for that slot until its own deadline.
        assert!(matches!(
            stores.get_until(ids[1], within(Duration::from_millis(20))),
            Err(MetadataDbError::Admission(StoreAdmission::Deadline { .. }))
        ));

        let (tx, rx) = std::sync::mpsc::channel();
        let resolver = stores.clone();
        let waiter = std::thread::spawn(move || tx.send(resolver.get(id)).unwrap());
        let deadline = Instant::now() + Duration::from_secs(5);
        while stores.registry.state.lock().closing_waiters == 0 {
            assert!(Instant::now() < deadline, "opener never waited for close");
            std::thread::yield_now();
        }
        writer.commit().unwrap();
        let result = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("failed close must wake opener");
        waiter.join().unwrap();
        assert!(matches!(
            result,
            Err(MetadataDbError::Admission(StoreAdmission::Saturated { .. }))
        ));
        assert_eq!(budget.reserved_bytes(), CACHE_BYTES);
    }

    #[test]
    fn an_admission_waits_for_another_namespace_store_still_opening_then_evicts_it() {
        use std::time::{Duration, Instant};

        const CACHE_BYTES: u64 = 1 << 20;
        let (_dir, stores, budget, ids) = setup(1, Some(2 * CACHE_BYTES));
        drop(stores.get(ids[0]).unwrap());
        let gate = Arc::new(std::sync::Barrier::new(2));
        *stores.registry.before_open.lock() = Some(Arc::clone(&gate));

        std::thread::scope(|scope| {
            // The idle open evicts the resident store and holds the only
            // slot while its own open is gated.
            let idle = scope.spawn(|| stores.open_idle(ids[1]));
            gate.wait();
            assert!(stores.open_store(ids[0]).is_none());
            let request = scope.spawn(|| stores.get(ids[0]).map(drop));
            let deadline = Instant::now() + Duration::from_secs(5);
            let waited = loop {
                if stores.registry.state.lock().opening_waiters > 0 {
                    break true;
                }
                if request.is_finished() || Instant::now() >= deadline {
                    break false;
                }
                std::thread::yield_now();
            };
            // Release the gated open whatever the request did, so a failure
            // is reported rather than left waiting on the gate.
            gate.wait();
            idle.join().unwrap().unwrap();
            let answer = request.join().unwrap();
            assert!(
                waited,
                "the request did not wait for the opening slot: {:?}",
                answer.as_ref().err()
            );
            answer.unwrap();
        });
        assert!(stores.open_store(ids[0]).is_some());
        assert!(stores.open_store(ids[1]).is_none());
        assert_eq!(budget.reserved_bytes(), 2 * CACHE_BYTES);
    }

    /// Wait until `waiters` admissions wait for a slot.
    fn await_slot_waiters(stores: &NamespaceStores, waiters: usize) {
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while stores.registry.state.lock().slot_waiters < waiters {
            assert!(
                Instant::now() < deadline,
                "{waiters} admissions never waited"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_miss_waits_for_another_namespaces_closing_slot_and_opens_once_it_closes() {
        const CACHE_BYTES: u64 = 1 << 20;
        let (_dir, stores, budget, ids) = setup(1, Some(2 * CACHE_BYTES));
        // The idle store's close waits for this writer.
        let writer = stores.get(ids[0]).unwrap().write_txn().unwrap();
        std::thread::scope(|scope| {
            let miss = scope.spawn(|| stores.get(ids[1]).map(drop));
            await_slot_waiters(&stores, 1);
            assert!(matches!(
                stores.registry.state.lock().slots.get(&ids[0]),
                Some(StoreSlot::Closing { remaining: 1 })
            ));
            assert!(!miss.is_finished());
            writer.commit().unwrap();
            miss.join()
                .unwrap()
                .expect("the miss opens once the closing slot is released");
        });
        assert!(stores.open_store(ids[0]).is_none());
        assert!(stores.open_store(ids[1]).is_some());
        let state = stores.registry.state.lock();
        assert!(state.slot_queue.is_empty());
        assert_eq!(state.slot_waiters, 0);
        drop(state);
        assert_eq!(budget.reserved_bytes(), 2 * CACHE_BYTES);
    }

    #[test]
    fn a_miss_still_waiting_for_a_closing_slot_at_its_deadline_is_refused_and_holds_nothing() {
        use std::time::Duration;

        const CACHE_BYTES: u64 = 1 << 20;
        let (_dir, stores, budget, ids) = setup(1, Some(2 * CACHE_BYTES));
        let writer = stores.get(ids[0]).unwrap().write_txn().unwrap();
        let started = Instant::now();
        let refused = stores
            .get_until(ids[1], within(Duration::from_millis(30)))
            .expect_err("the slot is still closing at the deadline");
        assert!(started.elapsed() >= Duration::from_millis(30));
        assert!(
            matches!(
                refused,
                MetadataDbError::Admission(StoreAdmission::Deadline { capacity })
                    if capacity.get() == 1
            ),
            "{refused:?}"
        );
        {
            let state = stores.registry.state.lock();
            assert!(state.slot_queue.is_empty());
            assert!(!state.slots.contains_key(&ids[1]));
            assert!(matches!(
                state.slots.get(&ids[0]),
                Some(StoreSlot::Closing { remaining: 1 })
            ));
        }
        assert_eq!(budget.reserved_bytes(), CACHE_BYTES);
        writer.commit().unwrap();
        drop(
            stores
                .get(ids[1])
                .expect("the released slot admits the miss"),
        );
        assert_eq!(budget.reserved_bytes(), 2 * CACHE_BYTES);
    }

    #[test]
    fn misses_waiting_for_one_slot_are_admitted_in_arrival_order() {
        const CACHE_BYTES: u64 = 1 << 20;
        const WAITERS: usize = 4;
        let (_dir, stores, budget, ids) = setup_tenants(1, WAITERS + 1, Some(2 * CACHE_BYTES));
        let first = stores.get(ids[0]).unwrap().write_txn().unwrap();
        std::thread::scope(|scope| {
            let stores = &stores;
            let mut waiters = Vec::new();
            for (arrival, &id) in ids[1..].iter().enumerate() {
                waiters.push(scope.spawn(move || stores.open_idle(id)));
                await_slot_waiters(stores, arrival + 1);
            }
            {
                let state = stores.registry.state.lock();
                assert_eq!(state.slot_queue.len(), WAITERS);
                assert!(state.slot_queue.iter().is_sorted());
            }
            // Each admitted waiter stops before its open until the test has
            // seen which namespace holds the slot.
            let mut gate = Arc::new(std::sync::Barrier::new(2));
            *stores.registry.before_open.lock() = Some(Arc::clone(&gate));
            first.commit().unwrap();
            for (arrival, &id) in ids[1..].iter().enumerate() {
                gate.wait();
                assert!(
                    matches!(
                        stores.registry.state.lock().slots.get(&id),
                        Some(StoreSlot::Opening(_))
                    ),
                    "waiter {arrival} was not the one admitted"
                );
                let next = Arc::new(std::sync::Barrier::new(2));
                if arrival + 1 < WAITERS {
                    *stores.registry.before_open.lock() = Some(Arc::clone(&next));
                }
                gate.wait();
                gate = next;
            }
            for waiter in waiters {
                waiter
                    .join()
                    .unwrap()
                    .expect("every waiter is admitted in turn");
            }
        });
        let state = stores.registry.state.lock();
        assert!(state.slot_queue.is_empty());
        assert_eq!(state.slot_waiters, 0);
        drop(state);
        assert!(stores.open_store(ids[WAITERS]).is_some());
        assert_eq!(budget.reserved_bytes(), 2 * CACHE_BYTES);
    }

    #[test]
    fn namespace_stores_lru_evicts_idle_only() {
        const TABLE: redb::TableDefinition<u64, u64> =
            redb::TableDefinition::new("admission-fixture");

        const CACHE_BYTES: u64 = 1 << 20;
        const PAIR_BYTES: u64 = 2 * CACHE_BYTES;
        let (_dir, stores, budget, ids) = setup(4, Some(4 * PAIR_BYTES));
        let held = stores.get(ids[0]).unwrap();
        let reader = stores.get(ids[1]).unwrap().read_txn().unwrap();
        let older = stores.get(ids[2]).unwrap();
        let write = older.write_txn().unwrap();
        write.open_table(TABLE).unwrap().insert(9, 42).unwrap();
        write.commit().unwrap();
        drop(older.read_txn().unwrap());
        drop(older);
        drop(stores.get(ids[3]).unwrap().read_txn().unwrap());
        drop(stores.get(ids[4]).unwrap());
        assert!(stores.open_store(ids[0]).is_some());
        assert!(stores.open_store(ids[1]).is_some());
        assert!(stores.open_store(ids[2]).is_none());
        assert!(stores.open_store(ids[3]).is_some());
        assert_eq!(budget.reserved_bytes(), 4 * PAIR_BYTES);
        let reopened = stores.get(ids[2]).unwrap().read_txn().unwrap();
        assert_eq!(
            reopened
                .open_table(TABLE)
                .unwrap()
                .get(9)
                .unwrap()
                .unwrap()
                .value(),
            42
        );
        drop((held, reader, reopened));

        for capacity in [4, 64] {
            let (_dir, stores, budget, ids) = setup(capacity, Some(capacity as u64 * PAIR_BYTES));
            let held: Vec<_> = ids[..capacity]
                .iter()
                .map(|&id| stores.get(id).unwrap())
                .collect();
            assert!(matches!(
                stores.get(ids[capacity]),
                Err(MetadataDbError::Admission(StoreAdmission::Saturated { .. }))
            ));
            assert_eq!(
                stores.registry.state.lock().victim_probes,
                capacity.min(MAX_VICTIM_PROBES)
            );
            assert_eq!(budget.reserved_bytes(), capacity as u64 * PAIR_BYTES);
            drop(held);
        }

        let (_dir, stores, budget, ids) = setup(1, Some(CACHE_BYTES));
        assert!(matches!(
            stores.get(ids[0]),
            Err(MetadataDbError::Admission(StoreAdmission::Budget(_)))
        ));
        assert!(stores.registry.state.lock().slots.is_empty());
        assert_eq!(budget.reserved_bytes(), 0);

        let (_dir, stores, budget, ids) = setup(1, Some(PAIR_BYTES));
        let id = ids[0];
        let path = stores.namespace_paths(id).unwrap().metadata_db();
        std::fs::create_dir_all(&path).unwrap();
        let gate = Arc::new(std::sync::Barrier::new(2));
        *stores.registry.before_open.lock() = Some(gate.clone());

        std::thread::scope(|scope| {
            let opener = scope.spawn(|| stores.get(id));
            gate.wait();
            assert_eq!(budget.reserved_bytes(), PAIR_BYTES);
            let joiner = scope.spawn(|| stores.get(id));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let joined = loop {
                let state = stores.registry.state.lock();
                let Some(StoreSlot::Opening(opening)) = state.slots.get(&id) else {
                    panic!("open should be gated");
                };
                if Arc::strong_count(opening) == 3 {
                    break true;
                }
                drop(state);
                if std::time::Instant::now() >= deadline {
                    break false;
                }
                std::thread::yield_now();
            };
            gate.wait();
            let first = opener.join().unwrap().unwrap_err();
            let second = joiner.join().unwrap().unwrap_err();
            assert!(joined);
            assert!(matches!(first, MetadataDbError::Database(_)));
            assert!(matches!(second, MetadataDbError::Database(_)));
            assert_eq!(first.to_string(), second.to_string());
        });
        assert!(stores.registry.state.lock().slots.is_empty());
        assert_eq!(budget.reserved_bytes(), 0);
        std::fs::remove_dir(&path).unwrap();

        let aids = stores.get(id).unwrap().aids().unwrap().read_txn().unwrap();
        assert!(matches!(
            stores.get(ids[1]),
            Err(MetadataDbError::Admission(StoreAdmission::Saturated { .. }))
        ));
        assert!(stores.open_store(id).is_some());
        assert_eq!(budget.reserved_bytes(), PAIR_BYTES);
        drop(aids);

        let writer = stores.get(id).unwrap().write_txn().unwrap();
        assert_eq!(budget.reserved_bytes(), PAIR_BYTES);
        assert!(matches!(
            stores.get_until(ids[1], within(std::time::Duration::from_millis(20))),
            Err(MetadataDbError::Admission(StoreAdmission::Deadline { .. }))
        ));
        assert!(matches!(
            stores.registry.state.lock().slots.get(&id),
            Some(StoreSlot::Closing { remaining: 1 })
        ));
        assert_eq!(budget.reserved_bytes(), CACHE_BYTES);

        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let resolver = &stores;
            scope.spawn(move || {
                tx.send(resolver.get(id)).unwrap();
            });
            let pending = rx.recv_timeout(std::time::Duration::from_millis(50));
            writer.commit().unwrap();
            assert!(matches!(
                pending,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ));
            assert!(rx
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
                .is_ok());
        });
        assert_eq!(budget.reserved_bytes(), PAIR_BYTES);

        let path = stores.namespace_paths(ids[1]).unwrap().aids_cache();
        std::fs::create_dir_all(path).unwrap();
        let cold = stores.get(ids[1]).unwrap();
        assert!(cold.aids().is_none());
        assert_eq!(budget.reserved_bytes(), CACHE_BYTES);
    }

    /// A shard holding one interned tenant per name, with that tenant's
    /// directories on disk.
    ///
    /// Returns the guard alongside the handle: redb holds the file open, so the
    /// `TempDir` must outlive the store rather than being leaked. The ids come
    /// back because the registry allocates them, and a tenant without a
    /// registry row has no name to address key material by.
    ///
    /// Keyless, as a resolver with no factory attached is. The key-source tests
    /// below attach one.
    fn shard(
        names: &[&str],
    ) -> (
        tempfile::TempDir,
        NamespaceStores,
        SharedMetadataDb,
        Vec<NamespaceId>,
    ) {
        let dir = tempfile::tempdir().expect("tempdir");
        let shared = Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).expect("open"));
        let mut ids = Vec::with_capacity(names.len());
        {
            let wtxn = shared.write_txn().expect("registry txn");
            for name in names {
                ids.push(
                    brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 1)
                        .expect("intern"),
                );
            }
            wtxn.commit().expect("registry commit");
        }
        let bounds = brain_core::bounds::MachineBounds {
            open_namespace_stores_per_shard: names.len() + 1,
            ..Default::default()
        };
        let partition = NamespaceStorePartition::new(MemoryBudget::from_sensed(None), &bounds);
        let stores = NamespaceStores::new(Arc::clone(&shared), dir.path().to_path_buf())
            .with_admission(partition);
        (dir, stores, shared, ids)
    }

    /// Every write in a namespace store seals under that store's key sources,
    /// so a resolver that opens one without attaching them hands back a store
    /// that cannot write. Asserted on both halves of the key tree, because a
    /// store with one and not the other provisions a space it then cannot write
    /// an entity into.
    #[test]
    fn a_namespace_store_is_opened_with_both_halves_of_its_key_tree_attached() {
        let (_dir, stores, _shared, ids) = shard(&["acme"]);
        let stores = stores.with_key_sources(Arc::new(FixtureKeySources));
        let store = stores.get(ids[0]).expect("open acme");

        assert!(
            store
                .entity_keys(brain_metadata::RowScope::new(
                    ids[0],
                    brain_core::SpaceId::default()
                ))
                .is_ok(),
            "no entity key source: every name tag and every mention seal refuses"
        );
        assert!(
            store
                .space_keys()
                .mint_space_key("1", "default")
                .expect("a mint reaches the attached source"),
            "no space key source: no space is provisioned, so no write has a space to land in"
        );
    }

    /// A resolver with no factory refuses rather than defaulting. The failure
    /// has to be a refusal at the key boundary and not an invented key: a name
    /// tag is only an index key for as long as every write in the space
    /// computes the same one, so a store that guessed would corrupt the index
    /// it was writing.
    #[test]
    fn a_store_opened_without_key_sources_refuses_every_write() {
        let (_dir, stores, _shared, ids) = shard(&["acme"]);
        assert!(!stores.has_key_sources());
        let store = stores.get(ids[0]).expect("open acme");

        assert!(
            store
                .entity_keys(brain_metadata::RowScope::new(
                    ids[0],
                    brain_core::SpaceId::default()
                ))
                .is_err(),
            "a keyless store must refuse to compute a tag, not compute a wrong one"
        );
        assert!(
            store.space_keys().mint_space_key("1", "default").is_err(),
            "a keyless store must mint no space key"
        );
    }

    /// Key sources are resolved per namespace under that namespace's storage
    /// ADDRESS, so one tenant's store is never handed another tenant's
    /// sources — including a tenant on another shard holding the same interned
    /// id, whose address its own shard's catalog allocated.
    #[test]
    fn each_namespace_is_keyed_under_its_own_address() {
        #[derive(Debug, Default)]
        struct Recording {
            asked: std::sync::Mutex<Vec<String>>,
        }
        impl NamespaceKeySources for Recording {
            fn key_sources(
                &self,
                namespace: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                self.asked
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(namespace.uuid().to_string());
                FixtureKeySources.key_sources(namespace)
            }
        }

        let (_dir, stores, _shared, ids) = shard(&["acme", "globex"]);
        let recorder = Arc::new(Recording::default());
        let stores = stores.with_key_sources(Arc::clone(&recorder) as Arc<dyn NamespaceKeySources>);

        let _ = stores.get(ids[0]).expect("open acme");
        let _ = stores.get(ids[1]).expect("open globex");
        // Cached, so no second ask.
        let _ = stores.get(ids[0]).expect("reopen acme");

        let asked = recorder
            .asked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let expected: Vec<String> = ids
            .iter()
            .map(|id| {
                stores
                    .namespace_paths(*id)
                    .expect("address")
                    .uuid()
                    .to_string()
            })
            .collect();
        assert_eq!(
            asked, expected,
            "one ask per namespace, each under its own address"
        );
        assert_ne!(asked[0], asked[1], "and no two namespaces share one");
    }

    /// A namespace the registry cannot name is still addressed by something no
    /// other namespace holds.
    ///
    /// The interned id is allocated per shard and repeats in every other one,
    /// so it never addresses deployment-wide key material. The shard catalog's
    /// address does, and it exists whether or not the registry has a row — so
    /// a store with no registry row opens keyed to a tree of its own rather
    /// than sharing a neighbour's.
    #[test]
    fn a_namespace_with_no_registry_row_is_keyed_under_an_address_of_its_own() {
        #[derive(Debug, Default)]
        struct Recording {
            asked: std::sync::Mutex<Vec<String>>,
        }
        impl NamespaceKeySources for Recording {
            fn key_sources(
                &self,
                namespace: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                self.asked
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push(namespace.uuid().to_string());
                FixtureKeySources.key_sources(namespace)
            }
        }

        let (_dir, stores, _shared, ids) = shard(&["acme"]);
        let recorder = Arc::new(Recording::default());
        let stores = stores.with_key_sources(Arc::clone(&recorder) as Arc<dyn NamespaceKeySources>);

        let _ = stores.get(ids[0]).expect("open acme");
        let _ = stores
            .get(NamespaceId::from(4_242u32))
            .expect("the store still opens");

        let asked = recorder
            .asked
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        assert_eq!(asked.len(), 2, "one ask per namespace");
        assert_ne!(
            asked[0], asked[1],
            "a namespace with no registry row must not be handed another's key tree"
        );
    }

    /// A factory that cannot produce a namespace's sources leaves the store
    /// keyless, which refuses. It must not fall through to another namespace's
    /// sources and must not invent one.
    #[test]
    fn a_key_source_failure_leaves_the_store_refusing_rather_than_writing_blind() {
        #[derive(Debug)]
        struct Unavailable;
        impl NamespaceKeySources for Unavailable {
            fn key_sources(
                &self,
                namespace: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                Err(NamespaceKeyError::new(
                    &namespace.uuid().to_string(),
                    "no keystore in this test",
                ))
            }
        }

        let (_dir, stores, _shared, ids) = shard(&["acme"]);
        let stores = stores.with_key_sources(Arc::new(Unavailable));
        let store = stores.get(ids[0]).expect("the store still opens");

        assert!(store
            .entity_keys(brain_metadata::RowScope::new(
                ids[0],
                brain_core::SpaceId::default()
            ))
            .is_err());
        assert!(store.space_keys().mint_space_key("1", "default").is_err());
    }

    /// Two namespaces resolve to two different databases. This is the whole
    /// point of the type: if it ever passes by resolving both to one handle,
    /// every tenant-scoped read in the tree is reading a shared store.
    #[test]
    fn two_namespaces_resolve_to_two_different_databases() {
        let (_dir, stores, _shared, ids) = shard(&["acme", "globex"]);
        let one = stores.get(ids[0]).expect("open acme");
        let two = stores.get(ids[1]).expect("open globex");
        assert!(
            !Arc::ptr_eq(&one, &two),
            "two namespaces must not share one database"
        );
        assert_ne!(one.path(), two.path(), "each namespace owns its own file");
    }

    /// Resolving the same namespace twice reuses the open database rather than
    /// opening the file again — redb would refuse the second open.
    #[test]
    fn resolving_a_namespace_twice_reuses_the_open_database() {
        let (_dir, stores, _shared, ids) = shard(&["acme"]);
        let first = stores.get(ids[0]).expect("open");
        let second = stores.get(ids[0]).expect("reopen");
        assert!(Arc::ptr_eq(&first, &second));
    }

    /// The shard-level accessor is a different database from any tenant's — it
    /// holds the registry, which cannot live inside the thing it resolves.
    #[test]
    fn the_shared_store_is_not_any_namespaces_store() {
        let (_dir, stores, shared, ids) = shard(&["acme"]);
        let tenant = stores.get(ids[0]).expect("open");
        assert!(Arc::ptr_eq(stores.shared(), &shared));
        assert!(!Arc::ptr_eq(&tenant, &shared));
    }

    #[test]
    fn a_sweep_uses_only_open_stores_even_without_the_catalog_file() {
        let (dir, stores, shared, ids) = shard(&["acme", "globex", "initech"]);
        let opened = stores.get(ids[0]).unwrap();
        let targets = stores.sweep_targets();
        assert_eq!(targets.len(), 1);
        assert!(Arc::ptr_eq(&targets[0], &opened));
        // The reserved system namespace is never cataloged, so it is never
        // among the cataloged-but-unopened namespaces.
        assert_eq!(stores.unopened(), [ids[1], ids[2]]);

        let second = stores.get(ids[1]).unwrap();
        let system = stores.get(NamespaceId::SYSTEM).unwrap();
        let catalog = brain_storage::ShardPaths::at(dir.path()).namespace_catalog();
        std::fs::remove_file(catalog).unwrap();
        let targets = stores.sweep_targets();
        assert_eq!(targets.len(), 3);
        assert!(Arc::ptr_eq(&targets[0], &system));
        assert!(Arc::ptr_eq(&targets[1], &opened));
        assert!(Arc::ptr_eq(&targets[2], &second));
        assert!(targets.iter().all(|target| !Arc::ptr_eq(target, &shared)));
    }

    #[test]
    fn concurrent_first_access_returns_the_same_store() {
        let (_dir, stores, _shared, ids) = shard(&["acme"]);
        let namespace = ids[0];
        let start = std::sync::Barrier::new(4);
        let opened = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        stores.get(namespace).unwrap()
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert!(opened.iter().all(|store| Arc::ptr_eq(store, &opened[0])));
    }

    #[test]
    fn an_open_namespace_sweep_never_races_first_access() {
        use std::thread;
        use std::time::{Duration, Instant};

        let names: Vec<_> = (0..32).map(|index| format!("tenant-{index}")).collect();
        let names: Vec<_> = names.iter().map(String::as_str).collect();
        let (_dir, stores, _shared, ids) = shard(&names);

        for namespace in ids {
            let lookup = || stores.next_open_namespace(Bound::Included(namespace), namespace);
            assert!(
                lookup().is_none(),
                "a cataloged directory alone does not publish a store"
            );

            let opened = thread::scope(|scope| {
                let first_access = scope.spawn(|| stores.get(namespace));
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    let _ = lookup();
                    if first_access.is_finished() {
                        break;
                    }
                    assert!(Instant::now() < deadline, "first access did not finish");
                }
                first_access.join().expect("first access panicked")
            })
            .expect("first access can open the store during a sweep");

            let (published_id, published, paths) =
                lookup().expect("first access publishes the store");
            assert_eq!(published_id, namespace);
            assert!(Arc::ptr_eq(&opened, &published));
            assert_eq!(opened.path(), paths.metadata_db().as_path());
        }
    }

    #[test]
    fn first_access_of_another_namespace_is_not_blocked_by_an_open() {
        use std::sync::{mpsc, Barrier};
        use std::time::Duration;

        struct BlockOn {
            blocked: Option<brain_storage::NamespacePaths>,
            entered: Barrier,
            release: Barrier,
        }
        impl NamespaceKeySources for BlockOn {
            fn key_sources(
                &self,
                namespace: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                if self.blocked.as_ref().map(|paths| paths.uuid()) == Some(namespace.uuid()) {
                    self.entered.wait();
                    self.release.wait();
                }
                FixtureKeySources.key_sources(namespace)
            }
        }

        let (_dir, stores, _shared, ids) = shard(&["acme", "globex"]);
        let blocked = stores.catalog().resolve(ids[0]).expect("resolve acme");
        let gate = Arc::new(BlockOn {
            blocked: Some(blocked),
            entered: Barrier::new(2),
            release: Barrier::new(2),
        });
        let stores = stores.with_key_sources(Arc::clone(&gate) as Arc<dyn NamespaceKeySources>);

        std::thread::scope(|scope| {
            let acme = scope.spawn(|| stores.get(ids[0]));
            gate.entered.wait();
            let (done, other) = mpsc::channel();
            let (stores, globex_id) = (&stores, ids[1]);
            let globex = scope.spawn(move || {
                let opened = stores.get(globex_id);
                done.send(()).expect("receiver alive");
                opened
            });
            let globex_returned = other.recv_timeout(Duration::from_secs(10)).is_ok();
            gate.release.wait();
            assert!(
                globex_returned,
                "another namespace waited on an unrelated open"
            );
            let acme = acme.join().expect("acme thread").expect("open acme");
            let globex = globex.join().expect("globex thread").expect("open globex");
            assert!(!Arc::ptr_eq(&acme, &globex));
        });
    }

    #[test]
    fn a_failed_open_is_retried() {
        let (_dir, stores, _shared, ids) = shard(&["acme"]);
        let paths = stores.catalog().resolve(ids[0]).expect("resolve acme");
        let dir = paths
            .metadata_db()
            .parent()
            .expect("namespace dir")
            .to_path_buf();
        std::fs::create_dir_all(dir.parent().expect("ns root")).expect("namespace root");
        std::fs::write(&dir, b"not a directory").expect("block namespace dir");
        assert!(
            stores.get(ids[0]).is_err(),
            "a blocked directory refuses the open"
        );
        assert!(
            stores.open_store(ids[0]).is_none(),
            "a failed open publishes nothing"
        );

        std::fs::remove_file(&dir).expect("unblock namespace dir");
        stores.get(ids[0]).expect("the next caller opens afresh");
    }

    /// A namespace the shard has never seen gets its own empty store — never
    /// the shard store, and never another namespace's. This is the invariant
    /// the type exists for: the failure mode worth preventing is answering out
    /// of someone else's database, not refusing an unknown id.
    #[test]
    fn an_unseen_namespace_gets_its_own_store_not_someone_elses() {
        let (_dir, stores, shared, ids) = shard(&["acme"]);
        let known = stores.get(ids[0]).expect("open acme");
        let unseen = stores
            .get(NamespaceId::from(u32::MAX))
            .expect("an authenticated namespace always has a store");
        assert!(
            !Arc::ptr_eq(&unseen, &shared),
            "an unseen namespace must not be served the shard store"
        );
        assert!(
            !Arc::ptr_eq(&unseen, &known),
            "an unseen namespace must not be served another namespace's store"
        );
        assert_ne!(unseen.path(), known.path());
    }
}
