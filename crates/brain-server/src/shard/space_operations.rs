//! Shard-owned access to authenticated space generations: every read and
//! write names its (namespace, space) and goes through that space's slot in
//! the shard's registry.

#![deny(clippy::await_holding_lock)]

use std::collections::{BTreeMap, HashMap};
use std::num::{NonZeroU64, NonZeroUsize};
#[cfg(feature = "wal-crash-test-hooks")]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use crate::machine::{SchemaResourceLimits, SchemaShardBudget, StatsScanExecutor};
use crate::network::auth::AuthStore;
use brain_core::derivation_timing::{Outcome as TimingOutcome, Sample as StageSample};
use brain_core::{MemoryId, NamespaceId, RequestId, SessionId, SpaceId, StatementId, TrustTier};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::settlement_observations::capture;
use brain_metadata::space_schema::SystemSchemaBaseline;
use brain_metadata::tables::memory::MemorySubject;
use brain_metadata::{
    complete_lexical_change, fail_lexical_change, pending_lexical_changes, LexicalChangeFailure,
    LexicalSubject, PendingLexicalChange, PlacementState, SpacePlacement, SpacePlacements,
    SpaceSummaries, SpaceSummary, SpaceWork, Stage, MAX_LEXICAL_PUBLICATION_ATTEMPTS,
};
use brain_ops::dispatch::blocking_storage;
use brain_ops::handlers::list_page::{page_limit, space_cursor, SpaceFilter};
use brain_ops::handlers::txn::{TxnAuthority, TxnRequestScope};
use brain_ops::index::text_indexer::memory::{
    MemoryDocument, MemoryLexicalBatch, MemoryLexicalDelta,
};
use brain_ops::index::text_indexer::statement::{
    StatementPublicationError, StatementTextBatch, TrackedPublication,
};
use brain_ops::index::text_indexer::{project_lexical_subject, LexicalChange, LexicalUpdates};
use brain_ops::writer::{ChannelWalSink, WalSinkError};
use brain_ops::{OpError, RedbCommittedWatermark, RequestCaller};
use brain_planner::executor::context::NamespaceStores;
#[cfg(test)]
use brain_planner::executor::context::StoreGate;
use brain_planner::executor::{PinnedRecordsSnapshot, ResidentSpaceRead};
use brain_planner::executor::{VectorAccessCosts, VectorBudget};
use brain_planner::query::RecallTarget;
use brain_protocol::envelope::response::{SpaceView, TxnAbortResponse};
use brain_protocol::{
    SpaceDeleteRequest, SpaceDeleteResponse, SpaceListRequest, SpaceListResponse, TxnBeginRequest,
    TxnBeginResponse, SPACE_LIST_MAX_LIMIT, SPACE_LIST_MAX_SCAN,
};
use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
use brain_storage::wal::{DurableLsn, Lsn};
use brain_storage::SpaceIdentity;
use brain_workers::workers::DerivationMemberOutcome;
use parking_lot::Mutex;
use redb::ReadableTable;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
#[cfg(test)]
use {
    brain_core::{EntityId, ExtractorId, StatementKind, SubjectId},
    brain_metadata::GenerationRootKeys,
    brain_ops::write::{Phase, SpaceEncodeIntent},
    brain_protocol::envelope::response::ResponseBody,
    brain_protocol::{EncodeRequest, MemoryInspectRequest, WaitMode},
    brain_storage::wal::payload::SpaceEncodePayload,
    std::sync::atomic::Ordering,
};

use super::keys::KeystoreKeySources;
use super::space_recovery::ReconciledSpaceWal;

mod adapters;
mod admin;
mod backlog;
mod commit_clock;
mod consolidation;
mod create;
mod custody;
mod derivation;
mod derivation_events;
mod derivation_timing;
mod derived_index;
mod derived_reads;
mod derived_statement_index;
mod disk_ivf_build;
mod edit;
mod encode;
mod erasure;
mod errors;
mod flow;
mod history_expiry;
mod hype_entities;
mod ivf_files;
mod key_rotation;
mod lexical_publisher;
mod maintenance_refusal;
mod memory_ann_build;
mod memory_vectors;
mod payload_keys;
mod reads;
mod reasoning;
mod recall_stages;
mod reclaim;
mod registry;
pub use registry::SlotRead;
mod retire;
mod schema;
mod session;
mod statement_vectors;
mod stats_rebuild;
mod term_summary_build;
#[cfg(test)]
mod tests;
mod transaction;
mod usage;
mod write_group;
mod write_pipeline;
mod writes;
#[cfg(test)]
pub use tests::{published_encode_fixture, spawn_fixture_shard};

pub use adapters::SpaceDerivationAdapter;
pub use admin::{BackfillWrite, SpaceRequeueOutcome, SpaceRequeueReport};
pub use backlog::SpaceDerivationBacklog;
pub use consolidation::{ConsolidatedSummary, ConsolidationCommit};
pub use custody::{CustodyCache, CustodyError, CustodyOpenError, NamespaceCustody};
pub use derived_statement_index::{PendingStatementVectors, StatementVectorsWrite};
#[cfg(test)]
pub use edit::edit_record;
pub use edit::{edit_of_record, edit_record_header, EditRecordError, EditRecordHeader};
pub use erasure::{
    ErasedGeneration, KeyDestruction, SpaceSubjectEraseOutcome, SpaceSubjectErasure,
    SubjectEraseError, SubjectErasure,
};
use errors::{owner_faulted, space_retiring, unavailable, use_refusal};
pub use key_rotation::{
    logged_rotation, settle_opened_generation, GenerationKeyCustody, KeyRotation,
};
pub use payload_keys::PayloadKeys;
#[cfg(test)]
use reads::RecallCancellation;
pub use registry::RegistryBounds;
pub use registry::RegistrySample;
pub use registry::SlotKey;
pub use registry::SyncedFault;
use registry::{
    EventCursorBinding, ForegroundOrder, JobClass, LaneWait, LaneWork, PublishedRead, Slot,
    SlotFault, SlotReadError, SlotSource, SpaceRegistry, SpaceWorkHints,
};
use retire::RetireJob;
pub use statement_vectors::{
    StatementVectorDirectory, StatementVectorSettings, StatementVectorShard,
};
#[cfg(test)]
use transaction::transaction_authority;
pub use usage::usage_batch_of_record;
use write_group::WriteGroup;
use writes::{Effect, LaneCtx, LaneReply, PendingWrite, SlotJob, SlotWrite, Staged, WriteEnv};

/// Query admits a reader for a query and counts one read.
/// Authority validates the transaction and leaves read counters unchanged.
#[derive(Clone, Copy)]
pub enum TransactionReaderPurpose {
    Query,
    Authority,
}

/// The original AUTH credential used to check revocation of an event view.
pub struct RecallCredential {
    store: Arc<AuthStore>,
    key_hash: [u8; 32],
}

impl RecallCredential {
    pub fn new(store: Arc<AuthStore>, key_hash: [u8; 32]) -> Self {
        Self { store, key_hash }
    }
}

/// The maximum number of timeline candidates visited by one list page.
#[derive(Clone, Copy, Debug)]
pub struct ListVisitBudget(NonZeroUsize);

impl ListVisitBudget {
    pub fn new(visits: NonZeroUsize) -> Self {
        Self(visits)
    }
}

/// The shard's space registry and the services its lanes write through.
pub struct SpaceOperations {
    stores: NamespaceStores,
    registry: Arc<SpaceRegistry<LaneJob>>,
    stats: Arc<stats_rebuild::StatsRebuildSlots>,
    lexical_publisher: Arc<lexical_publisher::LexicalPublisher>,
    term_summary_builds: Arc<term_summary_build::TermSummaryBuilds>,
    wal: Arc<ChannelWalSink>,
    watermark: RedbCommittedWatermark,
    lexical: LexicalUpdates,
    events: Arc<brain_ops::EventBus>,
    hints: SpaceWorkHints,
    statement_vectors: Option<Arc<StatementVectorShard>>,
    derivation_backlog: SpaceDerivationBacklog,
    flow: Arc<flow::ProcessingFlow>,
    derivation_timing: derivation_timing::DerivationTiming,
    schema_admission: Option<SchemaAdmission>,
    recall_accesses: usage::RecallAccesses,
    memory_inspect_max_rows: brain_ops::memory_artifact::InspectPageLimit,
    forget_grace: ForgetGrace,
    list_visit_budget: ListVisitBudget,
    recall_stages: recall_stages::RecallStageCosts,
    /// The measured costs of the memory-vector lane, one record per shard:
    /// every recall the shard plans reads them and every lane it carries
    /// out adds to them.
    vector_costs: Arc<VectorAccessCosts>,
    /// The shard's shared bytes for resident vector indexes and decoded chunks.
    vector_budget: Arc<VectorBudget>,
    disk_ivf_build_seat: Arc<Semaphore>,
    #[cfg(test)]
    disk_ivf_publication_hook: Option<disk_ivf_build::PublicationHook>,
    /// The recall fraction disk IVF probes are planned and their builds calibrated to reach.
    ivf_recall_target: RecallTarget,
    /// Threads one memory ANN build step codes and links its rows on: the shard's share of
    /// the machine's cores, the lanes its blocking pool keeps however idle it is.
    ann_build_workers: NonZeroUsize,
    #[cfg(feature = "wal-crash-test-hooks")]
    wal_sync_marker: Option<PathBuf>,
    #[cfg(test)]
    stops_before_lexical_publication: bool,
    /// Lexical publication steps the lane refuses as expired before running
    /// them, as a lane queued past their deadline refuses them.
    #[cfg(test)]
    expired_lexical_steps: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    stops_before_statement_visibility_ack: bool,
    /// Ends every disk probe's share once its chunk round is read.
    #[cfg(test)]
    ends_disk_probe_share_after_lists: bool,
}

/// Every published generation is observed by its statistics rebuild and by
/// the recovery of its open lexical publications.
struct GenerationObservers {
    stats: stats_rebuild::StatsGenerationHooks,
    lexical: Arc<lexical_publisher::LexicalPublisher>,
}

impl registry::GenerationHooks<LaneJob> for GenerationObservers {
    fn admitted(&self, key: SlotKey, identity: registry::ResidentIdentity<LaneJob>) {
        self.lexical.admitted(key, identity.clone());
        self.stats.admitted(key, identity);
    }

    fn withdrawn(&self, identity: SpaceIdentity) {
        self.lexical.withdrawn(identity);
        self.stats.withdrawn(identity);
    }
}

/// A shard's shared admission for schema mutation, snapshots and rebuild pages.
struct SchemaAdmission {
    budget: SchemaShardBudget,
    validation: Arc<Semaphore>,
}

/// Retains the preparation charge until the caller disposes of its result.
pub struct SchemaPreparation {
    _seat: OwnedSemaphorePermit,
    _memory: brain_core::CacheGrant,
}

impl SchemaAdmission {
    fn new(budget: SchemaShardBudget) -> Self {
        let validation = Arc::new(Semaphore::new(budget.validation_slots().get()));
        Self { budget, validation }
    }

    async fn prepare<T: Send + 'static>(
        &self,
        deadline: Instant,
        work: impl FnOnce(SchemaResourceLimits, &Arc<SystemSchemaBaseline>, Instant) -> Result<T, OpError>
            + Send
            + 'static,
    ) -> Result<(T, SchemaPreparation), OpError> {
        check_schema_deadline(deadline)?;
        let seat = Arc::clone(&self.validation)
            .try_acquire_owned()
            .map_err(|_| OpError::Overloaded("schema validation is at capacity".into()))?;
        let memory = self
            .budget
            .reserve_preparation()
            .map_err(|error| OpError::Overloaded(error.to_string()))?;
        let admission = SchemaPreparation {
            _seat: seat,
            _memory: memory,
        };
        let limits = self.budget.limits();
        let baseline = Arc::clone(self.budget.baseline());
        blocking_storage(move || {
            check_schema_deadline(deadline)?;
            let result = work(limits, baseline.compiled(), deadline);
            check_schema_deadline(deadline)?;
            Ok((result?, admission))
        })
        .await
    }
}

fn check_schema_deadline(deadline: Instant) -> Result<(), OpError> {
    if Instant::now() >= deadline {
        return Err(OpError::Overloaded(
            "schema preparation deadline elapsed".into(),
        ));
    }
    Ok(())
}

/// Content facts prepared before embedding or memory identifier allocation.
#[derive(Clone, Copy)]
pub struct ContentHitQuery {
    identity: brain_storage::SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    content_hash: [u8; 32],
    session_id: SessionId,
    subject: Option<MemorySubject>,
    tier: TrustTier,
    has_active_schema: bool,
}

#[cfg(test)]
pub struct ContentHitQueryInput {
    pub identity: brain_storage::SpaceIdentity,
    pub namespace: NamespaceId,
    pub request_id: RequestId,
    pub request_digest: [u8; 32],
    pub content_hash: [u8; 32],
    pub session_id: SessionId,
    pub subject: Option<MemorySubject>,
    pub tier: TrustTier,
    pub has_active_schema: bool,
}

impl SpaceOperations {
    pub fn extraction_input(&self) -> flume::Receiver<()> {
        self.hints.extraction_input()
    }

    pub fn memory_vector_input(&self) -> flume::Receiver<()> {
        self.hints.memory_vector_input()
    }

    pub fn statement_vector_input(&self) -> flume::Receiver<()> {
        self.hints.statement_vector_input()
    }

    pub fn with_statement_vectors(mut self, shard: Option<Arc<StatementVectorShard>>) -> Self {
        self.statement_vectors = shard;
        self
    }

    pub fn statement_vector_settings(&self) -> Option<StatementVectorSettings> {
        self.statement_vectors
            .as_ref()
            .map(|shard| shard.settings())
    }

    pub fn request_statement_warm(&self, key: SlotKey) {
        if let Some(shard) = &self.statement_vectors {
            if shard.wake().post(key) {
                self.hints.signal_statement_vectors();
            }
        }
    }

    pub fn statement_warm_requests(&self, limit: NonZeroUsize) -> Vec<SlotKey> {
        self.statement_vectors
            .as_ref()
            .map_or_else(Vec::new, |shard| shard.wake().take(limit))
    }

    pub fn link_input(&self) -> flume::Receiver<()> {
        self.hints.link_input()
    }

    /// Track the post-ack work a replay on the running shard marked durably,
    /// and wake the worker that drains each kind.
    pub fn track_replayed_work(
        &self,
        work: impl IntoIterator<Item = (SlotKey, SpaceWork)>,
    ) -> Result<(), OpError> {
        let at_unix_nanos = now_unix_nanos()?;
        for (key, kind) in work {
            self.hints.mark(&self.stores, key, kind, at_unix_nanos)?;
            match kind {
                SpaceWork::Links => self.hints.signal_links(),
                SpaceWork::MemoryVectors => self.hints.signal_memory_vectors(),
                SpaceWork::StatementVectors => self.hints.signal_statement_vectors(),
                SpaceWork::Derivation | SpaceWork::EntityVectors | SpaceWork::Consolidation => {
                    self.hints.signal_extraction()
                }
            }
        }
        Ok(())
    }

    /// The shard's space operations, its registry sized for one shard that
    /// dispatches the deployment's requests per shard.
    #[cfg(test)]
    pub fn new(
        stores: NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
    ) -> Result<Self, OpError> {
        let machine = brain_core::bounds::active();
        Self::build(
            stores,
            custody,
            wal,
            watermark,
            RegistryBounds::for_shard(machine, machine.requests_per_shard),
            None,
            Default::default(),
            None,
            None,
        )
    }

    /// The shard's space operations, its registry sized by `bounds`. With a
    /// reconciliation proof, every generation is checked against, and
    /// repaired up to, the WAL prefix it reconciled before it serves.
    #[cfg(test)]
    #[expect(clippy::too_many_arguments)]
    pub fn with_bounds(
        stores: NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
        bounds: RegistryBounds,
        reconciled: Option<ReconciledSpaceWal>,
        lexical_repair_faults: HashMap<SpaceIdentity, String>,
        stats_scans: Arc<StatsScanExecutor>,
        gate: Option<Arc<dyn StoreGate>>,
    ) -> Result<Self, OpError> {
        Self::build(
            stores,
            custody,
            wal,
            watermark,
            bounds,
            reconciled,
            lexical_repair_faults,
            Some(stats_scans),
            gate,
        )
    }

    #[cfg(test)]
    #[expect(clippy::too_many_arguments)]
    fn build(
        stores: NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
        bounds: RegistryBounds,
        reconciled: Option<ReconciledSpaceWal>,
        lexical_repair_faults: HashMap<SpaceIdentity, String>,
        stats_scans: Option<Arc<StatsScanExecutor>>,
        gate: Option<Arc<dyn StoreGate>>,
    ) -> Result<Self, OpError> {
        let cache = CustodyCache::new(custody);
        let cache = match gate {
            Some(gate) => cache.with_gate(gate),
            None => cache,
        };
        Self::with_shared_custody(
            stores,
            Arc::new(cache),
            wal,
            watermark,
            bounds,
            reconciled,
            lexical_repair_faults,
            stats_scans,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn with_shared_custody(
        stores: NamespaceStores,
        cache: Arc<CustodyCache>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
        bounds: RegistryBounds,
        reconciled: Option<ReconciledSpaceWal>,
        lexical_repair_faults: HashMap<SpaceIdentity, String>,
        stats_scans: impl Into<Option<Arc<StatsScanExecutor>>>,
    ) -> Result<Self, OpError> {
        let source = SlotSource::new(stores.clone(), watermark.clone())
            .with_lexical_repair_faults(lexical_repair_faults);
        let source = match reconciled {
            Some(proof) => source.with_reconciled_wal(proof),
            None => source,
        };
        let flow = Arc::new(flow::ProcessingFlow::on_volume(
            stores.catalog().shard_root().to_path_buf(),
            flow::DEFAULT_WRITE_FLOW_WAIT,
        ));
        let hooks = Arc::new(stats_rebuild::StatsRebuildSlots::new(bounds.max_resident()));
        hooks.set_executor(stats_scans.into());
        let lexical_publisher = Arc::new(lexical_publisher::LexicalPublisher::new(
            bounds.max_resident(),
        ));
        let registry = SpaceRegistry::new(
            source,
            cache,
            bounds,
            Arc::new(GenerationObservers {
                stats: stats_rebuild::StatsGenerationHooks::new(hooks.clone()),
                lexical: Arc::clone(&lexical_publisher),
            }),
        )?;
        let vector_budget =
            VectorBudget::new(brain_core::bounds::active().space_graph_cache_bytes_per_store);
        let ivf_recall_target = crate::config::MemoryConfig::default().ivf_recall_target();
        Ok(Self {
            stores,
            registry: Arc::new(registry),
            stats: hooks,
            lexical_publisher,
            term_summary_builds: Arc::new(term_summary_build::TermSummaryBuilds::new(
                bounds.max_resident(),
            )),
            wal,
            watermark,
            lexical: LexicalUpdates::default(),
            events: Arc::new(brain_ops::EventBus::default()),
            hints: SpaceWorkHints::new(),
            statement_vectors: None,
            derivation_backlog: SpaceDerivationBacklog::default(),
            flow,
            derivation_timing: derivation_timing::DerivationTiming::new(
                brain_core::bounds::active().requests_per_shard,
            ),
            schema_admission: None,
            recall_accesses: usage::RecallAccesses::default(),
            memory_inspect_max_rows: Default::default(),
            forget_grace: ForgetGrace::DEFAULT,
            list_visit_budget: ListVisitBudget::new(
                crate::config::MemoryConfig::default().list_visit_budget(),
            ),
            recall_stages: recall_stages::RecallStageCosts::default(),
            vector_costs: Arc::new(VectorAccessCosts::with_budget(
                Arc::clone(&vector_budget),
                ivf_recall_target,
            )),
            vector_budget,
            disk_ivf_build_seat: Arc::new(Semaphore::new(1)),
            #[cfg(test)]
            disk_ivf_publication_hook: None,
            ivf_recall_target,
            ann_build_workers: NonZeroUsize::new(
                brain_core::bounds::active().blocking_lanes().min(),
            )
            .unwrap_or(NonZeroUsize::MIN),
            #[cfg(feature = "wal-crash-test-hooks")]
            wal_sync_marker: None,
            #[cfg(test)]
            stops_before_lexical_publication: false,
            #[cfg(test)]
            expired_lexical_steps: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            stops_before_statement_visibility_ack: false,
            #[cfg(test)]
            ends_disk_probe_share_after_lists: false,
        })
    }

    pub fn observe_consolidation(
        &self,
        target: brain_workers::workers::SpaceDerivationTarget,
        memory: MemoryId,
        sample: StageSample,
    ) {
        if let Ok(key) = SlotKey::new(target.namespace(), target.space()) {
            self.derivation_timing.consolidation(key, memory, sample);
        }
    }

    pub fn with_memory_inspect_max_rows(
        mut self,
        maximum: brain_ops::memory_artifact::InspectPageLimit,
    ) -> Self {
        self.memory_inspect_max_rows = maximum;
        self
    }

    pub fn with_schema_budget(mut self, budget: SchemaShardBudget) -> Self {
        self.schema_admission = Some(SchemaAdmission::new(budget));
        self
    }

    #[cfg(feature = "wal-crash-test-hooks")]
    pub fn with_wal_sync_marker(mut self, marker: Option<PathBuf>) -> Self {
        self.wal_sync_marker = marker;
        self
    }

    /// Grants the machine's per-shard index-memory share to the vector budget.
    pub fn with_vector_budget(mut self, bytes: u64) -> Self {
        self.vector_budget = VectorBudget::new(bytes);
        self.vector_costs = Arc::new(VectorAccessCosts::with_budget(
            Arc::clone(&self.vector_budget),
            self.ivf_recall_target,
        ));
        self
    }

    /// Plans disk IVF probes, and calibrates their builds, for `target`. The shard sets it
    /// from `[memory] ivf_recall_target`.
    pub fn with_ivf_recall_target(mut self, target: RecallTarget) -> Self {
        self.ivf_recall_target = target;
        self.vector_costs = Arc::new(VectorAccessCosts::with_budget(
            Arc::clone(&self.vector_budget),
            target,
        ));
        self
    }

    pub fn with_list_visit_budget(mut self, budget: ListVisitBudget) -> Self {
        self.list_visit_budget = budget;
        self
    }

    /// Admin restore admits a soft-forgotten memory until its tombstone time
    /// plus this grace. The shard sets it from `[memory] forget_grace`.
    pub fn with_forget_grace(mut self, forget_grace: ForgetGrace) -> Self {
        self.forget_grace = forget_grace;
        self
    }

    /// Share the pinned reader cache with inspection and generation withdrawal.
    pub fn with_lexical_reader(self, reader: Arc<dyn brain_index::LexicalRetriever>) -> Self {
        self.registry.install_lexical_reader(reader);
        self
    }

    /// Publish a lane's lexical changes after its records commit.
    pub fn with_lexical_updates(mut self, lexical: LexicalUpdates) -> Self {
        self.lexical = lexical;
        self
    }

    /// The shard's subscribe event bus. Every edit a lane applies publishes
    /// its event on it after its records commit.
    pub fn with_events(mut self, events: Arc<brain_ops::EventBus>) -> Self {
        self.events = events;
        self
    }

    /// Pin a transaction to the authenticated caller's current Active exact
    /// generation, then admit it into the bounded transaction state machine.
    /// Begin-time authority comes from the space's published generation.
    pub async fn begin_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        request: TxnBeginRequest,
        store: &brain_ops::TxnStore,
    ) -> Result<TxnBeginResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "TXN")?;
        require_scope(&caller)?;
        let transaction_id = brain_core::TxnId(uuid::Uuid::from_bytes(request.txn_id));
        let key = self.slot_key(&caller).await?;
        let published = self.published(key, JobClass::Foreground, None).await?;
        let identity = published.identity();
        let read = published.read()?;
        drop(published);
        let authority = brain_blocking::spawn(move || {
            if read
                .records()
                .transaction_receipt(transaction_id)
                .map_err(use_refusal)?
                .is_some()
            {
                return Err(OpError::InvalidRequest(
                    "transaction ID has already committed in this space".into(),
                ));
            }
            TxnAuthority::new(
                identity,
                key.namespace(),
                caller.space_id,
                caller.space_string.clone(),
                caller.mention_subject(),
                caller.trust_tier(),
                caller.connection_id,
            )
        })
        .await?;
        brain_ops::handlers::txn::begin_scoped(request, authority, store)
    }

    pub fn forget_custody(&self, namespace: brain_storage::NamespaceUuid) {
        self.registry.custody().forget(namespace);
    }

    /// Close every resident, evicted and faulted generation of `namespace`
    /// once nothing uses it; faulted spaces keep refusing. `false` when one
    /// is still in use at `deadline`.
    pub async fn close_namespace(
        &self,
        namespace: NamespaceId,
        address: brain_storage::NamespaceUuid,
        deadline: std::time::Instant,
    ) -> bool {
        self.registry
            .close_namespace(namespace, address, deadline)
            .await
    }

    /// The faulted spaces of `namespace` whose faulting write was synced.
    pub fn synced_faults_in(&self, namespace: NamespaceId) -> Vec<SyncedFault> {
        self.registry.synced_faults_in(namespace)
    }

    /// Release `fault`'s slot once a replay applied the writes it logged.
    pub fn release_fault(&self, fault: &SyncedFault) -> bool {
        self.registry.release_fault(fault)
    }

    /// TXN_COMMIT and TXN_ABORT use the selector's delegated scope when
    /// supplied. The space must match TXN_BEGIN, and a live transaction
    /// requires the full begin authority. With no selector, use the pinned
    /// delegation or the caller's own space scope.
    /// Returns the effective caller and its space key after one resolution.
    /// If the connection does not hold the transaction, a missing or
    /// unauthorized space key resolves to `TxnNotFound`.
    async fn transaction_caller(
        self: &Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<(RequestCaller, SlotKey), OpError> {
        if caller.delegated {
            let key = self.slot_key(&caller).await?;
            return Ok((caller, key));
        }
        let authority = match store.scoped_authority_for_connection(txn_id, caller.connection_id) {
            Ok(authority) => authority,
            Err(OpError::TxnNotFound) => {
                return match self.slot_key(&caller).await {
                    Ok(key) => Ok((caller, key)),
                    Err(OpError::Unauthorized(_) | OpError::NotFound { .. }) => {
                        Err(OpError::TxnNotFound)
                    }
                    Err(error) => Err(error),
                };
            }
            Err(error) => return Err(error),
        };
        if authority.tier() != TrustTier::Observed {
            let key = self.slot_key(&caller).await?;
            return Ok((caller, key));
        }
        let span = tracing::Span::current();
        let operations = Arc::clone(self);
        let namespace = brain_blocking::spawn(move || {
            span.in_scope(|| {
                operations
                    .namespace_name(authority.namespace())
                    .map(|name| (name, authority))
            })
        })
        .await;
        let (namespace, authority) = namespace?;
        let caller = RequestCaller::from_scope(
            authority.space(),
            caller.org_id,
            caller.user_id,
            namespace,
            0,
        )
        .with_session_id(caller.connection_id)
        .with_space_string(authority.space_string().to_owned())
        .delegated(authority.subject());
        let key = self.slot_key(&caller).await?;
        Ok((caller, key))
    }

    /// Revalidate a native transaction and admit one reader of the same
    /// active exact generation, held for the request, before handlers
    /// inspect committed rows. A request outside the transaction’s scope is
    /// refused before the space is acquired. A Query reader counts one read.
    pub async fn authorize_transaction_request_with_reader(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
        purpose: TransactionReaderPurpose,
    ) -> Result<(TxnAuthority, ResidentSpaceRead), OpError> {
        let (key, authority) = self
            .transaction_request_scope(caller, txn_id, store)
            .await?;
        let reader = self
            .registry
            .transaction_reader(key, self.wait_until(None), authority.identity(), purpose)
            .await?;
        Ok((authority, reader))
    }

    /// Validate the transaction's caller and scope without acquiring its space.
    async fn transaction_request_scope(
        self: &Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<(SlotKey, TxnAuthority), OpError> {
        let key = self.slot_key(&caller).await?;
        let request = Self::transaction_scope(caller, key)?;
        let span = tracing::Span::current();
        let authority = brain_blocking::spawn(move || {
            span.in_scope(|| store.scoped_authority_for_request(txn_id, &request))
        })
        .await?;
        Ok((key, authority))
    }

    fn transaction_scope(caller: RequestCaller, key: SlotKey) -> Result<TxnRequestScope, OpError> {
        TxnRequestScope::new(
            key.namespace(),
            caller.space_id,
            caller.space_string.clone(),
            caller.mention_subject(),
            caller.trust_tier(),
            caller.connection_id,
        )
    }

    async fn event_cursor_binding(
        self: &Arc<Self>,
        caller: RequestCaller,
        credential: RecallCredential,
        operation: [u8; 32],
        txn_id: Option<[u8; 16]>,
        store: &Arc<brain_ops::TxnStore>,
    ) -> Result<EventCursorBinding, OpError> {
        let (key, transaction) = if let Some(id) = txn_id {
            let (key, authority) = self
                .transaction_request_scope(caller.clone(), id, Arc::clone(store))
                .await?;
            (key, Some((id, authority)))
        } else {
            (self.slot_key(&caller).await?, None)
        };
        let binding = EventCursorBinding::new(
            key,
            &caller,
            credential.store,
            credential.key_hash,
            operation,
        )?;
        Ok(match transaction {
            Some((id, authority)) => binding.with_transaction(id, authority, Arc::clone(store)),
            None => binding,
        })
    }

    pub async fn abort_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        transaction_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<TxnAbortResponse, OpError> {
        let (caller, key) = self
            .transaction_caller(caller, transaction_id, Arc::clone(&store))
            .await?;
        let request = Self::transaction_scope(caller, key)?;
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| store.abort_for_request(transaction_id, &request))
        })
        .await
    }

    /// SPACE_DELETE of the caller's exact space: retire its Active generation
    /// behind every write its lane already holds. An ack means the retirement
    /// record is synced, the generation's root key destruction is replicated,
    /// and its placement, repair intent, work hints and files are gone. A
    /// space that does not exist answers `existed: false`. A legal hold on the
    /// space refuses the delete with nothing changed; a delete already under
    /// way, a pending creation or a faulted namespace custody is refused as
    /// retryable.
    pub async fn delete_space(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceDeleteRequest,
    ) -> Result<SpaceDeleteResponse, OpError> {
        retire::delete_space(self, caller, request).await
    }

    /// After dispatch drains, publish the lexical changes every write and
    /// admission already triggered, stop stats scans, finish admitted lane
    /// jobs and close each resident generation, then wait for every running
    /// planning build, so no build holds a generation's records open once
    /// close returns.
    pub async fn close(self: Arc<Self>) {
        self.lexical_publisher.close(&self).await;
        self.stats.stop().await;
        self.registry.close().await;
        self.term_summary_builds.ended().await;
        let _ivf = self.disk_ivf_build_seat.acquire().await;
    }

    /// The registry's slots by state, counters and lane timings, with the
    /// lexical changes abandoned after their last attempt, for the
    /// `/metrics` scrape.
    pub fn registry_sample(&self) -> RegistrySample {
        self.registry
            .sample()
            .with_lexical_changes_abandoned(self.lexical_publisher.abandoned_total())
    }

    fn namespace_name(&self, namespace: NamespaceId) -> Result<String, OpError> {
        let txn = self.stores.shared().read_txn().map_err(unavailable)?;
        brain_metadata::namespace::namespace_name(&txn, namespace)
            .map_err(unavailable)?
            .ok_or_else(|| unavailable("namespace has no registered name"))
    }

    pub fn receipt_namespace(
        &self,
        caller: &RequestCaller,
        create: Option<brain_protocol::SpaceCreateRequest>,
    ) -> Result<[u8; 16], OpError> {
        let catalog = self.stores.catalog();
        let paths = match self.resolve_authenticated_namespace(caller) {
            Ok(id) => catalog.lookup(id),
            Err(OpError::NotFound { .. }) if create.is_some() => None,
            Err(error) => return Err(error),
        };
        if let Some(paths) = paths {
            return Ok(*paths.uuid().as_bytes());
        }

        let request = create.ok_or_else(|| unavailable("namespace address is unavailable"))?;
        brain_ops::dispatch::prepare_native_space_create(caller.clone(), request)?;
        let id = self.stores.admit_namespace(&caller.namespace)?;
        catalog
            .lookup(id)
            .map(|paths| *paths.uuid().as_bytes())
            .ok_or_else(|| unavailable("namespace address is unavailable"))
    }

    fn resolve_authenticated_namespace(
        &self,
        caller: &RequestCaller,
    ) -> Result<NamespaceId, OpError> {
        let txn = self.stores.shared().read_txn().map_err(unavailable)?;
        brain_metadata::namespace::namespace_lookup_by_name(&txn, &caller.namespace)
            .map_err(unavailable)?
            .filter(|id| !id.is_system())
            .ok_or_else(|| OpError::NotFound {
                what: "space",
                detail: "no active space for this authenticated scope".into(),
            })
    }
}

/// The read seam over the shard's space registry.
impl SpaceOperations {
    /// One page of the caller's namespace's spaces, in space id order: the
    /// active placements of the namespace catalog after the request's
    /// cursor. The page lists at most `limit` spaces and visits at most
    /// [`SPACE_LIST_MAX_SCAN`] placements; its cursor is the last placement
    /// visited, carried only when another placement follows. With `spaces`,
    /// the page holds only the named spaces, looked up by the id each
    /// string derives in the caller's namespace. A listed space is read
    /// without opening it, as [`Self::space_rows`] says.
    pub async fn list_spaces(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceListRequest,
        cross_shard_complete: bool,
    ) -> Result<SpaceListResponse, OpError> {
        if caller.namespace.is_empty() {
            return Err(OpError::Unauthorized(
                "an authenticated namespace is required to list spaces".into(),
            ));
        }
        let limit = page_limit(request.limit, SPACE_LIST_MAX_LIMIT)?;
        let after = space_cursor(&request.cursor)?;
        let filter = SpaceFilter::parse(request.spaces)?;
        let operations = Arc::clone(&self);
        let (namespace, caller) = blocking_storage(move || {
            let namespace = match operations.resolve_authenticated_namespace(&caller) {
                Ok(namespace) => Some(namespace),
                Err(OpError::NotFound { .. }) => None,
                Err(error) => return Err(error),
            };
            Ok((namespace, caller))
        })
        .await?;
        let (spaces, next_cursor) = match (namespace, filter) {
            (None, _) => (Vec::new(), Vec::new()),
            (Some(namespace), None) => self.catalog_listing(namespace, limit, after).await?,
            (Some(namespace), Some(filter)) => {
                self.named_listing(namespace, &caller, &filter, limit, after)
                    .await?
            }
        };
        let spaces = spaces
            .into_iter()
            .map(|(space, mut row)| {
                if row.space.is_empty() && space == caller.space_id {
                    row.space.clone_from(&caller.space_string);
                }
                row
            })
            .collect();
        Ok(SpaceListResponse {
            spaces,
            next_cursor,
            cross_shard_complete,
        })
    }

    /// One page of every active placement after `after`, each row with its
    /// space id.
    async fn catalog_listing(
        self: &Arc<Self>,
        namespace: NamespaceId,
        limit: usize,
        mut after: Option<SpaceId>,
    ) -> Result<(Vec<(SpaceId, SpaceView)>, Vec<u8>), OpError> {
        let mut spaces = Vec::new();
        let mut visited = 0;
        loop {
            let batch = (limit - spaces.len())
                .min(SPACE_LIST_MAX_SCAN - visited)
                .min(64);
            let page_size =
                NonZeroUsize::new(batch).expect("a page stops once its limit or scan is spent");
            let (placements, next) = self.catalog_page(namespace, after, page_size).await?;
            visited += placements.len();
            if let Some(last) = placements.last() {
                after = Some(last.intent().identity().space());
            }
            let active = placements
                .into_iter()
                .filter(|placement| matches!(placement.state(), PlacementState::Active(_)))
                .collect();
            spaces.extend(self.space_rows(namespace, active).await?);
            if next.is_none() {
                return Ok((spaces, Vec::new()));
            }
            if spaces.len() == limit || visited == SPACE_LIST_MAX_SCAN {
                let (following, _) = self
                    .catalog_page(namespace, after, NonZeroUsize::MIN)
                    .await?;
                let next_cursor = match after {
                    Some(space) if !following.is_empty() => <[u8; 16]>::from(space).to_vec(),
                    _ => Vec::new(),
                };
                return Ok((spaces, next_cursor));
            }
        }
    }

    /// One page of the spaces `filter` names that are active in
    /// `namespace`, in space id order after `after`: at most `limit`, with
    /// a cursor when another named space follows the last one visited.
    async fn named_listing(
        self: &Arc<Self>,
        namespace: NamespaceId,
        caller: &RequestCaller,
        filter: &SpaceFilter,
        limit: usize,
        after: Option<SpaceId>,
    ) -> Result<(Vec<(SpaceId, SpaceView)>, Vec<u8>), OpError> {
        let named: Vec<SpaceId> = filter
            .by_id(&caller.namespace)
            .into_keys()
            .filter(|space| after.is_none_or(|after| *space > after))
            .collect();
        let operations = Arc::clone(self);
        let (active, next_cursor) = blocking_storage(move || {
            operations.with_space_catalog(namespace, |catalog| {
                let mut active = Vec::new();
                let mut next_cursor = Vec::new();
                for (index, space) in named.iter().enumerate() {
                    if active.len() == limit {
                        let last = named[index - 1];
                        next_cursor = <[u8; 16]>::from(last).to_vec();
                        break;
                    }
                    if let Some(placement) = catalog.lookup(*space).map_err(unavailable)? {
                        if matches!(placement.state(), PlacementState::Active(_)) {
                            active.push(placement);
                        }
                    }
                }
                Ok((active, next_cursor))
            })
        })
        .await?;
        Ok((self.space_rows(namespace, active).await?, next_cursor))
    }

    /// The registry rows of the active `placements`, in order, each read
    /// without making its space resident: from the resident generation when
    /// the space is resident, otherwise from the space's summary, recorded
    /// when its generation last left residency. Only a space with neither —
    /// one whose generation stopped without a close — is opened to read it.
    /// A space deleted or replaced while it is read is left out. Each row
    /// comes with its space id.
    async fn space_rows(
        self: &Arc<Self>,
        namespace: NamespaceId,
        placements: Vec<SpacePlacement>,
    ) -> Result<Vec<(SpaceId, SpaceView)>, OpError> {
        if placements.is_empty() {
            return Ok(Vec::new());
        }
        let operations = Arc::clone(self);
        let (mut rows, unread) = blocking_storage(move || {
            let mut rows: Vec<Option<(SpaceId, SpaceView)>> = Vec::with_capacity(placements.len());
            let mut cold = Vec::new();
            for placement in placements {
                let identity = placement.intent().identity();
                let key = SlotKey::new(namespace, identity.space())?;
                match operations.resident_row(key, identity)? {
                    Some(row) => rows.push(Some((identity.space(), row))),
                    None => {
                        cold.push((rows.len(), placement));
                        rows.push(None);
                    }
                }
            }
            let identities: Vec<SpaceIdentity> = cold
                .iter()
                .map(|(_, placement)| placement.intent().identity())
                .collect();
            let summaries = operations.with_space_catalog_store(namespace, |db| {
                SpaceSummaries::new(db)
                    .read(&identities)
                    .map_err(unavailable)
            })?;
            let mut unread = Vec::new();
            for ((index, placement), summary) in cold.into_iter().zip(summaries) {
                match summary {
                    Some(summary) => {
                        rows[index] =
                            Some((placement.intent().identity().space(), summary_view(summary)));
                    }
                    None => unread.push((index, placement)),
                }
            }
            Ok::<_, OpError>((rows, unread))
        })
        .await?;
        for (index, placement) in unread {
            let space = placement.intent().identity().space();
            rows[index] = self
                .list_space_row(namespace, placement)
                .await?
                .map(|row| (space, row));
        }
        Ok(rows.into_iter().flatten().collect())
    }

    /// The registry row of `identity` when that generation is resident;
    /// never opens it. Blocking pool only.
    fn resident_row(
        &self,
        key: SlotKey,
        identity: SpaceIdentity,
    ) -> Result<Option<SpaceView>, OpError> {
        let Some(published) = self.registry.resident(key) else {
            return Ok(None);
        };
        if published.identity() != identity {
            return Ok(None);
        }
        let read = match published.read() {
            Ok(read) => read,
            Err(SlotReadError::Draining) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        read.records()
            .registry_read()
            .map_err(use_refusal)?
            .map(|row| Some(registry_view(row)))
            .ok_or_else(|| unavailable("active space has no registry row"))
    }

    /// The namespace catalog's placements after `after`, at most `limit`.
    async fn catalog_page(
        self: &Arc<Self>,
        namespace: NamespaceId,
        after: Option<SpaceId>,
        limit: NonZeroUsize,
    ) -> Result<(Vec<SpacePlacement>, Option<SpaceId>), OpError> {
        let operations = Arc::clone(self);
        blocking_storage(move || {
            operations.with_space_catalog(namespace, |catalog| {
                catalog
                    .catalog_page(after, limit)
                    .map(|page| page.into_parts())
                    .map_err(unavailable)
            })
        })
        .await
    }

    fn with_space_catalog<T>(
        &self,
        namespace: NamespaceId,
        read: impl FnOnce(SpacePlacements<'_>) -> Result<T, OpError>,
    ) -> Result<T, OpError> {
        let paths = self
            .stores
            .namespace_paths(namespace)
            .map_err(OpError::from)?;
        self.with_space_catalog_store(namespace, |db| {
            let catalog =
                SpacePlacements::new(db, paths.uuid(), NonZeroU64::MIN).map_err(unavailable)?;
            read(catalog)
        })
    }

    /// Run `read` on `namespace`'s control store, which holds its space
    /// catalog and space summaries.
    fn with_space_catalog_store<T>(
        &self,
        namespace: NamespaceId,
        read: impl FnOnce(&redb::Database) -> Result<T, OpError>,
    ) -> Result<T, OpError> {
        let control = self.stores.get(namespace).map_err(OpError::from)?;
        read(control.db())
    }

    /// The registry row of a space with neither a resident generation nor a
    /// summary, read from its generation, which this makes resident.
    async fn list_space_row(
        self: &Arc<Self>,
        namespace: NamespaceId,
        placement: SpacePlacement,
    ) -> Result<Option<SpaceView>, OpError> {
        let identity = placement.intent().identity();
        let key = SlotKey::new(namespace, identity.space())?;
        let read = match self.published(key, JobClass::Foreground, None).await {
            Ok(published) if published.identity() == identity => {
                published.read().map_err(OpError::from)
            }
            Ok(_) => return Ok(None),
            Err(error) => Err(error),
        };
        let operations = Arc::clone(self);
        blocking_storage(move || {
            let row = read.and_then(|read| {
                read.records()
                    .registry_read()
                    .map_err(use_refusal)?
                    .ok_or_else(|| unavailable("active space has no registry row"))
            });
            operations.with_space_catalog(namespace, |catalog| {
                if catalog.lookup(identity.space()).map_err(unavailable)? != Some(placement) {
                    return Ok(None);
                }
                row.map(|row| Some(registry_view(row)))
            })
        })
        .await
    }

    /// The published read of the space `key` names: its Active exact
    /// generation, that generation's read keys, and the last LSN it applied.
    ///
    /// A reader admits itself with [`PublishedRead::read`] and does its
    /// blocking work on the blocking pool, holding the published read until
    /// that work ends; each read runs on its own snapshot of the generation
    /// beside the space's writer and sees every write answered before the
    /// read was admitted. A space that was never created is refused
    /// NotFound, and a space whose generation cannot be opened or keyed is
    /// refused Unavailable. After a fault, every read of the space is refused
    /// `PermanentFault` until restart replays it.
    ///
    /// `deadline` is the request's deadline, if it has one; a read waits for
    /// the space to become resident at most until it, or the registry's own
    /// limit. A residency refusal is counted under `class`, the class of the
    /// caller's work.
    async fn published(
        self: &Arc<Self>,
        key: SlotKey,
        class: JobClass,
        deadline: Option<Instant>,
    ) -> Result<Arc<PublishedRead>, OpError> {
        self.stats.bind(self);
        self.lexical_publisher.bind(self);
        let published = self
            .registry
            .published(key, class, self.wait_until(deadline))
            .await?;
        if published.records().facet_counts_wanted() {
            self.start_term_summary_build(key);
        }
        Ok(published)
    }

    /// The latest instant a request may wait for its space: its own
    /// deadline, else the service deadline from now.
    fn wait_until(&self, deadline: Option<Instant>) -> Instant {
        deadline.unwrap_or_else(|| Instant::now() + self.registry.bounds().service_deadline())
    }
}

/// The SPACE_LIST row of a registry row.
fn registry_view(row: brain_metadata::tables::space::SpaceMetadata) -> SpaceView {
    SpaceView {
        space: row.space_string,
        created_at_unix_nanos: row.created_at_unix_nanos,
        last_active_unix_nanos: row.last_active_unix_nanos,
        memory_count: row.memory_count,
        session_count: row.session_count,
    }
}

/// The SPACE_LIST row of a space summary.
fn summary_view(summary: SpaceSummary) -> SpaceView {
    SpaceView {
        created_at_unix_nanos: summary.created_at_unix_nanos(),
        last_active_unix_nanos: summary.last_active_unix_nanos(),
        memory_count: summary.memory_count(),
        session_count: summary.session_count(),
        space: summary.into_space(),
    }
}

/// The write seam over the shard's space registry.
impl SpaceOperations {
    /// Run one write `job` on the space `key` names and answer its result.
    ///
    /// The job waits its turn on the space's lane, then is staged under the
    /// space's writer, its WAL record (if any) logged, then applied once the
    /// record is durable; see [`write_pipeline`] for how writes overlap.
    /// Writes to one space are applied in the order they are admitted, and
    /// writes to different spaces never wait on each other. The answer comes after the space's committed watermark,
    /// published read and lexical indexes reflect the write. A refusal
    /// before staging leaves the space unchanged, and a refused transaction
    /// commit leaves its transaction open. A full lane, or a job that waits
    /// past its deadline, is refused with the lane's retry estimate. After a
    /// fault, every later write to the space is refused `PermanentFault`
    /// until restart replays it.
    async fn submit<J: SlotJob>(
        self: &Arc<Self>,
        key: SlotKey,
        job: J,
        class: JobClass,
        deadline: Option<Instant>,
    ) -> Result<J::Output, OpError> {
        let (reply, answer) = LaneReply::channel();
        let write = job.into_write(reply);
        if matches!(class, JobClass::Foreground) && matches!(write, SlotWrite::Encode(..)) {
            self.await_disk_ivf_lag(key, deadline.unwrap_or_else(|| self.flow.deadline()))
                .await?;
        }
        let write = WriteGroup::of(write);
        self.enqueue(key, LaneJob::Write(write), class, deadline)
            .await?
            .answer(answer)
            .await
            .unwrap_or_else(|_| Err(OpError::Internal("space write ended unanswered".into())))
    }

    /// Admit `job` to the lane of the space `key` names, behind every job
    /// the lane already holds. A refusal drops `job` unanswered.
    async fn enqueue(
        self: &Arc<Self>,
        key: SlotKey,
        job: LaneJob,
        class: JobClass,
        deadline: Option<Instant>,
    ) -> Result<LaneWait<LaneJob>, OpError> {
        self.stats.bind(self);
        self.lexical_publisher.bind(self);
        let until = match (class, deadline) {
            (JobClass::Foreground, Some(deadline)) => deadline,
            _ => self.wait_until(deadline),
        };
        self.registry
            .submit(
                key,
                job,
                class,
                until,
                write_pipeline::WritePipelineStart::new(Arc::clone(self), key),
            )
            .await
    }

    async fn run_lane_job(self: Arc<Self>, key: SlotKey, slot: Arc<Slot<LaneJob>>, job: LaneJob) {
        match job {
            LaneJob::Write(group) => self.run_write(key, slot, group).await,
            LaneJob::Retire(retire) => self.run_retire(key, slot, retire).await,
            LaneJob::Stats(step) => step.run(slot).await,
            LaneJob::Lexical(step) if self.expires_lexical_step() => step.refuse(
                OpError::Overloaded("lexical publication step expired in its lane".into()),
            ),
            LaneJob::Lexical(step) => step.run(self, key, slot).await,
            LaneJob::TermSummary(step) => step.run(self, slot).await,
            LaneJob::DiskIvf(step) => step.run(self, slot).await,
        }
    }

    /// Admit a reader of the authenticated caller's exact generation.
    pub async fn subscription_read(
        self: &Arc<Self>,
        caller: &RequestCaller,
    ) -> Result<SlotRead, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "SUBSCRIBE")?;
        let key = self.slot_key(caller).await?;
        let (_, read) = self
            .registry
            .acquire_read(key, JobClass::Foreground, self.wait_until(None), None)
            .await?;
        Ok(read)
    }

    /// Distrust the resident space `space` after a request on it panicked
    /// and was contained: its next use reopens it from its stores, and every
    /// other space keeps serving.
    pub fn distrust_after_panic(&self, space: SpaceId) {
        self.registry.distrust(space);
    }

    /// Distrust every resident space after a shard-wide request panicked and
    /// was contained: each one's next use reopens it from its stores.
    pub fn distrust_every_resident_after_panic(&self) {
        self.registry.distrust_every_resident();
    }

    /// The space an authenticated caller addresses: its namespace by name and
    /// its space.
    async fn slot_key(self: &Arc<Self>, caller: &RequestCaller) -> Result<SlotKey, OpError> {
        require_scope(caller)?;
        let operations = Arc::clone(self);
        let resolving = caller.clone();
        let span = tracing::Span::current();
        let namespace = brain_blocking::spawn(move || {
            span.in_scope(|| operations.resolve_authenticated_namespace(&resolving))
        })
        .await?;
        SlotKey::new(namespace, caller.space_id)
    }

    /// One group on `slot`'s lane: stage each of its writes in admission
    /// order under the space's writer, log every record they yield in one
    /// append that syncs once, apply them in LSN order, then publish each
    /// write's effect and answer it. No write is answered before its record
    /// is durable. A faulted slot refuses the group.
    ///
    /// A write that faults the space while staging ends the group: the
    /// writes staged ahead of it are still logged and applied, then it is
    /// answered with the fault and the writes behind it are refused. A write
    /// whose apply fails faults the space; the writes logged behind it are
    /// answered faulted without being applied, and replay applies them in
    /// LSN order.
    async fn run_write(self: Arc<Self>, key: SlotKey, slot: Arc<Slot<LaneJob>>, group: WriteGroup) {
        let Some(published) = slot.published() else {
            group.refuse_each(|| lane_refusal(&slot));
            return;
        };
        let Some(custody) = slot.with_ready(|ready| ready.custody().clone()) else {
            group.refuse_each(|| lane_refusal(&slot));
            return;
        };
        let operations = Arc::clone(&self);
        let span = tracing::Span::current();
        let staged = brain_blocking::spawn(move || {
            span.in_scope(|| operations.stage_group(key, None, published, custody, group))
        })
        .await;
        let StagedGroup {
            held,
            writes,
            stopped,
        } = staged;
        if let Some(held) = held {
            if writes.is_empty() {
                drop(held);
            } else {
                self.log_and_apply(key, &slot, held, writes).await;
            }
        }
        if let Some(stopped) = stopped {
            stopped.settle(&self.registry, key, &slot);
        }
        self.start_term_summary_build(key);
    }

    /// Log `writes`' records in one append, apply them in LSN order, then
    /// publish and answer each.
    async fn log_and_apply(
        self: &Arc<Self>,
        key: SlotKey,
        slot: &Arc<Slot<LaneJob>>,
        held: LaneHold,
        writes: Vec<StagedWrite>,
    ) {
        let (records, mut members) = logged_writes(writes);
        let started = Instant::now();
        let logged = self.wal.append_durable(records).await;
        let durable_at = Instant::now();
        slot.lane()
            .record_append(durable_at.saturating_duration_since(started));
        let count = members.len();
        for (member, outcome) in members.iter_mut().zip(member_outcomes(logged, count)) {
            member.outcome = outcome;
            member.durable(durable_at);
        }
        if let Some(first) = members.first() {
            self.hold_after_sync(first.outcome.as_ref().ok().map(|lsn| lsn.lsn()))
                .await;
        }
        let stages: Vec<_> = members
            .iter()
            .map(|member| {
                (matches!(&member.pending, PendingWrite::Encode(..)) && member.outcome.is_ok())
                    .then(encode::EncodeStages::wal_finished)
            })
            .collect();
        let operations = Arc::clone(self);
        let span = tracing::Span::current();
        let (published, applied) = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let applied = operations.apply_group(key, &held, members, false);
                (Arc::clone(&held.published), applied)
            })
        })
        .await;
        let mut published = published;
        for (applied, mut stages) in applied.into_iter().zip(stages) {
            if let Some(stages) = stages.as_mut() {
                stages.apply_finished();
            }
            self.publish_applied(key, slot, Arc::clone(&published), applied, stages)
                .await;
            if let Some(current) = slot.published() {
                published = current;
            }
        }
    }

    /// Apply each logged write at its LSN, in LSN order. Consecutive synced
    /// ENCODEs are applied in one metadata commit. Once one write faults the
    /// space, or when `faulted` says a write logged ahead of these already
    /// did, every later write is answered faulted without being applied.
    /// Blocking pool only.
    fn apply_group(
        &self,
        key: SlotKey,
        held: &LaneHold,
        members: Vec<LoggedWrite>,
        faulted: bool,
    ) -> Vec<AppliedWrite> {
        let mut applied = Vec::with_capacity(members.len());
        let mut faulted = faulted;
        let mut run = Vec::new();
        for member in members {
            let member = if faulted {
                member
            } else {
                match SyncedEncode::try_from(member) {
                    Ok(encode) => {
                        run.push(encode);
                        continue;
                    }
                    Err(member) => member,
                }
            };
            faulted |= self.apply_encode_run(key, held, std::mem::take(&mut run), &mut applied);
            faulted |= self.apply_one(key, held, member, faulted, &mut applied);
        }
        self.apply_encode_run(key, held, run, &mut applied);
        applied
    }

    /// Apply a run of synced ENCODEs in one metadata commit; whether one of
    /// them faulted the space. Blocking pool only.
    fn apply_encode_run(
        &self,
        key: SlotKey,
        held: &LaneHold,
        run: Vec<SyncedEncode>,
        applied: &mut Vec<AppliedWrite>,
    ) -> bool {
        if run.is_empty() {
            return false;
        }
        let ctx = held.ctx(key, self.write_env());
        let mut carried = Vec::with_capacity(run.len());
        let encodes = run
            .into_iter()
            .map(|encode| {
                carried.push((encode.notifications, encode.derivation_record));
                (encode.pending, encode.reply, encode.lsn)
            })
            .collect();
        let (finished, observations) = capture(|| writes::finish_encodes(&ctx, encodes));
        let memory_commit = if self.lexical.memory_enabled() {
            ctx.records()
                .pin_snapshot()
                .map(Arc::new)
                .map(Some)
                .map_err(|error| error.to_string())
        } else {
            Ok(None)
        };
        let committed_at = Instant::now();
        let mut observations = Some(observations);
        let mut faulted = false;
        for (finished, (notifications, derivation_record)) in finished.into_iter().zip(carried) {
            let (effect, answer) = finished.into_parts();
            faulted |= matches!(&effect, Effect::Faulted { .. });
            applied.push(AppliedWrite {
                effect,
                answer: AppliedReply::Ordinary(answer),
                observations: observations.take().unwrap_or_default(),
                committed_at,
                notifications,
                derivation_record,
                memory_vectors_changed: true,
                memory_commit: memory_commit.clone().map(|after| {
                    after.map(|after| MemoryCommit {
                        before: None,
                        after,
                        touched: Vec::new(),
                    })
                }),
            });
        }
        faulted
    }

    /// Apply one logged write at its LSN, or answer it faulted unapplied
    /// when `faulted`; whether it faulted the space. Blocking pool only.
    fn apply_one(
        &self,
        key: SlotKey,
        held: &LaneHold,
        member: LoggedWrite,
        faulted: bool,
        applied: &mut Vec<AppliedWrite>,
    ) -> bool {
        let LoggedWrite {
            pending,
            notifications,
            derivation_record,
            outcome,
        } = member;
        let outcome = if faulted {
            Err(WalSinkError::Internal(
                "a write logged ahead of this one failed to apply".into(),
            ))
        } else {
            outcome
        };
        let changes = self
            .lexical
            .memory_enabled()
            .then(|| Arc::new(Mutex::new(Vec::new())));
        let memory_vectors_changed = matches!(
            &pending,
            PendingWrite::Encode(..)
                | PendingWrite::MemoryVectors(..)
                | PendingWrite::SubjectErase(..)
                | PendingWrite::Reclaim(..)
        );
        let records = held.write.resident();
        let before = changes
            .as_ref()
            .map(|_| records.pin_snapshot().map_err(|error| error.to_string()))
            .transpose();
        let ((effect, answer), observations) = capture(|| {
            let projecting = changes
                .as_ref()
                .map(|changes| records.projecting_statement_changes(Arc::clone(changes)));
            let ctx = LaneCtx::new(
                key,
                projecting.as_ref().unwrap_or(records),
                &held.read,
                &held.custody,
                &held.published,
                self.write_env(),
            );
            match pending {
                PendingWrite::Derivations(pending, reply) => {
                    let (effect, result, clock) =
                        pending.finish(&ctx, outcome.map(DurableLsn::lsn));
                    (effect, AppliedReply::Derivations(reply, result, clock))
                }
                pending => {
                    let (effect, answer) = self.finish_write(key, &ctx, pending, outcome);
                    (effect, AppliedReply::Ordinary(answer))
                }
            }
        });
        let faulted = matches!(&effect, Effect::Faulted { .. });
        let memory_commit = match (&effect, changes) {
            (Effect::Applied { lexical, .. }, Some(changes)) => {
                let touched = std::mem::take(&mut *changes.lock());
                let changes_memories = lexical.iter().any(|change| {
                    matches!(
                        change,
                        LexicalChange::MemoryWritten { .. } | LexicalChange::MemoryForgotten { .. }
                    )
                });
                if touched.is_empty() && !changes_memories && derivation_record.is_none() {
                    Ok(None)
                } else {
                    before.and_then(|before| {
                        let after = records.pin_snapshot().map_err(|error| error.to_string())?;
                        Ok(Some(MemoryCommit {
                            before,
                            after: Arc::new(after),
                            touched,
                        }))
                    })
                }
            }
            _ => Ok(None),
        };
        applied.push(AppliedWrite {
            effect,
            answer,
            observations,
            committed_at: Instant::now(),
            notifications,
            derivation_record,
            memory_commit,
            memory_vectors_changed,
        });
        faulted
    }

    /// Publish one applied write's effect against `published`, the space as
    /// it stood before the write, then answer it.
    async fn publish_applied(
        self: &Arc<Self>,
        key: SlotKey,
        slot: &Arc<Slot<LaneJob>>,
        published: Arc<PublishedRead>,
        applied: AppliedWrite,
        mut stages: Option<encode::EncodeStages>,
    ) {
        let AppliedWrite {
            effect,
            answer,
            observations,
            committed_at,
            notifications,
            derivation_record,
            memory_commit,
            memory_vectors_changed,
        } = applied;
        let identity = published.identity();
        self.derivation_timing.measured(key, &observations);
        let applied = matches!(&effect, Effect::Applied { .. });
        let mut refresh_tails = false;
        match effect {
            Effect::Applied { lsn, lexical } => {
                refresh_tails = memory_vectors_changed
                    || lexical.iter().any(|change| {
                        matches!(
                            change,
                            LexicalChange::MemoryWritten { .. }
                                | LexicalChange::MemoryForgotten { hard: true, .. }
                        )
                    });
                self.derivation_timing
                    .settled(key, identity, &observations, committed_at);
                self.watermark.commit(lsn.raw(), lsn.raw());
                slot.advance(|current| current.advanced(lsn));
                self.stats.changed(identity);
                notifications.publish(&self.hints);
                let derived_sources = match &derivation_record {
                    Some(Ok(record)) => record
                        .entries()
                        .iter()
                        .filter_map(|entry| match entry.origin() {
                            SpaceDerivationOrigin::Extraction { memory_id } => Some(memory_id),
                            SpaceDerivationOrigin::Request { .. } => None,
                        })
                        .collect(),
                    _ => Vec::new(),
                };
                let mut leaves_lexical_changes =
                    lexical.iter().any(LexicalChange::changes_statements);
                let lexically_filed = if self.lexical.memory_enabled() {
                    self.publish_memory_lexical(&published, lsn, &lexical, derived_sources, memory_commit).await
                        .inspect_err(|error| tracing::warn!(%error, wal_lsn = lsn.raw(), "memory lexical prefix could not be published"))
                        .is_ok()
                } else {
                    false
                };
                if let Ok(physical) = super::tantivy_recovery::lexical_identity(identity) {
                    self.lexical
                        .publish_generation(
                            physical,
                            lexical.into_iter().filter_map(|change| {
                                if !lexically_filed {
                                    return Some(change);
                                }
                                match change {
                                    LexicalChange::MemoryWritten { .. } => None,
                                    LexicalChange::MemoryForgotten {
                                        id: source, space, ..
                                    } => Some(LexicalChange::DerivedSourceInvalidated {
                                        space: brain_index::SpaceAddress::new(
                                            key.namespace(),
                                            space,
                                        ),
                                        source,
                                    }),
                                    _ => Some(change),
                                }
                            }),
                            None,
                        )
                        .await;
                }
                if let AppliedReply::Derivations(_, Ok(Ok(outcomes)), _) = &answer {
                    for outcome in outcomes {
                        if let DerivationMemberOutcome::Committed(committed) = outcome {
                            leaves_lexical_changes |= committed.leaves_lexical_change();
                            derivation_events::publish(
                                &self.events,
                                identity.space(),
                                committed.objects(),
                            );
                        }
                    }
                }
                if leaves_lexical_changes && !self.stops_before_lexical_publication() {
                    if let Some(resident) = SpaceRegistry::resident_identity(slot) {
                        self.lexical_publisher.changed(key, resident);
                    }
                }
                if let Some(stages) = &mut stages {
                    stages.index_finished();
                }
            }
            Effect::Faulted { fault, applied } => {
                if let Some(lsn) = applied {
                    self.watermark.commit(lsn.raw(), lsn.raw());
                }
                let fault = SlotFault::new(identity, fault.request_id(), fault.lsn());
                self.registry.fault_slot(key, slot, fault);
            }
        }
        if applied {
            self.derivation_timing
                .acknowledge(identity, &observations, Instant::now());
        }
        match answer {
            AppliedReply::Ordinary(mut answer) => {
                if let Some(stages) = stages {
                    answer.record_encode_stages(stages);
                }
                answer.publish_encoded(&self.events);
                answer.send();
            }
            AppliedReply::Derivations(reply, result, clock) => {
                if matches!(result, Ok(Ok(_))) && applied {
                    clock.settle();
                }
                reply.send(result);
            }
        }
        if refresh_tails {
            self.start_disk_ivf_tail_refresh(key, published.vectors());
        }
    }

    async fn publish_memory_lexical(
        &self,
        published: &PublishedRead,
        lsn: Lsn,
        lexical: &[LexicalChange],
        derived_sources: Vec<MemoryId>,
        commit: Result<Option<MemoryCommit>, String>,
    ) -> Result<(), String> {
        let previous = published.applied_lsn().raw();
        if lsn.raw() <= previous {
            return Err("memory lexical sequence did not advance".into());
        }
        let identity = published.identity();
        let space = brain_index::SpaceAddress::new(published.namespace(), identity.space());
        let physical = super::tantivy_recovery::lexical_identity(identity)
            .map_err(|error| error.to_string())?;
        let mut changes = BTreeMap::new();
        for change in lexical {
            match *change {
                LexicalChange::MemoryWritten { id, .. } => {
                    changes.entry(id).or_insert(None);
                }
                LexicalChange::MemoryForgotten { id, hard, .. } => {
                    changes.insert(id, Some(hard));
                }
                _ => {}
            }
        }
        let deltas = match commit? {
            Some(commit) => {
                Self::project_memory_lexical(published, lsn, changes, derived_sources, commit)
                    .await?
            }
            None => Vec::new(),
        };
        let batch = MemoryLexicalBatch::new(space, physical, previous, lsn.raw(), deltas)
            .map_err(|error| error.to_string())?;
        self.lexical
            .publish_memory_batch(batch)
            .await
            .map_err(|error| error.to_string())
    }

    async fn project_memory_lexical(
        published: &PublishedRead,
        lsn: Lsn,
        mut changes: BTreeMap<MemoryId, Option<bool>>,
        derived_sources: Vec<MemoryId>,
        commit: MemoryCommit,
    ) -> Result<Vec<MemoryLexicalDelta>, String> {
        let identity = published.identity();
        let keys = Arc::clone(published.keys());
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                let after = commit.after.phase();
                let scope = after.scope();
                let txn = after.transaction();
                if let Some(before) = commit.before.as_ref() {
                    let before = before.phase();
                    let before = before.transaction();
                    for contribution in LexicalChange::fact_contributions(
                        before,
                        txn,
                        scope,
                        commit.touched,
                        changes.keys().copied(),
                    )
                    .map_err(|error| error.to_string())?
                    {
                        changes.entry(contribution.memory()).or_insert(None);
                    }
                    for source in derived_sources {
                        if let std::collections::btree_map::Entry::Vacant(entry) =
                            changes.entry(source)
                        {
                            if derived_words_changed(before, txn, identity, scope, &keys, source)? {
                                entry.insert(None);
                            }
                        }
                    }
                }
                if changes.is_empty() {
                    return Ok(Vec::new());
                }
                let texts = brain_metadata::TextReader::open(txn, Some(&*keys), scope)
                    .map_err(|error| error.to_string())?;
                let memories = txn
                    .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                    .map_err(|error| error.to_string())?;
                changes
                    .into_iter()
                    .map(|(id, hard)| {
                        if let Some(hard) = hard {
                            return Ok(MemoryLexicalDelta::delete(lsn.raw(), id, hard));
                        }
                        let row = memories
                            .get(id.to_be_bytes())
                            .map_err(|error| error.to_string())?
                            .map(|row| row.value());
                        let Some(row) = row.filter(|row| {
                            row.is_active() && scope.owns(row.namespace_id, row.space_id_bytes)
                        }) else {
                            return Ok(MemoryLexicalDelta::delete(lsn.raw(), id, false));
                        };
                        let document = MemoryDocument::from_records(
                            identity,
                            txn,
                            &texts,
                            Some(&*keys),
                            Some(&*keys),
                            &row,
                        )
                        .map_err(|error| error.to_string())?
                        .ok_or_else(|| "active lexical source has no text".to_owned())?;
                        Ok(MemoryLexicalDelta::upsert(lsn.raw(), document))
                    })
                    .collect()
            })
        })
        .await
    }

    /// Up to `limit` pending lexical changes committed before `before`, in
    /// commit order from `after`, read on the blocking pool.
    async fn pending_lexical_changes(
        &self,
        published: Arc<PublishedRead>,
        after: Option<PendingLexicalChange>,
        before: Lsn,
        limit: usize,
    ) -> Result<Vec<PendingLexicalChange>, String> {
        let read = published.read().map_err(|error| error.to_string())?;
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                read.records().with_scoped_snapshot(
                    |error| error.to_string(),
                    |txn, _| {
                        pending_lexical_changes(txn, after, before, limit)
                            .map_err(|error| error.to_string())
                    },
                )
            })
        })
        .await
    }

    /// Dispatch one page of the pending lexical changes committed before
    /// `before`, in commit order from `after`, as one tracked publication:
    /// every change of the page projected from one snapshot of the records,
    /// as many as one publication holds. Answers the dispatched page and its
    /// publication, `None` when nothing is pending, and the failure, already
    /// recorded, when the page could not be projected or dispatched. Lane
    /// only; the publication becomes searchable after the job ends.
    async fn dispatch_pending_lexical(
        &self,
        key: SlotKey,
        published: Arc<PublishedRead>,
        after: Option<PendingLexicalChange>,
        before: Lsn,
    ) -> Result<Option<(LexicalPage, TrackedStatements)>, PublicationFailure> {
        let pending = self
            .pending_lexical_changes(
                Arc::clone(&published),
                after,
                before,
                lexical_publisher::PUBLICATION_PAGE,
            )
            .await
            .map_err(PublicationFailure::Failed)?;
        let read = pending.len();
        let started = Instant::now();
        let Some((members, documents)) = self.project_lexical_page(&published, pending).await
        else {
            return Ok(None);
        };
        let changes = members.len();
        let last = members.last().map(|member| member.change);
        let dispatched = match documents {
            Ok(documents) => self.dispatch_tracked(&published, documents).await,
            Err(error) => Err(PublicationFailure::Failed(error)),
        };
        match dispatched {
            Ok(tracked) => Ok(Some((
                LexicalPage {
                    members,
                    next: last
                        .filter(|_| changes < read || read == lexical_publisher::PUBLICATION_PAGE),
                    started,
                },
                tracked,
            ))),
            Err(failure) => self
                .settle_lexical(key, published, members, Err(failure), started)
                .await
                .map(|()| None),
        }
    }

    /// Close a dispatched page's changes with what its publication answered:
    /// completed when its documents are searchable, else as
    /// [`Self::settle_lexical`] records the failure. Lane only.
    async fn settle_lexical_page(
        &self,
        key: SlotKey,
        published: Arc<PublishedRead>,
        page: LexicalPage,
        searchable: Result<(), PublicationFailure>,
    ) -> Result<(), PublicationFailure> {
        let LexicalPage {
            members, started, ..
        } = page;
        let changes = members.len();
        self.settle_lexical(key, published, members, searchable, started)
            .await?;
        tracing::debug!(
            changes,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "pending statement lexical changes published",
        );
        Ok(())
    }

    /// Project the members of one pending page and their documents from one
    /// records snapshot, in commit order up to the publication's bounds. A change whose
    /// subject cannot be projected ends the page before it; when it is the
    /// first, the page is that change alone, with its failure. `None` when
    /// nothing is pending.
    async fn project_lexical_page(
        &self,
        published: &PublishedRead,
        pending: Vec<PendingLexicalChange>,
    ) -> Option<(Vec<LexicalMember>, Result<StatementTextBatch, String>)> {
        let first = *pending.first()?;
        let identity = published.identity();
        let read = match published.read() {
            Ok(read) => read,
            Err(error) => {
                return Some((
                    vec![LexicalMember::pending(first, 0)],
                    Err(error.to_string()),
                ))
            }
        };
        let span = tracing::Span::current();
        let projected = brain_blocking::spawn(move || {
            span.in_scope(|| {
                read.records().with_scoped_snapshot(
                    |error| error.to_string(),
                    |txn, scope| {
                        let mut batch = StatementTextBatch::default();
                        let mut members = Vec::new();
                        for change in pending {
                            let projected = project_lexical_subject(
                                txn,
                                identity,
                                scope,
                                read.keys(),
                                change.subject(),
                            );
                            let (documents, count) = match projected {
                                Ok(projected) => projected,
                                Err(error) if members.is_empty() => {
                                    return Ok((
                                        vec![LexicalMember::pending(change, 0)],
                                        Err(error.to_string()),
                                    ));
                                }
                                Err(_) => break,
                            };
                            match batch.merge(documents) {
                                Ok(()) => members.push(LexicalMember::pending(change, count)),
                                Err(documents) if members.is_empty() => {
                                    batch = documents;
                                    members.push(LexicalMember::pending(change, count));
                                    break;
                                }
                                Err(_) => break,
                            }
                        }
                        Ok((members, Ok(batch)))
                    },
                )
            })
        })
        .await;
        Some(projected.unwrap_or_else(|error| (vec![LexicalMember::pending(first, 0)], Err(error))))
    }

    /// Complete every member's change in one transaction
    /// once its documents are `searchable`. A publication the indexer did not
    /// take leaves every change pending with its attempts unchanged, for the
    /// indexer's next announcement; any other failure records one failed
    /// attempt for each member. Lane only.
    async fn settle_lexical(
        &self,
        key: SlotKey,
        published: Arc<PublishedRead>,
        members: Vec<LexicalMember>,
        searchable: Result<(), PublicationFailure>,
        started: Instant,
    ) -> Result<(), PublicationFailure> {
        let (members, result) = match searchable {
            Ok(()) => {
                let (members, completed) = Self::complete_lexical_changes(
                    Arc::clone(&published),
                    members,
                    key,
                    Arc::clone(&self.flow),
                )
                .await;
                (members, completed.map_err(PublicationFailure::Failed))
            }
            Err(failure) => (members, Err(failure)),
        };
        match result {
            Ok((observations, committed_at)) => {
                let sample = StageSample {
                    elapsed: committed_at.saturating_duration_since(started),
                    outcome: TimingOutcome::Success,
                };
                for member in &members {
                    if let LexicalSubject::Source(memory) = member.change.subject() {
                        self.derivation_timing
                            .lexical_published(key, memory, sample);
                    }
                }
                self.derivation_timing.settled(
                    key,
                    published.identity(),
                    &observations,
                    committed_at,
                );
                Ok(())
            }
            Err(PublicationFailure::Deferred(error)) => {
                self.lexical_publisher
                    .retry_later(published.identity(), key);
                tracing::debug!(
                    namespace = key.namespace().raw(),
                    space = %key.space().0,
                    changes = members.len(),
                    %error,
                    "statement lexical publication deferred; its changes stay pending, with no \
                     attempt consumed, until the retry backoff's first delay, the statement \
                     indexer's next announcement or the space's next admission",
                );
                Err(PublicationFailure::Deferred(error))
            }
            Err(PublicationFailure::Failed(error)) => {
                self.fail_lexical_changes(key, published, members, &error)
                    .await;
                Err(PublicationFailure::Failed(error))
            }
        }
    }

    /// Record one failed publication attempt for each member, and log what it
    /// left: queued again, or failed for good.
    async fn fail_lexical_changes(
        &self,
        key: SlotKey,
        published: Arc<PublishedRead>,
        members: Vec<LexicalMember>,
        error: &str,
    ) {
        let changes = members.len();
        let span = tracing::Span::current();
        let identity = published.identity();
        let flow = Arc::clone(&self.flow);
        let (recorded, observations) = brain_blocking::spawn(move || {
            capture(|| {
                span.in_scope(|| {
                    commit_lexical_changes(&published, &flow, key, |txn| {
                        let at = now_unix_nanos().map_err(|error| error.to_string())?;
                        let mut outcomes = Vec::with_capacity(members.len());
                        for member in &members {
                            outcomes.push((member.change, member.fail(&txn, at)?));
                        }
                        txn.commit().map_err(|error| error.to_string())?;
                        Ok(outcomes)
                    })
                })
            })
        })
        .await;
        let outcomes = match recorded {
            Ok(outcomes) => outcomes,
            Err(record_error) => {
                self.lexical_publisher.attempt_failed(identity, key, 0);
                tracing::warn!(
                    namespace = key.namespace().raw(),
                    space = %key.space().0,
                    changes,
                    %error,
                    %record_error,
                    "statement lexical publication failed and the failure could not be recorded; \
                     its changes stay pending for the retry backoff, the statement indexer's next \
                     announcement or the space's next admission",
                );
                return;
            }
        };
        self.derivation_timing
            .settled(key, identity, &observations, Instant::now());
        let mut summary = LexicalFailureSummary::default();
        let mut abandoned = AbandonedLexicalChanges::default();
        for (change, outcome) in outcomes {
            let (subject, subject_id) = subject_fields(change.subject());
            tracing::debug!(
                wal_lsn = change.lsn().raw(),
                subject,
                subject_id = %subject_id,
                outcome = LexicalFailureSummary::name(outcome),
                "statement lexical change failed to publish",
            );
            summary.count(outcome);
            if outcome == LexicalChangeFailure::Abandoned {
                abandoned.count(change);
            }
        }
        if summary.retrying > 0 {
            self.lexical_publisher
                .attempt_failed(identity, key, summary.attempt);
        }
        summary.log(key, error);
        if abandoned.changes > 0 {
            self.lexical_publisher.abandoned(abandoned.changes);
            abandoned.log(key, error);
        }
    }

    /// Whether every disk probe's share ends once its chunk round is read, as a request
    /// deadline expiring between the chunk and row rounds leaves it.
    #[cfg(test)]
    fn ends_disk_probe_share_after_lists(&self) -> bool {
        self.ends_disk_probe_share_after_lists
    }

    /// Whether this process stops between a derivation's commit and its
    /// lexical publication, as a crash there leaves it.
    #[cfg(test)]
    fn stops_before_lexical_publication(&self) -> bool {
        self.stops_before_lexical_publication
    }

    #[cfg(not(test))]
    fn stops_before_lexical_publication(&self) -> bool {
        false
    }

    /// Whether the lane refuses this lexical publication step as expired.
    #[cfg(test)]
    fn expires_lexical_step(&self) -> bool {
        self.expired_lexical_steps
            .try_update(
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
                |left| left.checked_sub(1),
            )
            .is_ok()
    }

    #[cfg(not(test))]
    fn expires_lexical_step(&self) -> bool {
        false
    }

    /// Whether this process stops between storing statement vectors and
    /// acknowledging on store those visible to recall, as a crash there
    /// leaves them.
    #[cfg(test)]
    fn stops_before_statement_visibility_ack(&self) -> bool {
        self.stops_before_statement_visibility_ack
    }

    #[cfg(not(test))]
    fn stops_before_statement_visibility_ack(&self) -> bool {
        false
    }

    /// Enqueue `documents` as one tracked publication of `published`'s
    /// generation.
    async fn dispatch_tracked(
        &self,
        published: &PublishedRead,
        documents: StatementTextBatch,
    ) -> Result<TrackedStatements, PublicationFailure> {
        let identity = published.identity();
        let physical = super::tantivy_recovery::lexical_identity(identity)
            .map_err(|error| PublicationFailure::Failed(error.to_string()))?;
        self.lexical
            .dispatch_tracked_statements(
                published.namespace(),
                identity.space(),
                physical,
                documents,
            )
            .await
            .map(TrackedStatements)
            .map_err(PublicationFailure::from_indexer)
    }

    async fn complete_lexical_changes(
        published: Arc<PublishedRead>,
        members: Vec<LexicalMember>,
        key: SlotKey,
        flow: Arc<flow::ProcessingFlow>,
    ) -> (
        Vec<LexicalMember>,
        Result<
            (
                brain_metadata::settlement_observations::Observations,
                Instant,
            ),
            String,
        >,
    ) {
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            let (result, observations) = capture(|| {
                span.in_scope(|| {
                    commit_lexical_changes(&published, &flow, key, |txn| {
                        let at = now_unix_nanos().map_err(|error| error.to_string())?;
                        for member in &members {
                            member.complete(&txn, at)?;
                        }
                        txn.commit().map_err(|error| error.to_string())
                    })
                })
            });
            (members, result.map(|()| (observations, Instant::now())))
        })
        .await
    }

    /// Stage `group`'s writes in admission order under the space's single
    /// writer: `held` when the lane already holds it, else taken from
    /// `published`. A write that yields a WAL record is kept, with what the
    /// lane holds until it is applied; every other write is answered here. A
    /// write that faults the space stops the group: it and the writes behind
    /// it are settled once the writes staged ahead of it are applied. A
    /// write refused the writer is answered, and the next write tries to take
    /// it. Blocking pool only.
    fn stage_group(
        &self,
        key: SlotKey,
        held: Option<LaneHold>,
        published: Arc<PublishedRead>,
        custody: custody::NamespaceCustody,
        group: WriteGroup,
    ) -> StagedGroup {
        let mut held = held;
        let mut staged = Vec::new();
        let mut writes = group.into_writes().into_iter();
        while let Some(write) = writes.next() {
            let hold = match held.take() {
                Some(hold) => hold,
                None => match LaneHold::take(Arc::clone(&published), custody.clone()) {
                    Ok(hold) => hold,
                    Err(refusal) => {
                        write.refuse(refusal);
                        continue;
                    }
                },
            };
            let (outcome, notifications) = {
                let mut ctx = hold.ctx(key, self.write_env());
                let (outcome, observations) = capture(|| writes::stage(&mut ctx, write));
                self.derivation_timing.measured(key, &observations);
                (outcome, ctx.notifications())
            };
            match outcome {
                Staged::Answered(answer) => answer.send(),
                Staged::Faulted { fault, answer } => {
                    let fault =
                        SlotFault::new(hold.published.identity(), fault.request_id(), fault.lsn());
                    return StagedGroup {
                        held: Some(hold),
                        writes: staged,
                        stopped: Some(StoppedGroup {
                            fault,
                            answer,
                            rest: writes.collect(),
                        }),
                    };
                }
                Staged::Append { record, pending } => staged.push(StagedWrite {
                    record,
                    pending,
                    notifications,
                }),
            }
            held = Some(hold);
        }
        StagedGroup {
            held,
            writes: staged,
            stopped: None,
        }
    }

    /// Apply a staged write given its WAL record's disposition. Blocking pool
    /// only.
    fn finish_write(
        &self,
        key: SlotKey,
        ctx: &LaneCtx<'_>,
        pending: PendingWrite,
        outcome: Result<DurableLsn, WalSinkError>,
    ) -> (Effect, writes::Answer) {
        let (effect, answer) = writes::finish(ctx, pending, outcome).into_parts();
        if let Effect::Applied { lexical, .. } = &effect {
            if lexical.iter().any(LexicalChange::changes_statements) {
                writes::measure_processing_backlog(&self.flow, key, ctx.records());
            }
        }
        (effect, answer)
    }

    fn write_env(&self) -> WriteEnv<'_> {
        WriteEnv::new(
            &self.stores,
            &self.derivation_backlog,
            &self.flow,
            &self.hints,
            self.statement_vectors.is_some(),
        )
    }

    /// Under the crash-test hooks, a configured marker records a synced
    /// LSN and the write never settles, as if the process died after sync.
    async fn hold_after_sync(&self, synced: Option<Lsn>) {
        #[cfg(feature = "wal-crash-test-hooks")]
        if let (Some(marker), Some(lsn)) = (&self.wal_sync_marker, synced) {
            std::fs::write(marker, lsn.raw().to_string())
                .expect("write post-sync crash-test marker");
            loop {
                glommio::timer::sleep(std::time::Duration::from_secs(60)).await;
            }
        }
        #[cfg(not(feature = "wal-crash-test-hooks"))]
        let _ = synced;
    }
}

/// A group of foreground writes, a generation retirement, or a stats
/// continuation. The lane orders these jobs for one resident generation.
#[allow(clippy::large_enum_variant)]
pub enum LaneJob {
    Write(WriteGroup),
    Retire(RetireJob),
    Stats(stats_rebuild::StatsStep),
    Lexical(lexical_publisher::LexicalStep),
    TermSummary(term_summary_build::TermSummaryStep),
    DiskIvf(disk_ivf_build::DiskIvfPublication),
}

impl LaneWork for LaneJob {
    fn refuse(self, refusal: OpError) {
        match self {
            Self::Write(group) => group.refuse(refusal),
            Self::Retire(retire) => retire.refuse(refusal),
            Self::Stats(step) => step.refuse(refusal),
            Self::Lexical(step) => step.refuse(refusal),
            Self::TermSummary(step) => step.refuse(refusal),
            Self::DiskIvf(step) => step.refuse(refusal),
        }
    }

    fn admission_bytes(&self) -> u64 {
        match self {
            Self::Write(group) => group.admission_bytes(),
            Self::Retire(_)
            | Self::Stats(_)
            | Self::Lexical(_)
            | Self::TermSummary(_)
            | Self::DiskIvf(_) => {
                u64::try_from(brain_core::bounds::WAL_RECORD_BUDGET_BYTES).unwrap_or(u64::MAX)
            }
        }
    }

    fn joins(&self, next: &Self) -> bool {
        matches!((self, next), (Self::Write(group), Self::Write(next)) if group.admits(next))
    }

    fn join(&mut self, next: Self) {
        if let (Self::Write(group), Self::Write(next)) = (self, next) {
            group.absorb(next);
        }
    }

    /// A write group on a foreground seat is a caller's write, so it starts
    /// ahead of a waiting background job. A space delete runs behind every
    /// job the lane already holds, and the rebuild steps take the background
    /// seat, so they keep their admission place.
    fn foreground_order(&self) -> ForegroundOrder {
        match self {
            Self::Write(_) => ForegroundOrder::AheadOfWaitingBackground,
            Self::Retire(_)
            | Self::Stats(_)
            | Self::Lexical(_)
            | Self::TermSummary(_)
            | Self::DiskIvf(_) => ForegroundOrder::AdmissionOrder,
        }
    }
}

/// A write staged for the log: its record, what applies it, and the work it
/// signals once applied.
struct StagedWrite {
    record: brain_storage::wal::WalRecord,
    pending: PendingWrite,
    notifications: writes::LaneNotifications,
}

/// A group's writes as staging left them: the writer they were staged
/// under, the writes to log, and where the group stopped on a fault.
struct StagedGroup {
    held: Option<LaneHold>,
    writes: Vec<StagedWrite>,
    stopped: Option<StoppedGroup>,
}

/// The write that faulted its space while staging, and the writes behind
/// it, never staged.
struct StoppedGroup {
    fault: SlotFault,
    answer: writes::Answer,
    rest: Vec<SlotWrite>,
}

impl StoppedGroup {
    /// Fault the slot, answer the faulting write, then refuse the rest.
    fn settle(self, registry: &SpaceRegistry<LaneJob>, key: SlotKey, slot: &Arc<Slot<LaneJob>>) {
        registry.fault_slot(key, slot, self.fault);
        self.answer.send();
        for write in self.rest {
            write.refuse(lane_refusal(slot));
        }
    }
}

/// A logged write and its record's disposition.
struct LoggedWrite {
    pending: PendingWrite,
    notifications: writes::LaneNotifications,
    derivation_record: Option<DerivationRecord>,
    outcome: Result<DurableLsn, WalSinkError>,
}

impl LoggedWrite {
    /// The write's record became durable at `at`.
    fn durable(&mut self, at: Instant) {
        if let PendingWrite::Derivations(pending, _) = &mut self.pending {
            pending.durable(at);
        }
    }
}

/// A logged ENCODE whose record synced, ready to apply in a run. A
/// replacement retires its predecessor and applies alone.
struct SyncedEncode {
    pending: Box<encode::PendingEncode>,
    reply: LaneReply<encode::EncodeAnswer>,
    lsn: Lsn,
    notifications: writes::LaneNotifications,
    derivation_record: Option<DerivationRecord>,
}

impl TryFrom<LoggedWrite> for SyncedEncode {
    type Error = LoggedWrite;

    fn try_from(member: LoggedWrite) -> Result<Self, LoggedWrite> {
        match member {
            LoggedWrite {
                pending: PendingWrite::Encode(pending, reply),
                notifications,
                derivation_record,
                outcome: Ok(lsn),
            } if pending.predecessor().is_none() => Ok(Self {
                pending,
                reply,
                lsn: lsn.lsn(),
                notifications,
                derivation_record,
            }),
            member => Err(member),
        }
    }
}

type DerivationRecord =
    Result<SpaceDerivationPayload, brain_storage::wal::payload::SpaceDerivationPayloadError>;

/// The records on either side of one commit whose memory documents will publish.
struct MemoryCommit {
    before: Option<PinnedRecordsSnapshot>,
    after: Arc<PinnedRecordsSnapshot>,
    touched: Vec<StatementId>,
}

fn derived_words_changed(
    before: &redb::ReadTransaction,
    after: &redb::ReadTransaction,
    identity: SpaceIdentity,
    scope: brain_metadata::RowScope,
    keys: &brain_metadata::GenerationReadKeys,
    memory: MemoryId,
) -> Result<bool, String> {
    let texts = |txn| {
        brain_metadata::source_derived_texts(txn, identity, scope, keys, memory)
            .map_err(|error| error.to_string())
    };
    Ok(texts(before)? != texts(after)?)
}

/// A write applied, or answered faulted, waiting to be published.
struct AppliedWrite {
    effect: Effect,
    answer: AppliedReply,
    observations: brain_metadata::settlement_observations::Observations,
    committed_at: Instant,
    notifications: writes::LaneNotifications,
    derivation_record: Option<DerivationRecord>,
    memory_commit: Result<Option<MemoryCommit>, String>,
    memory_vectors_changed: bool,
}

/// `writes`' records, in staging order, and each write as it waits for its
/// record's disposition.
fn logged_writes(
    writes: Vec<StagedWrite>,
) -> (Vec<brain_storage::wal::WalRecord>, Vec<LoggedWrite>) {
    let mut records = Vec::with_capacity(writes.len());
    let mut members = Vec::with_capacity(writes.len());
    for StagedWrite {
        record,
        pending,
        notifications,
    } in writes
    {
        let derivation_record = matches!(&pending, PendingWrite::Derivations(..))
            .then(|| SpaceDerivationPayload::decode(&record.payload));
        records.push(record);
        members.push(LoggedWrite {
            pending,
            notifications,
            derivation_record,
            outcome: Err(WalSinkError::Disconnected),
        });
    }
    (records, members)
}

/// Each logged write's disposition: its own LSN, or the append's failure.
fn member_outcomes(
    logged: Result<Vec<DurableLsn>, WalSinkError>,
    members: usize,
) -> Vec<Result<DurableLsn, WalSinkError>> {
    match logged {
        Ok(lsns) if lsns.len() == members => lsns.into_iter().map(Ok).collect(),
        Ok(lsns) => (0..members)
            .map(|_| {
                Err(WalSinkError::Internal(format!(
                    "the log assigned {} LSNs to {members} records",
                    lsns.len()
                )))
            })
            .collect(),
        Err(error) => (0..members).map(|_| Err(error.clone())).collect(),
    }
}

/// How a lane answers a job its slot can no longer serve: a space being
/// deleted is absent, a distrusted space is retried once it has reopened,
/// and any other slot waits for replay at restart.
fn lane_refusal(slot: &Slot<LaneJob>) -> OpError {
    if slot.retirement().is_some() {
        space_retiring()
    } else if slot.distrusted() && slot.current_fault().is_none() {
        unavailable("the space is reopening from its stores after a contained request panic")
    } else {
        owner_faulted()
    }
}

impl AppliedWrite {
    fn faulted(&self) -> bool {
        matches!(&self.effect, Effect::Faulted { .. })
    }
}

enum AppliedReply {
    Ordinary(writes::Answer),
    Derivations(
        LaneReply<derivation::BatchAnswer>,
        Result<derivation::BatchAnswer, OpError>,
        commit_clock::CommitClock,
    ),
}

/// A pending change and the number of documents publishing it writes.
#[derive(Clone, Copy)]
struct LexicalMember {
    change: PendingLexicalChange,
    count: u64,
}

impl LexicalMember {
    fn pending(change: PendingLexicalChange, count: u64) -> Self {
        Self { change, count }
    }

    fn complete(self, txn: &redb::WriteTransaction, at: u64) -> Result<(), String> {
        complete_lexical_change(txn, self.change, self.count, at).map_err(|error| error.to_string())
    }

    fn fail(self, txn: &redb::WriteTransaction, at: u64) -> Result<LexicalChangeFailure, String> {
        fail_lexical_change(txn, self.change, at).map_err(|error| error.to_string())
    }
}

/// What one failed lexical publication left of its changes.
#[derive(Default)]
struct LexicalFailureSummary {
    /// Queued again; the most attempts any of them has failed.
    retrying: u32,
    attempt: u32,
    /// Failed their last attempt: each one's write halts.
    halted: u32,
    /// Failed their last attempt with no write waiting: the statement index
    /// lags the records until a rebuild.
    abandoned: u32,
    /// Already published or closed.
    closed: u32,
}

impl LexicalFailureSummary {
    fn name(outcome: LexicalChangeFailure) -> &'static str {
        match outcome {
            LexicalChangeFailure::Retrying { .. } => "retrying",
            LexicalChangeFailure::Failed => "halted",
            LexicalChangeFailure::Abandoned => "abandoned",
            LexicalChangeFailure::Closed => "closed",
        }
    }

    fn count(&mut self, outcome: LexicalChangeFailure) {
        match outcome {
            LexicalChangeFailure::Retrying { attempt } => {
                self.retrying += 1;
                self.attempt = self.attempt.max(attempt);
            }
            LexicalChangeFailure::Failed => self.halted += 1,
            LexicalChangeFailure::Abandoned => self.abandoned += 1,
            LexicalChangeFailure::Closed => self.closed += 1,
        }
    }

    /// One line for the publication: WARN when it left a change to retry, a
    /// halted write or an abandoned change, DEBUG when every change was
    /// already published. Abandoned changes have a line of their own.
    fn log(&self, key: SlotKey, error: &str) {
        if self.retrying + self.halted + self.abandoned == 0 {
            tracing::debug!(
                namespace = key.namespace().raw(),
                space = %key.space().0,
                closed = self.closed,
                %error,
                "statement lexical publication failed; its changes were already published",
            );
            return;
        }
        tracing::warn!(
            namespace = key.namespace().raw(),
            space = %key.space().0,
            retrying = self.retrying,
            attempt = self.attempt,
            halted = self.halted,
            abandoned = self.abandoned,
            closed = self.closed,
            max_attempts = MAX_LEXICAL_PUBLICATION_ATTEMPTS,
            %error,
            "statement lexical publication failed; retrying changes are published again after \
             the retry backoff, the statement indexer's next announcement or the space's next \
             admission, a halted change halts its write",
        );
    }
}

/// The changes one failed publication abandoned: each failed its last
/// attempt with no write waiting on it, and the space's statement index lags
/// the records for it until a rebuild.
#[derive(Default)]
struct AbandonedLexicalChanges {
    changes: u64,
    sources: u64,
    facts: u64,
    first_lsn: Option<Lsn>,
    last_lsn: Option<Lsn>,
}

impl AbandonedLexicalChanges {
    fn count(&mut self, change: PendingLexicalChange) {
        self.changes += 1;
        match change.subject() {
            LexicalSubject::Source(_) => self.sources += 1,
            LexicalSubject::Fact(_) => self.facts += 1,
        }
        let lsn = change.lsn();
        self.first_lsn = Some(self.first_lsn.map_or(lsn, |first| first.min(lsn)));
        self.last_lsn = Some(self.last_lsn.map_or(lsn, |last| last.max(lsn)));
    }

    fn log(&self, key: SlotKey, error: &str) {
        tracing::warn!(
            namespace = key.namespace().raw(),
            space = %key.space().0,
            abandoned = self.changes,
            sources = self.sources,
            facts = self.facts,
            first_wal_lsn = self.first_lsn.map_or(0, Lsn::raw),
            last_wal_lsn = self.last_lsn.map_or(0, Lsn::raw),
            max_attempts = MAX_LEXICAL_PUBLICATION_ATTEMPTS,
            %error,
            "statement lexical changes abandoned after their last attempt; the space's \
             statement index lags its records for them until a rebuild",
        );
    }
}

/// Why a lexical publication did not complete.
enum PublicationFailure {
    /// The statement indexer did not take the publication; its changes stay
    /// pending with their attempts unchanged.
    Deferred(String),
    /// The publication was refused or could not be projected, written or
    /// completed; each of its changes failed one attempt.
    Failed(String),
}

impl PublicationFailure {
    fn from_indexer(error: StatementPublicationError) -> Self {
        if error.is_deferral() {
            Self::Deferred(error.to_string())
        } else {
            Self::Failed(error.to_string())
        }
    }
}

/// A statement publication the indexer took.
struct TrackedStatements(TrackedPublication);

impl TrackedStatements {
    /// Resolves once the publication's documents are searchable, or with
    /// why they are not.
    async fn searchable(self) -> Result<(), PublicationFailure> {
        self.0
            .searchable()
            .await
            .map_err(PublicationFailure::from_indexer)
    }
}

/// One dispatched page of a generation's pending lexical changes: its
/// members, the page's last change when more may follow, and when its
/// publication started.
struct LexicalPage {
    members: Vec<LexicalMember>,
    next: Option<PendingLexicalChange>,
    started: Instant,
}

impl std::fmt::Display for PublicationFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Deferred(error) => write!(f, "deferred: {error}"),
            Self::Failed(error) => write!(f, "failed: {error}"),
        }
    }
}

/// The log fields naming a lexical change's subject.
fn subject_fields(subject: LexicalSubject) -> (&'static str, String) {
    match subject {
        LexicalSubject::Source(memory) => ("source", format!("{:032x}", memory.raw())),
        LexicalSubject::Fact(statement) => (
            "fact",
            uuid::Uuid::from_bytes(statement.to_bytes()).to_string(),
        ),
    }
}

/// What a lane holds while one write runs: the generation's single writer, a
/// reader of its committed rows, its namespace custody and the published read
/// the write was staged against. Dropped before the write is answered.
struct LaneHold {
    write: brain_planner::executor::ResidentSpaceWrite,
    read: SlotRead,
    custody: custody::NamespaceCustody,
    published: Arc<PublishedRead>,
}

impl LaneHold {
    /// Stage later writes against the space as `slot` now publishes it,
    /// keeping the writer. `false` when the slot no longer publishes this
    /// generation.
    fn refresh(&mut self, slot: &Slot<LaneJob>) -> bool {
        let Some(published) = slot.published() else {
            return false;
        };
        if published.identity() != self.published.identity() {
            return false;
        }
        match published.read() {
            Ok(read) => {
                self.read = read;
                self.published = published;
                true
            }
            Err(_) => false,
        }
    }

    fn take(
        published: Arc<PublishedRead>,
        custody: custody::NamespaceCustody,
    ) -> Result<Self, OpError> {
        let write = published
            .records()
            .try_write(published.identity())
            .map_err(use_refusal)?;
        let read = published.read()?;
        Ok(Self {
            write,
            read,
            custody,
            published,
        })
    }

    fn ctx<'s>(&'s self, key: SlotKey, env: WriteEnv<'s>) -> LaneCtx<'s> {
        LaneCtx::new(
            key,
            self.write.resident(),
            &self.read,
            &self.custody,
            &self.published,
            env,
        )
    }
}

/// Settle a statement publication with the lane's generation writer, then
/// refresh the lag admission count before the lane takes its next job.
fn commit_lexical_changes<T>(
    published: &PublishedRead,
    flow: &flow::ProcessingFlow,
    key: SlotKey,
    commit: impl FnOnce(brain_metadata::StatementWriteTransaction) -> Result<T, String>,
) -> Result<T, String> {
    let writer = published
        .records()
        .try_write(published.identity())
        .map_err(|error| error.to_string())?;
    let resident = writer.resident();
    let outcome = resident.commit_with_records(
        published.placement(),
        |error| error.to_string(),
        |_, txn| commit(txn),
    )?;
    writes::measure_processing_backlog(flow, key, resident);
    Ok(outcome)
}

fn require_scope(caller: &RequestCaller) -> Result<(), OpError> {
    if caller.space_id == SpaceId::NIL || caller.namespace.is_empty() {
        return Err(OpError::Unauthorized(
            "operation requires an authenticated namespace and space".into(),
        ));
    }
    Ok(())
}

fn now_unix_nanos() -> Result<u64, OpError> {
    #[cfg(feature = "deterministic-test-hooks")]
    if let Some(pinned) = super::deterministic_hooks::request_clock::pinned() {
        return Ok(pinned);
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(unavailable)?
        .as_nanos();
    u64::try_from(nanos)
        .map_err(|_| OpError::PermanentFault("transaction clock exceeds u64".into()))
}
