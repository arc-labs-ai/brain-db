//! Shard-owned access to authenticated space generations: every read and
//! write names its (namespace, space) and goes through that space's slot in
//! the shard's registry.

#![deny(clippy::await_holding_lock)]

use std::collections::HashSet;
use std::num::{NonZeroU64, NonZeroUsize};
#[cfg(feature = "wal-crash-test-hooks")]
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use crate::machine::StatsScanExecutor;
use brain_core::{MemoryId, NamespaceId, RequestId, SessionId, SpaceId, TrustTier};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::memory::MemorySubject;
use brain_metadata::{
    apply_transition, Obligation, PlacementState, ProgressChange, SpacePlacement, SpacePlacements,
    SpaceStatementDocument, Stage, Transition, WriteKey,
};
use brain_ops::dispatch::blocking_storage;
use brain_ops::handlers::limits::SPACE_LIST_MAX_LIMIT;
use brain_ops::handlers::txn::TxnAuthority;
use brain_ops::index::text_indexer::LexicalUpdates;
use brain_ops::writer::{ChannelWalSink, WalSink, WalSinkError};
use brain_ops::{OpError, RedbCommittedWatermark, RequestCaller};
use brain_planner::executor::context::{NamespaceStores, StoreGate};
use brain_planner::executor::ResidentSpaceRead;
use brain_protocol::envelope::response::{SpaceView, TxnAbortResponse};
use brain_protocol::{
    SpaceDeleteRequest, SpaceDeleteResponse, SpaceListRequest, SpaceListResponse, TxnBeginRequest,
    TxnBeginResponse,
};
use brain_storage::wal::payload::{SpaceDerivationOrigin, SpaceDerivationPayload};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use brain_workers::workers::DerivationMemberOutcome;
use redb::ReadableTable;
#[cfg(test)]
use {
    brain_core::{EntityId, ExtractorId, StatementId, StatementKind, SubjectId},
    brain_metadata::{DerivationSettlement, DerivedGraph, DerivedNode, GenerationRootKeys},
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
mod consolidation;
mod create;
mod custody;
mod derivation;
mod derived_index;
mod derived_reads;
mod derived_statement_index;
mod edit;
mod encode;
mod erasure;
mod errors;
mod history_expiry;
mod payload_keys;
mod reads;
mod reasoning;
mod registry;
pub use registry::SlotRead;
mod retire;
mod schema;
mod session;
mod statement_vectors;
mod stats_rebuild;
#[cfg(test)]
mod tests;
mod transaction;
mod usage;
mod writes;
#[cfg(test)]
pub use tests::published_encode_fixture;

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
pub use payload_keys::PayloadKeys;
#[cfg(test)]
use reads::RecallCancellation;
pub use registry::RegistryBounds;
pub use registry::RegistrySample;
pub use registry::SlotKey;
use registry::{
    JobClass, LaneWait, LaneWork, PublishedRead, Slot, SlotFault, SlotSource, SpaceRegistry,
    SpaceWorkHints,
};
use retire::RetireJob;
pub use statement_vectors::{
    StatementVectorDirectory, StatementVectorSettings, StatementVectorShard,
};
#[cfg(test)]
use transaction::transaction_authority;
pub use usage::usage_batch_of_record;
pub use writes::QuestionLifecycle;
use writes::{Effect, LaneCtx, LaneReply, PendingWrite, SlotJob, SlotWrite, Staged, WriteEnv};

/// Query admits a reader for a query and counts one read.
/// Authority validates the transaction and leaves read counters unchanged.
#[derive(Clone, Copy)]
pub enum TransactionReaderPurpose {
    Query,
    Authority,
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
    wal: Arc<ChannelWalSink>,
    watermark: RedbCommittedWatermark,
    lexical: LexicalUpdates,
    questions: Option<QuestionLifecycle>,
    events: Arc<brain_ops::EventBus>,
    hints: SpaceWorkHints,
    statement_vectors: Option<Arc<StatementVectorShard>>,
    derivation_backlog: SpaceDerivationBacklog,
    recall_accesses: usage::RecallAccesses,
    forget_grace: ForgetGrace,
    list_visit_budget: ListVisitBudget,
    #[cfg(feature = "wal-crash-test-hooks")]
    wal_sync_marker: Option<PathBuf>,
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

    pub fn statement_vector_input(&self) -> flume::Receiver<()> {
        self.hints.statement_vector_input()
    }

    pub fn with_question_lifecycle(mut self, questions: QuestionLifecycle) -> Self {
        self.questions = Some(questions);
        self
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
    #[expect(clippy::too_many_arguments)]
    pub fn with_bounds(
        stores: NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
        bounds: RegistryBounds,
        reconciled: Option<ReconciledSpaceWal>,
        lexical_repair_faults: HashSet<SpaceIdentity>,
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

    #[expect(clippy::too_many_arguments)]
    fn build(
        stores: NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
        bounds: RegistryBounds,
        reconciled: Option<ReconciledSpaceWal>,
        lexical_repair_faults: HashSet<SpaceIdentity>,
        stats_scans: Option<Arc<StatsScanExecutor>>,
        gate: Option<Arc<dyn StoreGate>>,
    ) -> Result<Self, OpError> {
        let source = SlotSource::new(stores.clone(), watermark.clone())
            .with_lexical_repair_faults(lexical_repair_faults);
        let source = match reconciled {
            Some(proof) => source.with_reconciled_wal(proof),
            None => source,
        };
        let hooks = Arc::new(stats_rebuild::StatsRebuildSlots::new(bounds.max_resident()));
        hooks.set_executor(stats_scans);
        let cache = CustodyCache::new(custody);
        let cache = match gate {
            Some(gate) => cache.with_gate(gate),
            None => cache,
        };
        let registry = SpaceRegistry::new(
            source,
            cache,
            bounds,
            Arc::new(stats_rebuild::StatsGenerationHooks::new(hooks.clone())),
        )?;
        Ok(Self {
            stores,
            registry: Arc::new(registry),
            stats: hooks,
            wal,
            watermark,
            lexical: LexicalUpdates::default(),
            questions: None,
            events: Arc::new(brain_ops::EventBus::default()),
            hints: SpaceWorkHints::new(),
            statement_vectors: None,
            derivation_backlog: SpaceDerivationBacklog::default(),
            recall_accesses: usage::RecallAccesses::default(),
            forget_grace: ForgetGrace::DEFAULT,
            list_visit_budget: ListVisitBudget::new(
                crate::config::MemoryConfig::default().list_visit_budget(),
            ),
            #[cfg(feature = "wal-crash-test-hooks")]
            wal_sync_marker: None,
        })
    }

    #[cfg(feature = "wal-crash-test-hooks")]
    pub fn with_wal_sync_marker(mut self, marker: Option<PathBuf>) -> Self {
        self.wal_sync_marker = marker;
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

    /// The shard's lexical indexers. Every write a lane applies is published
    /// to them after its records commit and before it is answered.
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
        let published = self.published(key, None).await?;
        let identity = published.identity();
        let read = published.read()?;
        drop(published);
        let authority = glommio::executor()
            .spawn_blocking(move || {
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

    /// The identity a TXN_COMMIT or TXN_ABORT runs as. Neither request names
    /// an identity, so on the connection that began a delegated transaction
    /// it runs as the delegated space and subject pinned at TXN_BEGIN; only
    /// that connection, whose credential held the delegation at begin, finds
    /// the transaction. Every other caller runs as itself.
    async fn transaction_caller(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<RequestCaller, OpError> {
        if caller.delegated {
            return Ok(caller);
        }
        let Ok(authority) = store.scoped_authority_for_connection(txn_id, caller.connection_id)
        else {
            return Ok(caller);
        };
        if authority.tier() != TrustTier::Observed {
            return Ok(caller);
        }
        let namespace = glommio::executor()
            .spawn_blocking(move || {
                self.namespace_name(authority.namespace())
                    .map(|name| (name, authority))
            })
            .await;
        let (namespace, authority) = namespace?;
        Ok(RequestCaller::from_scope(
            authority.space(),
            caller.org_id,
            caller.user_id,
            namespace,
            0,
        )
        .with_session_id(caller.connection_id)
        .with_space_string(authority.space_string().to_owned())
        .delegated(authority.subject()))
    }

    /// Revalidate a transaction request against its authenticated caller and
    /// the still-active physical generation pinned when it began.
    pub async fn authorize_transaction_request(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<TxnAuthority, OpError> {
        self.authorize_transaction_request_with_reader(
            caller,
            txn_id,
            store,
            TransactionReaderPurpose::Authority,
        )
        .await
        .map(|(authority, _reader)| authority)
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
        let span = tracing::Span::current();
        let authority = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let request = brain_ops::handlers::txn::TxnRequestScope::new(
                        key.namespace(),
                        caller.space_id,
                        caller.space_string.clone(),
                        caller.mention_subject(),
                        caller.trust_tier(),
                        caller.connection_id,
                    )?;
                    store.scoped_authority_for_request(txn_id, &request)
                })
            })
            .await?;
        Ok((key, authority))
    }

    pub async fn abort_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        transaction_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<TxnAbortResponse, OpError> {
        let caller = self
            .clone()
            .transaction_caller(caller, transaction_id, Arc::clone(&store))
            .await?;
        let authority = self
            .clone()
            .authorize_transaction_request(caller, transaction_id, Arc::clone(&store))
            .await?;
        store.abort_scoped(transaction_id, &authority)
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

    /// After dispatch drains, stop stats scans, finish admitted lane jobs
    /// and close each resident generation.
    pub async fn close(self: Arc<Self>) {
        self.stats.stop().await;
        self.registry.close().await;
    }

    /// The registry's slots by state, counters and lane timings, for the
    /// `/metrics` scrape.
    pub fn registry_sample(&self) -> RegistrySample {
        self.registry.sample()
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
        let limit = match request.limit {
            0 => SPACE_LIST_MAX_LIMIT,
            limit => (limit as usize).min(SPACE_LIST_MAX_LIMIT),
        };
        let mut spaces = Vec::new();
        if let Some(namespace) = namespace {
            let mut after = None;
            while spaces.len() < limit {
                let page_size = NonZeroUsize::new((limit - spaces.len()).min(64))
                    .expect("unfilled space list page");
                let operations = Arc::clone(&self);
                let (placements, next) = blocking_storage(move || {
                    operations.with_space_catalog(namespace, |catalog| {
                        catalog
                            .catalog_page(after, page_size)
                            .map(|page| page.into_parts())
                            .map_err(unavailable)
                    })
                })
                .await?;
                for placement in placements {
                    if !matches!(placement.state(), PlacementState::Active(_)) {
                        continue;
                    }
                    let space = placement.intent().identity().space();
                    if let Some(mut row) = self.list_space_row(namespace, placement).await? {
                        if row.space.is_empty() && space == caller.space_id {
                            row.space.clone_from(&caller.space_string);
                        }
                        spaces.push(row);
                    }
                }
                match next {
                    Some(cursor) => after = Some(cursor),
                    None => break,
                }
            }
        }
        Ok(SpaceListResponse {
            spaces,
            cross_shard_complete,
        })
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
        let control = self.stores.get(namespace).map_err(OpError::from)?;
        let catalog = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(unavailable)?;
        read(catalog)
    }

    async fn list_space_row(
        self: &Arc<Self>,
        namespace: NamespaceId,
        placement: SpacePlacement,
    ) -> Result<Option<SpaceView>, OpError> {
        let identity = placement.intent().identity();
        let key = SlotKey::new(namespace, identity.space())?;
        let read = match self.published(key, None).await {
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
                    .with_scoped_snapshot(use_refusal, |txn, scope| {
                        brain_metadata::space_get(txn, scope.namespace_id, scope.space_id_bytes)
                            .map_err(unavailable)?
                            .ok_or_else(|| unavailable("active space has no registry row"))
                    })
            });
            operations.with_space_catalog(namespace, |catalog| {
                if catalog.lookup(identity.space()).map_err(unavailable)? != Some(placement) {
                    return Ok(None);
                }
                row.map(|row| {
                    Some(SpaceView {
                        space: row.space_string,
                        created_at_unix_nanos: row.created_at_unix_nanos,
                        last_active_unix_nanos: row.last_active_unix_nanos,
                        memory_count: row.memory_count,
                        session_count: row.session_count,
                    })
                })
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
    /// limit.
    async fn published(
        self: &Arc<Self>,
        key: SlotKey,
        deadline: Option<Instant>,
    ) -> Result<Arc<PublishedRead>, OpError> {
        self.stats.bind(self);
        self.registry
            .published(key, self.wait_until(deadline))
            .await
    }

    /// The latest instant a request may wait for its space: its own
    /// deadline, never past the registry's limit.
    fn wait_until(&self, deadline: Option<Instant>) -> Instant {
        let limit = Instant::now() + self.registry.bounds().lane_max_wait();
        deadline.map_or(limit, |deadline| deadline.min(limit))
    }
}

/// The write seam over the shard's space registry.
impl SpaceOperations {
    /// Run one write `job` on the space `key` names and answer its result.
    ///
    /// The job waits its turn on the space's lane, then is staged, its WAL
    /// record (if any) appended and synced, then applied, all while the
    /// space's writer is held; writes to one space are applied in the order
    /// they are admitted, and writes to different spaces never wait on each
    /// other. The answer comes after the space's committed watermark,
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
        self.enqueue(key, LaneJob::Write(job.into_write(reply)), class, deadline)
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
        let operations = Arc::clone(self);
        self.registry
            .submit(
                key,
                job,
                class,
                self.wait_until(deadline),
                move |slot, job| Arc::clone(&operations).run_lane_job(key, slot, job),
            )
            .await
    }

    async fn run_lane_job(self: Arc<Self>, key: SlotKey, slot: Arc<Slot<LaneJob>>, job: LaneJob) {
        match job {
            LaneJob::Write(write) => self.run_write(key, slot, write).await,
            LaneJob::Retire(retire) => self.run_retire(key, slot, retire).await,
            LaneJob::Stats(step) => step.run(slot).await,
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
            .acquire_read(key, self.wait_until(None), None)
            .await?;
        Ok(read)
    }

    /// The space an authenticated caller addresses: its namespace by name and
    /// its space.
    async fn slot_key(self: &Arc<Self>, caller: &RequestCaller) -> Result<SlotKey, OpError> {
        require_scope(caller)?;
        let operations = Arc::clone(self);
        let resolving = caller.clone();
        let span = tracing::Span::current();
        let namespace = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| operations.resolve_authenticated_namespace(&resolving))
            })
            .await?;
        SlotKey::new(namespace, caller.space_id)
    }

    /// One job on `slot`'s lane: stage it under the space's writer, append
    /// its record, apply it, publish its effect, then answer it. A faulted
    /// slot refuses the job.
    async fn run_write(self: Arc<Self>, key: SlotKey, slot: Arc<Slot<LaneJob>>, write: SlotWrite) {
        let Some(published) = slot.published() else {
            write.refuse(lane_refusal(&slot));
            return;
        };
        let Some(custody) = slot.with_ready(|ready| ready.custody().clone()) else {
            write.refuse(lane_refusal(&slot));
            return;
        };
        let operations = Arc::clone(&self);
        let staging = Arc::clone(&slot);
        let span = tracing::Span::current();
        let staged = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| operations.stage_write(key, &staging, published, custody, write))
            })
            .await;
        let Some((held, record, pending, notifications)) = staged else {
            return;
        };
        let question_change = self.questions.as_ref().and_then(|owner| {
            pending
                .question_change(&record)
                .map(|change| (owner, change))
        });
        let is_encode = matches!(&pending, PendingWrite::Encode(..));
        let derivation_record = matches!(&pending, PendingWrite::Derivations(..))
            .then(|| SpaceDerivationPayload::decode(&record.payload));
        let started = Instant::now();
        let outcome = self.wal.append(record).await;
        slot.lane().record_append(started.elapsed());
        let mut stages = is_encode.then(encode::EncodeStages::wal_finished);
        let appended = outcome.is_ok();
        self.hold_after_sync(&outcome).await;
        let operations = Arc::clone(&self);
        let span = tracing::Span::current();
        let (held, effect, mut answer) = glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| match pending {
                    PendingWrite::Derivations(pending, reply) => {
                        let ctx = held.ctx(key, operations.write_env());
                        let (effect, result) = pending.finish(&ctx, outcome);
                        (held, effect, AppliedReply::Derivations(reply, result))
                    }
                    pending => {
                        let (held, effect, answer) =
                            operations.finish_write(key, held, pending, outcome);
                        (held, effect, AppliedReply::Ordinary(answer))
                    }
                })
            })
            .await;
        let published = Arc::clone(&held.published);
        let identity = published.identity();
        drop(held);
        if let Some(stages) = stages.as_mut().filter(|_| appended) {
            stages.apply_finished();
        }
        match effect {
            Effect::Applied { lsn, lexical } => {
                self.watermark.commit(lsn.raw(), lsn.raw());
                slot.advance(|current| current.advanced(lsn));
                self.stats.changed(identity);
                notifications.publish(&self.hints);
                if let (Some((owner, change)), AppliedReply::Ordinary(answer)) =
                    (question_change, &mut answer)
                {
                    if change.applies_to(answer) {
                        if let Err(error) = owner
                            .apply(change, &lexical, &self.stores, &published)
                            .await
                        {
                            tracing::warn!(
                                namespace = key.namespace().raw(),
                                space = %key.space().0,
                                wal_lsn = lsn.raw(),
                                %error,
                                "committed memory change could not update question points",
                            );
                            answer.question_update_failed(error);
                        }
                    }
                }
                self.lexical.publish_all(lexical, None).await;
                if let AppliedReply::Derivations(_, Ok(Ok(outcomes))) = &answer {
                    let publication = derivation_record
                        .ok_or_else(|| "applied derivation has no WAL payload".to_owned())
                        .and_then(|record| record.map_err(|error| error.to_string()))
                        .and_then(|record| {
                            if record.identity() != identity
                                || record.local_namespace() != published.namespace()
                            {
                                return Err("derivation publication has a different owner".into());
                            }
                            LexicalPublication::from_applied(&record, outcomes)
                        });
                    let result = match publication {
                        Ok(Some(publication)) => {
                            self.publish_derivation_lexical(published, lsn, publication)
                                .await
                        }
                        Ok(None) => Ok(()),
                        Err(error) => Err(error),
                    };
                    if let Err(error) = result {
                        tracing::warn!(
                            namespace = key.namespace().raw(),
                            space = %key.space().0,
                            wal_lsn = lsn.raw(),
                            %error,
                            "statement lexical publication remains pending",
                        );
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
                self.registry.fault_slot(key, &slot, fault);
            }
        }
        match answer {
            AppliedReply::Ordinary(mut answer) => {
                if let Some(stages) = stages {
                    answer.record_encode_stages(stages);
                }
                answer.publish_replacement(&self.events);
                answer.send();
            }
            AppliedReply::Derivations(reply, result) => reply.send(result),
        }
    }

    async fn publish_derivation_lexical(
        &self,
        published: Arc<PublishedRead>,
        lsn: Lsn,
        publication: LexicalPublication,
    ) -> Result<(), String> {
        let identity = published.identity();
        self.lexical
            .publish_tracked_statements(
                published.namespace(),
                identity.space(),
                publication.documents,
            )
            .await
            .map_err(|error| error.to_string())?;

        let at = now_unix_nanos().map_err(|error| error.to_string())?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    let writer = published
                        .records()
                        .try_write(identity)
                        .map_err(|error| error.to_string())?;
                    writer.resident().commit_with_records(
                        published.placement(),
                        |error| error.to_string(),
                        |_, txn| {
                            for member in publication.members {
                                member.complete(&txn, lsn, at)?;
                            }
                            txn.commit().map_err(|error| error.to_string())
                        },
                    )
                })
            })
            .await
    }

    /// Stage `write` under the space's single writer. A write that yields a
    /// WAL record returns it with what the lane holds until it finishes;
    /// every other write is answered here, and one that faults the space
    /// faults its slot. Blocking pool only.
    fn stage_write(
        &self,
        key: SlotKey,
        slot: &Slot<LaneJob>,
        published: Arc<PublishedRead>,
        custody: custody::NamespaceCustody,
        write: SlotWrite,
    ) -> Option<(
        LaneHold,
        brain_storage::wal::WalRecord,
        PendingWrite,
        writes::LaneNotifications,
    )> {
        let held = match LaneHold::take(published, custody) {
            Ok(held) => held,
            Err(refusal) => {
                write.refuse(refusal);
                return None;
            }
        };
        let (staged, notifications) = {
            let mut ctx = held.ctx(key, self.write_env());
            let staged = writes::stage(&mut ctx, write);
            (staged, ctx.notifications())
        };
        match staged {
            Staged::Answered(answer) => {
                drop(held);
                answer.send();
                None
            }
            Staged::Faulted { fault, answer } => {
                let identity = held.published.identity();
                drop(held);
                let fault = SlotFault::new(identity, fault.request_id(), fault.lsn());
                self.registry.fault_slot(key, slot, fault);
                answer.send();
                None
            }
            Staged::Append { record, pending } => Some((held, record, pending, notifications)),
        }
    }

    /// Apply a staged write given its WAL record's disposition. Blocking pool
    /// only.
    fn finish_write(
        &self,
        key: SlotKey,
        held: LaneHold,
        pending: PendingWrite,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (LaneHold, Effect, writes::Answer) {
        let (effect, answer) = {
            let ctx = held.ctx(key, self.write_env());
            writes::finish(&ctx, pending, outcome).into_parts()
        };
        (held, effect, answer)
    }

    fn write_env(&self) -> WriteEnv<'_> {
        WriteEnv::new(
            &self.stores,
            &self.derivation_backlog,
            &self.hints,
            self.statement_vectors.is_some(),
        )
    }

    /// Under the crash-test hooks, a configured marker records a synced
    /// LSN and the write never settles, as if the process died after sync.
    async fn hold_after_sync(&self, outcome: &Result<Lsn, WalSinkError>) {
        #[cfg(feature = "wal-crash-test-hooks")]
        if let (Some(marker), Ok(lsn)) = (&self.wal_sync_marker, outcome) {
            std::fs::write(marker, lsn.raw().to_string())
                .expect("write post-sync crash-test marker");
            loop {
                glommio::timer::sleep(std::time::Duration::from_secs(60)).await;
            }
        }
        #[cfg(not(feature = "wal-crash-test-hooks"))]
        let _ = outcome;
    }
}

/// A foreground write, generation retirement, or stats continuation.
/// The lane serialises these jobs for one resident generation.
#[allow(clippy::large_enum_variant)]
pub enum LaneJob {
    Write(SlotWrite),
    Retire(RetireJob),
    Stats(stats_rebuild::StatsStep),
}

impl LaneWork for LaneJob {
    fn refuse(self, refusal: OpError) {
        match self {
            Self::Write(write) => write.refuse(refusal),
            Self::Retire(retire) => retire.refuse(refusal),
            Self::Stats(step) => step.refuse(refusal),
        }
    }
}

/// How a lane answers a job its slot can no longer serve: a space being
/// deleted is absent, and any other slot waits for replay at restart.
fn lane_refusal(slot: &Slot<LaneJob>) -> OpError {
    if slot.retirement().is_some() {
        space_retiring()
    } else {
        owner_faulted()
    }
}

enum AppliedReply {
    Ordinary(writes::Answer),
    Derivations(
        LaneReply<derivation::BatchAnswer>,
        Result<derivation::BatchAnswer, OpError>,
    ),
}

struct LexicalPublication {
    documents: Vec<SpaceStatementDocument>,
    members: Vec<LexicalMember>,
}

impl LexicalPublication {
    fn from_applied(
        record: &SpaceDerivationPayload,
        outcomes: &[DerivationMemberOutcome],
    ) -> Result<Option<Self>, String> {
        let committed = outcomes.iter().filter_map(|outcome| match outcome {
            DerivationMemberOutcome::Committed(committed) => Some(committed),
            DerivationMemberOutcome::Refused(_) => None,
        });
        let mut publication = Self {
            documents: Vec::new(),
            members: Vec::new(),
        };
        let mut committed = committed;
        for (member, entry) in record.entries().iter().enumerate() {
            let outcome = committed
                .next()
                .ok_or("missing applied derivation member")?;
            let SpaceDerivationOrigin::Extraction { memory_id } = entry.origin() else {
                return Err("extraction batch has a request origin".into());
            };
            let documents = outcome.clone().into_documents();
            if !documents.is_empty() || outcome.counts().retracted > 0 {
                publication.members.push(LexicalMember {
                    memory_id,
                    member: member as u32,
                    count: documents.len() as u64,
                });
                publication.documents.extend(documents);
            }
        }
        if committed.next().is_some() {
            return Err("extra applied derivation member".into());
        }
        Ok((!publication.members.is_empty()).then_some(publication))
    }
}

struct LexicalMember {
    memory_id: MemoryId,
    member: u32,
    count: u64,
}

impl LexicalMember {
    fn complete(self, txn: &redb::WriteTransaction, lsn: Lsn, at: u64) -> Result<(), String> {
        const MEMORY_WRITES: redb::TableDefinition<[u8; 16], (u64, u32)> =
            redb::TableDefinition::new("__space_settlement_memory_writes");

        let item = self.memory_id.to_be_bytes();
        let table = txn
            .open_table(MEMORY_WRITES)
            .map_err(|error| error.to_string())?;
        let root = table
            .get(item)
            .map_err(|error| error.to_string())?
            .map(|row| row.value());
        drop(table);
        let Some((root_lsn, root_member)) = root else {
            return Ok(());
        };
        let root = WriteKey::new(root_lsn, root_member);
        let obligation = Obligation::new(Stage::LexicalPublication, item, lsn.raw());
        // The two final derivation member slots belong to lexical publication.
        let step = self.member * 8 + 6;
        apply_transition(
            txn,
            Transition::new(
                WriteKey::new(lsn.raw(), step),
                root,
                ProgressChange::Start(obligation),
            )
            .with_event_time(at),
        )
        .map_err(|error| error.to_string())?;
        apply_transition(
            txn,
            Transition::new(
                WriteKey::new(lsn.raw(), step + 1),
                root,
                ProgressChange::Complete {
                    obligation,
                    count: self.count,
                    successors: Vec::new(),
                },
            )
            .with_event_time(at),
        )
        .map_err(|error| error.to_string())
    }
}

#[cfg(test)]
#[test]
fn memories_settlement_producer_lexical_publication_records_operation_time() {
    use brain_metadata::{initialize_settlement, read_pipeline, PipelineStageState};
    use redb::ReadableDatabase;

    let dir = tempfile::tempdir().unwrap();
    let db = redb::Database::create(dir.path().join("records.redb")).unwrap();
    let txn = db.begin_write().unwrap();
    initialize_settlement(&txn).unwrap();
    let memory_id = MemoryId::from(1u128);
    let root = WriteKey::new(1, 0);
    let lsn = Lsn(2);
    let at = 123;
    let obligation = Obligation::new(
        Stage::LexicalPublication,
        memory_id.to_be_bytes(),
        lsn.raw(),
    );
    apply_transition(
        &txn,
        Transition::new(
            root,
            root,
            ProgressChange::Accept {
                obligations: vec![obligation],
            },
        )
        .with_event_time(at - 1),
    )
    .unwrap();
    txn.open_table(redb::TableDefinition::<[u8; 16], (u64, u32)>::new(
        "__space_settlement_memory_writes",
    ))
    .unwrap()
    .insert(memory_id.to_be_bytes(), (root.lsn(), root.member()))
    .unwrap();
    LexicalMember {
        memory_id,
        member: 0,
        count: 1,
    }
    .complete(&txn, lsn, at)
    .unwrap();
    txn.commit().unwrap();

    let pipeline = read_pipeline(&db.begin_read().unwrap(), root)
        .unwrap()
        .unwrap();
    let stage = pipeline.stage(Stage::LexicalPublication).unwrap();
    assert_eq!(stage.state(), PipelineStageState::Completed);
    assert_eq!(stage.at_unix_nanos(), Some(at));
    assert!(pipeline.settled());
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

fn require_scope(caller: &RequestCaller) -> Result<(), OpError> {
    if caller.space_id == SpaceId::NIL || caller.namespace.is_empty() {
        return Err(OpError::Unauthorized(
            "operation requires an authenticated namespace and space".into(),
        ));
    }
    Ok(())
}

fn now_unix_nanos() -> Result<u64, OpError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(unavailable)?
        .as_nanos();
    u64::try_from(nanos)
        .map_err(|_| OpError::PermanentFault("transaction clock exceeds u64".into()))
}

#[cfg(test)]
mod question_lifecycle_tests {
    use super::*;
    use brain_core::{MemoryKind, Salience, VECTOR_DIM};
    use brain_index::hype_hnsw::{hype_default_params, HypeHnswIndex, HypeQuestionId};
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::memory_artifacts::{ArtifactQuestion, ArtifactQuestionSource};
    use brain_metadata::tables::memory_payload::{put_artifact_questions, MemoryKeying};
    use brain_metadata::{MetadataDb, RowScope};
    use brain_ops::handlers::HypeCleanup;
    use brain_ops::write::{Write, WriteId};
    use brain_ops::writer::{channel_wal_sink, WalAppendMessage};
    use brain_ops::{AdminRestoreOutcome, NativeSingleOperation};
    use brain_protocol::{ForgetRequest, RequestBody};
    use brain_storage::ShardPaths;
    use parking_lot::RwLock;
    use std::time::Duration;

    use super::super::WalReplyDisposition;

    #[test]
    fn memories_hype_index_forget_retire() {
        let (root, keys, mut caller) = published_encode_fixture();
        caller = RequestCaller::from_scope(
            caller.space_id,
            caller.org_id,
            caller.user_id,
            caller.namespace,
            brain_metadata::api_keys::bits::FULL,
        );
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(Duration::from_secs(15), async move {
                    let shard_root = root.path().join("0");
                    let paths = ShardPaths::at(&shard_root);
                    let metadata = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(metadata, &shard_root).unwrap();
                    let (wal, drain) = channel_wal_sink();
                    let cleanup = Arc::new(HypeCleanup::new());
                    let index = Arc::new(RwLock::new(
                        HypeHnswIndex::new(hype_default_params()).unwrap(),
                    ));
                    let owner = Arc::new(
                        SpaceOperations::new(
                            stores.clone(),
                            Some(keys),
                            wal,
                            RedbCommittedWatermark::new(),
                        )
                        .unwrap()
                        .with_question_lifecycle(QuestionLifecycle::new(
                            cleanup.clone(),
                            index.clone(),
                        )),
                    );
                    let ack = |message: WalAppendMessage, lsn| {
                        WalReplyDisposition::for_records(&message.records).complete(
                            &owner.watermark,
                            message.reply,
                            Ok(vec![Lsn(lsn)]),
                        );
                    };
                    let key = owner.slot_key(&caller).await.unwrap();
                    let published = owner.published(key, None).await.unwrap();
                    let mut cue = [0.0; VECTOR_DIM];
                    cue[0] = 1.0;
                    let memory = MemoryId::pack(key.namespace().raw(), 1, 1);
                    for slot in 1..=10 {
                        let id = MemoryId::pack(key.namespace().raw(), slot, 1);
                        let request = RequestId(uuid::Uuid::now_v7());
                        let write = Write::single(
                            WriteId::from_request(request, key.space()),
                            key.space(),
                            Phase::UpsertMemory {
                                speaker: None,
                                id,
                                text: format!("Memory {slot}"),
                                vector: Box::new(cue),
                                kind: MemoryKind::Episodic,
                                salience: Salience::default(),
                                session_id: SessionId::DEFAULT,
                                subject: MemorySubject::for_scope(
                                    key.namespace(),
                                    key.space(),
                                    caller.mention_subject(),
                                )
                                .unwrap(),
                                tier: caller.trust_tier(),
                                created_at_unix_nanos: 100,
                                occurred_at_unix_nanos: None,
                                arena_slot: slot,
                                embedding_model_fp: [1; 16],
                                content_hash: None,
                                deduplicate: false,
                            },
                        )
                        .with_namespace(key.namespace())
                        .with_request_hash([slot as u8; 32]);
                        let intent = SpaceEncodeIntent::new(
                            published.identity(),
                            stores.catalog(),
                            request,
                            write,
                        )
                        .unwrap();
                        let encode = glommio::spawn_local(
                            owner.clone().persist_encode(caller.clone(), intent),
                        );
                        ack(drain.recv_async().await.unwrap(), slot);
                        encode.await.unwrap();
                    }

                    let revision = 10;
                    {
                        let writer = published.records().try_write(published.identity()).unwrap();
                        writer
                            .resident()
                            .commit_with_records(published.placement(), unavailable, |_, txn| {
                                let scope = RowScope::new(key.namespace(), key.space());
                                let row = txn
                                    .open_table(MEMORIES_TABLE)
                                    .unwrap()
                                    .get(memory.to_be_bytes())
                                    .unwrap()
                                    .unwrap()
                                    .value();
                                let keying = MemoryKeying::of_row(scope, &row).unwrap();
                                put_artifact_questions(
                                    &txn,
                                    Some(published.keys().as_ref()),
                                    &keying,
                                    Lsn(revision),
                                    vec![ArtifactQuestion {
                                        ordinal: 0,
                                        text: "Which memory matches?".into(),
                                        source: ArtifactQuestionSource::Templated,
                                        answer: None,
                                    }],
                                )
                                .unwrap();
                                txn.commit().map_err(unavailable)
                            })
                            .unwrap();
                    }
                    let store = stores.get(key.namespace()).unwrap();
                    let durable = store.clone();
                    assert!(cleanup
                        .publish_questions(
                            move || Ok(durable),
                            || Ok(true),
                            index.clone(),
                            memory,
                            revision,
                            vec![(0, cue)],
                        )
                        .await
                        .unwrap());
                    let hits = || {
                        index
                            .read()
                            .search(&cue, 10, |id| (id == memory).then_some(revision))
                            .unwrap()
                            .into_iter()
                            .map(|(id, _)| id)
                            .collect::<Vec<_>>()
                    };
                    let expected = [HypeQuestionId::new(memory, revision, 0)];
                    assert_eq!(hits(), expected);

                    let (checked, checking) = flume::bounded(1);
                    let (release, released) = flume::bounded(1);
                    let publication_owner = cleanup.clone();
                    let publication_index = index.clone();
                    let active_read = published.clone();
                    let publishing = glommio::spawn_local(async move {
                        let checks = std::cell::Cell::new(0);
                        publication_owner
                            .publish_questions(
                                move || Ok(store),
                                move || {
                                    let is_active = memory_is_active(&active_read, memory);
                                    checks.set(checks.get() + 1);
                                    if checks.get() == 2 {
                                        checked.send(()).unwrap();
                                        released.recv_timeout(Duration::from_secs(10)).unwrap();
                                    }
                                    Ok(is_active)
                                },
                                publication_index,
                                memory,
                                revision,
                                vec![(0, cue)],
                            )
                            .await
                    });
                    checking.recv_async().await.unwrap();

                    let forget_caller = caller.clone().with_operation_key([11; 16]);
                    let forget = NativeSingleOperation::prepare(
                        &forget_caller,
                        RequestBody::Forget(ForgetRequest {
                            memory_id: memory.raw(),
                            mode: brain_protocol::envelope::request::ForgetMode::Soft,
                            txn_id: None,
                            act_as: None,
                        }),
                    )
                    .unwrap();
                    let mut forgetting =
                        glommio::spawn_local(owner.clone().single_operation(forget_caller, forget));
                    ack(drain.recv_async().await.unwrap(), 11);
                    while memory_is_active(&published, memory) {
                        glommio::timer::sleep(Duration::from_millis(1)).await;
                    }
                    assert!(
                        glommio::timer::timeout(Duration::from_millis(50), async {
                            Ok((&mut forgetting).await)
                        })
                        .await
                        .is_err(),
                        "forget answered while the publisher still held admission"
                    );
                    release.send_async(()).await.unwrap();

                    assert!(publishing.await.unwrap());
                    assert!(matches!(forgetting.await.unwrap(), ResponseBody::Forget(_)));
                    assert!(hits().is_empty());

                    let restoring = glommio::spawn_local(owner.clone().restore_memory(
                        caller.namespace,
                        caller.space_id,
                        memory,
                    ));
                    ack(drain.recv_async().await.unwrap(), 12);
                    assert_eq!(restoring.await.unwrap(), AdminRestoreOutcome::Restored);
                    assert_eq!(hits(), expected);
                    Ok(())
                })
                .await
                .expect("HyPE lifecycle fixture timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn memory_is_active(published: &PublishedRead, memory: MemoryId) -> bool {
        let read = published.read().unwrap();
        read.records()
            .with_scoped_snapshot(unavailable, |txn, _| {
                let table = txn.open_table(MEMORIES_TABLE).unwrap();
                let row = table.get(memory.to_be_bytes()).unwrap().unwrap().value();
                Ok(row.is_active())
            })
            .unwrap()
    }
}
