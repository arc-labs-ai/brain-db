//! Shard-owned blocking access to an authenticated space generation.

#![deny(clippy::await_holding_lock)]

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::Bound;
#[cfg(feature = "wal-crash-test-hooks")]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, RequestId, SessionId, SpaceId, TrustTier};
use brain_crypto::{FileReplica, GenerationBindingId, GenerationKeystore, KeyRing};
use brain_metadata::SpaceDerivation;
use brain_metadata::{
    select_active_space, tables::memory::MemorySubject, GenerationRootKeys, PlacementState,
    PublishedSpaceRecords, SpaceClaim as GenerationClaim, SpacePlacement, SpacePlacements,
    SpaceProvisionOutcome, SpacePublicationContinuation, SpaceRecordsError,
    SpaceRepairJournalError, SpaceRepairTarget, StagedSpaceRegistration,
};
use brain_ops::handlers::txn::TxnAuthority;
use brain_ops::index::text_indexer::{LexicalChange, LexicalUpdates};
use brain_ops::write::SpaceEncodeRequestKey;
use brain_ops::writer::ChannelWalSink;
use brain_ops::{OpError, OpsContext, RedbCommittedWatermark, RequestCaller};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRecords, ResidentSpaceRecordsError, ResidentSpaceUse};
use brain_protocol::envelope::response::TxnAbortResponse;
use brain_protocol::ops::memory::{RecallRequest, RecallResponseFrame};
use brain_protocol::{
    MemoryInspectRequest, MemoryInspectResponse, QueryExplainRequest, QueryExplainResponse,
    SpaceCreateRequest, SpaceCreateResponse,
};
use brain_protocol::{TxnBeginRequest, TxnBeginResponse};
use brain_storage::wal::{payload::SpaceEncodePayload, Lsn};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
#[cfg(test)]
use {
    brain_core::{EntityId, ExtractorId, StatementId, StatementKind, SubjectId},
    brain_metadata::{DerivationSettlement, DerivedGraph, DerivedNode},
    brain_ops::write::{Phase, SpaceEncodeIntent},
    brain_protocol::envelope::response::ResponseBody,
    brain_protocol::{EncodeRequest, WaitMode},
    brain_workers::workers::{SpaceDerivationPortError, SpaceDerivationTarget},
};

use super::keys::KeystoreKeySources;
use super::space_recovery::ReconciledSpaceWal;

mod adapters;
mod admin;
mod backlog;
mod custody;
mod derivation;
mod encode;
mod errors;
mod payload_keys;
mod registry;
#[cfg(test)]
mod tests;
mod transaction;
#[cfg(test)]
pub use tests::published_encode_fixture;

pub use adapters::SpaceDerivationAdapter;
pub use admin::{SpaceRequeueOutcome, SpaceRequeueReport};
pub use backlog::SpaceDerivationBacklog;
use custody::{CustodyCache, NamespaceCustody};
use derivation::PendingSpaces;
use errors::{
    custody_refusal, owner_busy, owner_faulted, selection_failure, space_not_created, unavailable,
    use_refusal,
};
pub use payload_keys::PayloadKeys;
#[cfg(test)]
use transaction::transaction_authority;
use transaction::{SettledTransaction, TransactionSettlement};

/// One resident engine and its namespace custody per shard.
pub struct SpaceOperations {
    stores: NamespaceStores,
    custody: CustodyCache,
    wal: Arc<ChannelWalSink>,
    watermark: RedbCommittedWatermark,
    reconciled_wal: Option<ReconciledSpaceWal>,
    lexical: LexicalUpdates,
    derivation_backlog: SpaceDerivationBacklog,
    owner: Mutex<SpaceOwner>,
    #[cfg(feature = "wal-crash-test-hooks")]
    wal_sync_marker: Option<PathBuf>,
}

struct RecallCancellation {
    token: Arc<AtomicBool>,
}

impl RecallCancellation {
    fn new() -> Self {
        Self {
            token: Arc::new(AtomicBool::new(false)),
        }
    }

    fn token(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.token)
    }
}

impl Drop for RecallCancellation {
    fn drop(&mut self) {
        self.token.store(true, Ordering::Relaxed);
        #[cfg(feature = "wal-crash-test-hooks")]
        tracing::debug!("recall worker cancellation signalled");
    }
}

pub struct SpaceOwner {
    state: ResidentState,
    last_admission: u64,
    derivation: PendingSpaces,
}

enum ResidentState {
    Empty,
    Ready(ReadySpace),
    Pending(PendingEncode),
    PendingTransaction(PendingSpaceTransaction),
    PendingClaim(PendingClaim),
    PendingDerivation(PendingDerivation),
    Faulted(FaultedSpace),
    RepairFaulted,
}

struct ReadySpace {
    resident: ResidentSpaceRecords,
    custody: NamespaceCustody,
    namespace: NamespaceId,
    placement: SpacePlacement,
    binding: GenerationBindingId,
}

// Release the counted use before the resident engine and custody.
struct PendingEncode {
    operation: ResidentSpaceUse,
    keys: PayloadKeys,
    payload: SpaceEncodePayload,
    ready: ReadySpace,
    admission: EncodeAdmission,
    lexical: Vec<LexicalChange>,
}

// Release the counted use before the resident engine and custody.
struct PendingClaim {
    operation: ResidentSpaceUse,
    claim: GenerationClaim,
    ready: ReadySpace,
    admission: u64,
    request_id: RequestId,
}

// Release the counted use before the resident engine and custody.
struct PendingDerivation {
    operation: ResidentSpaceUse,
    derivation: SpaceDerivation,
    ready: ReadySpace,
    admission: u64,
}

struct PendingSpaceTransaction {
    operation: ResidentSpaceUse,
    keys: Option<PayloadKeys>,
    payload: brain_storage::wal::payload::SpaceTransactionPayload,
    ready: ReadySpace,
    admission: u64,
    transaction_id: [u8; 16],
    settlement: TransactionSettlement,
    lexical: Vec<LexicalChange>,
}

struct FaultedSpace {
    ready: ReadySpace,
    request_id: RequestId,
    lsn: Option<Lsn>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct EncodeAdmission {
    sequence: u64,
    request: SpaceEncodeRequestKey,
}

pub struct EncodeTicket(EncodeAdmission);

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
    pub fn new(
        stores: NamespaceStores,
        custody: Option<Arc<KeystoreKeySources>>,
        wal: Arc<ChannelWalSink>,
        watermark: RedbCommittedWatermark,
    ) -> Self {
        Self {
            stores,
            custody: CustodyCache::new(custody),
            wal,
            watermark,
            reconciled_wal: None,
            lexical: LexicalUpdates::default(),
            derivation_backlog: SpaceDerivationBacklog::default(),
            owner: Mutex::new(SpaceOwner {
                state: ResidentState::Empty,
                last_admission: 0,
                derivation: PendingSpaces::default(),
            }),
            #[cfg(feature = "wal-crash-test-hooks")]
            wal_sync_marker: None,
        }
    }

    #[cfg(feature = "wal-crash-test-hooks")]
    pub fn with_wal_sync_marker(mut self, marker: Option<PathBuf>) -> Self {
        self.wal_sync_marker = marker;
        self
    }

    pub fn with_reconciled_wal(mut self, proof: ReconciledSpaceWal) -> Self {
        self.reconciled_wal = Some(proof);
        self
    }

    /// The shard's lexical indexers. Every ENCODE and transaction this owner
    /// commits is published to them after its records commit.
    pub fn with_lexical_updates(mut self, lexical: LexicalUpdates) -> Self {
        self.lexical = lexical;
        self
    }

    /// Pin a transaction to the authenticated caller's current Active exact
    /// generation, then admit it into the bounded transaction state machine.
    /// Begin-time authority comes from the active exact generation owner.
    pub async fn begin_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        request: TxnBeginRequest,
        store: &brain_ops::TxnStore,
    ) -> Result<TxnBeginResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "TXN")?;
        require_scope(&caller)?;
        let transaction_id = brain_core::TxnId(uuid::Uuid::from_bytes(request.txn_id));
        let authority = glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
                let namespace = self.authenticated_namespace(&owner, &caller)?;
                let ready = self.ready_for(&mut owner, namespace, caller.space_id)?;
                let identity = ready.resident.identity();
                if ready
                    .resident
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
                    namespace,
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
        self.authorize_transaction_request_with_reader(caller, txn_id, store)
            .await
            .map(|(authority, _reader)| authority)
    }

    /// Revalidate a native transaction and acquire a counted read handle from
    /// the same active exact generation before handlers inspect committed rows.
    pub async fn authorize_transaction_request_with_reader(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<(TxnAuthority, Arc<ResidentSpaceUse>), OpError> {
        require_scope(&caller)?;
        glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
                let namespace = self.authenticated_namespace(&owner, &caller)?;
                let ready = self.ready_for(&mut owner, namespace, caller.space_id)?;
                let request = brain_ops::handlers::txn::TxnRequestScope::new(
                    namespace,
                    caller.space_id,
                    caller.space_string.clone(),
                    caller.mention_subject(),
                    caller.trust_tier(),
                    caller.connection_id,
                )?;
                let authority = store.scoped_authority_for_request(txn_id, &request)?;
                let identity = ready.resident.identity();
                #[cfg(feature = "wal-crash-test-hooks")]
                let identity = self.fixture_selected_identity(identity)?;
                if authority.identity() != identity {
                    return Err(OpError::TxnNotFound);
                }
                let reader = ready.resident.try_acquire(identity).map_err(use_refusal)?;
                Ok((authority, Arc::new(reader)))
            })
            .await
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

    /// Publish and admit a space through the same blocking owner that serves
    /// its exact generation. Scope is validated before any control or custody
    /// file is opened or initialized.
    pub async fn create(
        self: Arc<Self>,
        caller: RequestCaller,
        request: SpaceCreateRequest,
    ) -> Result<SpaceCreateResponse, OpError> {
        let prepared = brain_ops::dispatch::prepare_native_space_create(caller.clone(), request)?;
        let (namespace_name, space, label, request) = prepared.into_parts();
        let now_unix_nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(unavailable)?
            .as_nanos();
        let now_unix_nanos = u64::try_from(now_unix_nanos)
            .map_err(|_| OpError::PermanentFault("space creation clock exceeds u64".into()))?;
        glommio::executor()
            .spawn_blocking(move || {
                self.create_blocking(
                    caller,
                    namespace_name,
                    space,
                    label,
                    request,
                    now_unix_nanos,
                )
            })
            .await
    }

    fn create_blocking(
        &self,
        caller: RequestCaller,
        namespace_name: String,
        space: SpaceId,
        label: String,
        request: SpaceCreateRequest,
        now_unix_nanos: u64,
    ) -> Result<SpaceCreateResponse, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        owner_serves(&owner)?;
        if caller.namespace != namespace_name || caller.space_id != space {
            return Err(OpError::Unauthorized(
                "SPACE_CREATE effective scope changed after validation".into(),
            ));
        }
        // SPACE_CREATE is the one operation that brings the caller's namespace
        // into existence; every other operation refuses an unknown namespace.
        let namespace = self.stores.admit_namespace(&caller.namespace)?;
        self.custody
            .sources()
            .ok_or_else(|| unavailable("generation custody is unavailable"))?;
        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        let control = self.stores.get(namespace).map_err(unavailable)?;

        // This is the explicit namespace-space creation boundary. A partial
        // pair is corruption and remains a refusal in SpacePlacements.
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(unavailable)?;
        placements.initialize().map_err(unavailable)?;

        let previous = std::mem::replace(&mut owner.state, ResidentState::Empty);
        let custody = match previous {
            ResidentState::Ready(ready) if ready.namespace == namespace => {
                // The generation engine closes before publication can open a
                // new generation; the exact namespace custody stays owned.
                drop(ready.resident);
                ready.custody
            }
            other => {
                drop(other);
                let custody = self.custody.open_or_initialize(&paths, || {
                    let (existing, _) = placements
                        .placement_page(None, NonZeroUsize::MIN)
                        .map_err(unavailable)?
                        .into_parts();
                    Ok(!existing.is_empty())
                })?;
                self.custody.release_idle();
                custody
            }
        };

        let registration = StagedSpaceRegistration::new(
            paths.uuid(),
            space,
            request.request_id,
            now_unix_nanos,
            label,
            request.metadata,
        )
        .map_err(unavailable)?;
        let publish = |keystore: &mut GenerationKeystore<Arc<FileReplica>>,
                       ring: &KeyRing|
         -> Result<_, OpError> {
            let mut publication = SpacePublicationContinuation::new(
                &control,
                catalog,
                namespace,
                keystore,
                ring,
                NonZeroUsize::new(brain_metadata::page_cache::metadata_bytes())
                    .unwrap_or(NonZeroUsize::MIN),
                NonZeroU64::MIN,
            )
            .map_err(unavailable)?;
            match publication
                .provision_first(registration)
                .map_err(unavailable)?
            {
                SpaceProvisionOutcome::Published(receipt) => publication
                    .active_after_publication(receipt)
                    .map_err(unavailable),
                SpaceProvisionOutcome::Active(active) => Ok(active),
                SpaceProvisionOutcome::Pending(_) => Err(OpError::Overloaded(
                    "space publication is pending for this exact scope".into(),
                )),
            }
        };
        let active = custody
            .write(|keystore, ring| Ok(publish(keystore, ring)))
            .map_err(custody_refusal)??;
        // `ready_for` takes this namespace's cached custody and validates the
        // current Active placement against this boot's WAL reconciliation.
        drop(custody);
        let ready = self.ready_for(&mut owner, namespace, space)?;
        if ready.placement != active.placement()
            || ready.resident.identity() != active.placement().intent().identity()
        {
            return Err(OpError::Conflict(
                "space placement changed during native creation".into(),
            ));
        }
        let operation = ready
            .resident
            .try_acquire(ready.resident.identity())
            .map_err(use_refusal)?;
        let (created, row) = operation
            .read_active_creation(active)
            .map_err(unavailable)?;
        Ok(SpaceCreateResponse {
            space: row.space_string,
            created,
            created_at_unix_nanos: row.created_at_unix_nanos,
            last_active_unix_nanos: row.last_active_unix_nanos,
            memory_count: row.memory_count,
            session_count: row.session_count,
        })
    }

    pub async fn inspect(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemoryInspectRequest,
    ) -> Result<MemoryInspectResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "MEMORY_INSPECT")?;
        require_scope(&caller)?;
        glommio::executor()
            .spawn_blocking(move || {
                self.with_resident(&caller, |resident, scope, binding| {
                    brain_ops::handlers::memory_inspect::inspect_resident(
                        MemoryId::from_raw(request.memory_id),
                        resident,
                        |subject| scope.replay_payload_key(binding, subject),
                    )
                })
            })
            .await
    }

    /// Serve a memory, claim or graph read from the caller's exact generation,
    /// in that generation's own namespace and space.
    pub async fn read_space(
        self: Arc<Self>,
        caller: RequestCaller,
        read: brain_ops::NativeSpaceRead,
    ) -> Result<brain_protocol::envelope::response::ResponseBody, OpError> {
        glommio::executor()
            .spawn_blocking(move || {
                self.with_resident(&caller, |resident, keys, binding| {
                    let keys = keys.entity_keys(binding).map_err(unavailable)?;
                    resident.with_scoped_snapshot(unavailable, |txn, scope| {
                        read.read(txn, scope, &keys)
                    })
                })
            })
            .await
    }

    /// Close resources on the blocking owner after dispatch admission drains.
    pub async fn close(self: Arc<Self>) {
        glommio::executor()
            .spawn_blocking(move || {
                let state = std::mem::replace(&mut self.owner.lock().state, ResidentState::Empty);
                match state {
                    ResidentState::Pending(pending) => {
                        tracing::error!(
                            space = %pending.admission.request.identity().space().0,
                            "space owner closed with an unresolved ENCODE"
                        );
                    }
                    ResidentState::PendingClaim(pending) => {
                        tracing::error!(
                            request_id = %pending.request_id.0,
                            "space owner closed with an unresolved claim"
                        );
                    }
                    ResidentState::PendingDerivation(pending) => {
                        tracing::error!(
                            space = %pending.derivation.identity().space().0,
                            "space owner closed with an unresolved derivation"
                        );
                    }
                    ResidentState::PendingTransaction(pending) => {
                        tracing::error!(
                            space = %pending.payload.identity().space().0,
                            transaction_id = %uuid::Uuid::from_bytes(pending.transaction_id),
                            "space owner closed with an unresolved transaction"
                        );
                    }
                    ResidentState::Faulted(faulted) => {
                        tracing::debug!(
                            namespace = faulted.ready.namespace.raw(),
                            space = %faulted.ready.resident.identity().space().0,
                            request_id = %faulted.request_id.0,
                            wal_lsn = faulted.lsn.map(Lsn::raw),
                            "closing faulted space owner for startup reconciliation"
                        );
                    }
                    ResidentState::Empty
                    | ResidentState::Ready(_)
                    | ResidentState::RepairFaulted => {}
                }
            })
            .await;
    }

    pub async fn explain(
        self: Arc<Self>,
        caller: RequestCaller,
        request: QueryExplainRequest,
        deadline_at: std::time::Instant,
    ) -> Result<QueryExplainResponse, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "QUERY_EXPLAIN")?;
        require_scope(&caller)?;
        let cancellation = RecallCancellation::new();
        let deadline =
            brain_planner::executor::QueryDeadline::new(deadline_at, cancellation.token());
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    deadline.check().map_err(OpError::RecallInterrupted)?;
                    let namespace = self.resolve_authenticated_namespace(&caller)?;
                    let identity = self.plan_scope(namespace, caller.space_id)?;
                    deadline.check().map_err(OpError::RecallInterrupted)?;
                    let result = brain_ops::handlers::query::handle_query_explain(
                        request,
                        identity,
                        deadline_at,
                    );
                    deadline.check().map_err(OpError::RecallInterrupted)?;
                    result
                })
            })
            .await
    }

    fn plan_scope(&self, namespace: NamespaceId, space: SpaceId) -> Result<SpaceIdentity, OpError> {
        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        let (_, control, _) = self
            .stores
            .next_open_namespace(Bound::Included(namespace), namespace)
            .ok_or_else(|| unavailable("namespace control store is unavailable"))?;
        if paths.metadata_db() != control.path() {
            return Err(unavailable(
                brain_metadata::ActiveSpaceSelectionError::ControlLocatorMismatch,
            ));
        }
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(unavailable)?;
        let placement = placements
            .lookup(space)
            .map_err(unavailable)?
            .ok_or_else(space_not_created)?;
        if !matches!(placement.state(), PlacementState::Active(_)) {
            return Err(unavailable(
                brain_metadata::ActiveSpaceSelectionError::PendingPlacement,
            ));
        }
        Ok(placement.intent().identity())
    }

    pub async fn recall(
        self: Arc<Self>,
        caller: RequestCaller,
        request: RecallRequest,
        ctx: &OpsContext,
        deadline_at: std::time::Instant,
    ) -> Result<RecallResponseFrame, OpError> {
        caller.require(brain_metadata::api_keys::bits::RECALL, "RECALL")?;
        require_scope(&caller)?;
        let cancellation = RecallCancellation::new();
        let deadline =
            brain_planner::executor::QueryDeadline::new(deadline_at, cancellation.token());
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let (pinned_reader, txn_context) = if let Some(txn_id) = request.txn_id {
            let authority = ctx
                .transaction_authority()
                .cloned()
                .ok_or(OpError::TxnNotFound)?;
            let reader = ctx
                .transaction_space_reader(txn_id)?
                .ok_or(OpError::TxnNotFound)?;
            (
                Some(Arc::new(reader.share_for_blocking())),
                Some(brain_ops::handlers::recall::RecallTxnContext::new(
                    txn_id,
                    authority,
                    Arc::clone(&ctx.txn_store),
                )),
            )
        } else {
            (None, None)
        };
        let query = glommio::timer::timeout(
            deadline_at.saturating_duration_since(std::time::Instant::now()),
            async {
                Ok::<_, glommio::GlommioError<()>>(
                    brain_ops::handlers::recall::ResidentRecall::prepare(request, &caller, ctx)
                        .await,
                )
            },
        )
        .await
        .map_err(|_| {
            OpError::RecallInterrupted(brain_planner::executor::QueryInterrupted::Deadline)
        })??;
        deadline.check().map_err(OpError::RecallInterrupted)?;
        let span = tracing::Span::current();
        glommio::executor()
            .spawn_blocking(move || {
                span.in_scope(|| {
                    deadline.check().map_err(OpError::RecallInterrupted)?;
                    self.with_recall_resident(
                        &caller,
                        pinned_reader.as_deref(),
                        |reader, scope, binding| {
                            let result = query.execute(reader, deadline, txn_context, |subject| {
                                #[cfg(feature = "wal-crash-test-hooks")]
                                tracing::debug!("recall worker key lookup");
                                scope.replay_payload_key(binding, subject)
                            });
                            #[cfg(feature = "wal-crash-test-hooks")]
                            tracing::debug!(
                                cancelled = matches!(
                                    &result,
                                    Err(OpError::RecallInterrupted(
                                        brain_planner::executor::QueryInterrupted::Cancelled
                                    ))
                                ),
                                "recall worker finished"
                            );
                            result
                        },
                    )
                })
            })
            .await
    }

    /// Refuse a statement edit addressed to a claim by id. A claim lives in its generation, which
    /// serves STATEMENT_GET, STATEMENT_LIST, STATEMENT_HISTORY and RECALL; no statement-store edit
    /// reaches it.
    #[must_use]
    pub fn refuse_statement_operation(operation: &'static str) -> OpError {
        OpError::InvalidRequest(format!(
            "{operation} is not supported on an exact space: its claims are read through STATEMENT_GET, STATEMENT_LIST, STATEMENT_HISTORY and RECALL"
        ))
    }

    /// Refuse a request whose namespace-store effect would leave the exact
    /// generation untouched while reporting success.
    #[must_use]
    pub fn refuse_exact_space_operation(operation: &'static str) -> OpError {
        OpError::InvalidRequest(format!("{operation} is not supported on an exact space"))
    }

    /// Refuse a graph edit no exact generation records. A space's graph is
    /// written by extraction, ENTITY_CREATE and RELATION_CREATE only.
    #[must_use]
    pub fn refuse_graph_operation(operation: &'static str) -> OpError {
        OpError::InvalidRequest(format!(
            "{operation} is not supported on an exact space: its graph is written by extraction, ENTITY_CREATE and RELATION_CREATE"
        ))
    }

    fn namespace_name(&self, namespace: NamespaceId) -> Result<String, OpError> {
        let txn = self.stores.shared().read_txn().map_err(unavailable)?;
        brain_metadata::namespace::namespace_name(&txn, namespace)
            .map_err(unavailable)?
            .ok_or_else(|| unavailable("namespace has no registered name"))
    }

    fn with_recall_resident<T>(
        &self,
        caller: &RequestCaller,
        pinned: Option<&ResidentSpaceUse>,
        read: impl FnOnce(
            &ResidentSpaceUse,
            &GenerationRootKeys<'_, Arc<FileReplica>>,
            GenerationBindingId,
        ) -> Result<T, OpError>,
    ) -> Result<T, OpError> {
        require_scope(caller)?;
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        let ready = self.ready_for(&mut owner, namespace, caller.space_id)?;
        let identity = ready.resident.identity();
        let owned;
        let operation = match pinned {
            Some(pinned) if pinned.identity() == identity => pinned,
            Some(_) => return Err(OpError::TxnNotFound),
            None => {
                owned = ready.resident.try_acquire(identity).map_err(use_refusal)?;
                &owned
            }
        };
        let binding = ready.binding;
        ready
            .custody
            .write(|keystore, ring| {
                let keys = GenerationRootKeys::new(identity, keystore, ring)?;
                Ok(read(operation, &keys, binding))
            })
            .map_err(custody_refusal)?
    }

    fn with_resident<T>(
        &self,
        caller: &RequestCaller,
        read: impl FnOnce(
            &ResidentSpaceUse,
            &GenerationRootKeys<'_, Arc<FileReplica>>,
            GenerationBindingId,
        ) -> Result<T, OpError>,
    ) -> Result<T, OpError> {
        self.with_recall_resident(caller, None, read)
    }

    fn authenticated_namespace(
        &self,
        owner: &SpaceOwner,
        caller: &RequestCaller,
    ) -> Result<NamespaceId, OpError> {
        owner_serves(owner)?;
        self.resolve_authenticated_namespace(caller)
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

    fn ready_for<'a>(
        &self,
        owner: &'a mut SpaceOwner,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<&'a mut ReadySpace, OpError> {
        self.custody
            .sources()
            .ok_or_else(|| unavailable("generation custody is unavailable"))?;

        let catalog = self.stores.catalog();
        let paths = catalog
            .lookup(namespace)
            .ok_or_else(|| unavailable("namespace address is unavailable"))?;
        if !std::fs::symlink_metadata(paths.metadata_db())
            .map_err(unavailable)?
            .is_file()
        {
            return Err(unavailable("namespace has no existing control store"));
        }
        let control = self.stores.get(namespace).map_err(unavailable)?;
        let previous = std::mem::replace(&mut owner.state, ResidentState::Empty);
        let (custody, cached) = match previous {
            ResidentState::Ready(ready) if ready.namespace == namespace => (
                ready.custody,
                Some((ready.resident, ready.placement, ready.binding)),
            ),
            other => {
                drop(other);
                let custody = self.custody.existing(&paths)?;
                self.custody.release_idle();
                (custody, None)
            }
        };
        let select_with = |keystore: &mut GenerationKeystore<Arc<FileReplica>>,
                           ring: &KeyRing|
         -> Result<_, OpError> {
            #[cfg(feature = "wal-crash-test-hooks")]
            {
                let marker = paths.root().join(format!("retire-generation-{}", space.0));
                match std::fs::metadata(&marker) {
                    Ok(_) => {
                        let placement =
                            SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                                .and_then(|placements| placements.lookup(space))
                                .map_err(unavailable)?
                                .ok_or_else(|| {
                                    unavailable("retirement fixture requires a placement")
                                })?;
                        let scope =
                            brain_metadata::GenerationKeyScope::new(placement.intent().identity())
                                .map_err(unavailable)?;
                        let signer = self
                            .custody
                            .sources()
                            .ok_or_else(|| unavailable("generation custody is unavailable"))?
                            .signer()
                            .map_err(unavailable)?;
                        keystore
                            .destroy_root(&signer, scope.names(), now_unix_nanos()? / 1_000_000)
                            .map_err(unavailable)?;
                        std::fs::remove_file(marker).map_err(unavailable)?;
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(unavailable(error)),
                }
            }
            let selected = select_active_space(
                &control,
                catalog,
                namespace,
                space,
                keystore,
                ring,
                NonZeroU64::MIN,
            )
            .map_err(selection_failure)?;
            let placement = selected.placement();
            let PlacementState::Active(evidence) = placement.state() else {
                return Err(unavailable("space placement is no longer active"));
            };
            let binding =
                GenerationBindingId::from_bytes(evidence.key_binding()).map_err(unavailable)?;
            Ok((placement, binding, selected.pin().map_err(unavailable)?))
        };
        let select = || -> Result<_, OpError> {
            custody
                .write(|keystore, ring| Ok(select_with(keystore, ring)))
                .map_err(custody_refusal)?
        };
        let selection = select();
        let (placement, binding, pin) = match selection {
            Ok(selection) => selection,
            Err(error) => {
                if let Some((resident, placement, binding)) = cached {
                    // Failure to select a different space does not revoke this resident.
                    if resident.identity().space() != space {
                        owner.state = ResidentState::Ready(ReadySpace {
                            resident,
                            custody,
                            namespace,
                            placement,
                            binding,
                        });
                    }
                }
                return Err(error);
            }
        };
        let resident = match cached {
            Some((resident, previous, _)) if previous == placement => resident,
            other => {
                drop(other);
                self.open_cold_space(owner, namespace, placement, pin, || {
                    let (reselected, _, pin) = select()?;
                    if reselected != placement {
                        return Err(unavailable("space placement changed before repair"));
                    }
                    Ok(pin)
                })?
            }
        };
        owner.state = ResidentState::Ready(ReadySpace {
            resident,
            custody,
            namespace,
            placement,
            binding,
        });
        Ok(ready_state(&mut owner.state))
    }

    #[cfg(feature = "wal-crash-test-hooks")]
    fn fixture_selected_identity(&self, selected: SpaceIdentity) -> Result<SpaceIdentity, OpError> {
        let paths = brain_storage::NamespacePaths::at(
            self.stores.catalog().shard_root(),
            selected.namespace(),
        );
        let marker = paths
            .root()
            .join(format!("replace-generation-{}", selected.space().0));
        let bytes = match std::fs::read(marker) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(selected),
            Err(error) => return Err(unavailable(error)),
        };
        let generation = uuid::Uuid::from_slice(&bytes).map_err(unavailable)?;
        SpaceIdentity::new(selected.namespace(), selected.space(), generation).map_err(unavailable)
    }

    fn open_cold_space(
        &self,
        owner: &mut SpaceOwner,
        namespace: NamespaceId,
        placement: SpacePlacement,
        pin: PublishedSpaceRecords,
        repin: impl FnOnce() -> Result<PublishedSpaceRecords, OpError>,
    ) -> Result<ResidentSpaceRecords, OpError> {
        let cache = NonZeroUsize::new(brain_metadata::page_cache::metadata_bytes())
            .unwrap_or(NonZeroUsize::MIN);
        let catalog = self.stores.catalog();
        let Some(proof) = &self.reconciled_wal else {
            return ResidentSpaceRecords::open(pin, namespace, catalog, cache, 1)
                .map_err(unavailable);
        };
        let journal = proof
            .journal(&self.stores)
            .map_err(|error| repair_fault(owner, error))?;
        let pending = journal
            .pending()
            .map_err(|error| repair_fault(owner, error))?;
        let target = SpaceRepairTarget::from_active(namespace, placement).map_err(unavailable)?;
        let mut intent = pending.filter(|intent| {
            let original = intent.target();
            original.namespace() == namespace
                && original.identity().space() == target.identity().space()
        });
        if let Some(existing) = intent {
            if existing.target() != target
                || existing.resolved_through().raw() > proof.through().raw()
            {
                return Err(repair_fault(
                    owner,
                    "pending repair does not match the current owner or WAL prefix",
                ));
            }
        }
        let resident = match ResidentSpaceRecords::open(pin, namespace, catalog, cache, 1) {
            Ok(resident) => resident,
            Err(ResidentSpaceRecordsError::Records(SpaceRecordsError::RepairRequired)) => {
                if pending.is_some() && intent.is_none() {
                    return Err(unavailable(SpaceRepairJournalError::Occupied));
                }
                let persisted = journal
                    .begin(target, proof.through())
                    .map_err(|error| repair_fault(owner, error))?;
                intent = Some(persisted);
                let pin = repin().map_err(|error| repair_fault(owner, error))?;
                ResidentSpaceRecords::open_after_wal_reconciliation(
                    pin, namespace, catalog, cache, 1,
                )
                .map_err(|error| repair_fault(owner, error))?
            }
            Err(error) => return Err(unavailable(error)),
        };
        let through = intent.map_or_else(
            || Lsn(self.watermark.load()),
            |intent| intent.resolved_through(),
        );
        resident
            .require_resolved_through(through)
            .map_err(|error| repair_fault(owner, error))?;
        if let Some(verified) = intent {
            journal
                .complete(verified)
                .map_err(|error| repair_fault(owner, error))?;
            tracing::info!(namespace_id = namespace.raw(), space_id = %target.identity().space().0,
                resolved_lsn = through.raw(), "space records repair reconciled");
        }
        Ok(resident)
    }
}

fn repair_fault(owner: &mut SpaceOwner, error: impl std::fmt::Display) -> OpError {
    owner.state = ResidentState::RepairFaulted;
    tracing::error!(error = %error, "space records repair admission failed");
    unavailable(error)
}

fn ready_state(state: &mut ResidentState) -> &mut ReadySpace {
    let ResidentState::Ready(ready) = state else {
        unreachable!("admission holds the ready space");
    };
    ready
}

fn take_ready(state: &mut ResidentState) -> ReadySpace {
    let ResidentState::Ready(ready) = std::mem::replace(state, ResidentState::Empty) else {
        unreachable!("admission holds the ready space");
    };
    ready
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

/// An owner that is mid-operation or faulted serves no new request.
fn owner_serves(owner: &SpaceOwner) -> Result<(), OpError> {
    match &owner.state {
        ResidentState::Pending(_)
        | ResidentState::PendingTransaction(_)
        | ResidentState::PendingClaim(_)
        | ResidentState::PendingDerivation(_) => Err(owner_busy()),
        ResidentState::Faulted(_) | ResidentState::RepairFaulted => Err(owner_faulted()),
        ResidentState::Empty | ResidentState::Ready(_) => Ok(()),
    }
}
