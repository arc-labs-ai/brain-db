//! Shard-owned blocking access to an authenticated space generation.

#![deny(clippy::await_holding_lock)]

use std::collections::BTreeSet;
use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::Bound;
#[cfg(feature = "wal-crash-test-hooks")]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_core::{
    EntityId, EntityTypeId, ExtractorId, MemoryId, MemoryKind, NamespaceId, RelationId, RequestId,
    SessionId, SpaceId, StatementId, StatementKind, SubjectId, TrustTier, VECTOR_DIM,
};
use brain_crypto::{FileReplica, GenerationBindingId, GenerationKeystore, KeyRing};
use brain_metadata::{
    derivation_pending_clear, derivation_pending_list, derivation_pending_mark,
    read_space_derivation_receipt, DerivationOrigin, DerivationSettlement, DerivedEntity,
    DerivedGraph, DerivedNode, DerivedRelation, QualifiedName, SpaceDerivation,
    SpaceDerivationApplied, SpaceDerivationCorruption, SpaceDerivationError,
};
use brain_metadata::{
    select_active_space, tables::memory::MemorySubject, GenerationPayloadKey, GenerationRootKeys,
    PlacementState, PublishedSpaceRecords, SpaceClaim as GenerationClaim, SpaceClaimCorruption,
    SpaceClaimError, SpaceEncodeReceipt, SpacePlacement, SpacePlacements, SpaceProvisionOutcome,
    SpacePublicationContinuation, SpaceRecordsError, SpaceRepairJournalError, SpaceRepairTarget,
    StagedSpaceRegistration,
};
use brain_ops::handlers::encode::{encode_ack, PreparedNativeEncode, ValidatedNativeEncode};
use brain_ops::handlers::statement::validate_statement_create_request;
use brain_ops::handlers::txn::TxnAuthority;
use brain_ops::index::text_indexer::{LexicalChange, LexicalUpdates};
use brain_ops::write::{Phase, SpaceEncodeIntent, SpaceEncodeRequestKey, Write, WriteId};
use brain_ops::writer::{
    wal_map::space_encode_to_wal_payload, ChannelWalSink, WalSink, WalSinkError,
};
use brain_ops::{
    NativeSingleOperation, OpError, OpsContext, RealWriterHandle, RedbCommittedWatermark,
    RequestCaller, SingleOperationMember,
};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::{ResidentSpaceRecords, ResidentSpaceRecordsError, ResidentSpaceUse};
use brain_protocol::envelope::response::{ResponseBody, TxnAbortResponse, TxnCommitResponse};
use brain_protocol::ops::memory::{RecallRequest, RecallResponseFrame};
use brain_protocol::{
    EncodeRequest, EncodeResponse, EvidenceRefWire, MemoryInspectRequest, MemoryInspectResponse,
    QueryExplainRequest, QueryExplainResponse, SpaceCreateRequest, SpaceCreateResponse,
    StatementCreateRequest, StatementCreateResponse, StatementObjectWire, StatementValueWire,
    WaitMode,
};
use brain_protocol::{TxnBeginRequest, TxnBeginResponse};
use brain_storage::wal::{
    payload::{
        ClaimWriter, ForgetPayload, ForgetReason, LinkPayload, SpaceClaim as WalClaim,
        SpaceClaimPayload, SpaceClaimPayloadError, SpaceDerivationOrigin, SpaceDerivationPayload,
        SpaceEncodeEffects, SpaceEncodePayload, SpaceTransactionOperation, SpaceTransactionPayload,
        UnlinkPayload,
    },
    Lsn, WalRecord,
};
use brain_storage::SpaceIdentity;
use brain_workers::workers::{
    PortFuture, SpaceDerivationCommitted, SpaceDerivationInput, SpaceDerivationPort,
    SpaceDerivationPortError, SpaceDerivationTarget,
};
use parking_lot::Mutex;

use super::keys::KeystoreKeySources;
use super::space_recovery::ReconciledSpaceWal;

mod admin;
mod backlog;
mod custody;
mod registry;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub use tests::published_encode_fixture;

pub use admin::{SpaceRequeueOutcome, SpaceRequeueReport};
pub use backlog::SpaceDerivationBacklog;
use custody::{CustodyCache, CustodyError, NamespaceCustody};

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

struct SpaceOwner {
    state: ResidentState,
    last_admission: u64,
    derivation: PendingSpaces,
}

/// Spaces known to hold memories awaiting derivation. The durable record is
/// the hint in each namespace control store; this bounded set spares an
/// ENCODE a control-store commit once its space is marked.
#[derive(Default)]
struct PendingSpaces {
    loaded: bool,
    truncated: bool,
    spaces: BTreeSet<SpaceDerivationTarget>,
}

/// The most marked spaces the owner holds in memory.
const MAX_PENDING_SPACES: usize = 4096;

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
    keys: GenerationPayloadKey,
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

/// A derivation staged under the owner, waiting for its WAL append.
struct StagedDerivation {
    admission: u64,
    record: WalRecord,
}

/// A graph write either answers a recorded request or appends its record.
enum PreparedGraph {
    Repeat(Box<ResponseBody>),
    Append {
        staged: StagedDerivation,
        answer: GraphAnswer,
    },
}

/// Which id a committed graph write answers with.
#[derive(Clone, Copy)]
enum GraphAnswer {
    Entity,
    Relation,
}

enum PreparedClaim {
    Repeat(StatementCreateResponse),
    Append {
        admission: u64,
        record: WalRecord,
        response: StatementCreateResponse,
    },
}

struct PendingSpaceTransaction {
    operation: ResidentSpaceUse,
    keys: Option<GenerationPayloadKey>,
    payload: brain_storage::wal::payload::SpaceTransactionPayload,
    ready: ReadySpace,
    admission: u64,
    transaction_id: [u8; 16],
    settlement: TransactionSettlement,
    lexical: Vec<LexicalChange>,
}

/// How a committed space transaction answers its caller.
enum TransactionSettlement {
    /// TXN_COMMIT: the scoped transaction is marked committed in its store.
    Scoped {
        authority: TxnAuthority,
        store: Arc<brain_ops::TxnStore>,
        operations_applied: u32,
        committed_at_unix_nanos: u64,
    },
    /// A single operation answers what its preview decided.
    Single(ResponseBody),
    /// An operator restore or requeue answers what its staging decided.
    Admin,
}

enum SettledTransaction {
    Scoped(TxnCommitResponse),
    Single(Box<ResponseBody>),
    Admin,
}

/// A transaction either answers without a write or appends its WAL record.
enum PreparedSpaceTransaction<R> {
    Replay(R),
    Append { record: WalRecord, admission: u64 },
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

struct EncodeTicket(EncodeAdmission);

enum PreparedEncode {
    Repeat(SpaceEncodeReceipt),
    Append {
        ticket: EncodeTicket,
        record: WalRecord,
    },
}

enum NativeEncodeCheck {
    Receipt(SpaceEncodeReceipt),
    NeedsInsert {
        operation: ResidentSpaceUse,
        has_active_schema: bool,
    },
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

impl ContentHitQuery {
    #[cfg(test)]
    pub fn new(input: ContentHitQueryInput) -> Result<Self, OpError> {
        let ContentHitQueryInput {
            identity,
            namespace,
            request_id,
            request_digest,
            content_hash,
            session_id,
            subject,
            tier,
            has_active_schema,
        } = input;
        if namespace.is_system() {
            return Err(OpError::InvalidRequest(
                "ENCODE requires a user namespace".into(),
            ));
        }
        if request_digest == [0; 32] {
            return Err(OpError::InvalidRequest(
                "ENCODE requires its canonical request digest".into(),
            ));
        }
        Ok(Self {
            identity,
            namespace,
            request_id,
            request_digest,
            content_hash,
            session_id,
            subject,
            tier,
            has_active_schema,
        })
    }

    fn from_prepared(prepared: &PreparedNativeEncode) -> Option<Self> {
        Some(Self {
            identity: prepared.identity(),
            namespace: prepared.namespace(),
            request_id: prepared.request_id(),
            request_digest: *prepared.request_digest(),
            content_hash: prepared.content_hash()?,
            session_id: prepared.session_id(),
            subject: prepared.subject(),
            tier: prepared.tier(),
            has_active_schema: false,
        })
    }

    fn with_schema(mut self, has_active_schema: bool) -> Self {
        self.has_active_schema = has_active_schema;
        self
    }

    fn authorize_actor(
        &self,
        caller: &RequestCaller,
        namespace: NamespaceId,
    ) -> Result<(), OpError> {
        require_encode_actor(caller, namespace, self.namespace, self.subject, self.tier)
    }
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

    /// Commit the ordered scoped transaction through its pinned generation WAL
    /// and exact records database. A synced record remains replay-required if
    /// its outcome becomes ambiguous.
    pub async fn commit_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        transaction_id: [u8; 16],
        store: Arc<brain_ops::TxnStore>,
    ) -> Result<TxnCommitResponse, OpError> {
        let caller = self
            .clone()
            .transaction_caller(caller, transaction_id, Arc::clone(&store))
            .await?;
        require_scope(&caller)?;
        let owner = self.clone();
        let staged = glommio::executor()
            .spawn_blocking(move || {
                let mut owner_state = owner.owner.try_lock().ok_or_else(owner_busy)?;
                let namespace = owner.authenticated_namespace(&owner_state, &caller)?;
                let ready = owner.ready_for(&mut owner_state, namespace, caller.space_id)?;
                let identity = ready.resident.identity();
                if let Some(receipt) = ready
                    .resident
                    .transaction_receipt(brain_core::TxnId(uuid::Uuid::from_bytes(transaction_id)))
                    .map_err(use_refusal)?
                {
                    return Ok(PreparedSpaceTransaction::Replay(TxnCommitResponse {
                        txn_id: transaction_id,
                        committed_at_unix_nanos: receipt.committed_at_unix_nanos(),
                        operations_applied: receipt.operations_applied(),
                    }));
                }
                #[cfg(feature = "wal-crash-test-hooks")]
                let identity = owner.fixture_selected_identity(identity)?;
                let authority = transaction_authority(
                    identity,
                    namespace,
                    caller.mention_subject(),
                    caller.trust_tier(),
                    &caller,
                )?;
                let claim = store.claim_scoped_for_commit(transaction_id, &authority)?;
                match claim {
                    brain_ops::handlers::txn::ScopedCommitClaim::Replay(response) => {
                        Ok(PreparedSpaceTransaction::Replay(response))
                    }
                    brain_ops::handlers::txn::ScopedCommitClaim::Claimed { buffer, authority } => {
                        let operations_applied = buffer.ops_count();
                        if operations_applied == 0 {
                            let committed_at_unix_nanos = now_unix_nanos()?;
                            store.mark_scoped_committed(
                                transaction_id,
                                &authority,
                                brain_ops::handlers::txn::TxnFinalCommit {
                                    committed_at_unix_nanos,
                                    operations_applied: 0,
                                },
                            )?;
                            return Ok(PreparedSpaceTransaction::Replay(TxnCommitResponse {
                                txn_id: transaction_id,
                                committed_at_unix_nanos,
                                operations_applied: 0,
                            }));
                        }

                        let namespace = authority.namespace();
                        let identity = authority.identity();
                        let admission = match owner_state.last_admission.checked_add(1) {
                            Some(admission) => admission,
                            None => {
                                store.restore_scoped_commit(transaction_id, &authority, buffer)?;
                                return Err(OpError::PermanentFault(
                                    "space admission sequence exhausted".into(),
                                ));
                            }
                        };
                        let committed_at_unix_nanos = match now_unix_nanos() {
                            Ok(timestamp) => timestamp,
                            Err(error) => {
                                store.restore_scoped_commit(transaction_id, &authority, buffer)?;
                                return Err(error);
                            }
                        };
                        let payload = match (|| {
                            let ready =
                                owner.ready_for(&mut owner_state, namespace, authority.space())?;
                            if ready.resident.identity() != identity {
                                return Err(OpError::TxnNotFound);
                            }
                            let operation =
                                ready.resident.try_acquire(identity).map_err(use_refusal)?;
                            let subject = authority.subject();
                            if buffer.encodes.iter().any(|entry| {
                                entry.subject.map(|subject| subject.subject()) != subject
                                    || entry.tier != authority.tier()
                            }) {
                                return Err(OpError::InvalidRequest(
                                    "transaction ENCODE actors do not match begin authority".into(),
                                ));
                            }
                            let binding = ready.binding;
                            let keys = if buffer.encodes.is_empty() {
                                None
                            } else {
                                Some(
                                    ready
                                        .custody
                                        .write(|keystore, ring| {
                                            GenerationRootKeys::new(identity, keystore, ring)?
                                                .admit_payload_key(binding, subject)
                                        })
                                        .map_err(custody_refusal)?,
                                )
                            };
                            let (payload, lexical) = space_transaction_payload(
                                identity,
                                namespace,
                                brain_core::TxnId(uuid::Uuid::from_bytes(transaction_id)),
                                committed_at_unix_nanos,
                                &buffer,
                                owner.stores.catalog(),
                                keys.as_ref(),
                            )?;
                            if !buffer.encodes.is_empty() {
                                owner.mark_derivation_pending(
                                    &mut owner_state.derivation,
                                    namespace,
                                    authority.space(),
                                )?;
                            }
                            Ok::<_, OpError>((operation, keys, payload, lexical))
                        })() {
                            Ok(payload) => {
                                let ready = take_ready(&mut owner_state.state);
                                let (operation, keys, payload, lexical) = payload;
                                (operation, keys, payload, lexical, ready)
                            }
                            Err(error) => {
                                store.restore_scoped_commit(transaction_id, &authority, buffer)?;
                                return Err(error);
                            }
                        };
                        let (operation, keys, payload, lexical, ready) = payload;
                        owner_state.last_admission = admission;
                        let record = payload.wal_record();
                        owner_state.state =
                            ResidentState::PendingTransaction(PendingSpaceTransaction {
                                operation,
                                keys,
                                payload,
                                ready,
                                admission,
                                transaction_id,
                                settlement: TransactionSettlement::Scoped {
                                    authority,
                                    store,
                                    operations_applied,
                                    committed_at_unix_nanos,
                                },
                                lexical,
                            });
                        Ok(PreparedSpaceTransaction::Append { record, admission })
                    }
                }
            })
            .await?;

        let (record, admission) = match staged {
            PreparedSpaceTransaction::Replay(response) => return Ok(response),
            PreparedSpaceTransaction::Append { record, admission } => (record, admission),
        };
        match self.append_space_transaction(record, admission).await? {
            SettledTransaction::Scoped(response) => Ok(response),
            SettledTransaction::Single(_) | SettledTransaction::Admin => Err(OpError::Internal(
                "transaction commit settled as a single operation".into(),
            )),
        }
    }

    /// Commit a FORGET, LINK or UNLINK outside a transaction in the caller's
    /// exact generation, as a one-operation transaction named by its request
    /// ID. The WAL record is synced before the generation applies it and
    /// before the answer; a retry of a committed request answers without a
    /// second write, and the same request ID with different inputs is a
    /// conflict. An UNLINK that finds no edge commits a no-op member, so its
    /// retry answers `removed: false` and never removes an edge made since.
    pub async fn single_operation(
        self: Arc<Self>,
        caller: RequestCaller,
        operation: NativeSingleOperation,
    ) -> Result<ResponseBody, OpError> {
        require_scope(&caller)?;
        let owner = Arc::clone(&self);
        let staged = glommio::executor()
            .spawn_blocking(move || owner.stage_single_operation(&caller, &operation))
            .await?;
        let (record, admission) = match staged {
            PreparedSpaceTransaction::Replay(response) => return Ok(response),
            PreparedSpaceTransaction::Append { record, admission } => (record, admission),
        };
        match self.append_space_transaction(record, admission).await? {
            SettledTransaction::Single(response) => Ok(*response),
            SettledTransaction::Scoped(_) | SettledTransaction::Admin => Err(OpError::Internal(
                "single operation settled as a transaction commit".into(),
            )),
        }
    }

    /// Decide a single operation against the generation and stage its
    /// one-member transaction, all under the owner lock so no other owner
    /// write interleaves between the decision and the commit.
    fn stage_single_operation(
        &self,
        caller: &RequestCaller,
        single: &NativeSingleOperation,
    ) -> Result<PreparedSpaceTransaction<ResponseBody>, OpError> {
        let mut owner_state = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner_state, caller)?;
        let catalog = self.stores.catalog();
        let transaction_id = single.transaction_id();
        let ready = self.ready_for(&mut owner_state, namespace, caller.space_id)?;
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let one_member = |at_unix_nanos: u64, member: SingleOperationMember| {
            let mut lexical = Vec::new();
            let member = space_transaction_member(
                identity,
                namespace,
                member.operation(),
                catalog,
                None,
                &mut lexical,
            )?;
            let payload = SpaceTransactionPayload::new_group(
                identity,
                transaction_id,
                at_unix_nanos,
                vec![member],
            )
            .map_err(unavailable)?;
            Ok::<_, OpError>((payload, lexical))
        };
        if let Some(receipt) = operation
            .transaction_receipt(transaction_id)
            .map_err(use_refusal)?
        {
            let committed_at = receipt.committed_at_unix_nanos();
            let digest_of = |member: SingleOperationMember| {
                one_member(committed_at, member)
                    .map(|(payload, _)| *blake3::hash(&payload.encode_to_bytes()).as_bytes())
            };
            let noop = if digest_of(single.member_at(committed_at))? == receipt.payload_digest() {
                false
            } else if let Some(member) = single.noop_member_at(committed_at) {
                if digest_of(member)? != receipt.payload_digest() {
                    return Err(OpError::Conflict(
                        "request_id was used with different inputs".into(),
                    ));
                }
                true
            } else {
                return Err(OpError::Conflict(
                    "request_id was used with different inputs".into(),
                ));
            };
            return Ok(PreparedSpaceTransaction::Replay(
                single.replay_response(committed_at, noop),
            ));
        }
        let committed_at_unix_nanos = now_unix_nanos()?;
        let (response, member) = single
            .preview(&operation, committed_at_unix_nanos)?
            .into_parts();
        let Some(member) = member else {
            return Ok(PreparedSpaceTransaction::Replay(response));
        };
        let admission = owner_state
            .last_admission
            .checked_add(1)
            .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
        let (payload, lexical) = one_member(committed_at_unix_nanos, member)?;
        let record = payload.wal_record();
        let ready = take_ready(&mut owner_state.state);
        owner_state.last_admission = admission;
        owner_state.state = ResidentState::PendingTransaction(PendingSpaceTransaction {
            operation,
            keys: None,
            payload,
            ready,
            admission,
            transaction_id: *transaction_id.0.as_bytes(),
            settlement: TransactionSettlement::Single(response),
            lexical,
        });
        Ok(PreparedSpaceTransaction::Append { record, admission })
    }

    /// Sync a staged transaction's WAL record, apply it to the pinned
    /// generation, and publish its keyword-index changes once committed.
    async fn append_space_transaction(
        self: &Arc<Self>,
        record: WalRecord,
        admission: u64,
    ) -> Result<SettledTransaction, OpError> {
        let outcome = self.wal.append(record).await;
        #[cfg(feature = "wal-crash-test-hooks")]
        if let (Some(marker), Ok(lsn)) = (&self.wal_sync_marker, &outcome) {
            std::fs::write(marker, lsn.raw().to_string())
                .expect("write post-sync transaction crash-test marker");
            loop {
                glommio::timer::sleep(std::time::Duration::from_secs(60)).await;
            }
        }
        let owner = Arc::clone(self);
        let (settled, lexical) = glommio::executor()
            .spawn_blocking(move || owner.finish_space_transaction(admission, outcome))
            .await?;
        self.lexical.publish_all(lexical, None).await;
        Ok(settled)
    }

    /// Settle the pending transaction. A committed transaction also answers
    /// the lexical changes its records made.
    fn finish_space_transaction(
        &self,
        admission: u64,
        outcome: Result<Lsn, WalSinkError>,
    ) -> Result<(SettledTransaction, Vec<LexicalChange>), OpError> {
        let mut owner = self.owner.lock();
        if !matches!(&owner.state, ResidentState::PendingTransaction(pending) if pending.admission == admission)
        {
            return Err(OpError::Internal(
                "transaction completion does not match pending admission".into(),
            ));
        }
        let ResidentState::PendingTransaction(pending) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified pending transaction while holding its lock");
        };
        let PendingSpaceTransaction {
            operation,
            keys,
            payload,
            ready,
            transaction_id,
            settlement,
            lexical,
            ..
        } = pending;
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => {
                let detail = error.to_string();
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id: RequestId(uuid::Uuid::from_bytes(transaction_id)),
                    lsn: None,
                });
                tracing::error!(error = %detail, "space transaction WAL disposition is unresolved");
                return Err(match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                });
            }
        };
        let apply = operation.commit_transaction(
            ready.placement,
            lsn,
            &payload,
            keys.as_ref()
                .map(|key| key as &dyn brain_metadata::SubjectDataKeys),
        );
        if apply.is_ok() {
            self.derivation_backlog.measure(ready.namespace, &operation);
        }
        drop(operation);
        drop(keys);
        match apply {
            Ok(_) => {
                self.watermark.commit(lsn.raw(), lsn.raw());
                let settled = match settlement {
                    TransactionSettlement::Scoped {
                        authority,
                        store,
                        operations_applied,
                        committed_at_unix_nanos,
                    } => {
                        if store
                            .mark_scoped_committed(
                                transaction_id,
                                &authority,
                                brain_ops::handlers::txn::TxnFinalCommit {
                                    committed_at_unix_nanos,
                                    operations_applied,
                                },
                            )
                            .is_err()
                        {
                            owner.state = ResidentState::Faulted(FaultedSpace {
                                ready,
                                request_id: RequestId(uuid::Uuid::from_bytes(transaction_id)),
                                lsn: Some(lsn),
                            });
                            return Err(owner_faulted());
                        }
                        SettledTransaction::Scoped(TxnCommitResponse {
                            txn_id: transaction_id,
                            committed_at_unix_nanos,
                            operations_applied,
                        })
                    }
                    TransactionSettlement::Single(response) => {
                        SettledTransaction::Single(Box::new(response))
                    }
                    TransactionSettlement::Admin => SettledTransaction::Admin,
                };
                owner.state = ResidentState::Ready(ready);
                Ok((settled, lexical))
            }
            Err(error) => {
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id: RequestId(uuid::Uuid::from_bytes(transaction_id)),
                    lsn: Some(lsn),
                });
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space transaction needs replay reconciliation");
                Err(owner_faulted())
            }
        }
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

    /// Serve standalone ACK through the selected generation and its writer.
    /// The shard dispatch task holds this future through terminal disposition.
    pub async fn encode(
        self: Arc<Self>,
        caller: RequestCaller,
        request: EncodeRequest,
        ctx: &OpsContext,
        writer: Arc<RealWriterHandle>,
    ) -> Result<EncodeResponse, OpError> {
        let (txn_id, wait) = (request.txn_id, request.wait);
        let validated = ValidatedNativeEncode::new(request, &caller, &ctx.planner_ctx)?;
        if wait != WaitMode::Ack {
            return Err(OpError::InvalidRequest(
                "Derived ENCODE is unavailable on exact space storage".into(),
            ));
        }
        let owner = self.clone();
        let prepared_caller = caller.clone();
        let (namespace, identity) = glommio::executor()
            .spawn_blocking(move || {
                let mut state = owner.owner.try_lock().ok_or_else(owner_busy)?;
                let namespace = owner.authenticated_namespace(&state, &prepared_caller)?;
                let ready = owner.ready_for(&mut state, namespace, prepared_caller.space_id)?;
                Ok::<_, OpError>((namespace, ready.resident.identity()))
            })
            .await?;
        let prepared = validated.select(ctx, namespace, identity).await?;
        if let Some(txn_id) = txn_id {
            return self
                .encode_in_transaction(caller, txn_id, prepared, ctx, writer)
                .await;
        }
        let owner = self.clone();
        let prepared_caller = caller.clone();
        let (prepared, receipt) = glommio::executor()
            .spawn_blocking(move || {
                let mut state = owner.owner.try_lock().ok_or_else(owner_busy)?;
                let receipt =
                    match owner.check_native_encode(&mut state, &prepared_caller, &prepared)? {
                        NativeEncodeCheck::Receipt(receipt) => Some(receipt),
                        NativeEncodeCheck::NeedsInsert { .. } => None,
                    };
                Ok::<_, OpError>((prepared, receipt))
            })
            .await?;
        if let Some(receipt) = receipt {
            return Ok(encode_ack(&receipt));
        }
        if writer
            .embedding_model_fp_active()
            .is_some_and(|active| active != prepared.embedding_model_fp())
        {
            return Err(OpError::InvalidRequest(
                "selected ENCODE embedding model does not match the shard's active model".into(),
            ));
        }
        let vector = prepared.embed().await?;
        let owner = self.clone();
        let staged = glommio::executor()
            .spawn_blocking(move || owner.stage_native_encode(&caller, prepared, vector, &writer))
            .await?;
        let receipt = self.finish_staged_encode(staged).await?;
        Ok(encode_ack(&receipt))
    }

    async fn encode_in_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        prepared: PreparedNativeEncode,
        ctx: &OpsContext,
        writer: Arc<RealWriterHandle>,
    ) -> Result<EncodeResponse, OpError> {
        let authority = transaction_authority(
            prepared.identity(),
            prepared.namespace(),
            prepared.subject().map(MemorySubject::subject),
            prepared.tier(),
            &caller,
        )?;
        let request_id: [u8; 16] = prepared.request_id().into();
        let request_hash = *prepared.request_digest();
        let identity = prepared.identity();
        let namespace = prepared.namespace();
        let subject = prepared.subject();
        let tier = prepared.tier();
        let schema_name = caller.namespace.clone();
        let caller_for_preflight = caller.clone();
        let authority_for_preflight = authority.clone();
        let store = Arc::clone(&ctx.txn_store);
        let preflight_owner = self.clone();
        let (replay, has_active_schema) = glommio::executor()
            .spawn_blocking(move || {
                let mut owner = preflight_owner.owner.try_lock().ok_or_else(owner_busy)?;
                let authenticated_namespace =
                    preflight_owner.authenticated_namespace(&owner, &caller_for_preflight)?;
                require_encode_actor(
                    &caller_for_preflight,
                    authenticated_namespace,
                    namespace,
                    subject,
                    tier,
                )?;
                let operation = preflight_owner.acquire_encode(
                    &mut owner,
                    &caller_for_preflight,
                    authenticated_namespace,
                    identity,
                )?;
                let has_active_schema = preflight_owner.schema_presence(
                    &operation,
                    authenticated_namespace,
                    &schema_name,
                );
                let replay = store.scoped_encode_replay(
                    txn_id,
                    &authority_for_preflight,
                    request_id,
                    request_hash,
                )?;
                Ok::<_, OpError>((replay, has_active_schema))
            })
            .await?;
        if let Some(memory_id) = replay {
            return Ok(buffered_encode_ack(
                memory_id,
                identity.space(),
                prepared.session_id().raw(),
                prepared.embedding_model_fp(),
                has_active_schema,
            ));
        }

        let vector = prepared.embed().await?;
        let owner = self.clone();
        let caller_for_admission = caller.clone();
        let authority_for_admission = authority.clone();
        let store = Arc::clone(&ctx.txn_store);
        let schema_name = caller.namespace.clone();
        let session_id = prepared.session_id().raw();
        let embedding_model_fp = prepared.embedding_model_fp();
        let (memory_id, has_active_schema) = glommio::executor()
            .spawn_blocking(move || {
                let mut owner_state = owner.owner.try_lock().ok_or_else(owner_busy)?;
                let authenticated_namespace =
                    owner.authenticated_namespace(&owner_state, &caller_for_admission)?;
                require_encode_actor(
                    &caller_for_admission,
                    authenticated_namespace,
                    namespace,
                    subject,
                    tier,
                )?;
                let operation = owner.acquire_encode(
                    &mut owner_state,
                    &caller_for_admission,
                    authenticated_namespace,
                    identity,
                )?;
                let has_active_schema =
                    owner.schema_presence(&operation, authenticated_namespace, &schema_name);
                let slot = writer.reserve_memory_slot().map_err(|error| {
                    OpError::ExecError(brain_planner::ExecError::WriterFailed(error))
                })?;
                let memory_id = operation.memory_id_for_slot(slot).map_err(unavailable)?;
                let buffered = prepared.into_buffered_encode(
                    memory_id,
                    vector,
                    brain_ops::clock::now_unix_nanos(),
                )?;
                let memory_id =
                    store.admit_scoped_encode(txn_id, &authority_for_admission, buffered)?;
                Ok::<_, OpError>((memory_id, has_active_schema))
            })
            .await?;

        Ok(buffered_encode_ack(
            memory_id,
            identity.space(),
            session_id,
            embedding_model_fp,
            has_active_schema,
        ))
    }

    /// Resolve a content hit through the same checked owner used by ENCODE.
    #[cfg(test)]
    pub async fn content_hit(
        self: Arc<Self>,
        caller: RequestCaller,
        query: ContentHitQuery,
    ) -> Result<Option<SpaceEncodeReceipt>, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "ENCODE")?;
        require_scope(&caller)?;
        caller.require_space(query.identity.space(), "ENCODE")?;
        glommio::executor()
            .spawn_blocking(move || self.bind_content_hit(&caller, &query))
            .await
    }

    #[cfg(test)]
    fn bind_content_hit(
        &self,
        caller: &RequestCaller,
        query: &ContentHitQuery,
    ) -> Result<Option<SpaceEncodeReceipt>, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        query.authorize_actor(caller, namespace)?;
        let operation = self.acquire_encode(&mut owner, caller, namespace, query.identity)?;
        if let Some(receipt) = repeated_encode(&operation, query.request_id, &query.request_digest)?
        {
            return Ok(Some(receipt));
        }
        self.bind_content_at(&mut owner, &operation, query)
    }

    fn bind_content_at(
        &self,
        owner: &mut SpaceOwner,
        operation: &ResidentSpaceUse,
        query: &ContentHitQuery,
    ) -> Result<Option<SpaceEncodeReceipt>, OpError> {
        let result = {
            let ready = ready_state(&mut owner.state);
            let request = brain_metadata::ContentHitRequest::new(
                query.identity,
                query.namespace,
                query.request_id,
                query.request_digest,
                query.content_hash,
                query.session_id,
                query.subject,
            )
            .map_err(unavailable)?;
            let subject = query.subject.map(MemorySubject::subject);
            let payload_key = if operation
                .content_hit_mac_present(subject)
                .map_err(unavailable)?
            {
                let binding = ready.binding;
                Some(
                    ready
                        .custody
                        .write(|keystore, ring| {
                            GenerationRootKeys::new(query.identity, keystore, ring)?
                                .replay_payload_key(binding, subject)
                        })
                        .map_err(custody_refusal)?,
                )
            } else {
                None
            };
            operation.commit_content_hit(
                ready.placement,
                &request,
                query.has_active_schema,
                payload_key
                    .as_ref()
                    .map(|keys| keys as &dyn brain_metadata::SubjectDataKeys),
            )
        };
        self.finish_content_hit(owner, query.request_id, result)
    }

    fn acquire_encode(
        &self,
        owner: &mut SpaceOwner,
        caller: &RequestCaller,
        namespace: NamespaceId,
        identity: brain_storage::SpaceIdentity,
    ) -> Result<ResidentSpaceUse, OpError> {
        let ready = self.ready_for(owner, namespace, caller.space_id)?;
        if ready.resident.identity() != identity {
            return Err(OpError::Unauthorized(
                "ENCODE requires the prepared space generation".into(),
            ));
        }
        ready.resident.try_acquire(identity).map_err(use_refusal)
    }

    fn check_native_encode(
        &self,
        owner: &mut SpaceOwner,
        caller: &RequestCaller,
        prepared: &PreparedNativeEncode,
    ) -> Result<NativeEncodeCheck, OpError> {
        let namespace = self.authenticated_namespace(owner, caller)?;
        let query = ContentHitQuery::from_prepared(prepared);
        if let Some(query) = &query {
            query.authorize_actor(caller, namespace)?;
        } else {
            require_encode_actor(
                caller,
                namespace,
                prepared.namespace(),
                prepared.subject(),
                prepared.tier(),
            )?;
        }
        let operation = self.acquire_encode(owner, caller, namespace, prepared.identity())?;
        if let Some(receipt) =
            repeated_encode(&operation, prepared.request_id(), prepared.request_digest())?
        {
            return Ok(NativeEncodeCheck::Receipt(receipt));
        }
        let has_active_schema = self.schema_presence(&operation, namespace, &caller.namespace);
        if let Some(query) = query {
            if let Some(receipt) =
                self.bind_content_at(owner, &operation, &query.with_schema(has_active_schema))?
            {
                return Ok(NativeEncodeCheck::Receipt(receipt));
            }
        }
        Ok(NativeEncodeCheck::NeedsInsert {
            operation,
            has_active_schema,
        })
    }

    fn schema_presence(
        &self,
        operation: &ResidentSpaceUse,
        namespace: NamespaceId,
        name: &str,
    ) -> bool {
        let lookup = || -> Result<bool, String> {
            if let Some(present) = operation
                .declared_schema(name)
                .map_err(|error| error.to_string())?
            {
                return Ok(present);
            }
            let control = self
                .stores
                .get(namespace)
                .map_err(|error| error.to_string())?;
            let txn = control.read_txn().map_err(|error| error.to_string())?;
            Ok(brain_metadata::schema::declared::declared_vocabulary_exact(
                &txn,
                brain_metadata::DeclScope::base(name),
            )
            .map_err(|error| error.to_string())?
            .is_some_and(|schema| !schema.is_empty()))
        };
        match lookup() {
            Ok(present) => present,
            Err(error) => {
                tracing::warn!(namespace_id = namespace.raw(), error = %error, "schema presence unresolved for space ENCODE");
                false
            }
        }
    }

    fn stage_native_encode(
        &self,
        caller: &RequestCaller,
        prepared: PreparedNativeEncode,
        vector: [f32; VECTOR_DIM],
        writer: &RealWriterHandle,
    ) -> Result<PreparedEncode, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let (operation, has_active_schema) =
            match self.check_native_encode(&mut owner, caller, &prepared)? {
                NativeEncodeCheck::Receipt(receipt) => return Ok(PreparedEncode::Repeat(receipt)),
                NativeEncodeCheck::NeedsInsert {
                    operation,
                    has_active_schema,
                } => (operation, has_active_schema),
            };
        let slot = writer
            .reserve_memory_slot()
            .map_err(|error| OpError::ExecError(brain_planner::ExecError::WriterFailed(error)))?;
        let memory_id = operation.memory_id_for_slot(slot).map_err(unavailable)?;
        let request_id = prepared.request_id();
        let identity = prepared.identity();
        let subject = prepared.subject().map(MemorySubject::subject);
        let write = prepared.into_write(memory_id, vector, brain_ops::clock::now_unix_nanos())?;
        let intent = SpaceEncodeIntent::new(identity, self.stores.catalog(), request_id, write)
            .map_err(unavailable)?;
        self.stage_exact_encode(&mut owner, operation, &intent, subject, has_active_schema)
    }

    fn finish_content_hit(
        &self,
        owner: &mut SpaceOwner,
        request_id: RequestId,
        result: Result<
            Option<SpaceEncodeReceipt>,
            brain_planner::executor::ResidentSpaceRecordsError,
        >,
    ) -> Result<Option<SpaceEncodeReceipt>, OpError> {
        match result {
            Ok(receipt) => Ok(receipt),
            Err(brain_planner::executor::ResidentSpaceRecordsError::EncodeReceipt(
                brain_metadata::SpaceEncodeReceiptError::Conflict,
            )) => Err(OpError::Conflict(
                "ENCODE request_id was used with different inputs".into(),
            )),
            Err(
                error @ brain_planner::executor::ResidentSpaceRecordsError::EncodeReceipt(
                    brain_metadata::SpaceEncodeReceiptError::Commit(_),
                ),
            ) => {
                let ready = take_ready(&mut owner.state);
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id,
                    lsn: None,
                });
                tracing::error!(error = %error, "content-hit receipt commit requires reconciliation");
                Err(owner_faulted())
            }
            Err(error) => Err(unavailable(error)),
        }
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

    /// The detached shard dispatch owns this future through terminal storage
    /// disposition. A client can stop observing its reply independently.
    #[cfg(test)]
    pub async fn persist_encode(
        self: Arc<Self>,
        caller: RequestCaller,
        intent: SpaceEncodeIntent,
    ) -> Result<SpaceEncodeReceipt, OpError> {
        let owner = Arc::clone(&self);
        let prepared = glommio::executor()
            .spawn_blocking(move || owner.prepare_encode(&caller, &intent))
            .await?;
        self.finish_staged_encode(prepared).await
    }

    async fn finish_staged_encode(
        self: Arc<Self>,
        prepared: PreparedEncode,
    ) -> Result<SpaceEncodeReceipt, OpError> {
        let (ticket, record) = match prepared {
            PreparedEncode::Repeat(receipt) => return Ok(receipt),
            PreparedEncode::Append { ticket, record } => (ticket, record),
        };
        let outcome = self.wal.append(record).await;
        #[cfg(feature = "wal-crash-test-hooks")]
        if let (Some(marker), Ok(lsn)) = (&self.wal_sync_marker, &outcome) {
            std::fs::write(marker, lsn.raw().to_string())
                .expect("write post-sync crash-test marker");
            loop {
                glommio::timer::sleep(std::time::Duration::from_secs(60)).await;
            }
        }
        let owner = Arc::clone(&self);
        let (receipt, lexical) = glommio::executor()
            .spawn_blocking(move || owner.finish_encode(ticket, outcome))
            .await?;
        self.lexical.publish_all(lexical, None).await;
        Ok(receipt)
    }

    #[cfg(test)]
    fn prepare_encode(
        &self,
        caller: &RequestCaller,
        intent: &SpaceEncodeIntent,
    ) -> Result<PreparedEncode, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "ENCODE")?;
        require_scope(caller)?;
        let request = intent.request_key();
        let identity = request.identity();
        caller.require_space(identity.space(), "ENCODE")?;
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        let subject = authorize_encode(caller, namespace, intent)?;
        let operation = self.acquire_encode(&mut owner, caller, namespace, identity)?;
        if let Some(receipt) =
            repeated_encode(&operation, request.request_id(), intent.request_hash())?
        {
            return Ok(PreparedEncode::Repeat(receipt));
        }
        let candidate = operation
            .memory_id_for_slot(intent.memory_id().slot())
            .map_err(unavailable)?;
        if candidate != intent.memory_id() {
            return Err(OpError::Conflict(
                "ENCODE memory slot version has changed".into(),
            ));
        }
        self.stage_exact_encode(&mut owner, operation, intent, subject, false)
    }

    fn stage_exact_encode(
        &self,
        owner: &mut SpaceOwner,
        operation: ResidentSpaceUse,
        intent: &SpaceEncodeIntent,
        subject: Option<SubjectId>,
        has_active_schema: bool,
    ) -> Result<PreparedEncode, OpError> {
        let request = intent.request_key();
        let identity = request.identity();
        let sequence = owner
            .last_admission
            .checked_add(1)
            .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
        let ready = ready_state(&mut owner.state);
        let binding = ready.binding;
        let keys = ready.custody.write(|keystore, ring| {
            GenerationRootKeys::new(identity, keystore, ring)?.admit_payload_key(binding, subject)
        });
        let keys = match keys {
            Ok(keys) => keys,
            Err(CustodyError::Uncertain(error)) => {
                drop(operation);
                let ready = take_ready(&mut owner.state);
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id: request.request_id(),
                    lsn: None,
                });
                tracing::error!(error = %error, "space payload custody publication needs reconciliation");
                return Err(owner_faulted());
            }
            Err(error) => return Err(custody_refusal(error)),
        };
        let payload = space_encode_to_wal_payload(intent, &keys)
            .map_err(unavailable)?
            .with_effects(SpaceEncodeEffects::extraction(has_active_schema));
        let record = payload.wal_record();
        let namespace = ready_state(&mut owner.state).namespace;
        self.mark_derivation_pending(&mut owner.derivation, namespace, identity.space())?;
        let ready = take_ready(&mut owner.state);
        let admission = EncodeAdmission { sequence, request };
        owner.last_admission = sequence;
        owner.state = ResidentState::Pending(PendingEncode {
            operation,
            keys,
            payload,
            ready,
            admission,
            lexical: LexicalChange::of_write(intent.write()),
        });
        Ok(PreparedEncode::Append {
            ticket: EncodeTicket(admission),
            record,
        })
    }

    /// Settle the pending ENCODE. A committed ENCODE also answers the lexical
    /// changes its records made.
    fn finish_encode(
        &self,
        ticket: EncodeTicket,
        outcome: Result<Lsn, WalSinkError>,
    ) -> Result<(SpaceEncodeReceipt, Vec<LexicalChange>), OpError> {
        let mut owner = self.owner.lock();
        if !matches!(&owner.state, ResidentState::Pending(pending) if pending.admission == ticket.0)
        {
            return Err(OpError::Internal(
                "ENCODE completion does not match the pending admission".into(),
            ));
        }
        let ResidentState::Pending(pending) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified pending admission while holding its lock");
        };
        let PendingEncode {
            operation,
            keys,
            payload,
            ready,
            admission,
            lexical,
        } = pending;
        let (lsn, result) = match outcome {
            Ok(lsn) => {
                let result = operation.commit_encode(ready.placement, lsn, &payload, &keys);
                (Some(lsn), result.map_err(|error| {
                    tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space ENCODE needs replay reconciliation");
                    owner_faulted()
                }))
            }
            Err(error) => {
                tracing::error!(error = %error, "space ENCODE WAL disposition is unresolved");
                let refusal = match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                };
                (None, Err(refusal))
            }
        };
        if result.is_ok() {
            self.derivation_backlog.measure(ready.namespace, &operation);
        }
        drop(operation);
        drop(keys);
        match result {
            Ok(receipt) => {
                self.watermark
                    .commit(receipt.lsn().raw(), receipt.lsn().raw());
                owner.state = ResidentState::Ready(ready);
                Ok((receipt, lexical))
            }
            Err(error) => {
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id: admission.request.request_id(),
                    lsn,
                });
                Err(error)
            }
        }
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

    /// Serve a STATEMENT_CREATE as a claim of the caller's generation. The WAL record is durable
    /// before the response, and a failed apply faults the owner until replay reconciles it.
    /// A claim is read only through its declared cell, so it has no keyword-index document.
    pub async fn write_claim(
        self: Arc<Self>,
        caller: RequestCaller,
        body: brain_protocol::envelope::request::RequestBody,
    ) -> Result<StatementCreateResponse, OpError> {
        let brain_protocol::envelope::request::RequestBody::StatementCreate(request) = body else {
            return Err(OpError::InvalidRequest(
                "a claim write is a STATEMENT_CREATE".into(),
            ));
        };
        caller.require(brain_metadata::api_keys::bits::ENCODE, "GRAPH_WRITE")?;
        require_scope(&caller)?;
        if request.act_as.is_some() {
            return Err(OpError::InvalidRequest(
                "act_as is not supported on exact-space STATEMENT_CREATE".into(),
            ));
        }
        let owner = self.clone();
        let prepared = glommio::executor()
            .spawn_blocking(move || owner.stage_claim(&caller, request))
            .await?;
        let (admission, record, response) = match prepared {
            PreparedClaim::Repeat(response) => return Ok(response),
            PreparedClaim::Append {
                admission,
                record,
                response,
            } => (admission, record, response),
        };
        let outcome = self.wal.append(record).await;
        glommio::executor()
            .spawn_blocking(move || self.finish_claim(admission, outcome))
            .await?;
        Ok(response)
    }

    fn stage_claim(
        &self,
        caller: &RequestCaller,
        request: StatementCreateRequest,
    ) -> Result<PreparedClaim, OpError> {
        validate_statement_create_request(&request)?;
        let writer = caller.claim_writer()?;
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        let ready = self.ready_for(&mut owner, namespace, caller.space_id)?;
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let request_id = RequestId::from(request.request_id);
        if request.request_id == [0; 16] {
            return Err(OpError::InvalidRequest(
                "STATEMENT_CREATE requires a nonzero request_id".into(),
            ));
        }
        let digest = claim_request_digest(&request, &writer);
        if let Some(receipt) = operation.claim_receipt(request_id).map_err(unavailable)? {
            if receipt.request_digest() == digest {
                return Ok(PreparedClaim::Repeat(claim_response(&receipt)));
            }
            return Err(OpError::Conflict(
                "STATEMENT_CREATE request_id was used with different inputs".into(),
            ));
        }
        let statement_id = StatementId::new();
        let (payload, claim) = claim_from_request(
            &request,
            identity,
            namespace,
            digest,
            statement_id,
            now_unix_nanos()?,
            writer,
        )?;
        let checked = operation.check_claim(&claim).map_err(claim_error)?;
        let admission = owner
            .last_admission
            .checked_add(1)
            .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
        let record = payload.wal_record();
        let ready = take_ready(&mut owner.state);
        owner.last_admission = admission;
        owner.state = ResidentState::PendingClaim(PendingClaim {
            operation,
            claim,
            ready,
            admission,
            request_id,
        });
        Ok(PreparedClaim::Append {
            admission,
            record,
            response: claim_response(&checked),
        })
    }

    fn finish_claim(
        &self,
        admission: u64,
        outcome: Result<Lsn, WalSinkError>,
    ) -> Result<(), OpError> {
        let mut owner = self.owner.lock();
        if !matches!(&owner.state, ResidentState::PendingClaim(pending) if pending.admission == admission)
        {
            return Err(OpError::Internal(
                "claim completion does not match the pending admission".into(),
            ));
        }
        let ResidentState::PendingClaim(pending) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified pending claim while holding its lock");
        };
        let PendingClaim {
            operation,
            claim,
            ready,
            request_id,
            ..
        } = pending;
        let (lsn, result) = match outcome {
            Ok(lsn) => {
                let result = operation.commit_claim(ready.placement, lsn, &claim);
                (Some(lsn), result.map_err(|error| {
                    tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space claim needs replay reconciliation");
                    owner_faulted()
                }))
            }
            Err(error) => {
                tracing::error!(error = %error, "space claim WAL disposition is unresolved");
                let refusal = match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                };
                (None, Err(refusal))
            }
        };
        drop(operation);
        match result {
            Ok(receipt) => {
                self.watermark
                    .commit(receipt.lsn().raw(), receipt.lsn().raw());
                owner.state = ResidentState::Ready(ready);
                Ok(())
            }
            Err(error) => {
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id,
                    lsn,
                });
                Err(error)
            }
        }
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

    /// Serve an ENTITY_CREATE or RELATION_CREATE as a request-origin derivation of the caller's
    /// generation. The WAL record is durable before the response; a repeated request id with the
    /// same inputs answers the recorded write, and with other inputs is a conflict.
    pub async fn write_graph(
        self: Arc<Self>,
        caller: RequestCaller,
        body: brain_protocol::envelope::request::RequestBody,
    ) -> Result<ResponseBody, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "GRAPH_WRITE")?;
        require_scope(&caller)?;
        let request = GraphRequest::prepare(body)?;
        let owner = self.clone();
        let prepared = glommio::executor()
            .spawn_blocking(move || owner.stage_graph(&caller, &request))
            .await?;
        let (staged, answer) = match prepared {
            PreparedGraph::Repeat(response) => return Ok(*response),
            PreparedGraph::Append { staged, answer } => (staged, answer),
        };
        let applied = self.append_derivation(staged).await?;
        answer.respond(&applied)
    }

    fn stage_graph(
        &self,
        caller: &RequestCaller,
        request: &GraphRequest,
    ) -> Result<PreparedGraph, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        self.ready_for(&mut owner, namespace, caller.space_id)?;
        let ready = ready_state(&mut owner.state);
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let origin = DerivationOrigin::Request {
            request_id: request.request_id(),
            request_digest: request.digest(caller),
        };
        let receipt = operation.with_scoped_snapshot(unavailable, |txn, _| {
            read_space_derivation_receipt(txn, identity, origin).map_err(unavailable)
        })?;
        if let Some(receipt) = receipt {
            if receipt.origin() != origin {
                return Err(OpError::Conflict(
                    "graph write request_id was used with different inputs".into(),
                ));
            }
            let binding = ready.binding;
            return ready
                .custody
                .write(|keystore, ring| {
                    let root = GenerationRootKeys::new(identity, keystore, ring)?;
                    let keys = root.entity_keys(binding)?;
                    Ok(request
                        .repeat_answer(&operation, identity, namespace, origin, caller, &keys))
                })
                .map_err(custody_refusal)?
                .map(|response| PreparedGraph::Repeat(Box::new(response)));
        }
        let derivation = request.derivation(
            &operation,
            identity,
            namespace,
            origin,
            caller.mention_subject(),
            now_unix_nanos()?,
        )?;
        let staged = self.stage_derivation(&mut owner, operation, derivation, true)?;
        Ok(PreparedGraph::Append {
            staged,
            answer: request.answer(),
        })
    }

    /// The spaces with memories awaiting derivation, the resident space first.
    pub async fn derivation_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self
                    .owner
                    .try_lock()
                    .ok_or(SpaceDerivationPortError::Busy)?;
                owner_serves(&owner).map_err(port_error)?;
                let SpaceOwner {
                    state, derivation, ..
                } = &mut *owner;
                self.load_pending_spaces(derivation).map_err(port_error)?;
                let resident = match state {
                    ResidentState::Ready(ready) => Some(SpaceDerivationTarget::new(
                        ready.namespace,
                        ready.resident.identity().space(),
                    )),
                    _ => None,
                }
                .filter(|resident| derivation.spaces.contains(resident));
                let others = derivation
                    .spaces
                    .iter()
                    .copied()
                    .filter(|target| Some(*target) != resident);
                Ok(resident
                    .into_iter()
                    .chain(others)
                    .take(limit.get())
                    .collect())
            })
            .await
    }

    /// At most `limit` queued memories of the target's generation, with their
    /// plaintext. An empty answer means the queue is drained and the space's
    /// pending hint is cleared.
    pub async fn derivation_inputs(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationInput>, SpaceDerivationPortError> {
        glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self
                    .owner
                    .try_lock()
                    .ok_or(SpaceDerivationPortError::Busy)?;
                self.ready_for_derivation(&mut owner, target)?;
                let ready = ready_state(&mut owner.state);
                let identity = ready.resident.identity();
                let operation = ready
                    .resident
                    .try_acquire(identity)
                    .map_err(port_use_refusal)?;
                let queued = operation
                    .derivation_queue(limit.get())
                    .map_err(port_unavailable)?;
                if queued.is_empty() {
                    drop(operation);
                    self.clear_pending_space(&mut owner.derivation, target)
                        .map_err(port_error)?;
                    self.derivation_backlog.clear(target);
                    return Ok(Vec::new());
                }
                let namespace_name = self
                    .namespace_name(target.namespace())
                    .map_err(port_error)?;
                let binding = ready.binding;
                ready
                    .custody
                    .write(|keystore, ring| {
                        let root = GenerationRootKeys::new(identity, keystore, ring)?;
                        let keys = root.entity_keys(binding)?;
                        let mut inputs = Vec::with_capacity(queued.len());
                        for memory_id in queued {
                            let content = match operation.memory_content_get(memory_id, &keys) {
                                Ok(content) => content,
                                Err(error) => return Ok(Err(port_unavailable(error))),
                            };
                            // A queued memory that is no longer active carries no text;
                            // its commit settles the queue row as stale.
                            let input = match content {
                                Some((row, text, _)) => SpaceDerivationInput::new(
                                    memory_id,
                                    Arc::from(text.unwrap_or_default()),
                                    namespace_name.clone(),
                                    row.session(),
                                    row.kind().unwrap_or(MemoryKind::Episodic),
                                    row.subject(),
                                    row.created_at_unix_nanos,
                                    row.occurred_at_unix_nanos,
                                ),
                                None => SpaceDerivationInput::new(
                                    memory_id,
                                    Arc::from(""),
                                    namespace_name.clone(),
                                    SessionId::DEFAULT,
                                    MemoryKind::Episodic,
                                    None,
                                    0,
                                    None,
                                ),
                            };
                            inputs.push(input);
                        }
                        Ok(Ok(inputs))
                    })
                    .map_err(port_unavailable)?
            })
            .await
    }

    /// Commit one memory's derivation to the target's generation. The record is
    /// durable in the WAL before its rows; a memory no longer active settles
    /// only its queue row.
    pub async fn commit_derivation(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        memory_id: MemoryId,
        settlement: DerivationSettlement,
    ) -> Result<SpaceDerivationCommitted, SpaceDerivationPortError> {
        let owner = Arc::clone(&self);
        let staged = glommio::executor()
            .spawn_blocking(move || owner.stage_extraction(target, memory_id, settlement))
            .await?;
        let applied = self.append_derivation(staged).await.map_err(port_error)?;
        let counts = applied.outcome().receipt().counts();
        Ok(SpaceDerivationCommitted::new(
            counts,
            applied.into_documents(),
        ))
    }

    fn stage_extraction(
        &self,
        target: SpaceDerivationTarget,
        memory_id: MemoryId,
        settlement: DerivationSettlement,
    ) -> Result<StagedDerivation, SpaceDerivationPortError> {
        let mut owner = self
            .owner
            .try_lock()
            .ok_or(SpaceDerivationPortError::Busy)?;
        self.ready_for_derivation(&mut owner, target)?;
        let ready = ready_state(&mut owner.state);
        let identity = ready.resident.identity();
        let operation = ready
            .resident
            .try_acquire(identity)
            .map_err(port_use_refusal)?;
        // A memory forgotten before its drain settles Stale under the
        // space payload key, which is admitted for it when absent.
        let (subject, session, settlement, admit_space_key) =
            match operation.memory_get(memory_id).map_err(port_unavailable)? {
                Some(row) => (row.subject(), row.session(), settlement, false),
                None => (
                    None,
                    SessionId::DEFAULT,
                    DerivationSettlement::Abandoned {
                        reason: "memory is no longer active".into(),
                    },
                    true,
                ),
            };
        let derivation = SpaceDerivation::new(
            identity,
            target.namespace(),
            DerivationOrigin::Extraction { memory_id },
            subject,
            session,
            now_unix_nanos().map_err(port_error)?,
            settlement,
        )
        .map_err(|invalid| SpaceDerivationPortError::Refused(invalid.to_string()))?;
        self.stage_derivation(&mut owner, operation, derivation, admit_space_key)
            .map_err(port_error)
    }

    /// Select the target's generation for a derivation step. A space that no
    /// longer exists loses its pending hint.
    fn ready_for_derivation(
        &self,
        owner: &mut SpaceOwner,
        target: SpaceDerivationTarget,
    ) -> Result<(), SpaceDerivationPortError> {
        owner_serves(owner).map_err(port_error)?;
        match self.ready_for(owner, target.namespace(), target.space()) {
            Ok(_) => Ok(()),
            Err(error @ OpError::NotFound { .. }) => {
                if let Err(clear) = self.clear_pending_space(&mut owner.derivation, target) {
                    tracing::debug!(error = %clear, "pending hint of a removed space was not cleared");
                    owner.derivation.spaces.remove(&target);
                }
                self.derivation_backlog.clear(target);
                tracing::debug!(error = %error, space = %target.space().0, "derivation target no longer exists");
                Err(SpaceDerivationPortError::SpaceGone)
            }
            Err(error) => Err(port_error(error)),
        }
    }

    /// Check the derivation against the ready generation, seal it, and stage
    /// it for its WAL append. The owner must hold its target `Ready`.
    fn stage_derivation(
        &self,
        owner: &mut SpaceOwner,
        operation: ResidentSpaceUse,
        derivation: SpaceDerivation,
        admit_subject: bool,
    ) -> Result<StagedDerivation, OpError> {
        let admission = owner
            .last_admission
            .checked_add(1)
            .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
        let ready = ready_state(&mut owner.state);
        let identity = ready.resident.identity();
        let binding = ready.binding;
        if admit_subject {
            let admitted = ready.custody.write(|keystore, ring| {
                GenerationRootKeys::new(identity, keystore, ring)?
                    .admit_payload_key(binding, derivation.subject())
            });
            match admitted {
                Ok(_) => {}
                Err(CustodyError::Uncertain(error)) => {
                    drop(operation);
                    let ready = take_ready(&mut owner.state);
                    owner.state = ResidentState::Faulted(FaultedSpace {
                        ready,
                        request_id: derivation_request_id(derivation.origin()),
                        lsn: None,
                    });
                    tracing::error!(error = %error, "space payload custody publication needs reconciliation");
                    return Err(owner_faulted());
                }
                Err(error) => return Err(custody_refusal(error)),
            }
        }
        let sealed = ready
            .custody
            .write(|keystore, ring| {
                let root = GenerationRootKeys::new(identity, keystore, ring)?;
                let keys = root.entity_keys(binding)?;
                Ok(operation
                    .check_derivation(&derivation, &keys)
                    .map_err(derivation_error)
                    .and_then(|_| {
                        derivation
                            .seal_body(&keys)
                            .map_err(|error| derivation_error(error.into()))
                    }))
            })
            .map_err(custody_refusal)??;
        let payload = SpaceDerivationPayload::new(
            identity,
            derivation.namespace(),
            wal_origin(derivation.origin()),
            derivation.subject().map(SubjectId::to_bytes),
            derivation.derived_at_unix_nanos(),
            sealed,
        )
        .map_err(unavailable)?;
        let record = payload.wal_record();
        let ready = take_ready(&mut owner.state);
        owner.last_admission = admission;
        owner.state = ResidentState::PendingDerivation(PendingDerivation {
            operation,
            derivation,
            ready,
            admission,
        });
        Ok(StagedDerivation { admission, record })
    }

    /// Sync a staged derivation's WAL record, then apply it to its generation.
    async fn append_derivation(
        self: &Arc<Self>,
        staged: StagedDerivation,
    ) -> Result<SpaceDerivationApplied, OpError> {
        let StagedDerivation { admission, record } = staged;
        let outcome = self.wal.append(record).await;
        #[cfg(feature = "wal-crash-test-hooks")]
        if let (Some(marker), Ok(lsn)) = (&self.wal_sync_marker, &outcome) {
            std::fs::write(marker, lsn.raw().to_string())
                .expect("write post-sync derivation crash-test marker");
            loop {
                glommio::timer::sleep(std::time::Duration::from_secs(60)).await;
            }
        }
        let owner = Arc::clone(self);
        glommio::executor()
            .spawn_blocking(move || owner.finish_derivation(admission, outcome))
            .await
    }

    fn finish_derivation(
        &self,
        admission: u64,
        outcome: Result<Lsn, WalSinkError>,
    ) -> Result<SpaceDerivationApplied, OpError> {
        let mut owner = self.owner.lock();
        if !matches!(&owner.state, ResidentState::PendingDerivation(pending) if pending.admission == admission)
        {
            return Err(OpError::Internal(
                "derivation completion does not match the pending admission".into(),
            ));
        }
        let ResidentState::PendingDerivation(pending) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified pending derivation while holding its lock");
        };
        let PendingDerivation {
            operation,
            derivation,
            ready,
            ..
        } = pending;
        let request_id = derivation_request_id(derivation.origin());
        let (lsn, result) = match outcome {
            Ok(lsn) => {
                let identity = ready.resident.identity();
                let binding = ready.binding;
                let placement = ready.placement;
                let result = ready
                    .custody
                    .write(|keystore, ring| {
                        let root = GenerationRootKeys::new(identity, keystore, ring)?;
                        let keys = root.entity_keys(binding)?;
                        Ok(operation.commit_derivation(placement, lsn, &derivation, &keys))
                    })
                    .map_err(|error| error.to_string())
                    .and_then(|committed| committed.map_err(|error| error.to_string()));
                (Some(lsn), result.map_err(|error| {
                    tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space derivation needs replay reconciliation");
                    owner_faulted()
                }))
            }
            Err(error) => {
                tracing::error!(error = %error, "space derivation WAL disposition is unresolved");
                let refusal = match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                };
                (None, Err(refusal))
            }
        };
        if result.is_ok() {
            self.derivation_backlog.measure(ready.namespace, &operation);
        }
        drop(operation);
        match result {
            Ok(applied) => {
                let lsn = applied.outcome().receipt().lsn();
                self.watermark.commit(lsn.raw(), lsn.raw());
                owner.state = ResidentState::Ready(ready);
                Ok(applied)
            }
            Err(error) => {
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id,
                    lsn,
                });
                Err(error)
            }
        }
    }

    /// Record durably that `space` holds memories awaiting derivation, before
    /// the write that queues them reaches the WAL. A failed mark refuses that
    /// write, so no queued memory is left without a hint.
    fn mark_derivation_pending(
        &self,
        pending: &mut PendingSpaces,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<(), OpError> {
        let target = SpaceDerivationTarget::new(namespace, space);
        if pending.spaces.contains(&target) {
            return Ok(());
        }
        let control = self.stores.get(namespace).map_err(unavailable)?;
        let txn = control.write_txn().map_err(unavailable)?;
        derivation_pending_mark(&txn, space, now_unix_nanos()?).map_err(unavailable)?;
        txn.commit().map_err(unavailable)?;
        if pending.spaces.len() < MAX_PENDING_SPACES {
            pending.spaces.insert(target);
        } else {
            pending.truncated = true;
        }
        Ok(())
    }

    /// Remove a drained or removed space's hint. Once a truncated set empties,
    /// the next target listing reloads the hints it could not hold.
    fn clear_pending_space(
        &self,
        pending: &mut PendingSpaces,
        target: SpaceDerivationTarget,
    ) -> Result<(), OpError> {
        let control = self.stores.get(target.namespace()).map_err(unavailable)?;
        let txn = control.write_txn().map_err(unavailable)?;
        derivation_pending_clear(&txn, target.space()).map_err(unavailable)?;
        txn.commit().map_err(unavailable)?;
        pending.spaces.remove(&target);
        if pending.truncated && pending.spaces.is_empty() {
            pending.loaded = false;
            pending.truncated = false;
        }
        Ok(())
    }

    /// Read the hint tables of every namespace with a control store, once.
    fn load_pending_spaces(&self, pending: &mut PendingSpaces) -> Result<(), OpError> {
        if pending.loaded {
            return Ok(());
        }
        let catalog = self.stores.catalog();
        for namespace in catalog.snapshot().keys().copied() {
            if namespace.is_system() {
                continue;
            }
            let Some(paths) = catalog.lookup(namespace) else {
                continue;
            };
            if !paths.metadata_db().is_file() {
                continue;
            }
            let remaining = MAX_PENDING_SPACES - pending.spaces.len();
            if remaining == 0 {
                pending.truncated = true;
                break;
            }
            let control = self.stores.get(namespace).map_err(unavailable)?;
            let txn = control.read_txn().map_err(unavailable)?;
            let marked = derivation_pending_list(&txn, remaining).map_err(unavailable)?;
            if marked.len() == remaining {
                pending.truncated = true;
            }
            pending.spaces.extend(
                marked
                    .into_iter()
                    .map(|(space, _)| SpaceDerivationTarget::new(namespace, space)),
            );
        }
        pending.loaded = true;
        Ok(())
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

fn repeated_encode(
    operation: &ResidentSpaceUse,
    request_id: RequestId,
    digest: &[u8; 32],
) -> Result<Option<SpaceEncodeReceipt>, OpError> {
    let receipt = operation.encode_receipt(request_id).map_err(unavailable)?;
    if receipt
        .as_ref()
        .is_some_and(|receipt| receipt.request_digest() != digest)
    {
        return Err(OpError::Conflict(
            "ENCODE request_id was used with different inputs".into(),
        ));
    }
    Ok(receipt)
}

fn require_encode_actor(
    caller: &RequestCaller,
    namespace: NamespaceId,
    expected_namespace: NamespaceId,
    expected_subject: Option<MemorySubject>,
    expected_tier: TrustTier,
) -> Result<(), OpError> {
    if namespace != expected_namespace {
        return Err(OpError::Unauthorized(
            "ENCODE requires the prepared namespace".into(),
        ));
    }
    let subject = MemorySubject::for_scope(namespace, caller.space_id, caller.mention_subject())
        .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
    if subject != expected_subject || caller.trust_tier() != expected_tier {
        return Err(OpError::Unauthorized(
            "ENCODE requires the prepared actor".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
fn authorize_encode(
    caller: &RequestCaller,
    namespace: NamespaceId,
    intent: &SpaceEncodeIntent,
) -> Result<Option<SubjectId>, OpError> {
    if intent.namespace() != namespace {
        return Err(OpError::Unauthorized(
            "ENCODE requires the authenticated namespace".into(),
        ));
    }
    let [Phase::UpsertMemory { subject, tier, .. }] = intent.write().phases.as_slice() else {
        return Err(OpError::InvalidRequest("expected one ENCODE memory".into()));
    };
    let expected = MemorySubject::for_scope(namespace, caller.space_id, caller.mention_subject())
        .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
    if *subject != expected || *tier != caller.trust_tier() {
        return Err(OpError::Unauthorized(
            "ENCODE subject and trust tier must match the effective caller".into(),
        ));
    }
    Ok(expected.map(MemorySubject::subject))
}

fn require_scope(caller: &RequestCaller) -> Result<(), OpError> {
    if caller.space_id == SpaceId::NIL || caller.namespace.is_empty() {
        return Err(OpError::Unauthorized(
            "operation requires an authenticated namespace and space".into(),
        ));
    }
    Ok(())
}

/// How a refused custody access answers its caller. A latched custody fault
/// refuses every write in the namespace until custody is reopened.
fn custody_refusal(error: CustodyError) -> OpError {
    match error {
        CustodyError::Faulted(detail) => OpError::PermanentFault(format!(
            "namespace key custody requires reconciliation: {detail}"
        )),
        CustodyError::Uncertain(error) | CustodyError::Key(error) => unavailable(error),
    }
}

fn buffered_encode_ack(
    memory_id: MemoryId,
    space_id: SpaceId,
    session_id: u64,
    embedding_model_fp: [u8; 16],
    has_active_schema: bool,
) -> EncodeResponse {
    EncodeResponse {
        memory_id: memory_id.into(),
        was_deduplicated: false,
        salience: 0.5,
        auto_edges_added: 0,
        lsn: 0,
        space_id: space_id.into(),
        session_id,
        kind: brain_core::MemoryKind::Episodic.into(),
        created_at_unix_nanos: 0,
        edges_out_count: 0,
        embedding_model_fp,
        pending_stages: Vec::new(),
        has_active_schema,
        trace: None,
    }
}

fn transaction_authority(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    subject: Option<SubjectId>,
    tier: TrustTier,
    caller: &RequestCaller,
) -> Result<TxnAuthority, OpError> {
    TxnAuthority::new(
        identity,
        namespace,
        caller.space_id,
        caller.space_string.clone(),
        subject,
        tier,
        caller.connection_id,
    )
}

/// Convert the ordered transaction operation shape into one exact-space WAL
/// frame, with the lexical changes its operations make once committed.
fn space_transaction_payload(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    transaction_id: brain_core::TxnId,
    committed_at_unix_nanos: u64,
    buffer: &brain_ops::handlers::txn::TxnBuffer,
    catalog: &brain_storage::NamespaceCatalog,
    keys: Option<&GenerationPayloadKey>,
) -> Result<
    (
        brain_storage::wal::payload::SpaceTransactionPayload,
        Vec<LexicalChange>,
    ),
    OpError,
> {
    let mut members = Vec::with_capacity(buffer.ops_count() as usize);
    let mut lexical = Vec::new();
    for operation in buffer.ordered_operations()? {
        members.push(space_transaction_member(
            identity,
            namespace,
            operation,
            catalog,
            keys,
            &mut lexical,
        )?);
    }

    let payload = SpaceTransactionPayload::new_group(
        identity,
        transaction_id,
        committed_at_unix_nanos,
        members,
    )
    .map_err(unavailable)?;
    Ok((payload, lexical))
}

/// One operation's exact-space WAL member. The lexical changes it makes once
/// committed are appended to `lexical`.
fn space_transaction_member(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    operation: brain_ops::handlers::txn::TxnBufferOperation<'_>,
    catalog: &brain_storage::NamespaceCatalog,
    keys: Option<&GenerationPayloadKey>,
    lexical: &mut Vec<LexicalChange>,
) -> Result<SpaceTransactionOperation, OpError> {
    Ok(match operation {
        brain_ops::handlers::txn::TxnBufferOperation::Encode(encode) => {
            if encode.space_id != identity.space() || !encode.edges.is_empty() {
                return Err(OpError::InvalidRequest(
                    "transaction ENCODE contains a foreign space or unsupported inline edges"
                        .into(),
                ));
            }
            let request_id = RequestId(uuid::Uuid::from_bytes(encode.request_id));
            let write = Write::single(
                WriteId::from_request(request_id, identity.space()),
                identity.space(),
                Phase::UpsertMemory {
                    id: encode.memory_id,
                    text: encode.text.clone(),
                    vector: Box::new(encode.vector),
                    kind: encode.kind,
                    salience: brain_core::Salience::new(encode.salience_initial),
                    session_id: encode.session_id,
                    subject: encode.subject,
                    tier: encode.tier,
                    created_at_unix_nanos: encode.created_at_unix_nanos,
                    occurred_at_unix_nanos: encode.occurred_at_unix_nanos,
                    arena_slot: encode.memory_id.slot(),
                    embedding_model_fp: encode.fingerprint,
                    content_hash: None,
                    deduplicate: false,
                },
            )
            .with_namespace(namespace)
            .with_request_hash(encode.request_hash);
            lexical.extend(LexicalChange::of_write(&write));
            let intent = SpaceEncodeIntent::new(identity, catalog, request_id, write)
                .map_err(unavailable)?;
            let keys = keys.ok_or_else(|| {
                OpError::InvalidRequest(
                    "transaction ENCODE is missing its generation payload key".into(),
                )
            })?;
            let payload = space_encode_to_wal_payload(&intent, keys).map_err(unavailable)?;
            SpaceTransactionOperation::encode(payload).map_err(unavailable)?
        }
        brain_ops::handlers::txn::TxnBufferOperation::Forget(forget) => {
            if forget.space_id != identity.space() {
                return Err(OpError::InvalidRequest(
                    "transaction FORGET belongs to another space".into(),
                ));
            }
            let (mode, tombstone) = match forget.mode {
                brain_protocol::envelope::request::ForgetMode::Soft => (
                    brain_storage::wal::payload::ForgetMode::Soft,
                    brain_ops::write::phase::TombstoneMode::Soft,
                ),
                brain_protocol::envelope::request::ForgetMode::Hard => (
                    brain_storage::wal::payload::ForgetMode::Hard,
                    brain_ops::write::phase::TombstoneMode::Hard,
                ),
            };
            lexical.extend(LexicalChange::from_phase(
                namespace,
                identity.space(),
                &Phase::Tombstone {
                    target: brain_ops::write::TombstoneTarget::Memory {
                        id: forget.memory_id,
                        mode: tombstone,
                    },
                    reason: 1,
                    at_unix_nanos: forget.created_at_unix_nanos,
                },
            ));
            SpaceTransactionOperation::forget(
                ForgetPayload {
                    memory_id: forget.memory_id,
                    request_id: RequestId(uuid::Uuid::from_bytes(forget.request_id)),
                    space_id: forget.space_id,
                    namespace_id: namespace,
                    mode,
                    reason: ForgetReason::ClientRequest,
                },
                forget.request_hash,
                forget.created_at_unix_nanos,
            )
            .map_err(unavailable)?
        }
        brain_ops::handlers::txn::TxnBufferOperation::Link(link) => {
            if link.space_id != identity.space() {
                return Err(OpError::InvalidRequest(
                    "transaction LINK belongs to another space".into(),
                ));
            }
            SpaceTransactionOperation::link(
                LinkPayload {
                    source: brain_core::NodeRef::Memory(link.source),
                    target: brain_core::NodeRef::Memory(link.target),
                    edge_kind: brain_core::EdgeKindRef::Builtin(link.kind),
                    weight: link.weight,
                    origin: brain_core::EdgeOrigin::Explicit,
                    space_id: link.space_id,
                    namespace_id: namespace,
                },
                RequestId(uuid::Uuid::from_bytes(link.request_id)),
                link.request_hash,
                link.created_at_unix_nanos,
            )
            .map_err(unavailable)?
        }
        brain_ops::handlers::txn::TxnBufferOperation::Unlink(unlink) => {
            if unlink.space_id != identity.space() {
                return Err(OpError::InvalidRequest(
                    "transaction UNLINK belongs to another space".into(),
                ));
            }
            SpaceTransactionOperation::unlink(
                UnlinkPayload {
                    source: brain_core::NodeRef::Memory(unlink.source),
                    target: brain_core::NodeRef::Memory(unlink.target),
                    edge_kind: brain_core::EdgeKindRef::Builtin(unlink.kind),
                    edge_seq: 0,
                    space_id: unlink.space_id,
                    namespace_id: namespace,
                },
                RequestId(uuid::Uuid::from_bytes(unlink.request_id)),
                unlink.request_hash,
                unlink.created_at_unix_nanos,
            )
            .map_err(unavailable)?
        }
    })
}

fn claim_response(receipt: &brain_metadata::SpaceClaimReceipt) -> StatementCreateResponse {
    let id = receipt.stored_statement_id().to_bytes();
    let (auto_superseded, chain_root) = match receipt.ending() {
        brain_metadata::statement::CellEnding::Won {
            superseded,
            chain_root,
        } => (
            superseded.first().map_or([0; 16], |s| s.to_bytes()),
            chain_root.to_bytes(),
        ),
        _ => ([0; 16], id),
    };
    StatementCreateResponse {
        statement_id: id,
        auto_superseded,
        chain_root,
    }
}

fn claim_error(error: ResidentSpaceRecordsError) -> OpError {
    match error {
        ResidentSpaceRecordsError::Claim(SpaceClaimError::InvalidClaim(
            brain_metadata::SpaceClaimInvalid::ForeignEvidence(memory),
        )) => OpError::evidence_not_found(memory),
        ResidentSpaceRecordsError::Claim(SpaceClaimError::InvalidClaim(invalid)) => {
            use brain_metadata::SpaceClaimInvalid as Invalid;
            match &invalid {
                Invalid::EvidenceCount => invalid_field("evidence", &invalid),
                Invalid::UnknownPredicate(_) => invalid_field("predicate", &invalid),
                Invalid::Validity => invalid_field("valid_to_unix_nanos", &invalid),
                _ => OpError::InvalidRequest(invalid.to_string()),
            }
        }
        ResidentSpaceRecordsError::Claim(SpaceClaimError::EvidenceNotFound(memory)) => {
            OpError::evidence_not_found(memory)
        }
        ResidentSpaceRecordsError::Claim(SpaceClaimError::Corruption(
            SpaceClaimCorruption::ConflictingRepeat,
        )) => {
            OpError::Conflict("STATEMENT_CREATE request_id was used with different inputs".into())
        }
        ResidentSpaceRecordsError::Claim(SpaceClaimError::Statement(error)) => OpError::from(error),
        other => unavailable(other),
    }
}

/// Builds the WAL payload and the generation claim from one request; validity `0` is absent.
fn claim_from_request(
    request: &StatementCreateRequest,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    digest: [u8; 32],
    statement_id: StatementId,
    created_at_unix_nanos: u64,
    writer: ClaimWriter,
) -> Result<(SpaceClaimPayload, GenerationClaim), OpError> {
    let invalid = |field: &str, detail: &dyn std::fmt::Display| {
        OpError::InvalidRequest(format!("STATEMENT_CREATE {field}: {detail}"))
    };
    let kind = brain_protocol::statement_kind_from_wire(request.kind);
    if kind == StatementKind::Event {
        return Err(invalid("kind", &"Event claims are not supported"));
    }
    if request.event_at_unix_nanos != 0 {
        return Err(invalid(
            "event_at_unix_nanos",
            &"only Event kind may set event_at_unix_nanos",
        ));
    }
    let EvidenceRefWire::Inline(ids) = &request.evidence;
    let evidence: Vec<MemoryId> = ids.iter().map(|id| MemoryId::from_be_bytes(*id)).collect();
    let optional = |value: u64| (value != 0).then_some(value);
    let wal_claim = WalClaim::new(
        statement_id,
        kind,
        request.subject,
        request.predicate.clone(),
        brain_protocol::statement_object_from_wire(&request.object),
        request.confidence,
        request.extractor_id,
        request.schema_version,
        request.session_id,
        optional(request.valid_from_unix_nanos),
        optional(request.valid_to_unix_nanos),
        None,
        evidence,
        writer,
    )
    .map_err(|error| match error {
        SpaceClaimPayloadError::EvidenceCount(_) | SpaceClaimPayloadError::DuplicateEvidence => {
            invalid_field("evidence", &format_args!("STATEMENT_CREATE claim: {error}"))
        }
        SpaceClaimPayloadError::InvalidValidity => invalid_field(
            "valid_to_unix_nanos",
            &format_args!("STATEMENT_CREATE claim: {error}"),
        ),
        error => invalid("claim", &error),
    })?;
    let payload = SpaceClaimPayload::new(
        identity,
        RequestId::from(request.request_id),
        digest,
        created_at_unix_nanos,
        wal_claim,
    )
    .map_err(|error| invalid("claim", &error))?;
    let claim = GenerationClaim::from_wal(identity, namespace, &payload)
        .map_err(|error| claim_error(error.into()))?;
    Ok((payload, claim))
}

/// Digest of the request content and the authenticated writer that a repeated request id must
/// reproduce, so a request id reused by another credential is a conflict; the minted statement
/// id is not part of it.
fn claim_request_digest(request: &StatementCreateRequest, writer: &ClaimWriter) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"space_claim:");
    hasher.update(&[writer.tier() as u8]);
    hasher.update(&writer.key_id().to_le_bytes());
    hasher.update(&writer.source_group_id().to_le_bytes());
    for subject in [writer.acts_as(), writer.asserted_by()] {
        match subject {
            Some(subject) => {
                hasher.update(&[1]);
                hasher.update(&subject);
            }
            None => {
                hasher.update(&[0]);
            }
        }
    }
    hasher.update(&[request.kind.as_storage_byte()]);
    hasher.update(&request.subject);
    hasher.update(&(request.predicate.len() as u32).to_le_bytes());
    hasher.update(request.predicate.as_bytes());
    hasher.update(&[request.object.discriminant()]);
    match &request.object {
        StatementObjectWire::EntityRef(id) | StatementObjectWire::StatementRef(id) => {
            hasher.update(id);
        }
        StatementObjectWire::MemoryRef(id) => {
            hasher.update(id);
        }
        StatementObjectWire::Value(value) => match value {
            StatementValueWire::Text(text) => {
                hasher.update(b"T");
                hasher.update(&(text.len() as u32).to_le_bytes());
                hasher.update(text.as_bytes());
            }
            StatementValueWire::Integer(value) => {
                hasher.update(b"I");
                hasher.update(&value.to_le_bytes());
            }
            StatementValueWire::Float(value) => {
                hasher.update(b"F");
                hasher.update(&value.to_le_bytes());
            }
            StatementValueWire::Bool(value) => {
                hasher.update(b"B");
                hasher.update(&[u8::from(*value)]);
            }
            StatementValueWire::UnixNanos(value) => {
                hasher.update(b"N");
                hasher.update(&value.to_le_bytes());
            }
            StatementValueWire::Blob(bytes) => {
                hasher.update(b"L");
                hasher.update(&(bytes.len() as u32).to_le_bytes());
                hasher.update(bytes);
            }
        },
    }
    hasher.update(&request.confidence.to_le_bytes());
    hasher.update(&request.extractor_id.to_le_bytes());
    hasher.update(&request.valid_from_unix_nanos.to_le_bytes());
    hasher.update(&request.valid_to_unix_nanos.to_le_bytes());
    hasher.update(&request.event_at_unix_nanos.to_le_bytes());
    hasher.update(&request.schema_version.to_le_bytes());
    hasher.update(&request.session_id.to_le_bytes());
    let EvidenceRefWire::Inline(ids) = &request.evidence;
    hasher.update(&(ids.len() as u32).to_le_bytes());
    for id in ids {
        hasher.update(id);
    }
    *hasher.finalize().as_bytes()
}

fn owner_busy() -> OpError {
    OpError::Overloaded("space owner is busy".into())
}

fn now_unix_nanos() -> Result<u64, OpError> {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(unavailable)?
        .as_nanos();
    u64::try_from(nanos)
        .map_err(|_| OpError::PermanentFault("transaction clock exceeds u64".into()))
}

fn owner_faulted() -> OpError {
    OpError::PermanentFault("space owner requires replay reconciliation".into())
}

/// A space with no placement was never created, so no retry can succeed until
/// the caller creates it. Every other selection failure leaves the namespace's
/// storage temporarily unavailable.
fn selection_failure(error: brain_metadata::ActiveSpaceSelectionError) -> OpError {
    match error {
        brain_metadata::ActiveSpaceSelectionError::MissingPlacement => space_not_created(),
        other => unavailable(other),
    }
}

fn space_not_created() -> OpError {
    OpError::NotFound {
        what: "space",
        detail: "this space was never created; create it with SPACE_CREATE first".into(),
    }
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

/// A resident generation's refusal: backpressure when its admission lanes
/// are full or draining, otherwise temporarily unavailable storage.
fn use_refusal(error: ResidentSpaceRecordsError) -> OpError {
    OpError::space_records(error, unavailable)
}

fn unavailable(error: impl std::fmt::Display) -> OpError {
    OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}

/// The extractor's port onto this shard's space owner.
pub struct SpaceDerivationAdapter {
    owner: Arc<SpaceOperations>,
}

impl SpaceDerivationAdapter {
    pub fn new(owner: Arc<SpaceOperations>) -> Self {
        Self { owner }
    }
}

impl SpaceDerivationPort for SpaceDerivationAdapter {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(Arc::clone(&self.owner).derivation_targets(limit))
    }

    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
        Box::pin(Arc::clone(&self.owner).derivation_inputs(target, limit))
    }

    fn commit(
        &self,
        target: SpaceDerivationTarget,
        memory_id: MemoryId,
        settlement: DerivationSettlement,
    ) -> PortFuture<'_, SpaceDerivationCommitted> {
        Box::pin(Arc::clone(&self.owner).commit_derivation(target, memory_id, settlement))
    }
}

/// A validated ENTITY_CREATE or RELATION_CREATE.
enum GraphRequest {
    Entity(brain_protocol::EntityCreateRequest),
    Relation {
        request: brain_protocol::RelationCreateRequest,
        evidence: Vec<MemoryId>,
    },
}

impl GraphRequest {
    /// Refuses a request whose shape no generation accepts: an invalid field,
    /// relation properties, or a missing request id.
    fn prepare(body: brain_protocol::envelope::request::RequestBody) -> Result<Self, OpError> {
        use brain_protocol::envelope::request::RequestBody;
        let request = match body {
            RequestBody::EntityCreate(request) => {
                brain_ops::handlers::entity::validate_entity_create_request(&request)?;
                Self::Entity(request)
            }
            RequestBody::RelationCreate(request) => {
                brain_ops::handlers::relation::validate_relation_create_request(&request)?;
                if !request.properties_blob.is_empty() {
                    return Err(OpError::InvalidRequest(
                        "RELATION_CREATE properties are not supported on an exact space".into(),
                    ));
                }
                let evidence = brain_protocol::evidence_memory_ids_from_wire(&request.evidence)
                    .map_err(|error| {
                        OpError::InvalidRequest(format!("evidence decode: {error}"))
                    })?;
                Self::Relation { request, evidence }
            }
            _ => {
                return Err(OpError::InvalidRequest(
                    "a graph write is an ENTITY_CREATE or a RELATION_CREATE".into(),
                ))
            }
        };
        if request.request_id().0.is_nil() {
            return Err(OpError::InvalidRequest(
                "a graph write requires a nonzero request_id".into(),
            ));
        }
        Ok(request)
    }

    fn request_id(&self) -> RequestId {
        RequestId::from(match self {
            Self::Entity(request) => request.request_id,
            Self::Relation { request, .. } => request.request_id,
        })
    }

    fn answer(&self) -> GraphAnswer {
        match self {
            Self::Entity(_) => GraphAnswer::Entity,
            Self::Relation { .. } => GraphAnswer::Relation,
        }
    }

    /// Digest of the request content and the effective writer that a repeated
    /// request id must reproduce; minted ids are not part of it.
    fn digest(&self, caller: &RequestCaller) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        let put = |hasher: &mut blake3::Hasher, bytes: &[u8]| {
            hasher.update(&(bytes.len() as u32).to_le_bytes());
            hasher.update(bytes);
        };
        hasher.update(b"space_graph:");
        hasher.update(&[caller.trust_tier() as u8]);
        match caller.mention_subject() {
            Some(subject) => {
                hasher.update(&[1]);
                hasher.update(&subject.to_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
        match self {
            Self::Entity(request) => {
                hasher.update(b"E");
                hasher.update(&request.entity_type_id.to_le_bytes());
                put(&mut hasher, request.canonical_name.as_bytes());
                put(&mut hasher, &request.attributes_blob);
                hasher.update(&request.session_id.to_le_bytes());
            }
            Self::Relation { request, evidence } => {
                hasher.update(b"R");
                put(&mut hasher, request.relation_type.as_bytes());
                hasher.update(&request.from_entity);
                hasher.update(&request.to_entity);
                hasher.update(&(evidence.len() as u32).to_le_bytes());
                for id in evidence {
                    hasher.update(&id.to_be_bytes());
                }
                hasher.update(&request.extractor_id.to_le_bytes());
                hasher.update(&request.confidence.to_le_bytes());
                hasher.update(&request.valid_from_unix_nanos.to_le_bytes());
                hasher.update(&request.valid_to_unix_nanos.to_le_bytes());
                hasher.update(&request.session_id.to_le_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }

    /// The request-origin record of this write, with the ids it mints.
    fn derivation(
        &self,
        operation: &ResidentSpaceUse,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        at_unix_nanos: u64,
    ) -> Result<SpaceDerivation, OpError> {
        let request_id = self.request_id();
        let (graph, session) = match self {
            Self::Entity(request) => {
                let entity_type = entity_type_qname(operation, request.entity_type_id)?;
                let entity = DerivedEntity::new(
                    EntityId::from_bytes(minted_id(b"space-graph-entity", identity, request_id)),
                    entity_type,
                    request.canonical_name.clone(),
                    request.attributes_blob.clone(),
                    1.0,
                )
                .map_err(invalid_graph)?;
                (
                    DerivedGraph::new(vec![entity], Vec::new(), Vec::new()),
                    request.session_id,
                )
            }
            Self::Relation { request, .. } => (
                DerivedGraph::new(
                    Vec::new(),
                    Vec::new(),
                    vec![self.relation(RelationId::from_bytes(minted_id(
                        b"space-graph-relation",
                        identity,
                        request_id,
                    )))?],
                ),
                request.session_id,
            ),
        };
        SpaceDerivation::new(
            identity,
            namespace,
            origin,
            subject,
            SessionId::from(session),
            at_unix_nanos,
            DerivationSettlement::Graph(graph.map_err(invalid_graph)?),
        )
        .map_err(invalid_graph)
    }

    fn relation(&self, id: RelationId) -> Result<DerivedRelation, OpError> {
        let Self::Relation { request, evidence } = self else {
            return Err(OpError::Internal("not a RELATION_CREATE".into()));
        };
        let optional = |value: u64| (value != 0).then_some(value);
        DerivedRelation::new(
            id,
            QualifiedName::parse(&request.relation_type).map_err(invalid_graph)?,
            DerivedNode::Existing(EntityId::from(request.from_entity)),
            DerivedNode::Existing(EntityId::from(request.to_entity)),
            request.confidence,
            ExtractorId::from(request.extractor_id),
            evidence.clone(),
            optional(request.valid_from_unix_nanos),
            optional(request.valid_to_unix_nanos),
        )
        .map_err(invalid_graph)
    }

    /// The id a recorded request answers: the entity its name resolves to, or
    /// the relation it created or folded into.
    fn repeat_answer(
        &self,
        operation: &ResidentSpaceUse,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        caller: &RequestCaller,
        keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
    ) -> Result<ResponseBody, OpError> {
        let request_id = self.request_id();
        match self {
            Self::Entity(request) => {
                let minted =
                    EntityId::from_bytes(minted_id(b"space-graph-entity", identity, request_id));
                let resolved = operation.with_scoped_snapshot(unavailable, |txn, scope| {
                    brain_metadata::entity::ops::entity_lookup_by_name_tag(
                        txn,
                        keys,
                        scope,
                        EntityTypeId(request.entity_type_id),
                        &request.canonical_name,
                    )
                    .map_err(unavailable)
                })?;
                Ok(ResponseBody::EntityCreate(
                    brain_protocol::EntityCreateResponse {
                        entity_id: resolved.unwrap_or(minted).to_bytes(),
                    },
                ))
            }
            Self::Relation { .. } => {
                let minted = RelationId::from_bytes(minted_id(
                    b"space-graph-relation",
                    identity,
                    request_id,
                ));
                let stored = operation.with_scoped_snapshot(unavailable, |txn, _| {
                    let table = txn
                        .open_table(brain_metadata::tables::relation::RELATION_METADATA_TABLE)
                        .map_err(unavailable)?;
                    let present = redb::ReadableTable::get(&table, &minted.to_bytes())
                        .map_err(unavailable)?
                        .is_some();
                    Ok(present)
                })?;
                let relation_id = if stored {
                    minted
                } else {
                    // The recorded relation folded into an identical one; the
                    // same content applied again resolves to it.
                    let probe = SpaceDerivation::new(
                        identity,
                        namespace,
                        DerivationOrigin::Request {
                            request_id: RequestId::new(),
                            request_digest: match origin {
                                DerivationOrigin::Request { request_digest, .. } => request_digest,
                                DerivationOrigin::Extraction { .. } => [1; 32],
                            },
                        },
                        caller.mention_subject(),
                        SessionId::DEFAULT,
                        now_unix_nanos()?,
                        DerivationSettlement::Graph(
                            DerivedGraph::new(
                                Vec::new(),
                                Vec::new(),
                                vec![self.relation(RelationId::new())?],
                            )
                            .map_err(invalid_graph)?,
                        ),
                    )
                    .map_err(invalid_graph)?;
                    let applied = operation
                        .check_derivation(&probe, keys)
                        .map_err(derivation_error)?;
                    *applied.relations().first().ok_or_else(|| {
                        OpError::Internal("recorded relation resolves to no relation".into())
                    })?
                };
                Ok(ResponseBody::RelationCreate(
                    brain_protocol::RelationCreateResponse {
                        relation_id: relation_id.to_bytes(),
                    },
                ))
            }
        }
    }
}

impl GraphAnswer {
    fn respond(self, applied: &SpaceDerivationApplied) -> Result<ResponseBody, OpError> {
        let missing = || OpError::Internal("committed graph write recorded no id".into());
        Ok(match self {
            Self::Entity => ResponseBody::EntityCreate(brain_protocol::EntityCreateResponse {
                entity_id: applied.entities().first().ok_or_else(missing)?.to_bytes(),
            }),
            Self::Relation => {
                ResponseBody::RelationCreate(brain_protocol::RelationCreateResponse {
                    relation_id: applied.relations().first().ok_or_else(missing)?.to_bytes(),
                })
            }
        })
    }
}

/// The qualified name of an entity type id declared in, or inherited by, the
/// generation's space.
fn entity_type_qname(
    operation: &ResidentSpaceUse,
    entity_type_id: u32,
) -> Result<QualifiedName, OpError> {
    let name = operation.with_scoped_snapshot(unavailable, |txn, scope| {
        let types = brain_metadata::entity::types::entity_type_list_scoped(
            txn,
            brain_metadata::TypeScope::space(scope.namespace_id, scope.space_id_bytes),
        )
        .map_err(unavailable)?;
        Ok(types
            .into_iter()
            .find(|row| row.entity_type_id == entity_type_id)
            .map(|row| row.name))
    })?;
    let name = name.ok_or_else(|| {
        OpError::InvalidRequest(format!("unknown entity_type_id {entity_type_id}"))
    })?;
    QualifiedName::parse(&name)
        .or_else(|_| QualifiedName::parse(&format!("brain:{name}")))
        .map_err(invalid_graph)
}

/// An id minted from the generation and the request id, so every retry of
/// one request names the same rows.
fn minted_id(domain: &[u8], identity: SpaceIdentity, request_id: RequestId) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
    hasher.update(&<[u8; 16]>::from(request_id));
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    // RFC 9562 version 8 and variant bits.
    id[6] = (id[6] & 0x0f) | 0x80;
    id[8] = (id[8] & 0x3f) | 0x80;
    id
}

fn invalid_graph(invalid: brain_metadata::SpaceDerivationInvalid) -> OpError {
    use brain_metadata::SpaceDerivationInvalid as Invalid;
    let field = match &invalid {
        Invalid::ForeignEvidence(memory) => return OpError::evidence_not_found(*memory),
        Invalid::EvidenceCount => "evidence",
        Invalid::Validity => "valid_to_unix_nanos",
        Invalid::UnknownRelationType(_) => "relation_type",
        _ => return OpError::InvalidRequest(invalid.to_string()),
    };
    invalid_field(field, &invalid)
}

/// A refusal of one named request field, its reason the refusal's sentence.
fn invalid_field(field: &str, reason: &dyn std::fmt::Display) -> OpError {
    OpError::InvalidField {
        field: field.into(),
        expected: None,
        actual: None,
        reason: reason.to_string(),
    }
}

fn wal_origin(origin: DerivationOrigin) -> SpaceDerivationOrigin {
    match origin {
        DerivationOrigin::Extraction { memory_id } => {
            SpaceDerivationOrigin::Extraction { memory_id }
        }
        DerivationOrigin::Request {
            request_id,
            request_digest,
        } => SpaceDerivationOrigin::Request {
            request_id,
            request_hash: request_digest,
        },
    }
}

/// The request a faulted derivation is reported under: the request id, or the
/// extraction memory's id bytes.
fn derivation_request_id(origin: DerivationOrigin) -> RequestId {
    match origin {
        DerivationOrigin::Extraction { memory_id } => {
            RequestId(uuid::Uuid::from_bytes(memory_id.to_be_bytes()))
        }
        DerivationOrigin::Request { request_id, .. } => request_id,
    }
}

fn derivation_error(error: ResidentSpaceRecordsError) -> OpError {
    use brain_metadata::relation::ops::RelationOpError;
    let ResidentSpaceRecordsError::Derivation(error) = error else {
        return unavailable(error);
    };
    match error {
        SpaceDerivationError::Invalid(invalid) => invalid_graph(invalid),
        SpaceDerivationError::EvidenceNotFound(memory) => OpError::evidence_not_found(memory),
        SpaceDerivationError::EntityNotFound(entity)
        | SpaceDerivationError::Relation(RelationOpError::UnknownEntity(entity)) => {
            OpError::NotFound {
                what: "entity",
                detail: format!("entity {entity:?} is not live in this space"),
            }
        }
        SpaceDerivationError::Corruption(SpaceDerivationCorruption::ConflictingRepeat) => {
            OpError::Conflict("graph write request_id was used with different inputs".into())
        }
        SpaceDerivationError::Relation(
            error @ (RelationOpError::Storage(_) | RelationOpError::Table(_)),
        ) => unavailable(error),
        SpaceDerivationError::Relation(error) => OpError::InvalidRequest(error.to_string()),
        SpaceDerivationError::Entity(error) => OpError::from(error),
        SpaceDerivationError::RelationType(error) => OpError::from(error),
        SpaceDerivationError::Statement(error) => OpError::from(error),
        other => unavailable(other),
    }
}

/// How the extractor reads an owner refusal: a busy owner ends its space work
/// for the cycle, a removed space is dropped, a refused record is abandoned,
/// and anything else is retried later.
fn port_error(error: OpError) -> SpaceDerivationPortError {
    match error {
        OpError::Overloaded(_) | OpError::SpaceWriteBackpressure { .. } => {
            SpaceDerivationPortError::Busy
        }
        OpError::NotFound { what: "space", .. } => SpaceDerivationPortError::SpaceGone,
        error @ (OpError::InvalidRequest(_)
        | OpError::InvalidField { .. }
        | OpError::Refused(_)
        | OpError::NotFound { .. }
        | OpError::Conflict(_)) => SpaceDerivationPortError::Refused(error.to_string()),
        other => SpaceDerivationPortError::Unavailable(other.to_string()),
    }
}

fn port_use_refusal(error: ResidentSpaceRecordsError) -> SpaceDerivationPortError {
    port_error(use_refusal(error))
}

fn port_unavailable(error: impl std::fmt::Display) -> SpaceDerivationPortError {
    SpaceDerivationPortError::Unavailable(error.to_string())
}
