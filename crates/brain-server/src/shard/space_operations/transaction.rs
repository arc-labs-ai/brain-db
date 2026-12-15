//! Space transaction commits and single operations: one exact-space WAL
//! record per commit, its payload builders, the staging of each against its
//! space's generation, and the apply once its WAL record syncs.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId, SubjectId, TrustTier};
use brain_metadata::GenerationRootKeys;
use brain_ops::handlers::forget::exact_forget_outcome;
use brain_ops::handlers::txn::{TxnAuthority, TxnBuffer, TxnBufferOperation};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
use brain_ops::writer::{wal_map::space_encode_to_wal_payload, WalSinkError};
use brain_ops::{NativeSingleOperation, OpError, RequestCaller, SingleOperationMember};
use brain_planner::executor::ResidentSpaceRead;
use brain_planner::ForgetOutcome;
use brain_protocol::envelope::request::ForgetMode;
use brain_protocol::envelope::response::{ResponseBody, TxnCommitResponse};
use brain_protocol::EncodeResponse;
use brain_storage::wal::{
    payload::{
        ForgetPayload, ForgetReason, LinkPayload, SpaceTransactionOperation,
        SpaceTransactionPayload, UnlinkPayload,
    },
    Lsn,
};
use brain_storage::SpaceIdentity;

use super::errors::{custody_refusal, owner_faulted, unavailable, use_refusal};
use super::registry::JobClass;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError, WriteFault};
use super::{now_unix_nanos, require_scope, PayloadKeys, SpaceOperations};

/// How a committed space transaction answers its caller.
pub enum TransactionSettlement {
    /// TXN_COMMIT: the scoped transaction is marked committed in its store.
    Scoped {
        authority: TxnAuthority,
        store: Arc<brain_ops::TxnStore>,
        operations_applied: u32,
        committed_at_unix_nanos: u64,
    },
    /// A single operation answers what its preview decided.
    Single(ResponseBody),
    /// An operator write answers what its staging decided.
    Admin,
    /// A restore applies with the lane's generation read keys.
    Restore,
}

pub enum SettledTransaction {
    Scoped(TxnCommitResponse),
    Single(Box<ResponseBody>),
    Admin,
}

/// TXN_COMMIT of a scoped transaction by its effective caller. The commit
/// claims the transaction's buffer while it stages; any refusal after the
/// claim restores the buffer, so the transaction stays open and retryable.
pub struct TransactionWrite {
    caller: RequestCaller,
    transaction_id: [u8; 16],
    store: Arc<brain_ops::TxnStore>,
}

/// A FORGET, LINK or UNLINK outside a transaction, committed as a
/// one-operation transaction named by its request ID.
pub struct SingleWrite {
    single: NativeSingleOperation,
}

/// A staged transaction: its WAL payload, the payload keys its ENCODE
/// members were sealed with, how it answers once applied, and the lexical
/// changes it makes.
pub struct PendingTransaction {
    keys: Option<PayloadKeys>,
    payload: SpaceTransactionPayload,
    transaction_id: [u8; 16],
    settlement: TransactionSettlement,
    lexical: Vec<LexicalChange>,
}

/// The record a claimed transaction with members to persist appends.
struct ClaimedAppend {
    payload: SpaceTransactionPayload,
    keys: Option<PayloadKeys>,
    lexical: Vec<LexicalChange>,
    operations_applied: u32,
    committed_at_unix_nanos: u64,
}

impl SpaceOperations {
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
        let key = self.slot_key(&caller).await?;
        let write = TransactionWrite {
            caller,
            transaction_id,
            store,
        };
        self.submit(key, write, JobClass::Foreground, None).await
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
        let key = self.slot_key(&caller).await?;
        let write = SingleWrite { single: operation };
        self.submit(key, write, JobClass::Foreground, None).await
    }
}

impl TransactionWrite {
    /// Answer a committed transaction's receipt, or claim its buffer, fold
    /// its members against the generation and yield its WAL record. A
    /// transaction with no member left to persist commits without a record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<TxnCommitResponse, PendingTransaction> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<TxnCommitResponse, PendingTransaction>, StageError> {
        let Self {
            caller,
            transaction_id,
            store,
        } = self;
        if let Some(receipt) = ctx
            .records()
            .transaction_receipt(brain_core::TxnId(uuid::Uuid::from_bytes(transaction_id)))
            .map_err(use_refusal)?
        {
            return Ok(Stage::Answer(Ok(TxnCommitResponse {
                txn_id: transaction_id,
                committed_at_unix_nanos: receipt.committed_at_unix_nanos(),
                operations_applied: receipt.operations_applied(),
            })));
        }
        let identity = ctx.identity();
        #[cfg(feature = "wal-crash-test-hooks")]
        let identity = super::registry::fixtures::selected_identity(ctx.stores(), identity)?;
        let authority = transaction_authority(
            identity,
            ctx.namespace(),
            caller.mention_subject(),
            caller.trust_tier(),
            &caller,
        )?;
        let (buffer, authority) = match store.claim_scoped_for_commit(transaction_id, &authority)? {
            brain_ops::handlers::txn::ScopedCommitClaim::Replay(response) => {
                return Ok(Stage::Answer(Ok(response)))
            }
            brain_ops::handlers::txn::ScopedCommitClaim::Claimed { buffer, authority } => {
                (buffer, authority)
            }
        };
        let claimed = claimed_members(ctx, &buffer, &authority, transaction_id);
        let (payload, keys, lexical, operations_applied, committed_at_unix_nanos) = match claimed {
            Ok(Some(ClaimedAppend {
                payload,
                keys,
                lexical,
                operations_applied,
                committed_at_unix_nanos,
            })) => (
                payload,
                keys,
                lexical,
                operations_applied,
                committed_at_unix_nanos,
            ),
            Ok(None) => {
                let committed_at_unix_nanos = now_unix_nanos()?;
                store.mark_scoped_committed(
                    transaction_id,
                    &authority,
                    brain_ops::handlers::txn::TxnFinalCommit {
                        committed_at_unix_nanos,
                        operations_applied: 0,
                    },
                )?;
                return Ok(Stage::Answer(Ok(TxnCommitResponse {
                    txn_id: transaction_id,
                    committed_at_unix_nanos,
                    operations_applied: 0,
                })));
            }
            Err(error) => {
                store.restore_scoped_commit(transaction_id, &authority, buffer)?;
                return Err(error.into());
            }
        };
        let record = payload.wal_record();
        Ok(Stage::Append {
            record,
            pending: PendingTransaction {
                keys,
                payload,
                transaction_id,
                settlement: TransactionSettlement::Scoped {
                    authority,
                    store,
                    operations_applied,
                    committed_at_unix_nanos,
                },
                lexical,
            },
        })
    }
}

/// Fold a claimed buffer's members against the generation and build its
/// WAL payload, admitting the payload key its ENCODE members need and
/// marking the space for derivation when it has any. `None` when no member
/// is left to persist. Every refusal leaves the buffer for the caller to
/// restore.
fn claimed_members(
    ctx: &mut LaneCtx<'_>,
    buffer: &TxnBuffer,
    authority: &TxnAuthority,
    transaction_id: [u8; 16],
) -> Result<Option<ClaimedAppend>, OpError> {
    let identity = authority.identity();
    if authority.namespace() != ctx.namespace() || ctx.identity() != identity {
        return Err(OpError::TxnNotFound);
    }
    let operations = CommitMembers::fold(buffer, ctx.reader(), identity)?;
    let operations_applied = u32::try_from(operations.len())
        .map_err(|_| OpError::Internal("transaction member count overflow".into()))?;
    if operations_applied == 0 {
        return Ok(None);
    }
    let committed_at_unix_nanos = now_unix_nanos()?;
    let subject = authority.subject();
    if buffer.encodes.iter().any(|entry| {
        entry.subject.map(|subject| subject.subject()) != subject || entry.tier != authority.tier()
    }) {
        return Err(OpError::InvalidRequest(
            "transaction ENCODE actors do not match begin authority".into(),
        ));
    }
    let binding = ctx.binding();
    let keys = if buffer.encodes.is_empty() {
        None
    } else {
        Some(
            ctx.custody()
                .write(|keystore, ring| {
                    PayloadKeys::admit(
                        &mut GenerationRootKeys::new(identity, keystore, ring)?,
                        binding,
                        subject,
                    )
                })
                .map_err(custody_refusal)?,
        )
    };
    let (payload, lexical) = space_transaction_payload(
        identity,
        authority.namespace(),
        brain_core::TxnId(uuid::Uuid::from_bytes(transaction_id)),
        committed_at_unix_nanos,
        &operations,
        ctx.stores().catalog(),
        keys.as_ref(),
    )?;
    if !buffer.encodes.is_empty() {
        ctx.mark_derivation()?;
        ctx.mark_links()?;
    }
    Ok(Some(ClaimedAppend {
        payload,
        keys,
        lexical,
        operations_applied,
        committed_at_unix_nanos,
    }))
}

impl SingleWrite {
    /// Answer a committed request's receipt, or decide the operation against
    /// the generation and yield its one-member transaction's WAL record. A
    /// decision that changes nothing answers without a record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<ResponseBody, PendingTransaction> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<ResponseBody, PendingTransaction>, StageError> {
        let single = self.single;
        let namespace = ctx.namespace();
        let catalog = ctx.stores().catalog();
        let transaction_id = single.transaction_id();
        let identity = ctx.identity();
        let operation = ctx.records();
        let reader = ctx.reader();
        let forget_grace = ctx.stores().shared().forget_grace();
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
                    )
                    .into());
                }
                true
            } else {
                return Err(
                    OpError::Conflict("request_id was used with different inputs".into()).into(),
                );
            };
            return Ok(Stage::Answer(Ok(single.replay_response(
                committed_at,
                noop,
                forget_grace,
            ))));
        }
        let committed_at_unix_nanos = now_unix_nanos()?;
        let (response, member) = single
            .preview(reader, committed_at_unix_nanos, forget_grace)?
            .into_parts();
        let Some(member) = member else {
            return Ok(Stage::Answer(Ok(response)));
        };
        let (payload, lexical) = one_member(committed_at_unix_nanos, member)?;
        let record = payload.wal_record();
        Ok(Stage::Append {
            record,
            pending: PendingTransaction {
                keys: None,
                payload,
                transaction_id: *transaction_id.0.as_bytes(),
                settlement: TransactionSettlement::Single(response),
                lexical,
            },
        })
    }
}

impl PendingTransaction {
    /// An operator write's one-member transaction, answered by its staging.
    pub fn admin(payload: SpaceTransactionPayload) -> Self {
        Self::admin_with_lexical(payload, Vec::new())
    }

    /// A one-member restore transaction reads the existing payload on apply.
    pub fn restore(payload: SpaceTransactionPayload) -> Self {
        Self {
            settlement: TransactionSettlement::Restore,
            ..Self::admin(payload)
        }
    }

    /// An operator transaction with the lexical changes it publishes on apply.
    pub fn admin_with_lexical(
        payload: SpaceTransactionPayload,
        lexical: Vec<LexicalChange>,
    ) -> Self {
        let transaction_id = *payload.transaction_id().0.as_bytes();
        Self {
            keys: None,
            payload,
            transaction_id,
            settlement: TransactionSettlement::Admin,
            lexical,
        }
    }

    /// Whether the staged transaction retires any memory.
    pub fn retires_memories(&self) -> bool {
        self.lexical
            .iter()
            .any(|change| matches!(change, LexicalChange::MemoryForgotten { .. }))
    }

    /// Apply the transaction at its synced LSN and settle it. An unresolved
    /// append or a failed apply faults the space; so does a scoped
    /// transaction its store cannot mark committed after the apply.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SettledTransaction, OpError>) {
        let Self {
            keys,
            payload,
            transaction_id,
            settlement,
            lexical,
        } = self;
        let request_id = RequestId(uuid::Uuid::from_bytes(transaction_id));
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space transaction", request_id, error),
        };
        let apply_keys: Option<&dyn brain_metadata::SubjectDataKeys> = match &settlement {
            TransactionSettlement::Restore => Some(ctx.keys()),
            _ => keys
                .as_ref()
                .map(|key| key as &dyn brain_metadata::SubjectDataKeys),
        };
        let apply = ctx
            .records()
            .commit_transaction(ctx.placement(), lsn, &payload, apply_keys);
        if let Err(error) = apply {
            tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space transaction needs replay reconciliation");
            return apply_failed(request_id, lsn);
        }
        ctx.measure_backlog();
        drop(keys);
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
                    let fault = WriteFault::new(request_id, Some(lsn));
                    return (
                        Effect::Faulted {
                            fault,
                            applied: Some(lsn),
                        },
                        Err(owner_faulted()),
                    );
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
            TransactionSettlement::Admin | TransactionSettlement::Restore => {
                SettledTransaction::Admin
            }
        };
        (Effect::Applied { lsn, lexical }, Ok(settled))
    }
}

/// Build the atomic replacement from the exact-space ENCODE payload.
pub fn replacement_transaction(
    encode: brain_storage::wal::payload::SpaceEncodePayload,
    predecessor: MemoryId,
) -> Result<SpaceTransactionPayload, OpError> {
    let identity = encode.identity();
    let transaction_id = brain_core::TxnId(uuid::Uuid::now_v7());
    let member = SpaceTransactionOperation::encode_replacing(encode, Some(predecessor))
        .map_err(unavailable)?;
    SpaceTransactionPayload::new_group(
        identity,
        transaction_id,
        member.created_at_unix_nanos(),
        vec![member],
    )
    .map_err(unavailable)
}

pub fn buffered_encode_ack(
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

pub fn transaction_authority(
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
    operations: &[brain_ops::handlers::txn::TxnBufferOperation<'_>],
    catalog: &brain_storage::NamespaceCatalog,
    keys: Option<&PayloadKeys>,
) -> Result<
    (
        brain_storage::wal::payload::SpaceTransactionPayload,
        Vec<LexicalChange>,
    ),
    OpError,
> {
    let mut members = Vec::with_capacity(operations.len());
    let mut lexical = Vec::new();
    for operation in operations {
        members.push(space_transaction_member(
            identity,
            namespace,
            *operation,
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

/// The members a scoped commit persists: the buffered operations in order,
/// minus every FORGET that no longer changes state in the generation's current
/// lifecycle or after the earlier members of the same transaction. A FORGET of
/// a memory that is absent and not encoded earlier in the transaction is
/// refused, so a commit never persists a member recovery cannot verify.
struct CommitMembers;

impl CommitMembers {
    fn fold<'a>(
        buffer: &'a brain_ops::handlers::txn::TxnBuffer,
        reader: &ResidentSpaceRead,
        identity: SpaceIdentity,
    ) -> Result<Vec<TxnBufferOperation<'a>>, OpError> {
        let mut encoded = HashSet::new();
        let mut forgotten: HashMap<MemoryId, ForgetMode> = HashMap::new();
        let mut members = Vec::new();
        for operation in buffer.ordered_operations()? {
            match operation {
                TxnBufferOperation::Encode(encode) => {
                    encoded.insert(encode.memory_id);
                }
                // A member of another space is refused when its WAL member is built.
                TxnBufferOperation::Forget(forget) if forget.space_id == identity.space() => {
                    let held = forgotten.get(&forget.memory_id).copied();
                    let changes_state = match (held, forget.mode) {
                        (Some(ForgetMode::Hard), _)
                        | (Some(ForgetMode::Soft), ForgetMode::Soft) => false,
                        (Some(ForgetMode::Soft), ForgetMode::Hard) => true,
                        (None, mode) => {
                            match exact_forget_outcome(reader, forget.memory_id, mode)?.0 {
                                ForgetOutcome::Tombstoned => true,
                                ForgetOutcome::AlreadyTombstoned => false,
                                ForgetOutcome::MemoryNotFound
                                    if encoded.contains(&forget.memory_id) =>
                                {
                                    true
                                }
                                ForgetOutcome::MemoryNotFound => {
                                    return Err(OpError::NotFound {
                                        what: "memory",
                                        detail: format!(
                                            "{:?} is absent and not encoded in this transaction",
                                            forget.memory_id
                                        ),
                                    });
                                }
                            }
                        }
                    };
                    if !changes_state {
                        continue;
                    }
                    forgotten.insert(forget.memory_id, forget.mode);
                }
                _ => {}
            }
            members.push(operation);
        }
        Ok(members)
    }
}

/// One operation's exact-space WAL member. The lexical changes it makes once
/// committed are appended to `lexical`.
fn space_transaction_member(
    identity: SpaceIdentity,
    namespace: NamespaceId,
    operation: brain_ops::handlers::txn::TxnBufferOperation<'_>,
    catalog: &brain_storage::NamespaceCatalog,
    keys: Option<&PayloadKeys>,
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
                    speaker: encode.speaker.clone(),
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
            let intent = match &encode.source {
                Some(source) => intent.with_source(source.clone()),
                None => intent,
            };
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
            let (mode, hard) = match forget.mode {
                ForgetMode::Soft => (brain_storage::wal::payload::ForgetMode::Soft, false),
                ForgetMode::Hard => (brain_storage::wal::payload::ForgetMode::Hard, true),
            };
            lexical.push(LexicalChange::memory_forgotten(
                forget.memory_id,
                identity.space(),
                hard,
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
