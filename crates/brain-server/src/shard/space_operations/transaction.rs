//! Space transaction commits and single operations: one exact-space WAL
//! record per commit, its payload builders, and settlement of the pending
//! transaction.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, RequestId, SpaceId, SubjectId, TrustTier};
use brain_metadata::GenerationRootKeys;
use brain_ops::handlers::forget::exact_forget_outcome;
use brain_ops::handlers::txn::{TxnAuthority, TxnBufferOperation};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
use brain_ops::writer::{wal_map::space_encode_to_wal_payload, WalSink, WalSinkError};
use brain_ops::{NativeSingleOperation, OpError, RequestCaller, SingleOperationMember};
use brain_planner::executor::ResidentSpaceUse;
use brain_planner::ForgetOutcome;
use brain_protocol::envelope::request::ForgetMode;
use brain_protocol::envelope::response::{ResponseBody, TxnCommitResponse};
use brain_protocol::EncodeResponse;
use brain_storage::wal::{
    payload::{
        ForgetPayload, ForgetReason, LinkPayload, SpaceTransactionOperation,
        SpaceTransactionPayload, UnlinkPayload,
    },
    Lsn, WalRecord,
};
use brain_storage::SpaceIdentity;

use super::errors::{custody_refusal, owner_busy, owner_faulted, unavailable, use_refusal};
use super::{
    now_unix_nanos, require_scope, take_ready, FaultedSpace, PayloadKeys, PendingSpaceTransaction,
    ResidentState, SpaceOperations,
};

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
    /// An operator restore or requeue answers what its staging decided.
    Admin,
}

pub enum SettledTransaction {
    Scoped(TxnCommitResponse),
    Single(Box<ResponseBody>),
    Admin,
}

/// A transaction either answers without a write or appends its WAL record.
enum PreparedSpaceTransaction<R> {
    Replay(R),
    Append { record: WalRecord, admission: u64 },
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
                        let operations = match owner
                            .ready_for(&mut owner_state, authority.namespace(), authority.space())
                            .and_then(|ready| {
                                if ready.resident.identity() != authority.identity() {
                                    return Err(OpError::TxnNotFound);
                                }
                                let reader = ready
                                    .resident
                                    .try_acquire(authority.identity())
                                    .map_err(use_refusal)?;
                                CommitMembers::fold(&buffer, &reader, authority.identity())
                            }) {
                            Ok(operations) => operations,
                            Err(error) => {
                                store.restore_scoped_commit(transaction_id, &authority, buffer)?;
                                return Err(error);
                            }
                        };
                        let operations_applied = match u32::try_from(operations.len()) {
                            Ok(count) => count,
                            Err(_) => {
                                store.restore_scoped_commit(transaction_id, &authority, buffer)?;
                                return Err(OpError::Internal(
                                    "transaction member count overflow".into(),
                                ));
                            }
                        };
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
                                            PayloadKeys::admit(
                                                &mut GenerationRootKeys::new(
                                                    identity, keystore, ring,
                                                )?,
                                                binding,
                                                subject,
                                            )
                                        })
                                        .map_err(custody_refusal)?,
                                )
                            };
                            let (payload, lexical) = space_transaction_payload(
                                identity,
                                namespace,
                                brain_core::TxnId(uuid::Uuid::from_bytes(transaction_id)),
                                committed_at_unix_nanos,
                                &operations,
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
    pub async fn append_space_transaction(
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
        reader: &ResidentSpaceUse,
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
