//! Space ENCODE and content-hit writes: staging under the owner lock, the WAL
//! append, and settlement of the pending admission.

use std::sync::Arc;

use brain_core::{NamespaceId, RequestId, SubjectId, TrustTier, VECTOR_DIM};
use brain_metadata::{tables::memory::MemorySubject, GenerationRootKeys, SpaceEncodeReceipt};
use brain_ops::handlers::encode::{encode_ack, PreparedNativeEncode, ValidatedNativeEncode};
use brain_ops::index::text_indexer::LexicalChange;
#[cfg(test)]
use brain_ops::write::Phase;
use brain_ops::write::SpaceEncodeIntent;
use brain_ops::writer::{wal_map::space_encode_to_wal_payload, WalSink, WalSinkError};
use brain_ops::{OpError, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::executor::ResidentSpaceUse;
use brain_protocol::{EncodeRequest, EncodeResponse, WaitMode};
use brain_storage::wal::{payload::SpaceEncodeEffects, Lsn, WalRecord};

use super::custody::CustodyError;
use super::errors::{custody_refusal, owner_busy, owner_faulted, unavailable, use_refusal};
use super::transaction::{buffered_encode_ack, transaction_authority};
use super::{
    ready_state, take_ready, ContentHitQuery, EncodeAdmission, EncodeTicket, FaultedSpace,
    PayloadKeys, PendingEncode, ResidentState, SpaceOperations, SpaceOwner,
};
#[cfg(test)]
use super::{require_scope, ContentHitQueryInput};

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

impl SpaceOperations {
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

    pub fn finish_content_hit(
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
            PayloadKeys::admit(
                &mut GenerationRootKeys::new(identity, keystore, ring)?,
                binding,
                subject,
            )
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
    pub fn finish_encode(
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
