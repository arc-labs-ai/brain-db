//! Space ENCODE and content-hit writes: the native ENCODE flow, the staging
//! of each write against its space's generation, and the apply of a staged
//! ENCODE once its WAL record syncs.

use std::convert::Infallible;
use std::sync::Arc;

use brain_core::{NamespaceId, RequestId, SubjectId, TrustTier, VECTOR_DIM};
use brain_metadata::{tables::memory::MemorySubject, GenerationRootKeys, SpaceEncodeReceipt};
use brain_ops::handlers::encode::{encode_ack, PreparedNativeEncode, ValidatedNativeEncode};
use brain_ops::index::text_indexer::LexicalChange;
#[cfg(test)]
use brain_ops::write::Phase;
use brain_ops::write::SpaceEncodeIntent;
use brain_ops::writer::{wal_map::space_encode_to_wal_payload, WalSinkError};
use brain_ops::{OpError, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::executor::context::NamespaceStores;
use brain_planner::executor::ResidentSpaceUse;
use brain_protocol::{EncodeRequest, EncodeResponse, WaitMode};
use brain_storage::wal::{
    payload::{SpaceEncodeEffects, SpaceEncodePayload},
    Lsn,
};
use brain_storage::SpaceIdentity;

use super::custody::CustodyError;
use super::errors::{custody_refusal, owner_busy, owner_faulted, unavailable, use_refusal};
use super::registry::{JobClass, SlotKey};
use super::transaction::{buffered_encode_ack, transaction_authority};
use super::writes::{Effect, LaneCtx, Stage, StageError, WriteFault};
#[cfg(test)]
use super::{require_scope, ContentHitQueryInput};
use super::{ContentHitQuery, PayloadKeys, SpaceOperations, SpaceOwner};

/// An ENCODE with ACK that inserts one memory unless its request already
/// has a receipt or its content binds to an existing memory.
pub enum EncodeWrite {
    /// A validated, embedded native ENCODE. Its memory slot is reserved from
    /// `writer` only once staging decides to insert.
    Native {
        caller: RequestCaller,
        prepared: Box<PreparedNativeEncode>,
        vector: Box<[f32; VECTOR_DIM]>,
        writer: Arc<RealWriterHandle>,
    },
    /// A built intent, already authorized for its actor, whose memory
    /// identifier the caller allocated; refused when that slot's identifier
    /// has changed.
    #[cfg(test)]
    Intent {
        intent: SpaceEncodeIntent,
        subject: Option<SubjectId>,
    },
}

/// An ENCODE's probe: it answers the request's prior receipt or binds the
/// request to a memory with the same content, and never inserts a memory.
pub enum ContentHitWrite {
    /// The probe a native ENCODE runs before it embeds.
    Native {
        caller: RequestCaller,
        facts: Box<EncodeFacts>,
    },
    /// A content-hit query against a known generation, already authorized
    /// for its actor.
    #[cfg(test)]
    Query(ContentHitQuery),
}

/// What an ENCODE's probe checks, taken from its prepared request.
#[derive(Clone, Copy)]
pub struct EncodeFacts {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    subject: Option<MemorySubject>,
    tier: TrustTier,
    query: Option<ContentHitQuery>,
}

impl EncodeFacts {
    pub fn of(prepared: &PreparedNativeEncode) -> Self {
        Self {
            identity: prepared.identity(),
            namespace: prepared.namespace(),
            request_id: prepared.request_id(),
            request_digest: *prepared.request_digest(),
            subject: prepared.subject(),
            tier: prepared.tier(),
            query: ContentHitQuery::from_prepared(prepared),
        }
    }
}

/// A staged ENCODE: its admitted payload keys, its WAL payload and the
/// lexical changes it makes once applied.
pub struct PendingEncode {
    keys: PayloadKeys,
    payload: SpaceEncodePayload,
    request_id: RequestId,
    lexical: Vec<LexicalChange>,
}

enum Probe {
    Receipt(SpaceEncodeReceipt),
    Insert { has_active_schema: bool },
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
        let key = SlotKey::new(namespace, caller.space_id)?;
        let probe = ContentHitWrite::Native {
            caller: caller.clone(),
            facts: Box::new(EncodeFacts::of(&prepared)),
        };
        if let Some(receipt) = self.submit(key, probe, JobClass::Foreground, None).await? {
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
        let vector = Box::new(prepared.embed().await?);
        let write = EncodeWrite::Native {
            caller,
            prepared: Box::new(prepared),
            vector,
            writer,
        };
        let receipt = self.submit(key, write, JobClass::Foreground, None).await?;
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
                let has_active_schema = schema_presence(
                    &preflight_owner.stores,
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
                let has_active_schema = schema_presence(
                    &owner.stores,
                    &operation,
                    authenticated_namespace,
                    &schema_name,
                );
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

    /// Resolve a content hit through the same space write path ENCODE uses.
    #[cfg(test)]
    pub async fn content_hit(
        self: Arc<Self>,
        caller: RequestCaller,
        query: ContentHitQuery,
    ) -> Result<Option<SpaceEncodeReceipt>, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "ENCODE")?;
        require_scope(&caller)?;
        caller.require_space(query.identity.space(), "ENCODE")?;
        let key = self.slot_key(&caller).await?;
        query.authorize_actor(&caller, key.namespace())?;
        self.submit(
            key,
            ContentHitWrite::Query(query),
            JobClass::Foreground,
            None,
        )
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
        caller.require(brain_metadata::api_keys::bits::ENCODE, "ENCODE")?;
        require_scope(&caller)?;
        caller.require_space(intent.request_key().identity().space(), "ENCODE")?;
        let key = self.slot_key(&caller).await?;
        let subject = authorize_encode(&caller, key.namespace(), &intent)?;
        self.submit(
            key,
            EncodeWrite::Intent { intent, subject },
            JobClass::Foreground,
            None,
        )
        .await
    }

    fn acquire_encode(
        &self,
        owner: &mut SpaceOwner,
        caller: &RequestCaller,
        namespace: NamespaceId,
        identity: SpaceIdentity,
    ) -> Result<ResidentSpaceUse, OpError> {
        let ready = self.ready_for(owner, namespace, caller.space_id)?;
        if ready.resident.identity() != identity {
            return Err(OpError::Unauthorized(
                "ENCODE requires the prepared space generation".into(),
            ));
        }
        ready.resident.try_acquire(identity).map_err(use_refusal)
    }
}

impl EncodeWrite {
    /// Answer a prior receipt or a content hit, or admit the request's
    /// payload key, mark the space for derivation and yield its WAL record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<SpaceEncodeReceipt, PendingEncode> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<SpaceEncodeReceipt, PendingEncode>, StageError> {
        match self {
            Self::Native {
                caller,
                prepared,
                vector,
                writer,
            } => {
                let has_active_schema = match probe(ctx, &caller, &EncodeFacts::of(&prepared))? {
                    Probe::Receipt(receipt) => return Ok(Stage::Answer(Ok(receipt))),
                    Probe::Insert { has_active_schema } => has_active_schema,
                };
                let slot = writer.reserve_memory_slot().map_err(|error| {
                    OpError::ExecError(brain_planner::ExecError::WriterFailed(error))
                })?;
                let memory_id = ctx
                    .records()
                    .memory_id_for_slot(slot)
                    .map_err(unavailable)?;
                let request_id = prepared.request_id();
                let identity = prepared.identity();
                let subject = prepared.subject().map(MemorySubject::subject);
                let write =
                    prepared.into_write(memory_id, *vector, brain_ops::clock::now_unix_nanos())?;
                let intent =
                    SpaceEncodeIntent::new(identity, ctx.stores().catalog(), request_id, write)
                        .map_err(unavailable)?;
                stage_intent(ctx, &intent, subject, has_active_schema)
            }
            #[cfg(test)]
            Self::Intent { intent, subject } => {
                let request = intent.request_key();
                require_generation(ctx, request.identity())?;
                if let Some(receipt) =
                    repeated_encode(ctx.records(), request.request_id(), intent.request_hash())?
                {
                    return Ok(Stage::Answer(Ok(receipt)));
                }
                let candidate = ctx
                    .records()
                    .memory_id_for_slot(intent.memory_id().slot())
                    .map_err(unavailable)?;
                if candidate != intent.memory_id() {
                    return Err(
                        OpError::Conflict("ENCODE memory slot version has changed".into()).into(),
                    );
                }
                stage_intent(ctx, &intent, subject, false)
            }
        }
    }
}

impl ContentHitWrite {
    /// Answer the request's prior receipt or its content hit, or `None` when
    /// the request must insert. A receipt that fails to commit faults the
    /// space.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<Option<SpaceEncodeReceipt>, Infallible> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<Option<SpaceEncodeReceipt>, Infallible>, StageError> {
        let receipt = match self {
            Self::Native { caller, facts } => match probe(ctx, &caller, &facts)? {
                Probe::Receipt(receipt) => Some(receipt),
                Probe::Insert { .. } => None,
            },
            #[cfg(test)]
            Self::Query(query) => {
                require_generation(ctx, query.identity)?;
                match repeated_encode(ctx.records(), query.request_id, &query.request_digest)? {
                    Some(receipt) => Some(receipt),
                    None => bind_content(ctx, &query)?,
                }
            }
        };
        Ok(Stage::Answer(Ok(receipt)))
    }
}

impl PendingEncode {
    /// Apply the ENCODE at its synced LSN. An unresolved append or a failed
    /// apply faults the space; a storage fault is answered as the shard's.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<SpaceEncodeReceipt, OpError>) {
        let Self {
            keys,
            payload,
            request_id,
            lexical,
        } = self;
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => {
                tracing::error!(error = %error, "space ENCODE WAL disposition is unresolved");
                let refusal = match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                };
                let fault = WriteFault::new(request_id, None);
                return (
                    Effect::Faulted {
                        fault,
                        applied: None,
                    },
                    Err(refusal),
                );
            }
        };
        match ctx
            .records()
            .commit_encode(ctx.placement(), lsn, &payload, &keys)
        {
            Ok(receipt) => {
                ctx.measure_backlog();
                (
                    Effect::Applied {
                        lsn: receipt.lsn(),
                        lexical,
                    },
                    Ok(receipt),
                )
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space ENCODE needs replay reconciliation");
                let fault = WriteFault::new(request_id, Some(lsn));
                (
                    Effect::Faulted {
                        fault,
                        applied: None,
                    },
                    Err(owner_faulted()),
                )
            }
        }
    }
}

/// The probe every native ENCODE runs: the caller is the prepared actor of
/// the generation it was prepared for, a prior receipt answers the request,
/// and a content hit binds it.
fn probe(
    ctx: &mut LaneCtx<'_>,
    caller: &RequestCaller,
    facts: &EncodeFacts,
) -> Result<Probe, StageError> {
    let namespace = ctx.namespace();
    match &facts.query {
        Some(query) => query.authorize_actor(caller, namespace)?,
        None => require_encode_actor(
            caller,
            namespace,
            facts.namespace,
            facts.subject,
            facts.tier,
        )?,
    }
    require_generation(ctx, facts.identity)?;
    if let Some(receipt) = repeated_encode(ctx.records(), facts.request_id, &facts.request_digest)?
    {
        return Ok(Probe::Receipt(receipt));
    }
    let has_active_schema =
        schema_presence(ctx.stores(), ctx.records(), namespace, &caller.namespace);
    if let Some(query) = facts.query {
        if let Some(receipt) = bind_content(ctx, &query.with_schema(has_active_schema))? {
            return Ok(Probe::Receipt(receipt));
        }
    }
    Ok(Probe::Insert { has_active_schema })
}

fn require_generation(ctx: &LaneCtx<'_>, identity: SpaceIdentity) -> Result<(), OpError> {
    if ctx.identity() != identity {
        return Err(OpError::Unauthorized(
            "ENCODE requires the prepared space generation".into(),
        ));
    }
    Ok(())
}

/// Bind the request to a memory of the same content. A receipt the
/// generation fails to commit faults the space.
fn bind_content(
    ctx: &LaneCtx<'_>,
    query: &ContentHitQuery,
) -> Result<Option<SpaceEncodeReceipt>, StageError> {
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
    let payload_key = if ctx
        .records()
        .content_hit_mac_present(subject)
        .map_err(unavailable)?
    {
        let binding = ctx.binding();
        Some(
            ctx.custody()
                .write(|keystore, ring| {
                    GenerationRootKeys::new(query.identity, keystore, ring)?
                        .replay_payload_key(binding, subject)
                })
                .map_err(custody_refusal)?,
        )
    } else {
        None
    };
    let result = ctx.records().commit_content_hit(
        ctx.placement(),
        &request,
        query.has_active_schema,
        payload_key
            .as_ref()
            .map(|keys| keys as &dyn brain_metadata::SubjectDataKeys),
    );
    match result {
        Ok(receipt) => Ok(receipt),
        Err(brain_planner::executor::ResidentSpaceRecordsError::EncodeReceipt(
            brain_metadata::SpaceEncodeReceiptError::Conflict,
        )) => {
            Err(OpError::Conflict("ENCODE request_id was used with different inputs".into()).into())
        }
        Err(
            error @ brain_planner::executor::ResidentSpaceRecordsError::EncodeReceipt(
                brain_metadata::SpaceEncodeReceiptError::Commit(_),
            ),
        ) => {
            tracing::error!(error = %error, "content-hit receipt commit requires reconciliation");
            Err(StageError::Faulted(WriteFault::new(query.request_id, None)))
        }
        Err(error) => Err(unavailable(error).into()),
    }
}

/// Admit the request's payload key, mark the space for derivation and yield
/// the ENCODE's WAL record. A custody publication whose outcome is unknown
/// faults the space.
fn stage_intent(
    ctx: &mut LaneCtx<'_>,
    intent: &SpaceEncodeIntent,
    subject: Option<SubjectId>,
    has_active_schema: bool,
) -> Result<Stage<SpaceEncodeReceipt, PendingEncode>, StageError> {
    let request = intent.request_key();
    let identity = request.identity();
    let binding = ctx.binding();
    let keys = ctx.custody().write(|keystore, ring| {
        PayloadKeys::admit(
            &mut GenerationRootKeys::new(identity, keystore, ring)?,
            binding,
            subject,
        )
    });
    let keys = match keys {
        Ok(keys) => keys,
        Err(CustodyError::Uncertain(error)) => {
            tracing::error!(error = %error, "space payload custody publication needs reconciliation");
            return Err(StageError::Faulted(WriteFault::new(
                request.request_id(),
                None,
            )));
        }
        Err(error) => return Err(custody_refusal(error).into()),
    };
    let payload = space_encode_to_wal_payload(intent, &keys)
        .map_err(unavailable)?
        .with_effects(SpaceEncodeEffects::derivations(has_active_schema));
    let record = payload.wal_record();
    ctx.mark_derivation()?;
    Ok(Stage::Append {
        record,
        pending: PendingEncode {
            keys,
            payload,
            request_id: request.request_id(),
            lexical: LexicalChange::of_write(intent.write()),
        },
    })
}

/// Whether the namespace declares a schema for `name`: the generation's own
/// declaration first, then the namespace control store's. An unresolved
/// lookup reads as no schema.
fn schema_presence(
    stores: &NamespaceStores,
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
        let control = stores.get(namespace).map_err(|error| error.to_string())?;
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
