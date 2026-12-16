//! Space ENCODE and content-hit writes: the native ENCODE flow, the staging
//! of each write against its space's generation, and the apply of a staged
//! ENCODE once its WAL record syncs.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{MemoryId, NamespaceId, RequestId, SubjectId, TrustTier, VECTOR_DIM};
use brain_metadata::{
    tables::memory::MemorySubject, GenerationRootKeys, MetadataDb, SpaceEncodeReceipt,
    SpaceRecordsError,
};
use brain_ops::handlers::encode::{encode_ack, PreparedNativeEncode, ValidatedNativeEncode};
use brain_ops::index::text_indexer::LexicalChange;
#[cfg(test)]
use brain_ops::write::Phase;
use brain_ops::write::SpaceEncodeIntent;
use brain_ops::writer::{wal_map::space_encode_to_wal_payload, WalSinkError};
use brain_ops::{OpError, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::executor::ResidentSpaceRead;
use brain_planner::executor::ResidentSpaceUse;
use brain_planner::executor::StampedEncode;
use brain_protocol::ops::memory::{
    EncodeStageArtifact, EncodeTrace, EncodeTraceArtifacts, EncodeTraceDedup, EncodeTraceStage,
    EncodeTraceStageStatus,
};
use brain_protocol::receipt::Stage as ReceiptStage;
use brain_protocol::{EncodeRequest, EncodeResponse, StageKind, WaitMode};
use brain_storage::wal::{
    payload::{SpaceEncodeEffects, SpaceEncodePayload},
    Lsn,
};
use brain_storage::SpaceIdentity;
use brain_telemetry::StageClock;
use redb::ReadableTable;

use super::custody::CustodyError;
use super::errors::{custody_refusal, unavailable};
use super::registry::JobClass;
use super::transaction::{buffered_encode_ack, transaction_authority};
use super::write_group::TurnFacts;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError, WriteFault};
use super::{now_unix_nanos, ContentHitQuery, PayloadKeys, SpaceOperations};
#[cfg(test)]
use super::{require_scope, ContentHitQueryInput};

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
        /// Whether it may share the pipeline, keyed on its request and its
        /// request digest.
        pipelined: bool,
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
    schema: EncodeSchema,
}

/// A terminal ENCODE result with the stage boundaries reached on its lane.
pub struct EncodeAnswer {
    result: Result<AppliedEncode, OpError>,
    stages: Option<EncodeStages>,
}

impl EncodeAnswer {
    pub fn new(result: Result<AppliedEncode, OpError>) -> Self {
        Self {
            result,
            stages: None,
        }
    }

    pub fn record_stages(&mut self, stages: EncodeStages) {
        self.stages = Some(stages);
    }

    fn timed(self, clock: &StageClock) -> Result<AppliedEncode, OpError> {
        if let Some(stages) = self.stages {
            stages.record(clock);
        }
        self.result
    }

    #[cfg(test)]
    fn into_receipt(self) -> Result<SpaceEncodeReceipt, OpError> {
        self.result.map(AppliedEncode::into_receipt)
    }
}

pub struct EncodeStages {
    wal: Instant,
    apply: Option<Instant>,
    index: Option<Instant>,
}

impl EncodeStages {
    pub fn wal_finished() -> Self {
        Self {
            wal: Instant::now(),
            apply: None,
            index: None,
        }
    }

    pub fn apply_finished(&mut self) {
        self.apply = Some(Instant::now());
    }

    pub fn index_finished(&mut self) {
        self.index = Some(Instant::now());
    }

    fn record(self, clock: &StageClock) {
        clock.mark_at(ReceiptStage::Wal, self.wal);
        if let Some(apply) = self.apply {
            clock.mark_at(ReceiptStage::Apply, apply);
        }
        if let Some(index) = self.index {
            clock.mark_at(ReceiptStage::Index, index);
        }
    }
}

struct EncodeSchema {
    generation: SchemaGenerationId,
    revision: Option<u32>,
    has_user_declarations: bool,
}

pub enum AppliedEncode {
    Existing(SpaceEncodeReceipt),
    Inserted {
        receipt: SpaceEncodeReceipt,
        schema_version: Option<u32>,
    },
}

impl AppliedEncode {
    fn response(self) -> (EncodeResponse, Option<u64>, Option<u64>) {
        match self {
            Self::Existing(receipt) => (encode_ack(&receipt), Some(0), None),
            Self::Inserted {
                receipt,
                schema_version,
            } => (encode_ack(&receipt), Some(1), schema_version.map(u64::from)),
        }
    }

    #[cfg(test)]
    fn into_receipt(self) -> SpaceEncodeReceipt {
        match self {
            Self::Existing(receipt) | Self::Inserted { receipt, .. } => receipt,
        }
    }
}

enum Probe {
    Receipt(SpaceEncodeReceipt),
    Insert(EncodeSchema),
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
        clock: &StageClock,
    ) -> Result<(EncodeResponse, Option<u64>, Option<u64>), OpError> {
        let (txn_id, wait) = (request.txn_id, request.wait);
        let validated = ValidatedNativeEncode::new(request, &caller, &ctx.planner_ctx)?;
        if wait == WaitMode::Derived && txn_id.is_some() {
            return Err(OpError::InvalidRequest(
                "Derived ENCODE requires a standalone write".into(),
            ));
        }
        let started = Instant::now();
        let key = self.slot_key(&caller).await?;
        let identity = self.published(key, None).await?.identity();
        let prepared = validated.select(ctx, key.namespace(), identity).await?;
        if let Some(txn_id) = txn_id {
            return self
                .encode_in_transaction(caller, txn_id, prepared, ctx, writer, clock)
                .await
                .map(|response| (response, None, None));
        }
        let probe = ContentHitWrite::Native {
            caller: caller.clone(),
            facts: Box::new(EncodeFacts::of(&prepared)),
        };
        if let Some(receipt) = self.submit(key, probe, JobClass::Foreground, None).await? {
            let mut response = AppliedEncode::Existing(receipt).response();
            if wait == WaitMode::Derived {
                self.finish_encode_derivation(
                    key,
                    identity,
                    ctx.encode_trace_drain_window,
                    started,
                    &mut response.0,
                )
                .await?;
            }
            return Ok(response);
        }
        if writer
            .embedding_model_fp_active()
            .is_some_and(|active| active != prepared.embedding_model_fp())
        {
            return Err(OpError::InvalidRequest(
                "selected ENCODE embedding model does not match the shard's active model".into(),
            ));
        }
        let vector = prepared.embed().await;
        clock.mark(ReceiptStage::Embed);
        let write = EncodeWrite::Native {
            caller,
            prepared: Box::new(prepared),
            vector: Box::new(vector?),
            writer,
        };
        let answer = self.submit(key, write, JobClass::Foreground, None).await?;
        let mut response = answer.timed(clock)?.response();
        if wait == WaitMode::Derived {
            self.finish_encode_derivation(
                key,
                identity,
                ctx.encode_trace_drain_window,
                started,
                &mut response.0,
            )
            .await?;
        }
        Ok(response)
    }

    async fn finish_encode_derivation(
        self: &Arc<Self>,
        key: super::registry::SlotKey,
        identity: SpaceIdentity,
        window: Duration,
        started: Instant,
        response: &mut EncodeResponse,
    ) -> Result<(), OpError> {
        use brain_metadata::{read_write_settlement, WriteKey, WriteSettlement};

        let began = Instant::now();
        let deadline = began + window;
        let source = MemoryId::from_raw(response.memory_id);
        let write = WriteKey::new(response.lsn, 0);
        let wait_for_write = !response.pending_stages.is_empty();
        let mut delay = Duration::from_millis(20);
        let (receipt, settlement) = loop {
            let published = self.published(key, Some(deadline)).await?;
            if published.identity() != identity {
                return Err(OpError::Unauthorized(
                    "ENCODE generation changed during derivation".into(),
                ));
            }
            let read = published.read()?;
            let span = tracing::Span::current();
            let (receipt, settlement) = glommio::executor()
                .spawn_blocking(move || {
                    span.in_scope(|| {
                        read.records()
                            .with_scoped_snapshot(unavailable, |txn, scope| {
                                let memories = txn
                                    .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                                    .map_err(unavailable)?;
                                let memory = memories
                                    .get(source.to_be_bytes())
                                    .map_err(unavailable)?
                                    .map(|row| row.value());
                                let settlement = if wait_for_write {
                                    read_write_settlement(txn, write).map_err(unavailable)?
                                } else {
                                    WriteSettlement::Complete
                                };
                                let receipt = match memory {
                                    Some(row) if row.is_active() && scope.owns(row.namespace_id, row.space_id_bytes) => {
                                        let failed = brain_metadata::read_failed_derivation_receipt(
                                            txn, identity, scope, &row, read.keys(),
                                            brain_protocol::ops::assertion_read::DERIVATION_RECEIPT_MAX_ROWS,
                                        ).map_err(unavailable)?;
                                        if failed.is_some() {
                                            return Ok::<_, OpError>((failed, settlement));
                                        }
                                        let payload_key = read.keys().payload_key(row.subject()).map_err(unavailable)?;
                                        let text = brain_metadata::TextReader::open(txn, Some(payload_key.as_ref()), scope)
                                            .and_then(|reader| reader.get_string_of_row(&row))
                                            .map_err(unavailable)?
                                            .unwrap_or_default();
                                        brain_metadata::SpaceAssertionTable::for_generation(identity, scope.namespace(), read.keys())
                                            .read(txn, source, row.subject(), &text)
                                            .map_err(unavailable)?
                                            .map(|(_, set)| brain_metadata::project_derivation_receipt(
                                                &set,
                                                brain_protocol::ops::assertion_read::DERIVATION_RECEIPT_MAX_ROWS,
                                            ))
                                            .transpose()
                                            .map_err(unavailable)?
                                    }
                                    _ => None,
                                };
                                Ok::<_, OpError>((receipt, settlement))
                            })
                    })
                })
                .await?;
            let now = Instant::now();
            if !matches!(settlement, WriteSettlement::Pending) || now >= deadline {
                break (receipt, settlement);
            }
            glommio::timer::sleep(delay.min(deadline - now)).await;
            delay = (delay * 2).min(Duration::from_millis(250));
        };

        let elapsed = |from: Instant| u64::try_from(from.elapsed().as_micros()).unwrap_or(u64::MAX);
        let mut stages = Vec::with_capacity(response.pending_stages.len().max(1));
        for kind in response.pending_stages.iter().copied().chain(
            (response.pending_stages.is_empty() && receipt.is_some())
                .then_some(StageKind::Extractor),
        ) {
            let (name, stage) = match kind {
                StageKind::Extractor => ("extractor", super::Stage::Extraction),
                StageKind::AutoEdge => ("auto_edge", super::Stage::AutoEdges),
                StageKind::TemporalEdge => ("temporal_edge", super::Stage::TemporalEdges),
            };
            let status = match &settlement {
                WriteSettlement::Complete => EncodeTraceStageStatus::Ok,
                WriteSettlement::Failed(failure) if failure.stage() == stage => {
                    EncodeTraceStageStatus::Failed
                }
                WriteSettlement::Failed(_) => EncodeTraceStageStatus::Skipped,
                WriteSettlement::Pending if kind != StageKind::Extractor || receipt.is_none() => {
                    EncodeTraceStageStatus::Timeout
                }
                WriteSettlement::Pending => EncodeTraceStageStatus::Ok,
            };
            stages.push(EncodeTraceStage {
                name: name.into(),
                status,
                latency_us: elapsed(began),
                detail: String::new(),
                artifact: receipt
                    .as_ref()
                    .filter(|_| kind == StageKind::Extractor)
                    .map(|receipt| EncodeStageArtifact {
                        receipt: Some(receipt.clone()),
                        ..Default::default()
                    }),
            });
        }
        response.trace = Some(EncodeTrace {
            stages,
            artifacts: EncodeTraceArtifacts {
                entities: Vec::new(),
                statements: Vec::new(),
                relations: Vec::new(),
                indexes: Vec::new(),
                dedup: EncodeTraceDedup {
                    was_deduplicated: response.was_deduplicated,
                    matched_memory_id: response.was_deduplicated.then_some(response.memory_id),
                },
            },
            total_latency_us: elapsed(started),
        });
        Ok(())
    }

    async fn encode_in_transaction(
        self: Arc<Self>,
        caller: RequestCaller,
        txn_id: [u8; 16],
        prepared: PreparedNativeEncode,
        ctx: &OpsContext,
        writer: Arc<RealWriterHandle>,
        clock: &StageClock,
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
        let key = self.slot_key(&caller).await?;
        let authenticated_namespace = key.namespace();
        require_encode_actor(&caller, authenticated_namespace, namespace, subject, tier)?;
        let read = self.transaction_encode_read(key, identity).await?;
        let authority_for_preflight = authority.clone();
        let store = Arc::clone(&ctx.txn_store);
        let preflight_read = read.clone();
        let (replay, has_active_schema) = glommio::executor()
            .spawn_blocking(move || {
                let replay = store.scoped_encode_replay(
                    txn_id,
                    &authority_for_preflight,
                    request_id,
                    request_hash,
                )?;
                let has_active_schema =
                    preflight_read
                        .records()
                        .with_scoped_snapshot(unavailable, |txn, scope| {
                            brain_metadata::space_schema::read_space_schema(txn, scope)
                                .map(|overlay| {
                                    overlay.is_some_and(|schema| !schema.decls().is_empty())
                                })
                                .map_err(unavailable)
                        })?;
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

        let vector = prepared.embed().await;
        clock.mark(ReceiptStage::Embed);
        let vector = vector?;
        let authority_for_admission = authority.clone();
        let store = Arc::clone(&ctx.txn_store);
        let session_id = prepared.session_id().raw();
        let embedding_model_fp = prepared.embedding_model_fp();
        let memory_id = glommio::executor()
            .spawn_blocking(move || {
                let slot = writer.reserve_memory_slot().map_err(|error| {
                    OpError::ExecError(brain_planner::ExecError::WriterFailed(error))
                })?;
                let memory_id = read
                    .records()
                    .memory_id_for_slot(slot)
                    .map_err(unavailable)?;
                let ingested_at = now_unix_nanos()?;
                let buffered = prepared.into_buffered_encode(memory_id, vector, ingested_at)?;
                store.admit_scoped_encode(txn_id, &authority_for_admission, buffered)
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
            EncodeWrite::Intent {
                intent,
                subject,
                pipelined: false,
            },
            JobClass::Foreground,
            None,
        )
        .await
        .and_then(EncodeAnswer::into_receipt)
    }

    /// As [`Self::persist_encode`], for an intent that may share the write
    /// pipeline with the writes in flight.
    #[cfg(test)]
    pub async fn persist_pipelined_encode(
        self: Arc<Self>,
        caller: RequestCaller,
        intent: SpaceEncodeIntent,
    ) -> Result<SpaceEncodeReceipt, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "ENCODE")?;
        require_scope(&caller)?;
        let key = self.slot_key(&caller).await?;
        let subject = authorize_encode(&caller, key.namespace(), &intent)?;
        self.submit(
            key,
            EncodeWrite::Intent {
                intent,
                subject,
                pipelined: true,
            },
            JobClass::Foreground,
            None,
        )
        .await
        .and_then(EncodeAnswer::into_receipt)
    }

    /// A reader of the caller's generation, held across a transactional
    /// ENCODE's admission. Refused when the space now publishes another
    /// generation than the one the ENCODE was prepared for.
    async fn transaction_encode_read(
        self: &Arc<Self>,
        key: super::registry::SlotKey,
        identity: SpaceIdentity,
    ) -> Result<super::registry::SlotRead, OpError> {
        let published = self.published(key, None).await?;
        if published.identity() != identity {
            return Err(OpError::Unauthorized(
                "ENCODE requires the prepared space generation".into(),
            ));
        }
        Ok(published.read()?)
    }
}

impl EncodeWrite {
    /// What decides whether this ENCODE may share a lane turn: a native
    /// ENCODE that binds by content may; any other runs alone.
    pub fn turn_facts(&self) -> Option<TurnFacts> {
        match self {
            Self::Native { prepared, .. } => Some(TurnFacts::new(
                prepared.request_id(),
                prepared.content_hash()?,
            )),
            #[cfg(test)]
            Self::Intent {
                intent, pipelined, ..
            } => pipelined
                .then(|| TurnFacts::new(intent.request_key().request_id(), *intent.request_hash())),
        }
    }

    /// Bytes the ENCODE keeps in memory until it is answered: its vector and
    /// one WAL record's budget for its text and metadata.
    pub fn admission_bytes(&self) -> u64 {
        let record = brain_core::bounds::WAL_RECORD_BUDGET_BYTES;
        let bytes = match self {
            Self::Native { .. } => std::mem::size_of::<[f32; VECTOR_DIM]>() + record,
            #[cfg(test)]
            Self::Intent { .. } => record,
        };
        u64::try_from(bytes).unwrap_or(u64::MAX)
    }

    /// Answer a prior receipt or a content hit, or admit the request's
    /// payload key, mark the space for derivation and yield its WAL record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<AppliedEncode, PendingEncode> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<AppliedEncode, PendingEncode>, StageError> {
        match self {
            Self::Native {
                caller,
                prepared,
                vector,
                writer,
            } => {
                let schema = match probe(ctx, &caller, &EncodeFacts::of(&prepared))? {
                    Probe::Receipt(receipt) => {
                        return Ok(Stage::Answer(Ok(AppliedEncode::Existing(receipt))));
                    }
                    Probe::Insert(schema) => schema,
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
                let ingested_at = now_unix_nanos()?;
                let write = prepared.into_write(memory_id, *vector, ingested_at)?;
                let intent =
                    SpaceEncodeIntent::new(identity, ctx.stores().catalog(), request_id, write)
                        .map_err(unavailable)?;
                stage_intent(ctx, &intent, subject, schema)
            }
            #[cfg(test)]
            Self::Intent {
                intent, subject, ..
            } => {
                let request = intent.request_key();
                require_generation(ctx, request.identity())?;
                if let Some(receipt) =
                    repeated_encode(ctx.records(), request.request_id(), intent.request_hash())?
                {
                    return Ok(Stage::Answer(Ok(AppliedEncode::Existing(receipt))));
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
                let schema = encode_schema(ctx.reader())?;
                stage_intent(ctx, &intent, subject, schema)
            }
        }
    }
}

impl ContentHitWrite {
    /// What decides whether this probe may share a lane turn: a native
    /// probe that binds by content may; any other runs alone.
    pub fn turn_facts(&self) -> Option<TurnFacts> {
        match self {
            Self::Native { facts, .. } => facts
                .query
                .map(|query| TurnFacts::new(facts.request_id, query.content_hash)),
            #[cfg(test)]
            Self::Query(_) => None,
        }
    }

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
                Probe::Insert(_) => None,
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
    ) -> (Effect, Result<AppliedEncode, OpError>) {
        let Self {
            keys,
            payload,
            request_id,
            lexical,
            schema,
        } = self;
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space ENCODE", request_id, error),
        };
        match ctx.records().commit_stamped_encode(
            ctx.placement(),
            lsn,
            &payload,
            &keys,
            schema.generation,
        ) {
            Ok(receipt) => {
                ctx.measure_backlog();
                (
                    Effect::Applied {
                        lsn: receipt.lsn(),
                        lexical,
                    },
                    Ok(AppliedEncode::Inserted {
                        receipt,
                        schema_version: schema.revision,
                    }),
                )
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space ENCODE needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

impl PendingEncode {
    /// Apply a run of synced ENCODEs, in LSN order, in one metadata commit,
    /// each answered as [`Self::finish`] would answer it. When the run's
    /// commit is refused nothing of it is applied, and each write is applied
    /// alone instead, so the write that faults the space is the one that
    /// would have faulted it alone; the writes behind it are answered
    /// faulted unapplied and replay applies them in LSN order.
    pub fn finish_run(
        ctx: &LaneCtx<'_>,
        run: Vec<(Self, Lsn)>,
    ) -> Vec<(Effect, Result<AppliedEncode, OpError>)> {
        if run.len() == 1 {
            return run
                .into_iter()
                .map(|(pending, lsn)| pending.finish(ctx, Ok(lsn)))
                .collect();
        }
        let committed = {
            let stamped: Vec<_> = run
                .iter()
                .map(|(pending, lsn)| StampedEncode {
                    lsn: *lsn,
                    payload: &pending.payload,
                    keys: &pending.keys,
                    generation: pending.schema.generation,
                })
                .collect();
            ctx.records()
                .commit_stamped_encodes(ctx.placement(), &stamped)
        };
        match committed {
            Ok(receipts) => {
                ctx.measure_backlog();
                run.into_iter()
                    .zip(receipts)
                    .map(|((pending, _), receipt)| {
                        (
                            Effect::Applied {
                                lsn: receipt.lsn(),
                                lexical: pending.lexical,
                            },
                            Ok(AppliedEncode::Inserted {
                                receipt,
                                schema_version: pending.schema.revision,
                            }),
                        )
                    })
                    .collect()
            }
            Err(error) => {
                tracing::warn!(
                    writes = run.len(),
                    %error,
                    "a run of synced space ENCODEs is applied one at a time"
                );
                let mut faulted = false;
                run.into_iter()
                    .map(|(pending, lsn)| {
                        let outcome = if faulted {
                            Err(WalSinkError::Internal(
                                "a write logged ahead of this one failed to apply".into(),
                            ))
                        } else {
                            Ok(lsn)
                        };
                        let finished = pending.finish(ctx, outcome);
                        faulted |= matches!(finished.0, Effect::Faulted { .. });
                        finished
                    })
                    .collect()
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
    let schema = encode_schema(ctx.reader())?;
    if let Some(query) = facts.query {
        if let Some(receipt) = bind_content(ctx, &query.with_schema(schema.has_user_declarations))?
        {
            return Ok(Probe::Receipt(receipt));
        }
    }
    Ok(Probe::Insert(schema))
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
        Some(ctx.keys().payload_key(subject).map_err(unavailable)?)
    } else {
        None
    };
    let result = ctx.records().commit_content_hit(
        ctx.placement(),
        &request,
        query.has_active_schema,
        payload_key
            .as_deref()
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
    schema: EncodeSchema,
) -> Result<Stage<AppliedEncode, PendingEncode>, StageError> {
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
        .with_effects(SpaceEncodeEffects::derivations(
            schema.has_user_declarations,
        ));
    let record = payload.wal_record();
    ctx.mark_derivation()?;
    ctx.mark_links()?;
    Ok(Stage::Append {
        record,
        pending: PendingEncode {
            keys,
            payload,
            request_id: request.request_id(),
            lexical: LexicalChange::of_write(intent.write()),
            schema,
        },
    })
}

/// The generation stamp and user declaration receipt fields share one owner snapshot.
fn encode_schema(operation: &ResidentSpaceRead) -> Result<EncodeSchema, OpError> {
    operation.with_scoped_snapshot(unavailable, |txn, scope| {
        let generations = txn
            .open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
            .map_err(unavailable)?;
        let (_, generation) = generations
            .get(())
            .map_err(unavailable)?
            .ok_or_else(|| unavailable(SpaceRecordsError::SchemaGenerationMismatch))?
            .value();
        let overlay =
            brain_metadata::space_schema::read_space_schema(txn, scope).map_err(unavailable)?;
        Ok(EncodeSchema {
            generation: SchemaGenerationId::from_bytes(generation),
            revision: overlay.as_ref().map(|schema| schema.version()),
            has_user_declarations: overlay.is_some_and(|schema| !schema.decls().is_empty()),
        })
    })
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
