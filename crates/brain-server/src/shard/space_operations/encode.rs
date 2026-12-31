//! Space ENCODE and content-hit writes: the native ENCODE flow, the staging
//! of each write against its space's generation, and the apply of a staged
//! ENCODE once its WAL record syncs.

#[cfg(test)]
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use brain_core::{MemoryId, NamespaceId, RequestId, SubjectId, TrustTier};
use brain_metadata::{
    tables::memory::MemorySubject, GenerationRootKeys, MetadataDb, SpaceEncodeReceipt,
    SpaceEncodeReplay, SpaceRecordsError,
};
use brain_ops::handlers::encode::{
    encode_ack, encode_replay_ack, PreparedNativeEncode, ValidatedNativeEncode,
};
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::write::{EncodeSource, Phase, SpaceEncodeIntent, SpaceEncodeIntentError, Write};
use brain_ops::writer::{wal_map::space_encode_to_wal_payload, WalSinkError};
use brain_ops::{OpError, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::executor::ResidentSpaceRead;
use brain_planner::executor::ResidentSpaceUse;
use brain_planner::executor::StampedEncode;
use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::ops::memory::{
    EncodeStageArtifact, EncodeTrace, EncodeTraceArtifacts, EncodeTraceDedup, EncodeTraceStage,
    EncodeTraceStageStatus,
};
use brain_protocol::ops::memory::{MemorySupersedeRequest, MemorySupersedeResponse};
use brain_protocol::receipt::Stage as ReceiptStage;
use brain_protocol::{EncodeRequest, EncodeResponse, StageKind, WaitMode};
use brain_storage::wal::{
    payload::{SpaceEncodeEffects, SpaceEncodePayload},
    Lsn,
};
use brain_storage::{NamespaceCatalog, SpaceIdentity};
use brain_telemetry::StageClock;
use redb::ReadableTable;

use super::custody::CustodyError;
use super::errors::{custody_refusal, unavailable};
use super::registry::JobClass;
use super::transaction::{buffered_encode_ack, replacement_transaction, transaction_authority};
use super::write_group::TurnFacts;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError, WriteFault};
use super::{now_unix_nanos, ContentHitQuery, PayloadKeys, SpaceOperations};
#[cfg(test)]
use super::{require_scope, ContentHitQueryInput};

/// An ENCODE with ACK that inserts one memory unless its request already
/// has a receipt or its content binds to an existing memory.
pub enum EncodeWrite {
    /// A validated native ENCODE; its memory is embedded after the ack.
    /// Its memory slot is reserved from `writer` only once staging decides
    /// to insert.
    Native {
        caller: RequestCaller,
        prepared: Box<PreparedNativeEncode>,
        writer: Arc<RealWriterHandle>,
        predecessor: Option<MemoryId>,
    },
    /// A built intent, already authorized for its actor, whose memory
    /// identifier the caller allocated; refused when that slot's identifier
    /// has changed.
    #[cfg(test)]
    Intent {
        intent: SpaceEncodeIntent,
        subject: Option<SubjectId>,
        predecessor: Option<MemoryId>,
        /// Whether it may share the pipeline, keyed on its request and its
        /// request digest. A replacement never does.
        pipelined: bool,
    },
}

/// An ENCODE's probe: it answers the request's prior receipt or binds the
/// request to a memory with the same content, and never inserts a memory.
#[cfg(test)]
pub enum ContentHitWrite {
    /// A content-hit query against a known generation, already authorized
    /// for its actor.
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
    predecessor: Option<MemoryId>,
}

impl EncodeFacts {
    fn of(prepared: &PreparedNativeEncode, predecessor: Option<MemoryId>) -> Self {
        Self {
            identity: prepared.identity(),
            namespace: prepared.namespace(),
            request_id: prepared.request_id(),
            request_digest: operation_digest(*prepared.request_digest(), predecessor),
            subject: prepared.subject(),
            tier: prepared.tier(),
            query: if predecessor.is_none() {
                ContentHitQuery::from_prepared(prepared)
            } else {
                None
            },
            predecessor,
        }
    }
}

/// A staged ENCODE: its admitted payload keys, its WAL payload, the
/// lexical changes it makes and the `Encoded` event it publishes once applied.
pub struct PendingEncode {
    keys: PayloadKeys,
    payload: EncodeCommit,
    request_id: RequestId,
    lexical: Vec<LexicalChange>,
    schema: EncodeSchema,
    event: Box<brain_ops::EventEnvelope>,
}

enum EncodeCommit {
    Standalone(Box<SpaceEncodePayload>),
    Replacement {
        predecessor: MemoryId,
        payload: brain_storage::wal::payload::SpaceTransactionPayload,
    },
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

    /// Publishes the `Encoded` event of a newly inserted memory; a repeated
    /// or failed ENCODE publishes nothing.
    pub fn publish_encoded(&mut self, events: &brain_ops::EventBus) {
        if let Ok(applied) = &mut self.result {
            if let Some(event) = applied.take_encoded_event() {
                events.publish_prestamped(*event);
            }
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
    /// A content hit binding the request to an already committed memory,
    /// answered with that memory's stages still outstanding.
    Existing(SpaceEncodeReplay),
    /// The request's own committed ENCODE, answered again with the stages
    /// still outstanding.
    Replayed(SpaceEncodeReplay),
    Inserted {
        receipt: SpaceEncodeReceipt,
        schema_version: Option<u32>,
        encoded_event: Option<Box<brain_ops::EventEnvelope>>,
    },
}

impl AppliedEncode {
    fn response(self) -> (EncodeResponse, Option<u64>, Option<u64>) {
        match self {
            Self::Existing(answer) | Self::Replayed(answer) => {
                (encode_replay_ack(&answer), Some(0), None)
            }
            Self::Inserted {
                receipt,
                schema_version,
                ..
            } => (encode_ack(&receipt), Some(1), schema_version.map(u64::from)),
        }
    }

    fn take_encoded_event(&mut self) -> Option<Box<brain_ops::EventEnvelope>> {
        match self {
            Self::Inserted { encoded_event, .. } => encoded_event.take(),
            Self::Existing(_) | Self::Replayed(_) => None,
        }
    }

    #[cfg(test)]
    fn into_receipt(self) -> SpaceEncodeReceipt {
        match self {
            Self::Inserted { receipt, .. } => receipt,
            Self::Existing(answer) | Self::Replayed(answer) => *answer.receipt(),
        }
    }
}

enum Probe {
    Replay(SpaceEncodeReplay),
    ContentHit(SpaceEncodeReplay),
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
        if !prepared.deduplicate() {
            return None;
        }
        Some(Self {
            identity: prepared.identity(),
            namespace: prepared.namespace(),
            request_id: prepared.request_id(),
            request_digest: *prepared.request_digest(),
            content_hash: prepared.fingerprint_preimage(),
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
        self.encode_operation(caller, request, ctx, writer, clock, None)
            .await
    }

    /// Replace a memory in the caller's exact space and identify both members of the chain.
    pub async fn supersede(
        self: Arc<Self>,
        caller: RequestCaller,
        request: MemorySupersedeRequest,
        ctx: &OpsContext,
        writer: Arc<RealWriterHandle>,
        clock: &StageClock,
    ) -> Result<(MemorySupersedeResponse, Option<u64>, Option<u64>), OpError> {
        caller.require(brain_metadata::api_keys::bits::FORGET, "MEMORY_SUPERSEDE")?;
        let predecessor = MemoryId::from_raw(request.memory_id);
        let replacement = EncodeRequest {
            text: request.text,
            session_id: request.session_id,
            source_context: request.source_context,
            act_as: request.act_as,
            txn_id: None,
            wait: WaitMode::Ack,
            allow_duplicates: true,
        };
        let (ack, writes, schema) = self
            .encode_operation(caller, replacement, ctx, writer, clock, Some(predecessor))
            .await?;
        Ok((
            MemorySupersedeResponse {
                memory_id: ack.memory_id,
                superseded_id: request.memory_id,
                lsn: ack.lsn,
                pending_stages: ack.pending_stages,
            },
            writes,
            schema,
        ))
    }

    async fn encode_operation(
        self: Arc<Self>,
        caller: RequestCaller,
        request: EncodeRequest,
        ctx: &OpsContext,
        writer: Arc<RealWriterHandle>,
        clock: &StageClock,
        predecessor: Option<MemoryId>,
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
        let identity = self
            .published(key, JobClass::Foreground, None)
            .await?
            .identity();
        let prepared = validated.select(ctx, key.namespace(), identity).await?;
        if let Some(txn_id) = txn_id {
            return self
                .encode_in_transaction(caller, txn_id, prepared, ctx, writer, clock)
                .await
                .map(|response| (response, None, None));
        }
        let deadline = self.processing_flow().deadline();
        self.await_processing_lag(key, deadline).await?;
        let write = EncodeWrite::Native {
            caller,
            prepared: Box::new(prepared),
            writer,
            predecessor,
        };
        let answer = self
            .submit(key, write, JobClass::Foreground, Some(deadline))
            .await?;
        let mut response = answer.timed(clock)?.response();
        response.0.processing_lag = self.processing_flow().lag(key);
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
        let wait_for_write = !response.pending_stages.is_empty();
        let mut delay = Duration::from_millis(20);
        let (receipt, settlement) = loop {
            let published = self
                .published(key, JobClass::Foreground, Some(deadline))
                .await?;
            if published.identity() != identity {
                return Err(OpError::Unauthorized(
                    "ENCODE generation changed during derivation".into(),
                ));
            }
            let read = published.read()?;
            let span = tracing::Span::current();
            let (receipt, settlement) = brain_blocking::spawn(move || {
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
                                // A content hit waits on the write that admitted the
                                // matched memory, not on a write of its own.
                                let write = if wait_for_write {
                                    WriteKey::for_memory(txn, source).map_err(unavailable)?
                                } else {
                                    None
                                };
                                let settlement = match write {
                                    Some(write) => {
                                        read_write_settlement(txn, write).map_err(unavailable)?
                                    }
                                    None => WriteSettlement::Complete,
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
                                        let text = row.derivation_text(Some(read.keys()), &text).map_err(unavailable)?;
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
                StageKind::Embedding => ("embedding", super::Stage::Embedding),
            };
            let status = match &settlement {
                WriteSettlement::Complete => EncodeTraceStageStatus::Ok,
                WriteSettlement::Failed(failure) if failure.stage() == stage.reported() => {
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
        let (replay, has_active_schema) = brain_blocking::spawn(move || {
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
                            .map(|overlay| overlay.is_some_and(|schema| !schema.decls().is_empty()))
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

        let vector = prepared.embed(ctx.write_embed_hedge()).await;
        clock.mark(ReceiptStage::Embed);
        let vector = vector?;
        let authority_for_admission = authority.clone();
        let store = Arc::clone(&ctx.txn_store);
        let session_id = prepared.session_id().raw();
        let embedding_model_fp = prepared.embedding_model_fp();
        let memory_id = brain_blocking::spawn(move || {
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
        self.persist_encode_until(caller, intent, None).await
    }

    /// As [`Self::persist_encode`], for a caller whose deadline is
    /// `deadline`: the write waits for the shard's write budget and in its
    /// lane at most until then. `None` is the service deadline.
    #[cfg(test)]
    pub async fn persist_encode_until(
        self: Arc<Self>,
        caller: RequestCaller,
        intent: SpaceEncodeIntent,
        deadline: Option<Instant>,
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
                predecessor: None,
                pipelined: false,
            },
            JobClass::Foreground,
            deadline,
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
                predecessor: None,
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
        let published = self.published(key, JobClass::Foreground, None).await?;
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
            Self::Native {
                prepared,
                predecessor: None,
                ..
            } => Some(TurnFacts::insert(
                prepared.request_id(),
                Some(prepared.fingerprint_preimage()),
            )),
            Self::Native { .. } => None,
            #[cfg(test)]
            Self::Intent {
                intent,
                pipelined,
                predecessor,
                ..
            } => (*pipelined && predecessor.is_none()).then(|| {
                TurnFacts::insert(
                    intent.request_key().request_id(),
                    Some(*intent.request_hash()),
                )
            }),
        }
    }

    /// Bytes the ENCODE keeps in memory until it is answered: one WAL
    /// record's budget for its text and metadata.
    pub fn admission_bytes(&self) -> u64 {
        u64::try_from(brain_core::bounds::WAL_RECORD_BUDGET_BYTES).unwrap_or(u64::MAX)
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
                writer,
                predecessor,
            } => {
                let schema = match probe(ctx, &caller, &EncodeFacts::of(&prepared, predecessor))? {
                    Probe::Replay(replay) => {
                        return Ok(Stage::Answer(Ok(AppliedEncode::Replayed(replay))));
                    }
                    Probe::ContentHit(hit) => {
                        return Ok(Stage::Answer(Ok(AppliedEncode::Existing(hit))));
                    }
                    Probe::Insert(schema) => schema,
                };
                // A prior receipt or content binding answers under any model; a
                // new memory is refused when its selected model is not the
                // shard's active one.
                if writer
                    .embedding_model_fp_active()
                    .is_some_and(|active| active != prepared.embedding_model_fp())
                {
                    return Err(OpError::InvalidRequest(
                        "selected ENCODE embedding model does not match the shard's active model"
                            .into(),
                    )
                    .into());
                }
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
                let digest = operation_digest(*prepared.request_digest(), predecessor);
                let write = prepared
                    .into_write(memory_id, ingested_at)?
                    .with_request_hash(digest);
                let intent = direct_encode_intent(
                    &caller,
                    identity,
                    ctx.stores().catalog(),
                    request_id,
                    write,
                )
                .map_err(unavailable)?;
                stage_intent(ctx, &intent, subject, schema, predecessor)
            }
            #[cfg(test)]
            Self::Intent {
                intent,
                subject,
                predecessor,
                ..
            } => {
                let request = intent.request_key();
                require_generation(ctx, request.identity())?;
                if let Some(replay) =
                    repeated_encode(ctx.records(), request.request_id(), intent.request_hash())?
                {
                    return Ok(Stage::Answer(Ok(AppliedEncode::Replayed(replay))));
                }
                if let Some(predecessor) = predecessor {
                    require_current_predecessor(ctx, predecessor, subject)?;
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
                stage_intent(ctx, &intent, subject, schema, predecessor)
            }
        }
    }
}

#[cfg(test)]
impl ContentHitWrite {
    /// A content-hit query runs alone.
    pub fn turn_facts(&self) -> Option<TurnFacts> {
        None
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
            Self::Query(query) => {
                require_generation(ctx, query.identity)?;
                match repeated_encode(ctx.records(), query.request_id, &query.request_digest)? {
                    Some(replay) => Some(*replay.receipt()),
                    None => bind_content(ctx, &query)?.map(|hit| *hit.receipt()),
                }
            }
        };
        Ok(Stage::Answer(Ok(receipt)))
    }
}

impl PendingEncode {
    pub fn predecessor(&self) -> Option<MemoryId> {
        match &self.payload {
            EncodeCommit::Standalone(_) => None,
            EncodeCommit::Replacement { predecessor, .. } => Some(*predecessor),
        }
    }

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
            mut event,
        } = self;
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space ENCODE", request_id, error),
        };
        let applied = match payload {
            EncodeCommit::Standalone(payload) => ctx
                .records()
                .commit_stamped_encode(ctx.placement(), lsn, &payload, &keys, schema.generation)
                .map_err(unavailable),
            EncodeCommit::Replacement { payload, .. } => ctx
                .records()
                .commit_transaction(ctx.placement(), lsn, &payload, Some(&keys))
                .map_err(unavailable)
                .and_then(|mut receipts| {
                    receipts
                        .pop()
                        .filter(|receipt| {
                            receipts.is_empty()
                                && receipt.request_id() == request_id
                                && receipt.memory_id() == event.memory_id
                        })
                        .ok_or_else(|| {
                            OpError::Internal(
                                "replacement commit omitted its encode receipt".into(),
                            )
                        })
                }),
        };
        match applied {
            Ok(receipt) => {
                event.lsn = receipt.lsn().raw();
                ctx.measure_backlog();
                (
                    Effect::Applied {
                        lsn: receipt.lsn(),
                        lexical,
                    },
                    Ok(AppliedEncode::Inserted {
                        receipt,
                        schema_version: schema.revision,
                        encoded_event: Some(event),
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
        let standalone = run
            .iter()
            .all(|(pending, _)| matches!(pending.payload, EncodeCommit::Standalone(_)));
        if run.len() == 1 || !standalone {
            return Self::finish_each(ctx, run);
        }
        let committed = {
            let stamped: Vec<_> = run
                .iter()
                .filter_map(|(pending, lsn)| match &pending.payload {
                    EncodeCommit::Standalone(payload) => Some(StampedEncode {
                        lsn: *lsn,
                        payload,
                        keys: &pending.keys,
                        generation: pending.schema.generation,
                    }),
                    EncodeCommit::Replacement { .. } => None,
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
                        let mut event = pending.event;
                        event.lsn = receipt.lsn().raw();
                        (
                            Effect::Applied {
                                lsn: receipt.lsn(),
                                lexical: pending.lexical,
                            },
                            Ok(AppliedEncode::Inserted {
                                receipt,
                                schema_version: pending.schema.revision,
                                encoded_event: Some(event),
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
                Self::finish_each(ctx, run)
            }
        }
    }

    /// Apply each synced ENCODE alone, in LSN order. The writes behind one
    /// that faults the space are answered faulted unapplied.
    fn finish_each(
        ctx: &LaneCtx<'_>,
        run: Vec<(Self, Lsn)>,
    ) -> Vec<(Effect, Result<AppliedEncode, OpError>)> {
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
    if let Some(replay) = repeated_encode(ctx.records(), facts.request_id, &facts.request_digest)? {
        return Ok(Probe::Replay(replay));
    }
    if let Some(predecessor) = facts.predecessor {
        require_current_predecessor(ctx, predecessor, facts.subject.map(MemorySubject::subject))?;
    }
    let schema = encode_schema(ctx.reader())?;
    if let Some(query) = facts.query {
        if let Some(hit) = bind_content(ctx, &query.with_schema(schema.has_user_declarations))? {
            return Ok(Probe::ContentHit(hit));
        }
    }
    Ok(Probe::Insert(schema))
}

fn operation_digest(encode_digest: [u8; 32], predecessor: Option<MemoryId>) -> [u8; 32] {
    let Some(predecessor) = predecessor else {
        return encode_digest;
    };
    let mut hash = blake3::Hasher::new();
    hash.update(b"brain.memory.supersede.operation\0");
    hash.update(&predecessor.to_be_bytes());
    hash.update(&encode_digest);
    *hash.finalize().as_bytes()
}

fn require_current_predecessor(
    ctx: &LaneCtx<'_>,
    id: MemoryId,
    subject: Option<SubjectId>,
) -> Result<(), OpError> {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    let row = ctx
        .records()
        .with_scoped_snapshot(unavailable, |txn, scope| {
            let table = match txn.open_table(MEMORIES_TABLE) {
                Ok(table) => table,
                Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
                Err(error) => return Err(unavailable(error)),
            };
            let row = table
                .get(id.to_be_bytes())
                .map_err(unavailable)?
                .map(|row| row.value());
            Ok(row.filter(|row| {
                row.memory_id() == id
                    && row.namespace_id == scope.namespace_id
                    && row.space_id_bytes == scope.space_id_bytes
                    && row.subject() == subject
            }))
        })?
        .ok_or_else(|| OpError::NotFound {
            what: "memory",
            detail: "memory not found".into(),
        })?;
    if row.is_tombstoned() || row.is_hard_forgotten() {
        return Err(OpError::MemoryLifecycle(MemoryLifecycleReason::Forgotten));
    }
    if row.superseded_by().is_some() {
        return Err(OpError::MemoryLifecycle(
            MemoryLifecycleReason::AlreadySuperseded,
        ));
    }
    Ok(())
}

fn require_generation(ctx: &LaneCtx<'_>, identity: SpaceIdentity) -> Result<(), OpError> {
    if ctx.identity() != identity {
        return Err(OpError::Unauthorized(
            "ENCODE requires the prepared space generation".into(),
        ));
    }
    Ok(())
}

/// Bind the request to a memory of the same content, with that memory's
/// stages still outstanding. A receipt the generation fails to commit faults
/// the space.
fn bind_content(
    ctx: &LaneCtx<'_>,
    query: &ContentHitQuery,
) -> Result<Option<SpaceEncodeReplay>, StageError> {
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
        Ok(hit) => Ok(hit),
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

fn direct_encode_intent(
    caller: &RequestCaller,
    identity: SpaceIdentity,
    catalog: &NamespaceCatalog,
    request_id: RequestId,
    write: Write,
) -> Result<SpaceEncodeIntent, SpaceEncodeIntentError> {
    let intent = SpaceEncodeIntent::new(identity, catalog, request_id, write)?;
    Ok(match caller.key_id() {
        Some(key_id) => intent.with_source(EncodeSource::new(
            caller.client_request_id().cloned(),
            key_id,
        )),
        None => intent,
    })
}

/// Admit the request's payload key, mark the space for derivation and yield
/// the ENCODE's WAL record. A custody publication whose outcome is unknown
/// faults the space.
fn stage_intent(
    ctx: &mut LaneCtx<'_>,
    intent: &SpaceEncodeIntent,
    subject: Option<SubjectId>,
    schema: EncodeSchema,
    predecessor: Option<MemoryId>,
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
    let embeds_later = matches!(
        intent.write().phases.as_slice(),
        [Phase::UpsertMemory { vector: None, .. }]
    );
    let effects = if embeds_later {
        SpaceEncodeEffects::embedded_later(schema.has_user_declarations)
    } else {
        SpaceEncodeEffects::derivations(schema.has_user_declarations)
    };
    let payload = space_encode_to_wal_payload(intent, &keys)
        .map_err(unavailable)?
        .with_effects(effects);
    let event = encoded_event(intent.write())?;
    let mut lexical = LexicalChange::of_write(intent.write());
    let (record, payload) = match predecessor {
        Some(predecessor) => {
            let payload = replacement_transaction(payload, predecessor)?;
            lexical.push(LexicalChange::MemoryForgotten {
                id: predecessor,
                space: identity.space(),
                hard: false,
            });
            (
                payload.wal_record(),
                EncodeCommit::Replacement {
                    predecessor,
                    payload,
                },
            )
        }
        None => (
            payload.wal_record(),
            EncodeCommit::Standalone(Box::new(payload)),
        ),
    };
    ctx.mark_derivation()?;
    if embeds_later {
        ctx.mark_memory_vectors()?;
    } else {
        ctx.mark_links()?;
    }
    Ok(Stage::Append {
        record,
        pending: PendingEncode {
            keys,
            payload,
            request_id: request.request_id(),
            lexical,
            schema,
            event,
        },
    })
}

fn encoded_event(write: &Write) -> Result<Box<brain_ops::EventEnvelope>, OpError> {
    let [Phase::UpsertMemory {
        id,
        text,
        vector,
        kind,
        salience,
        session_id,
        ingested_at,
        ..
    }] = write.phases.as_slice()
    else {
        return Err(OpError::Internal("an ENCODE writes one memory".into()));
    };
    Ok(Box::new(brain_ops::EventEnvelope {
        lsn: 0,
        event_type: brain_protocol::shared::enums::EventType::Encoded,
        memory_id: *id,
        session_id: *session_id,
        kind: *kind,
        salience: salience.raw(),
        timestamp_unix_nanos: *ingested_at,
        text: Some(text.clone()),
        graph_payload: None,
        edge_payload: None,
        space_id: write.space_id,
        vector: vector.as_ref().map(|vector| Arc::from(vector.clone())),
    }))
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
) -> Result<Option<SpaceEncodeReplay>, OpError> {
    let replay = operation.encode_replay(request_id).map_err(unavailable)?;
    if replay
        .as_ref()
        .is_some_and(|replay| replay.receipt().request_digest() != digest)
    {
        return Err(OpError::Conflict(
            "ENCODE request_id was used with different inputs".into(),
        ));
    }
    Ok(replay)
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

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, Salience, SessionId, SpaceId};
    use brain_metadata::api_keys::KeyId;
    use brain_ops::write::WriteId;
    use brain_protocol::ops::memory::ClientRequestId;
    use brain_protocol::shared::enums::EventType;

    #[test]
    fn memories_inserted_encodes_publish_encoded_and_supersede_owner() {
        use crate::shard::WalReplyDisposition;
        use brain_metadata::MetadataDb;
        use brain_ops::writer::{channel_wal_sink, WalAppendMessage};
        use brain_ops::RedbCommittedWatermark;
        use brain_planner::executor::context::NamespaceStores;
        use brain_storage::wal::payload::SpaceTransactionPayload;
        use brain_storage::ShardPaths;

        fn deliver(message: WalAppendMessage, owner: &SpaceOperations, lsn: Lsn) {
            WalReplyDisposition::for_records(&message.records).complete(
                &owner.watermark,
                message.reply,
                Ok(vec![brain_storage::wal::DurableLsn::fixture(lsn)]),
            );
        }

        let (root, keys, caller) = super::super::published_encode_fixture();
        glommio::LocalExecutorBuilder::default()
            .spawn(move || async move {
                glommio::timer::timeout(std::time::Duration::from_secs(10), async move {
                    let shard = root.path().join("0");
                    let db =
                        Arc::new(MetadataDb::open(ShardPaths::at(&shard).metadata_db()).unwrap());
                    let stores = NamespaceStores::try_new(db, &shard).unwrap();
                    let (wal, drain) = channel_wal_sink();
                    let events = Arc::new(brain_ops::EventBus::default());
                    let mut observer = events.receiver();
                    let owner = Arc::new(
                        SpaceOperations::new(
                            stores,
                            Some(keys),
                            wal,
                            RedbCommittedWatermark::new(),
                        )
                        .unwrap()
                        .with_events(events),
                    );
                    let key = owner.slot_key(&caller).await.unwrap();
                    let identity = owner
                        .published(key, JobClass::Foreground, None)
                        .await
                        .unwrap()
                        .identity();
                    let namespace = key.namespace();
                    let memory = |slot| MemoryId::pack(namespace.raw(), slot, 1);
                    let make = |slot, request: u8, inputs: u8, predecessor| {
                        let request_id = RequestId::from([request; 16]);
                        let write = Write::single(
                            WriteId::from_request(request_id, identity.space()),
                            identity.space(),
                            Phase::UpsertMemory {
                                source_context: None,
                                id: memory(slot),
                                text: "identical replacement text".into(),
                                vector: Some(Box::new([0.25; brain_core::VECTOR_DIM])),
                                kind: MemoryKind::Episodic,
                                salience: Salience::default(),
                                session_id: SessionId::NONE,
                                subject: None,
                                tier: caller.trust_tier(),
                                ingested_at: 100,
                                arena_slot: slot,
                                embedding_model_fp: [1; 16],
                                content_hash: None,
                                deduplicate: false,
                            },
                        )
                        .with_namespace(namespace)
                        .with_request_hash(operation_digest([inputs; 32], predecessor));
                        let intent = direct_encode_intent(
                            &caller,
                            identity,
                            owner.stores.catalog(),
                            request_id,
                            write,
                        )
                        .unwrap();
                        EncodeWrite::Intent {
                            intent,
                            subject: None,
                            predecessor,
                            pipelined: false,
                        }
                    };
                    let submit = |job| {
                        let owner = owner.clone();
                        glommio::spawn_local(async move {
                            owner
                                .submit(key, job, JobClass::Foreground, None)
                                .await
                                .and_then(EncodeAnswer::into_receipt)
                        })
                    };

                    // Every inserted memory publishes its `Encoded` event at
                    // the LSN it committed at, not only a replacement.
                    for slot in 1..=10 {
                        let seed = submit(make(slot, slot as u8, 1, None));
                        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(slot));
                        assert_eq!(seed.await.unwrap().memory_id(), memory(slot));
                        let event = observer.try_recv().unwrap();
                        assert_eq!(event.event_type, EventType::Encoded);
                        assert_eq!(event.memory_id, memory(slot));
                        assert_eq!(event.lsn, slot);
                        assert_eq!(event.space_id, identity.space());
                    }

                    let predecessor = Some(memory(1));
                    let winner = submit(make(11, 11, 2, predecessor));
                    let append = drain.recv_async().await.unwrap();
                    let [record] = append.records.as_slice() else {
                        panic!("replacement must append one record");
                    };
                    let transaction = SpaceTransactionPayload::decode(&record.payload).unwrap();
                    assert_eq!(transaction.members()[0].expected_predecessor(), predecessor);
                    let rival = submit(make(12, 12, 2, predecessor));
                    let replay = submit(make(13, 11, 2, predecessor));
                    assert!(observer.try_recv().is_err());

                    deliver(append, &owner, Lsn(11));
                    let receipt = winner.await.unwrap();
                    assert_eq!(receipt.memory_id(), memory(11));
                    assert_eq!(receipt.lsn(), Lsn(11));
                    assert_eq!(replay.await.unwrap(), receipt);
                    assert!(matches!(
                        rival.await,
                        Err(OpError::MemoryLifecycle(
                            MemoryLifecycleReason::AlreadySuperseded
                        ))
                    ));
                    let event = observer.try_recv().unwrap();
                    assert_eq!(event.event_type, EventType::Encoded);
                    assert_eq!(event.memory_id, receipt.memory_id());
                    assert_eq!(event.lsn, receipt.lsn().raw());
                    assert!(observer.try_recv().is_err());
                    assert!(matches!(
                        submit(make(13, 11, 3, predecessor)).await,
                        Err(OpError::Conflict(_))
                    ));
                    assert!(matches!(
                        submit(make(13, 11, 2, Some(memory(2)))).await,
                        Err(OpError::Conflict(_))
                    ));

                    let faulted = submit(make(14, 14, 2, Some(memory(2))));
                    let append = drain.recv_async().await.unwrap();
                    drop(append.reply);
                    assert!(matches!(faulted.await, Err(OpError::PermanentFault(_))));
                    assert_eq!(owner.watermark.load(), 11);
                    assert!(observer.try_recv().is_err());
                    assert!(matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)));
                    owner.close().await;
                    Ok(())
                })
                .await
                .expect("replacement lane timed out");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn memories_source_context_reaches_intent() {
        let root = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(17);
        let catalog =
            NamespaceCatalog::reconcile(root.path(), &[(0, "brain".into()), (17, "acme".into())])
                .unwrap();
        let space = SpaceId::from([1; 16]);
        let identity = SpaceIdentity::new(
            catalog.lookup(namespace).unwrap().uuid(),
            space,
            uuid::Uuid::from_bytes([2; 16]),
        )
        .unwrap();
        let request_id = RequestId::from([3; 16]);
        let write = Write::single(
            WriteId::from_request(request_id, space),
            space,
            Phase::UpsertMemory {
                source_context: None,
                id: MemoryId::pack(17, 1, 1),
                text: "quarterly garden plans".into(),
                vector: Some(Box::new([0.25; brain_core::VECTOR_DIM])),
                kind: MemoryKind::Episodic,
                salience: Salience::default(),
                session_id: SessionId::NONE,
                subject: None,
                tier: TrustTier::Observed,
                ingested_at: 100,
                arena_slot: 1,
                embedding_model_fp: [1; 16],
                content_hash: None,
                deduplicate: false,
            },
        )
        .with_namespace(namespace)
        .with_request_hash([4; 32]);

        let key_id = KeyId::derive(&[5; 32]);
        let caller = RequestCaller::for_tests().with_key_id(key_id);
        let client_request_id =
            ClientRequestId::try_from(String::from("caller-request-42")).unwrap();
        for expected in [Some(client_request_id), None] {
            let caller = caller.clone().with_client_request_id(expected.clone());
            let intent =
                direct_encode_intent(&caller, identity, &catalog, request_id, write.clone())
                    .unwrap();
            let source = intent.source().expect("authenticated encode source");
            assert_eq!(source.client_request_id(), expected.as_ref());
            assert_eq!(source.key_id(), key_id);
        }

        let intent = SpaceEncodeIntent::new(identity, &catalog, request_id, write).unwrap();
        assert!(intent.source().is_none());
    }
}
