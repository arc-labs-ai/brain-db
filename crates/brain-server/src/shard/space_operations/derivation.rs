//! Claims, graph writes and derivation as writes of a space, and the spaces
//! awaiting derivation.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use brain_core::commit_counts::{self, HeldBack};
use brain_core::conflict_key::ConflictKeys;
use brain_core::derivation_order::{DerivationStamp, OriginKey};
use brain_core::derivation_timing::{add_commit_stage, commit_stage, CommitStage, CommitTimings};

use brain_core::nodes::assertion_derivation::{
    ComposedAssertions, DerivationAttemptContext, DerivationGeneration, DerivationKey,
    DerivationReceipt, DetectedSpans,
};
use brain_core::nodes::{PrecedingTurn, PrecedingTurns};
use brain_core::{
    EntityId, EntityTypeId, ExtractorId, MemoryId, MemoryKind, NamespaceId, RelationId, RequestId,
    SessionId, SpaceId, StatementId, StatementKind, SubjectId,
};
use brain_metadata::extraction::queue::detection_catch_up_pending;
use brain_metadata::schema::declared::ActiveVocabulary;
use brain_metadata::space_schema::{SchemaRebuildState, SchemaScan};
use brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use brain_metadata::tables::memory::{session_predecessors, MEMORIES_TABLE};
use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
use brain_metadata::{
    extraction_queue_drain, extraction_queue_len, preview_schema_page,
    read_space_derivation_receipt, AdmissionInput, DerivationOrigin, DerivationSettlement,
    DerivationUsage, DerivedEntity, DerivedGraph, DerivedNode, DerivedRelation, EntityKeys,
    ExtractionQueueError, MemberCommit, MetadataDb, QualifiedName, SpaceAssertionTable,
    SpaceDerivation, SpaceDerivationApplied, SpaceDerivationError, SpaceDerivationOutcome,
    SpaceWork, StatementEmbedCandidate, StatementWriteTransaction, TextReader,
    MAX_DERIVATIONS_PER_RECORD,
};
use brain_metadata::{GenerationRootKeys, HypeQuestion, HypeVector, SpaceClaim as GenerationClaim};
use brain_ops::handlers::statement::validate_statement_create_request;
use brain_ops::index::text_indexer::{
    statement::{canonical_fact_document, space_derived_document},
    LexicalChange,
};
use brain_ops::writer::WalSinkError;
use brain_ops::{ExactSpaceRefusal, OpError, RequestCaller};
use brain_planner::executor::{
    quantize, reduce, QuantizedVector, ResidentSpaceRecordsError, ResidentSpaceUse,
    StatementVectorWidth,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EvidenceRefWire, StatementCreateRequest, StatementCreateResponse, StatementObjectWire,
    StatementValueWire,
};
use brain_storage::wal::{
    payload::{
        ClaimWriter, SpaceClaim as WalClaim, SpaceClaimPayload, SpaceClaimPayloadError,
        SpaceDerivationEntry, SpaceDerivationOrigin, SpaceDerivationPayload,
        SpaceDerivationPayloadError, MAX_DERIVATION_RECORD_BYTES,
    },
    Lsn, WalRecord,
};
use brain_storage::SpaceIdentity;
use brain_workers::workers::{
    CommitGate, CommitRefusal, DerivationMemberOutcome, SpaceDerivationCommitted,
    SpaceDerivationInput, SpaceDerivationMember, SpaceDerivationPortError, SpaceDerivationStages,
    SpaceDerivationTarget,
};

use redb::ReadableTable;

use super::admin::SchemaPageWrite;
use super::commit_clock::CommitClock;
use super::custody::CustodyError;
use super::errors::{
    claim_error, custody_refusal, derivation_error, invalid_field, invalid_graph, member_refusal,
    port_error, port_unavailable, unavailable, use_refusal, MemberRefusal,
};
use super::hype_entities::resolve_question_entities;
use super::registry::{AdmissionRefusal, JobClass, SlotKey, SlotRead};
use super::write_group::WriteGroup;
use super::writes::{
    apply_failed, unresolved, Effect, LaneCtx, LaneReply, SlotWrite, Stage, StageError, WriteFault,
};
use super::{now_unix_nanos, require_scope, LaneJob, SchemaAdmission, SpaceOperations};

/// A STATEMENT_CREATE as a claim of the caller's generation.
pub struct ClaimWrite {
    request_id: RequestId,
    request: StatementCreateRequest,
    writer: ClaimWriter,
}

/// A checked claim waiting for its WAL record's disposition, and the answer
/// it gives once applied.
pub struct PendingClaim {
    claim: GenerationClaim,
    request_id: RequestId,
    response: StatementCreateResponse,
}

/// An ENTITY_CREATE or RELATION_CREATE as a request-origin derivation of the
/// caller's generation. A recorded request is answered without a record.
pub struct GraphWrite {
    request: GraphRequest,
    origin: DerivationOrigin,
    subject: Option<SubjectId>,
}

/// A graph write's one-member record waiting for its disposition.
pub struct PendingGraph {
    record: PendingRecord,
    answer: GraphAnswer,
}

/// An extractor batch: 1..=[`MAX_DERIVATIONS_PER_RECORD`] memories of one
/// generation, committed as one WAL record, and when it was submitted.
pub struct DerivationBatch {
    members: BatchMembers,
    gate: CommitGate,
    submitted: Instant,
}

enum BatchMembers {
    /// Extracted members, each with the questions it answers (HyPE).
    Extracted {
        members: Vec<SpaceDerivationMember>,
        questions: Vec<Vec<HypeQuestion>>,
    },
    Stale(Vec<MemoryId>),
}

impl DerivationBatch {
    fn submitted(members: BatchMembers, gate: CommitGate) -> Self {
        Self {
            members,
            gate,
            submitted: Instant::now(),
        }
    }
}

/// The derivation batch a refused lane job carried.
fn refused_batch(job: LaneJob) -> Option<DerivationBatch> {
    let LaneJob::Write(group) = job else {
        return None;
    };
    let mut writes = group.into_writes();
    match (writes.pop(), writes.is_empty()) {
        (Some(SlotWrite::Derivations(batch, _)), true) => Some(batch),
        _ => None,
    }
}

/// Each member's answered questions, with a vector quantized at the statement
/// vector width when the member carries embeddings and statement vectors are
/// deployed. Each vector carries the member's contrast questions quantized
/// alike.
fn hype_questions(
    members: &[SpaceDerivationMember],
    width: Option<StatementVectorWidth>,
) -> Vec<Vec<HypeQuestion>> {
    members
        .iter()
        .map(|member| {
            let embeddings = member.question_embeddings();
            let contrast: Vec<QuantizedVector> = embeddings
                .zip(width)
                .map(|(embeddings, width)| {
                    embeddings
                        .contrast()
                        .iter()
                        .filter_map(|vector| reduce(vector, width))
                        .map(|reduced| quantize(&reduced))
                        .collect()
                })
                .unwrap_or_default();
            member
                .questions()
                .iter()
                .enumerate()
                .map(|(index, question)| {
                    let vector = embeddings.zip(width).and_then(|(embeddings, width)| {
                        let reduced = reduce(embeddings.vectors().get(index)?, width)?;
                        let quantized = quantize(&reduced);
                        HypeVector::new(
                            embeddings.model(),
                            quantized.values().to_vec(),
                            quantized.scale(),
                            contrast
                                .iter()
                                .map(|other| (other.values().to_vec(), other.scale()))
                                .collect(),
                        )
                        .ok()
                    });
                    HypeQuestion::new(question, vector)
                })
                .collect()
        })
        .collect()
}

/// A batch's answer: an outcome per member of the answered prefix, or the
/// extractor's refusal of the whole batch.
pub type BatchAnswer = Result<Vec<DerivationMemberOutcome>, SpaceDerivationPortError>;

/// A batch's record waiting for its disposition, with an answer per member
/// of the answered prefix.
pub struct PendingDerivations {
    record: PendingRecord,
    answers: Vec<MemberAnswer>,
    /// The members held back, in input order, handed back with their answers.
    held: Vec<SpaceDerivationMember>,
    clock: CommitClock,
}

/// A staged batch's record and answers, before its staging is timed.
struct StagedDerivations {
    record: PendingRecord,
    answers: Vec<MemberAnswer>,
    held: Vec<SpaceDerivationMember>,
}

/// Clears the space's hint only when the owner sees no work of that kind.
pub struct HintClear {
    kind: SpaceWork,
}

impl HintClear {
    pub fn of(kind: SpaceWork) -> Self {
        Self { kind }
    }
}

enum DerivationQueueRead {
    Inputs(Vec<SpaceDerivationInput>),
    Scan(SlotRead),
}

/// The members of one staged derivation record, in record order.
struct PendingRecord {
    members: Vec<SpaceDerivation>,
}

/// How one batch member is answered once its record is applied.
enum MemberAnswer {
    /// The member is in the record; it answers with its applied rows, in record order.
    Recorded,
    Stale,
    Refused(String),
    /// The member is prepared but waits for a later record.
    HeldBack(HeldBack, ConflictKeys),
}

/// Why a derivation record could not be built: it exceeds the record limit,
/// or staging refused it.
enum RecordError {
    TooLarge(usize),
    Stage(StageError),
}

impl From<OpError> for RecordError {
    fn from(error: OpError) -> Self {
        Self::Stage(error.into())
    }
}

/// Which id a committed graph write answers with.
#[derive(Clone, Copy)]
enum GraphAnswer {
    Entity,
    Relation,
}

impl SpaceOperations {
    /// Serve a STATEMENT_CREATE as a claim of the caller's generation. The WAL record is durable
    /// before the response, and a failed apply faults the space until replay reconciles it.
    /// A claim is read only through its declared cell, so it has no keyword-index document.
    /// The caller is the authenticated identity, the `act_as` target when the request names one,
    /// so the claim lands only in that identity's own space.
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
        validate_statement_create_request(&request)?;
        let writer = caller.claim_writer()?;
        let request_id = caller.operation_key()?.into();
        let key = self.slot_key(&caller).await?;
        self.submit(
            key,
            ClaimWrite {
                request_id,
                request,
                writer,
            },
            JobClass::Foreground,
            None,
        )
        .await
    }

    /// Serve an ENTITY_CREATE or RELATION_CREATE as a request-origin derivation of the caller's
    /// generation. The WAL record is durable before the response; a repeated request id with the
    /// same inputs answers the recorded write, and with other inputs is a conflict. An entity
    /// created with no end user is the tenant's own name, sealed under the space payload key.
    pub async fn write_graph(
        self: Arc<Self>,
        caller: RequestCaller,
        body: brain_protocol::envelope::request::RequestBody,
    ) -> Result<ResponseBody, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "GRAPH_WRITE")?;
        require_scope(&caller)?;
        let request = GraphRequest::prepare(body)?;
        let origin = DerivationOrigin::Request {
            request_id: caller.operation_key()?.into(),
            request_digest: request.digest(&caller),
        };
        let write = GraphWrite {
            request,
            origin,
            subject: caller.mention_subject(),
        };
        let key = self.slot_key(&caller).await?;
        self.submit(key, write, JobClass::Foreground, None).await
    }

    /// List up to `limit` cached hints, resident spaces first, plus one distinct durable hint.
    pub async fn derivation_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
        cursor: &mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        if !self.hints.list(SpaceWork::Derivation).loaded() {
            let operations = Arc::clone(&self);
            let span = tracing::Span::current();
            brain_blocking::spawn(move || {
                span.in_scope(|| {
                    operations
                        .hints
                        .load(&operations.stores, SpaceWork::Derivation)
                })
            })
            .await
            .map_err(port_error)?;
        }
        let marked = self.hints.list(SpaceWork::Derivation);
        let (resident, cold): (Vec<_>, Vec<_>) = marked
            .spaces()
            .iter()
            .copied()
            .partition(|&key| self.registry.resident(key).is_some());

        let mut next = *cursor;
        let span = tracing::Span::current();
        let (next, result) = brain_blocking::spawn(move || {
            let result = span.in_scope(|| self.derivation_hint_page(&mut next));
            (next, result)
        })
        .await;
        *cursor = next;
        let mut listed: Vec<_> = resident.into_iter().chain(cold).take(limit.get()).collect();
        if let Some(key) = result?.filter(|key| !listed.contains(key)) {
            listed.push(key);
        }
        Ok(listed
            .into_iter()
            .map(|key| SpaceDerivationTarget::new(key.namespace(), key.space()))
            .collect())
    }

    fn derivation_hint_page(
        &self,
        cursor: &mut Option<(NamespaceId, Option<SpaceId>)>,
    ) -> Result<Option<SlotKey>, SpaceDerivationPortError> {
        use std::ops::Bound::{Excluded, Unbounded};

        let catalog = self.stores.catalog();
        let namespaces = catalog.snapshot();
        let selected = match *cursor {
            Some((namespace, Some(after))) if namespaces.contains_key(&namespace) => {
                Some((namespace, Some(after)))
            }
            previous => {
                let lower = previous.map_or(NamespaceId::SYSTEM, |(namespace, _)| namespace);
                namespaces
                    .range((Excluded(lower), Unbounded))
                    .next()
                    .map(|(&namespace, _)| (namespace, None))
            }
        };
        let Some((namespace, after)) = selected else {
            *cursor = None;
            return Ok(None);
        };

        *cursor = Some((namespace, None));
        if !catalog
            .lookup(namespace)
            .is_some_and(|paths| paths.metadata_db().is_file())
        {
            return Ok(None);
        }
        let control = self.stores.get(namespace).map_err(port_unavailable)?;
        let txn = control.read_txn().map_err(port_unavailable)?;
        let row = brain_metadata::work_pending_list(&txn, None, after, 1)
            .map_err(port_unavailable)?
            .pop();
        let Some((space, hint)) = row else {
            return Ok(None);
        };
        *cursor = Some((namespace, Some(space)));
        if !hint.is_pending(SpaceWork::Derivation) {
            return Ok(None);
        }
        SlotKey::new(namespace, space).map(Some).map_err(port_error)
    }

    /// Load at most `limit` queued memories and admit at most one rebuild page.
    /// The hint clears once extraction, rebuild and question publication work
    /// are drained.
    pub async fn derivation_inputs(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationInput>, SpaceDerivationPortError> {
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let deadline = self.wait_until(None);
        let mut page_admission = self.schema_admission.as_ref();
        loop {
            let read = match self
                .registry
                .acquire_read(key, JobClass::Background, deadline, None)
                .await
            {
                Ok((_published, read)) => read,
                Err(error) => return Err(self.port_refusal(target, error).await),
            };
            let can_scan = page_admission.is_some();
            let operations = Arc::clone(&self);
            let span = tracing::Span::current();
            let queue = brain_blocking::spawn(move || {
                span.in_scope(|| {
                    let records = read.records();
                    let queued = records
                        .derivation_queue(limit.get())
                        .map_err(port_unavailable)?;
                    if can_scan {
                        let page_first =
                            records.with_scoped_snapshot(port_unavailable, |txn, scope| {
                                schema_page_precedes(
                                    txn,
                                    scope,
                                    records.identity(),
                                    queued.first().map(|&(id, _)| id),
                                )
                                .map_err(port_unavailable)
                            })?;
                        if page_first {
                            return Ok(DerivationQueueRead::Scan(read));
                        }
                    }
                    operations
                        .load_inputs(&read, target, queued)
                        .map(DerivationQueueRead::Inputs)
                })
            })
            .await?;
            match queue {
                DerivationQueueRead::Inputs(inputs) if !inputs.is_empty() => return Ok(inputs),
                DerivationQueueRead::Inputs(_) => break,
                DerivationQueueRead::Scan(read) => {
                    let admission = page_admission.take().expect("a scan needs page admission");
                    if !self
                        .stage_schema_page(key, read, deadline, admission)
                        .await?
                    {
                        break;
                    }
                }
            }
        }
        match self
            .submit(
                key,
                HintClear::of(SpaceWork::Derivation),
                JobClass::Background,
                None,
            )
            .await
        {
            Ok(_) => Ok(Vec::new()),
            Err(error) => Err(self.port_refusal(target, error).await),
        }
    }

    async fn stage_schema_page(
        self: &Arc<Self>,
        key: SlotKey,
        read: SlotRead,
        deadline: Instant,
        admission: &SchemaAdmission,
    ) -> Result<bool, SpaceDerivationPortError> {
        let worker_admits = brain_core::bounds::active().inflight_memories;
        let (page, reservation) = admission
            .prepare(deadline, move |limits, _, _| {
                let records = read.records();
                records.with_scoped_snapshot(use_refusal, |txn, scope| {
                    // Fresh derivations have priority at page admission.
                    let head = match extraction_queue_drain(txn, 1) {
                        Ok(rows) => rows.first().map(|(memory, _)| *memory),
                        Err(ExtractionQueueError::Table(redb::TableError::TableDoesNotExist(
                            _,
                        ))) => None,
                        Err(error) => return Err(unavailable(error)),
                    };
                    if !schema_page_precedes(txn, scope, records.identity(), head)
                        .map_err(unavailable)?
                    {
                        return Ok(None);
                    }
                    let Some(limit) = limits.page_rows(
                        worker_admits,
                        limits.snapshot().max_preparation_bytes,
                        worker_admits,
                    ) else {
                        return Ok(None);
                    };
                    preview_schema_page(txn, scope, records.identity(), limit).map_err(unavailable)
                })
            })
            .await
            .map_err(port_error)?;
        let Some(page) = page else {
            return Ok(false);
        };
        let write = SchemaPageWrite::new(page, deadline, reservation);
        self.submit(key, write, JobClass::Background, Some(deadline))
            .await
            .map_err(port_error)?;
        Ok(true)
    }

    /// Read only the requested memories still queued in the target generation.
    pub async fn derivation_tracked_inputs(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> Result<Vec<SpaceDerivationInput>, SpaceDerivationPortError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let read = match self
            .registry
            .acquire_read(key, JobClass::Background, self.wait_until(None), None)
            .await
        {
            Ok((_published, read)) => read,
            Err(error) => return Err(self.port_refusal(target, error).await),
        };
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                let queued = read
                    .records()
                    .with_scoped_snapshot(port_unavailable, |txn, _| {
                        let table = match txn.open_table(EXTRACTION_QUEUE_TABLE) {
                            Ok(table) => table,
                            Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
                            Err(error) => return Err(port_unavailable(error)),
                        };
                        queued_retry_ids(ids, |id| {
                            table
                                .get(id.to_be_bytes())
                                .map(|row| row.map(|entry| entry.value()))
                                .map_err(port_unavailable)
                        })
                    })?;
                self.load_inputs(&read, target, queued)
            })
        })
        .await
    }

    /// Commit 1..=[`MAX_DERIVATIONS_PER_RECORD`] memories' derivations to the
    /// target's generation as one WAL record, answered in input order.
    ///
    /// The members are checked in order against the generation, each after
    /// the members before it; a refused member is answered `Refused` and left
    /// out of the record. The record is durable in the WAL before its rows,
    /// which commit together. A member that would carry the record past
    /// [`MAX_DERIVATION_RECORD_BYTES`] ends the answer: it and the members after
    /// it stay queued. A first member over that limit on its own is refused and
    /// ends the answer. A memory no longer active settles only its queue row.
    /// A refusal of the whole batch that comes before staging takes the
    /// members hands them back: a full lane, a batch that waited past its
    /// deadline, a closed space.
    pub async fn commit_derivations(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        members: Vec<SpaceDerivationMember>,
        gate: CommitGate,
    ) -> Result<Vec<DerivationMemberOutcome>, CommitRefusal> {
        let width = self
            .statement_vector_settings()
            .map(|settings| settings.width());
        let questions = hype_questions(&members, width);
        let batch = BatchMembers::Extracted { members, questions };
        self.commit_derivation_batch(target, DerivationBatch::submitted(batch, gate))
            .await
            .map_err(|(error, untaken)| {
                let untaken = match untaken.map(|batch| batch.members) {
                    Some(BatchMembers::Extracted { members, .. }) => members,
                    Some(BatchMembers::Stale(_)) | None => Vec::new(),
                };
                CommitRefusal::new(error, untaken)
            })
    }

    pub async fn commit_stale_derivations(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        ids: Vec<MemoryId>,
    ) -> Result<Vec<DerivationMemberOutcome>, SpaceDerivationPortError> {
        self.commit_derivation_batch(
            target,
            DerivationBatch::submitted(BatchMembers::Stale(ids), CommitGate::default()),
        )
        .await
        .map_err(|(error, _)| error)
    }

    /// Commit `batch` on the target's lane. A batch the registry refuses
    /// before any lane takes it comes back with the refusal.
    async fn commit_derivation_batch(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        batch: DerivationBatch,
    ) -> Result<
        Vec<DerivationMemberOutcome>,
        (SpaceDerivationPortError, Option<Box<DerivationBatch>>),
    > {
        let count = batch.len();
        if !(1..=MAX_DERIVATIONS_PER_RECORD).contains(&count) {
            let error = SpaceDerivationPortError::Refused(format!(
                "a derivation batch holds 1..={MAX_DERIVATIONS_PER_RECORD} memories, not {count}"
            ));
            return Err((error, Some(Box::new(batch))));
        }
        let key = match SlotKey::new(target.namespace(), target.space()) {
            Ok(key) => key,
            Err(error) => return Err((port_error(error), Some(Box::new(batch)))),
        };
        let (reply, answer) = LaneReply::channel();
        let job = LaneJob::Write(WriteGroup::of(SlotWrite::Derivations(batch, reply)));
        match self.enqueue(key, job, JobClass::Background, None).await {
            Ok(wait) => match wait.answer(answer).await {
                Ok(Ok(answer)) => answer.map_err(|error| (error, None)),
                Ok(Err(error)) => Err((self.port_refusal(target, error).await, None)),
                Err(_) => Err((
                    port_error(OpError::Internal("space write ended unanswered".into())),
                    None,
                )),
            },
            Err(refused) => {
                let (refusal, job) = refused.into_parts();
                let batch = refused_batch(job).map(Box::new);
                let error = match refusal {
                    AdmissionRefusal::Closing => SpaceDerivationPortError::OwnerClosing,
                    AdmissionRefusal::Refused(error) => self.port_refusal(target, error).await,
                };
                Err((error, batch))
            }
        }
    }

    /// How a worker hears a refused read or write of its space. A space that
    /// no longer exists loses its hints and derivation backlog.
    pub async fn port_refusal(
        self: &Arc<Self>,
        target: SpaceDerivationTarget,
        error: OpError,
    ) -> SpaceDerivationPortError {
        if !matches!(error, OpError::NotFound { what: "space", .. }) {
            return port_error(error);
        }
        let operations = Arc::clone(self);
        brain_blocking::spawn(move || operations.forget_target(target, &error)).await;
        SpaceDerivationPortError::SpaceGone
    }

    /// Materialize queued memories of the target's generation with its read keys.
    fn load_inputs(
        &self,
        read: &super::registry::SlotRead,
        target: SpaceDerivationTarget,
        queued: Vec<(MemoryId, u64)>,
    ) -> Result<Vec<SpaceDerivationInput>, SpaceDerivationPortError> {
        if queued.is_empty() {
            return Ok(Vec::new());
        }
        let records = read.records();
        let namespace_name = self
            .namespace_name(target.namespace())
            .map_err(port_error)?;
        records.with_scoped_snapshot(port_unavailable, |txn, scope| {
            let rebuild = SchemaRebuildState::load_for_owner(txn, records.identity(), scope)
                .map_err(port_unavailable)?;
            let vocabulary = MetadataDb::generation_records(txn, scope)
                .assertion_vocabulary(records.identity())
                .map_err(port_unavailable)?;
            let sets = SpaceAssertionTable::for_generation(
                records.identity(),
                scope.namespace(),
                read.keys(),
            );
            let memories = txn.open_table(MEMORIES_TABLE).map_err(port_unavailable)?;
            let entity_types: Vec<_> =
                std::iter::once(brain_metadata::entity::ops::OPEN_ASSERTION_ENTITY_TYPE)
                    .chain(vocabulary.declared_entity_types())
                    .collect();
            let mut inputs = Vec::with_capacity(queued.len());
            for (memory, enqueued) in queued {
                if let Some(rebuild) = &rebuild {
                    if rebuild
                        .scan_precedes(txn, records.identity(), scope.namespace(), memory)
                        .map_err(port_unavailable)?
                    {
                        continue;
                    }
                }
                let row = memories
                    .get(memory.to_be_bytes())
                    .map_err(port_unavailable)?
                    .map(|row| row.value())
                    .filter(|row| {
                        row.is_active() && scope.owns(row.namespace_id, row.space_id_bytes)
                    });
                let Some(row) = row else {
                    inputs.push(SpaceDerivationInput::stale(memory));
                    continue;
                };
                let (text, source, _) = records
                    .memory_source_from(txn, memory, &row, read.keys())
                    .map_err(port_unavailable)?;
                // Facts derive from, and cite, the stored text and the
                // attachment descriptions together; the composition's
                // resident bytes count both.
                let derived = match brain_core::nodes::derivation_text(&text, source.as_ref()) {
                    std::borrow::Cow::Owned(derived) => Some(derived),
                    std::borrow::Cow::Borrowed(_) => None,
                };
                let text = derived.unwrap_or(text);
                let generation = match sets
                    .read(txn, memory, row.subject(), &text)
                    .map_err(port_unavailable)?
                {
                    Some((_, set)) => set.key().generation().next(),
                    None => DerivationGeneration::new(1),
                }
                .map_err(port_unavailable)?;
                let key = DerivationKey::new(memory, generation).map_err(port_unavailable)?;
                let actors: Vec<&str> = source
                    .as_ref()
                    .map(|source| {
                        source
                            .declared_actors()
                            .into_iter()
                            .map(|(actor, _)| actor.name())
                            .collect()
                    })
                    .unwrap_or_default();
                let known = brain_metadata::known_properties(
                    txn,
                    read.keys(),
                    scope,
                    &entity_types,
                    &text,
                    &actors,
                )
                .map_err(port_unavailable)?;
                let relations = brain_metadata::known_relations(
                    txn,
                    read.keys(),
                    scope,
                    &entity_types,
                    &text,
                    &actors,
                )
                .map_err(port_unavailable)?;
                let mut turns = Vec::with_capacity(PrecedingTurns::MAX);
                let mut turn_words: Vec<String> = Vec::with_capacity(PrecedingTurns::MAX);
                let mut turn_memories = Vec::with_capacity(PrecedingTurns::MAX);
                for earlier in
                    session_predecessors(txn, memory, &row, PrecedingTurns::MAX)
                        .map_err(port_unavailable)?
                {
                    let earlier_row = memories
                        .get(earlier.to_be_bytes())
                        .map_err(port_unavailable)?
                        .map(|row| row.value())
                        .filter(|earlier| {
                            earlier.is_active()
                                && scope.owns(earlier.namespace_id, earlier.space_id_bytes)
                                && earlier.subject() == row.subject()
                        });
                    let Some(earlier_row) = earlier_row else {
                        continue;
                    };
                    // An earlier turn is context only: one whose words cannot
                    // be read is left out, and the memory composes without it.
                    match records.memory_source_from(txn, earlier, &earlier_row, read.keys()) {
                        Ok((words, said, _)) => {
                            turns.extend(PrecedingTurn::new(
                                said.as_ref()
                                    .and_then(|said| said.creator())
                                    .map(|creator| creator.name()),
                                &words,
                            ));
                            turn_memories.push(earlier);
                            turn_words.push(words);
                        }
                        Err(error) => {
                            tracing::debug!(error = %error, "an earlier turn of the session is unreadable");
                        }
                    }
                }
                turns.reverse();
                let preceding: Vec<&str> = turn_words.iter().map(String::as_str).collect();
                let entities = brain_metadata::known_entities(
                    txn,
                    read.keys(),
                    scope,
                    &entity_types,
                    &text,
                    &preceding,
                    &turn_memories,
                )
                .map_err(port_unavailable)?;
                let attempt = DerivationAttemptContext::new(
                    key,
                    row.encoded_at_lsn,
                    source,
                    brain_core::nodes::IngestedAt::from_commit_clock(row.ingested_at),
                    Arc::clone(vocabulary.schema()),
                )
                .map_err(port_unavailable)?
                .with_known_properties(known)
                .with_known_relations(relations)
                .with_known_entities(entities)
                .with_preceding_turns(PrecedingTurns::new(turns));
                inputs.push(
                    SpaceDerivationInput::new(
                        attempt,
                        Arc::from(text),
                        namespace_name.clone(),
                        row.session(),
                        row.kind().unwrap_or(MemoryKind::Episodic),
                        row.subject(),
                    )
                    .enqueued_at(enqueued)
                    .with_detection_catch_up(
                        detection_catch_up_pending(txn, memory).map_err(port_unavailable)?,
                    ),
                );
            }
            Ok(inputs)
        })
    }

    /// Drop every hint and the backlog of a space that no longer exists.
    /// Blocking.
    fn forget_target(&self, target: SpaceDerivationTarget, gone: &OpError) {
        match SlotKey::new(target.namespace(), target.space()) {
            Ok(key) => {
                for kind in SpaceWork::ALL {
                    let observation = self.hints.observe(key, kind);
                    if let Err(clear) = self.hints.clear(&self.stores, observation) {
                        tracing::debug!(error = %clear, "pending hint of a removed space was not cleared");
                    }
                }
                self.processing_flow().forget(key);
            }
            Err(error) => {
                tracing::debug!(error = %error, "derivation target names no space");
            }
        }
        self.derivation_backlog.clear(target);
        tracing::debug!(error = %gone, space = %target.space().0, "derivation target no longer exists");
    }
}

impl ClaimWrite {
    /// Answer a recorded request, or check the claim against the generation
    /// and yield its WAL record. A reused request id with other inputs is a
    /// conflict.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<StatementCreateResponse, PendingClaim> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &LaneCtx<'_>,
    ) -> Result<Stage<StatementCreateResponse, PendingClaim>, StageError> {
        let Self {
            request_id,
            request,
            writer,
        } = self;
        let records = ctx.records();
        let digest = claim_request_digest(&request, &writer);
        if let Some(receipt) = records.claim_receipt(request_id).map_err(unavailable)? {
            if receipt.request_digest() == digest {
                return Ok(Stage::Answer(Ok(claim_response(&receipt))));
            }
            return Err(OpError::Conflict(
                "STATEMENT_CREATE request_id was used with different inputs".into(),
            )
            .into());
        }
        let (payload, claim) = claim_from_request(
            &request,
            request_id,
            ctx,
            digest,
            StatementId::new(),
            now_unix_nanos()?,
            writer,
        )?;
        let checked = records
            .check_claim(&claim, ctx.keys())
            .map_err(claim_error)?;
        admit_payload_key(
            ctx,
            Some(writer.asserted_by().map(SubjectId::from_bytes)),
            request_id,
        )?;
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingClaim {
                claim,
                request_id,
                response: claim_response(&checked),
            },
        })
    }
}

impl PendingClaim {
    /// Apply the claim at its synced LSN. An unresolved append or a failed
    /// apply faults the space; a storage fault is answered as the shard's.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<StatementCreateResponse, OpError>) {
        let Self {
            claim,
            request_id,
            response,
        } = self;
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space claim", request_id, error),
        };
        match ctx
            .records()
            .commit_claim(ctx.placement(), lsn, &claim, ctx.keys())
        {
            Ok(receipt) => (
                Effect::Applied {
                    lsn: receipt.lsn(),
                    lexical: statement_lexical_effect(ctx, receipt.stored_statement_id()),
                },
                Ok(response),
            ),
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space claim needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

/// Deliver a committed statement to the lexical writer under its stored id.
pub fn statement_lexical_effect(ctx: &LaneCtx<'_>, id: StatementId) -> Vec<LexicalChange> {
    let document = ctx.records().with_scoped_snapshot(
        |error| error.to_string(),
        |txn, scope| {
            canonical_fact_document(txn, scope, ctx.keys(), id).map_err(|error| error.to_string())
        },
    );
    match document {
        Ok(Some(document)) => vec![LexicalChange::FactIndexed(document)],
        Ok(None) => Vec::new(),
        Err(error) => {
            tracing::warn!(statement_id = %uuid::Uuid::from_bytes(id.to_bytes()), %error, "committed statement document could not be rendered");
            Vec::new()
        }
    }
}

impl GraphWrite {
    /// Answer a recorded request, or check the write as a one-member record
    /// against the generation and yield it. A reused request id with other
    /// inputs is a conflict.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<ResponseBody, PendingGraph> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<ResponseBody, PendingGraph>, StageError> {
        let Self {
            request,
            origin,
            subject,
        } = self;
        let records = ctx.records();
        let identity = ctx.identity();
        let namespace = ctx.namespace();
        let receipt = records.with_scoped_snapshot(unavailable, |txn, _| {
            read_space_derivation_receipt(txn, identity, origin).map_err(unavailable)
        })?;
        if let Some(receipt) = receipt {
            if receipt.origin() != origin {
                return Err(OpError::Conflict(
                    "graph write request_id was used with different inputs".into(),
                )
                .into());
            }
            let answer =
                request.repeat_answer(records, identity, namespace, origin, subject, ctx.keys());
            return Ok(Stage::Answer(answer));
        }
        let derivation = request.derivation(
            records,
            identity,
            namespace,
            origin,
            subject,
            stamp_now(applied_origin(records)?)?,
        )?;
        admit_payload_key(
            ctx,
            Some(derivation.subject()),
            derivation_request_id(origin),
        )?;
        records
            .check_derivation(&derivation, ctx.keys())
            .map_err(derivation_error)?;
        let entry = seal_entry(&derivation, ctx.keys())?;
        let record = derivation_record(ctx, vec![entry]).map_err(|error| match error {
            RecordError::TooLarge(len) => OpError::InvalidRequest(format!(
                "graph write of {len} bytes exceeds the derivation record limit"
            ))
            .into(),
            RecordError::Stage(error) => error,
        })?;
        if queues_entities(std::slice::from_ref(&derivation)) {
            ctx.mark_entity_vectors()?;
        }
        Ok(Stage::Append {
            record,
            pending: PendingGraph {
                record: PendingRecord {
                    members: vec![derivation],
                },
                answer: request.answer(),
            },
        })
    }
}

impl PendingGraph {
    /// Apply the graph write at its synced LSN and answer the id it wrote.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<ResponseBody, OpError>) {
        let (mut effect, applied) = self.record.finish(ctx, outcome, None);
        let answer = applied.and_then(|applied| {
            let applied = applied
                .into_iter()
                .next()
                .ok_or_else(|| OpError::Internal("a graph write applied no member".into()))?
                .map_err(|refusal| derivation_error(refusal.into()))?;
            let response = self.answer.respond(&applied)?;
            if let Effect::Applied { lexical, .. } = &mut effect {
                match graph_document_changes(ctx, applied.search_documents()) {
                    Ok(changes) => lexical.extend(changes),
                    Err(_) => {
                        tracing::warn!("committed graph search documents could not be projected")
                    }
                }
                for document in applied.into_documents() {
                    lexical.extend(statement_lexical_effect(ctx, document.id));
                }
            }
            Ok(response)
        });
        (effect, answer)
    }
}

fn graph_document_changes(
    ctx: &LaneCtx<'_>,
    documents: &[brain_metadata::DerivedSearchDocument],
) -> Result<Vec<LexicalChange>, OpError> {
    if documents.is_empty() {
        return Ok(Vec::new());
    }
    ctx.records()
        .with_scoped_snapshot(unavailable, |txn, scope| {
            documents
                .iter()
                .filter_map(|document| {
                    space_derived_document(
                        txn,
                        ctx.identity(),
                        scope,
                        ctx.keys(),
                        document.source(),
                        document.id(),
                    )
                    .map(|document| document.map(LexicalChange::DerivedDocumentIndexed))
                    .map_err(unavailable)
                    .transpose()
                })
                .collect()
        })
}

impl DerivationBatch {
    fn len(&self) -> usize {
        match &self.members {
            BatchMembers::Extracted { members, .. } => members.len(),
            BatchMembers::Stale(ids) => ids.len(),
        }
    }

    /// Check the members in input order, each after the accepted members
    /// before it, and yield the record of the accepted prefix that fits the
    /// record limit. A batch with no accepted member is answered at once.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<BatchAnswer, PendingDerivations> {
        self.try_stage(ctx).into()
    }

    /// Stage the batch, timing its wait for the lane and each part of its
    /// staging for the record it yields.
    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<BatchAnswer, PendingDerivations>, StageError> {
        let started = Instant::now();
        let mut timings = CommitTimings::new();
        timings.add(
            CommitStage::LaneWait,
            started.saturating_duration_since(self.submitted),
        );
        let staged = timings.collect(|| self.stage_members(ctx))?;
        timings.add(CommitStage::Staging, started.elapsed());
        Ok(match staged {
            Stage::Answer(answer) => Stage::Answer(answer),
            Stage::Fault(fault) => Stage::Fault(fault),
            Stage::Append {
                record,
                pending:
                    StagedDerivations {
                        record: pending,
                        answers,
                        held,
                    },
            } => {
                let clock = CommitClock::staged(timings, pending.members.len());
                Stage::Append {
                    record,
                    pending: PendingDerivations {
                        record: pending,
                        answers,
                        held,
                        clock,
                    },
                }
            }
        })
    }

    fn stage_members(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<BatchAnswer, StagedDerivations>, StageError> {
        let reads = Instant::now();
        let records = ctx.records();
        let identity = ctx.identity();
        let namespace = ctx.namespace();
        let mut answers = Vec::with_capacity(self.len());
        let mut planned = Vec::with_capacity(self.len());
        let gate = self.gate;
        let (extracted, mut questions, stale) = match self.members {
            BatchMembers::Extracted { members, questions } => (members, questions, Vec::new()),
            BatchMembers::Stale(ids) => (Vec::new(), Vec::new(), ids),
        };
        let vocabulary = if extracted.is_empty() {
            None
        } else {
            Some(records.with_scoped_snapshot(unavailable, |txn, scope| {
                MetadataDb::generation_records(txn, scope)
                    .assertion_vocabulary(identity)
                    .map_err(unavailable)
            })?)
        };
        let settlements = extracted
            .iter()
            .zip(questions.iter_mut().map(std::mem::take))
            .map(|(member, questions)| {
                (
                    member.attempt().key().memory_id(),
                    Some((member, questions)),
                )
            })
            .chain(stale.into_iter().map(|id| (id, None)));
        let mut admit_space_key = false;
        for (memory_id, member) in settlements {
            let (member, member_questions) = match member {
                Some((member, questions)) => (Some(member), questions),
                None => (None, Vec::new()),
            };
            let active = records.memory_get(memory_id).map_err(unavailable)?;
            let origin = DerivationOrigin::Extraction { memory_id };
            let (prior, queued) = records.with_scoped_snapshot(unavailable, |txn, _| {
                let prior =
                    read_space_derivation_receipt(txn, identity, origin).map_err(unavailable)?;
                let queued = match txn.open_table(EXTRACTION_QUEUE_TABLE) {
                    Ok(queue) => queue
                        .get(memory_id.to_be_bytes())
                        .map_err(unavailable)?
                        .is_some(),
                    Err(redb::TableError::TableDoesNotExist(_)) => false,
                    Err(error) => return Err(unavailable(error)),
                };
                Ok((prior, queued))
            })?;
            if !queued {
                if let Some(prior) = prior.filter(|receipt| {
                    member.is_none_or(|member| {
                        receipt.extraction_revision() == Some(member.attempt().source_revision())
                    })
                }) {
                    if !planned.is_empty() {
                        break;
                    }
                    let mut prefix = refused_only(answers, Vec::new());
                    prefix.push(DerivationMemberOutcome::Committed(
                        SpaceDerivationCommitted::new(prior.counts(), Vec::new(), false),
                    ));
                    return Ok(Stage::Answer(Ok(Ok(prefix))));
                }
                answers.push(MemberAnswer::Stale);
                continue;
            }
            let usage = member.and_then(|member| member.usage());
            let origin = match member {
                Some(member) => {
                    OriginKey::new(member.attempt().source_revision()).ok_or_else(|| {
                        OpError::Internal("a derivation attempt names no source revision".into())
                    })?
                }
                None => applied_origin(records)?,
            };
            let (subject, session, settlement) = match (active, member) {
                (Some(row), Some(member)) => {
                    let attempt = member.attempt();
                    let vocabulary = vocabulary
                        .as_ref()
                        .expect("a model result carries an active vocabulary");
                    if attempt.source_revision() != row.encoded_at_lsn
                        || attempt.schema_generation_id()
                            != vocabulary.schema().schema_generation_id()
                    {
                        answers.push(MemberAnswer::Stale);
                        continue;
                    }
                    let settlement = match member.stages() {
                        SpaceDerivationStages::Completed { findings, composed } => {
                            let text =
                                records.with_scoped_snapshot(unavailable, |txn, scope| {
                                    let secret = ctx
                                        .keys()
                                        .payload_key(row.subject())
                                        .map_err(unavailable)?;
                                    let text = TextReader::open(txn, Some(secret.as_ref()), scope)
                                        .and_then(|reader| reader.get_string_of_row(&row))
                                        .map(|text| text.unwrap_or_default())
                                        .map_err(unavailable)?;
                                    row.owned_derivation_text(Some(secret.as_ref()), text)
                                        .map_err(unavailable)
                                })?;
                            PlannedSettlement::Assertions {
                                attempt,
                                text,
                                findings,
                                composed,
                                vocabulary,
                            }
                        }
                        SpaceDerivationStages::Failed(receipt) => {
                            PlannedSettlement::Failed { attempt, receipt }
                        }
                        SpaceDerivationStages::DetectionCatchUp(receipt) => {
                            PlannedSettlement::DetectionCatchUp { attempt, receipt }
                        }
                    };
                    (row.subject(), row.session(), settlement)
                }
                (Some(_), None) => {
                    answers.push(MemberAnswer::Stale);
                    continue;
                }
                (None, _) => {
                    admit_space_key = true;
                    (None, SessionId::NONE, PlannedSettlement::Inactive)
                }
            };
            answers.push(MemberAnswer::Recorded);
            planned.push(PlannedMember {
                memory_id,
                origin,
                subject,
                session,
                usage,
                questions: member_questions,
                settlement,
            });
        }
        add_commit_stage(CommitStage::StageReads, reads.elapsed());
        let Some(first) = planned.first() else {
            return Ok(Stage::Answer(Ok(Ok(refused_only(answers, Vec::new())))));
        };
        admit_payload_key(
            ctx,
            admit_space_key.then_some(None),
            derivation_request_id(DerivationOrigin::Extraction {
                memory_id: first.memory_id,
            }),
        )?;
        let checked = prepare_and_seal(ctx, identity, namespace, &planned, &gate)?;

        // Members in input order, each with its sealed entry, its refusal or
        // the writes it waits for. Once the record's bytes are full, every
        // later sealed member waits for a later record.
        let mut checked = checked.into_iter();
        let mut recorded = Vec::new();
        let mut entries = Vec::new();
        let mut full = false;
        // A stale batch's members past a full record stay queued unanswered.
        let mut answered = answers.len();
        let stale_batch = extracted.is_empty();
        for (index, answer) in answers.iter_mut().enumerate() {
            if !matches!(answer, MemberAnswer::Recorded) {
                continue;
            }
            let (member, entry, keys) = match checked
                .next()
                .expect("one checked member per recorded answer")
            {
                Checked::Sealed(sealed) => *sealed,
                Checked::Refused(MemberRefusal::Stale(_)) => {
                    *answer = MemberAnswer::Stale;
                    continue;
                }
                Checked::Refused(MemberRefusal::Refused(reason)) => {
                    *answer = MemberAnswer::Refused(reason);
                    continue;
                }
                Checked::Refused(MemberRefusal::Fault(fault)) => {
                    return Ok(Stage::Answer(Ok(Err(fault))));
                }
                Checked::Held(cause, keys) => {
                    *answer = MemberAnswer::HeldBack(cause, keys);
                    continue;
                }
                Checked::Unsealed(error) => match port_error(error) {
                    SpaceDerivationPortError::Refused(reason) => {
                        *answer = MemberAnswer::Refused(reason);
                        continue;
                    }
                    other => return Ok(Stage::Answer(Ok(Err(other)))),
                },
            };
            if full && stale_batch {
                answered = index;
                break;
            }
            if full {
                commit_counts::held_back(HeldBack::RecordBytes);
                *answer = MemberAnswer::HeldBack(HeldBack::RecordBytes, keys);
                continue;
            }
            entries.push(entry);
            let len = SpaceDerivationPayload::record_len(&entries);
            if len <= MAX_DERIVATION_RECORD_BYTES {
                recorded.push(member);
                continue;
            }
            entries.pop();
            if entries.is_empty() {
                *answer = MemberAnswer::Refused(format!(
                    "derivation of {len} bytes exceeds the derivation record limit"
                ));
                continue;
            }
            full = true;
            if stale_batch {
                answered = index;
                break;
            }
            commit_counts::held_back(HeldBack::RecordBytes);
            *answer = MemberAnswer::HeldBack(HeldBack::RecordBytes, keys);
        }
        answers.truncate(answered);
        drop(planned);
        let held = held_members(extracted, &answers);
        if recorded.is_empty() {
            return Ok(Stage::Answer(Ok(Ok(refused_only(answers, held)))));
        }
        let record = match commit_stage(CommitStage::Seal, || derivation_record(ctx, entries)) {
            Ok(record) => record,
            Err(RecordError::TooLarge(len)) => {
                return Ok(Stage::Answer(Ok(Err(
                    SpaceDerivationPortError::Unavailable(format!(
                        "a packed derivation record of {len} bytes exceeds its limit"
                    )),
                ))));
            }
            Err(RecordError::Stage(error)) => return Err(error),
        };
        if queues_entities(&recorded) {
            ctx.mark_entity_vectors()?;
        }
        Ok(Stage::Append {
            record,
            pending: StagedDerivations {
                record: PendingRecord { members: recorded },
                answers,
                held,
            },
        })
    }
}

impl PendingDerivations {
    /// Apply the batch's record at its synced LSN and answer each member of
    /// the answered prefix, in input order.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<BatchAnswer, OpError>, CommitClock) {
        let mut clock = self.clock;
        let (effect, applied) = self.record.finish(ctx, outcome, Some(&mut clock));
        let mut held = self.held.into_iter();
        let answer = applied.map(|applied| {
            let mut applied = applied.into_iter();
            self.answers
                .into_iter()
                .map(|answer| match answer {
                    MemberAnswer::Recorded => {
                        let applied = applied.next().ok_or_else(|| {
                            SpaceDerivationPortError::Unavailable(
                                "a derivation record applied fewer members than it holds".into(),
                            )
                        })?;
                        let mut applied = match applied {
                            Ok(applied) => applied,
                            Err(refusal) => {
                                return match member_refusal(refusal) {
                                    MemberRefusal::Stale(_) => Ok(DerivationMemberOutcome::Stale),
                                    MemberRefusal::Refused(reason) => {
                                        Ok(DerivationMemberOutcome::Refused(reason))
                                    }
                                    MemberRefusal::Fault(fault) => Err(fault),
                                }
                            }
                        };
                        let counts = applied.outcome().receipt().counts();
                        let has_derived_documents = !applied.search_documents().is_empty();
                        let objects = applied.take_committed();
                        Ok(DerivationMemberOutcome::Committed(
                            SpaceDerivationCommitted::new(
                                counts,
                                applied.into_documents(),
                                has_derived_documents,
                            )
                            .with_objects(objects),
                        ))
                    }
                    MemberAnswer::Stale => Ok(DerivationMemberOutcome::Stale),
                    MemberAnswer::Refused(reason) => Ok(DerivationMemberOutcome::Refused(reason)),
                    MemberAnswer::HeldBack(cause, keys) => Ok(DerivationMemberOutcome::HeldBack {
                        cause,
                        keys,
                        member: Box::new(held.next().ok_or_else(|| {
                            SpaceDerivationPortError::Unavailable(
                                "a held-back derivation member was not handed back".into(),
                            )
                        })?),
                    }),
                })
                .collect()
        });
        (effect, answer, clock)
    }

    /// The record became durable at `at`.
    pub fn durable(&mut self, at: Instant) {
        self.clock.durable(at);
    }
}

impl HintClear {
    /// Clear the observed hint under the space's writer only if its work is
    /// drained. A cleared derivation hint also clears the space's backlog.
    pub fn stage(self, ctx: &LaneCtx<'_>) -> Stage<bool, std::convert::Infallible> {
        Stage::Answer(self.clear_if_empty(ctx))
    }

    fn clear_if_empty(self, ctx: &LaneCtx<'_>) -> Result<bool, OpError> {
        let observation = ctx.observe_hint(self.kind);
        let cleared = match queue_empty(ctx, self.kind) {
            Ok(true) => ctx.clear_hint(observation),
            Ok(false) => Ok(false),
            Err(error) => Err(error),
        };
        if self.kind == SpaceWork::Derivation && matches!(cleared, Ok(true)) {
            ctx.clear_backlog();
        }
        cleared
    }
}

fn queue_empty(ctx: &LaneCtx<'_>, kind: SpaceWork) -> Result<bool, OpError> {
    let records = ctx.records();
    match kind {
        SpaceWork::Derivation => derivation_work_pending(ctx).map(|pending| !pending),
        SpaceWork::Links => records.with_scoped_snapshot(unavailable, |txn, _| {
            brain_metadata::link_queue(txn, 1)
                .map(|queued| queued.is_empty())
                .map_err(unavailable)
        }),
        SpaceWork::EntityVectors => records.with_scoped_snapshot(unavailable, |txn, _| {
            brain_metadata::entity_embed_queue_len(txn)
                .map(|queued| queued == 0)
                .map_err(unavailable)
        }),
        SpaceWork::StatementVectors => records.with_scoped_snapshot(unavailable, |txn, _| {
            let queued = brain_metadata::statement_embed_queue_len(txn).map_err(unavailable)?;
            let pending =
                StatementEmbedCandidate::has_pending_visibility(txn).map_err(unavailable)?;
            Ok(queued == 0 && !pending)
        }),
        SpaceWork::MemoryVectors => records.with_scoped_snapshot(unavailable, |txn, _| {
            brain_metadata::memory_embed_queue_len(txn)
                .map(|queued| queued == 0)
                .map_err(unavailable)
        }),
        SpaceWork::Consolidation => records.with_scoped_snapshot(unavailable, |txn, _| {
            brain_metadata::consolidation_queue(txn, 1)
                .map(|queued| queued.is_empty())
                .map_err(unavailable)
        }),
    }
}

fn schema_page_precedes(
    txn: &redb::ReadTransaction,
    scope: brain_metadata::tables::scope::RowScope,
    identity: SpaceIdentity,
    head: Option<MemoryId>,
) -> Result<bool, brain_metadata::space_schema::SchemaRebuildError> {
    let Some(rebuild) = SchemaRebuildState::load_for_owner(txn, identity, scope)? else {
        return Ok(false);
    };
    match head {
        Some(memory) => rebuild.scan_precedes(txn, identity, scope.namespace(), memory),
        None => Ok(matches!(rebuild.scan(), SchemaScan::Scanning { .. })),
    }
}

fn derivation_work_pending(ctx: &LaneCtx<'_>) -> Result<bool, OpError> {
    ctx.records()
        .with_scoped_snapshot(unavailable, |txn, scope| {
            match extraction_queue_len(txn) {
                Ok(0)
                | Err(ExtractionQueueError::Table(redb::TableError::TableDoesNotExist(_))) => {}
                Ok(_) => return Ok(true),
                Err(error) => return Err(unavailable(error)),
            }
            let rebuild = SchemaRebuildState::load_for_owner(txn, ctx.identity(), scope)
                .map_err(unavailable)?;
            Ok(rebuild
                .is_some_and(|state| state.scan() != SchemaScan::Exhausted || state.pending() > 0))
        })
}

/// Whether applying `members` can queue entities for a vector: some member
/// derives an entity.
fn queues_entities(members: &[SpaceDerivation]) -> bool {
    members.iter().any(SpaceDerivation::may_queue_entities)
}

impl PendingRecord {
    /// Commit the members to their generation in one transaction at the
    /// record's synced LSN, in record order, then re-measure the space's
    /// derivation queue. Retracted statements retain their lexical postings
    /// for historical recall. An unresolved append or a failed apply faults
    /// the space. A `clock` times the apply for the record's commit stages.
    fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
        clock: Option<&mut CommitClock>,
    ) -> (Effect, Result<Vec<MemberCommit>, OpError>) {
        let request_id = derivation_request_id(
            self.members
                .first()
                .expect("a staged derivation record holds a member")
                .origin(),
        );
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space derivation", request_id, error),
        };
        let apply = || {
            let committed =
                ctx.records()
                    .commit_derivations(ctx.placement(), lsn, &self.members, ctx.keys());
            self.applied(ctx, request_id, lsn, committed)
        };
        match clock {
            Some(clock) => clock.apply(apply),
            None => apply(),
        }
    }

    /// Settle the record's apply: re-measure the queue and publish the
    /// members' questions when it committed, fault the space when it did not.
    fn applied(
        &self,
        ctx: &LaneCtx<'_>,
        request_id: RequestId,
        lsn: Lsn,
        committed: Result<Vec<MemberCommit>, ResidentSpaceRecordsError>,
    ) -> (Effect, Result<Vec<MemberCommit>, OpError>) {
        match committed {
            Ok(applied) => {
                commit_stage(CommitStage::Backlog, || ctx.measure_backlog());
                commit_stage(CommitStage::Hype, || {
                    publish_hype(ctx, &self.members, &applied)
                });
                (
                    Effect::Applied {
                        lsn,
                        lexical: Vec::new(),
                    },
                    Ok(applied),
                )
            }
            Err(error) => {
                tracing::error!(
                    namespace_id = ctx.namespace().raw(),
                    space_id = %ctx.identity().space().0,
                    wal_lsn = lsn.raw(),
                    error = %error,
                    "synced space derivation needs replay reconciliation"
                );
                apply_failed(request_id, lsn)
            }
        }
    }
}

/// Makes each applied extracted member's committed questions the resident
/// vectors of its source. A stale or repeated member changes nothing, so a
/// source forgotten before its derivation committed never regains questions.
fn publish_hype(ctx: &LaneCtx<'_>, members: &[SpaceDerivation], applied: &[MemberCommit]) {
    let hype = ctx.vectors().hype();
    for (derivation, applied) in members.iter().zip(applied) {
        let Ok(applied) = applied else {
            continue;
        };
        if !matches!(applied.outcome(), SpaceDerivationOutcome::Applied(_)) {
            continue;
        }
        let DerivationOrigin::Extraction { memory_id } = derivation.origin() else {
            continue;
        };
        if derivation.authored_graph().is_some() || derivation.is_detection_catch_up() {
            continue;
        }
        let rows = derivation
            .questions()
            .iter()
            .filter_map(|question| question.vector_row(memory_id))
            .filter_map(super::derived_statement_index::hype_row)
            .collect();
        hype.replace_source(memory_id, rows);
    }
}

/// The answer of a batch none of whose members is recorded: each refused,
/// stale or held back, the held members handed back in input order.
fn refused_only(
    answers: Vec<MemberAnswer>,
    held: Vec<SpaceDerivationMember>,
) -> Vec<DerivationMemberOutcome> {
    let mut held = held.into_iter();
    answers
        .into_iter()
        .map(|answer| match answer {
            MemberAnswer::Stale => DerivationMemberOutcome::Stale,
            MemberAnswer::Refused(reason) => DerivationMemberOutcome::Refused(reason),
            MemberAnswer::HeldBack(cause, keys) => DerivationMemberOutcome::HeldBack {
                cause,
                keys,
                member: Box::new(held.next().expect("every held-back member is handed back")),
            },
            MemberAnswer::Recorded => {
                unreachable!("a batch with a recorded member stages its record")
            }
        })
        .collect()
}

/// The extracted members whose answer holds them back, in input order. The
/// extracted members are the first answers of a batch.
fn held_members(
    extracted: Vec<SpaceDerivationMember>,
    answers: &[MemberAnswer],
) -> Vec<SpaceDerivationMember> {
    extracted
        .into_iter()
        .zip(answers)
        .filter(|(_, answer)| matches!(answer, MemberAnswer::HeldBack(..)))
        .map(|(member, _)| member)
        .collect()
}

/// Admit the payload key of `subject` (`None` is the space payload key)
/// before its record is sealed. An admission whose publication is uncertain
/// faults the space under `request_id`.
pub fn admit_payload_key(
    ctx: &LaneCtx<'_>,
    subject: Option<Option<SubjectId>>,
    request_id: RequestId,
) -> Result<(), StageError> {
    let Some(subject) = subject else {
        return Ok(());
    };
    let identity = ctx.identity();
    let binding = ctx.binding();
    let admitted = ctx.custody().write(|keystore, ring| {
        GenerationRootKeys::new(identity, keystore, ring)?.admit_payload_key(binding, subject)
    });
    match admitted {
        Ok(_) => Ok(()),
        Err(CustodyError::Uncertain(error)) => {
            tracing::error!(error = %error, "space payload custody publication needs reconciliation");
            Err(StageError::Faulted(WriteFault::new(request_id, None)))
        }
        Err(error) => Err(custody_refusal(error).into()),
    }
}

/// Check the members against the generation as one record, each after the
/// accepted members before it, and seal the ones it accepts, in input order.
/// The accepted members commit together.
/// A batch member before preparation: its memory, owner and the settlement
/// its extraction reached.
struct PlannedMember<'a> {
    memory_id: MemoryId,
    /// The write the member derives from: its attempt's source revision, or
    /// for a memory no longer active and never attempted, every write the
    /// generation had applied when it was staged.
    origin: OriginKey,
    subject: Option<SubjectId>,
    session: SessionId,
    usage: Option<DerivationUsage>,
    questions: Vec<HypeQuestion>,
    settlement: PlannedSettlement<'a>,
}

/// What a member settles to: a model result's assertions, prepared inside
/// the batch against the rows of the members before it; a failed attempt; or
/// the abandonment of a memory that is no longer active.
enum PlannedSettlement<'a> {
    Assertions {
        attempt: &'a DerivationAttemptContext,
        text: String,
        findings: &'a DetectedSpans,
        composed: &'a ComposedAssertions,
        vocabulary: &'a ActiveVocabulary,
    },
    Failed {
        attempt: &'a DerivationAttemptContext,
        receipt: &'a DerivationReceipt,
    },
    DetectionCatchUp {
        attempt: &'a DerivationAttemptContext,
        receipt: &'a DerivationReceipt,
    },
    Inactive,
}

/// One planned member after preparation.
enum Checked {
    /// Accepted, with its sealed record entry and its keys.
    Sealed(Box<(SpaceDerivation, SpaceDerivationEntry, ConflictKeys)>),
    /// Refused by preparation: stale, refused, or a store fault that ends the
    /// batch.
    Refused(MemberRefusal),
    /// Accepted, but its entry could not be sealed.
    Unsealed(OpError),
    /// Prepared, but it commits only in a later record; with its keys.
    Held(HeldBack, ConflictKeys),
}

/// What one prepared member's resolution read and its effects write, and
/// whether its resolution took an order-sensitive identity path.
struct Traced {
    keys: ConflictKeys,
    order_sensitive: bool,
}

impl Traced {
    /// A member that resolves no identity and writes no shared entry: a
    /// failed attempt or an abandoned memory.
    fn untraced() -> Self {
        Self {
            keys: ConflictKeys::Keys {
                reads: Vec::new(),
                writes: Vec::new(),
            },
            order_sensitive: false,
        }
    }
}

/// A fault that ends the batch: the records store's, or a member's own.
enum BatchFault {
    Records(ResidentSpaceRecordsError),
    Op(OpError),
}

impl From<ResidentSpaceRecordsError> for BatchFault {
    fn from(error: ResidentSpaceRecordsError) -> Self {
        Self::Records(error)
    }
}

impl From<BatchFault> for OpError {
    fn from(fault: BatchFault) -> Self {
        match fault {
            BatchFault::Records(error) => derivation_error(error),
            BatchFault::Op(error) => error,
        }
    }
}

/// Prepares every planned member against the rows the batch found, then
/// decides, in input order, which commit in this record: a member that took an
/// order-sensitive identity path while a write ordered before it is unseen
/// ([`CommitGate`]), that read a key an accepted member before it writes, or
/// that reads a key a held result before it writes or writes a key one reads,
/// is held back with its keys. Because no accepted member read what an
/// accepted member before it writes, each one's preparation holds when the
/// record applies them in order; writes alone commute. Seals each accepted
/// member's entry. One answer per planned member.
fn prepare_and_seal(
    ctx: &LaneCtx<'_>,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    planned: &[PlannedMember<'_>],
    gate: &CommitGate,
) -> Result<Vec<Checked>, OpError> {
    let records = ctx.records();
    let keys = ctx.keys();
    let mut traces: Vec<Option<Traced>> = planned.iter().map(|_| None).collect();
    let prepared = records.prepare_derivations(planned.len(), |txn, index| {
        Ok::<_, BatchFault>(
            prepare_member(ctx, txn, identity, namespace, &planned[index])?.map(
                |(derivation, traced)| {
                    traces[index] = Some(traced);
                    derivation
                },
            ),
        )
    })?;
    let mut before: Vec<&ConflictKeys> = Vec::with_capacity(planned.len());
    let mut waiting: Vec<&ConflictKeys> = Vec::new();
    let mut checked = Vec::with_capacity(planned.len());
    for ((member, prepared), traced) in planned.iter().zip(prepared).zip(&traces) {
        let derivation = match prepared {
            Ok(derivation) => derivation,
            Err(error) => {
                let refusal = member_refusal(error);
                if let MemberRefusal::Stale(cause) = &refusal {
                    tracing::debug!(
                        memory_id = %format_args!("{:032x}", u128::from(member.memory_id)),
                        %cause,
                        "exact-space derivation member is stale; it reloads next cycle",
                    );
                }
                checked.push(Checked::Refused(refusal));
                continue;
            }
        };
        let traced = traced.as_ref().expect("a prepared member is traced");
        let held = if traced.order_sensitive && gate.unseen_before(member.origin) {
            Some(HeldBack::Order)
        } else if before
            .iter()
            .any(|earlier| traced.keys.reads_writes_of(earlier))
            || waiting
                .iter()
                .copied()
                .chain(gate.held_before(member.origin))
                .any(|earlier| traced.keys.depends_either_way(earlier))
        {
            Some(HeldBack::Conflict)
        } else {
            None
        };
        if held.is_some() {
            waiting.push(&traced.keys);
        } else {
            before.push(&traced.keys);
        }
        checked.push(match held {
            Some(cause) => {
                commit_counts::held_back(cause);
                Checked::Held(cause, traced.keys.clone())
            }
            None => commit_stage(CommitStage::Seal, || match seal_entry(&derivation, keys) {
                Ok(entry) => Checked::Sealed(Box::new((derivation, entry, traced.keys.clone()))),
                Err(error) => Checked::Unsealed(error),
            }),
        });
    }
    Ok(checked)
}

/// One member's derivation, its assertions prepared in `txn`.
fn prepare_member(
    ctx: &LaneCtx<'_>,
    txn: &StatementWriteTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    member: &PlannedMember<'_>,
) -> Result<Result<(SpaceDerivation, Traced), SpaceDerivationError>, BatchFault> {
    let mut questions = Vec::new();
    let mut traced = Traced::untraced();
    let settlement = match &member.settlement {
        PlannedSettlement::Assertions {
            attempt,
            text,
            findings,
            composed,
            vocabulary,
        } => {
            let input = AdmissionInput::new(
                identity,
                brain_metadata::RowScope::new(namespace, identity.space()),
                attempt,
                text,
                findings,
                composed,
            )
            .map_err(|error| BatchFault::Op(invalid_field("assertions", &error)))?;
            let prepared = match brain_metadata::settlement_observations::measure(
                member.memory_id,
                attempt.source_revision(),
                brain_core::derivation_timing::Stage::EntityResolution,
                || {
                    commit_stage(CommitStage::EntityResolution, || {
                        SpaceDerivation::prepare_assertions(
                            txn,
                            ctx.keys(),
                            vocabulary,
                            input,
                            &|_| None,
                        )
                    })
                },
            ) {
                Ok(prepared) => prepared,
                Err(refusal) => return Ok(Err(refusal)),
            };
            traced = Traced {
                keys: match brain_metadata::result_keys(&prepared, ctx.keys()) {
                    Ok(keys) => keys,
                    Err(refusal) => return Ok(Err(refusal)),
                },
                order_sensitive: prepared.resolution_trace().order_sensitive(),
            };
            questions = commit_stage(CommitStage::QuestionEntities, || {
                resolve_question_entities(
                    ctx.records(),
                    ctx.keys(),
                    member.subject,
                    &prepared,
                    text,
                    member.questions.clone(),
                )
            })
            .map_err(BatchFault::Op)?;
            DerivationSettlement::Assertions(prepared)
        }
        PlannedSettlement::Failed { attempt, receipt } => DerivationSettlement::Failed {
            attempt: (*attempt).clone(),
            receipt: (*receipt).clone(),
        },
        PlannedSettlement::DetectionCatchUp { attempt, receipt } => {
            DerivationSettlement::DetectionCatchUp {
                attempt: (*attempt).clone(),
                receipt: (*receipt).clone(),
            }
        }
        PlannedSettlement::Inactive => DerivationSettlement::Abandoned {
            cause: brain_metadata::FailureCause::InvalidData,
            reason: "memory is no longer active".into(),
        },
    };
    let answers_questions = matches!(settlement, DerivationSettlement::Assertions(_));
    let stamp = stamp_now(member.origin).map_err(BatchFault::Op)?;
    Ok(SpaceDerivation::new(
        identity,
        namespace,
        DerivationOrigin::Extraction {
            memory_id: member.memory_id,
        },
        member.subject,
        member.session,
        stamp,
        settlement,
    )
    .map(|derivation| derivation.with_usage(member.usage))
    .and_then(|derivation| {
        if answers_questions {
            derivation.with_questions(questions)
        } else {
            Ok(derivation)
        }
    })
    .map(|derivation| (derivation, traced))
    .map_err(SpaceDerivationError::from))
}

/// The WAL record of the checked members' sealed `entries`, in record order.
fn derivation_record(
    ctx: &LaneCtx<'_>,
    entries: Vec<SpaceDerivationEntry>,
) -> Result<WalRecord, RecordError> {
    let payload =
        SpaceDerivationPayload::new(ctx.identity(), ctx.namespace(), entries).map_err(|error| {
            match error {
                SpaceDerivationPayloadError::RecordTooLarge { len } => RecordError::TooLarge(len),
                other => RecordError::from(unavailable(other)),
            }
        })?;
    Ok(payload.wal_record())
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

/// Builds the WAL payload and the generation claim from one request; validity `0` is absent.
fn claim_from_request(
    request: &StatementCreateRequest,
    request_id: RequestId,
    ctx: &LaneCtx<'_>,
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
    let identity = ctx.identity();
    let payload = SpaceClaimPayload::new(
        identity,
        request_id,
        digest,
        created_at_unix_nanos,
        wal_claim,
    )
    .map_err(|error| invalid("claim", &error))?;
    let claim = GenerationClaim::from_wal(identity, ctx.namespace(), &payload)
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
            StatementValueWire::Time(time) => {
                hasher.update(b"D");
                hasher.update(&(time.as_str().len() as u32).to_le_bytes());
                hasher.update(time.as_str().as_bytes());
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

/// A validated ENTITY_CREATE or RELATION_CREATE.
enum GraphRequest {
    Entity(brain_protocol::EntityCreateRequest),
    Relation {
        request: brain_protocol::RelationCreateRequest,
        evidence: Vec<MemoryId>,
    },
}

impl GraphRequest {
    /// Refuses invalid fields, self-relations, and relation properties.
    fn prepare(body: brain_protocol::envelope::request::RequestBody) -> Result<Self, OpError> {
        use brain_protocol::envelope::request::RequestBody;
        let request = match body {
            RequestBody::EntityCreate(request) => {
                brain_ops::handlers::entity::validate_entity_create_request(&request)?;
                Self::Entity(request)
            }
            RequestBody::RelationCreate(request) => {
                brain_ops::handlers::relation::validate_relation_create_request(&request)?;
                if request.from_entity == request.to_entity {
                    return Err(OpError::InvalidRequest(
                        "from_entity and to_entity must differ".into(),
                    ));
                }
                if !request.properties_blob.is_empty() {
                    return Err(OpError::ExactSpaceUnsupported(
                        ExactSpaceRefusal::relation_properties("RELATION_CREATE"),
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
                ));
            }
        };
        Ok(request)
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
                hasher.update(&(request.aliases.len() as u32).to_le_bytes());
                for alias in &request.aliases {
                    put(&mut hasher, alias.as_bytes());
                }
                put(&mut hasher, &request.attributes_blob);
                hasher.update(&request.session_id.to_le_bytes());
            }
            Self::Relation { request, evidence } => {
                hasher.update(b"R");
                put(&mut hasher, request.relation_type.as_bytes());
                match &request.definition {
                    Some(definition) => {
                        hasher.update(&[1]);
                        put(&mut hasher, definition.as_bytes());
                    }
                    None => {
                        hasher.update(&[0]);
                    }
                }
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
        stamp: DerivationStamp,
    ) -> Result<SpaceDerivation, OpError> {
        let request_id = derivation_request_id(origin);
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
                .map_err(invalid_graph)?
                .with_aliases(request.aliases.clone())
                .map_err(|invalid| invalid_field("aliases", &invalid))?;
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
            stamp,
            DerivationSettlement::Graph(graph.map_err(invalid_graph)?),
        )
        .map_err(invalid_graph)
    }

    fn relation(&self, id: RelationId) -> Result<DerivedRelation, OpError> {
        let Self::Relation { request, evidence } = self else {
            return Err(OpError::Internal("not a RELATION_CREATE".into()));
        };
        let optional = |value: u64| (value != 0).then_some(value);
        let relation_type = QualifiedName::parse(&request.relation_type)
            .or_else(|error| {
                if request.definition.is_some() {
                    QualifiedName::parse("brain:related_to")
                } else {
                    Err(error)
                }
            })
            .map_err(invalid_graph)?;
        let relation = DerivedRelation::new(
            id,
            relation_type,
            DerivedNode::Existing(EntityId::from(request.from_entity)),
            DerivedNode::Existing(EntityId::from(request.to_entity)),
            request.confidence,
            ExtractorId::from(request.extractor_id),
            evidence.clone(),
            optional(request.valid_from_unix_nanos),
            optional(request.valid_to_unix_nanos),
        )
        .map_err(invalid_graph)?;
        match &request.definition {
            Some(definition) => relation
                .with_open_label(request.relation_type.clone(), definition.clone())
                .map_err(invalid_graph),
            None => Ok(relation),
        }
    }

    /// The id a recorded request answers: the entity its name resolves to, or
    /// the relation it created or folded into.
    fn repeat_answer(
        &self,
        operation: &ResidentSpaceUse,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
    ) -> Result<ResponseBody, OpError> {
        let request_id = derivation_request_id(origin);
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
                        subject,
                        SessionId::NONE,
                        stamp_now(applied_origin(operation)?)?,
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
        let row = brain_metadata::entity::types::entity_type_by_id_scoped(
            txn,
            brain_metadata::TypeScope::space(scope.namespace_id, scope.space_id_bytes),
            entity_type_id,
        )
        .map_err(unavailable)?;
        Ok(row.map(|row| row.name))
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

/// The member's WAL entry, its body sealed under its subject's key.
fn seal_entry(
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
) -> Result<SpaceDerivationEntry, OpError> {
    let sealed = derivation
        .seal_wal_body(keys)
        .map_err(|error| derivation_error(error.into()))?;
    SpaceDerivationEntry::new(
        wal_origin(derivation.origin()),
        derivation.stamp(),
        derivation.subject().map(SubjectId::to_bytes),
        sealed,
    )
    .map_err(unavailable)
}

/// The place in write order of a derivation that answers no single write: after
/// every write the generation has applied.
fn applied_origin(records: &ResidentSpaceUse) -> Result<OriginKey, OpError> {
    let next = records.with_scoped_snapshot(unavailable, |txn, _| {
        match txn.open_table(NEXT_LSN_TABLE) {
            Ok(table) => Ok(table
                .get(())
                .map_err(unavailable)?
                .map_or(1, |next| next.value())),
            Err(redb::TableError::TableDoesNotExist(_)) => Ok(1),
            Err(error) => Err(unavailable(error)),
        }
    })?;
    Ok(OriginKey::new(next).unwrap_or(OriginKey::new(1).expect("one is not zero")))
}

/// A derivation of `origin` recorded now.
fn stamp_now(origin: OriginKey) -> Result<DerivationStamp, OpError> {
    DerivationStamp::new(origin, now_unix_nanos()?)
        .ok_or_else(|| OpError::PermanentFault("the transaction clock reads zero".into()))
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

fn queued_retry_ids(
    ids: Vec<MemoryId>,
    mut lookup: impl FnMut(MemoryId) -> Result<Option<u64>, SpaceDerivationPortError>,
) -> Result<Vec<(MemoryId, u64)>, SpaceDerivationPortError> {
    let mut queued = Vec::with_capacity(ids.len());
    for id in ids {
        if let Some(enqueued) = lookup(id)? {
            queued.push((id, enqueued));
        }
    }
    Ok(queued)
}

#[cfg(test)]
mod tracked_queue_tests {
    use std::collections::BTreeSet;

    use super::{queued_retry_ids, MemoryId, SpaceDerivationPortError};

    #[test]
    fn derivation_tracked_id_lookup_is_bounded() {
        for depth in [2, 8_192] {
            let id = |slot| MemoryId::pack(7, slot, 1);
            let queue: BTreeSet<_> = (1..=depth).map(id).collect();
            let requested = [id(depth), id(depth + 1), id(1)];
            let mut calls = Vec::new();
            let found = queued_retry_ids(requested.to_vec(), |id| {
                calls.push(id);
                Ok(queue.contains(&id).then_some(4_567))
            })
            .unwrap();
            assert_eq!(calls, requested);
            assert_eq!(found, [(id(depth), 4_567), (id(1), 4_567)]);

            calls.clear();
            let result = queued_retry_ids(requested.to_vec(), |id| {
                calls.push(id);
                if calls.len() == 2 {
                    return Err(SpaceDerivationPortError::Unavailable(
                        "lookup failed".into(),
                    ));
                }
                Ok(queue.contains(&id).then_some(4_567))
            });
            assert_eq!(calls, requested[..2]);
            assert!(
                matches!(result, Err(SpaceDerivationPortError::Unavailable(message)) if message == "lookup failed")
            );
        }
    }
}
