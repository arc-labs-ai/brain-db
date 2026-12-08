//! Claims, graph writes and derivation as writes of a space, and the spaces
//! awaiting derivation.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::{
    EntityId, EntityTypeId, ExtractorId, MemoryId, MemoryKind, NamespaceId, RelationId, RequestId,
    SessionId, SpaceId, StatementId, StatementKind, SubjectId,
};
use brain_metadata::{
    derivation_pending_clear, derivation_pending_list, derivation_pending_mark,
    read_space_derivation_receipt, DerivationOrigin, DerivationSettlement, DerivedEntity,
    DerivedGraph, DerivedNode, DerivedRelation, EntityKeys, QualifiedName, SpaceDerivation,
    SpaceDerivationApplied, MAX_DERIVATIONS_PER_RECORD,
};
use brain_metadata::{GenerationRootKeys, SpaceClaim as GenerationClaim};
use brain_ops::handlers::statement::validate_statement_create_request;
use brain_ops::writer::WalSinkError;
use brain_ops::{OpError, RequestCaller};
use brain_planner::executor::ResidentSpaceUse;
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
    DerivationMemberOutcome, SpaceDerivationCommitted, SpaceDerivationInput,
    SpaceDerivationPortError, SpaceDerivationTarget,
};

use super::custody::CustodyError;
use super::errors::{
    claim_error, custody_refusal, derivation_error, invalid_field, invalid_graph, owner_faulted,
    port_error, port_owner_busy, port_unavailable, port_use_refusal, unavailable,
};
use super::registry::{JobClass, SlotKey};
use super::writes::{Effect, LaneCtx, Stage, StageError, WriteFault};
use super::{
    now_unix_nanos, owner_serves, ready_state, require_scope, ResidentState, SpaceOperations,
    SpaceOwner,
};

/// Spaces known to hold memories awaiting derivation. The durable record is
/// the hint in each namespace control store; this bounded set spares an
/// ENCODE a control-store commit once its space is marked.
#[derive(Default)]
pub struct PendingSpaces {
    loaded: bool,
    truncated: bool,
    spaces: BTreeSet<SpaceDerivationTarget>,
}

/// The most marked spaces the owner holds in memory.
const MAX_PENDING_SPACES: usize = 4096;

/// A STATEMENT_CREATE as a claim of the caller's generation.
pub struct ClaimWrite {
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

/// An extractor batch: 1..=[`MAX_DERIVATIONS_PER_RECORD`] memories' settlements
/// for one generation, committed as one WAL record.
pub struct DerivationBatch {
    settlements: Vec<(MemoryId, DerivationSettlement)>,
}

/// A batch's answer: an outcome per member of the answered prefix, or the
/// extractor's refusal of the whole batch.
pub type BatchAnswer = Result<Vec<DerivationMemberOutcome>, SpaceDerivationPortError>;

/// A batch's record waiting for its disposition, with an answer per member
/// of the answered prefix.
pub struct PendingDerivations {
    record: PendingRecord,
    answers: Vec<MemberAnswer>,
}

/// Clears the space's derivation hint when its queue is empty. Answers
/// whether the hint was cleared: a write that queued a memory since the
/// caller saw the queue empty keeps it.
pub struct HintClear;

/// The members of one staged derivation record, in record order.
struct PendingRecord {
    members: Vec<SpaceDerivation>,
}

/// How one batch member is answered once its record is applied.
enum MemberAnswer {
    /// The member is in the record; it answers with its applied rows, in record order.
    Recorded,
    Refused(String),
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
        if request.request_id == [0; 16] {
            return Err(OpError::InvalidRequest(
                "STATEMENT_CREATE requires a nonzero request_id".into(),
            ));
        }
        let key = self.slot_key(&caller).await?;
        self.submit(
            key,
            ClaimWrite { request, writer },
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
            request_id: request.request_id(),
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

    /// The spaces with memories awaiting derivation, the resident space first.
    pub async fn derivation_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self.owner.try_lock().ok_or_else(port_owner_busy)?;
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
    /// plaintext. An empty answer means the queue is drained; the space's
    /// pending hint is then cleared unless a write queued a memory since.
    pub async fn derivation_inputs(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationInput>, SpaceDerivationPortError> {
        let reader = Arc::clone(&self);
        let inputs = glommio::executor()
            .spawn_blocking(move || reader.load_inputs(target, limit))
            .await?;
        if !inputs.is_empty() {
            return Ok(inputs);
        }
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        match self
            .submit(key, HintClear, JobClass::Background, None)
            .await
        {
            Ok(_) => Ok(Vec::new()),
            Err(error) => Err(self.port_refusal(target, error).await),
        }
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
    pub async fn commit_derivations(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        settlements: Vec<(MemoryId, DerivationSettlement)>,
    ) -> Result<Vec<DerivationMemberOutcome>, SpaceDerivationPortError> {
        if settlements.is_empty() || settlements.len() > MAX_DERIVATIONS_PER_RECORD {
            return Err(SpaceDerivationPortError::Refused(format!(
                "a derivation batch holds 1..={MAX_DERIVATIONS_PER_RECORD} memories, not {}",
                settlements.len()
            )));
        }
        let key = SlotKey::new(target.namespace(), target.space()).map_err(port_error)?;
        let batch = DerivationBatch { settlements };
        match self.submit(key, batch, JobClass::Background, None).await {
            Ok(answer) => answer,
            Err(error) => Err(self.port_refusal(target, error).await),
        }
    }

    /// How the extractor hears a refused derivation write. A space that no
    /// longer exists loses its pending hint.
    async fn port_refusal(
        self: &Arc<Self>,
        target: SpaceDerivationTarget,
        error: OpError,
    ) -> SpaceDerivationPortError {
        if !matches!(error, OpError::NotFound { what: "space", .. }) {
            return port_error(error);
        }
        let owner = Arc::clone(self);
        glommio::executor()
            .spawn_blocking(move || {
                let mut owner_state = owner.owner.lock();
                owner.forget_target(&mut owner_state.derivation, target, &error);
            })
            .await;
        SpaceDerivationPortError::SpaceGone
    }

    /// Read at most `limit` queued memories of the target's generation and
    /// decrypt their plaintext.
    fn load_inputs(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationInput>, SpaceDerivationPortError> {
        let mut owner = self.owner.try_lock().ok_or_else(port_owner_busy)?;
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
    }

    /// Select the target's generation for a derivation read. A space that no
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
                self.forget_target(&mut owner.derivation, target, &error);
                Err(SpaceDerivationPortError::SpaceGone)
            }
            Err(error) => Err(port_error(error)),
        }
    }

    /// Drop the hint and backlog of a space that no longer exists.
    fn forget_target(
        &self,
        pending: &mut PendingSpaces,
        target: SpaceDerivationTarget,
        gone: &OpError,
    ) {
        if let Err(clear) = self.clear_pending_space(pending, target) {
            tracing::debug!(error = %clear, "pending hint of a removed space was not cleared");
            pending.spaces.remove(&target);
        }
        self.derivation_backlog.clear(target);
        tracing::debug!(error = %gone, space = %target.space().0, "derivation target no longer exists");
    }

    /// Record durably that `space` holds memories awaiting derivation, before
    /// the write that queues them reaches the WAL. A failed mark refuses that
    /// write, so no queued memory is left without a hint.
    pub fn mark_derivation_pending(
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
    pub fn clear_pending_space(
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
        let Self { request, writer } = self;
        let records = ctx.records();
        let request_id = RequestId::from(request.request_id);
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
            ctx.identity(),
            ctx.namespace(),
            digest,
            StatementId::new(),
            now_unix_nanos()?,
            writer,
        )?;
        let checked = records.check_claim(&claim).map_err(claim_error)?;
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
            Err(error) => {
                tracing::error!(error = %error, "space claim WAL disposition is unresolved");
                return unresolved(request_id, error);
            }
        };
        match ctx.records().commit_claim(ctx.placement(), lsn, &claim) {
            Ok(receipt) => (
                Effect::Applied {
                    lsn: receipt.lsn(),
                    lexical: Vec::new(),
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
            let binding = ctx.binding();
            let answer = ctx
                .custody()
                .write(|keystore, ring| {
                    let root = GenerationRootKeys::new(identity, keystore, ring)?;
                    let keys = root.entity_keys(binding)?;
                    Ok(request.repeat_answer(records, identity, namespace, origin, subject, &keys))
                })
                .map_err(custody_refusal)?;
            return Ok(Stage::Answer(answer));
        }
        let derivation = request.derivation(
            records,
            identity,
            namespace,
            origin,
            subject,
            now_unix_nanos()?,
        )?;
        admit_payload_key(
            ctx,
            Some(derivation.subject()),
            derivation_request_id(origin),
        )?;
        let entry = match check_and_seal(ctx, std::slice::from_ref(&derivation))?.pop() {
            Some(entry) => entry?,
            None => return Err(OpError::Internal("a graph write checks one member".into()).into()),
        };
        let derived_at = derivation.derived_at_unix_nanos();
        let record =
            derivation_record(ctx, derived_at, vec![entry]).map_err(|error| match error {
                RecordError::TooLarge(len) => OpError::InvalidRequest(format!(
                    "graph write of {len} bytes exceeds the derivation record limit"
                ))
                .into(),
                RecordError::Stage(error) => error,
            })?;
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
        let (effect, applied) = self.record.finish(ctx, outcome);
        let answer = applied.and_then(|applied| {
            let applied = applied
                .first()
                .ok_or_else(|| OpError::Internal("a graph write applied no member".into()))?;
            self.answer.respond(applied)
        });
        (effect, answer)
    }
}

impl DerivationBatch {
    /// Check the members in input order, each after the accepted members
    /// before it, and yield the record of the accepted prefix that fits the
    /// record limit. A batch with no accepted member is answered at once.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<BatchAnswer, PendingDerivations> {
        self.try_stage(ctx).into()
    }

    fn try_stage(
        self,
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<BatchAnswer, PendingDerivations>, StageError> {
        let records = ctx.records();
        let identity = ctx.identity();
        let namespace = ctx.namespace();
        let derived_at = now_unix_nanos()?;
        let mut answers = Vec::with_capacity(self.settlements.len());
        let mut members = Vec::with_capacity(self.settlements.len());
        let mut admit_space_key = false;
        for (memory_id, settlement) in self.settlements {
            // A memory forgotten before its drain settles Stale under the
            // space payload key, which is admitted for it when absent.
            let (subject, session, settlement) =
                match records.memory_get(memory_id).map_err(unavailable)? {
                    Some(row) => (row.subject(), row.session(), settlement),
                    None => {
                        admit_space_key = true;
                        (
                            None,
                            SessionId::DEFAULT,
                            DerivationSettlement::Abandoned {
                                reason: "memory is no longer active".into(),
                            },
                        )
                    }
                };
            let derivation = SpaceDerivation::new(
                identity,
                namespace,
                DerivationOrigin::Extraction { memory_id },
                subject,
                session,
                derived_at,
                settlement,
            );
            match derivation {
                Ok(derivation) => {
                    answers.push(MemberAnswer::Recorded);
                    members.push(derivation);
                }
                Err(invalid) => answers.push(MemberAnswer::Refused(invalid.to_string())),
            }
        }
        let Some(first) = members.first() else {
            return Ok(Stage::Answer(Ok(Ok(refused_only(answers)))));
        };
        admit_payload_key(
            ctx,
            admit_space_key.then_some(None),
            derivation_request_id(first.origin()),
        )?;
        let checked = check_and_seal(ctx, &members)?;

        // Members in input order, each with its sealed entry or its refusal.
        let mut checked = members.into_iter().zip(checked);
        let mut recorded = Vec::new();
        let mut entries = Vec::new();
        let mut answered = 0;
        for answer in &mut answers {
            answered += 1;
            if !matches!(answer, MemberAnswer::Recorded) {
                continue;
            }
            let (member, entry) = checked
                .next()
                .expect("one checked member per recorded answer");
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => match port_error(error) {
                    SpaceDerivationPortError::Refused(reason) => {
                        *answer = MemberAnswer::Refused(reason);
                        continue;
                    }
                    other => return Ok(Stage::Answer(Ok(Err(other)))),
                },
            };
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
                break;
            }
            answered -= 1;
            break;
        }
        answers.truncate(answered);
        if recorded.is_empty() {
            return Ok(Stage::Answer(Ok(Ok(refused_only(answers)))));
        }
        let record = match derivation_record(ctx, derived_at, entries) {
            Ok(record) => record,
            Err(RecordError::TooLarge(len)) => {
                return Ok(Stage::Answer(Ok(Err(
                    SpaceDerivationPortError::Unavailable(format!(
                        "a packed derivation record of {len} bytes exceeds its limit"
                    )),
                ))))
            }
            Err(RecordError::Stage(error)) => return Err(error),
        };
        Ok(Stage::Append {
            record,
            pending: PendingDerivations {
                record: PendingRecord { members: recorded },
                answers,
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
    ) -> (Effect, Result<BatchAnswer, OpError>) {
        let (effect, applied) = self.record.finish(ctx, outcome);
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
                        let counts = applied.outcome().receipt().counts();
                        Ok(DerivationMemberOutcome::Committed(
                            SpaceDerivationCommitted::new(counts, applied.into_documents()),
                        ))
                    }
                    MemberAnswer::Refused(reason) => Ok(DerivationMemberOutcome::Refused(reason)),
                })
                .collect()
        });
        (effect, answer)
    }
}

impl HintClear {
    /// Re-read the queue under the space's writer and clear the hint only
    /// when it is still empty.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<bool, std::convert::Infallible> {
        let cleared = match ctx.records().derivation_queue(1) {
            Ok(queued) if queued.is_empty() => ctx.clear_derivation_hint().map(|()| true),
            Ok(_) => Ok(false),
            Err(error) => Err(unavailable(error)),
        };
        Stage::Answer(cleared)
    }
}

impl PendingRecord {
    /// Commit the members to their generation in one transaction at the
    /// record's synced LSN, in record order, then re-measure the space's
    /// derivation queue. An unresolved append or a failed apply faults the
    /// space.
    fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<Vec<SpaceDerivationApplied>, OpError>) {
        let request_id = derivation_request_id(
            self.members
                .first()
                .expect("a staged derivation record holds a member")
                .origin(),
        );
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => {
                tracing::error!(error = %error, "space derivation WAL disposition is unresolved");
                return unresolved(request_id, error);
            }
        };
        let identity = ctx.identity();
        let binding = ctx.binding();
        let placement = ctx.placement();
        let records = ctx.records();
        let committed = ctx
            .custody()
            .write(|keystore, ring| {
                let root = GenerationRootKeys::new(identity, keystore, ring)?;
                let keys = root.entity_keys(binding)?;
                Ok(records.commit_derivations(placement, lsn, &self.members, &keys))
            })
            .map_err(|error| error.to_string())
            .and_then(|committed| committed.map_err(|error| error.to_string()));
        match committed {
            Ok(applied) => {
                ctx.measure_backlog();
                (
                    Effect::Applied {
                        lsn,
                        lexical: Vec::new(),
                    },
                    Ok(applied),
                )
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space derivation needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

/// A write whose WAL disposition is unknown faults the space; a storage
/// fault is answered as the shard's.
fn unresolved<T>(request_id: RequestId, error: WalSinkError) -> (Effect, Result<T, OpError>) {
    let refusal = match error {
        WalSinkError::StorageFaulted { detail } => OpError::ShardStorageFaulted { detail },
        _ => owner_faulted(),
    };
    (
        Effect::Faulted {
            fault: WriteFault::new(request_id, None),
            applied: None,
        },
        Err(refusal),
    )
}

/// A synced record the generation failed to apply faults the space until
/// replay reconciles it.
fn apply_failed<T>(request_id: RequestId, lsn: Lsn) -> (Effect, Result<T, OpError>) {
    (
        Effect::Faulted {
            fault: WriteFault::new(request_id, Some(lsn)),
            applied: None,
        },
        Err(owner_faulted()),
    )
}

/// The answer of a batch whose every member was refused.
fn refused_only(answers: Vec<MemberAnswer>) -> Vec<DerivationMemberOutcome> {
    answers
        .into_iter()
        .map(|answer| match answer {
            MemberAnswer::Refused(reason) => DerivationMemberOutcome::Refused(reason),
            MemberAnswer::Recorded => {
                unreachable!("a batch with a recorded member stages its record")
            }
        })
        .collect()
}

/// Admit the payload key of `subject` (`None` is the space payload key)
/// before its record is sealed. An admission whose publication is uncertain
/// faults the space under `request_id`.
fn admit_payload_key(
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
fn check_and_seal(
    ctx: &LaneCtx<'_>,
    members: &[SpaceDerivation],
) -> Result<Vec<Result<SpaceDerivationEntry, OpError>>, OpError> {
    let identity = ctx.identity();
    let binding = ctx.binding();
    let records = ctx.records();
    ctx.custody()
        .write(|keystore, ring| {
            let root = GenerationRootKeys::new(identity, keystore, ring)?;
            let keys = root.entity_keys(binding)?;
            Ok(records.check_derivations(members, &keys).map(|checked| {
                let mut refusals: Vec<_> = members.iter().map(|_| None).collect();
                for (index, error) in checked.into_parts().1 {
                    refusals[index] = Some(error);
                }
                members
                    .iter()
                    .zip(refusals)
                    .map(|(derivation, refusal)| match refusal {
                        Some(error) => Err(derivation_error(error.into())),
                        None => seal_entry(derivation, &keys),
                    })
                    .collect()
            }))
        })
        .map_err(custody_refusal)?
        .map_err(derivation_error)
}

/// The WAL record of the checked members' sealed `entries`, in record order,
/// all derived at `derived_at`.
fn derivation_record(
    ctx: &LaneCtx<'_>,
    derived_at: u64,
    entries: Vec<SpaceDerivationEntry>,
) -> Result<WalRecord, RecordError> {
    let payload = SpaceDerivationPayload::new(ctx.identity(), ctx.namespace(), derived_at, entries)
        .map_err(|error| match error {
            SpaceDerivationPayloadError::RecordTooLarge { len } => RecordError::TooLarge(len),
            other => RecordError::from(unavailable(other)),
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
        subject: Option<SubjectId>,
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
                        subject,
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

/// The member's WAL entry, its body sealed under its subject's key.
fn seal_entry(
    derivation: &SpaceDerivation,
    keys: &dyn EntityKeys,
) -> Result<SpaceDerivationEntry, OpError> {
    let sealed = derivation
        .seal_body(keys)
        .map_err(|error| derivation_error(error.into()))?;
    SpaceDerivationEntry::new(
        wal_origin(derivation.origin()),
        derivation.subject().map(SubjectId::to_bytes),
        sealed,
    )
    .map_err(unavailable)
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
