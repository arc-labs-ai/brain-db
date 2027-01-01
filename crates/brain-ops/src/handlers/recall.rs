//! Exact-space RECALL planning, execution, and response projection.
//!
//! Recall requires an admitted space generation. Transactional reads overlay
//! buffered writes on that generation.

#[cfg(test)]
use brain_planner::query::VectorAccessStats;
#[cfg(test)]
use brain_protocol::{Known, MemoryPipelineWire, UnknownReason};
use std::cell::RefCell;
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use brain_core::nodes::CreatedAt;
use brain_core::time::TimePoint;
use brain_core::{nodes::EventDistinctKey, StatementObject};
use brain_index::{RankedItemId, StatementTail};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::space_stats::IndexEstimate;
use brain_metadata::tables::lexical_postings::{
    MemoryCandidateQuery, MemoryCandidateQueryError, MemoryCandidateReader,
};
use brain_metadata::tables::memory::MemoryMetadata;
use brain_planner::executor::statement_lanes::{
    statement_trace_lane, StatementExhaustion, StatementLane, StatementLanes, HYPE_LANE,
};
use brain_planner::executor::{
    execute_event_query, statement_vector_cue, EventIncompleteReason, EventOperatorError,
    EventOperatorOutcome, ExactRecallInputs, ExactRecallMetrics, FacetPredicate, HypeAdmission,
    IvfOffer, MatchFacet, PinnedRecordsSnapshot, PlannedSpaceRecall, PreparedVectorLane,
    QueryDeadline, QueryExecutionError, RecallLaneMetrics, RecallPlanning, RecallSnapshot,
    ResidentHypeScorer, ResidentRecallRead, ResidentSpaceRead, ResidentSpaceRecordsError,
    ResidentSpaceVectors, ResidentStatementVectorScorer, StatementVectorAdmission,
    StatementVectorWidth, VectorAccessCosts, VectorLaneOutcome, WeighingAccount,
};
use brain_planner::plan::recall::{
    CheckedProjection, EventDistinctProjection, EventOperand, EventOperation, EventOperator,
    ReadInstant, RecallTimeConstraint, SaidAtWindow, SlotRequest,
};
use brain_planner::query::{
    AccessStrategy, AnnTopK, BoundQuery, ClaimCell, ClaimLookup, Estimate, Filter, Fuse,
    GraphExpand, Hydrate, LexicalTopK, Limit, LogicalPlan, LogicalPlanError, OperatorBudget,
    OperatorMetrics, PhysicalPlan, PlannedRecall, QueryScope, RowPredicateSummary, ScopeScan,
    SpacePlanContext, SpaceStats, VectorAccess, VectorPath, VectorRegime, EXACT_RECALL_BUDGET,
    GRAPH_DEPTH, GRAPH_FANOUT,
};
use brain_planner::retrieval::fusion::FusedItem;
use brain_planner::retrieval::router::Retriever;
use brain_planner::PlannerConfig;
use brain_planner::{Precision, RecallEstimates, StatsDimension, StatsProvider};
use brain_protocol::envelope::request::{RecallRequest, RecallScopeWire};
use brain_protocol::envelope::response::{
    AnswerShapeWire, ClaimStateWire, ClaimView, EmptyReasonWire, MemoryResult, RankedItemKindWire,
    RecallResponseFrame, RecallTrace, RecallTraceAssembly, RecallTraceCandidate,
    RecallTraceCoverage, RecallTraceDiagnostics, RecallTraceDiskIvf, RecallTraceDropReason,
    RecallTraceDroppedId, RecallTraceEmbed, RecallTraceFilterChain, RecallTraceFusion,
    RecallTraceFusionItem, RecallTraceGap, RecallTraceIvfCacheTemperature, RecallTraceReadStrategy,
    RecallTraceRerank, RecallTraceResolution, RecallTraceResolutionOutcome, RecallTraceRetriever,
    RecallTraceRetrieverStatus, RecallTraceSpaceRead, RecallTraceStatementSource,
    RecallTraceVectorPath, RecallTraceVectorPlan, RecallTraceVectorRegime,
};
use brain_protocol::ops::memory::{
    validate_event_operator, validate_time_window, EventIncompleteReasonWire, EventOperandWire,
    EventOperatorWire, EventPageValueWire, EventProjectionWire, EventResultWire, EventValueWire,
    EventWitnessWire, EventWitnessesWire, RecallDegradedWire, RecallTraceLane, TraceSpan,
    EVENT_MAX_FILTERS_PER_KIND, EVENT_MAX_INTERSECT_OPERANDS, MAX_CHECKED_SOURCES,
};
use brain_protocol::{
    ExchangeMember, MemoryKindWire, MemoryLifecycleWire, MemoryListStateWire, RetrieverNameWire,
    ServerRequestId, Sets,
};

use brain_planner::resolution::{
    CellReading, DisplacingState, DropReason, EmptyReason, EvidenceGap, Shape, ShapeOutcome, Want,
};

use crate::context::OpsContext;
use crate::error::OpError;
use crate::handlers::forget::committed_restore_until;
use crate::handlers::memory_list::MemoryRowProjector;
use crate::handlers::{cursor::PageBudget, limits};
use crate::index::text_indexer::memory::memory_candidate_query;
use crate::memory_artifact::project_promoted_assertion;

pub use brain_planner::query::MAX_RECALL_RESULTS;

/// Server default applied when `max_results == 0`. A safety bound, never a
/// response size: the engine's own `passage_limit` bounds the `PASSAGES`
/// shape, and `max_results` can only narrow it. A value above
/// `passage_limit` therefore never binds.
pub const DEFAULT_RECALL_RESULTS: u32 = 50;

/// Maximum number of entries in a recall session filter.
pub const MAX_RECALL_FILTER_ENTRIES: usize = 1024;

/// Payload bytes a recall response keeps beyond its frame body, for the
/// response envelope: ids, the receipt's fixed-width counters and stage
/// timings, all far under this bound. The resident recall ceiling is held to
/// it, and the frame's sets fill the payload up to it.
pub const RECALL_ENVELOPE_RESERVE_BYTES: usize = 64 * 1024;

const EVENT_SCAN_ROWS: u64 = 4_096;
const EVENT_WORK: OperatorBudget = OperatorBudget::new(
    EVENT_SCAN_ROWS,
    EVENT_SCAN_ROWS,
    (brain_protocol::MAX_PAYLOAD_BYTES / 2) as u64,
    (EVENT_MAX_INTERSECT_OPERANDS * EVENT_MAX_FILTERS_PER_KIND) as u64,
);

/// An explicit operator validated for the exact-space RECALL path.
pub struct EventRecall {
    operator: EventOperator,
    page_size: usize,
}

type PreparedEventRecall<'a> = (EventRecall, Option<&'a [u8]>);

impl EventRecall {
    pub fn prepare(req: &RecallRequest) -> Result<Option<PreparedEventRecall<'_>>, OpError> {
        let Some(event) = &req.event_operator else {
            return Ok(None);
        };
        require_exact_recall_scope(req)?;
        validate_event_operator(req, MAX_RECALL_RESULTS).map_err(event_input_error)?;
        if !req.claims_cursor.is_empty() {
            return Err(OpError::InvalidRequest(
                "recall: claims_cursor needs want Set".into(),
            ));
        }
        let (operation, projection, page_size, cursor) = match event {
            EventOperatorWire::List {
                operand,
                projection,
                page_size,
                cursor,
            } => (
                EventOperation::List(event_operand(operand)?),
                projection,
                *page_size,
                cursor.as_ref(),
            ),
            EventOperatorWire::CountDistinct {
                operand,
                projection,
            } => (
                EventOperation::CountDistinct(event_operand(operand)?),
                projection,
                None,
                None,
            ),
            EventOperatorWire::Intersect {
                operands,
                projection,
                page_size,
                cursor,
            } => (
                EventOperation::Intersect(
                    operands
                        .iter()
                        .map(event_operand)
                        .collect::<Result<_, _>>()?,
                ),
                projection,
                *page_size,
                cursor.as_ref(),
            ),
            EventOperatorWire::TimeWindow {
                operand,
                interval,
                projection,
                page_size,
                cursor,
            } => (
                EventOperation::TimeWindow {
                    operand: event_operand(operand)?,
                    interval: *interval,
                },
                projection,
                *page_size,
                cursor.as_ref(),
            ),
        };
        let projection = match projection {
            EventProjectionWire::EventId {} => EventDistinctProjection::EventId,
            EventProjectionWire::Value { schema_type } => EventDistinctProjection::Value {
                schema_type: *schema_type,
            },
        };
        let operator = EventOperator::new(operation, projection).map_err(event_input_error)?;
        let page_size = page_size.unwrap_or(DEFAULT_RECALL_RESULTS) as usize;
        Ok(Some((
            Self {
                operator,
                page_size,
            },
            cursor.map(AsRef::as_ref),
        )))
    }

    /// Bind continuation to the normalized operands, projection and window.
    pub fn digest(&self) -> [u8; 32] {
        let mut digest = blake3::Hasher::new();
        digest.update(b"brain-db:event-operator");
        let operands = match self.operator.operation() {
            EventOperation::List(operand) => {
                digest.update(&[0]);
                std::slice::from_ref(operand)
            }
            EventOperation::CountDistinct(operand) => {
                digest.update(&[1]);
                std::slice::from_ref(operand)
            }
            EventOperation::Intersect(operands) => {
                digest.update(&[2]);
                operands.as_slice()
            }
            EventOperation::TimeWindow { operand, interval } => {
                digest.update(&[3]);
                digest.update(&interval.start_unix_nanos().to_be_bytes());
                digest.update(&interval.end_unix_nanos().to_be_bytes());
                std::slice::from_ref(operand)
            }
        };
        match self.operator.projection() {
            EventDistinctProjection::EventId => digest.update(&[0]),
            EventDistinctProjection::Value { schema_type: None } => digest.update(&[1]),
            EventDistinctProjection::Value {
                schema_type: Some(id),
            } => {
                digest.update(&[2]);
                digest.update(&id.raw().to_be_bytes())
            }
        };
        digest.update(&[operands.len() as u8]);
        for operand in operands {
            digest.update(&[operand.entities().len() as u8]);
            for entity in operand.entities() {
                digest.update(&entity.to_bytes());
            }
            digest.update(&[operand.predicates().len() as u8]);
            for predicate in operand.predicates() {
                digest.update(&predicate.raw().to_be_bytes());
            }
        }
        *digest.finalize().as_bytes()
    }

    pub fn execute(
        self,
        pinned: &ResidentRecallRead<'_>,
        scope: QueryScope,
        after: Option<&EventDistinctKey>,
        visible: impl FnMut(
            &brain_metadata::EventPosting,
            Option<brain_metadata::EventTimeSource>,
        ) -> Result<bool, OpError>,
    ) -> Result<EventRecallOutcome, OpError> {
        if EXACT_RECALL_BUDGET.admit(&[EVENT_WORK]).is_err() {
            return Ok(EventRecallOutcome::incomplete(
                EventIncompleteReasonWire::WorkBudgetExhausted,
            ));
        }
        let mut fill = PageBudget::for_response(self.page_size).start();
        let mut encoded = Vec::new();
        let mut projection_failure = None;
        let outcome = execute_event_query(
            pinned,
            scope,
            &self.operator,
            after,
            EVENT_WORK,
            visible,
            |row| {
                let projected = (|| {
                    let value = event_page_value(row.key().clone(), row.witnesses())?;
                    encoded.clear();
                    ciborium::into_writer(&value, &mut encoded)
                        .map_err(|error| OpError::Internal(format!("event row encoding: {error}")))
                })();
                match projected {
                    Ok(()) => fill.admit_bounded(encoded.len()),
                    Err(error) => {
                        projection_failure = Some(error);
                        false
                    }
                }
            },
        )
        .map_err(event_execution_error)?;
        if let Some(error) = projection_failure {
            return Err(error);
        }
        EventRecallOutcome::project(outcome)
    }
}

pub struct EventRecallOutcome(EventRecallCompletion);

enum EventRecallCompletion {
    Page {
        values: Vec<EventPageValueWire>,
        next_after: Option<EventDistinctKey>,
    },
    Terminal(EventResultWire),
}

impl EventRecallOutcome {
    fn project(outcome: EventOperatorOutcome) -> Result<Self, OpError> {
        match outcome {
            EventOperatorOutcome::CompletePage { values, next_after } => {
                let values = values
                    .into_iter()
                    .map(|row| {
                        let (key, witnesses) = row.into_parts();
                        event_page_value(key, &witnesses)
                    })
                    .collect::<Result<_, _>>()?;
                Ok(Self(EventRecallCompletion::Page { values, next_after }))
            }
            EventOperatorOutcome::CompleteCount {
                total,
                witnesses,
                more_witnesses,
            } => Ok(Self(EventRecallCompletion::Terminal(
                EventResultWire::CompleteCount {
                    total,
                    witnesses: event_witnesses(&witnesses)?,
                    more_witnesses,
                },
            ))),
            EventOperatorOutcome::Incomplete(reason) => {
                let reason = match reason {
                    EventIncompleteReason::WorkBudgetExhausted => {
                        EventIncompleteReasonWire::WorkBudgetExhausted
                    }
                    EventIncompleteReason::DeadlineExceeded => {
                        EventIncompleteReasonWire::DeadlineExceeded
                    }
                    EventIncompleteReason::PageBudgetExhausted => {
                        EventIncompleteReasonWire::PageBudgetExhausted
                    }
                };
                Ok(Self::incomplete(reason))
            }
        }
    }

    pub fn incomplete(reason: EventIncompleteReasonWire) -> Self {
        Self(EventRecallCompletion::Terminal(
            EventResultWire::Incomplete { reason },
        ))
    }

    pub fn respond(
        self,
        release: impl FnOnce(Option<EventDistinctKey>) -> Result<Option<Vec<u8>>, OpError>,
    ) -> Result<RecallResponseFrame, OpError> {
        let result = match self.0 {
            EventRecallCompletion::Page { values, next_after } => EventResultWire::CompletePage {
                values,
                next_cursor: release(next_after)?.map(Into::into),
            },
            EventRecallCompletion::Terminal(result) => {
                release(None)?;
                result
            }
        };
        Ok(RecallResponseFrame::for_event(result, None))
    }
}

fn event_operand(operand: &EventOperandWire) -> Result<EventOperand, OpError> {
    EventOperand::new(
        operand.entity_ids().collect(),
        operand.predicate_ids().to_vec(),
    )
    .map_err(event_input_error)
}

fn event_input_error(error: brain_core::Error) -> OpError {
    match error {
        brain_core::Error::InvalidArgument(message) => OpError::InvalidRequest(message),
        error => OpError::Internal(error.to_string()),
    }
}

fn event_execution_error(error: EventOperatorError<OpError>) -> OpError {
    match error {
        EventOperatorError::InvalidContinuation => {
            OpError::InvalidRequest("event cursor is invalid or stale".into())
        }
        EventOperatorError::Interrupted(cause) => OpError::RecallInterrupted(cause),
        EventOperatorError::Visibility(cause) => cause,
        fault => OpError::Internal(format!("event query: {fault}")),
    }
}

fn event_page_value(
    key: EventDistinctKey,
    witnesses: &[brain_metadata::EventWitness],
) -> Result<EventPageValueWire, OpError> {
    let value = match key {
        EventDistinctKey::EventId(id) => EventValueWire::EventId {
            event_id: id.to_bytes(),
        },
        EventDistinctKey::Value(key) => match StatementObject::from(key) {
            StatementObject::Entity(entity_id) => EventValueWire::Entity {
                entity_id: entity_id.into(),
            },
            StatementObject::Value(value) => EventValueWire::Scalar {
                value: brain_protocol::statement_value_to_wire(&value),
            },
            _ => return Err(OpError::Internal("invalid stored event value".into())),
        },
    };
    EventPageValueWire::new(value, event_witnesses(witnesses)?)
        .map_err(|error| OpError::Internal(error.to_string()))
}

fn event_witnesses(
    witnesses: &[brain_metadata::EventWitness],
) -> Result<EventWitnessesWire, OpError> {
    let witnesses = witnesses
        .iter()
        .map(|witness| {
            let span = TraceSpan::new(witness.start(), witness.end())
                .map_err(|error| OpError::Internal(error.to_string()))?;
            Ok(EventWitnessWire {
                memory_id: witness.memory().raw(),
                span,
            })
        })
        .collect::<Result<Vec<_>, OpError>>()?;
    EventWitnessesWire::try_from(witnesses).map_err(|error| OpError::Internal(error.to_string()))
}

/// A claim request: the caller-declared cell, the claim shape asked for and,
/// for a paged `SET`, where the previous page ended.
#[derive(Debug)]
struct ClaimRequest {
    cell: ClaimCell,
    want: Want,
    after: Option<ClaimCursor>,
}

/// Position in a paged `SET` answer, bound to the generation that issued it.
///
/// Wire form: the generation UUID followed by the last emitted statement ID. Statement ids are ordered, so a position survives
/// writes between two pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClaimCursor {
    generation: uuid::Uuid,
    last: [u8; 16],
}

impl ClaimCursor {
    const LEN: usize = 16 + 16;

    fn new(generation: uuid::Uuid, last: [u8; 16]) -> Self {
        Self { generation, last }
    }

    fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::LEN);
        bytes.extend_from_slice(self.generation.as_bytes());
        bytes.extend_from_slice(&self.last);
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, OpError> {
        let malformed = || OpError::InvalidRequest("recall: claims_cursor is malformed".into());
        if bytes.len() != Self::LEN {
            return Err(malformed());
        }
        let generation = <[u8; 16]>::try_from(&bytes[..16]).map_err(|_| malformed())?;
        let last = <[u8; 16]>::try_from(&bytes[16..]).map_err(|_| malformed())?;
        Ok(Self {
            generation: uuid::Uuid::from_bytes(generation),
            last,
        })
    }

    fn require_generation(&self, identity: brain_storage::SpaceIdentity) -> Result<(), OpError> {
        if self.generation == identity.generation() {
            return Ok(());
        }
        Err(OpError::InvalidRequest(
            "recall: claims_cursor belongs to another generation of this space".into(),
        ))
    }
}

/// A recalled memory's attachments as the wire carries them, in the order
/// they were supplied.
fn described(
    attachments: Vec<brain_core::nodes::Attachment>,
) -> Vec<brain_protocol::ops::assertion_read::AttachmentView> {
    attachments.iter().map(Into::into).collect()
}

fn require_exact_recall_scope(req: &RecallRequest) -> Result<(), OpError> {
    if req.scope != RecallScopeWire::Space {
        return Err(OpError::InvalidRequest(
            "recall requires exactly one space".into(),
        ));
    }
    Ok(())
}

fn checked_projection(want: Option<brain_protocol::WantWire>) -> Option<CheckedProjection> {
    match want? {
        brain_protocol::WantWire::Checked => Some(CheckedProjection::Value),
        brain_protocol::WantWire::CheckedList => Some(CheckedProjection::List),
        brain_protocol::WantWire::CheckedCount => Some(CheckedProjection::Count),
        _ => None,
    }
}

/// Validates the exact-space shape of a recall and extracts its claim request.
///
/// A claim request is addressed only by `resolved_cell`; the cue and
/// `subject_name` never name a cell. `want` omitted or `Passages` is a passage
/// recall; `Singular` and `Set` need an addressed cell; `claims_cursor` pages a
/// `Set`. Every other combination is refused naming the field.
fn refuse_unsupported_resident_recall(
    req: &mut RecallRequest,
) -> Result<Option<ClaimRequest>, OpError> {
    require_exact_recall_scope(req)?;
    if req.event_operator.is_some() {
        return Err(OpError::InvalidRequest(
            "event_operator requires event recall dispatch".into(),
        ));
    }
    validate_time_window(req).map_err(event_input_error)?;
    req.session_filter = req
        .session_filter
        .take()
        .filter(|sessions| !sessions.is_empty());
    let addressed = req
        .resolved_cell
        .as_ref()
        .is_some_and(brain_protocol::ResolvedCell::addresses_a_cell);
    normalize_recall(req, addressed)?;
    if checked_projection(req.want).is_some() {
        if req.resolved_cell.is_some() {
            return Err(OpError::InvalidRequest(
                "recall: checked projections cannot use resolved_cell".into(),
            ));
        }
        if !req.claims_cursor.is_empty() {
            return Err(OpError::InvalidRequest(
                "recall: checked projections cannot use claims_cursor".into(),
            ));
        }
        req.max_results = req.max_results.min(MAX_CHECKED_SOURCES as u32);
        return Ok(None);
    }
    let want = match req.want {
        None | Some(brain_protocol::WantWire::Passages) => None,
        Some(brain_protocol::WantWire::Singular) => Some(Want::Singular),
        Some(brain_protocol::WantWire::Set) => Some(Want::Set),
        Some(other) => {
            return Err(OpError::InvalidRequest(format!(
                "recall: want {other:?} is not served by space recall; \
                 ask Singular or Set with resolved_cell, or Passages"
            )));
        }
    };
    let Some(want) = want else {
        if req.resolved_cell.is_some() {
            return Err(OpError::InvalidRequest(
                "recall: resolved_cell needs want Singular or Set".into(),
            ));
        }
        if !req.claims_cursor.is_empty() {
            return Err(OpError::InvalidRequest(
                "recall: claims_cursor needs want Set".into(),
            ));
        }
        return Ok(None);
    };
    let Some(cell) = req.resolved_cell.as_ref().filter(|_| addressed) else {
        return Err(OpError::InvalidRequest(format!(
            "recall: resolved_cell must address a cell (subject and predicate) for want {want:?}"
        )));
    };
    let cell = ClaimCell::new(cell.subject, &cell.predicate)
        .map_err(|error| OpError::InvalidRequest(format!("recall: resolved_cell {error}")))?;
    let after = if req.claims_cursor.is_empty() {
        None
    } else if want == Want::Set {
        Some(ClaimCursor::decode(&req.claims_cursor)?)
    } else {
        return Err(OpError::InvalidRequest(
            "recall: claims_cursor needs want Set".into(),
        ));
    };
    Ok(Some(ClaimRequest { cell, want, after }))
}

fn has_memory_filters(req: &RecallRequest) -> bool {
    !req.kinds.is_empty()
        || req.speaker.is_some()
        || req.entity.is_some()
        || req.state != MemoryListStateWire::Current
}

fn row_matches_memory_filters(
    req: &RecallRequest,
    row: &MemoryMetadata,
    now: u64,
    grace: ForgetGrace,
) -> bool {
    let state_matches = match req.state {
        MemoryListStateWire::Current => row.is_active() && row.superseded_by().is_none(),
        MemoryListStateWire::Superseded => row.is_active() && row.superseded_by().is_some(),
        MemoryListStateWire::Forgotten => {
            committed_restore_until(row, grace).is_some_and(|deadline| now < deadline)
        }
    };
    state_matches
        && !row.is_hard_forgotten()
        && (req.kinds.is_empty()
            || row
                .kind()
                .is_ok_and(|kind| req.kinds.contains(&MemoryKindWire::from(kind))))
}

fn recall_candidate_query(req: &RecallRequest) -> Result<MemoryCandidateQuery, OpError> {
    if req.entity == Some([0; 16]) {
        return Err(OpError::InvalidField {
            field: "entity".into(),
            expected: None,
            actual: None,
            reason: "entity id must be nonzero".into(),
        });
    }
    memory_candidate_query(
        None,
        req.speaker.as_deref(),
        req.entity.map(brain_core::EntityId::from_bytes),
    )
    .map_err(|error| OpError::InvalidField {
        field: match error {
            MemoryCandidateQueryError::InvalidSpeaker => "speaker",
            MemoryCandidateQueryError::EmptyLiteral | MemoryCandidateQueryError::LiteralTooLong => {
                "cue_text"
            }
        }
        .into(),
        expected: None,
        actual: None,
        reason: error.to_string(),
    })
}

fn bind_resident_recall(
    req: &RecallRequest,
    vector_dimension: Option<usize>,
    identity: brain_storage::SpaceIdentity,
    deadline: Instant,
) -> Result<(BoundQuery, LogicalPlan), OpError> {
    let row_predicate = if has_memory_filters(req)
        || req.salience_floor > 0.0
        || req.age_bound_unix_nanos.is_some()
        || req.as_of_record_time_unix_nanos.is_some()
        || req.session_filter.is_some()
    {
        RowPredicateSummary::Filtered
    } else {
        RowPredicateSummary::Unfiltered
    };
    let bound = BoundQuery::new(
        QueryScope::from_authorized(identity),
        (!req.cue_text.is_empty()).then_some(req.cue_text.as_str()),
        vector_dimension,
        row_predicate,
        req.max_results as usize,
        deadline,
    )
    .map_err(|error| OpError::InvalidRequest(error.to_string()))?;

    let plan = resident_recall_plan(
        &bound,
        req.include_edges,
        req.include_graph,
        req.txn_id.is_some(),
    )
    .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
    Ok((bound, plan))
}

fn resident_recall_plan(
    bound: &BoundQuery,
    include_edges: bool,
    include_graph: bool,
    include_txn_overlay: bool,
) -> Result<LogicalPlan, LogicalPlanError> {
    let limit = bound.limit().get();
    let filter_lane = |lane| {
        if bound.row_predicate() == RowPredicateSummary::Filtered {
            Filter::new(lane, bound.row_predicate()).map(LogicalPlan::Filter)
        } else {
            Ok(lane)
        }
    };
    let direct_lanes = || -> Result<Vec<LogicalPlan>, LogicalPlanError> {
        let mut lanes = Vec::new();
        if let Some(dimension) = bound.vector_dimension() {
            let ann = AnnTopK::new(bound, dimension, limit)?;
            lanes.push(filter_lane(LogicalPlan::AnnTopK(ann))?);
        }
        if bound.has_cue() {
            let lexical = LexicalTopK::new(bound, limit)?;
            lanes.push(filter_lane(LogicalPlan::LexicalTopK(lexical))?);
        }
        Ok(lanes)
    };
    let mut lanes = direct_lanes()?;
    if lanes.is_empty() {
        // Without a retrieval lane, no row can enter the candidate set.
        let scan = LogicalPlan::ScopeScan(ScopeScan::new(bound)?);
        let empty = Filter::new(scan, RowPredicateSummary::Contradictory)?;
        return Ok(LogicalPlan::Filter(empty).rewrite(std::num::NonZeroUsize::MIN));
    }

    if include_graph {
        // The graph lane expands from the direct lanes' fused hits, one hop.
        let seeds = LogicalPlan::Fuse(Fuse::new(direct_lanes()?)?);
        let graph = GraphExpand::new(seeds, GRAPH_DEPTH, GRAPH_FANOUT)?;
        lanes.push(LogicalPlan::GraphExpand(graph));
    }
    let fused = LogicalPlan::Fuse(Fuse::new(lanes)?);
    let ranked = if include_txn_overlay {
        LogicalPlan::TxnOverlay(brain_planner::query::TxnOverlay::new(fused)?)
    } else {
        fused
    };
    let limited = LogicalPlan::Limit(Limit::new(ranked, limit)?);
    Ok(LogicalPlan::Hydrate(Hydrate::new(limited, include_edges)?))
}

/// A passage query normalized for the exact space read owner.
pub struct ResidentRecall {
    request: RecallRequest,
    claim: Option<ClaimRequest>,
    query_vector: Option<([u8; 16], [f32; brain_embed::VECTOR_DIM])>,
    cue_embed: CueEmbedReport,
    statement_retriever: Option<Arc<dyn brain_index::LexicalRetriever>>,
    statement_lanes: StatementLanes<'static>,
    occurrence_names: Option<Arc<brain_metadata::GenerationReadKeys>>,
    /// The statement documents published when the recall's snapshot opened.
    published_statements: Option<brain_index::PublishedStatements>,
    statement_vectors: Option<(Arc<ResidentSpaceVectors>, StatementVectorWidth)>,
    /// The space's answered questions, kept when the question lane was
    /// admitted; a passage recall measures its relevance populations from them.
    answered_questions: Option<(Arc<ResidentSpaceVectors>, StatementVectorWidth)>,
    /// The space's memory vectors and the shard's measured lane costs; without them the
    /// memory-vector lane is planned as an exact scan to the request deadline.
    memory_access: Option<(Arc<ResidentSpaceVectors>, Arc<VectorAccessCosts>)>,
    /// The disk IVF view the caller probes when the plan chooses it.
    ivf_offer: Option<IvfOffer>,
    planner_config: PlannerConfig,
    trace_identity: Option<(&'static str, ServerRequestId)>,
    proof_authorization: [u8; 32],
    /// When preparation began; a served recall's latency runs from here.
    started: Instant,
    metrics: Arc<crate::QueryMetrics>,
}

/// A recall ready to open its snapshot and carry out the chosen vector path.
pub struct PlannedResidentRecall {
    recall: ResidentRecall,
    planned: PlannedSpaceRecall,
    plan_end: Instant,
    read_at: u64,
    fusion_k: Option<std::num::NonZeroU32>,
    facet: Option<FacetPredicate>,
    txn_context: Option<RecallTxnContext>,
}

/// Cue preparation for recall's semantic lane, as its trace reports it.
#[derive(Clone, Copy, Debug, Default)]
struct CueEmbedReport {
    /// Wall time of cue lookup, or zero on an untraced recall.
    ms: f64,
    hedge: crate::HedgeOutcome,
    /// The cue was not embedded, so the answer was read without the
    /// semantic lane.
    semantic_unavailable: bool,
}

#[derive(Clone, Copy)]
enum SemanticInput {
    Present,
    Absent,
    Deferred,
}

struct RecallPlanningInput<'a> {
    request: &'a RecallRequest,
    claim: Option<&'a ClaimRequest>,
    config: &'a PlannerConfig,
    slots: Option<(ReadInstant, Option<Duration>)>,
}

impl RecallPlanningInput<'_> {
    fn lower(
        &self,
        semantic: SemanticInput,
        identity: brain_storage::SpaceIdentity,
        deadline: Instant,
        stats: SpaceStats,
    ) -> Result<PlannedRecall, OpError> {
        let req = self.request;
        let (bound, logical, lookup) =
            resident_recall_binding(req, self.claim, semantic, identity, deadline)?;
        let context = recall_plan_context(self.config, stats);
        match self.slots {
            Some((reference, estimate)) => {
                let slots = SlotRequest::new(bound.scope(), req.cue_text.clone(), reference)
                    .with_subject_hint(req.subject_name.clone())
                    .with_time(RecallTimeConstraint {
                        event_from_unix_nanos: req.age_bound_unix_nanos,
                        record_as_of_unix_nanos: req.as_of_record_time_unix_nanos,
                    });
                Ok(PhysicalPlan::lower_exact_recall_planned_with_slots(
                    &bound,
                    &logical,
                    lookup.as_ref(),
                    &context,
                    slots,
                    estimate,
                )?)
            }
            None => lower_resident_recall(&bound, &logical, lookup.as_ref(), &context),
        }
    }

    fn explain(
        &self,
        identity: brain_storage::SpaceIdentity,
        deadline: Instant,
        stats: SpaceStats,
    ) -> Result<(PlannedRecall, brain_protocol::QueryExplainResponse), OpError> {
        let known = self.lower(SemanticInput::Absent, identity, deadline, stats)?;
        let deferred = if self.request.cue_text.is_empty() {
            None
        } else {
            Some(self.lower(SemanticInput::Deferred, identity, deadline, stats)?)
        };
        let response = brain_protocol::QueryExplainResponse {
            plan_text: known.explain_planned(deferred.as_ref(), &stats),
            estimated_cost_ms: known.estimated_cost_ms(),
        };
        Ok((deferred.unwrap_or(known), response))
    }
}

#[cfg(test)]
fn exact_resident_recall_plan(
    req: &RecallRequest,
    claim: Option<&ClaimRequest>,
    semantic: SemanticInput,
    identity: brain_storage::SpaceIdentity,
    context: &SpacePlanContext<'_>,
    deadline: Instant,
) -> Result<(std::num::NonZeroUsize, PlannedRecall), OpError> {
    let planned = RecallPlanningInput {
        request: req,
        claim,
        config: context.config(),
        slots: None,
    }
    .lower(semantic, identity, deadline, *context.stats())?;
    Ok((planned.bound().limit(), planned))
}

fn resident_recall_binding(
    req: &RecallRequest,
    claim: Option<&ClaimRequest>,
    semantic: SemanticInput,
    identity: brain_storage::SpaceIdentity,
    deadline: Instant,
) -> Result<(BoundQuery, LogicalPlan, Option<ClaimLookup>), OpError> {
    let dimension = match semantic {
        SemanticInput::Present | SemanticInput::Deferred => Some(brain_embed::VECTOR_DIM),
        SemanticInput::Absent => None,
    };
    let (bound, logical) = bind_resident_recall(req, dimension, identity, deadline)?;
    if let Some(after) = claim.and_then(|claim| claim.after.as_ref()) {
        after.require_generation(identity)?;
    }
    let lookup = claim
        .map(|claim| {
            ClaimLookup::new(&bound, claim.cell.clone())
                .map_err(|error| OpError::InvalidRequest(format!("recall: {error}")))
        })
        .transpose()?;
    Ok((bound, logical, lookup))
}

/// The space's memory vectors and the shard's measured memory-vector lane costs, from which
/// QUERY_EXPLAIN plans the lane's access path as RECALL does.
#[derive(Clone, Copy)]
pub struct MemoryVectorAccess<'a> {
    vectors: &'a ResidentSpaceVectors,
    costs: &'a VectorAccessCosts,
    ivf: Option<&'a IvfOffer>,
}

impl<'a> MemoryVectorAccess<'a> {
    #[must_use]
    pub fn new(vectors: &'a ResidentSpaceVectors, costs: &'a VectorAccessCosts) -> Self {
        Self {
            vectors,
            costs,
            ivf: None,
        }
    }

    /// Plans with `offer`'s disk IVF view, as RECALL does when it can probe it.
    #[must_use]
    pub fn with_ivf_offer(self, offer: &'a IvfOffer) -> Self {
        Self {
            ivf: Some(offer),
            ..self
        }
    }
}

/// Inspect the supported RECALL subset with the same planning statistics and
/// vector pin used to choose an executable recall plan.
pub fn inspect_resident_recall(
    mut req: RecallRequest,
    resident: &ResidentSpaceRead,
    memory: Option<MemoryVectorAccess<'_>>,
    deadline: &QueryDeadline,
    config: &PlannerConfig,
) -> Result<brain_protocol::QueryExplainResponse, OpError> {
    let claim = refuse_unsupported_resident_recall(&mut req)?;
    let identity = resident.identity();
    let planning = RecallPlanningInput {
        request: &req,
        claim: claim.as_ref(),
        config,
        slots: Some((
            ReadInstant::at_unix_nanos(crate::clock::now_unix_nanos()),
            memory.and_then(|access| access.costs.bind_estimate()),
        )),
    };
    let mut inputs = ExactRecallInputs::new(&req.cue_text, None, req.confidence_threshold);
    if let Some(memory) = memory {
        inputs = inputs.with_memory_access(memory.vectors, memory.costs);
        if let Some(offer) = memory.ivf {
            inputs = inputs.with_ivf_offer(offer);
        }
    }
    if let Some(facet) = vector_match_facet(&req, resident, false) {
        inputs = inputs.with_vector_match_facet(facet);
    }
    let mut response = None;
    resident.plan_recall(
        deadline,
        &inputs,
        (
            |stats| {
                let (plan, explained) = planning.explain(identity, deadline.expires_at(), stats)?;
                response = Some(explained);
                Ok(plan)
            },
            |error| resident_recall_execution_error(identity, error),
        ),
    )?;
    Ok(response.expect("successful planning returns an explanation"))
}

#[cfg(test)]
fn explain_resident_recall(
    req: RecallRequest,
    identity: brain_storage::SpaceIdentity,
    stats: SpaceStats,
    deadline: Instant,
) -> Result<brain_protocol::QueryExplainResponse, OpError> {
    explain_resident_recall_with_stats(req, identity, deadline, |_| Ok(stats))
}

#[cfg(test)]
fn explain_resident_recall_with_stats(
    mut req: RecallRequest,
    identity: brain_storage::SpaceIdentity,
    deadline: Instant,
    planning_stats: impl FnOnce(&str) -> Result<SpaceStats, OpError>,
) -> Result<brain_protocol::QueryExplainResponse, OpError> {
    let claim = refuse_unsupported_resident_recall(&mut req)?;
    let stats = planning_stats(&req.cue_text)?;
    RecallPlanningInput {
        request: &req,
        claim: claim.as_ref(),
        config: &PlannerConfig::default(),
        slots: None,
    }
    .explain(identity, deadline, stats)
    .map(|(_, response)| response)
}

#[cfg(test)]
fn resident_recall_stats(resident: &ResidentSpaceRead, cue: &str) -> Result<SpaceStats, OpError> {
    resident
        .planning_stats(cue)
        .map_err(|cause| OpError::space_records(cause, OpError::RecallRecords))
}

struct ResidentRecallStats<'a>(&'a SpaceStats);

impl StatsProvider for ResidentRecallStats<'_> {
    fn precision(&self, dimension: StatsDimension) -> Precision {
        match dimension {
            StatsDimension::Rows => self
                .0
                .rows()
                .map_or(Precision::Unknown, Precision::Estimated),
            StatsDimension::LexicalPostings => self
                .0
                .lexical_postings()
                .map_or(Precision::Unknown, Precision::Estimated),
        }
    }
}

/// What planning one exact recall reads: the planner's cost budget, the space's
/// statistics and the exact-recall envelope.
fn recall_plan_context(config: &PlannerConfig, stats: SpaceStats) -> SpacePlanContext<'_> {
    SpacePlanContext::new(config, stats, EXACT_RECALL_BUDGET)
}

/// Authorized transaction context used to attach its bounded read overlay.
pub struct RecallTxnContext {
    txn_id: [u8; 16],
    authority: crate::handlers::txn::TxnAuthority,
    store: Arc<crate::TxnStore>,
}

impl RecallTxnContext {
    #[must_use]
    pub fn new(
        txn_id: [u8; 16],
        authority: crate::handlers::txn::TxnAuthority,
        store: Arc<crate::TxnStore>,
    ) -> Self {
        Self {
            txn_id,
            authority,
            store,
        }
    }
}

fn lower_resident_recall(
    bound: &BoundQuery,
    logical: &LogicalPlan,
    claim: Option<&ClaimLookup>,
    context: &SpacePlanContext<'_>,
) -> Result<PlannedRecall, OpError> {
    PhysicalPlan::lower_exact_recall_planned(bound, logical, claim, context).map_err(OpError::from)
}

fn resident_recall_execution_error(
    scope: brain_storage::SpaceIdentity,
    error: QueryExecutionError,
) -> OpError {
    match error {
        QueryExecutionError::Interrupted(cause) => OpError::RecallInterrupted(cause),
        QueryExecutionError::ScopeMismatch => OpError::RecallInvariant {
            scope: Box::new(scope),
            source: error,
        },
        QueryExecutionError::InvalidRecallPlan | QueryExecutionError::Budget(_) => {
            OpError::RecallPlan(error)
        }
        QueryExecutionError::Records(cause @ ResidentSpaceRecordsError::SearchBudget { .. }) => {
            OpError::RecallQuota(cause)
        }
        QueryExecutionError::Records(cause) if cause.is_internal_fault() => {
            tracing::error!(
                namespace = %scope.namespace(),
                space = %scope.space().0,
                cause = %cause,
                "resident recall met an internal vocabulary fault"
            );
            OpError::RecallInvariant {
                scope: Box::new(scope),
                source: QueryExecutionError::Records(cause),
            }
        }
        QueryExecutionError::Records(cause) => {
            OpError::space_records(cause, OpError::RecallRecords)
        }
    }
}

/// The counted facet that bounds the vector predicate: the whole predicate when it is
/// the request's only filter, otherwise one conjunct of it.
fn vector_match_facet(
    req: &RecallRequest,
    resident: &ResidentSpaceRead,
    in_transaction: bool,
) -> Option<FacetPredicate> {
    let kinds = || {
        MatchFacet::Kinds(
            req.kinds
                .iter()
                .copied()
                .map(brain_core::MemoryKind::from)
                .collect(),
        )
    };
    if req.state == MemoryListStateWire::Forgotten {
        return Some(FacetPredicate::OtherState(MatchFacet::Forgotten));
    }
    if req.state != MemoryListStateWire::Current {
        return (!req.kinds.is_empty()).then(|| FacetPredicate::OtherState(kinds()));
    }
    let speaker = req
        .speaker
        .as_deref()
        .and_then(|name| resident.speaker_match_facet(name));
    let session = match req.session_filter.as_deref() {
        Some([session]) => Some(MatchFacet::Session(brain_core::SessionId(*session))),
        _ => None,
    };
    let facet = speaker
        .or(session)
        .or_else(|| (!req.kinds.is_empty()).then(kinds))
        .or_else(|| {
            req.entity
                .map(|id| MatchFacet::Entity(brain_core::EntityId::from_bytes(id)))
        })?;
    let filters = [
        req.speaker.is_some(),
        req.session_filter.is_some(),
        !req.kinds.is_empty(),
        req.entity.is_some(),
        req.age_bound_unix_nanos.is_some(),
        req.as_of_record_time_unix_nanos.is_some(),
        req.salience_floor > 0.0,
        in_transaction,
    ];
    Some(
        if filters.into_iter().filter(|present| *present).count() == 1 {
            FacetPredicate::Whole(facet)
        } else {
            FacetPredicate::CurrentConjunct(facet)
        },
    )
}

impl ResidentRecall {
    /// The recall's page: the most results the shaped answer returns, and the depth a disk
    /// index build calibrates for. A disk probe keeps the vector lane's full
    /// [`VECTOR_CANDIDATES`](brain_planner::query::VECTOR_CANDIDATES), whatever the page.
    pub fn page_limit(&self) -> std::num::NonZeroUsize {
        let limit = match self.request.max_results {
            0 => DEFAULT_RECALL_RESULTS,
            limit => limit,
        };
        std::num::NonZeroUsize::new(limit as usize).unwrap_or(std::num::NonZeroUsize::MIN)
    }

    pub async fn prepare(
        mut req: RecallRequest,
        caller: &crate::RequestCaller,
        ctx: &OpsContext,
    ) -> Result<Self, OpError> {
        let started = Instant::now();
        caller.require(brain_metadata::api_keys::bits::RECALL, "RECALL")?;
        let claim = refuse_unsupported_resident_recall(&mut req)?;
        let (query_vector, cue_embed) = if !req.cue_text.is_empty() {
            // Credential resolution selects the caller's embedder and cache scope;
            // a cue embedded before in that scope is served from the cache.
            let embedder = crate::handlers::embed_credential::embedder_for(
                ctx,
                &caller.namespace,
                caller.space_id.into(),
                crate::handlers::embed_credential::EmbedUse::Read,
            )
            .await?;
            let embed_started = req.trace.then(Instant::now);
            let embed =
                crate::embed_query_hedged(&embedder, &req.cue_text, ctx.query_embed_hedge()).await;
            ctx.query_metrics.record_embed_hedge(embed.outcome);
            tracing::debug!(
                target: "brain_ops::recall",
                hedge = embed.outcome.label(),
                hedge_delay_ms = ctx.query_embed_hedge().millis(),
                "query cue embedded"
            );
            let query_vector = query_vector_or_report(embed.result)?
                .map(|vector| (embedder.fingerprint(), vector));
            let report = CueEmbedReport {
                ms: elapsed_ms(embed_started),
                hedge: embed.outcome,
                semantic_unavailable: query_vector.is_none(),
            };
            (query_vector, report)
        } else {
            (None, CueEmbedReport::default())
        };
        let key = caller.key_id().map_or([0; 16], |key| *key.as_bytes());
        let actor = caller
            .delegated_subject
            .map_or(caller.user_id, brain_core::SubjectId::to_bytes);
        let mut proof_authorization = [0; 32];
        proof_authorization[..key.len()].copy_from_slice(&key);
        proof_authorization[key.len()..].copy_from_slice(&actor);
        Ok(Self {
            request: req,
            claim,
            query_vector,
            cue_embed,
            statement_retriever: Some(Arc::clone(&ctx.lexical_retriever)),
            trace_identity: None,
            proof_authorization,
            occurrence_names: None,
            published_statements: None,
            statement_vectors: None,
            answered_questions: None,
            memory_access: None,
            ivf_offer: None,
            statement_lanes: StatementLanes::default(),
            planner_config: ctx.planner_ctx.config,
            started,
            metrics: Arc::clone(&ctx.query_metrics),
        })
    }

    pub fn with_occurrence_names(mut self, keys: Arc<brain_metadata::GenerationReadKeys>) -> Self {
        self.occurrence_names = Some(keys);
        self
    }

    /// Open the recall's records snapshot with `open`, and pin beside it the
    /// statement documents published when it opened. The statement lanes
    /// search exactly those documents and the snapshot's pending changes, so
    /// a publication that lands while the recall runs never changes their
    /// candidates, scores or order.
    pub fn open_with_published_statements<T>(
        &mut self,
        resident: &ResidentSpaceRead,
        mut open: impl FnMut() -> Result<T, OpError>,
    ) -> Result<T, OpError> {
        let Some(retriever) = self.statement_retriever.clone() else {
            return open();
        };
        let identity = resident.identity();
        let refused = |error: ResidentSpaceRecordsError| {
            resident_recall_execution_error(identity, error.into())
        };
        let generation = brain_index::LexicalGenerationIdentity::new(
            *identity.namespace().as_bytes(),
            *identity.space().0.as_bytes(),
            *identity.generation().as_bytes(),
        )
        .map_err(|error| refused(ResidentSpaceRecordsError::SearchIndex(error.to_string())))?;
        let scope = resident.scope();
        let mut opened = None;
        let published = retriever
            .published_statements(
                brain_index::SpaceAddress::new(scope.namespace(), scope.space()),
                generation,
                &mut || opened = Some(open()),
            )
            .map_err(|error| {
                refused(match error {
                    brain_index::LexicalError::Withdrawn { .. } => {
                        ResidentSpaceRecordsError::SearchWithdrawn(error)
                    }
                    error => ResidentSpaceRecordsError::PublishedStatements(error),
                })
            })?;
        let snapshot = opened.ok_or_else(|| {
            refused(ResidentSpaceRecordsError::SearchIndex(
                "statement publications opened no records snapshot".into(),
            ))
        })??;
        self.published_statements = Some(published);
        Ok(snapshot)
    }

    pub fn with_statement_search(
        mut self,
        retriever: Arc<dyn brain_index::LexicalRetriever>,
    ) -> Self {
        self.statement_retriever = Some(retriever);
        self
    }

    pub fn with_statement_lane(mut self, lane: StatementLane<'static>) -> Result<Self, OpError> {
        self.statement_lanes
            .add(lane)
            .map_err(OpError::RecallPlan)?;
        Ok(self)
    }

    /// Reuses the prepared cue without a provider call. Only an admitted vector
    /// lane shares the statement allowance. Register it after lexical and subject.
    pub fn with_statement_vectors(
        mut self,
        vectors: &Arc<ResidentSpaceVectors>,
        width: StatementVectorWidth,
    ) -> Result<(Self, StatementVectorAdmission), OpError> {
        let cue_model = self.query_vector.as_ref().map(|(model, _)| *model);
        match vectors.statements().admission(cue_model) {
            StatementVectorAdmission::Admitted => {
                let (_, query_vector) = self.query_vector.as_ref().expect("admitted implies a cue");
                let Some(cue) = statement_vector_cue(query_vector, width) else {
                    return Ok((self, StatementVectorAdmission::NoCue));
                };
                let scorer = ResidentStatementVectorScorer::new(
                    Arc::clone(vectors),
                    cue,
                    cue_model.expect("admitted implies a cue model"),
                );
                self.statement_vectors = Some((Arc::clone(vectors), width));
                let record_time = self.request.as_of_record_time_unix_nanos;
                let recall = self.with_statement_lane(StatementLane::owned(
                    Arc::new(scorer),
                    "statement_vector",
                    record_time,
                ))?;
                Ok((recall, StatementVectorAdmission::Admitted))
            }
            admission => Ok((self, admission)),
        }
    }

    /// Adds the answered-question lane (HyPE) over the same prepared cue.
    /// Register it after the statement vector lane.
    pub fn with_hype_vectors(
        mut self,
        vectors: &Arc<ResidentSpaceVectors>,
        width: StatementVectorWidth,
    ) -> Result<(Self, HypeAdmission), OpError> {
        let cue_model = self.query_vector.as_ref().map(|(model, _)| *model);
        match vectors.hype().admission(cue_model) {
            HypeAdmission::Admitted => {
                let (_, query_vector) = self.query_vector.as_ref().expect("admitted implies a cue");
                let Some(cue) = statement_vector_cue(query_vector, width) else {
                    return Ok((self, HypeAdmission::NoCue));
                };
                let scorer = ResidentHypeScorer::new(
                    Arc::clone(vectors),
                    cue,
                    cue_model.expect("admitted implies a cue model"),
                );
                self.answered_questions = Some((Arc::clone(vectors), width));
                let record_time = self.request.as_of_record_time_unix_nanos;
                let recall = self.with_statement_lane(StatementLane::owned(
                    Arc::new(scorer),
                    HYPE_LANE,
                    record_time,
                ))?;
                Ok((recall, HypeAdmission::Admitted))
            }
            admission => Ok((self, admission)),
        }
    }

    /// Plans the memory-vector lane from the index state of `vectors` and the shard's
    /// measured `costs`, and records what the lane it carried out cost into `costs`.
    #[must_use]
    pub fn with_memory_access(
        mut self,
        vectors: &Arc<ResidentSpaceVectors>,
        costs: &Arc<VectorAccessCosts>,
    ) -> Self {
        self.memory_access = Some((Arc::clone(vectors), Arc::clone(costs)));
        self
    }

    /// Offers the plan `offer`'s pinned disk IVF view. The caller must probe that view and
    /// pass the result to [`PlannedResidentRecall::execute_recorded`] when the plan's path
    /// is IVF.
    #[must_use]
    pub fn with_ivf_offer(mut self, offer: IvfOffer) -> Self {
        self.ivf_offer = Some(offer);
        self
    }

    pub fn with_trace_identity(mut self, build: &'static str, request: ServerRequestId) -> Self {
        if self.request.trace {
            self.trace_identity = Some((build, request));
        }
        self
    }

    /// Plans the recall from the space's published statistics.
    fn lower_plan(
        &self,
        identity: brain_storage::SpaceIdentity,
        deadline: &QueryDeadline,
        stats: SpaceStats,
        read_at: u64,
    ) -> Result<PlannedRecall, OpError> {
        let semantic = if self.query_vector.is_some() {
            SemanticInput::Present
        } else {
            SemanticInput::Absent
        };
        let planned = RecallPlanningInput {
            request: &self.request,
            claim: self.claim.as_ref(),
            config: &self.planner_config,
            slots: self.occurrence_names.as_ref().map(|_| {
                (
                    ReadInstant::at_unix_nanos(read_at),
                    self.memory_access
                        .as_ref()
                        .and_then(|(_, costs)| costs.bind_estimate()),
                )
            }),
        }
        .lower(semantic, identity, deadline.expires_at(), stats)?;
        let estimates = RecallEstimates::read(&ResidentRecallStats(&stats));
        let lexical_estimate = stats.lexical_estimate();
        let lexical_estimate_source = match lexical_estimate {
            IndexEstimate::Current(_) => "summary",
            _ if estimates.lexical_postings().value().is_some() => "rows_bound",
            _ => "unknown",
        };
        let vector_estimate = stats.vector_estimate();
        tracing::debug!(
            estimated_cost_ms = planned.estimated_cost_ms(),
            rows = estimates.rows().value(),
            rows_precision = estimates.rows().label(),
            lexical_postings = estimates.lexical_postings().value(),
            lexical_postings_precision = estimates.lexical_postings().label(),
            lexical_estimate_source,
            lexical_coverage = lexical_estimate.coverage(),
            lexical_through = lexical_estimate.through().map(|lsn| lsn.raw()),
            vector_rows = vector_estimate.current_rows(),
            vector_coverage = vector_estimate.coverage(),
            vector_through = vector_estimate.through().map(|lsn| lsn.raw()),
            vector_regime = planned
                .plan()
                .pipeline()
                .and_then(planned_vector_access)
                .map(|access| access.regime().name()),
            "recall planned"
        );
        Ok(planned)
    }

    fn recall_inputs(&self, facet: Option<FacetPredicate>) -> ExactRecallInputs<'_> {
        let req = &self.request;
        let mut inputs = ExactRecallInputs::new(
            &req.cue_text,
            self.query_vector
                .as_ref()
                .map(|(model, vector)| (*model, vector)),
            req.confidence_threshold,
        )
        .with_record_as_of(req.as_of_record_time_unix_nanos);
        if let Some(projection) = checked_projection(req.want) {
            inputs = inputs.with_checked_projection(projection);
        }
        if let Some((vectors, costs)) = &self.memory_access {
            inputs = inputs.with_memory_access(vectors, costs);
            if let Some(offer) = &self.ivf_offer {
                inputs = inputs.with_ivf_offer(offer);
            }
        }
        if req.state == MemoryListStateWire::Forgotten {
            inputs = inputs.with_restorable_tombstones();
        }
        if let Some(facet) = facet {
            inputs = inputs.with_vector_match_facet(facet);
        }
        inputs
    }

    /// Choose the recall plan before opening the records snapshot.
    pub fn plan(
        self,
        resident: &ResidentSpaceRead,
        deadline: &QueryDeadline,
        txn_context: Option<RecallTxnContext>,
    ) -> Result<PlannedResidentRecall, OpError> {
        let identity = resident.identity();
        if self
            .occurrence_names
            .as_ref()
            .is_some_and(|keys| keys.identity() != identity)
        {
            return Err(resident_recall_execution_error(
                identity,
                QueryExecutionError::ScopeMismatch,
            ));
        }
        let read_at = crate::clock::now_unix_nanos();
        let mut fusion_k = None;
        let facet = vector_match_facet(&self.request, resident, txn_context.is_some());
        let planned = resident.plan_recall(
            deadline,
            &self.recall_inputs(facet),
            (
                |stats| {
                    let plan = self.lower_plan(identity, deadline, stats, read_at)?;
                    fusion_k = plan.plan().pipeline().and_then(PhysicalPlan::fusion_k);
                    Ok(plan)
                },
                |error| resident_recall_execution_error(identity, error),
            ),
        )?;
        Ok(PlannedResidentRecall {
            recall: self,
            planned,
            plan_end: Instant::now(),
            read_at,
            fusion_k,
            facet,
            txn_context,
        })
    }

    pub fn execute<K: brain_metadata::SubjectDataKeys + Sync>(
        self,
        resident: &ResidentSpaceRead,
        deadline: QueryDeadline,
        txn_context: Option<RecallTxnContext>,
        keys: impl FnMut(Option<brain_core::SubjectId>) -> Result<K, brain_metadata::GenerationKeyError>,
    ) -> Result<RecallResponseFrame, OpError> {
        let mut planned = self.plan(resident, &deadline, txn_context)?;
        let open_error = |error: ResidentSpaceRecordsError| {
            resident_recall_execution_error(resident.identity(), error.into())
        };
        if let Some(read_keys) = planned.recall.occurrence_names.take() {
            let snapshot = planned
                .recall
                .open_with_published_statements(resident, || {
                    resident
                        .open_recall_snapshot(Arc::clone(&read_keys))
                        .map_err(open_error)
                })?;
            planned.execute_on_snapshot(
                resident,
                (snapshot.records(), Some(snapshot.keys())),
                None,
                deadline,
                keys,
                None,
            )
        } else {
            let snapshot = planned
                .recall
                .open_with_published_statements(resident, || {
                    resident.pin_snapshot().map_err(open_error)
                })?;
            planned.execute_on_snapshot(resident, (&snapshot, None), None, deadline, keys, None)
        }
    }
}

impl PlannedResidentRecall {
    pub fn vector_access(&self) -> Option<VectorAccess> {
        self.planned.vector_access()
    }

    /// The cue's embedding model and vector, absent for a recall without one.
    pub fn query_vector(&self) -> Option<([u8; 16], &[f32; brain_embed::VECTOR_DIM])> {
        self.recall
            .query_vector
            .as_ref()
            .map(|(model, vector)| (*model, vector))
    }

    /// The instant from which the planned vector lane's share is measured.
    pub fn vector_share_start(&self) -> Option<Instant> {
        self.planned.vector_share_start()
    }

    /// The recall's page: the most results the shaped answer returns. A disk probe keeps
    /// the vector lane's full
    /// [`VECTOR_CANDIDATES`](brain_planner::query::VECTOR_CANDIDATES), whatever the page.
    pub fn page_limit(&self) -> std::num::NonZeroUsize {
        self.recall.page_limit()
    }

    /// Whether the read admits restorable tombstones (a read of forgotten memories).
    pub fn restores_tombstones(&self) -> bool {
        self.recall.request.state == MemoryListStateWire::Forgotten
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_recorded<K: brain_metadata::SubjectDataKeys + Sync>(
        self,
        resident: &ResidentSpaceRead,
        snapshot: &RecallSnapshot<brain_metadata::GenerationReadKeys>,
        prepared: Option<PreparedVectorLane>,
        deadline: QueryDeadline,
        keys: impl FnMut(Option<brain_core::SubjectId>) -> Result<K, brain_metadata::GenerationKeyError>,
        stages: &mut ResidentRecallStages,
    ) -> Result<RecallResponseFrame, OpError> {
        self.execute_on_snapshot(
            resident,
            (snapshot.records(), Some(snapshot.keys())),
            prepared,
            deadline,
            keys,
            Some(stages),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_on_snapshot<K: brain_metadata::SubjectDataKeys + Sync>(
        self,
        resident: &ResidentSpaceRead,
        (snapshot, occurrence_names): (
            &PinnedRecordsSnapshot,
            Option<&brain_metadata::GenerationReadKeys>,
        ),
        prepared: Option<PreparedVectorLane>,
        deadline: QueryDeadline,
        mut keys: impl FnMut(
            Option<brain_core::SubjectId>,
        ) -> Result<K, brain_metadata::GenerationKeyError>,
        mut stages: Option<&mut ResidentRecallStages>,
    ) -> Result<RecallResponseFrame, OpError> {
        let identity = resident.identity();
        let map_error = |error| resident_recall_execution_error(identity, error);
        snapshot
            .check_identity(identity)
            .map_err(QueryExecutionError::from)
            .map_err(map_error)?;
        deadline.check().map_err(OpError::RecallInterrupted)?;
        if occurrence_names.is_some_and(|keys| keys.identity() != identity) {
            return Err(map_error(QueryExecutionError::ScopeMismatch));
        }
        let planned_vector = self.vector_access();
        let disk_ivf = prepared
            .as_ref()
            .filter(|_| self.recall.request.trace)
            .map(trace_disk_ivf);
        let Self {
            mut recall,
            planned,
            plan_end,
            read_at: now,
            fusion_k,
            facet,
            txn_context,
        } = self;
        if let Some(stages) = stages.as_deref_mut() {
            stages.plan_end = Some(plan_end);
        }
        let statement_lanes = std::mem::take(&mut recall.statement_lanes);
        let req = &recall.request;
        let limit = req.max_results as usize;
        let sessions = req.session_filter.as_deref().unwrap_or_default();
        let admits_mention = |_, session: brain_core::SessionId| {
            sessions.is_empty() || sessions.contains(&session.raw())
        };
        let kind = match req.kinds.as_slice() {
            [kind] => Some((*kind).into()),
            _ => None,
        };
        let source_time_filter = req
            .age_bound_unix_nanos
            .map(|bound| move |created_at: Option<&CreatedAt>| passes_age_bound(bound, created_at));
        let said_at_window = SaidAtWindow::of_request(&req.cue_text, req.time_window.as_ref());
        let grace = resident.recall_forget_grace();
        let indexed_filter = if req.speaker.is_some() || req.entity.is_some() {
            Some(recall_candidate_query(req)?)
        } else {
            None
        };
        let filter_keys =
            if req.speaker.is_some() {
                Some(keys(None).map_err(|error| {
                    OpError::space_records(error.into(), OpError::RecallRecords)
                })?)
            } else {
                None
            };
        let candidate_reader = OnceLock::new();
        let eligible = |txn: &redb::ReadTransaction,
                        row: &MemoryMetadata|
         -> Result<bool, QueryExecutionError> {
            if row.space_id() != identity.space() {
                return Ok(false);
            }
            let Some(query) = &indexed_filter else {
                return Ok(true);
            };
            let index_error =
                |error: brain_metadata::tables::lexical_postings::MemoryCandidateReadError| {
                    ResidentSpaceRecordsError::SearchIndex(error.to_string())
                };
            let reader = if let Some(reader) = candidate_reader.get() {
                reader
            } else {
                let scope =
                    brain_metadata::RowScope::from_bytes(row.namespace_id, identity.space().into());
                let reader = MemoryCandidateReader::open(
                    txn,
                    identity,
                    scope,
                    filter_keys
                        .as_ref()
                        .map(|keys| keys as &dyn brain_metadata::SubjectDataKeys),
                    query,
                )
                .map_err(index_error)?;
                candidate_reader.get_or_init(|| reader)
            };
            Ok(reader.matches(row.memory_id()).map_err(index_error)?)
        };
        let projector = MemoryRowProjector::new(identity);
        let projected = RefCell::new(Vec::new());
        let project_hit = |txn: &redb::ReadTransaction,
                           row: &brain_metadata::tables::memory::MemoryMetadata,
                           _: Option<&str>,
                           source| {
            let scope =
                brain_metadata::RowScope::from_bytes(row.namespace_id, identity.space().into());
            let row = projector.project(txn, scope, row.memory_id(), source)?;
            projected.borrow_mut().push(row);
            Ok(())
        };
        // The statement lanes read the documents published when this snapshot
        // opened, with the snapshot's pending changes in place of theirs.
        let published_statements = recall.published_statements.take();
        let statement_tail = recall
            .statement_retriever
            .as_ref()
            .map(|_| {
                let phase = snapshot.phase();
                let txn = phase.transaction();
                let records_error = |message| {
                    OpError::space_records(
                        ResidentSpaceRecordsError::SearchIndex(message),
                        OpError::RecallRecords,
                    )
                };
                let published = published_statements.ok_or_else(|| {
                    records_error(
                        "statement search requires the documents published when its snapshot \
                         opened"
                            .into(),
                    )
                })?;
                let tail = if let Some(keys) = occurrence_names {
                    crate::index::text_indexer::read_statement_tail(
                        txn,
                        identity,
                        phase.scope(),
                        keys,
                    )
                    .map_err(|error| records_error(error.to_string()))?
                } else {
                    let pending = brain_metadata::pending_lexical_change_count(txn)
                        .map_err(|error| records_error(error.to_string()))?;
                    if pending != 0 {
                        return Err(records_error(
                            "statement tail requires generation read keys".into(),
                        ));
                    }
                    StatementTail::default()
                };
                tail.with_published(published)
                    .map_err(|error| records_error(error.to_string()))
            })
            .transpose()?;
        let mut inputs = recall
            .recall_inputs(facet)
            .with_eligibility(identity, &eligible)
            .with_hit_row_projector(&project_hit)
            .with_proof_authorization(recall.proof_authorization)
            .read_at(now)
            .scored_at_snapshot(
                snapshot.phase().transaction(),
                snapshot.phase().scope(),
                req.as_of_record_time_unix_nanos,
            )
            .map_err(|error| OpError::space_records(error, OpError::RecallRecords))?
            .with_salience_floor(req.salience_floor)
            .with_text(req.include_text)
            .with_statement_lanes(statement_lanes, recall.planner_config.statement_candidates)
            .with_passage_search(
                occurrence_names.map(|keys| keys as &dyn brain_metadata::EntityKeys),
                &admits_mention,
                sessions,
                kind,
                req.include_graph,
            );
        if let Some(filter) = &source_time_filter {
            inputs = inputs.with_source_time_filter(filter);
        }
        if let Some(window) = &said_at_window {
            inputs = inputs.with_said_at_window(window);
        }
        if let Some((vectors, width)) = &recall.statement_vectors {
            inputs = inputs.with_statement_similarity(vectors.statements(), *width);
        }
        if let Some((vectors, width)) = &recall.answered_questions {
            inputs = inputs.with_answered_questions(vectors.hype(), *width);
        }
        if let Some((build, request)) = recall.trace_identity {
            inputs = inputs.with_trace_identity(build, request);
        }
        if let Some((retriever, tail)) = recall
            .statement_retriever
            .as_deref()
            .zip(statement_tail.as_ref())
        {
            inputs = inputs.with_statement_search(
                retriever,
                tail,
                req.session_filter.as_deref().unwrap_or_default(),
                req.as_of_record_time_unix_nanos,
            );
        }
        if let Some(txn) = txn_context {
            inputs = crate::state::txn_lens::attach_recall_overlay(
                &txn.store,
                &txn.authority,
                txn.txn_id,
                inputs,
            )?;
        }
        if let Some(stages) = stages.as_deref_mut() {
            inputs = inputs.recording_retrieval_end(&mut stages.retrieve_end);
        }
        let mut output = resident
            .execute_planned_recall(
                snapshot,
                planned,
                deadline.clone(),
                inputs,
                |row| {
                    req.as_of_record_time_unix_nanos
                        .is_none_or(|at| row.ingested_at <= at)
                        && req
                            .session_filter
                            .as_ref()
                            .is_none_or(|filter| filter.contains(&row.session_id))
                        && row_matches_memory_filters(req, row, now, grace)
                },
                keys,
                req.trace,
                prepared,
            )
            .map_err(map_error)?;
        let required_evidence_complete = output.required_evidence_complete();
        let checked_answer = output.take_checked_answer();
        let claim_outcome = output.take_claim();
        let evidence = output.take_evidence();
        let relevance = output.relevance();
        let premise = output
            .premise()
            .map(brain_protocol::ops::memory::PremiseWire::from);
        let premise_contested = output
            .premise()
            .map(|premise| premise.contested().to_vec())
            .unwrap_or_default();
        let vector = VectorRead {
            planned: planned_vector,
            outcome: output.vector_outcome().map(VectorReadOutcome::from),
            disk_ivf,
            planning: output.planning(),
            binding: output.binding(),
            slots_partial: output.binding_stop().is_some(),
        };
        let (matches, metrics) = output.into_parts();
        let mut ids = Vec::with_capacity(matches.len());
        let mut memories = Vec::with_capacity(matches.len());
        let mut projections = projected.into_inner().into_iter();
        for mut hit in matches {
            let (lifecycle, counts, pipeline) = projections
                .next()
                .ok_or_else(|| OpError::Internal("missing recall row projection".into()))?
                .into_fields();
            let (matched_statements, statement_supported) = hit.take_statement_support();

            let matched_question = hit.take_matched_question();
            let weight = hit.weight();
            let exchange = hit.take_exchange();
            let speaker = hit.take_speaker();
            let attachments = described(hit.take_attachments());
            let created_at = hit.take_created_at();
            let promotion = hit.assertion();
            let confidence = hit.confidence();
            let (row, text, ranking, edges) = hit.into_parts();
            let memory_id = row.memory_id();
            let claims = wire_evidence::hit_claims(&evidence, matched_statements);
            let promoted_assertion = promotion
                .map(|promotion| {
                    project_promoted_assertion(
                        promotion.id(),
                        promotion.time(),
                        req.include_text.then_some(text.as_str()),
                    )
                })
                .transpose()?;
            let exchange = exchange
                .into_iter()
                .map(|mut member| {
                    let attachments = described(member.take_attachments());
                    let memory_id = member.memory_id().raw();
                    let created_at = member.created_at().map(Into::into);
                    let ingested_at = member.ingested_at();
                    let matched = member.matched();
                    let promotion = member.assertion();
                    let (text, speaker) = member.into_text_and_speaker();
                    let promoted_assertion = promotion
                        .map(|promotion| {
                            project_promoted_assertion(
                                promotion.id(),
                                promotion.time(),
                                req.include_text.then_some(text.as_str()),
                            )
                        })
                        .transpose()?;
                    Ok(ExchangeMember {
                        memory_id,
                        text,
                        speaker,
                        attachments,
                        created_at,
                        ingested_at,
                        promoted_assertion,
                        matched,
                    })
                })
                .collect::<Result<Vec<_>, OpError>>()?;
            let kind = row
                .kind()
                .map_err(|_| OpError::Internal("invalid memory kind".into()))?;
            let similarity = ranking
                .contributing
                .iter()
                .find(|entry| entry.retriever == Retriever::Semantic)
                .map_or(0.0, |entry| entry.raw_score);
            let mut contributing_retrievers = Vec::new();
            for entry in &ranking.contributing {
                let source = retriever_to_wire_name(entry.retriever);
                if !contributing_retrievers.contains(&source) {
                    contributing_retrievers.push(source);
                }
            }
            if statement_supported
                && !contributing_retrievers.contains(&RetrieverNameWire::Statement)
            {
                contributing_retrievers.push(RetrieverNameWire::Statement);
            }
            ids.push(ranking.id);
            memories.push(MemoryResult {
                speaker,
                memory_id: memory_id.raw(),
                text,
                attachments,
                claims,
                matched_question,
                exchange,
                similarity_score: similarity,
                confidence,
                salience_now: weight.salience_now(),
                kind: kind.into(),
                space_id: row.space_id_bytes,
                session_id: row.session_id,
                session_ordinal: row.session_ordinal(),
                lifecycle: if let Some(forgotten_at) =
                    row.tombstoned_at_unix_nanos.filter(|_| row.is_tombstoned())
                {
                    MemoryLifecycleWire::Forgotten {
                        forgotten_at,
                        restore_until: committed_restore_until(&row, grace),
                    }
                } else {
                    row.superseded_by().map_or(lifecycle, |replacement| {
                        MemoryLifecycleWire::Superseded {
                            superseded_by: replacement.raw(),
                        }
                    })
                },
                counts,
                pipeline,
                ingested_at: row.ingested_at,
                edges: edges.map(|page| {
                    page.rows
                        .into_iter()
                        .map(
                            |(kind, peer, data)| brain_protocol::envelope::response::EdgeView {
                                target: peer.into(),
                                kind: kind.into(),
                                weight: data.weight,
                            },
                        )
                        .collect()
                }),
                graph: None,
                contributing_retrievers,
                fused_score: ranking.fused_score as f32,
                rerank_score: None,
                salience_initial: row.salience_initial,
                lsn: row.encoded_at_lsn,
                flags: evidence_flags(
                    row.flags,
                    weight.is_stale(),
                    weight.is_contested() || premise_contested.contains(&memory_id),
                ),
                consolidated_at_unix_nanos: row.consolidated_at_unix_nanos,
                created_at: created_at.as_ref().map(Into::into),
                promoted_assertion,
                edges_out_count: row.edges_out_count,
                edges_in_count: row.edges_in_count,
            });
        }
        let answer = match (&recall.claim, &claim_outcome) {
            (Some(claim), Some(outcome)) => {
                if let Some(lane) = metrics.as_ref().and_then(ExactRecallMetrics::claim) {
                    tracing::debug!(
                        rows_visited = lane.rows_visited(),
                        row_limit = lane.limit().rows(),
                        dead_rows = lane.dead_rows(),
                        dropped_forgotten = outcome.dropped_forgotten(),
                        "claim lane read"
                    );
                }
                let mut answer = crate::resolution::resolve_cell(
                    outcome.reading(),
                    claim.want,
                    &ids,
                    Some(limit),
                    now,
                )?;
                page_claims(
                    &mut answer,
                    outcome.reading(),
                    claim.after.as_ref(),
                    identity,
                    limit,
                );
                answer
            }
            _ => crate::resolution::resolve_passages(&ids, Some(limit), now, &[])?,
        };
        let trace = resident_recall_trace(
            metrics.as_ref().map(ResidentTraceStages::from),
            identity.space(),
            recall.cue_embed,
            vector,
            &ids,
            &answer,
        );
        let declared_cell = recall.claim.as_ref().and(req.resolved_cell.clone());
        let mut frame = recall_frame(memories, &answer, declared_cell, trace);
        frame.relevance = relevance.into();
        frame.premise = premise;
        if let Some(checked_answer) = checked_answer.as_ref() {
            wire_evidence::attach_checked_answer(&mut frame, checked_answer, evidence.labels());
        }
        let walk_deadline = wire_evidence::attach_paths(&mut frame, &evidence);
        frame.degraded = recall_degraded(
            recall.cue_embed.semantic_unavailable,
            vector.outcome,
            vector.slots_partial,
            walk_deadline,
        );
        if let Some(outcome) = &claim_outcome {
            wire_evidence::attach_claim_evidence(&mut frame, outcome.reading());
        }
        let set_gapped = wire_evidence::attach_sets(&mut frame, &evidence);
        settle_evidence_complete(&mut frame, &answer, required_evidence_complete, set_gapped);
        if let Some(stages) = stages {
            stages.rank_end = Some(Instant::now());
        }
        deadline.check().map_err(OpError::RecallInterrupted)?;
        recall.metrics.record(
            recall.started.elapsed().as_secs_f64() * 1000.0,
            fusion_k.map(std::num::NonZeroU32::get),
            query_outcome(&answer.shape),
        );
        Ok(frame)
    }
}

/// The memory-vector access path the plan chose, found at the plan's vector leaf.
fn planned_vector_access(plan: &PhysicalPlan) -> Option<VectorAccess> {
    match plan {
        PhysicalPlan::Access(node) => match node.strategy() {
            AccessStrategy::Vector(access) => Some(access),
            _ => None,
        },
        PhysicalPlan::Unary(node) => planned_vector_access(node.input()),
        PhysicalPlan::Fuse(node) => node.inputs().iter().find_map(planned_vector_access),
        PhysicalPlan::Rows(_) => None,
    }
}

/// The memory-vector lane of one recall: the access the plan chose and what the executor
/// carried out, with how long the recall took to plan.
#[derive(Clone, Copy, Default)]
struct VectorRead {
    planned: Option<VectorAccess>,
    outcome: Option<VectorReadOutcome>,
    disk_ivf: Option<RecallTraceDiskIvf>,
    planning: Option<RecallPlanning>,
    /// How long the bind stage took; binding is the recall's first execution stage.
    binding: Option<Duration>,
    /// The bind stage stopped at its share or the deadline before every slot was bound.
    slots_partial: bool,
}

/// What the memory-vector lane carried out, as the frame and its trace report it.
#[derive(Clone, Copy)]
struct VectorReadOutcome {
    path: VectorPath,
    complete: bool,
    rows_visited: u64,
    rows_scored: u64,
    elapsed: Duration,
}

impl From<VectorLaneOutcome> for VectorReadOutcome {
    fn from(outcome: VectorLaneOutcome) -> Self {
        Self {
            path: outcome.path(),
            complete: outcome.complete(),
            rows_visited: outcome.rows_visited(),
            rows_scored: outcome.rows_scored(),
            elapsed: outcome.elapsed(),
        }
    }
}

/// The frame's degraded marker: the one losing the most information among a cue read
/// without the semantic lane, a semantic lane that stopped at its share, a slot binding
/// that stopped before every slot was bound, a semantic lane whose candidates came from
/// the approximate index, and a graph walk cut at the deadline.
fn recall_degraded(
    semantic_unavailable: bool,
    vector: Option<VectorReadOutcome>,
    slots_partial: bool,
    walk_deadline: bool,
) -> Option<RecallDegradedWire> {
    let semantic = if semantic_unavailable {
        Some(RecallDegradedWire::SemanticUnavailable)
    } else {
        vector.and_then(|outcome| match outcome.path {
            _ if !outcome.complete => Some(RecallDegradedWire::SemanticPartial),
            VectorPath::Ann { .. } | VectorPath::Ivf { .. } => {
                Some(RecallDegradedWire::SemanticApproximate)
            }
            VectorPath::Exact | VectorPath::ExactBounded => None,
        })
    };
    let slots = slots_partial.then_some(RecallDegradedWire::SlotsPartial);
    let walk = walk_deadline.then_some(RecallDegradedWire::GraphWalk);
    semantic
        .into_iter()
        .chain(slots)
        .chain(walk)
        .max_by_key(|marker| marker.severity())
}

/// A duration in whole microseconds, saturating.
fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

fn trace_disk_ivf(lane: &PreparedVectorLane) -> RecallTraceDiskIvf {
    let probe = lane.outcome();
    let cache_hits = probe.chunks_from_cache() as u64;
    let cache_temperature = match (cache_hits, probe.chunk_cache_misses()) {
        (0, 0) => RecallTraceIvfCacheTemperature::Unobserved,
        (0, _) => RecallTraceIvfCacheTemperature::Cold,
        (_, 0) => RecallTraceIvfCacheTemperature::Warm,
        _ => RecallTraceIvfCacheTemperature::Mixed,
    };
    RecallTraceDiskIvf {
        planned_lists: probe.planned_lists() as u64,
        lists_read: probe.lists_probed() as u64,
        chunks_opened: probe.chunks_opened() as u64,
        chunks_erased: probe.chunks_erased() as u64,
        codes_scored: (probe.codes_scored() as u64)
            .saturating_add(probe.tail_codes_scored() as u64),
        rows_opened: probe.rows_opened() as u64,
        rows_reranked: probe.rows_reranked() as u64,
        bytes_read: probe
            .chunk_bytes_read()
            .saturating_add(probe.row_bytes_read()),
        cache_hits,
        cache_temperature,
        io_wait_us: micros(probe.io_wait()),
        hop_us: micros(probe.hop()),
        complete: probe.complete(),
    }
}

fn trace_vector_plan(access: VectorAccess) -> RecallTraceVectorPlan {
    let (path, ef) = match access.path() {
        VectorPath::Exact => (RecallTraceVectorPath::Exact, None),
        VectorPath::Ann { ef } => (
            RecallTraceVectorPath::Ann,
            Some(u32::try_from(ef.get()).unwrap_or(u32::MAX)),
        ),
        VectorPath::Ivf { .. } => (RecallTraceVectorPath::Ivf, None),
        VectorPath::ExactBounded => (RecallTraceVectorPath::ExactBounded, None),
    };
    let regime = match access.regime() {
        VectorRegime::Unfiltered => RecallTraceVectorRegime::Unfiltered,
        VectorRegime::ScanFiltered => RecallTraceVectorRegime::ScanFiltered,
        VectorRegime::OverMatches { .. } => RecallTraceVectorRegime::OverMatches,
        VectorRegime::MatchAware { .. } => RecallTraceVectorRegime::MatchAware,
        VectorRegime::Deepened { .. } => RecallTraceVectorRegime::Deepened,
    };
    RecallTraceVectorPlan {
        path,
        regime,
        ef,
        rows: match access.regime() {
            VectorRegime::OverMatches { matches } | VectorRegime::MatchAware { matches } => {
                Some(matches)
            }
            _ => access.rows(),
        },
        estimate_micros: access.estimate().map(micros),
        share_micros: access.share().map(micros),
        index_wanted: access.ann_wanted(),
    }
}

/// Stage end times captured on the recall worker.
#[derive(Default)]
pub struct ResidentRecallStages {
    plan_end: Option<Instant>,
    retrieve_end: Option<Instant>,
    rank_end: Option<Instant>,
}

impl ResidentRecallStages {
    pub fn ends(&self) -> impl Iterator<Item = (brain_protocol::receipt::Stage, Instant)> {
        use brain_protocol::receipt::Stage;

        [
            (Stage::Plan, self.plan_end),
            (Stage::Retrieve, self.retrieve_end),
            (Stage::Rank, self.rank_end),
        ]
        .into_iter()
        .filter_map(|(stage, end)| end.map(|end| (stage, end)))
    }
}

/// The wire flags of a recalled memory: its stored flags, with `STALE` set
/// exactly when every claim it evidences was withdrawn by an operation, and
/// `CONTESTED` exactly when it evidences a contested claim or a fact in an
/// unordered conflict over the cue's premise.
fn evidence_flags(stored: u32, stale: bool, contested: bool) -> u32 {
    use brain_protocol::ops::memory::recall_hit_flags::{CONTESTED, STALE};
    let mut flags = stored & !(STALE | CONTESTED);
    if stale {
        flags |= STALE;
    }
    if contested {
        flags |= CONTESTED;
    }
    flags
}

/// Cuts a `SET` answer to the page after `after`, in statement-id order, and
/// issues the cursor for the next page when claims remain. The answer's
/// evidence, completeness and gaps then describe only the claims on the page.
fn page_claims(
    answer: &mut brain_planner::resolution::Answer,
    reading: &CellReading,
    after: Option<&ClaimCursor>,
    identity: brain_storage::SpaceIdentity,
    page: usize,
) {
    let Shape::Set { claims, cursor } = &mut answer.shape else {
        return;
    };
    claims.sort_by_key(|claim| claim.id.to_bytes());
    if let Some(after) = after {
        claims.retain(|claim| claim.id.to_bytes() > after.last);
    }
    if claims.len() > page {
        claims.truncate(page);
        *cursor = claims
            .last()
            .map(|last| ClaimCursor::new(identity.generation(), last.id.to_bytes()).encode());
    }
    brain_planner::resolution::narrow_evidence(answer, reading);
}

struct ResidentTraceLane<'a> {
    operator: OperatorMetrics,
    candidate_limit: u64,
    statement_exhaustion: Option<StatementExhaustion>,
    candidates: &'a [brain_index::RankedItem],
    predicate_evaluations: u64,
    predicate_rejections: u64,
    confidence_rejections: u64,
    frame_opens: u64,
    rows_scored: u64,
    dead_rows: u64,
    source_rows: u64,
    posting_entries: u64,
}

impl<'a> From<&'a RecallLaneMetrics> for ResidentTraceLane<'a> {
    fn from(lane: &'a RecallLaneMetrics) -> Self {
        Self {
            operator: lane.operator(),
            candidate_limit: lane.limit().candidates(),
            statement_exhaustion: lane.statement_exhaustion(),
            candidates: lane.candidates(),
            predicate_evaluations: lane.predicate_evaluations(),
            predicate_rejections: lane.predicate_rejections(),
            confidence_rejections: lane.confidence_rejections(),
            frame_opens: lane.frame_opens(),
            rows_scored: lane.rows_scored(),
            dead_rows: lane.dead_rows(),
            source_rows: lane.rows_visited(),
            posting_entries: lane.posting_entries(),
        }
    }
}

struct ResidentTraceStages<'a> {
    lexical: Option<ResidentTraceLane<'a>>,
    statements: Vec<(RecallTraceLane, ResidentTraceLane<'a>)>,
    statement_sources: &'a [RecallTraceStatementSource],
    semantic: Option<ResidentTraceLane<'a>>,
    graph: Option<ResidentTraceLane<'a>>,
    graph_only: &'a [RankedItemId],
    diagnostics: Option<&'a RecallTraceDiagnostics>,
    occurrence: brain_protocol::ops::memory::RecallTraceOccurrence,
    limit: Option<OperatorMetrics>,
    fusion_details: &'a [FusedItem],
    weighing: Option<&'a WeighingAccount>,
    dropped_by_limit: &'a [RankedItemId],
    operators: String,
    elapsed: Duration,
}

impl<'a> From<&'a ExactRecallMetrics> for ResidentTraceStages<'a> {
    fn from(metrics: &'a ExactRecallMetrics) -> Self {
        let graph = metrics
            .lanes()
            .find(|(retriever, _)| *retriever == Retriever::Graph)
            .map(|(_, lane)| ResidentTraceLane::from(lane));
        Self {
            lexical: metrics.lexical().map(ResidentTraceLane::from),
            statements: metrics
                .statement_lanes()
                .map(|(tag, lane)| (statement_trace_lane(tag), ResidentTraceLane::from(lane)))
                .collect(),
            statement_sources: metrics.statement_sources(),
            semantic: metrics.semantic().map(ResidentTraceLane::from),
            graph,
            graph_only: metrics.graph_only(),
            diagnostics: Some(metrics.diagnostics()),
            occurrence: metrics.occurrence().clone(),
            limit: metrics.limit(),
            fusion_details: metrics.fusion_details(),
            weighing: Some(metrics.weighing()),
            dropped_by_limit: metrics.dropped_by_limit(),
            operators: resident_operator_detail(metrics.observations()),
            elapsed: metrics.elapsed(),
        }
    }
}

fn resident_operator_detail(
    operators: impl IntoIterator<Item = (&'static str, Estimate, Option<OperatorMetrics>)>,
) -> String {
    let mut detail = String::from("operators");
    for (name, estimate, measured) in operators {
        write!(detail, " {name}:").expect("writing to String");
        match estimate {
            Estimate::Exact(rows) => write!(detail, "exact({rows})"),
            Estimate::Estimated(rows) => write!(detail, "estimated({rows})"),
            Estimate::Unknown => write!(detail, "unknown"),
        }
        .expect("writing to String");
        if let Some(metrics) = measured {
            let counts = metrics.counts();
            let micros = u64::try_from(metrics.elapsed().as_micros()).unwrap_or(u64::MAX);
            write!(
                detail,
                ":{},{},{},{},{}",
                counts.rows(),
                counts.candidates(),
                micros,
                counts.bytes(),
                counts.fanout(),
            )
            .expect("writing to String");
        } else {
            detail.push_str(":skipped");
        }
    }
    detail
}

fn resident_wire_count(count: u64) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// The trace entry of one retriever lane; `trace_lane` names the lane, which
/// tells apart the statement lanes that share the `Statement` retriever.
fn resident_trace_retriever(
    retriever: Retriever,
    trace_lane: RecallTraceLane,
    lane: Option<&ResidentTraceLane<'_>>,
) -> RecallTraceRetriever {
    let name = retriever_to_wire_name(retriever);
    let Some(lane) = lane else {
        return RecallTraceRetriever {
            name,
            lane: trace_lane,
            status: RecallTraceRetrieverStatus::Skipped,
            status_detail: "no query signal".into(),
            latency_ms: 0.0,
            candidate_count: 0,
            candidates: Vec::new(),
        };
    };
    let status_detail = match retriever {
        Retriever::Statement => match lane.statement_exhaustion {
            Some(stop) => format!("limit={} exhausted={}", lane.candidate_limit, stop.as_str()),
            None => format!("limit={}", lane.candidate_limit),
        },
        Retriever::Graph => format!(
            "limit={} edge_entries_read={}",
            lane.candidate_limit, lane.source_rows,
        ),
        Retriever::Semantic => format!(
            "predicate_evaluations={} predicate_rejections={} confidence_rejections={}",
            lane.predicate_evaluations, lane.predicate_rejections, lane.confidence_rejections,
        ),
        Retriever::Lexical => format!(
            "predicate_evaluations={} predicate_rejections={} source_rows={} posting_entries={}",
            lane.predicate_evaluations,
            lane.predicate_rejections,
            lane.source_rows,
            lane.posting_entries,
        ),
    };
    RecallTraceRetriever {
        name,
        lane: trace_lane,
        status: RecallTraceRetrieverStatus::Success,
        status_detail,
        latency_ms: lane.operator.elapsed().as_secs_f64() * 1000.0,
        candidate_count: resident_wire_count(lane.operator.counts().candidates()),
        candidates: lane
            .candidates
            .iter()
            .filter_map(|candidate| {
                let RankedItemId::Memory(id) = candidate.id else {
                    return None;
                };
                Some(RecallTraceCandidate {
                    item_id: id.raw(),
                    kind: brain_protocol::ops::memory::RecallCandidateKind::Memory,
                    text: candidate.snippet.clone().unwrap_or_default(),
                    score: candidate.score,
                })
            })
            .collect(),
    }
}

fn resident_recall_trace(
    stages: Option<ResidentTraceStages<'_>>,
    space: brain_core::SpaceId,
    cue_embed: CueEmbedReport,
    vector: VectorRead,
    ids: &[RankedItemId],
    answer: &brain_planner::resolution::Answer,
) -> Option<Box<RecallTrace>> {
    let stages = stages?;
    let (before, after_salience, after_summary) = match stages.weighing {
        Some(weighing) => (
            resident_wire_count(weighing.fused()),
            resident_wire_count(weighing.after_salience()),
            resident_wire_count(weighing.after_summary()),
        ),
        None => (0, 0, 0),
    };
    let after_limit = stages.limit.map_or(0, |operator| {
        resident_wire_count(operator.counts().candidates())
    });
    let fusion = (!stages.fusion_details.is_empty()).then(|| RecallTraceFusion {
        items: stages
            .fusion_details
            .iter()
            .filter_map(|item| {
                let RankedItemId::Memory(id) = item.id else {
                    return None;
                };
                Some(RecallTraceFusionItem {
                    memory_id: id.raw(),
                    rrf_score: item.fused_score as f32,
                    lane_scores: item
                        .contributing
                        .iter()
                        .map(|entry| (retriever_to_wire_name(entry.retriever), entry.raw_score))
                        .collect(),
                })
            })
            .collect(),
    });
    let mut lexical = resident_trace_retriever(
        Retriever::Lexical,
        RecallTraceLane::MemoryLexical,
        stages.lexical.as_ref(),
    );
    lexical.status_detail.push_str(" | ");
    lexical.status_detail.push_str(&stages.operators);
    let mut retrievers = vec![
        lexical,
        resident_trace_retriever(
            Retriever::Semantic,
            RecallTraceLane::Semantic,
            stages.semantic.as_ref(),
        ),
    ];
    for (trace_lane, statements) in &stages.statements {
        retrievers.push(resident_trace_retriever(
            Retriever::Statement,
            *trace_lane,
            Some(statements),
        ));
    }
    if stages.graph.is_some() {
        retrievers.push(resident_trace_retriever(
            Retriever::Graph,
            RecallTraceLane::TypedGraph,
            stages.graph.as_ref(),
        ));
    }
    Some(Box::new(RecallTrace {
        walk: None,
        occurrence: stages.occurrence,
        diagnostics: stages.diagnostics.cloned().unwrap_or_default(),
        retrievers,
        space_reads: stages
            .semantic
            .iter()
            .map(|lane| {
                let outcome = vector.outcome;
                RecallTraceSpaceRead {
                    space: *space.0.as_bytes(),
                    tip: None,
                    coverage: match outcome {
                        Some(outcome) if outcome.complete => RecallTraceCoverage::Covered,
                        Some(_) => RecallTraceCoverage::Behind,
                        None => RecallTraceCoverage::Unavailable,
                    },
                    strategy: match outcome.map(|outcome| outcome.path) {
                        Some(VectorPath::Ann { .. }) => RecallTraceReadStrategy::ResidentHnsw,
                        _ if vector.disk_ivf.is_some() => RecallTraceReadStrategy::DiskIvf,
                        _ => RecallTraceReadStrategy::Rescore,
                    },
                    frames_opened: Some(lane.frame_opens),
                    rows_visited: outcome.map(|outcome| outcome.rows_visited),
                    rows_scored: Some(
                        outcome.map_or(lane.rows_scored, |outcome| outcome.rows_scored),
                    ),
                    rows_dropped_dead: Some(lane.dead_rows),
                    hits: lane.operator.counts().candidates(),
                    latency_micros: u64::try_from(
                        outcome
                            .map_or(lane.operator.elapsed(), |outcome| outcome.elapsed)
                            .as_micros(),
                    )
                    .unwrap_or(u64::MAX),
                    planned: vector.planned.map(trace_vector_plan),
                    disk_ivf: vector.disk_ivf,
                }
            })
            .collect(),
        filter_chain: RecallTraceFilterChain {
            before,
            after_salience,
            after_type: after_salience,
            after_temporal: after_salience,
            after_confidence: after_salience,
            after_tombstone: after_salience,
            after_supersession: after_salience,
            after_as_of: after_salience,
            after_summary,
            after_limit,
            dropped_by_salience: dropped_ids_wire(
                stages
                    .weighing
                    .map_or(&[][..], WeighingAccount::dropped_by_salience),
            ),
            dropped_by_type: Vec::new(),
            dropped_by_temporal: Vec::new(),
            dropped_by_confidence: Vec::new(),
            dropped_by_tombstone: Vec::new(),
            dropped_by_supersession: Vec::new(),
            dropped_by_as_of: Vec::new(),
            dropped_by_summary: dropped_ids_wire(
                stages
                    .weighing
                    .map_or(&[][..], WeighingAccount::dropped_by_summary),
            ),
            dropped_by_limit: dropped_ids_wire(stages.dropped_by_limit),
        },
        rerank: Some(RecallTraceRerank {
            applied: false,
            candidates: 0,
            latency_ms: 0.0,
            before_order: Vec::new(),
            after_order: Vec::new(),
        }),
        total_latency_ms: stages.elapsed.as_secs_f64() * 1000.0 + cue_embed.ms,
        plan_micros: vector.planning.map(|planning| micros(planning.total())),
        plan_stats_micros: vector
            .planning
            .map(|planning| micros(planning.statistics())),
        bind_micros: vector.binding.map(micros),
        fusion,
        assembly: RecallTraceAssembly {
            graph_only: memory_ids_wire(stages.graph_only),
            statement_sourced: stages.statement_sources.to_vec(),
            projector_dropped: Vec::new(),
            order_into_resolution: memory_ids_wire(ids),
        },
        resolution: RecallTraceResolution {
            outcome: resolution_outcome_wire(answer.reason.outcome),
            gaps: answer.gaps.iter().map(gap_wire).collect(),
        },
        embed: RecallTraceEmbed {
            cue_latency_ms: 0.0,
            query_latency_ms: cue_embed.ms,
            query_reused_cue: false,
            query_hedge_fired: cue_embed.hedge.fired(),
            query_hedge_won: cue_embed.hedge.hedge_won(),
            semantic_unavailable: cue_embed.semantic_unavailable,
        },
    }))
}

/// Milliseconds since a stage's start reading. A stage with no reading was not
/// timed, which only a traced recall takes, and reports zero.
fn elapsed_ms(started: Option<Instant>) -> f64 {
    started.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0)
}

/// The cue's vector, or `None` when the embedder failed and recall answers
/// without the semantic lane. Every embedder failure is logged at WARN with its
/// cause. An endpoint serving another vector space refuses the recall, naming
/// both spaces.
fn query_vector_or_report(
    embedded: Result<[f32; brain_embed::VECTOR_DIM], brain_embed::EmbedError>,
) -> Result<Option<[f32; brain_embed::VECTOR_DIM]>, OpError> {
    match embedded {
        Ok(vector) => Ok(Some(vector)),
        Err(brain_embed::EmbedError::VectorSpaceMismatch { bound, measured }) => {
            Err(OpError::VectorSpaceMismatch { bound, measured })
        }
        Err(e) => {
            tracing::warn!(
                target: "brain_ops::recall",
                stage = "query",
                error = %e,
                "cue embedding failed; recall answers without the semantic lane",
            );
            Ok(None)
        }
    }
}

/// Reject a gate value that is not a probability.
///
/// `max_results` is clamped rather than refused because `0` is its documented
/// "use the server default" sentinel and the cap is a safety bound. A
/// threshold has no such sentinel: every value in `[0, 1]` is meaningful, so
/// anything outside it is a mistake rather than a shorthand.
fn validate_probability(field: &str, value: f32) -> Result<(), OpError> {
    if value.is_nan() || !(0.0..=1.0).contains(&value) {
        return Err(OpError::InvalidRequest(format!(
            "recall: {field} {value} is not a probability in [0, 1]"
        )));
    }
    Ok(())
}

/// The bounds every recall shares. `claim_addressed` marks a request whose
/// declared cell is its anchor, so an empty cue is admitted.
fn normalize_recall(req: &mut RecallRequest, claim_addressed: bool) -> Result<(), OpError> {
    // Both of these gate results by a probability, so a value outside [0, 1]
    // cannot express an intent: above 1 nothing can ever pass and the caller
    // gets an empty answer that looks exactly like "nothing matched", below 0
    // it admits everything the floor was meant to exclude. Refusing names the
    // caller's mistake instead of answering a question they did not ask.
    validate_probability("confidence_threshold", req.confidence_threshold)?;
    validate_probability("salience_floor", req.salience_floor)?;

    limits::check_byte_len("cue_text", req.cue_text.len(), limits::RECALL_CUE_MAX_BYTES)?;
    limits::check_entry_count(
        "kinds",
        req.kinds.len(),
        limits::MEMORY_LIST_KINDS_MAX_ENTRIES,
    )?;
    if req.speaker.is_some() || req.entity.is_some() {
        recall_candidate_query(req)?;
    }

    // Retrieval uses the same trimmed cue across all lanes.
    let trimmed = req.cue_text.trim();
    if trimmed.is_empty()
        && req.subject_name.trim().is_empty()
        && req.session_filter.is_none()
        && req.age_bound_unix_nanos.is_none()
        && req.as_of_record_time_unix_nanos.is_none()
        && !has_memory_filters(req)
        && !claim_addressed
    {
        return Err(OpError::InvalidField {
            field: "cue_text".into(),
            expected: None,
            actual: None,
            reason: "an empty cue needs an anchor or a filter".into(),
        });
    }
    if trimmed.len() != req.cue_text.len() {
        req.cue_text = trimmed.to_owned();
    }

    if req.max_results == 0 {
        req.max_results = DEFAULT_RECALL_RESULTS;
    }
    if req.max_results > MAX_RECALL_RESULTS {
        req.max_results = MAX_RECALL_RESULTS;
    }
    if let Some(ref ctxs) = req.session_filter {
        if ctxs.len() > MAX_RECALL_FILTER_ENTRIES {
            return Err(OpError::InvalidRequest(format!(
                "recall: session_filter must have <= {MAX_RECALL_FILTER_ENTRIES} entries"
            )));
        }
    }
    Ok(())
}

/// The Unix lower bound applies to source times on the instant axis.
fn passes_age_bound(bound: u64, created_at: Option<&CreatedAt>) -> bool {
    matches!(created_at.map(CreatedAt::value), Some(TimePoint::Instant(nanos)) if nanos >= i128::from(bound))
}

/// Build the response frame from a resolved answer.
///
/// **The frame carries the shape, not a cardinality.** `claims` is the answer
/// the resolution ladder read out of a cell and `memories` is the evidence for
/// it; a `PASSAGES` answer has no claim and its memories ARE the answer. The
/// three distinctions a count cannot carry — `EMPTY` against an empty
/// `PASSAGES`, `CONTESTED` against a `SET`, and why a cell is empty — each have
/// their own field here.
/// Decides the frame's `evidence_complete` once every part of it is
/// attached: the resolution's gaps, whether the required read finished
/// (`None` when the recall had none), the checked answer as the frame carries
/// it, and whether a set is a gap.
fn settle_evidence_complete(
    frame: &mut RecallResponseFrame,
    answer: &brain_planner::resolution::Answer,
    required_read_finished: Option<bool>,
    set_gapped: bool,
) {
    frame.evidence_complete =
        wire_evidence::EvidenceCompleteness::resolved(!answer.gaps.is_empty())
            .with_required_read(required_read_finished != Some(false))
            .with_checked_answer(frame)
            .with_gaps(set_gapped)
            .is_complete();
}

fn recall_frame(
    memories: Vec<MemoryResult>,
    answer: &brain_planner::resolution::Answer,
    declared_cell: Option<brain_protocol::envelope::response::ResolvedCell>,
    trace: Option<Box<RecallTrace>>,
) -> RecallResponseFrame {
    let shape = &answer.shape;
    let (claims, claims_next_cursor) = match shape {
        Shape::Singular(claim) => (vec![claim_view(claim)], Vec::new()),
        Shape::Set { claims, cursor } => (
            claims.iter().map(claim_view).collect(),
            cursor.clone().unwrap_or_default(),
        ),
        Shape::Contested(claims) => (claims.iter().map(claim_view).collect(), Vec::new()),
        // A scalar is a number over a filter set and an empty cell has no
        // claim to report; passages are memories and carry no claim at all.
        Shape::Scalar { .. } | Shape::Empty(_) | Shape::Passages(_) => (Vec::new(), Vec::new()),
    };
    let empty_reason = match shape {
        Shape::Empty(EmptyReason::NoSuchCell) => Some(EmptyReasonWire::NoCell),
        Shape::Empty(EmptyReason::State(_)) => Some(EmptyReasonWire::NoCurrentClaim),
        Shape::Empty(EmptyReason::NotInForce) => Some(EmptyReasonWire::NotInForce),
        _ => None,
    };
    // Only `NoCurrentClaim` names a state: nothing was ever claimed in a cell
    // that does not exist, and time eligibility is not a stored state (I7).
    let emptied_by_state = match shape {
        Shape::Empty(EmptyReason::State(currency)) => Some(ClaimStateWire::from(*currency)),
        _ => None,
    };
    let cumulative_count = u32::try_from(memories.len()).unwrap_or(u32::MAX);
    RecallResponseFrame {
        shape: shape_wire(shape),
        shape_disposition: disposition_wire(answer.reason.outcome),
        empty_reason,
        emptied_by_state,
        // The caller's own pair, echoed. A cell this handler invented would
        // read as one the engine chose, and §5b measured that derivation and
        // found it does not work.
        cell: declared_cell,
        claims,
        claims_next_cursor,
        evidence_complete: wire_evidence::EvidenceCompleteness::resolved(!answer.gaps.is_empty())
            .is_complete(),
        relevance: brain_protocol::ops::memory::RecallRelevanceWire::Unjudged,
        premise: None,
        memories,
        sets: Sets::default(),
        paths: Default::default(),
        is_final: true,
        cumulative_count,
        estimated_remaining: None,
        trace,
        event_result: None,
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
        checked_answer: None,
    }
}

/// The resolved shape, one for one. A shape is never widened to a neighbouring
/// one: `CONTESTED` reported as `SET` is what makes §6c unreachable from a
/// read.
fn shape_wire(shape: &Shape) -> AnswerShapeWire {
    match shape {
        Shape::Singular(_) => AnswerShapeWire::Singular,
        Shape::Set { .. } => AnswerShapeWire::Set,
        Shape::Contested(_) => AnswerShapeWire::Contested,
        Shape::Scalar { .. } => AnswerShapeWire::Scalar,
        Shape::Empty(_) => AnswerShapeWire::Empty,
        Shape::Passages(_) => AnswerShapeWire::Passages,
    }
}

/// How many answers a shape returned: one value, several, or none.
fn query_outcome(shape: &Shape) -> crate::QueryOutcome {
    let answers = match shape {
        Shape::Singular(_) | Shape::Scalar { .. } => 1,
        Shape::Set { claims, .. } | Shape::Contested(claims) => claims.len(),
        Shape::Passages(ids) => ids.len(),
        Shape::Empty(_) => 0,
    };
    match answers {
        0 => crate::QueryOutcome::None,
        1 => crate::QueryOutcome::Single,
        _ => crate::QueryOutcome::Many,
    }
}

/// Whether the caller asked for this shape, and whether the truth state
/// displaced what it asked for. `Displaced` names the state through `shape`
/// itself, so the state carried in the planner's outcome needs no second slot.
fn disposition_wire(
    outcome: ShapeOutcome,
) -> brain_protocol::envelope::response::ShapeDispositionWire {
    use brain_protocol::envelope::response::ShapeDispositionWire as D;
    match outcome {
        ShapeOutcome::NotDeclared => D::NotDeclared,
        ShapeOutcome::Honoured => D::Honoured,
        ShapeOutcome::Displaced(_) => D::Displaced,
    }
}

/// Project one claim onto the wire.
///
/// `object_entity_id` is carried separately from `object_label` because a
/// label alone cannot answer "is this an entity?", and guessing from the text
/// invents a link for every literal whose text equals an entity's name. An
/// entity object's canonical NAME is not rendered here: a name lives on a
/// mention sealed under the writing subject's key, so reading one is a keyed
/// store read that this projection does not take, and inventing a label from
/// the id would be worse than an empty one.
fn claim_view(claim: &brain_core::Statement) -> ClaimView {
    let (object_label, object_entity_id) =
        brain_planner::executor::claim_text::claim_object_display(&claim.object);
    let object_entity_id = object_entity_id.map(|id| id.to_bytes());
    let object_value = match &claim.object {
        brain_core::StatementObject::Value(value) => Some(
            brain_protocol::ops::statement::statement_value_to_wire(value),
        ),
        _ => None,
    };
    ClaimView {
        statement_id: claim.id.to_bytes(),
        object_label,
        object_entity_id,
        object_value,
        state: ClaimStateWire::from(claim.currency),
        polarity: brain_protocol::ops::statement::polarity_to_wire(claim.polarity),
        tier: claim.tier as u8,
        confidence: claim.confidence,
        valid_from_unix_nanos: claim.valid_from_unix_nanos.unwrap_or(0),
        valid_to_unix_nanos: claim.valid_to_unix_nanos.unwrap_or(0),
        evidence: Vec::new(),
    }
}

/// How the requested shape fared, on the wire. Unlike the frame's
/// `shape_disposition`, a displacement names the state that caused it.
fn resolution_outcome_wire(outcome: ShapeOutcome) -> RecallTraceResolutionOutcome {
    use RecallTraceResolutionOutcome as O;
    match outcome {
        ShapeOutcome::NotDeclared => O::NotDeclared,
        ShapeOutcome::Honoured => O::Honoured,
        ShapeOutcome::Displaced(DisplacingState::Contested) => O::DisplacedContested,
        ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::NoSuchCell)) => {
            O::DisplacedEmptyNoCell
        }
        ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::State(_))) => {
            O::DisplacedEmptyNoCurrentClaim
        }
        ShapeOutcome::Displaced(DisplacingState::Empty(EmptyReason::NotInForce)) => {
            O::DisplacedEmptyNotInForce
        }
        ShapeOutcome::Displaced(DisplacingState::OneCurrentClaim) => O::DisplacedOneCurrentClaim,
        ShapeOutcome::Displaced(DisplacingState::MultiValued) => O::DisplacedMultiValued,
    }
}

/// One evidence gap on the wire. A gap with no reason is a row no stage
/// recorded removing — the lanes never surfaced it — and stays reasonless
/// here.
fn gap_wire(gap: &EvidenceGap) -> RecallTraceGap {
    RecallTraceGap {
        item: dropped_id_wire(gap.item),
        reason: gap.reason.map(|reason| match reason {
            DropReason::Filter => RecallTraceDropReason::Filter,
            DropReason::Exclude => RecallTraceDropReason::Exclude,
            DropReason::Budget => RecallTraceDropReason::Budget,
            DropReason::Diversity => RecallTraceDropReason::Diversity,
            DropReason::LaneDeclined => RecallTraceDropReason::LaneDeclined,
        }),
    }
}

/// Filter a filter-chain / rerank-order list of the union `RankedItemId`
/// down to memory ids only, mapped to their `u128` wire form. This trace
/// path only ever needs to bridge the executor's cross-kind id union
/// (memory / statement / entity / relation, since the same executor also
/// serves the typed-graph QUERY path) down to RECALL's memory-only wire
/// shape — non-`Memory` variants are silently dropped here exactly as
/// `project_memory_results` already drops them from the answer set.
fn memory_ids_wire(ids: &[RankedItemId]) -> Vec<u128> {
    ids.iter()
        .filter_map(|id| match id {
            RankedItemId::Memory(mid) => Some(mid.raw()),
            _ => None,
        })
        .collect()
}

/// Kind-preserving counterpart to [`memory_ids_wire`] for filter steps that
/// can drop non-`Memory` items (supersession, as-of, and the final limit
/// truncation all operate on the fused `RankedItemId` set, which includes
/// `Statement`/`Entity`/`Relation` alongside `Memory`). Unlike
/// `memory_ids_wire`, nothing is discarded here — every variant maps to a
/// tagged `RecallTraceDroppedId` so the wire trace can tell a dropped
/// statement from a dropped memory.
fn dropped_ids_wire(ids: &[RankedItemId]) -> Vec<RecallTraceDroppedId> {
    ids.iter().copied().map(dropped_id_wire).collect()
}

/// One ranked item as its kind-tagged wire id.
fn dropped_id_wire(id: RankedItemId) -> RecallTraceDroppedId {
    match id {
        RankedItemId::Memory(mid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Memory,
            id: mid.raw(),
        },
        RankedItemId::Statement(sid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Statement,
            id: sid.0.as_u128(),
        },
        RankedItemId::Entity(eid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Entity,
            id: eid.0.as_u128(),
        },
        RankedItemId::Relation(rid) => RecallTraceDroppedId {
            kind: RankedItemKindWire::Relation,
            id: rid.0.as_u128(),
        },
    }
}

/// Translate the planner's `Retriever` directly to the substrate
/// `RetrieverNameWire`. Avoids round-tripping through the typed-graph
/// namespace's wire enum (which would require chained `From`s on
/// foreign types, an orphan-rule violation).
fn retriever_to_wire_name(r: brain_planner::retrieval::router::Retriever) -> RetrieverNameWire {
    use brain_planner::retrieval::router::Retriever as R;
    match r {
        R::Semantic => RetrieverNameWire::Semantic,
        R::Lexical => RetrieverNameWire::Lexical,
        R::Graph => RetrieverNameWire::Graph,
        R::Statement => RetrieverNameWire::Statement,
    }
}

mod subject_lane;
mod wire_evidence;

#[doc(hidden)]
pub use wire_evidence::project_required_evidence;

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
pub mod tests {
    use super::*;
    use brain_core::{EntityId, MemoryId, SessionId};
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::{BuildStep, InMemoryEntityKeys};
    use brain_planner::executor::{ResidentSpaceRecords, TermSummaryInstall, TermSummaryState};
    use brain_planner::query::SpaceCounts;
    use brain_planner::query::{LexicalState, VectorResidency};
    use brain_planner::retrieval::router::Retriever;
    use brain_storage::wal::Lsn;
    use std::collections::HashSet;
    use std::num::NonZeroUsize;

    /// A vocabulary identifier the read cannot use is an internal fault, not
    /// unavailable storage: it never tells the caller to retry, while a
    /// storage fault still does.
    #[test]
    fn a_vocabulary_fault_on_the_read_path_is_internal_not_retryable_storage() {
        use crate::error::ErrorCode;
        use brain_metadata::relation::types::RelationTypeOpError;
        use brain_planner::executor::ResidentSpaceRecordsError;

        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity");
        let fault = resident_recall_execution_error(
            identity,
            QueryExecutionError::Records(ResidentSpaceRecordsError::RecallRelationType(
                RelationTypeOpError::InvalidIdentifier {
                    reason: "name must match [a-z][a-z0-9_]*".into(),
                },
            )),
        );
        assert!(
            matches!(fault, OpError::RecallInvariant { .. }),
            "{fault:?}"
        );
        assert_eq!(fault.error_code(), ErrorCode::InternalError);
        assert!(!fault.to_string().contains("retry"), "{fault}");

        let storage = resident_recall_execution_error(
            identity,
            QueryExecutionError::Records(ResidentSpaceRecordsError::InvalidWalCursor),
        );
        assert!(matches!(storage, OpError::RecallRecords(_)), "{storage:?}");
    }

    #[test]
    fn resident_recall_lowering_keeps_typed_cause() {
        use crate::error::ErrorCode;
        use brain_planner::query::{ExactRecallLoweringError, UnsupportedShape};
        use std::error::Error as _;

        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity");
        let mut req = req_with_max(0);
        refuse_unsupported_resident_recall(&mut req).expect("supported recall");
        let (bound, _) = bind_resident_recall(
            &req,
            None,
            identity,
            Instant::now() + Duration::from_secs(30),
        )
        .expect("valid recall plan");
        let bare_lane = LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 1).unwrap());

        let error = lower_resident_recall(&bound, &bare_lane, None, &unread_context())
            .expect_err("bare lane must refuse");
        let expected = ExactRecallLoweringError::InvalidShape {
            operator: "LexicalTopK",
            cause: UnsupportedShape::ExpectedHydrate,
        };
        assert!(matches!(
            &error,
            OpError::RecallLowering(cause) if *cause == expected
        ));
        assert_eq!(error.error_code(), ErrorCode::InternalError);
        assert_eq!(error.to_string(), format!("internal error: {expected}"));
        assert_eq!(error.source().unwrap().downcast_ref(), Some(&expected));
    }

    #[test]
    fn resident_recall_execution_errors_keep_their_codes() {
        use crate::error::ErrorCode;
        use brain_planner::executor::QueryInterrupted;
        use brain_planner::query::QueryBudgetError;
        use std::error::Error as _;

        let scope = recall_error_test_scope();
        let cases = [
            (
                QueryInterrupted::Deadline(brain_core::deadline::DeadlineStage::Execute).into(),
                ErrorCode::QueryTimeout,
                "query deadline elapsed during execute",
            ),
            (
                QueryInterrupted::Cancelled.into(),
                ErrorCode::Cancelled,
                "query was cancelled",
            ),
            (
                QueryExecutionError::ScopeMismatch,
                ErrorCode::InternalError,
                "internal error: resident RECALL invariant failed: resident generation does not match the authorized query scope",
            ),
            (
                QueryExecutionError::InvalidRecallPlan,
                ErrorCode::InternalError,
                "internal error: physical plan does not match exact recall inputs",
            ),
            (
                QueryBudgetError::CeilingExceeded.into(),
                ErrorCode::InternalError,
                "internal error: operator resources exceed the budget ceiling",
            ),
            (
                QueryBudgetError::Overflow.into(),
                ErrorCode::InternalError,
                "internal error: query operator budget sum overflows",
            ),
            (
                ResidentSpaceRecordsError::SearchBudget {
                    resource: "candidates",
                    limit: 17,
                }
                .into(),
                ErrorCode::QuotaExceeded,
                "quota exceeded: space search exceeds its candidates budget of 17",
            ),
            (
                ResidentSpaceRecordsError::SearchBudget {
                    resource: "postings lookup step",
                    limit: 262_144,
                }
                .into(),
                ErrorCode::QuotaExceeded,
                "quota exceeded: space search exceeds its postings lookup step budget of 262144",
            ),
            (
                ResidentSpaceRecordsError::SearchBudget {
                    resource: "edge index entry",
                    limit: 16_384,
                }
                .into(),
                ErrorCode::QuotaExceeded,
                "quota exceeded: space search exceeds its edge index entry budget of 16384",
            ),
            (
                ResidentSpaceRecordsError::MemoryTable(redb::TableError::TableDoesNotExist(
                    "memories".into(),
                ))
                .into(),
                ErrorCode::InternalError,
                "storage for this namespace is temporarily unavailable; retry",
            ),
            (
                ResidentSpaceRecordsError::Access(
                    brain_planner::executor::SpaceAccessError::WriterHeld,
                )
                .into(),
                ErrorCode::Overloaded,
                "overloaded: space owner is busy",
            ),
        ];

        for (cause, code, message) in cases {
            let source_message = cause.to_string();
            let error = resident_recall_execution_error(scope, cause);
            assert_eq!(error.error_code(), code);
            assert_eq!(error.to_string(), message);
            if let OpError::SpaceWriteBackpressure {
                cause,
                retry_after_ms,
            } = &error
            {
                assert_eq!(*cause, crate::error::BackpressureCause::Busy);
                assert_eq!(retry_after_ms.get(), 1000);
                assert!(error.source().is_none());
                continue;
            }
            assert_eq!(error.source().unwrap().to_string(), source_message);
            match &error {
                OpError::RecallInterrupted(cause) => {
                    assert_eq!(error.source().unwrap().downcast_ref(), Some(cause));
                }
                OpError::RecallInvariant {
                    scope: actual,
                    source,
                } => {
                    assert_eq!(**actual, scope);
                    assert!(std::ptr::eq(
                        error
                            .source()
                            .unwrap()
                            .downcast_ref::<QueryExecutionError>()
                            .unwrap(),
                        source
                    ));
                }
                OpError::RecallPlan(cause) => {
                    assert!(std::ptr::eq(
                        error.source().unwrap().downcast_ref().unwrap(),
                        cause
                    ));
                }
                OpError::RecallQuota(cause) | OpError::RecallRecords(cause) => {
                    assert_eq!(
                        matches!(&error, OpError::RecallQuota(_)),
                        code == ErrorCode::QuotaExceeded
                    );
                    assert!(std::ptr::eq(
                        error.source().unwrap().downcast_ref().unwrap(),
                        cause
                    ));
                }
                other => panic!("expected a typed resident RECALL error, got {other:?}"),
            }
        }
    }

    fn recall_error_test_scope() -> brain_storage::SpaceIdentity {
        let (_root, _resident, permit) = recall_test_resident();
        permit.identity()
    }

    /// One published, empty generation held open, with one reader admitted on it.
    pub fn recall_test_resident() -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
    ) {
        recall_test_resident_holding(0)
    }

    /// One published generation holding `rows` active memory rows, held open, with
    /// one reader admitted on it. The rows carry no text or vectors.
    pub fn recall_test_resident_holding(
        rows: u32,
    ) -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
    ) {
        recall_test_resident_filed(rows, None)
    }

    /// The space key [`recall_test_resident_filed`] seals its term key under.
    fn recall_test_space_key(
        subject: Option<brain_core::SubjectId>,
    ) -> Result<brain_metadata::InMemoryEntityKeys, brain_metadata::GenerationKeyError> {
        assert!(subject.is_none(), "the fixture uses only the space key");
        Ok(InMemoryEntityKeys::new([8; 32]))
    }

    /// [`recall_test_resident_holding`] with, when `text` is given, the lexical
    /// postings of `text(slot)` filed for each row under a term key sealed by
    /// [`recall_test_space_key`]. The rows still carry no text or vectors.
    fn recall_test_resident_filed(
        rows: u32,
        text: Option<fn(u64) -> &'static str>,
    ) -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
    ) {
        recall_test_resident_seeded(rows, text, |_, _, _| {})
    }

    fn build_term_summary(records: &ResidentSpaceRecords, read: &ResidentSpaceRead) {
        let writer = records.try_write(read.identity()).unwrap();
        let mut job = writer
            .begin_term_summary_build(&InMemoryEntityKeys::new([8; 32]))
            .unwrap()
            .expect("a wanted term summary starts building");
        while job.step(NonZeroUsize::MIN).unwrap() == BuildStep::More {}
        let finished = job.finish().unwrap();
        assert_eq!(
            writer.install_term_summary(finished).unwrap(),
            TermSummaryInstall::Installed
        );
    }

    fn recall_test_resident_seeded(
        rows: u32,
        text: Option<fn(u64) -> &'static str>,
        seed: impl FnOnce(
            &redb::WriteTransaction,
            brain_metadata::RowScope,
            brain_storage::SpaceIdentity,
        ),
    ) -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
    ) {
        use brain_core::{NamespaceId, SpaceId};
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_metadata::{
            GenerationKeyState, GenerationRootKeys, MetadataDb, PublishedSpaceRecords,
            SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
            StagedSpaceRegistration,
        };
        use brain_planner::executor::ResidentSpaceRecords;
        use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
        use std::num::{NonZeroU64, NonZeroUsize};

        let root = tempfile::tempdir().unwrap();
        let namespace = NamespaceId(7);
        let catalog =
            NamespaceCatalog::reconcile(root.path(), &[(namespace.raw(), "fixture".into())])
                .unwrap();
        let locator = catalog.lookup(namespace).unwrap();
        std::fs::create_dir_all(locator.root()).unwrap();
        let control = MetadataDb::open(locator.metadata_db()).unwrap();
        let limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(1024 * 1024).unwrap();
        SpacePlacements::new(control.db(), locator.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let mut continuation = SpacePublicationContinuation::new(
            &control,
            &catalog,
            namespace,
            &mut custody,
            &ring,
            cache,
            limit,
        )
        .unwrap();
        let registration = StagedSpaceRegistration::new(
            locator.uuid(),
            SpaceId::from([7; 16]),
            [4; 16],
            19,
            "fixture".into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            continuation.provision_first(registration).unwrap()
        else {
            panic!("fixture must publish its generation");
        };
        let active = continuation
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let scope = active.intent().identity();
        let paths = SpaceGenerationPaths::new(root.path(), &locator, scope).unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(scope, &mut custody, &ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("fixture generation must have a live key");
        };
        if rows > 0 {
            use brain_metadata::tables::memory::MemoryMetadata;
            let records = redb::Database::open(paths.records()).unwrap();
            let txn = records.begin_write().unwrap();
            {
                let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                for slot in 1..=u64::from(rows) {
                    let id = MemoryId::pack(namespace.raw(), slot, 1);
                    let row = MemoryMetadata::new_active(
                        id,
                        namespace,
                        scope.space(),
                        SessionId(1),
                        slot,
                        1,
                        None,
                        brain_core::TrustTier::Observed,
                        brain_core::MemoryKind::Episodic,
                        [0; 16],
                        0.5,
                        0,
                        1,
                    );
                    memories.insert(id.to_be_bytes(), &row).unwrap();
                }
            }
            if let Some(text) = text {
                use brain_metadata::LexicalAnalyzer;
                use brain_planner::executor::ProcessLexicalAnalyzer;
                let keys = recall_test_space_key(None).unwrap();
                let key = brain_metadata::ensure_lexical_key(
                    &txn,
                    Some(&keys),
                    namespace.raw(),
                    scope.space(),
                )
                .unwrap();
                for slot in 1..=u64::from(rows) {
                    let mut terms = Vec::new();
                    ProcessLexicalAnalyzer.terms(text(slot), &mut terms);
                    let digests: Vec<_> = terms.iter().map(|term| key.digest(term)).collect();
                    brain_metadata::insert_terms(
                        &txn,
                        MemoryId::pack(namespace.raw(), slot, 1),
                        &digests,
                    )
                    .unwrap();
                }
            }
            let row_scope = brain_metadata::RowScope::new(namespace, scope.space());
            seed(&txn, row_scope, scope);
            // Reads select each memory through its published version image.
            {
                use brain_metadata::tables::memory::MemoryVersion;
                use redb::ReadableTable;
                let rows = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut writer = brain_metadata::VersionWriter::open(&txn, row_scope).unwrap();
                for entry in rows.iter().unwrap() {
                    let row = entry.unwrap().1.value();
                    MemoryVersion::publish(
                        &mut writer,
                        brain_metadata::RecordStamp::new(1, 1, 0),
                        &row,
                    )
                    .unwrap();
                }
            }
            txn.commit().unwrap();
        }
        let pin = PublishedSpaceRecords::pin(&paths, active, snapshot).unwrap();
        let resident = ResidentSpaceRecords::open(pin, namespace, &catalog, cache).unwrap();
        let permit = resident.try_read(scope).unwrap();
        (root, resident, permit)
    }

    /// Minimal memory result for testing response encoding.
    fn mr_min(id: u128) -> MemoryResult {
        MemoryResult {
            attachments: Vec::new(),
            speaker: None,
            claims: Default::default(),
            matched_question: None,
            exchange: Vec::new(),
            memory_id: id,
            text: String::new(),
            similarity_score: 0.0,
            confidence: 0.0,
            salience_now: 0.0,
            kind: MemoryKindWire::Semantic,
            space_id: [0u8; 16],
            session_id: 0,
            session_ordinal: None,
            lifecycle: MemoryLifecycleWire::Current,
            counts: Known::Unknown {
                reason: UnknownReason::Unavailable,
            },
            pipeline: MemoryPipelineWire::Unknown {
                reason: UnknownReason::Unavailable,
            },
            ingested_at: 0,
            edges: None,
            graph: None,
            contributing_retrievers: Vec::new(),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            lsn: 0,
            flags: 0,
            consolidated_at_unix_nanos: None,
            created_at: None,
            promoted_assertion: None,
            edges_out_count: 0,
            edges_in_count: 0,
        }
    }

    fn anchor_set(ids: &[EntityId]) -> HashSet<EntityId> {
        ids.iter().copied().collect()
    }

    fn veyrana() -> EntityId {
        EntityId::from_bytes([0xA1; 16])
    }

    fn coravine() -> EntityId {
        EntityId::from_bytes([0xC2; 16])
    }

    /// A drop changes the answer, so the answer says so: a gap appears and
    /// NAMES the stage, which is what makes a short
    /// answer diagnosable rather than merely short.
    ///
    /// The shape does not move: a thinned candidate set changes what is CITED
    /// and never what is TRUE (I10).
    #[test]
    fn an_attribution_drop_is_a_gap_naming_its_stage() {
        let kept = RankedItemId::Memory(MemoryId::from_raw(11));
        let dropped = RankedItemId::Memory(MemoryId::from_raw(22));

        let whole = crate::resolution::resolve_passages(&[kept], Some(10), 0, &[])
            .expect("resolve with no drops");
        assert!(
            whole.gaps.is_empty(),
            "nothing was dropped, so nothing is missing"
        );

        let short = crate::resolution::resolve_passages(
            &[kept],
            Some(10),
            0,
            &[(dropped, DropReason::Filter)],
        )
        .expect("resolve with one attribution drop");
        assert_eq!(
            short.gaps.len(),
            1,
            "a dropped candidate must make the evidence incomplete"
        );
        assert_eq!(short.gaps[0].item, dropped);
        assert_eq!(
            short.gaps[0].reason,
            Some(DropReason::Filter),
            "the gap must attribute the drop, not merely count it"
        );
        match &short.shape {
            Shape::Passages(items) => {
                assert_eq!(items, &[kept], "the dropped candidate must not come back");
            }
            other => panic!("RECALL declares no cell, so the shape is PASSAGES: {other:?}"),
        }
    }

    // ---- the attribution functions that had no caller anywhere ----

    /// `statement_admits` reads a CLAIM's own roles, where the memory gate
    /// reads a memory's. Subject and object both bind; an unanchored cue
    /// admits everything, which is the same no-op direction the memory gate
    /// takes.
    ///
    /// Until this test it had no caller and no test in the tree, so nothing
    /// had ever exercised it from outside its own module.
    #[test]
    fn statement_admits_reads_the_claims_own_roles() {
        use brain_core::{
            EvidenceRef, ExtractorId, Polarity, PredicateId, Statement, StatementId, StatementKind,
            StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
        };
        use brain_metadata::attribution::statement_admits;

        let about_coravine = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(coravine()),
            PredicateId::from(42),
            StatementObject::Value(StatementValue::Text("hand-carved tray".into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::default(),
            ExtractorId::from(0),
            0,
            1,
        );
        assert!(statement_admits(
            &about_coravine,
            &anchor_set(&[coravine()])
        ));
        assert!(!statement_admits(
            &about_coravine,
            &anchor_set(&[veyrana()])
        ));
        assert!(
            statement_admits(&about_coravine, &HashSet::new()),
            "an unanchored cue admits every claim"
        );

        let told_veyrana = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(coravine()),
            PredicateId::from(43),
            StatementObject::Entity(veyrana()),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::default(),
            ExtractorId::from(0),
            0,
            1,
        );
        assert!(
            statement_admits(&told_veyrana, &anchor_set(&[veyrana()])),
            "an entity OBJECT is a role, so it binds"
        );
    }

    /// `subject_is_entity` separates a RESOLVED subject from one that is not an
    /// entity at all. Only a resolved subject can carry the aboutness
    /// comparison: a memory-subject claim is about its source memory, and a
    /// pending one is a resolution that could not decide.
    ///
    /// Until this test it had no caller and no test in the tree.
    #[test]
    fn subject_is_entity_separates_a_resolved_subject_from_one_that_is_not() {
        use brain_core::SubjectRef;
        use brain_metadata::attribution::subject_is_entity;

        assert!(subject_is_entity(SubjectRef::Entity(veyrana())));
        assert!(!subject_is_entity(SubjectRef::Memory(MemoryId::from_raw(
            7
        ))));
    }

    /// Only a PERSON anchor can carry the comparison the gate makes. A place,
    /// an event or a concept offers no second person to be confused with, so
    /// `person_anchors` keeps person-typed anchors and nothing else — and an
    /// anchor set emptied that way leaves the gate inactive.
    #[test]
    fn only_a_person_anchor_can_carry_the_comparison() {
        use brain_metadata::attribution::type_is_person;

        assert!(type_is_person("Person"));
        for not_a_person in ["Venue", "Conference", "Organisation"] {
            assert!(!type_is_person(not_a_person));
        }
    }

    #[test]
    fn age_bound_requires_a_comparable_source_time() {
        let civil = CreatedAt::new(
            TimePoint::Civil(
                brain_core::time::CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).unwrap(),
            ),
            brain_core::time::TimePrecision::Minute,
            None,
        )
        .unwrap();
        assert!(!passes_age_bound(0, Some(&civil)));
        assert!(!passes_age_bound(0, None));
    }

    #[test]
    fn age_bound_is_inclusive_on_source_instants() {
        let instant = |nanos| {
            CreatedAt::new(
                TimePoint::Instant(nanos),
                brain_core::time::TimePrecision::Nanos,
                None,
            )
            .unwrap()
        };
        assert!(!passes_age_bound(2025, Some(&instant(2020))));
        assert!(passes_age_bound(2025, Some(&instant(2025))));
        assert!(passes_age_bound(2025, Some(&instant(2026))));
    }

    #[test]
    fn memory_ids_wire_keeps_only_memory_variants() {
        let mem = MemoryId::from_raw(0x42);
        let ids = vec![
            RankedItemId::Memory(mem),
            RankedItemId::Statement(brain_core::StatementId::new()),
            RankedItemId::Entity(EntityId::new()),
            RankedItemId::Relation(brain_core::RelationId::new()),
        ];
        assert_eq!(memory_ids_wire(&ids), vec![mem.raw()]);
    }

    #[test]
    fn memory_ids_wire_empty_input_is_empty_output() {
        assert!(memory_ids_wire(&[]).is_empty());
    }

    #[test]
    fn dropped_ids_wire_kind_tags_every_variant() {
        let mem = MemoryId::from_raw(0x42);
        let sid = brain_core::StatementId::new();
        let eid = EntityId::new();
        let rid = brain_core::RelationId::new();
        let ids = vec![
            RankedItemId::Memory(mem),
            RankedItemId::Statement(sid),
            RankedItemId::Entity(eid),
            RankedItemId::Relation(rid),
        ];
        let wire = dropped_ids_wire(&ids);
        assert_eq!(
            wire,
            vec![
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Memory,
                    id: mem.raw(),
                },
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Statement,
                    id: sid.0.as_u128(),
                },
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Entity,
                    id: eid.0.as_u128(),
                },
                RecallTraceDroppedId {
                    kind: RankedItemKindWire::Relation,
                    id: rid.0.as_u128(),
                },
            ]
        );
    }

    #[test]
    fn dropped_ids_wire_empty_input_is_empty_output() {
        assert!(dropped_ids_wire(&[]).is_empty());
    }

    /// Valid baseline for normalization tests.
    fn req_with_max(max_results: u32) -> RecallRequest {
        RecallRequest {
            scope: Default::default(),
            cue_text: "cue".into(),
            subject_name: String::new(),
            max_results,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: Default::default(),
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            txn_id: None,
            trace: false,
            act_as: None,
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        }
    }

    fn event_scope() -> QueryScope {
        QueryScope::from_authorized(
            brain_storage::SpaceIdentity::new(
                brain_storage::NamespaceUuid::from_bytes([1; 16]),
                brain_core::SpaceId(uuid::Uuid::from_u128(1)),
                uuid::Uuid::from_u128(2),
            )
            .unwrap(),
        )
    }

    #[test]
    fn structured_event_inputs_share_the_query_engine() {
        use brain_planner::query::RowOperator;

        let mut request = req_with_max(1);
        let operand = EventOperandWire::new([EntityId::from_bytes([2; 16])], []).unwrap();
        request.event_operator = Some(EventOperatorWire::Intersect {
            operands: vec![operand.clone(), operand.clone()],
            projection: EventProjectionWire::EventId {},
            page_size: Some(1),
            cursor: None,
        });
        let (event, _) = EventRecall::prepare(&request).unwrap().unwrap();
        let plan = event.operator.bind(event_scope(), None).unwrap();
        assert!(matches!(plan.operator(), RowOperator::Project(_)));
        let reduced = &plan.inputs()[0];
        assert!(matches!(reduced.operator(), RowOperator::Distinct(_)));
        let join = &reduced.inputs()[0];
        assert!(matches!(join.operator(), RowOperator::Join { .. }));
        for distinct in join.inputs() {
            assert!(matches!(distinct.operator(), RowOperator::Distinct(_)));
            assert!(matches!(
                distinct.inputs()[0].operator(),
                RowOperator::Filter(_)
            ));
            assert!(matches!(
                distinct.inputs()[0].inputs()[0].operator(),
                RowOperator::Seek { .. }
            ));
        }
        request.event_operator = Some(EventOperatorWire::CountDistinct {
            operand,
            projection: EventProjectionWire::EventId {},
        });
        let (event, _) = EventRecall::prepare(&request).unwrap().unwrap();
        let plan = event.operator.bind(event_scope(), None).unwrap();
        assert!(matches!(
            plan.inputs()[0].operator(),
            RowOperator::Aggregate { .. }
        ));
    }

    #[test]
    fn existing_event_continuations_retain_their_scope() {
        use brain_planner::query::{RowOperator, SeekConstraint};
        let mut request = req_with_max(1);
        let actor = EntityId::from_bytes([2; 16]);
        let operation = |actor, page_size, cursor| EventOperatorWire::List {
            operand: EventOperandWire::new([actor], []).unwrap(),
            projection: EventProjectionWire::EventId {},
            page_size: Some(page_size),
            cursor,
        };
        request.event_operator = Some(operation(actor, 1, None));
        let (first, _) = EventRecall::prepare(&request).unwrap().unwrap();
        request.event_operator = Some(operation(actor, 2, Some(vec![42].into())));
        let (resumed, cursor) = EventRecall::prepare(&request).unwrap().unwrap();
        assert_eq!(cursor, Some(&[42][..]));
        assert_eq!(first.digest(), resumed.digest());
        let after = EventDistinctKey::EventId(brain_core::nodes::EventId::from_bytes([7; 16]));
        let plan = resumed.operator.bind(event_scope(), Some(&after)).unwrap();
        assert_eq!(plan.contract().scope(), event_scope());
        let seek = &plan.inputs()[0].inputs()[0].inputs()[0];
        let RowOperator::Seek {
            constraint: SeekConstraint::Range { lower, .. },
            ..
        } = seek.operator()
        else {
            panic!("continuation has no seek range");
        };
        assert_eq!(
            lower,
            &std::ops::Bound::Excluded(brain_planner::query::Scalar::Bytes(Box::new([7; 16])))
        );
        request.event_operator = Some(operation(EntityId::from_bytes([3; 16]), 2, None));
        let (changed, _) = EventRecall::prepare(&request).unwrap().unwrap();
        assert_ne!(first.digest(), changed.digest());
    }

    #[test]
    fn resident_recall_trace_lists_graph_lane() {
        use brain_planner::query::OperatorBudget;

        let space = brain_core::SpaceId(uuid::Uuid::from_u128(7));
        let direct = RankedItemId::Memory(MemoryId::pack(1, 1, 1));
        let reached = RankedItemId::Memory(MemoryId::pack(1, 2, 1));
        let ids = [direct, reached];
        let answer = crate::resolution::resolve_passages(&ids, Some(2), 0, &[]).unwrap();
        let counts = OperatorBudget::new(5, 1, 0, 0);
        let operator = OperatorMetrics::new(counts, counts, Duration::from_millis(3)).unwrap();
        let candidates = [brain_index::RankedItem {
            id: reached,
            rank: 1,
            score: 0.5,
            snippet: None,
        }];
        let stages = ResidentTraceStages {
            statements: Vec::new(),
            statement_sources: &[],
            lexical: None,
            semantic: None,
            graph: Some(ResidentTraceLane {
                operator,
                candidate_limit: 4096,
                statement_exhaustion: None,
                candidates: &candidates,
                predicate_evaluations: 0,
                predicate_rejections: 0,
                confidence_rejections: 0,
                frame_opens: 0,
                rows_scored: 0,
                dead_rows: 0,
                source_rows: 5,
                posting_entries: 0,
            }),
            graph_only: &[reached],
            diagnostics: None,
            occurrence: Default::default(),
            limit: None,
            fusion_details: &[],
            weighing: None,
            dropped_by_limit: &[],
            operators: String::new(),
            elapsed: Duration::from_millis(4),
        };
        let trace = resident_recall_trace(
            Some(stages),
            space,
            CueEmbedReport::default(),
            VectorRead::default(),
            &ids,
            &answer,
        )
        .unwrap();
        let [_, _, graph] = trace.retrievers.as_slice() else {
            panic!("expected lexical, semantic and graph retrievers");
        };
        assert_eq!(graph.name, RetrieverNameWire::Graph);
        assert_eq!(graph.status, RecallTraceRetrieverStatus::Success);
        assert_eq!(graph.status_detail, "limit=4096 edge_entries_read=5");
        assert_eq!(graph.candidate_count, 1);
        assert_eq!(graph.candidates[0].item_id, MemoryId::pack(1, 2, 1).raw());
        assert_eq!(
            trace.assembly.graph_only,
            vec![MemoryId::pack(1, 2, 1).raw()]
        );

        let untraced_graph = ResidentTraceStages {
            statements: Vec::new(),
            statement_sources: &[],
            lexical: None,
            semantic: None,
            graph: None,
            graph_only: &[],
            diagnostics: None,
            occurrence: Default::default(),
            limit: None,
            fusion_details: &[],
            weighing: None,
            dropped_by_limit: &[],
            operators: String::new(),
            elapsed: Duration::ZERO,
        };
        let trace = resident_recall_trace(
            Some(untraced_graph),
            space,
            CueEmbedReport::default(),
            VectorRead::default(),
            &ids,
            &answer,
        )
        .unwrap();
        assert_eq!(trace.retrievers.len(), 2);
        assert!(trace.assembly.graph_only.is_empty());
    }

    #[test]
    fn the_degraded_marker_reports_the_reading_that_lost_the_most() {
        let lane = |path, complete| VectorReadOutcome {
            path,
            complete,
            rows_visited: 1,
            rows_scored: 1,
            elapsed: Duration::ZERO,
        };
        let ann = VectorPath::Ann {
            ef: std::num::NonZeroUsize::new(64).unwrap(),
        };
        let ivf = VectorPath::Ivf {
            lists: std::num::NonZeroUsize::MIN,
        };
        let paths = [VectorPath::Exact, ann, ivf, VectorPath::ExactBounded];
        for path in paths {
            for walk in [false, true] {
                for complete in [false, true] {
                    let read = Some(lane(path, complete));
                    for slots in [false, true] {
                        assert_eq!(
                            recall_degraded(true, read, slots, walk),
                            Some(RecallDegradedWire::SemanticUnavailable)
                        );
                        let expected = if !complete {
                            Some(RecallDegradedWire::SemanticPartial)
                        } else if slots {
                            Some(RecallDegradedWire::SlotsPartial)
                        } else if path == ann || path == ivf {
                            Some(RecallDegradedWire::SemanticApproximate)
                        } else if walk {
                            Some(RecallDegradedWire::GraphWalk)
                        } else {
                            None
                        };
                        assert_eq!(
                            recall_degraded(false, read, slots, walk),
                            expected,
                            "{path:?} complete={complete} slots={slots} walk={walk}"
                        );
                    }
                }
            }
        }
        assert_eq!(recall_degraded(false, None, false, false), None);
        assert_eq!(
            recall_degraded(false, None, false, true),
            Some(RecallDegradedWire::GraphWalk)
        );
        assert_eq!(
            recall_degraded(false, None, true, true),
            Some(RecallDegradedWire::SlotsPartial)
        );
    }

    #[test]
    fn resident_recall_trace_projects_measured_stages() {
        use brain_planner::query::OperatorBudget;
        use brain_planner::retrieval::fusion::RetrieverContribution;

        let space = brain_core::SpaceId(uuid::Uuid::from_u128(7));
        let memory_ids: Vec<_> = (1..=80).map(|slot| MemoryId::pack(1, slot, 1)).collect();
        let expected: Vec<_> = memory_ids.iter().map(|id| id.raw()).collect();
        let fused_ids: Vec<_> = memory_ids.into_iter().map(RankedItemId::Memory).collect();
        let ids = &fused_ids[..1];
        let dropped = &fused_ids[1..];
        let answer = crate::resolution::resolve_passages(ids, Some(1), 0, &[]).unwrap();
        let measured = |rows, candidates, millis| {
            let counts = OperatorBudget::new(rows, candidates, 0, 0);
            OperatorMetrics::new(counts, counts, Duration::from_millis(millis)).unwrap()
        };
        let candidates: Vec<_> = fused_ids
            .iter()
            .take(64)
            .map(|&id| brain_index::RankedItem {
                id,
                rank: 1,
                score: 0.875,
                snippet: None,
            })
            .collect();
        let fusion_details: Vec<_> = fused_ids
            .iter()
            .map(|&id| FusedItem {
                id,
                fused_score: 0.125,
                contributing: vec![RetrieverContribution {
                    retriever: Retriever::Semantic,
                    rank: 1,
                    raw_score: 0.875,
                }],
                rerank_score: None,
            })
            .collect();
        let over_wire_count = u64::from(u32::MAX) + 1;
        let weighing = WeighingAccount::new(over_wire_count + 1, &[], &[]);
        let stages = ResidentTraceStages {
            statements: Vec::new(),
            statement_sources: &[],
            lexical: None,
            graph: None,
            graph_only: &[],
            diagnostics: None,
            occurrence: Default::default(),
            semantic: Some(ResidentTraceLane {
                operator: measured(84, over_wire_count, 4),
                candidate_limit: 80,
                statement_exhaustion: None,
                candidates: &candidates,
                predicate_evaluations: 83,
                predicate_rejections: 1,
                confidence_rejections: 1,
                frame_opens: 81,
                rows_scored: 81,
                dead_rows: 1,
                source_rows: 84,
                posting_entries: 0,
            }),
            limit: Some(measured(0, 1, 0)),
            fusion_details: &fusion_details,
            weighing: Some(&weighing),
            dropped_by_limit: dropped,
            operators: resident_operator_detail([
                ("lexical-access", Estimate::Estimated(0), None),
                (
                    "semantic-access",
                    Estimate::Exact(84),
                    Some(measured(84, over_wire_count, 4)),
                ),
                (
                    "semantic-filter",
                    Estimate::Unknown,
                    Some(measured(82, 83, 1)),
                ),
                (
                    "single-lane-rrf",
                    Estimate::Unknown,
                    Some(measured(80, 80, 1)),
                ),
                ("limit", Estimate::Unknown, Some(measured(1, 80, 0))),
                ("hydrate", Estimate::Unknown, Some(measured(1, 1, u64::MAX))),
            ]),
            elapsed: Duration::from_millis(10),
        };

        use brain_protocol::ResponseBody;

        let cue_embed = CueEmbedReport {
            ms: 2.0,
            hedge: crate::HedgeOutcome::HedgeWon,
            semantic_unavailable: false,
        };
        let untraced =
            resident_recall_trace(None, space, cue_embed, VectorRead::default(), ids, &answer);
        assert!(untraced.is_none());
        let payload =
            ResponseBody::Recall(recall_frame(Vec::new(), &answer, None, untraced)).encode();
        let fields: ciborium::Value = ciborium::from_reader(payload.as_slice()).unwrap();
        assert!(fields
            .as_map()
            .unwrap()
            .iter()
            .all(|(key, _)| key.as_text() != Some("trace")));

        let planned = VectorAccess::plan(
            84,
            &VectorAccessStats::new(
                brain_planner::query::AnnState::Absent,
                brain_planner::query::VectorCosts::new(
                    Some(Duration::from_micros(10)),
                    None,
                    Some(Duration::from_millis(1)),
                ),
                Duration::from_millis(1),
                std::num::NonZeroUsize::new(64).unwrap(),
            ),
            std::num::NonZeroUsize::new(10).unwrap(),
        );
        assert_eq!(planned.path(), VectorPath::ExactBounded);
        let vector = VectorRead {
            planned: Some(planned),
            outcome: Some(VectorReadOutcome {
                path: VectorPath::ExactBounded,
                complete: false,
                rows_visited: 42,
                rows_scored: 40,
                elapsed: Duration::from_micros(450),
            }),
            disk_ivf: None,
            planning: None,
            binding: None,
            slots_partial: false,
        };
        let trace = resident_recall_trace(Some(stages), space, cue_embed, vector, ids, &answer);
        let payload = ResponseBody::Recall(recall_frame(Vec::new(), &answer, None, trace)).encode();
        let ResponseBody::Recall(decoded) =
            ResponseBody::decode(brain_protocol::Opcode::RecallResp, &payload).unwrap()
        else {
            panic!("expected a native RECALL response");
        };
        let trace = decoded.trace.unwrap();
        let [lexical, semantic] = trace.retrievers.as_slice() else {
            panic!("expected lexical and semantic retrievers");
        };
        assert_eq!(lexical.status, RecallTraceRetrieverStatus::Skipped);
        assert_eq!(
            lexical.status_detail,
            concat!(
                "no query signal | operators lexical-access:estimated(0):skipped",
                " semantic-access:exact(84):84,4294967296,4000,0,0",
                " semantic-filter:unknown:82,83,1000,0,0",
                " single-lane-rrf:unknown:80,80,1000,0,0",
                " limit:unknown:1,80,0,0,0",
                " hydrate:unknown:1,1,18446744073709551615,0,0",
            ),
        );
        assert_eq!(semantic.status, RecallTraceRetrieverStatus::Success);
        assert_eq!(
            semantic.status_detail,
            "predicate_evaluations=83 predicate_rejections=1 confidence_rejections=1",
        );
        assert_eq!(semantic.candidate_count, u32::MAX);
        assert_eq!(semantic.candidates[0].item_id, expected[0]);
        assert_eq!(semantic.candidates[0].score, 0.875);
        assert_eq!(semantic.latency_ms, 4.0);
        assert_eq!(
            trace.space_reads,
            vec![RecallTraceSpaceRead {
                space: *space.0.as_bytes(),
                tip: None,
                coverage: RecallTraceCoverage::Behind,
                strategy: RecallTraceReadStrategy::Rescore,
                frames_opened: Some(81),
                rows_visited: Some(42),
                rows_scored: Some(40),
                rows_dropped_dead: Some(1),
                hits: over_wire_count,
                latency_micros: 450,
                planned: Some(RecallTraceVectorPlan {
                    path: RecallTraceVectorPath::ExactBounded,
                    regime: RecallTraceVectorRegime::Unfiltered,
                    ef: None,
                    rows: Some(84),
                    estimate_micros: Some(840),
                    share_micros: planned
                        .share()
                        .map(|share| u64::try_from(share.as_micros()).unwrap()),
                    index_wanted: true,
                }),
                disk_ivf: None,
            }],
        );
        assert_eq!(trace.filter_chain.before, u32::MAX);
        assert_eq!(trace.filter_chain.after_type, u32::MAX);
        assert_eq!(trace.filter_chain.after_temporal, u32::MAX);
        assert_eq!(trace.filter_chain.after_confidence, u32::MAX);
        assert_eq!(trace.filter_chain.after_tombstone, u32::MAX);
        assert_eq!(trace.filter_chain.after_supersession, u32::MAX);
        assert!(trace.filter_chain.dropped_by_confidence.is_empty());
        assert_eq!(trace.filter_chain.after_as_of, u32::MAX);
        assert_eq!(trace.filter_chain.after_limit, 1);
        assert_eq!(
            trace.filter_chain.dropped_by_limit,
            expected[1..]
                .iter()
                .map(|&id| RecallTraceDroppedId {
                    kind: RankedItemKindWire::Memory,
                    id,
                })
                .collect::<Vec<_>>(),
        );
        assert_resident_trace_fits_native_response(&trace);
        let rerank = trace.rerank.unwrap();
        assert!(!rerank.applied);
        assert_eq!(rerank.candidates, 0);
        assert_eq!(rerank.latency_ms, 0.0);
        assert!(rerank.before_order.is_empty());
        assert!(rerank.after_order.is_empty());
        let fusion = trace.fusion.unwrap();
        assert_eq!(fusion.items.len(), expected.len());
        for (item, id) in fusion.items.iter().zip(expected) {
            assert_eq!(item.memory_id, id);
            assert_eq!(item.rrf_score, 0.125);
            assert_eq!(
                item.lane_scores,
                vec![(retriever_to_wire_name(Retriever::Semantic), 0.875)],
            );
        }
        assert_eq!(trace.embed.cue_latency_ms, 0.0);
        assert_eq!(trace.embed.query_latency_ms, 2.0);
        assert!(trace.embed.query_hedge_fired);
        assert!(trace.embed.query_hedge_won);
        assert_eq!(trace.total_latency_ms, 12.0);
    }

    fn assert_resident_trace_fits_native_response(sample: &RecallTrace) {
        use brain_protocol::envelope::response::EdgeView;
        use brain_protocol::ops::memory::{
            MemoryPipelineCauseWire, MemoryPipelineStageWire, MemoryRowCounts,
        };
        use brain_protocol::shared::primitives::EdgeKindWire;

        // Resident ceilings from brain-planner/src/executor/resident_exact_recall.rs:19–23.
        // The frame reserves space for all hydrated text and edges at MAX_RECALL_RESULTS.
        const FUSED_CEILING: usize = 65_536 + 4096 + MAX_RECALL_RESULTS as usize;
        const TEXT_BUDGET: usize = 8 * 1024 * 1024;
        const EDGE_BUDGET: usize = 4096;
        const ENVELOPE_RESERVE: usize = crate::handlers::recall::RECALL_ENVELOPE_RESERVE_BYTES;
        let hit_count = MAX_RECALL_RESULTS as usize;
        let lanes = [
            retriever_to_wire_name(Retriever::Semantic),
            retriever_to_wire_name(Retriever::Lexical),
        ];
        let score = f32::from_bits(0x3f00_0001);
        let mut trace = sample.clone();
        trace.fusion = Some(RecallTraceFusion {
            items: vec![
                RecallTraceFusionItem {
                    memory_id: u128::MAX,
                    rrf_score: score,
                    lane_scores: lanes.into_iter().map(|lane| (lane, score)).collect(),
                };
                FUSED_CEILING
            ],
        });
        trace.filter_chain.dropped_by_limit = vec![
            RecallTraceDroppedId {
                kind: RankedItemKindWire::Memory,
                id: u128::MAX
            };
            FUSED_CEILING
        ];
        // Salience and summary drops keep at most 64 ids each (TRACE_SAMPLE).
        let sampled_drop = RecallTraceDroppedId {
            kind: RankedItemKindWire::Memory,
            id: u128::MAX,
        };
        trace.filter_chain.dropped_by_salience = vec![sampled_drop; 64];
        trace.filter_chain.dropped_by_summary = vec![sampled_drop; 64];
        // Each lane keeps 64 candidates, each text cut to 256 bytes
        // (brain-planner/src/executor/resident_exact_recall.rs TRACE_SAMPLE,
        // TRACE_TEXT_BYTES).
        for lane in &mut trace.retrievers {
            lane.candidates = vec![
                RecallTraceCandidate {
                    item_id: u128::MAX,
                    kind: brain_protocol::ops::memory::RecallCandidateKind::Memory,
                    text: "x".repeat(256),
                    score,
                };
                64
            ];
        }
        trace.assembly.order_into_resolution = vec![u128::MAX; hit_count];

        let memories = (0..hit_count)
            .map(|index| MemoryResult {
                attachments: Vec::new(),
                text: "x"
                    .repeat(TEXT_BUDGET / hit_count + usize::from(index < TEXT_BUDGET % hit_count)),
                similarity_score: score,
                confidence: score,
                salience_now: score,
                session_id: u64::MAX,
                session_ordinal: Some(u64::MAX),
                lifecycle: MemoryLifecycleWire::Forgotten {
                    forgotten_at: u64::MAX,
                    restore_until: Some(u64::MAX),
                },
                counts: Known::Exact {
                    value: MemoryRowCounts {
                        statements: u64::MAX,
                        entities: u64::MAX,
                        people: u64::MAX,
                        relations: u64::MAX,
                        links_in: u64::MAX,
                        links_out: u64::MAX,
                    },
                },
                pipeline: MemoryPipelineWire::Failed {
                    stage: MemoryPipelineStageWire::LexicalPublication,
                    cause: MemoryPipelineCauseWire::PermanentProviderFailure,
                },
                ingested_at: u64::MAX,
                edges: Some(if index == 0 {
                    vec![
                        EdgeView {
                            target: u128::MAX,
                            kind: EdgeKindWire::References,
                            weight: score
                        };
                        EDGE_BUDGET
                    ]
                } else {
                    Vec::new()
                }),
                contributing_retrievers: lanes.to_vec(),
                fused_score: score,
                salience_initial: score,
                lsn: u64::MAX,
                flags: u32::MAX,
                consolidated_at_unix_nanos: Some(u64::MAX),
                created_at: Some(
                    (&brain_core::nodes::CreatedAt::new(
                        brain_core::time::TimePoint::Instant(i128::from(u64::MAX)),
                        brain_core::time::TimePrecision::Nanos,
                        None,
                    )
                    .unwrap())
                        .into(),
                ),
                edges_out_count: u32::MAX,
                edges_in_count: u32::MAX,
                ..mr_min(u128::MAX)
            })
            .collect();
        let ids = [RankedItemId::Memory(MemoryId::pack(1, 1, 1))];
        let answer = crate::resolution::resolve_passages(&ids, Some(1), 0, &[]).unwrap();
        let response = recall_frame(memories, &answer, None, Some(Box::new(trace)));
        let encoded = brain_protocol::ResponseBody::Recall(response).encode();
        assert!(
            encoded.len() + ENVELOPE_RESERVE <= brain_protocol::MAX_PAYLOAD_BYTES,
            "resident RECALL ceiling encoded to {} bytes plus {ENVELOPE_RESERVE} bytes of reserve",
            encoded.len(),
        );
    }

    #[test]
    fn recall_binds_bound_query_for_supported_shape() {
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity");
        let mut req = req_with_max(0);
        refuse_unsupported_resident_recall(&mut req).expect("supported recall");
        let deadline = Instant::now() + Duration::from_secs(30);
        let (bound, plan) =
            bind_resident_recall(&req, Some(brain_embed::VECTOR_DIM), identity, deadline)
                .expect("valid recall plan");

        assert_eq!(bound.scope().identity(), identity);
        assert_eq!(plan.scope().identity(), identity);
        assert_eq!(bound.limit().get(), DEFAULT_RECALL_RESULTS as usize);
        assert_eq!(bound.deadline(), deadline);
        assert!(bound.has_cue());
        lower_resident_recall(&bound, &plan, None, &unread_context())
            .expect("ranked plan lowers to exact recall");

        req.cue_text.clear();
        req.age_bound_unix_nanos = Some(1);
        refuse_unsupported_resident_recall(&mut req).expect("supported filter-only recall");
        let (bound, plan) =
            bind_resident_recall(&req, None, identity, deadline).expect("valid empty plan");
        assert_eq!(bound.row_predicate(), RowPredicateSummary::Filtered);
        assert!(matches!(plan, LogicalPlan::Empty(_)));
    }

    fn unread_context() -> SpacePlanContext<'static> {
        static CONFIG: std::sync::LazyLock<PlannerConfig> =
            std::sync::LazyLock::new(PlannerConfig::default);
        recall_plan_context(&CONFIG, SpaceStats::unknown())
    }

    fn recall_test_identity() -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity")
    }

    fn observed_stats(rows: u64) -> SpaceStats {
        SpaceStats::observed(
            SpaceCounts::new(rows, rows, 0, 0).unwrap(),
            LexicalState::Ready,
            VectorResidency::OnDisk,
            Lsn(rows),
            0,
        )
        .unwrap()
    }

    /// The plan rendered before the embedding-contingent outcome, and that outcome's
    /// operators after its header line.
    fn split_if_embedded(plan_text: &str) -> (&str, &str) {
        let (known, rest) = plan_text
            .split_once("  If embedding is available choice=estimated/deferred cost=")
            .expect("embedding-contingent outcome with its cost");
        let (_, conditional) = rest.split_once('\n').expect("outcome operators");
        (known, conditional)
    }

    /// The `cost=<ms>ms` value of a rendered plan's header.
    fn rendered_cost(plan_text: &str) -> f32 {
        let (_, after) = plan_text.split_once(" cost=").expect("cost in header");
        let (value, _) = after.split_once("ms").expect("cost in milliseconds");
        value.parse().expect("numeric cost")
    }

    #[test]
    fn recall_and_explain_share_the_same_planner() {
        let identity = recall_test_identity();
        let stats = observed_stats(1_000);
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut req = req_with_max(u32::MAX);
        let cue = "private cue and payload sentinel";
        req.cue_text = format!(" {cue} ");
        req.session_filter = Some(vec![19]);
        let rendered = explain_resident_recall(req.clone(), identity, stats, deadline).unwrap();
        refuse_unsupported_resident_recall(&mut req).unwrap();

        let config = PlannerConfig::default();
        let context = recall_plan_context(&config, stats);
        let (limit, lexical) = exact_resident_recall_plan(
            &req,
            None,
            SemanticInput::Absent,
            identity,
            &context,
            deadline,
        )
        .unwrap();
        let (embedded_limit, embedded) = exact_resident_recall_plan(
            &req,
            None,
            SemanticInput::Present,
            identity,
            &context,
            deadline,
        )
        .unwrap();
        assert_eq!(limit.get(), MAX_RECALL_RESULTS as usize);
        assert_eq!(limit, embedded_limit);
        assert_eq!(lexical.plan().scope().identity(), identity);
        assert_eq!(embedded.plan().scope().identity(), identity);
        assert!(rendered.estimated_cost_ms > 0.0);
        assert_eq!(rendered.estimated_cost_ms, lexical.estimated_cost_ms());
        assert!(!rendered.plan_text.contains(cue));

        let (known, conditional) = split_if_embedded(&rendered.plan_text);
        assert_eq!(known, lexical.plan().explain(limit, None, &stats));
        assert!(known.contains("effective_limit=1000 cost="));
        assert_eq!(rendered_cost(known), rendered.estimated_cost_ms);
        assert!(known.contains("SingleLaneRrf rrf_k="));
        assert!(known.contains("Access strategy=GenerationPostings"));
        assert!(known.contains("Filter predicate=filtered"));
        assert!(!known.contains("strategy=Vector"));
        assert!(conditional.contains("Fuse rrf_k="));
        assert!(conditional.contains(
            "Access strategy=Vector path=exact rows=unknown estimate_us=unknown share_us=deadline regime=unfiltered"
        ));
        assert_eq!(conditional.matches("choice=estimated/deferred").count(), 2);
        let conditional = conditional
            .lines()
            .map(|line| {
                line.strip_prefix("  ")
                    .unwrap()
                    .replace(" choice=estimated/deferred", "")
            })
            .collect::<Vec<_>>();
        let embedded_text = embedded.plan().explain(limit, None, &stats);
        assert_eq!(
            rendered_cost(&embedded_text),
            rendered_cost(
                rendered
                    .plan_text
                    .split_once("choice=estimated/deferred")
                    .unwrap()
                    .1
            ),
        );
        assert!(rendered_cost(&embedded_text) > rendered_cost(known));
        assert_eq!(
            conditional.iter().map(String::as_str).collect::<Vec<_>>(),
            embedded_text.lines().skip(2).collect::<Vec<_>>(),
        );

        req.cue_text.clear();
        req.max_results = 0;
        let filter_only = explain_resident_recall(req.clone(), identity, stats, deadline).unwrap();
        assert!(filter_only
            .plan_text
            .contains("effective_limit=50 cost=0.000ms"));
        assert_eq!(filter_only.estimated_cost_ms, 0.0);
        assert!(filter_only.plan_text.contains("Empty estimate=exact(0)"));
        assert!(!filter_only.plan_text.contains("estimated/deferred"));

        req.cue_text = cue.into();
        req.include_graph = true;
        req.txn_id = Some([1; 16]);
        let expanded = explain_resident_recall(req.clone(), identity, stats, deadline).unwrap();
        let (known, conditional) = split_if_embedded(&expanded.plan_text);
        for plan in [known, conditional] {
            assert!(plan.contains("TxnOverlay"));
            assert!(plan.contains("Fuse rrf_k="));
            assert!(plan.contains("Access strategy=Graph"));
            assert!(plan.contains("Access strategy=GenerationPostings"));
        }
        assert!(conditional.contains(
            "Access strategy=Vector path=exact rows=unknown estimate_us=unknown share_us=deadline regime=unfiltered"
        ));

        req.subject_name = "subject".into();
        assert!(matches!(
            refuse_unsupported_resident_recall(&mut req),
            Ok(None)
        ));
        assert!(explain_resident_recall(req, identity, stats, deadline).is_ok());
    }

    #[test]
    fn over_budget_recall_is_refused_before_execution() {
        use crate::error::ErrorCode;
        use brain_planner::PlanError;

        let identity = recall_test_identity();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut req = req_with_max(10);
        req.cue_text = "cue".into();
        refuse_unsupported_resident_recall(&mut req).unwrap();
        let plan = |config: &PlannerConfig, stats, semantic| {
            let context = recall_plan_context(config, stats);
            exact_resident_recall_plan(&req, None, semantic, identity, &context, deadline)
        };
        let full_scan = observed_stats(4_096);
        let (_, admitted) = plan(&PlannerConfig::default(), full_scan, SemanticInput::Present)
            .expect("one full exact scan fits the default budget");
        let estimate = admitted.estimated_cost_ms();
        assert!(estimate > 0.0);

        let tight = PlannerConfig {
            cost_budget_ms: estimate / 2.0,
            ..PlannerConfig::default()
        };
        let refused =
            plan(&tight, full_scan, SemanticInput::Present).expect_err("plan over the cost budget");
        let OpError::PlanError(PlanError::QueryTooExpensive {
            estimated_ms,
            budget_ms,
        }) = &refused
        else {
            panic!("expected an over-budget plan refusal, got {refused:?}");
        };
        assert_eq!(*estimated_ms, estimate);
        assert_eq!(*budget_ms, tight.cost_budget_ms);
        assert_eq!(refused.error_code(), ErrorCode::InvalidRequest);
        assert!(refused.to_string().contains("budget"), "{refused}");

        let (_, unread) = plan(
            &PlannerConfig::default(),
            SpaceStats::unknown(),
            SemanticInput::Present,
        )
        .expect("unknown statistics charge only the fixed part");
        assert!(unread.estimated_cost_ms() < estimate);
        let fixed = PlannerConfig {
            cost_budget_ms: unread.estimated_cost_ms(),
            ..PlannerConfig::default()
        };
        plan(&fixed, SpaceStats::unknown(), SemanticInput::Present)
            .expect("a budget of the fixed part admits a plan over unknown statistics");

        // The deadline share bounds the vector lane, so admission leaves out its planned
        // spend however large the space and its measured per-row cost are.
        let past_any_cap = observed_stats(1 << 40);
        let measured = past_any_cap.with_vector_access(VectorAccessStats::new(
            brain_planner::query::AnnState::Absent,
            brain_planner::query::VectorCosts::new(
                Some(Duration::from_millis(1)),
                None,
                Some(Duration::from_millis(1)),
            ),
            Duration::from_secs(30),
            std::num::NonZeroUsize::new(64).unwrap(),
        ));
        for stats in [past_any_cap, measured] {
            plan(&PlannerConfig::default(), stats, SemanticInput::Present)
                .expect("a vector lane is planned at any row count and measured cost");
        }
        let explained = explain_resident_recall(req, identity, past_any_cap, deadline)
            .expect("EXPLAIN plans what RECALL plans");
        assert!(explained.plan_text.contains("rows=unknown"));
    }

    /// QUERY_EXPLAIN renders the memory-vector access path RECALL plans from the same
    /// statistics: the path, its beam, the rows, the estimate and the deadline share.
    #[test]
    fn explain_shows_the_vector_path_recall_plans() {
        use brain_planner::query::{AnnState, VectorCosts};
        use std::num::NonZeroUsize;

        let identity = recall_test_identity();
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut req = req_with_max(10);
        req.cue_text = "cue".into();
        let rows = 100_000;
        let costs = VectorCosts::new(
            Some(Duration::from_micros(10)),
            Some(Duration::from_micros(500)),
            Some(Duration::from_millis(1)),
        );
        let ef_search = NonZeroUsize::new(64).unwrap();
        let limit = NonZeroUsize::new(10).unwrap();
        for ann in [
            AnnState::Ready {
                nodes: rows,
                tombstoned: rows / 4,
            },
            AnnState::Absent,
            AnnState::Building,
        ] {
            let access = VectorAccessStats::new(ann, costs, Duration::from_millis(50), ef_search);
            let planned = VectorAccess::plan(rows, &access, limit);
            let mut line = format!("Access strategy=Vector path={}", planned.path().name());
            if let VectorPath::Ann { ef } = planned.path() {
                line.push_str(&format!(" ef={ef} rescore_rows={ef}"));
            }
            line.push_str(&format!(
                " rows={rows} estimate_us={} share_us={} regime=unfiltered",
                planned.estimate().unwrap().as_micros(),
                planned.share().unwrap().as_micros(),
            ));
            let stats = observed_stats(rows).with_vector_access(access);
            let explained = explain_resident_recall(req.clone(), identity, stats, deadline)
                .expect("EXPLAIN plans what RECALL plans");
            assert!(
                explained.plan_text.contains(&line),
                "{line}\n{}",
                explained.plan_text
            );
            let expected = match ann {
                AnnState::Ready { .. } => "path=ann ef=86 ",
                _ => "path=exact-bounded ",
            };
            assert!(line.contains(expected), "{line}");
        }
    }

    /// A vector lane over more rows than any count the planner once capped it at is
    /// read, not refused: with no measured cost it scans to the request deadline.
    #[test]
    fn a_vector_recall_past_the_old_scan_cap_is_answered() {
        let (_root, _resident, permit) =
            recall_test_resident_filed(4_097, Some(needle_every_hundredth));
        let stats = resident_recall_stats(&permit, "needle").unwrap();
        assert_eq!(stats.vector_rows(), Some(4_097));
        let mut request = req_with_max(10);
        request.cue_text = "needle".into();
        let claim = refuse_unsupported_resident_recall(&mut request).unwrap();
        let recall = ResidentRecall {
            request,
            claim,
            query_vector: Some(([1; 16], [0.5; brain_embed::VECTOR_DIM])),
            cue_embed: CueEmbedReport::default(),
            statement_retriever: Some(Arc::new(NoStatements)),
            occurrence_names: None,
            published_statements: None,
            statement_vectors: None,
            answered_questions: None,
            memory_access: None,
            ivf_offer: None,
            statement_lanes: StatementLanes::default(),
            planner_config: PlannerConfig::default(),
            trace_identity: None,
            proof_authorization: [0; 32],
            started: Instant::now(),
            metrics: Arc::default(),
        };
        let deadline = QueryDeadline::new(
            Instant::now() + Duration::from_secs(30),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let frame = recall
            .execute(&permit, deadline, None, recall_test_space_key)
            .expect("a vector recall past the old scan cap is answered");
        assert_eq!(frame.degraded, None);
    }

    #[test]
    fn resident_space_stats_read_the_generation() {
        let (_root, _resident, permit) = recall_test_resident();
        let stats = resident_recall_stats(&permit, "cue").unwrap();
        let frontier = permit
            .with_phase_snapshot(std::convert::identity, |snapshot| snapshot.frontier())
            .unwrap();
        assert!(stats.is_known());
        assert_eq!(stats.rows(), Some(frontier.memory_rows()));
        assert_eq!(
            ResidentRecallStats(&stats).precision(StatsDimension::Rows),
            Precision::Estimated(frontier.memory_rows())
        );
        assert_eq!(stats.vector_rows(), stats.rows());
        assert_eq!(stats.edges(), Some(0));
        assert_eq!(stats.vectors(), Some(VectorResidency::OnDisk));
        assert_eq!(
            stats.applied_lsn(),
            Some(Lsn(frontier.next_lsn().saturating_sub(1)))
        );
    }

    /// Every row holds "common"; one row in a hundred also holds "needle".
    fn needle_every_hundredth(slot: u64) -> &'static str {
        if slot % 100 == 1 {
            "needle common"
        } else {
            "common"
        }
    }

    struct NoStatements;

    impl brain_index::LexicalRetriever for NoStatements {
        fn retrieve(
            &self,
            _: brain_core::NamespaceId,
            _: &[brain_core::SpaceId],
            _: &brain_index::LexicalQuery,
            _: brain_index::LexicalScope,
            _: &brain_index::LexicalRetrieverConfig,
        ) -> Result<Vec<brain_index::RankedItem>, brain_index::LexicalError> {
            panic!("fixture has no statements")
        }
    }

    fn passage_recall(cue: &str) -> ResidentRecall {
        let mut request = req_with_max(10);
        request.cue_text = cue.into();
        let claim = refuse_unsupported_resident_recall(&mut request).unwrap();
        ResidentRecall {
            request,
            claim,
            query_vector: None,
            cue_embed: CueEmbedReport::default(),
            statement_retriever: Some(Arc::new(NoStatements)),
            occurrence_names: None,
            published_statements: None,
            statement_vectors: None,
            answered_questions: None,
            memory_access: None,
            ivf_offer: None,
            statement_lanes: StatementLanes::default(),
            planner_config: PlannerConfig::default(),
            trace_identity: None,
            proof_authorization: [0; 32],
            started: Instant::now(),
            metrics: Arc::default(),
        }
    }

    fn memory_row_fixture(
        rows: u32,
        unpublished: bool,
    ) -> (
        tempfile::TempDir,
        brain_planner::executor::ResidentSpaceRecords,
        ResidentSpaceRead,
        MemoryId,
    ) {
        use brain_core::{EdgeKind, EdgeKindRef, NodeRef};
        use brain_metadata::tables::edge::{derived_by, origin, EdgeData, ScopedEdgeWriter};
        use brain_metadata::tables::memory::{
            space_timeline_key, MEMORIES_BY_SPACE_TIMELINE_TABLE,
        };
        use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
        use brain_metadata::{
            apply_memory_count_delta, apply_transition, FailureCause, MemoryCountDelta, Obligation,
            OperationKey, ProgressChange, Stage, Transition, WriteKey,
        };
        // The fixture's first memory is the only match for the cue.
        let memory = MemoryId::pack(7, 1, 1);
        let (root, resident, permit) = recall_test_resident_seeded(
            rows,
            Some(|slot| if slot == 1 { "needle" } else { "haystack" }),
            |txn, scope, generation| {
                let keys = recall_test_space_key(None).unwrap();
                let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                let payload = b"needle";
                let row = brain_metadata::tables::memory::MemoryMetadata::new_active(
                    memory,
                    scope.namespace(),
                    generation.space(),
                    SessionId(1),
                    1,
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    brain_core::MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    payload.len() as u32,
                    1,
                )
                .with_sealed_source_context(
                    brain_metadata::recovery::memory::seal_encode_source_context(
                        Some(&keys),
                        scope,
                        memory,
                        None,
                        Some(
                            &brain_core::nodes::SourceContext::new(
                                brain_core::nodes::SourceContextParts {
                                    created_at: None,
                                    creator: Some(
                                        brain_core::nodes::SourceIdentity::new("archivist".into())
                                            .unwrap(),
                                    ),
                                    submitter: None,
                                    audience: Vec::new(),
                                    source: None,
                                    attachments: Vec::new(),
                                    lang: None,
                                    region: None,
                                    segments: Vec::new(),
                                },
                                "needle",
                            )
                            .unwrap(),
                        ),
                    )
                    .unwrap(),
                );
                let keying = MemoryKeying::of_row(scope, &row).unwrap();
                put_text_keyed(txn, Some(&keys), &keying, memory, payload).unwrap();
                memories.insert(memory.to_be_bytes(), &row).unwrap();
                drop(memories);
                let mut timeline = txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
                for slot in 1..=u64::from(rows) {
                    let id = MemoryId::pack(scope.namespace_id, slot, 1);
                    timeline
                        .insert(
                            space_timeline_key(
                                scope.namespace_id,
                                scope.space_id_bytes,
                                row.ingested_at,
                                row.session_id,
                                id.to_be_bytes(),
                            )
                            .as_slice(),
                            (),
                        )
                        .unwrap();
                }
                let write = WriteKey::new(1, 0);
                // Seed the persisted MEMORY_WRITES mapping from
                // brain-metadata/src/space_derivation.rs:1460–1461.
                txn.open_table(redb::TableDefinition::<[u8; 16], (u64, u32)>::new(
                    "__space_settlement_memory_writes",
                ))
                .unwrap()
                .insert(memory.to_be_bytes(), (write.lsn(), write.member()))
                .unwrap();
                let extraction = Obligation::new(Stage::Extraction, memory.to_be_bytes(), 1);
                for (lsn, change) in [
                    (
                        1,
                        ProgressChange::Accept {
                            obligations: vec![extraction],
                        },
                    ),
                    (2, ProgressChange::Start(extraction)),
                    (
                        3,
                        ProgressChange::Fail {
                            obligation: extraction,
                            cause: FailureCause::PermanentProviderFailure,
                        },
                    ),
                ] {
                    apply_transition(
                        txn,
                        Transition::new(
                            OperationKey::wal_member(WriteKey::new(lsn, 0)),
                            write,
                            change,
                        ),
                    )
                    .unwrap();
                }
                apply_memory_count_delta(
                    txn,
                    scope,
                    generation,
                    memory,
                    MemoryCountDelta::new(2, 0, 4, 0, 0),
                )
                .unwrap();
                apply_memory_count_delta(
                    txn,
                    scope,
                    generation,
                    memory,
                    MemoryCountDelta::entity_change(3, 1),
                )
                .unwrap();
                let edges = ScopedEdgeWriter::new(txn, scope, generation).unwrap();
                let from = NodeRef::Memory(memory);
                let peer = NodeRef::Memory(MemoryId::pack(scope.namespace_id, 2, 1));
                let kind = EdgeKindRef::Builtin(EdgeKind::Caused);
                let edge = EdgeData::new(0.5, origin::EXPLICIT, derived_by::CLIENT, 1);
                edges
                    .link(from, kind, peer, Default::default(), &edge)
                    .unwrap();
                edges
                    .link(peer, kind, from, Default::default(), &edge)
                    .unwrap();
                assert!(edges.unlink(from, kind, peer, Default::default()).unwrap());
                if unpublished {
                    brain_metadata::space_stats::purge_space_stats(txn, scope).unwrap();
                }
            },
        );
        (root, resident, permit, memory)
    }

    fn list_projected_memory(permit: &ResidentSpaceRead) -> brain_protocol::MemoryListItem {
        use brain_protocol::{
            MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListStateWire,
        };
        let request = MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 1,
            cursor: Vec::new(),
            kinds: Vec::new(),
            q: None,
            state: MemoryListStateWire::Current,
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: None,
        };
        permit
            .with_scoped_snapshot(OpError::RecallRecords, |txn, scope| {
                let keys = recall_test_space_key(None).unwrap();
                let texts = brain_metadata::tables::memory_payload::TextReader::open(
                    txn,
                    Some(&keys),
                    scope,
                )
                .unwrap();
                let response = crate::handlers::memory_list::memory_list_in(
                    txn,
                    scope,
                    permit.identity(),
                    &keys,
                    request,
                    |row| Ok(texts.get_string_of_row(row).unwrap()),
                )?;
                Ok(response.items.into_iter().next().expect("listed memory"))
            })
            .unwrap()
    }

    fn recall_projected_memory(permit: &ResidentSpaceRead) -> MemoryResult {
        let mut recall = passage_recall("needle");
        recall.request.include_text = false;
        let deadline = QueryDeadline::new(
            Instant::now() + Duration::from_secs(30),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let response = recall
            .execute(permit, deadline, None, recall_test_space_key)
            .unwrap();
        assert_eq!(response.memories.len(), 1);
        response.memories.into_iter().next().unwrap()
    }

    /// A recall that searches statements reads them only beside the
    /// statement documents published when its snapshot opened: executed on a
    /// snapshot opened without pinning them, it is refused.
    #[test]
    fn a_statement_search_on_a_snapshot_opened_without_its_published_statements_is_refused() {
        let (_root, _resident, permit) =
            recall_test_resident_filed(10, Some(needle_every_hundredth));
        let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(30), Arc::default());
        let planned = passage_recall("needle")
            .plan(&permit, &deadline, None)
            .unwrap();
        let snapshot = permit.pin_snapshot().unwrap();
        let refused = planned
            .execute_on_snapshot(
                &permit,
                (&snapshot, None),
                None,
                deadline,
                recall_test_space_key,
                None,
            )
            .unwrap_err();
        assert!(
            matches!(
                &refused,
                OpError::RecallRecords(ResidentSpaceRecordsError::SearchIndex(message))
                    if message.contains("documents published when its snapshot opened")
            ),
            "{refused:?}"
        );
    }

    #[test]
    fn list_row_counts_carry_people() {
        let (_root, _resident, permit, memory) = memory_row_fixture(10, false);
        let row = list_projected_memory(&permit);

        assert_eq!(row.memory_id, memory.raw());
        let Known::Exact { value } = row.counts else {
            panic!("expected exact row counts, got {:?}", row.counts);
        };
        assert_eq!(value.people, 1);
        assert_eq!(value.entities, 3);
    }

    #[test]
    fn memories_row_counts_and_pipeline_are_authoritative() {
        use crate::handlers::memory_list::take_row_point_reads;
        use brain_protocol::ops::memory::{
            MemoryPipelineCauseWire, MemoryPipelineStageWire, MemoryRowCounts,
        };

        let counts = Known::Exact {
            value: MemoryRowCounts {
                statements: 2,
                entities: 3,
                people: 1,
                relations: 4,
                links_in: 1,
                links_out: 0,
            },
        };
        let pipeline = MemoryPipelineWire::Failed {
            stage: MemoryPipelineStageWire::Extraction,
            cause: MemoryPipelineCauseWire::PermanentProviderFailure,
        };
        for rows in [10, 15] {
            let (_root, _resident, permit, memory) = memory_row_fixture(rows, false);
            assert_eq!(take_row_point_reads(), 0);
            let listed = list_projected_memory(&permit);
            assert_eq!(take_row_point_reads(), 4);
            let recalled = recall_projected_memory(&permit);
            assert_eq!(take_row_point_reads(), 4);
            assert_eq!(listed.memory_id, memory.raw());
            assert_eq!(recalled.memory_id, memory.raw());
            assert_eq!(listed.counts, counts);
            assert_eq!(recalled.counts, counts);
            assert_eq!(listed.pipeline, pipeline);
            assert_eq!(recalled.pipeline, pipeline);
            assert_eq!(listed.speaker.as_deref(), Some("archivist"));
            assert_eq!(recalled.speaker.as_deref(), Some("archivist"));
            assert!(recalled.text.is_empty());
            let pending = permit
                .with_scoped_snapshot(QueryExecutionError::from, |txn, scope| {
                    MemoryRowProjector::new(permit.identity()).project(
                        txn,
                        scope,
                        memory,
                        brain_planner::executor::HitRowSource::Pending,
                    )
                })
                .unwrap()
                .into_fields();
            let reason = UnknownReason::Unavailable;
            assert_eq!(pending.1, Known::Unknown { reason });
            assert_eq!(pending.2, MemoryPipelineWire::Unknown { reason });
            assert_eq!(take_row_point_reads(), 0);
        }
    }

    #[test]
    fn memories_row_derived_fields_unpublished() {
        use crate::handlers::memory_list::take_row_point_reads;
        let (_root, _resident, permit, memory) = memory_row_fixture(10, true);
        assert_eq!(take_row_point_reads(), 0);
        let listed = list_projected_memory(&permit);
        assert_eq!(take_row_point_reads(), 1);
        let recalled = recall_projected_memory(&permit);
        assert_eq!(take_row_point_reads(), 1);
        let reason = UnknownReason::Rebuilding;
        assert_eq!(listed.counts, Known::Unknown { reason });
        assert_eq!(recalled.counts, Known::Unknown { reason });
        assert_eq!(listed.pipeline, MemoryPipelineWire::Unknown { reason });
        assert_eq!(recalled.pipeline, MemoryPipelineWire::Unknown { reason });
        assert_eq!(listed.memory_id, memory.raw());
        assert_eq!(recalled.memory_id, memory.raw());
        assert_eq!(listed.speaker.as_deref(), Some("archivist"));
        assert_eq!(recalled.speaker.as_deref(), Some("archivist"));
        assert_eq!(listed.lifecycle, MemoryLifecycleWire::Current);
        assert_eq!(recalled.lifecycle, MemoryLifecycleWire::Current);
        assert_eq!(listed.text, "needle");
        assert!(recalled.text.is_empty());
    }

    fn explain_request(cue: &str) -> brain_protocol::QueryExplainRequest {
        use brain_protocol::ops::query::{QueryRequest, RetrieverSelectionWire};
        brain_protocol::QueryExplainRequest {
            query: QueryRequest {
                text: cue.into(),
                entity_anchor: None,
                kind_filter: Vec::new(),
                predicate_filter: Vec::new(),
                session_filter: None,
                time_filter: None,
                as_of_record_time_unix_nanos: None,
                confidence_min: None,
                include_tombstoned: false,
                include_superseded: false,
                limit: 10,
                retrievers: RetrieverSelectionWire::Auto,
                fusion_config: None,
            },
            act_as: None,
        }
    }

    fn assert_explained_lexical_estimate(plan_text: &str, estimate: u64) {
        let postings = plan_text
            .lines()
            .find(|line| line.contains("strategy=GenerationPostings"))
            .expect("a lexical lane");
        assert!(
            postings.ends_with(&format!("estimate=estimated({estimate})")),
            "{postings}"
        );
    }

    #[test]
    fn a_recall_right_after_open_plans_its_lexical_leaf_from_the_row_bound() {
        let (_root, _resident, permit) =
            recall_test_resident_filed(1_000, Some(needle_every_hundredth));
        assert_eq!(permit.term_summary_state(), TermSummaryState::Absent);

        let stats = resident_recall_stats(&permit, "needle").unwrap();
        assert_eq!(stats.lexical_postings(), Some(1_000));
        assert_eq!(stats.lexical_estimate(), IndexEstimate::Unknown);
        assert_eq!(permit.term_summary_state(), TermSummaryState::Wanted);

        let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(30), Arc::default());
        let recall = passage_recall("needle");
        let planned = recall
            .lower_plan(
                permit.identity(),
                &deadline,
                stats,
                crate::clock::now_unix_nanos(),
            )
            .unwrap();
        let explained = explain_resident_recall_with_stats(
            recall.request,
            permit.identity(),
            deadline.expires_at(),
            |cue| resident_recall_stats(&permit, cue),
        )
        .unwrap();
        assert_eq!(explained.estimated_cost_ms, planned.estimated_cost_ms());
        assert_explained_lexical_estimate(&explained.plan_text, 1_000);
    }

    #[test]
    fn after_the_term_summary_builds_a_recall_plans_from_the_summary() {
        let (_root, resident, permit) =
            recall_test_resident_filed(1_000, Some(needle_every_hundredth));
        permit.planning_stats("").unwrap();
        build_term_summary(&resident, &permit);

        assert_eq!(permit.term_summary_state(), TermSummaryState::Ready);
        let stats = resident_recall_stats(&permit, "needle").unwrap();
        assert_eq!(stats.lexical_postings(), Some(10));
        let estimate = stats.lexical_estimate();
        assert_eq!(estimate.current_rows(), Some(10));
        assert_eq!(estimate.through(), stats.applied_lsn());
        assert_eq!(
            resident_recall_stats(&permit, "absent")
                .unwrap()
                .lexical_postings(),
            Some(0)
        );
        let explained = explain_resident_recall_with_stats(
            passage_recall("needle").request,
            permit.identity(),
            Instant::now() + Duration::from_secs(30),
            |cue| resident_recall_stats(&permit, cue),
        )
        .unwrap();
        assert_explained_lexical_estimate(&explained.plan_text, 10);
    }

    #[test]
    fn recall_returns_the_same_memory_ids_after_the_term_summary_builds() {
        let (_root, resident, permit) =
            recall_test_resident_filed(1_000, Some(needle_every_hundredth));
        let recall_ids = || {
            let deadline =
                QueryDeadline::new(Instant::now() + Duration::from_secs(30), Arc::default());
            passage_recall("needle")
                .execute(&permit, deadline, None, recall_test_space_key)
                .unwrap()
                .memories
                .into_iter()
                .map(|memory| memory.memory_id)
                .collect::<Vec<_>>()
        };

        assert_eq!(permit.term_summary_state(), TermSummaryState::Absent);
        let before = recall_ids();
        assert!(!before.is_empty());
        assert_eq!(permit.term_summary_state(), TermSummaryState::Wanted);
        build_term_summary(&resident, &permit);
        assert_eq!(permit.term_summary_state(), TermSummaryState::Ready);
        assert_eq!(recall_ids(), before);
    }

    /// RECALL and EXPLAIN use the same cue term estimates and cost.
    #[test]
    fn recall_and_explain_plan_with_the_cue_term_estimate() {
        let (_root, resident, permit) =
            recall_test_resident_filed(1_000, Some(needle_every_hundredth));
        permit.planning_stats("").unwrap();
        build_term_summary(&resident, &permit);
        let deadline = QueryDeadline::new(
            Instant::now() + Duration::from_secs(30),
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
        );
        let every_row = permit
            .with_phase_snapshot(std::convert::identity, |snapshot| snapshot.stats())
            .unwrap();
        assert_eq!(every_row.lexical_postings(), Some(1_000));
        for (cue, postings) in [
            ("needle", 10),
            ("common", 1_000),
            ("needle common", 1_000),
            ("absent", 0),
        ] {
            let stats = resident_recall_stats(&permit, cue).unwrap();
            assert_eq!(stats.lexical_postings(), Some(postings), "{cue}");
        }

        let stats = resident_recall_stats(&permit, "needle").unwrap();
        let needle = passage_recall("needle")
            .lower_plan(
                permit.identity(),
                &deadline,
                stats,
                crate::clock::now_unix_nanos(),
            )
            .unwrap();
        let (_, unfiltered) = exact_resident_recall_plan(
            &passage_recall("needle").request,
            None,
            SemanticInput::Absent,
            permit.identity(),
            &recall_plan_context(&PlannerConfig::default(), every_row),
            deadline.expires_at(),
        )
        .unwrap();
        assert!(
            needle.estimated_cost_ms() < unfiltered.estimated_cost_ms(),
            "{} !< {}",
            needle.estimated_cost_ms(),
            unfiltered.estimated_cost_ms()
        );

        let explained = crate::handlers::query::handle_query_explain(
            explain_request("needle"),
            &permit,
            None,
            &deadline,
            &PlannerConfig::default(),
        )
        .unwrap();
        // A served RECALL holds the generation's read keys and binds the cue's
        // slots, as EXPLAIN always does.
        let served = passage_recall("needle");
        let served = RecallPlanningInput {
            request: &served.request,
            claim: served.claim.as_ref(),
            config: &PlannerConfig::default(),
            slots: Some((
                ReadInstant::at_unix_nanos(crate::clock::now_unix_nanos()),
                None,
            )),
        }
        .lower(
            SemanticInput::Absent,
            permit.identity(),
            deadline.expires_at(),
            resident_recall_stats(&permit, "needle").unwrap(),
        )
        .unwrap();
        assert_eq!(explained.estimated_cost_ms, served.estimated_cost_ms());
        assert_explained_lexical_estimate(&explained.plan_text, 10);
    }

    #[test]
    fn recall_ranks_only_eligible_kinds_and_states() {
        use brain_core::{MemoryKind, TrustTier};
        use brain_metadata::tables::memory::MemoryMetadata;
        use redb::ReadableTable;

        let nearest = MemoryId::pack(7, 1, 1);
        let survivor = MemoryId::pack(7, 2, 1);
        let current_semantic = MemoryId::pack(7, 3, 1);
        let (_root, _resident, permit) = recall_test_resident_seeded(
            10,
            Some(|slot| match slot {
                1 => "needle needle needle",
                2 => "needle in a much longer passage about stored material",
                3 => "needle needle",
                _ => "haystack",
            }),
            |txn, scope, identity| {
                let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut original = MemoryMetadata::new_active(
                    nearest,
                    scope.namespace(),
                    identity.space(),
                    SessionId(1),
                    1,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Semantic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                let competing = MemoryMetadata::new_active(
                    current_semantic,
                    scope.namespace(),
                    identity.space(),
                    SessionId(1),
                    3,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Semantic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                rows.insert(current_semantic.to_be_bytes(), &competing)
                    .unwrap();
                let mut replacement = rows.get(survivor.to_be_bytes()).unwrap().unwrap().value();
                assert!(original.link_replacement(&mut replacement));
                rows.insert(nearest.to_be_bytes(), &original).unwrap();
                rows.insert(survivor.to_be_bytes(), &replacement).unwrap();
            },
        );
        let recall = |kinds, state| {
            let mut query = passage_recall("needle");
            query.request.kinds = kinds;
            query.request.state = state;
            query.request.max_results = 1;
            query
                .execute(
                    &permit,
                    QueryDeadline::new(
                        Instant::now() + Duration::from_secs(30),
                        Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    ),
                    None,
                    recall_test_space_key,
                )
                .unwrap()
                .memories
        };
        let unfiltered_kind = recall(Vec::new(), MemoryListStateWire::Current);
        assert_eq!(unfiltered_kind.len(), 1);
        assert_eq!(unfiltered_kind[0].memory_id, current_semantic.raw());
        let current = recall(vec![MemoryKindWire::Episodic], MemoryListStateWire::Current);
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].memory_id, survivor.raw());
        let superseded = recall(
            vec![MemoryKindWire::Semantic],
            MemoryListStateWire::Superseded,
        );
        assert_eq!(superseded.len(), 1);
        assert_eq!(superseded[0].memory_id, nearest.raw());
        assert_eq!(
            superseded[0].lifecycle,
            MemoryLifecycleWire::Superseded {
                superseded_by: survivor.raw()
            }
        );
        assert!(recall(
            vec![MemoryKindWire::Episodic],
            MemoryListStateWire::Superseded
        )
        .is_empty());
        assert!(recall(
            vec![MemoryKindWire::Consolidated],
            MemoryListStateWire::Current
        )
        .is_empty());
    }

    #[test]
    fn empty_recall_cue_with_kind_filter_is_served() {
        let mut request = req_with_max(10);
        request.cue_text.clear();
        request.kinds = vec![MemoryKindWire::Episodic];
        assert!(refuse_unsupported_resident_recall(&mut request).is_ok());
    }

    #[test]
    fn memories_recall_matches_only_restorable_soft_tombstones() {
        use brain_metadata::tables::memory::flags;

        let grace = ForgetGrace::new(Duration::from_secs(1)).unwrap();
        let mut req = req_with_max(10);
        let id = MemoryId::pack(7, 1, 1);
        let mut row = MemoryMetadata::new_active(
            id,
            id.namespace(),
            brain_core::SpaceId::from([1; 16]),
            SessionId(1),
            1,
            1,
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            1,
        );
        let forgotten_at = 10;
        let deadline = forgotten_at + grace.as_nanos();
        assert!(row_matches_memory_filters(&req, &row, deadline - 1, grace));

        req.state = MemoryListStateWire::Forgotten;
        assert!(!row_matches_memory_filters(&req, &row, deadline - 1, grace));

        row.set_flag(flags::ACTIVE, false);
        assert!(!row_matches_memory_filters(&req, &row, deadline - 1, grace));
        row.tombstoned_at_unix_nanos = Some(forgotten_at);
        assert!(row_matches_memory_filters(&req, &row, deadline - 1, grace));
        assert!(!row_matches_memory_filters(&req, &row, deadline, grace));
        assert!(!row_matches_memory_filters(&req, &row, deadline + 1, grace));
        row.set_flag(flags::HARD_FORGOTTEN, true);
        assert!(!row_matches_memory_filters(&req, &row, deadline - 1, grace));

        for state in [
            MemoryListStateWire::Current,
            MemoryListStateWire::Superseded,
        ] {
            req.state = state;
            assert!(!row_matches_memory_filters(&req, &row, deadline - 1, grace));
        }
    }

    #[test]
    fn recall_unsupported_shapes_keep_their_refusal() {
        fn assert_refusal(mut req: RecallRequest, expected: &str) {
            let error = refuse_unsupported_resident_recall(&mut req).expect_err("must refuse");
            match error {
                OpError::InvalidRequest(message) => assert_eq!(message, expected),
                other => panic!("expected invalid request, got {other:?}"),
            }
        }

        let mut req = req_with_max(10);
        req.scope = RecallScopeWire::Namespace;
        assert_refusal(req, "recall requires exactly one space");

        let mut req = req_with_max(10);
        req.txn_id = Some([1; 16]);
        assert!(refuse_unsupported_resident_recall(&mut req).is_ok());

        let mut req = req_with_max(10);
        req.include_graph = true;
        assert!(refuse_unsupported_resident_recall(&mut req).is_ok());

        let mut req = req_with_max(10);
        req.subject_name = "subject".into();
        assert!(refuse_unsupported_resident_recall(&mut req).is_ok());
        req.want = Some(brain_protocol::WantWire::Set);
        assert_refusal(
            req,
            "recall: resolved_cell must address a cell (subject and predicate) for want Set",
        );

        let declared = || brain_protocol::ResolvedCell {
            subject: [1; 16],
            predicate: "test:predicate".into(),
        };
        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Set);
        req.resolved_cell = Some(declared());
        let claim = refuse_unsupported_resident_recall(&mut req)
            .expect("a declared cell is served")
            .expect("a claim request");
        assert_eq!(claim.want, Want::Set);
        assert_eq!(claim.cell.subject(), &[1; 16]);
        assert_eq!(claim.cell.predicate(), "test:predicate");
        assert!(claim.after.is_none());

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Singular);
        req.resolved_cell = Some(declared());
        req.cue_text.clear();
        assert!(refuse_unsupported_resident_recall(&mut req)
            .expect("a declared cell anchors an empty cue")
            .is_some());

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Passages);
        assert!(refuse_unsupported_resident_recall(&mut req)
            .expect("passages")
            .is_none());

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Singular);
        assert_refusal(
            req,
            "recall: resolved_cell must address a cell (subject and predicate) for want Singular",
        );

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Set);
        req.resolved_cell = Some(brain_protocol::ResolvedCell {
            subject: [0; 16],
            predicate: "test:predicate".into(),
        });
        assert_refusal(
            req,
            "recall: resolved_cell must address a cell (subject and predicate) for want Set",
        );

        let mut req = req_with_max(10);
        req.resolved_cell = Some(declared());
        assert_refusal(req, "recall: resolved_cell needs want Singular or Set");

        let mut req = req_with_max(10);
        req.claims_cursor = vec![1];
        assert_refusal(req, "recall: claims_cursor needs want Set");

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Singular);
        req.resolved_cell = Some(declared());
        req.claims_cursor = vec![1];
        assert_refusal(req, "recall: claims_cursor needs want Set");

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Set);
        req.resolved_cell = Some(declared());
        req.claims_cursor = vec![1];
        assert_refusal(req, "recall: claims_cursor is malformed");

        let mut req = req_with_max(10);
        req.want = Some(brain_protocol::WantWire::Scalar);
        assert_refusal(
            req,
            "recall: want Scalar is not served by space recall; \
             ask Singular or Set with resolved_cell, or Passages",
        );
    }

    #[test]
    fn checked_recall_request_has_one_projection_and_caps_its_evidence() {
        for (want, projection) in [
            (brain_protocol::WantWire::Checked, CheckedProjection::Value),
            (
                brain_protocol::WantWire::CheckedList,
                CheckedProjection::List,
            ),
            (
                brain_protocol::WantWire::CheckedCount,
                CheckedProjection::Count,
            ),
        ] {
            let mut req = req_with_max(50);
            req.want = Some(want);
            assert!(refuse_unsupported_resident_recall(&mut req)
                .expect("a checked recall is served")
                .is_none());
            assert_eq!(checked_projection(req.want), Some(projection));
            assert_eq!(req.max_results as usize, MAX_CHECKED_SOURCES);
            req.claims_cursor = vec![1];
            let Err(error) = refuse_unsupported_resident_recall(&mut req) else {
                panic!("checked recall has no claim cursor");
            };
            assert!(error.to_string().contains("claims_cursor"));
            req.claims_cursor.clear();
            req.resolved_cell = Some(brain_protocol::ResolvedCell {
                subject: [1; 16],
                predicate: "test:predicate".into(),
            });
            let Err(error) = refuse_unsupported_resident_recall(&mut req) else {
                panic!("checked recall cannot address a cell");
            };
            assert!(error.to_string().contains("resolved_cell"));
        }
    }

    #[derive(Default)]
    struct RemoteCueDispatcher {
        calls: std::sync::atomic::AtomicUsize,
    }

    impl brain_embed::Dispatcher for RemoteCueDispatcher {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Box::pin(async { Ok([0.25; brain_embed::VECTOR_DIM]) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Box::pin(async move { Ok(vec![[0.25; brain_embed::VECTOR_DIM]; texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [7; 16]
        }
    }

    #[tokio::test]
    async fn a_text_recall_embeds_its_cue_once_per_scope_and_serves_repeats_from_the_cache() {
        use std::num::NonZeroUsize;
        use std::sync::atomic::Ordering;

        let root = tempfile::tempdir().unwrap();
        let remote = Arc::new(RemoteCueDispatcher::default());
        let fixture = crate::test_support::keyed_ops_context_for_tests(remote.clone(), root.path());
        let cache =
            brain_embed::CueCache::new(16 * brain_embed::ENTRY_BYTES as u64, NonZeroUsize::MIN)
                .unwrap();
        let ctx = fixture.ctx.with_cue_cache(Arc::new(cache));
        let caller = crate::RequestCaller::from_scope(
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            [0; 16],
            [1; 16],
            "fixture".into(),
            brain_metadata::api_keys::bits::RECALL,
        );
        let req = RecallRequest {
            cue_text: "which ferry leaves the harbour first on sundays".into(),
            ..req_with_max(10)
        };
        let scopes = [None, Some(brain_protocol::WantWire::CheckedCount)];

        for want in scopes {
            let recall = ResidentRecall::prepare(
                RecallRequest {
                    want,
                    ..req.clone()
                },
                &caller,
                &ctx,
            )
            .await
            .expect("a text recall is prepared with its cue vector");
            assert_eq!(
                recall.query_vector,
                Some(([7; 16], [0.25; brain_embed::VECTOR_DIM]))
            );
            assert!(!recall.cue_embed.semantic_unavailable);
            assert_eq!(recall.request.want, want);
        }
        assert_eq!(
            remote.calls.load(Ordering::Relaxed),
            1,
            "the repeated cue is served from the scope's cache"
        );

        // The same cue in another authorized scope is embedded for that scope.
        for (namespace, space) in [("other", 1), ("fixture", 2)] {
            let other = crate::RequestCaller::from_scope(
                brain_core::SpaceId(uuid::Uuid::from_u128(space)),
                [0; 16],
                [1; 16],
                namespace.into(),
                brain_metadata::api_keys::bits::RECALL,
            );
            let recall = ResidentRecall::prepare(req.clone(), &other, &ctx)
                .await
                .unwrap();
            assert!(recall.query_vector.is_some());
            assert!(!recall.cue_embed.semantic_unavailable);
        }
        assert_eq!(remote.calls.load(Ordering::Relaxed), 3);
    }

    /// An endpoint that accepts one input per request, as a single-embed
    /// deployment declares it.
    #[derive(Default)]
    struct SingleInputCueDispatcher(RemoteCueDispatcher);

    impl brain_embed::Dispatcher for SingleInputCueDispatcher {
        fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
            self.0.embed(text)
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            assert_eq!(texts.len(), 1, "a single-embed endpoint takes one input");
            self.0.embed_batch(texts)
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn batch_limits(&self) -> brain_embed::BatchLimits {
            brain_embed::BatchLimits::new(NonZeroUsize::MIN, std::num::NonZeroU64::MAX)
        }

        fn fingerprint(&self) -> [u8; 16] {
            [7; 16]
        }
    }

    #[tokio::test]
    async fn a_single_embed_endpoint_runs_the_semantic_lane_from_a_cached_cue() {
        use std::sync::atomic::Ordering;

        let root = tempfile::tempdir().unwrap();
        let remote = Arc::new(SingleInputCueDispatcher::default());
        let fixture = crate::test_support::keyed_ops_context_for_tests(remote.clone(), root.path());
        let cache =
            brain_embed::CueCache::new(16 * brain_embed::ENTRY_BYTES as u64, NonZeroUsize::MIN)
                .unwrap();
        let ctx = fixture.ctx.with_cue_cache(Arc::new(cache));
        let caller = crate::RequestCaller::from_scope(
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            [0; 16],
            [1; 16],
            "fixture".into(),
            brain_metadata::api_keys::bits::RECALL,
        );
        let req = RecallRequest {
            cue_text: "which dose of metformin was the patient prescribed".into(),
            ..req_with_max(10)
        };
        for _ in 0..2 {
            let recall = ResidentRecall::prepare(req.clone(), &caller, &ctx)
                .await
                .expect("a single-embed deployment prepares a text recall");
            assert_eq!(
                recall.query_vector,
                Some(([7; 16], [0.25; brain_embed::VECTOR_DIM]))
            );
            assert!(!recall.cue_embed.semantic_unavailable);
        }
        assert_eq!(
            remote.0.calls.load(Ordering::Relaxed),
            1,
            "the second recall reads the cached query embedding"
        );
    }

    /// An embedder that refuses every cue with a transport failure.
    struct FailingCueDispatcher;

    const FAILING_CUE_DETAIL: &str = "connection reset by the embedding endpoint";

    impl brain_embed::Dispatcher for FailingCueDispatcher {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async {
                Err(brain_embed::EmbedError::ProviderTransport {
                    provider: "failing-fixture",
                    detail: FAILING_CUE_DETAIL.into(),
                })
            })
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async {
                Err(brain_embed::EmbedError::ProviderTransport {
                    provider: "failing-fixture",
                    detail: FAILING_CUE_DETAIL.into(),
                })
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn occupies_calling_thread(&self) -> bool {
            false
        }

        fn fingerprint(&self) -> [u8; 16] {
            [9; 16]
        }
    }

    /// Records the fields of every WARN event under `brain_ops::recall`.
    #[derive(Clone, Default)]
    struct RecallWarnings(Arc<std::sync::Mutex<Vec<std::collections::BTreeMap<String, String>>>>);

    impl tracing::Subscriber for RecallWarnings {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == "brain_ops::recall" && *metadata.level() == tracing::Level::WARN
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut fields = std::collections::BTreeMap::new();
            event.record(
                &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                    fields.insert(field.name().to_owned(), format!("{value:?}"));
                },
            );
            self.0.lock().unwrap().push(fields);
        }

        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    #[tokio::test]
    async fn a_failing_embedder_reports_semantic_unavailable_and_warns_with_its_cause() {
        let root = tempfile::tempdir().unwrap();
        let fixture = crate::test_support::keyed_ops_context_for_tests(
            Arc::new(FailingCueDispatcher),
            root.path(),
        );
        let caller = crate::RequestCaller::from_scope(
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            [0; 16],
            [1; 16],
            "fixture".into(),
            brain_metadata::api_keys::bits::RECALL,
        );
        let warnings = RecallWarnings::default();
        let recall = {
            let _guard = tracing::subscriber::set_default(warnings.clone());
            let req = RecallRequest {
                cue_text: "what did the orchard keeper plant last spring".into(),
                ..req_with_max(10)
            };
            ResidentRecall::prepare(req, &caller, &fixture.ctx)
                .await
                .expect("a failed cue embed leaves a lexical recall")
        };
        assert!(recall.query_vector.is_none());
        assert!(recall.cue_embed.semantic_unavailable);
        assert_eq!(
            recall_degraded(recall.cue_embed.semantic_unavailable, None, false, false),
            Some(RecallDegradedWire::SemanticUnavailable)
        );
        let events = warnings.0.lock().unwrap();
        assert_eq!(events.len(), 1, "{events:?}");
        assert!(
            events[0]["error"].contains(FAILING_CUE_DETAIL),
            "the WARN names the embedder's cause: {events:?}"
        );
    }

    fn page_identity() -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid test identity")
    }

    /// Two claims in statement-id order, the first citing memory 1 and the
    /// second citing memory 2.
    fn two_claim_cell() -> CellReading {
        use brain_core::{
            EntityId, ExtractorId, KindCardinality, MemoryId, Polarity, PredicateId, Statement,
            StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
            WriterChannel,
        };
        let subject = EntityId::from_bytes([0x7A; 16]);
        let predicate = PredicateId::from(42);
        let mut ids = [StatementId::new(), StatementId::new()];
        ids.sort_by_key(|id| id.to_bytes());
        let claim = |id: StatementId, memory: u128| brain_planner::resolution::CellClaim {
            statement: Statement::new_root(
                id,
                StatementKind::Attribute,
                SubjectRef::Entity(subject),
                predicate,
                StatementObject::Value(StatementValue::Text(format!("value {memory}"))),
                Polarity::Affirmed,
                TrustTier::Asserted,
                WriterChannel::first_party(1),
                0.95,
                brain_core::EvidenceRef::default(),
                ExtractorId::from(0),
                1,
                1,
            ),
            cites: vec![MemoryId::from_raw(memory)],
        };
        CellReading {
            cell: brain_planner::resolution::DeclaredCell::new(subject, predicate),
            claims: vec![claim(ids[1], 2), claim(ids[0], 1)],
            contesting: Vec::new(),
            cardinality: Some(KindCardinality::Set),
            index_rows_visited: 2,
            truncated: false,
        }
    }

    fn paged_answer(
        reading: &CellReading,
        after: Option<&ClaimCursor>,
        candidates: &[brain_index::RankedItemId],
    ) -> brain_planner::resolution::Answer {
        let mut answer = crate::resolution::resolve_cell(reading, Want::Set, candidates, None, 1)
            .expect("set resolves");
        page_claims(&mut answer, reading, after, page_identity(), 1);
        answer
    }

    /// A checked answer the frame could not carry with its proof sources is
    /// stopped, and the recall's evidence is incomplete although the
    /// resolution has no gap, the required read finished and no set is a gap;
    /// the stop is what the frame's `checked_answer` shows.
    #[test]
    fn a_stopped_checked_answer_leaves_the_recall_evidence_incomplete() {
        use brain_protocol::ops::memory::{CheckedAnswerWire, CheckedStopWire};

        let answer = crate::resolution::resolve_passages(&[], Some(10), 0, &[]).unwrap();
        assert!(answer.gaps.is_empty());
        for reason in [
            CheckedStopWire::SourceUnavailable,
            CheckedStopWire::PageBudget,
        ] {
            let stop = CheckedAnswerWire::Incomplete { reason };
            let mut frame = recall_frame(Vec::new(), &answer, None, None);
            frame.checked_answer = Some(Box::new(stop.clone()));
            settle_evidence_complete(&mut frame, &answer, Some(true), false);
            assert!(!frame.evidence_complete, "{reason:?} stops the answer");
            assert_eq!(frame.checked_answer.as_deref(), Some(&stop));
        }

        let mut frame = recall_frame(Vec::new(), &answer, None, None);
        frame.checked_answer = Some(Box::new(CheckedAnswerWire::Absent));
        settle_evidence_complete(&mut frame, &answer, Some(true), false);
        assert!(frame.evidence_complete, "an answer that was not stopped");
    }

    /// The other parts decide alone too: an unfinished required read or a
    /// set gap leaves the evidence incomplete with every other part clear.
    #[test]
    fn an_unfinished_required_read_or_a_set_gap_leaves_the_recall_evidence_incomplete() {
        let answer = crate::resolution::resolve_passages(&[], Some(10), 0, &[]).unwrap();
        let mut frame = recall_frame(Vec::new(), &answer, None, None);
        settle_evidence_complete(&mut frame, &answer, Some(false), false);
        assert!(!frame.evidence_complete);
        settle_evidence_complete(&mut frame, &answer, None, true);
        assert!(!frame.evidence_complete);
        settle_evidence_complete(&mut frame, &answer, None, false);
        assert!(frame.evidence_complete);
    }

    #[test]
    fn existing_recall_fields_carry_visible_provenance() {
        let reading = two_claim_cell();
        let candidates = [brain_index::RankedItemId::Memory(
            brain_core::MemoryId::from_raw(1),
        )];
        let answer = paged_answer(&reading, None, &candidates);
        let mut frame = recall_frame(Vec::new(), &answer, None, None);
        wire_evidence::attach_claim_evidence(&mut frame, &reading);
        assert_eq!(frame.claims.len(), 1);
        assert_eq!(frame.claims[0].evidence, [1]);
        assert!(!frame.claims_next_cursor.is_empty());
    }

    #[test]
    fn internal_completion_keeps_public_recall_projection_semantics() {
        use brain_planner::executor::{RecallReadPolicy, RequiredCoverage};
        use brain_planner::plan::recall::{bind_cell, RequiredIntent, RequiredProjection};
        use brain_planner::query::{ProofDisplay, ReadStatus, WorkBudget};

        let (_root, _resident, reader) = recall_test_resident();
        let snapshot = reader.pin_snapshot().unwrap();
        let keys = recall_test_space_key(None).unwrap();
        let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(5), Arc::default());
        let pin = reader
            .recall_read(
                &snapshot.phase(),
                RecallReadPolicy::new(&keys, &|_, _| true, &|_| true, &deadline, 1),
            )
            .unwrap();
        let scope = QueryScope::from_authorized(reader.identity());
        let cell = ClaimCell::new([1; 16], "fixture:measure").unwrap();
        let intent =
            RequiredIntent::one(RequiredProjection::Claims, bind_cell(scope, &cell).unwrap())
                .unwrap();
        let budget = |work| WorkBudget::new(128, work, 64 * 1024, deadline.clone()).unwrap();

        let reading = two_claim_cell();
        let candidates = [RankedItemId::Memory(MemoryId::from_raw(1))];
        let answer = paged_answer(&reading, None, &candidates);
        let mut frame = recall_frame(Vec::new(), &answer, None, None);
        wire_evidence::attach_claim_evidence(&mut frame, &reading);
        let wire = brain_protocol::ResponseBody::Recall(frame.clone()).encode();

        for (coverage, work) in [
            (RequiredCoverage::Covered, 512),
            (RequiredCoverage::Covered, 0),
            (RequiredCoverage::PendingOverlay, 512),
            (RequiredCoverage::Unsettled, 512),
            (RequiredCoverage::Uncovered, 512),
            (RequiredCoverage::HistoryUnavailable, 512),
        ] {
            let mut outcome =
                pin.execute_required_claims(&intent, coverage, &mut budget(work), |_, _, _| {
                    panic!("the scope contains no claims")
                });
            match (coverage, work, outcome.status()) {
                (RequiredCoverage::Covered, 512, ReadStatus::ExhaustedExact(certificate)) => {
                    assert_eq!(certificate.exhausted_rows(), 0);
                }
                (RequiredCoverage::HistoryUnavailable, _, ReadStatus::HistoryUnavailable) => {}
                (_, _, ReadStatus::Incomplete(_))
                    if coverage != RequiredCoverage::HistoryUnavailable
                        && (coverage != RequiredCoverage::Covered || work == 0) => {}
                (_, _, status) => panic!("unexpected completion {status:?} for {coverage:?}"),
            }
            project_required_evidence(&mut outcome, &pin, [], true, &mut budget(0), |_, _, _| {
                panic!("an empty projection has no witnesses")
            })
            .unwrap();
            assert_eq!(outcome.proof_display(), ProofDisplay::Complete);
            let body =
                brain_protocol::ResponseBody::decode(brain_protocol::Opcode::RecallResp, &wire)
                    .unwrap();
            let brain_protocol::ResponseBody::Recall(decoded) = body else {
                panic!("expected a recall response");
            };
            assert_eq!(decoded, frame);
            assert!(decoded.evidence_complete);
            assert_eq!(decoded.claims[0].evidence, [1]);
            assert_eq!(
                ClaimCursor::decode(&decoded.claims_next_cursor)
                    .unwrap()
                    .last,
                decoded.claims[0].statement_id
            );
        }

        let witness = brain_metadata::EventWitness::from_span(
            MemoryId::from_raw(7),
            brain_core::time::Span::new(0, 2).unwrap(),
        );
        for (total, witnesses, more_witnesses) in [
            (0, vec![], false),
            (1, vec![witness], false),
            (3, vec![witness], true),
        ] {
            let result = EventRecallOutcome::project(EventOperatorOutcome::CompleteCount {
                total,
                witnesses,
                more_witnesses,
            })
            .unwrap()
            .respond(|after| {
                assert!(after.is_none());
                Ok(None)
            })
            .unwrap();
            assert_eq!(result.evidence_complete, !more_witnesses);
            let Some(EventResultWire::CompleteCount {
                total: reported,
                witnesses,
                more_witnesses: more,
            }) = result.event_result
            else {
                panic!("expected count");
            };
            assert_eq!(reported, total);
            assert_eq!(more, more_witnesses);
            if total != 0 {
                assert_eq!(witnesses.as_slice()[0].memory_id, 7);
            }
        }
    }

    #[test]
    fn claim_page_evidence_ignores_later_pages() {
        let reading = two_claim_cell();
        // Only the first claim's memory was returned; the second page's claim
        // cites a memory no candidate carries.
        let candidates = [brain_index::RankedItemId::Memory(
            brain_core::MemoryId::from_raw(1),
        )];
        let answer = paged_answer(&reading, None, &candidates);
        let Shape::Set { claims, cursor } = &answer.shape else {
            panic!("a set stays a set");
        };
        assert_eq!(claims.len(), 1);
        assert!(cursor.is_some(), "a later page exists");
        assert!(answer.gaps.is_empty());
    }

    #[test]
    fn claim_page_evidence_reports_own_gap() {
        let reading = two_claim_cell();
        let candidates = [brain_index::RankedItemId::Memory(
            brain_core::MemoryId::from_raw(1),
        )];
        let first = paged_answer(&reading, None, &candidates);
        let Shape::Set { claims, .. } = &first.shape else {
            panic!("a set stays a set");
        };
        let after = ClaimCursor::new(page_identity().generation(), claims[0].id.to_bytes());
        let second = paged_answer(&reading, Some(&after), &candidates);
        let Shape::Set { claims, cursor } = &second.shape else {
            panic!("a set stays a set");
        };
        assert_eq!(claims.len(), 1);
        assert!(cursor.is_none());
        assert_eq!(second.gaps.len(), 1);
        assert_eq!(
            second.gaps[0].item,
            brain_index::RankedItemId::Memory(brain_core::MemoryId::from_raw(2))
        );
    }

    #[test]
    fn claims_cursor_rejects_a_truncated_statement_id() {
        let bytes = ClaimCursor::new(uuid::Uuid::from_u128(1), [7; 16]).encode();
        assert!(ClaimCursor::decode(&bytes[..bytes.len() - 1]).is_err());
    }

    #[test]
    fn claims_cursor_binds_the_generation_that_issued_it() {
        let identity = |generation| {
            brain_storage::SpaceIdentity::new(
                brain_storage::NamespaceUuid::allocate(),
                brain_core::SpaceId(uuid::Uuid::from_u128(1)),
                uuid::Uuid::from_u128(generation),
            )
            .expect("valid test identity")
        };
        let issued = ClaimCursor::new(uuid::Uuid::from_u128(2), [7; 16]);
        let decoded = ClaimCursor::decode(&issued.encode()).expect("round trip");
        assert_eq!(decoded, issued);
        decoded
            .require_generation(identity(2))
            .expect("same generation");
        let error = decoded
            .require_generation(identity(3))
            .expect_err("another generation");
        assert!(matches!(
            error,
            OpError::InvalidRequest(ref message) if message.contains("another generation")
        ));
    }

    #[test]
    fn retriever_to_wire_name_matches_each_variant() {
        assert_eq!(
            retriever_to_wire_name(Retriever::Semantic),
            RetrieverNameWire::Semantic
        );
        assert_eq!(
            retriever_to_wire_name(Retriever::Lexical),
            RetrieverNameWire::Lexical
        );
        assert_eq!(
            retriever_to_wire_name(Retriever::Graph),
            RetrieverNameWire::Graph
        );
    }
}

#[cfg(test)]
mod evidence_flag_tests {
    use super::evidence_flags;
    use brain_metadata::tables::memory::flags::ACTIVE;
    use brain_protocol::ops::memory::recall_hit_flags::{CONTESTED, STALE};

    #[test]
    fn the_stale_and_contested_flags_are_the_read_time_verdicts() {
        assert_eq!(evidence_flags(ACTIVE, true, false), ACTIVE | STALE);
        assert_eq!(evidence_flags(ACTIVE | STALE, false, false), ACTIVE);
        assert_eq!(evidence_flags(ACTIVE, false, false), ACTIVE);
        assert_eq!(evidence_flags(ACTIVE, false, true), ACTIVE | CONTESTED);
        assert_eq!(evidence_flags(ACTIVE | CONTESTED, false, false), ACTIVE);
        assert_eq!(
            evidence_flags(ACTIVE, true, true),
            ACTIVE | STALE | CONTESTED
        );
    }
}
