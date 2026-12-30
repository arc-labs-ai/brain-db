use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_core::nodes::assertion_derivation::AssertionId;
use brain_core::nodes::{Attachment, CreatedAt, SourceContext};
use brain_core::{EntityId, MemoryKind, PredicateId, StatementId};
use brain_index::tantivy_shard::{tokenizer::lexical_terms, SpeakerCue};
use brain_index::{LexicalGenerationIdentity, LexicalRetriever, RankedItem, RankedItemId};
use brain_metadata::attribution::subject_references;
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::query_access::{
    CursorBudget, CursorItem, IndexKey, MemoryRead, ReadAdmission, ScopedRead, VisibleClaim,
};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::space_usage::{
    salience_now, usage_prior, SpaceMemoryUsage, SpaceUsageError, SpaceUsageReader,
};
use brain_metadata::statement::resolve::currency_byte;
use brain_metadata::tables::edge::{
    derived_by as edge_derived_by, list_memory_edges_from_checked, origin as edge_origin, EdgeData,
    MemoryEdgePage,
};
use brain_metadata::tables::entity_mention::MentionKeyError;
#[cfg(test)]
use brain_metadata::tables::statement::STATEMENTS_BY_EVIDENCE_TABLE;
use brain_metadata::tables::statement::{subject_kind_byte, OpenStatementRows, StatementMetadata};
use brain_metadata::{
    predicate_lookup_by_qname, DeclScope, EventPostingTime, PredicateOpError, SpaceAssertionTable,
    QUESTION_PREDICATE, RELATION_DOCUMENT_PREDICATE,
};
use brain_protocol::envelope::response::{
    RecallTraceDiagnostics, RecallTraceScore, RecallTraceScorerPromotion,
    RecallTraceStatementSource,
};
use brain_protocol::ops::memory::{
    EdgeDirectionWire, RecallTraceLane, RecallTraceLaneBudget, RecallTraceOverlay,
    RecallTraceRanks, RecallTraceSlot, RecallTraceSlotEntity, RecallTraceSlotResolution,
    RecallTraceStop, RecallTraceWork, TraceReadBackend, TraceTimeBounds, WantWire,
};
use brain_protocol::{
    InspectTextRangeWire, MatchedQuestion, MatchedQuestionSourceWire, ServerRequestId,
    MAX_EXCHANGE_TEXT_BYTES,
};

use crate::config::StatementCandidateLimit;
use crate::executor::claim_text::MatchedStatement;
use crate::executor::ivf_probe::{Done, ExactSimilarities, ProbeCandidates, ProbeOutcome};
use crate::executor::IvfOffer;
use crate::executor::{
    ExecutionContext, QueryDeadline, QueryExecutionError, RecallTraceSink, RecallTraceStage,
    TraceLimits, TraceRow,
};
use crate::plan::recall::{
    AggregateOperator, AnswerTypeCandidate, BindingOutcome, CheckedProjection, CueProjection,
    RankedRecallPlan, RankedRecallWork, RecallInventory, RecallSlotInput, RecallSlotStatus,
    RecallSlots, RelationSlot, SaidAtWindow, SlotResolution, SlotStop, StatementKindBudgets,
    TraversalDirection,
};
use crate::query::{
    fuse_admitted, AccessStrategy, AdmittedRows, BoundQuery, ClaimLane, Estimate, ExactRecallPlan,
    OperatorBudget, OperatorMetrics, PhysicalPlan, PlannedRecall, PullError, QueryBudget,
    QueryBudgetError, QueryScope, QueryStop, RankedFusion, RowPredicateSummary, UnaryOperator,
    VectorAccess, VectorAccessStats, VectorPath, VectorRegime, EXACT_RECALL_BUDGET,
    VECTOR_CANDIDATES,
};
use crate::recall_limits::{
    CLAIM_ROWS, GRAPH_EDGE_ENTRIES, GRAPH_FANOUT, GRAPH_SEEDS, LEXICAL_CANDIDATES,
    MAX_RECALL_RESULTS, RETURNED_EDGES, STALE_EVIDENCE_CLAIMS, STATEMENT_CANDIDATES, TEXT_BYTES,
    TXN_OVERLAY_ENTRIES,
};
use crate::resolution::cell::read_scoped_cell;
use crate::resolution::{CellClaim, CellReading, DeclaredCell};
use crate::retrieval::filters::read_source_context;
#[cfg(test)]
use crate::retrieval::fusion::fuse_recall_rrf;
use crate::retrieval::fusion::FusedItem;
use crate::retrieval::router::Retriever;

use super::postings::{
    Bm25Scorer, LexicalCounters, LexicalCoverageRefusal, LexicalOverlay, LexicalTraversal,
    PredicateWork, LOOKUP_STEPS,
};
use super::*;
use crate::executor::{AnnGraph, PinnedAnn, ResidentSpaceVectors, VectorAccessCosts};
use crate::executor::{
    QuantizedVector, ResidentHypeVectors, ResidentStatementVectors, StatementVectorWidth,
};

#[path = "resident_exact_recall_adjacency.rs"]
mod adjacency;
#[path = "resident_exact_recall_consolidated.rs"]
mod consolidated;
#[path = "resident_exact_recall_coverage.rs"]
mod coverage;
#[path = "resident_exact_recall_cue_terms.rs"]
mod cue_terms;
#[path = "resident_exact_recall_diversity.rs"]
mod diversity;
#[path = "resident_exact_recall_gate.rs"]
mod gate;
#[path = "resident_exact_recall_hop.rs"]
mod hop;
#[path = "resident_exact_recall_lexical.rs"]
mod lexical;
#[path = "resident_exact_recall_membership.rs"]
pub mod membership;
pub use lexical::CoveredLexicalRead;
#[path = "resident_exact_recall_occurrences.rs"]
mod occurrences;
#[path = "resident_exact_recall_passage.rs"]
mod passage;
#[cfg(feature = "proof-test-observer")]
pub use passage::install_required_cue_proof_observer;
use passage::RequiredPassages;
pub use passage::{CheckedAnswer, CheckedAnswerCount, CheckedAnswerIncomplete, CheckedAnswerValue};
#[path = "resident_exact_recall_paths.rs"]
mod paths;
#[path = "resident_exact_recall_premise.rs"]
mod premise;
#[path = "resident_exact_recall_relevance.rs"]
mod relevance;
#[path = "resident_exact_recall_required.rs"]
mod required;
pub use required::RequiredCoverage;
#[path = "resident_exact_recall_proof.rs"]
mod proof;
pub use proof::{
    ResidentProofDisposition, ResidentProofPage, ResidentProofPremise, ResidentProofRead,
    ResidentProofRequest, ResidentProofResult, ResidentRankedContext,
};
#[path = "resident_exact_recall_restatement.rs"]
mod restatement;
#[path = "resident_exact_recall_reverse.rs"]
mod reverse;
#[path = "resident_exact_recall_said_at.rs"]
mod said_at;
#[path = "resident_exact_recall_shape.rs"]
pub mod shape;
#[path = "resident_exact_recall_statements.rs"]
pub mod statements;
#[path = "resident_exact_recall_succession.rs"]
mod succession;
#[cfg(test)]
#[path = "resident_exact_recall_vector_paths_tests.rs"]
mod vector_paths_tests;
#[path = "resident_exact_recall_weighing.rs"]
mod weighing;
use consolidated::DerivedFromReads;
use coverage::{CoveragePool, CoverageRead, CoverageSelection, COVERAGE_POOL};
use cue_terms::{weigh_cue, WeightedCue};
use diversity::Diversity;
use lexical::{
    merge_memory_lexical, pending_replacements, MemoryLexicalFallback, MemoryLexicalProvenance,
    MemoryLexicalSearch, MemoryLexicalWork, LEXICAL_DEPTH,
};
use occurrences::OccurrenceRead;
use premise::{EvidenceRead, PremiseCue, ReadFault, StoredLexicon, PREMISE_HITS};
pub use premise::{
    PremiseCheck, PremiseUncertainty, PremiseWitness, RequiredPremiseVerdict, RequiredPremises,
};

/// The most claims of one unanswered candidate its premise judgement reads.
const CLAIM_READS: usize = 64;
pub use paths::{
    PathEdge, PathEvidence, WalkCompletion, WalkDepth, WalkPath, WalkReport, WalkStop,
};
pub use relevance::Relevance;
use relevance::{
    HitEvidence, QuestionSample, RelevanceScan, SemanticRelevance, StatementVectorReads,
    QUESTION_SAMPLE,
};
use reverse::{reverse_candidates, ReverseSource};
use statements::{
    statement_matches, statement_trace_lane, AdmittedStatementLane, MatchedQuestions,
    StatementEvidencePair, StatementExhaustion, StatementLane, StatementLaneProbe, StatementLanes,
    StatementMatchRead, StatementProjection, StatementRanking,
};
pub use statements::{EvidenceOmissions, RecallEvidence, RecalledWalk};
use weighing::{weigh_at_salience_floor, BoundedWeighing, CandidateReads, WeighingDrops};

const CHECKPOINT_INTERVAL: usize = 64;
const TRACE_SAMPLE: usize = 64;
/// Longest text, in bytes, a traced RECALL gives one lane candidate.
const TRACE_TEXT_BYTES: usize = 256;
/// Decoded vector frames one RECALL may keep for reuse. The plaintext lives only
/// for that RECALL; frames beyond the bound are decoded again on demand.
const RECALL_FRAME_CACHE_BYTES: usize = 8 * 1024 * 1024;

type RecallResult<T> = Result<T, QueryExecutionError>;
type MemoryTable = redb::ReadOnlyTable<[u8; 16], MemoryMetadata>;
type SourceTimeFilter<'a> = dyn Fn(Option<&CreatedAt>) -> bool + 'a;
type CandidatePredicate<'a> =
    dyn Fn(&redb::ReadTransaction, &MemoryMetadata) -> RecallResult<bool> + Sync + 'a;

struct RecallEligibility<'a> {
    generation: SpaceIdentity,
    predicate: &'a CandidatePredicate<'a>,
}

impl RecallEligibility<'_> {
    fn check_generation(&self, generation: SpaceIdentity) -> RecallResult<()> {
        if self.generation != generation {
            return Err(QueryExecutionError::ScopeMismatch);
        }
        Ok(())
    }
}

/// Carries the first predicate fault through lanes with a boolean predicate.
struct CandidateCheck<'a> {
    snapshot: &'a redb::ReadTransaction,
    predicate: Option<&'a CandidatePredicate<'a>>,
    fault: RefCell<Option<QueryExecutionError>>,
}

impl CandidateCheck<'_> {
    fn evaluate(&self, row: &MemoryMetadata) -> RecallResult<bool> {
        self.predicate
            .map_or(Ok(true), |test| test(self.snapshot, row))
    }

    fn accepts(&self, row: &MemoryMetadata) -> bool {
        self.admit(|| self.evaluate(row))
    }

    fn admit(&self, test: impl FnOnce() -> RecallResult<bool>) -> bool {
        if self.fault.borrow().is_some() {
            return false;
        }
        match test() {
            Ok(accepted) => accepted,
            Err(error) => {
                *self.fault.borrow_mut() = Some(error);
                false
            }
        }
    }

    fn check(&self) -> RecallResult<()> {
        self.fault.take().map_or(Ok(()), Err)
    }
}

/// Whether a hydrated recall hit came from committed records or the transaction overlay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HitRowSource {
    Committed,
    Pending,
}

impl HitRowSource {
    pub fn is_pending(self) -> bool {
        self == Self::Pending
    }
}

type HitRowProjector<'a> = dyn Fn(&redb::ReadTransaction, &MemoryMetadata, Option<&str>, HitRowSource) -> RecallResult<()>
    + 'a;
type QueryVector<'a> = ([u8; 16], &'a [f32; VECTOR_DIM]);

#[derive(Clone, Copy)]
pub struct PromotedAssertion {
    id: AssertionId,
    time: EventPostingTime,
}

impl PromotedAssertion {
    pub const fn id(self) -> AssertionId {
        self.id
    }

    pub const fn time(self) -> EventPostingTime {
        self.time
    }
}

pub struct ExchangeMember {
    memory_id: MemoryId,
    text: String,
    created_at: Option<CreatedAt>,
    ingested_at: u64,
    assertion: Option<PromotedAssertion>,
    speaker: Option<String>,
    attachments: Vec<Attachment>,
    matched: bool,
}

impl ExchangeMember {
    pub const fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    pub const fn created_at(&self) -> Option<&CreatedAt> {
        self.created_at.as_ref()
    }

    pub const fn ingested_at(&self) -> u64 {
        self.ingested_at
    }

    pub const fn assertion(&self) -> Option<PromotedAssertion> {
        self.assertion
    }

    pub const fn matched(&self) -> bool {
        self.matched
    }

    /// Takes what the turn's attachments are described as.
    pub fn take_attachments(&mut self) -> Vec<Attachment> {
        std::mem::take(&mut self.attachments)
    }

    pub fn into_text_and_speaker(self) -> (String, Option<String>) {
        (self.text, self.speaker)
    }
}

fn exchange_member(
    row: &MemoryMetadata,
    text: &str,
    speaker: Option<String>,
    matched: bool,
    remaining: &mut usize,
) -> ExchangeMember {
    let len = text.floor_char_boundary(text.len().min(*remaining));
    *remaining -= len;
    ExchangeMember {
        memory_id: row.memory_id(),
        text: text[..len].to_owned(),
        created_at: None,
        ingested_at: row.ingested_at,
        assertion: None,
        speaker,
        attachments: Vec::new(),
        matched,
    }
}

pub struct ExactRecallInputs<'a> {
    cue: &'a str,
    checked_projection: Option<CheckedProjection>,
    eligibility: Option<RecallEligibility<'a>>,
    restorable_tombstones: bool,
    hit_row_projector: Option<&'a HitRowProjector<'a>>,
    statements: StatementLanes<'a>,
    statement_candidates: StatementCandidateLimit,
    vector: Option<QueryVector<'a>>,
    vector_match_facet: Option<super::FacetPredicate>,
    statement_vectors: Option<(&'a ResidentStatementVectors, StatementVectorWidth)>,
    answered_questions: Option<(&'a ResidentHypeVectors, StatementVectorWidth)>,
    threshold: f32,
    overlay: Option<RecallTxnOverlay>,
    limits: RecallLimits,
    read_at_unix_nanos: u64,
    record_as_of: Option<u64>,
    inventory_keys: Option<&'a dyn EntityKeys>,
    admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
    memory_retriever: Option<&'a dyn LexicalRetriever>,
    memory_kind: Option<MemoryKind>,
    sessions: &'a [u64],
    graph_enabled: bool,
    trace_identity: Option<(&'a str, ServerRequestId)>,
    trace_overlay: Option<RecallTraceOverlay>,
    proof_authorization: [u8; 32],
    salience_floor: f32,
    retrieval_end: Option<&'a mut Option<Instant>>,
    include_text: bool,
    source_time_filter: Option<&'a SourceTimeFilter<'a>>,
    said_at_window: Option<&'a SaidAtWindow>,
    memory_access: Option<MemoryAccess<'a>>,
    memory_pin: Option<PinnedAnn>,
    vector_share_from: Option<Instant>,
    prepared_vector: Option<PreparedVectorLane>,
}

/// The space's memory vectors, the shard's measured costs, and the disk IVF view the
/// caller can probe.
struct MemoryAccess<'a> {
    vectors: &'a ResidentSpaceVectors,
    costs: &'a VectorAccessCosts,
    ivf: Option<&'a IvfOffer>,
}

/// The index state and share start used by both planning and execution.
struct PlannedMemoryAccess {
    pin: PinnedAnn,
    planned_at: Instant,
}

impl MemoryAccess<'_> {
    /// What the planner reads to choose the memory-vector lane's path: the pinned index
    /// state, the shard's lane costs, the space's rest, and the time the request has left.
    fn stats(
        &self,
        planned: &PlannedMemoryAccess,
        deadline: &QueryDeadline,
        historical: bool,
    ) -> VectorAccessStats {
        self.costs.access_stats(
            self.vectors,
            if historical {
                crate::query::AnnState::Absent
            } else {
                planned.pin.state()
            },
            deadline
                .expires_at()
                .saturating_duration_since(planned.planned_at),
            self.ivf.filter(|_| !historical),
        )
    }

    /// Records ordinary scan and probe costs, and the recall's execution time outside the lane.
    fn record(&self, outcome: Option<VectorLaneOutcome>, execute: Duration) {
        let Some(outcome) = outcome else {
            return;
        };
        // The scan and base probe estimates use sequential reads and ordinary beams.
        match (outcome.regime, outcome.path) {
            (VectorRegime::OverMatches { .. } | VectorRegime::Deepened { .. }, _) => {}
            (_, VectorPath::Exact | VectorPath::ExactBounded) => {
                self.costs
                    .record_exact(outcome.elapsed, outcome.rows_visited);
                self.costs.record_random_row(
                    outcome.elapsed,
                    outcome.rows_visited,
                    outcome.frame_decodes,
                    outcome.frame_decode_time,
                );
            }
            (_, VectorPath::Ann { .. }) => self.costs.record_ann(outcome.elapsed),
            (_, VectorPath::Ivf { .. }) => {}
        }
        self.vectors
            .recall_costs()
            .record_rest(execute.saturating_sub(outcome.elapsed));
    }
}

/// Limits resolved once per recall; a caller may only lower them.
#[derive(Clone, Copy)]
struct RecallLimits {
    graph_edge_entries: usize,
    returned_edges: u64,
}

impl Default for RecallLimits {
    fn default() -> Self {
        Self {
            graph_edge_entries: GRAPH_EDGE_ENTRIES,
            returned_edges: RETURNED_EDGES,
        }
    }
}

pub struct PendingEncode {
    source_context: Option<SourceContext>,
    row: MemoryMetadata,
    text: String,
    vector: [f32; VECTOR_DIM],
    terms: BTreeMap<String, u32>,
    length: u32,
}

#[derive(Clone, Copy)]
struct PendingEdge {
    from: MemoryId,
    kind: EdgeKind,
    to: MemoryId,
    weight: f32,
}

#[derive(Default)]
pub struct RecallTxnOverlay {
    encodes: HashMap<MemoryId, PendingEncode>,
    edges_by_endpoint: HashMap<MemoryId, Vec<PendingEdge>>,
    unlinks: HashSet<(MemoryId, EdgeKind, MemoryId)>,
    tombstones: HashSet<MemoryId>,
    entries: usize,
}

impl<'a> ExactRecallInputs<'a> {
    pub fn new(
        cue: &'a str,
        vector: Option<([u8; 16], &'a [f32; VECTOR_DIM])>,
        threshold: f32,
    ) -> Self {
        Self {
            cue,
            checked_projection: None,
            eligibility: None,
            restorable_tombstones: false,
            hit_row_projector: None,
            statements: StatementLanes::default(),
            statement_candidates: StatementCandidateLimit::default(),
            vector,
            vector_match_facet: None,
            statement_vectors: None,
            answered_questions: None,
            threshold,
            overlay: None,
            limits: RecallLimits::default(),
            read_at_unix_nanos: 0,
            record_as_of: None,
            inventory_keys: None,
            admits_mention: &|_, _| true,
            memory_retriever: None,
            memory_kind: None,
            sessions: &[],
            graph_enabled: false,
            trace_identity: None,
            trace_overlay: None,
            proof_authorization: [0; 32],
            salience_floor: 0.0,
            retrieval_end: None,
            include_text: true,
            source_time_filter: None,
            said_at_window: None,
            memory_access: None,
            memory_pin: None,
            vector_share_from: None,
            prepared_vector: None,
        }
    }

    /// Select a checked answer for this exact-space recall.
    #[must_use]
    pub fn with_checked_projection(mut self, projection: CheckedProjection) -> Self {
        self.checked_projection = Some(projection);
        self
    }

    /// Supplies the facet that bounds the recall predicate for planning and snapshot reads.
    #[must_use]
    pub fn with_vector_match_facet(mut self, facet: impl Into<super::FacetPredicate>) -> Self {
        self.vector_match_facet = Some(facet.into());
        self
    }

    /// Plans and reads the memory-vector lane against `vectors`: the planner chooses the
    /// lane's access path from the pinned index state and the shard's measured `costs`,
    /// and the recall records what the lane it carried out cost.
    #[must_use]
    pub fn with_memory_access(
        mut self,
        vectors: &'a ResidentSpaceVectors,
        costs: &'a VectorAccessCosts,
    ) -> Self {
        self.memory_access = Some(MemoryAccess {
            vectors,
            costs,
            ivf: None,
        });
        self
    }

    /// Offers the planner `offer`'s pinned disk IVF view. Only a caller that probes that
    /// view and hands the result back as a [`PreparedVectorLane`] may offer one, because a
    /// plan that chooses it cannot execute without the prepared lane. Without memory access
    /// the offer is unused.
    #[must_use]
    pub fn with_ivf_offer(mut self, offer: &'a IvfOffer) -> Self {
        if let Some(access) = &mut self.memory_access {
            access.ivf = Some(offer);
        }
        self
    }

    fn candidate_check<'s>(&'s self, snapshot: &'s redb::ReadTransaction) -> CandidateCheck<'s> {
        CandidateCheck {
            snapshot,
            predicate: self
                .eligibility
                .as_ref()
                .map(|eligibility| eligibility.predicate),
            fault: RefCell::new(None),
        }
    }

    /// Check candidate eligibility in the recall's pinned snapshot. The supplied
    /// predicate must use bounded reads for each candidate in this generation.
    #[must_use]
    pub fn with_eligibility(
        mut self,
        generation: SpaceIdentity,
        predicate: &'a (impl Fn(&redb::ReadTransaction, &MemoryMetadata) -> RecallResult<bool> + Sync),
    ) -> Self {
        self.eligibility = Some(RecallEligibility {
            generation,
            predicate,
        });
        self
    }

    /// The eligibility predicate admits restorable tombstones for vector scoring.
    #[must_use]
    pub fn with_restorable_tombstones(mut self) -> Self {
        self.restorable_tombstones = true;
        self
    }

    /// Calls the projector once per returned memory hit, in returned order,
    /// after hydration, using the recall's pinned snapshot. Exchange members
    /// are excluded. Transaction overlay rows are reported as pending.
    /// A projector error fails the whole recall.
    #[must_use]
    pub fn with_hit_row_projector(mut self, project: &'a HitRowProjector<'a>) -> Self {
        self.hit_row_projector = Some(project);
        self
    }

    #[must_use]
    pub fn with_text(mut self, include_text: bool) -> Self {
        self.include_text = include_text;
        self
    }

    /// Raise the fused memories said inside `window`; none is removed.
    #[must_use]
    pub fn with_said_at_window(mut self, window: &'a SaidAtWindow) -> Self {
        self.said_at_window = Some(window);
        self
    }

    pub fn with_source_time_filter(
        mut self,
        filter: &'a dyn Fn(Option<&CreatedAt>) -> bool,
    ) -> Self {
        self.source_time_filter = Some(filter);
        self
    }

    pub fn with_passage_search(
        mut self,
        inventory_keys: Option<&'a dyn EntityKeys>,
        admits_mention: &'a dyn Fn(Option<SubjectId>, SessionId) -> bool,
        memory_retriever: Option<&'a dyn LexicalRetriever>,
        sessions: &'a [u64],
        kind: Option<MemoryKind>,
        graph_enabled: bool,
    ) -> Self {
        self.inventory_keys = inventory_keys;
        self.admits_mention = admits_mention;
        self.memory_retriever = memory_retriever;
        self.memory_kind = kind;
        self.sessions = sessions;
        self.graph_enabled = graph_enabled;
        self
    }

    /// The resident statement vectors the second hop orders bridges and
    /// scores paths by. Without them every binding carries no similarity.
    #[must_use]
    pub fn with_statement_similarity(
        mut self,
        vectors: &'a ResidentStatementVectors,
        width: StatementVectorWidth,
    ) -> Self {
        self.statement_vectors = Some((vectors, width));
        self
    }

    /// The space's answered questions, from which a passage recall measures
    /// the cosine populations that judge its relevance.
    pub fn with_answered_questions(
        mut self,
        questions: &'a ResidentHypeVectors,
        width: StatementVectorWidth,
    ) -> Self {
        self.answered_questions = Some((questions, width));
        self
    }

    pub fn with_trace_identity(mut self, build: &'a str, request: ServerRequestId) -> Self {
        self.trace_identity = Some((build, request));
        self
    }

    pub fn with_trace_overlay(mut self, overlay: RecallTraceOverlay) -> Self {
        self.trace_overlay = Some(overlay);
        self
    }

    #[must_use]
    pub fn with_proof_authorization(mut self, authorization: [u8; 32]) -> Self {
        self.proof_authorization = authorization;
        self
    }

    /// Reads the record as it stood at `as_of`, when given: occurrences
    /// recorded by then, and claims as they stood then — extracted by then,
    /// and withdrawn only by what was recorded by then.
    pub fn with_record_as_of(mut self, as_of: Option<u64>) -> Self {
        self.record_as_of = as_of;
        self
    }

    pub fn with_statement_search(
        mut self,
        retriever: &'a dyn LexicalRetriever,
        tail: &'a brain_index::StatementTail,
        sessions: &'a [u64],
        record_time: Option<u64>,
    ) -> Self {
        self.statements
            .set_lexical(retriever, tail, sessions, record_time);
        self
    }

    pub fn with_statement_lanes(
        mut self,
        lanes: StatementLanes<'a>,
        candidates: StatementCandidateLimit,
    ) -> Self {
        self.statements = lanes;
        self.statement_candidates = candidates;
        self
    }

    pub fn with_statement_lane(mut self, lane: StatementLane<'a>) -> RecallResult<Self> {
        self.statements.add(lane)?;
        Ok(self)
    }

    /// Record when candidate retrieval hands off to fusion.
    pub fn recording_retrieval_end(mut self, end: &'a mut Option<Instant>) -> Self {
        self.retrieval_end = Some(end);
        self
    }

    /// Reads salience as of `now_unix_nanos`. Without a read time, each hit's
    /// salience is read at its anchor, undecayed.
    #[must_use]
    pub fn read_at(mut self, now_unix_nanos: u64) -> Self {
        self.read_at_unix_nanos = now_unix_nanos;
        self
    }

    /// Drops every hit whose salience at the read time is below `floor`, a
    /// value in `[0, 1]`.
    #[must_use]
    pub fn with_salience_floor(mut self, floor: f32) -> Self {
        self.salience_floor = floor;
        self
    }

    /// Lowers the number of edge entries one graph walk may visit; it cannot exceed the plan ceiling.
    #[must_use]
    pub fn with_graph_edge_entries(mut self, limit: usize) -> Self {
        self.limits.graph_edge_entries = limit.min(GRAPH_EDGE_ENTRIES);
        self
    }

    /// Lowers the number of edges one recall may return; it cannot exceed the plan ceiling.
    #[must_use]
    pub fn with_returned_edges(mut self, limit: u64) -> Self {
        self.limits.returned_edges = limit.min(RETURNED_EDGES);
        self
    }

    /// Marks the input as belonging to a transaction, even while its buffer holds no entries.
    /// A plan with the transaction-overlay step validates only against inputs carrying an overlay.
    pub fn attach_txn_overlay(&mut self) {
        self.overlay_mut();
    }

    fn overlay_mut(&mut self) -> &mut RecallTxnOverlay {
        self.overlay.get_or_insert_with(RecallTxnOverlay::default)
    }

    fn reserve_overlay_entries(&mut self, count: usize) -> RecallResult<()> {
        let overlay = self.overlay_mut();
        let next = overlay
            .entries
            .checked_add(count)
            .ok_or_else(overlay_refusal)?;
        if next > TXN_OVERLAY_ENTRIES {
            return Err(overlay_refusal());
        }
        overlay.entries = next;
        Ok(())
    }

    pub fn overlay_encode(
        &mut self,
        metadata: MemoryMetadata,
        text: String,
        vector: [f32; VECTOR_DIM],
        edges: Vec<(EdgeKind, MemoryId, f32)>,
        source_context: Option<SourceContext>,
    ) -> RecallResult<()> {
        let id = metadata.memory_id();
        let mut analyzed = lexical_terms(&text);
        for description in source_context
            .iter()
            .flat_map(SourceContext::described_attachments)
        {
            analyzed.extend(lexical_terms(description));
        }
        let length =
            u32::try_from(analyzed.len()).map_err(|_| ResidentSpaceRecordsError::SearchBudget {
                resource: "text byte",
                limit: TEXT_BYTES,
            })?;
        let mut terms = BTreeMap::new();
        for term in analyzed {
            *terms.entry(term).or_insert(0) += 1;
        }
        self.reserve_overlay_entries(1 + edges.len())?;
        let overlay = self.overlay_mut();
        for (kind, to, weight) in edges {
            overlay.link(PendingEdge {
                from: id,
                kind,
                to,
                weight,
            });
        }
        overlay.encodes.insert(
            id,
            PendingEncode {
                row: metadata.with_said_at(source_context.as_ref()),
                source_context,
                text,
                vector,
                terms,
                length,
            },
        );
        Ok(())
    }

    pub fn overlay_link(
        &mut self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
        weight: f32,
    ) -> RecallResult<()> {
        self.reserve_overlay_entries(1)?;
        self.overlay_mut().link(PendingEdge {
            from: source,
            kind,
            to: target,
            weight,
        });
        Ok(())
    }

    pub fn overlay_unlink(
        &mut self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> RecallResult<()> {
        self.reserve_overlay_entries(1)?;
        self.overlay_mut().unlink(source, kind, target);
        Ok(())
    }

    pub fn overlay_tombstone(&mut self, id: MemoryId) -> RecallResult<()> {
        self.reserve_overlay_entries(1)?;
        self.overlay_mut().tombstones.insert(id);
        Ok(())
    }

    /// The edges the transaction leaves out of `id` after its LINKs and UNLINKs apply in
    /// operation order: one per `(kind, peer)` with the last LINK's weight. A symmetric edge
    /// is out of both endpoints. Committed edges are not included.
    pub fn pending_edges_from(&self, id: MemoryId) -> Vec<(EdgeKind, MemoryId, f32)> {
        self.overlay
            .as_ref()
            .map_or_else(Vec::new, |overlay| overlay.merged_outgoing_edges(id))
    }
}

impl PendingEdge {
    /// Whether this is the edge `(from, kind, to)`; a symmetric kind matches either orientation.
    fn is(&self, from: MemoryId, kind: EdgeKind, to: MemoryId) -> bool {
        self.kind == kind
            && ((self.from == from && self.to == to)
                || (kind.is_symmetric() && self.from == to && self.to == from))
    }
}

/// The edge data commit stores for a client LINK.
fn linked_edge_data(weight: f32) -> EdgeData {
    EdgeData::new(weight, edge_origin::EXPLICIT, edge_derived_by::CLIENT, 0)
}

impl PendingEncode {
    pub const fn lexical_length(&self) -> u32 {
        self.length
    }

    pub fn lexical_terms(&self) -> impl Iterator<Item = (&str, u32)> {
        self.terms
            .iter()
            .map(|(term, &frequency)| (term.as_str(), frequency))
    }
}

impl RecallTxnOverlay {
    fn unlink_matches(&self, from: MemoryId, kind: EdgeKind, to: MemoryId) -> bool {
        self.unlinks.contains(&(from, kind, to))
            || (kind.is_symmetric() && self.unlinks.contains(&(to, kind, from)))
    }

    /// A LINK restores an edge an earlier UNLINK in the transaction removed.
    fn link(&mut self, edge: PendingEdge) {
        self.unlinks.remove(&(edge.from, edge.kind, edge.to));
        if edge.kind.is_symmetric() {
            self.unlinks.remove(&(edge.to, edge.kind, edge.from));
        }
        self.index_edge(edge);
    }

    /// An UNLINK removes every earlier pending LINK of the edge and hides the committed edge
    /// until a later LINK restores it.
    fn unlink(&mut self, from: MemoryId, kind: EdgeKind, to: MemoryId) {
        for endpoint in [from, to] {
            if let Some(edges) = self.edges_by_endpoint.get_mut(&endpoint) {
                edges.retain(|edge| !edge.is(from, kind, to));
            }
        }
        self.unlinks.insert((from, kind, to));
    }

    fn index_edge(&mut self, edge: PendingEdge) {
        self.edges_by_endpoint
            .entry(edge.from)
            .or_default()
            .push(edge);
        if edge.to != edge.from {
            self.edges_by_endpoint
                .entry(edge.to)
                .or_default()
                .push(edge);
        }
    }

    /// Pending links and inline encode edges that have `id` at either end.
    fn edges_at(&self, id: MemoryId) -> &[PendingEdge] {
        self.edges_by_endpoint.get(&id).map_or(&[], Vec::as_slice)
    }

    /// Pending edges out of `id` as `(kind, peer, weight)` in operation order: every edge from
    /// `id`, and every symmetric edge into `id` read from its far end. A self-edge appears once.
    fn outgoing_edges(&self, id: MemoryId) -> impl Iterator<Item = (EdgeKind, MemoryId, f32)> + '_ {
        self.edges_at(id).iter().filter_map(move |edge| {
            if edge.from == id {
                Some((edge.kind, edge.to, edge.weight))
            } else if edge.kind.is_symmetric() {
                Some((edge.kind, edge.from, edge.weight))
            } else {
                None
            }
        })
    }

    /// One pending edge out of `id` per `(kind, peer)`, carrying the last LINK's weight, in the
    /// order each key was first linked.
    fn merged_outgoing_edges(&self, id: MemoryId) -> Vec<(EdgeKind, MemoryId, f32)> {
        let mut merged: Vec<(EdgeKind, MemoryId, f32)> = Vec::new();
        let mut slots: HashMap<(EdgeKind, MemoryId), usize> = HashMap::new();
        for (kind, peer, weight) in self.outgoing_edges(id) {
            match slots.entry((kind, peer)) {
                std::collections::hash_map::Entry::Occupied(slot) => {
                    merged[*slot.get()].2 = weight;
                }
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(merged.len());
                    merged.push((kind, peer, weight));
                }
            }
        }
        merged
    }

    /// Lays the pending edges out of `id` over its committed rows as commit stores them. A
    /// pending LINK of a committed `(kind, peer)` replaces that row's data and adds no row. Any
    /// other pending edge becomes a new row when `admit` accepts its peer. Edges to a peer the
    /// transaction forgot are skipped. Returns the number of rows added.
    fn apply_pending_edges(
        &self,
        id: MemoryId,
        rows: &mut Vec<(EdgeKind, MemoryId, EdgeData)>,
        mut admit: impl FnMut(MemoryId) -> RecallResult<bool>,
    ) -> RecallResult<u64> {
        let pending = self.merged_outgoing_edges(id);
        if pending.is_empty() {
            return Ok(0);
        }
        let committed: HashMap<(EdgeKind, MemoryId), usize> = rows
            .iter()
            .enumerate()
            .map(|(index, (kind, peer, _))| ((*kind, *peer), index))
            .collect();
        let mut added = 0_u64;
        for (kind, peer, weight) in pending {
            if self.is_tombstoned(peer) {
                continue;
            }
            if let Some(index) = committed.get(&(kind, peer)) {
                rows[*index].2 = linked_edge_data(weight);
            } else if admit(peer)? {
                rows.push((kind, peer, linked_edge_data(weight)));
                added += 1;
            }
        }
        Ok(added)
    }

    pub fn is_tombstoned(&self, id: MemoryId) -> bool {
        self.tombstones.contains(&id)
    }

    fn drop_tombstoned(&self, lane: &mut Vec<RankedItem>) {
        lane.retain(|item| match item.id {
            RankedItemId::Memory(id) => !self.is_tombstoned(id),
            _ => true,
        });
    }

    fn pending_speaker(&self, id: MemoryId) -> Option<String> {
        self.encodes
            .get(&id)
            .and_then(|pending| pending.source_context.as_ref()?.creator())
            .map(|speaker| speaker.name().to_owned())
    }

    fn pending(&self, id: MemoryId) -> Option<(&MemoryMetadata, &str)> {
        self.encodes
            .get(&id)
            .map(|pending| (&pending.row, pending.text.as_str()))
    }

    pub fn has_required_mutations(&self) -> bool {
        self.entries != 0
    }

    pub fn forgotten_memories(&self) -> &HashSet<MemoryId> {
        &self.tombstones
    }

    pub fn indexed_encodes(&self) -> impl Iterator<Item = &PendingEncode> {
        self.encodes.iter().filter_map(|(id, pending)| {
            (pending.row.is_active() && !self.is_tombstoned(*id)).then_some(pending)
        })
    }

    pub fn lexical_candidates<E: From<ResidentSpaceRecordsError>>(
        &self,
        mut checkpoint: impl FnMut() -> Result<(), E>,
        (scorer, terms, speakers): (&Bm25Scorer, &HashMap<&str, f64>, Option<&SpeakerCue>),
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        ceiling: u64,
        out: &mut Vec<RankedItem>,
        mut work: Option<&mut LexicalCounters>,
    ) -> Result<(), E> {
        let keep = usize::try_from(ceiling).unwrap_or(usize::MAX);
        let mut dropped = 0_u64;
        for (id, pending) in &self.encodes {
            let row = &pending.row;
            checkpoint()?;
            let dead = !row.is_active() || self.is_tombstoned(*id);
            if let Some(work) = work.as_deref_mut() {
                work.visit_pending(dead);
            }
            if dead || row.text_size == 0 {
                continue;
            }
            if u64::from(row.text_size) > TEXT_BYTES {
                return Err(ResidentSpaceRecordsError::SearchBudget {
                    resource: "text byte",
                    limit: TEXT_BYTES,
                }
                .into());
            }
            let accepted = match work.as_deref_mut() {
                Some(work) => work.accepts_pending(|| accepts(row)),
                None => accepts(row),
            };
            if !accepted {
                continue;
            }
            let length_norm = scorer.length_norm(pending.length);
            let mut score = 0.0;
            for (term, frequency) in pending.lexical_terms() {
                checkpoint()?;
                if let Some(&idf) = terms.get(term) {
                    score += scorer.term_score(idf, frequency, length_norm);
                }
            }
            if score == 0.0
                && pending
                    .source_context
                    .as_ref()
                    .and_then(SourceContext::creator)
                    .is_some_and(|speaker| speakers.is_some_and(|cue| cue.names(speaker.name())))
            {
                score = 1.0;
            }
            if let Some(work) = work.as_deref_mut() {
                work.score_pending();
            }
            if score > 0.0 {
                out.push(ranked(*id, score as f32));
                // Compacting at twice the budget bounds the lane's memory and
                // amortizes the selection.
                if out.len() >= keep.saturating_mul(2).max(1) {
                    dropped = dropped.saturating_add(keep_best(out, keep));
                }
            }
        }
        dropped = dropped.saturating_add(keep_best(out, keep));
        if let Some(work) = work {
            work.drop_candidates(dropped);
        }
        Ok(())
    }

    fn vector_candidates(
        &self,
        context: &ExecutionContext<'_>,
        lane: &SemanticLane<'_>,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        out: &mut Vec<RankedItem>,
        mut work: Option<&mut LaneWork>,
    ) -> RecallResult<()> {
        let (model, query_vector) = lane.vector;
        let threshold = lane.threshold;
        let ceiling = lane.budget.candidates();
        for (id, pending) in &self.encodes {
            let (row, vector) = (&pending.row, &pending.vector);
            context.check()?;
            if let Some(work) = work.as_deref_mut() {
                work.rows_visited = work.rows_visited.saturating_add(1);
            }
            if self.is_tombstoned(*id) || !row.is_active() || row.embedding_model_fp != model {
                continue;
            }
            let accepted = match work.as_deref_mut() {
                Some(work) => work.predicate.evaluate(|| accepts(row)),
                None => accepts(row),
            };
            if !accepted {
                continue;
            }
            let score = crate::vsa::cosine(query_vector, vector);
            let retained = score.is_finite() && score > 0.0 && score >= threshold;
            if let Some(work) = work.as_deref_mut() {
                work.rows_scored = work.rows_scored.saturating_add(1);
                work.confidence_rejections = work
                    .confidence_rejections
                    .saturating_add(u64::from(!retained));
            }
            if retained {
                out.push(ranked(*id, score.min(1.0)));
            }
        }
        keep_best(out, usize::try_from(ceiling).unwrap_or(usize::MAX));
        Ok(())
    }

    /// A pending encode must carry an identifier the generation has never held.
    fn refuse_committed_ids(
        &self,
        context: &ExecutionContext<'_>,
        resident: &ResidentSpaceUse,
        table: &MemoryTable,
    ) -> RecallResult<()> {
        for id in self.encodes.keys() {
            context.check()?;
            if resident.read_memory_row_from(table, *id)?.is_some() {
                return Err(QueryExecutionError::InvalidRecallPlan);
            }
        }
        Ok(())
    }
}

fn overlay_refusal() -> QueryExecutionError {
    ResidentSpaceRecordsError::SearchBudget {
        resource: "txn overlay entry",
        limit: TXN_OVERLAY_ENTRIES as u64,
    }
    .into()
}

/// One returned memory. Its ranking's fused score is the RRF score times the
/// hit's [`RecallWeight::factor`]; a `Consolidated` hit ranks on its own score
/// alongside its sources.
pub struct ResidentMemoryHit {
    row_source: HitRowSource,
    created_at: Option<CreatedAt>,
    assertion: Option<PromotedAssertion>,
    speaker: Option<String>,
    attachments: Vec<Attachment>,
    matched_statements: Vec<MatchedStatement>,
    matched_question: Option<MatchedQuestion>,
    exchange: Vec<ExchangeMember>,
    statement_supported: bool,
    row: MemoryMetadata,
    text: String,
    ranking: FusedItem,
    edges: Option<MemoryEdgePage>,
    weight: RecallWeight,
    confidence: f32,
}

impl ResidentMemoryHit {
    fn publish_assertion(&mut self, occurrence: Option<PromotedAssertion>) {
        self.assertion = occurrence.or(self.assertion);
        let id = self.row.memory_id();
        if let Some(anchor) = self
            .exchange
            .iter_mut()
            .find(|member| member.matched() && member.memory_id() == id)
        {
            anchor.assertion = self.assertion;
        }
    }

    /// How strongly the hit answers the cue, in `[0, 1]`; see [`Relevance`].
    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    pub fn take_created_at(&mut self) -> Option<CreatedAt> {
        self.created_at.take()
    }

    pub const fn ingested_at(&self) -> u64 {
        self.row.ingested_at
    }

    pub const fn assertion(&self) -> Option<PromotedAssertion> {
        self.assertion
    }
    /// What the recall read about this hit beyond its fused rank.
    pub fn weight(&self) -> RecallWeight {
        self.weight
    }

    pub fn take_speaker(&mut self) -> Option<String> {
        self.speaker.take()
    }

    /// Takes what the memory's attachments are described as.
    pub fn take_attachments(&mut self) -> Vec<Attachment> {
        std::mem::take(&mut self.attachments)
    }

    pub fn take_exchange(&mut self) -> Vec<ExchangeMember> {
        std::mem::take(&mut self.exchange)
    }

    pub fn take_matched_statements(&mut self) -> Vec<MatchedStatement> {
        std::mem::take(&mut self.matched_statements)
    }

    /// Takes the stored answered question that brought this memory into the recall.
    pub fn take_matched_question(&mut self) -> Option<MatchedQuestion> {
        self.matched_question.take()
    }

    /// Takes the facts and their support flag, which stays true even when no fact renders
    /// or the shared text allowance runs out.
    pub fn take_statement_support(&mut self) -> (Vec<MatchedStatement>, bool) {
        (
            self.take_matched_statements(),
            std::mem::take(&mut self.statement_supported),
        )
    }

    pub fn into_parts(self) -> (MemoryMetadata, String, FusedItem, Option<MemoryEdgePage>) {
        (self.row, self.text, self.ranking, self.edges)
    }
}

/// What a recall reads about one hit beyond its fused rank, at the recall's
/// read time. Nothing here is stored: salience decays and the withdrawn share
/// follows the claims as they stand when the recall runs, or as they stood at
/// its as-of record instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecallWeight {
    salience_now: f32,
    usage: SpaceMemoryUsage,
    /// The share of the claims the memory evidences that an operation
    /// withdrew, in `[0, 1]`; 0 for a memory evidencing no claim or more
    /// claims than a recall reads.
    withdrawn: f32,
    /// Whether a claim the memory evidences stood contested.
    contested: bool,
}

impl RecallWeight {
    /// The memory's salience at the read time; see
    /// [`brain_metadata::space_usage::salience_now`].
    pub fn salience_now(&self) -> f32 {
        self.salience_now
    }

    /// The prior the memory's reported use earns; see
    /// [`brain_metadata::space_usage::usage_prior`].
    pub fn prior(&self) -> f32 {
        usage_prior(&self.usage)
    }

    /// The memory's usage row; the empty row when nothing was counted.
    pub fn usage(&self) -> SpaceMemoryUsage {
        self.usage
    }

    /// Whether the memory evidences at least one claim and every claim it
    /// evidences was withdrawn by an operation: superseded, retracted or
    /// voided. A contested claim keeps its evidence current.
    pub fn is_stale(&self) -> bool {
        self.withdrawn >= 1.0
    }

    /// The share of the memory's claims withdrawn by an operation, in `[0, 1]`.
    pub fn withdrawn_share(&self) -> f32 {
        self.withdrawn
    }

    /// Whether a claim the recall read of the memory stood contested: its
    /// cell disputes its value and no claim there is current.
    pub fn is_contested(&self) -> bool {
        self.contested
    }

    /// The largest [`factor`](Self::factor) any weight reaches: full
    /// salience, the highest usage prior, current evidence.
    pub const MAX_FACTOR: f64 = 1.5;

    /// The multiplier on the hit's RRF score:
    /// `(0.5 + 0.5·salience_now) · prior · (1 − 0.5·withdrawn)`, with
    /// `salience_now` and the withdrawn share read within `[0, 1]`: a memory
    /// whose every claim was withdrawn is halved, and one whose claims were
    /// partly superseded by later memories loses that share of the half.
    /// Never above [`Self::MAX_FACTOR`].
    pub fn factor(&self) -> f64 {
        let salience = 0.5 + 0.5 * f64::from(self.salience_now.clamp(0.0, 1.0));
        let current = 1.0 - 0.5 * f64::from(self.withdrawn.clamp(0.0, 1.0));
        salience * f64::from(self.prior()) * current
    }
}

#[derive(Default)]
struct StatementTracePairs {
    promotions: Vec<StatementEvidencePair>,
    support: Vec<StatementEvidencePair>,
}

impl StatementTracePairs {
    fn scorer_promotions(
        read: RecallRead<'_>,
        scorer: &str,
        promotions: &[StatementEvidencePair],
    ) -> RecallResult<Vec<RecallTraceScorerPromotion>> {
        if promotions.is_empty() {
            return Ok(Vec::new());
        }
        let txn = read.snapshot.txn;
        let rows = txn
            .open_statement_rows()
            .map_err(ResidentSpaceRecordsError::from)?;
        let mut families: BTreeMap<&str, Vec<u128>> = BTreeMap::new();
        let mut seen = HashSet::new();
        for (statement, memory) in promotions.iter().copied() {
            read.context.check()?;
            if !seen.insert(memory) {
                continue;
            }
            let row = rows
                .get(statement.to_bytes())
                .map_err(ResidentSpaceRecordsError::from)?
                .ok_or_else(|| {
                    ResidentSpaceRecordsError::SearchIndex("promoted statement missing".into())
                })?
                .value();
            let family = if row.subject_kind == subject_kind_byte::MEMORY {
                let predicate = predicate_get(txn, PredicateId::from(row.predicate_id))
                    .map_err(|error| ResidentSpaceRecordsError::SearchIndex(error.to_string()))?
                    .ok_or_else(|| {
                        ResidentSpaceRecordsError::SearchIndex("statement predicate missing".into())
                    })?;
                match (predicate.namespace.as_str(), predicate.name.as_str()) {
                    ("brain", QUESTION_PREDICATE) => "question",
                    ("brain", RELATION_DOCUMENT_PREDICATE) => "relationship",
                    _ => "claim",
                }
            } else {
                "claim"
            };
            families.entry(family).or_default().push(memory.raw());
            if seen.len() == TRACE_SAMPLE {
                break;
            }
        }
        Ok(families
            .into_iter()
            .map(|(family, memory_ids)| RecallTraceScorerPromotion {
                scorer: format!("{family}:{scorer}"),
                memory_ids,
            })
            .collect())
    }

    fn project(self, hits: &[ResidentMemoryHit]) -> Vec<RecallTraceStatementSource> {
        if self.promotions.is_empty() && self.support.is_empty() {
            return Vec::new();
        }
        let returned: HashMap<_, _> = hits
            .iter()
            .enumerate()
            .map(|(rank, hit)| {
                (
                    hit.row.memory_id(),
                    (
                        u32::try_from(rank).unwrap_or(u32::MAX),
                        hit.ranking.fused_score as f32,
                    ),
                )
            })
            .collect();
        let mut seen = HashSet::new();
        self.promotions
            .into_iter()
            .chain(self.support)
            .filter_map(|(statement, memory)| {
                let &(fused_rank, fused_score) = returned.get(&memory)?;
                seen.insert((statement, memory))
                    .then_some(RecallTraceStatementSource {
                        memory_id: memory.raw(),
                        statement_id: statement.to_bytes(),
                        fused_rank,
                        fused_score,
                    })
            })
            .take(TRACE_SAMPLE)
            .collect()
    }
}

/// Reads hits' weights inside one recall snapshot, each table opened once.
struct RecallWeigher<'a> {
    usage: SpaceUsageReader,
    scoped: Option<&'a ScopedRead<'a>>,
    deadline: Option<Instant>,
    read_at_unix_nanos: u64,
    salience_floor: f32,
    #[cfg(test)]
    usage_lookups: std::cell::Cell<usize>,
    #[cfg(test)]
    evidence_accesses: std::cell::Cell<usize>,
}

/// A memory's statement vectors: the statements its evidence index lists, in
/// statement id order, that the resident statement set holds for the cue's
/// model; and its contrast questions the resident answered-question set holds.
struct EvidenceStatementVectors<'w> {
    weigher: &'w RecallWeigher<'w>,
    vectors: &'w ResidentStatementVectors,
    questions: &'w ResidentHypeVectors,
    model: [u8; 16],
}

impl StatementVectorReads for EvidenceStatementVectors<'_> {
    type Error = QueryExecutionError;

    fn statement_vectors(
        &self,
        memory: MemoryId,
        limit: usize,
    ) -> RecallResult<Vec<QuantizedVector>> {
        let ids = self
            .weigher
            .claims_for(memory, limit, false)?
            .into_iter()
            .map(|claim| claim.row().statement_id())
            .collect::<Vec<_>>();
        Ok(self.vectors.vectors(self.model, &ids))
    }

    fn contrast_vectors(&self, memory: MemoryId) -> Vec<QuantizedVector> {
        self.questions.contrast_vectors(self.model, memory)
    }
}

impl<'a> RecallWeigher<'a> {
    fn open(
        txn: &redb::ReadTransaction,
        scope: RowScope,
        inputs: &ExactRecallInputs<'_>,
    ) -> RecallResult<Self> {
        Ok(Self {
            usage: SpaceUsageReader::open(txn, scope).map_err(usage_fault)?,
            scoped: None,
            deadline: None,
            read_at_unix_nanos: inputs.read_at_unix_nanos,
            salience_floor: inputs.salience_floor,
            #[cfg(test)]
            usage_lookups: std::cell::Cell::new(0),
            #[cfg(test)]
            evidence_accesses: std::cell::Cell::new(0),
        })
    }

    /// `row`'s weight before its evidence is read, or `None` when its
    /// salience at the read time is below the floor. A memory still pending
    /// in the transaction has no usage row.
    fn weigh(&self, row: &MemoryMetadata, pending: bool) -> RecallResult<Option<RecallWeight>> {
        let id = row.memory_id();
        let kind = row.kind().map_err(|error| {
            ResidentSpaceRecordsError::SearchIndex(format!("memory {id:?}: {error}"))
        })?;
        weigh_at_salience_floor(row.salience_initial, self.salience_floor, || {
            let usage = if pending {
                SpaceMemoryUsage::default()
            } else {
                #[cfg(test)]
                self.usage_lookups.set(self.usage_lookups.get() + 1);
                self.usage.usage(id).map_err(usage_fault)?
            };
            let salience_now = salience_now(
                row.salience_initial,
                kind,
                row.ingested_at,
                &usage,
                self.read_at_unix_nanos,
            );
            if salience_now < self.salience_floor {
                return Ok(None);
            }
            Ok(Some(RecallWeight {
                salience_now,
                usage,
                withdrawn: 0.0,
                contested: false,
            }))
        })
    }

    /// `weight` with its withdrawn share read from the claims committed
    /// `memory` evidences: over the claims of `matched` it evidences when
    /// there is one, so a memory is judged on the facts the recall matched in
    /// it; over all its claims otherwise.
    fn with_evidence(
        &self,
        mut weight: RecallWeight,
        memory: MemoryId,
        matched: &[StatementId],
    ) -> RecallResult<RecallWeight> {
        #[cfg(test)]
        self.evidence_accesses.set(self.evidence_accesses.get() + 1);
        (weight.withdrawn, weight.contested) = match self.matched_withdrawn(memory, matched)? {
            Some(read) => read,
            None => self.evidence_withdrawn(memory)?,
        };
        Ok(weight)
    }

    fn with_claims(mut self, scoped: Option<&'a ScopedRead<'a>>, deadline: Instant) -> Self {
        self.scoped = scoped;
        self.deadline = Some(deadline);
        self
    }

    fn claim_for(
        &self,
        key: IndexKey,
        id: StatementId,
        inspect: bool,
    ) -> RecallResult<Option<VisibleClaim>> {
        let Some(read) = self.scoped else {
            return Ok(None);
        };
        let mut budget = CursorBudget::new(0, usize::MAX, self.deadline);
        let item = if inspect {
            read.claim_state(key, id, None, &mut budget)
        } else {
            read.claim(key, id, None, &mut budget)
        }
        .map_err(ResidentSpaceRecordsError::from)?;
        Ok(match item {
            CursorItem::Claim(claim) => Some(claim),
            _ => None,
        })
    }

    fn claims_for(
        &self,
        memory: MemoryId,
        limit: usize,
        inspect: bool,
    ) -> RecallResult<Vec<VisibleClaim>> {
        use brain_metadata::query_access::Candidate;
        let Some(read) = self.scoped else {
            return Ok(Vec::new());
        };
        let key = IndexKey::Source(memory);
        let mut budget = CursorBudget::new(limit, usize::MAX, self.deadline);
        let entries = read
            .claim_candidates(key)
            .map_err(ResidentSpaceRecordsError::from)?;
        let mut claims = Vec::new();
        for entry in entries.take(limit) {
            let Candidate::Claim(id, version) = entry.map_err(ResidentSpaceRecordsError::from)?
            else {
                continue;
            };
            let item = if inspect {
                read.claim_state(key, id, version, &mut budget)
            } else {
                read.claim(key, id, version, &mut budget)
            }
            .map_err(ResidentSpaceRecordsError::from)?;
            if let CursorItem::Claim(claim) = item {
                claims.push(claim);
            }
        }
        Ok(claims)
    }

    fn matched_withdrawn(
        &self,
        memory: MemoryId,
        matched: &[StatementId],
    ) -> RecallResult<Option<(f32, bool)>> {
        let mut claims = Vec::new();
        for &id in matched.iter().take(STALE_EVIDENCE_CLAIMS) {
            if let Some(claim) = self.claim_for(IndexKey::Source(memory), id, true)? {
                claims.push(claim);
            }
        }
        Ok(Self::withdrawn(&claims))
    }

    fn withdrawn(claims: &[VisibleClaim]) -> Option<(f32, bool)> {
        let withdrawn = claims
            .iter()
            .filter(|claim| brain_metadata::statement::withdrawn_by_operation(claim.row().currency))
            .count();
        let contested = claims
            .iter()
            .any(|claim| claim.row().currency == currency_byte::CONTESTED);
        (!claims.is_empty()).then(|| (withdrawn as f32 / claims.len() as f32, contested))
    }

    fn cell_claim(&self, statement: &[u8; 16]) -> RecallResult<Option<succession::CellClaim>> {
        let id = StatementId::from_bytes(*statement);
        Ok(self
            .claim_for(IndexKey::Claim(id), id, true)?
            .as_ref()
            .and_then(|claim| self.cell_state(claim)))
    }

    fn cell_state(&self, claim: &VisibleClaim) -> Option<succession::CellClaim> {
        let row = claim.row();
        claim.subject().as_entity()?;
        let validity = row.validity_interval();
        let standing = if row.polarity == brain_metadata::statement::resolve::polarity_byte::DENIED
        {
            succession::Standing::Denied
        } else if row.is_current() && validity.starts_after(self.read_at_unix_nanos) {
            succession::Standing::Planned
        } else if row.is_current() && !validity.has_ended_by(self.read_at_unix_nanos) {
            succession::Standing::Current
        } else {
            succession::Standing::Retired
        };
        Some(succession::CellClaim::new(
            succession::Cell::new(row.subject_entity_bytes, row.predicate_id),
            standing,
        ))
    }

    fn cell_claims(&self, memory: MemoryId) -> RecallResult<Vec<succession::CellClaim>> {
        Ok(self
            .claims_for(memory, STALE_EVIDENCE_CLAIMS, true)?
            .iter()
            .filter_map(|claim| self.cell_state(claim))
            .collect())
    }

    fn displaced_evidence(&self, statement: &[u8; 16]) -> RecallResult<Vec<MemoryId>> {
        let mut memories = Vec::new();
        let mut at = StatementId::from_bytes(*statement);
        let Some(mut claim) = self.claim_for(IndexKey::Claim(at), at, true)? else {
            return Ok(memories);
        };
        for _ in 0..succession::HISTORY_CLAIMS {
            let Some(earlier) = claim.row().supersedes_bytes else {
                break;
            };
            at = StatementId::from_bytes(earlier);
            let Some(predecessor) = self.claim_for(IndexKey::Claim(at), at, true)? else {
                break;
            };
            memories.extend(
                predecessor
                    .evidence()
                    .sample()
                    .iter()
                    .copied()
                    .take(succession::HISTORY_EVIDENCE),
            );
            claim = predecessor;
        }
        Ok(memories)
    }

    fn evidence_withdrawn(&self, memory: MemoryId) -> RecallResult<(f32, bool)> {
        let claims = self.claims_for(memory, STALE_EVIDENCE_CLAIMS + 1, true)?;
        let (share, contested) = Self::withdrawn(&claims).unwrap_or_default();
        Ok((
            if claims.len() > STALE_EVIDENCE_CLAIMS {
                0.0
            } else {
                share
            },
            contested,
        ))
    }
}

fn usage_fault(error: SpaceUsageError) -> QueryExecutionError {
    match error {
        SpaceUsageError::Table(error) => ResidentSpaceRecordsError::from(error),
        SpaceUsageError::Storage(error) => ResidentSpaceRecordsError::from(error),
        other => ResidentSpaceRecordsError::SearchIndex(format!("space usage: {other}")),
    }
    .into()
}

pub struct ExactRecallOutput {
    hits: Vec<ResidentMemoryHit>,
    claim: Option<ClaimOutcome>,
    metrics: Option<ExactRecallMetrics>,
    relevance: Relevance,
    premise: Option<PremiseCheck>,
    evidence: RecallEvidence,
    walk: Option<RecalledWalk>,
    vector: Option<VectorLaneOutcome>,
    planning: Option<RecallPlanning>,
    binding: Option<SlotBinding>,
    required_evidence_complete: Option<bool>,
    members: Vec<crate::executor::MemberListing>,
    checked_answer: Option<CheckedAnswer>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SlotBinding {
    elapsed: Duration,
    stop: Option<SlotStop>,
}

/// A recall plan and the index state it must use during execution.
pub struct PlannedSpaceRecall {
    planned: PlannedRecall,
    planning: RecallPlanning,
    vector_access: Option<VectorAccess>,
    memory: Option<PlannedMemoryAccess>,
}

impl PlannedSpaceRecall {
    pub fn vector_access(&self) -> Option<VectorAccess> {
        self.vector_access
    }

    /// The instant from which the planned vector lane's share is measured.
    pub fn vector_share_start(&self) -> Option<Instant> {
        self.memory.as_ref().map(|memory| memory.planned_at)
    }
}

/// Candidate hints from probing the planned IVF depth on the recall snapshot.
pub struct PreparedVectorLane {
    lists: NonZeroUsize,
    candidates: ProbeCandidates,
    similarities: ExactSimilarities,
    outcome: ProbeOutcome,
}

impl PreparedVectorLane {
    pub fn new(access: VectorAccess, done: Done) -> RecallResult<Self> {
        let VectorPath::Ivf { lists } = access.path() else {
            return Err(QueryExecutionError::InvalidRecallPlan);
        };
        let (candidates, similarities, outcome) = done.into_scored_parts();
        if outcome.planned_lists() != lists.get() {
            return Err(QueryExecutionError::InvalidRecallPlan);
        }
        Ok(Self {
            lists,
            candidates,
            similarities,
            outcome,
        })
    }

    /// The exact similarity the probe computed for `memory` from the row it opened on the
    /// recall snapshot; `None` when the probe returned estimates or did not rerank it.
    fn exact_similarity(&self, memory: MemoryId) -> Option<f32> {
        match self.candidates {
            ProbeCandidates::Exact(_) => self.similarities.get(memory),
            ProbeCandidates::EstimatedNeedsSnapshotCheck(_) => None,
        }
    }

    pub fn outcome(&self) -> &ProbeOutcome {
        &self.outcome
    }

    fn candidates(&self) -> &[(MemoryId, f32)] {
        match &self.candidates {
            ProbeCandidates::Exact(rows) | ProbeCandidates::EstimatedNeedsSnapshotCheck(rows) => {
                rows
            }
        }
    }
}

/// How long a planned recall took to plan: the in-memory space statistics read
/// and the total through lowering. Planning finishes before the recall's snapshot opens.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecallPlanning {
    statistics: Duration,
    total: Duration,
}

impl RecallPlanning {
    #[must_use]
    pub const fn statistics(&self) -> Duration {
        self.statistics
    }

    #[must_use]
    pub const fn total(&self) -> Duration {
        self.total
    }
}

/// What the memory-vector lane carried out: the planned path, the rows it read, the rows
/// whose vector it scored, how long it took, and whether it read everything its path
/// covers. An incomplete lane stopped at the end of its share of the deadline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorLaneOutcome {
    path: VectorPath,
    regime: VectorRegime,
    rows_visited: u64,
    rows_scored: u64,
    elapsed: Duration,
    complete: bool,
    /// Frames the lane decoded to open the rows it scored, and the time decoding them took.
    frame_decodes: u64,
    frame_decode_time: Duration,
}

impl VectorLaneOutcome {
    /// The path carried out; always the path the plan chose.
    #[must_use]
    pub const fn path(&self) -> VectorPath {
        self.path
    }

    /// Snapshot visits: scanned rows, match-id lookups including misses, or rows
    /// found when re-reading index candidates.
    #[must_use]
    pub const fn rows_visited(&self) -> u64 {
        self.rows_visited
    }

    /// Rows whose vector was opened and scored exactly.
    #[must_use]
    pub const fn rows_scored(&self) -> u64 {
        self.rows_scored
    }

    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }

    /// `false` when the lane stopped at the end of its share before reading all its path
    /// covers.
    #[must_use]
    pub const fn complete(&self) -> bool {
        self.complete
    }
}

impl ExactRecallOutput {
    pub fn required_evidence_complete(&self) -> Option<bool> {
        self.required_evidence_complete
    }

    pub fn take_checked_answer(&mut self) -> Option<CheckedAnswer> {
        self.checked_answer.take()
    }

    fn empty() -> Self {
        Self {
            hits: Vec::new(),
            claim: None,
            metrics: None,
            relevance: Relevance::Unjudged,
            premise: None,
            evidence: RecallEvidence::default(),
            walk: None,
            vector: None,
            planning: None,
            binding: None,
            required_evidence_complete: None,
            members: Vec::new(),
            checked_answer: None,
        }
    }

    /// What the memory-vector lane carried out; `None` when the plan ran no vector lane or
    /// the recall read nothing.
    pub fn vector_outcome(&self) -> Option<VectorLaneOutcome> {
        self.vector
    }

    /// How long the recall took to plan; `None` for a recall executed from a plan made
    /// elsewhere.
    pub fn planning(&self) -> Option<RecallPlanning> {
        self.planning
    }

    /// How long the bind stage took; `None` when the plan bound no slots.
    pub fn binding(&self) -> Option<Duration> {
        self.binding.map(|binding| binding.elapsed)
    }

    /// Why the bind stage stopped before binding every stage: its share or the deadline ended
    /// (`SlotStop::Deadline`) or the inventory allowance ran out; `None` when it completed or did not run.
    pub fn binding_stop(&self) -> Option<SlotStop> {
        self.binding.and_then(|binding| binding.stop)
    }

    /// What the hits' matched statements and the planned sets state; empty
    /// for a recall read without a pinned recall read.
    pub fn take_evidence(&mut self) -> RecallEvidence {
        std::mem::take(&mut self.evidence)
    }

    /// Whether the entities a passage recall's cue names hold the facts that
    /// answer it; `None` when the recall did not judge it.
    pub fn premise(&self) -> Option<&PremiseCheck> {
        self.premise.as_ref()
    }

    /// Whether a passage recall found anything that answers its cue. A
    /// `NoMatch` recall returns no hits.
    pub fn relevance(&self) -> Relevance {
        self.relevance
    }

    pub fn into_parts(self) -> (Vec<ResidentMemoryHit>, Option<ExactRecallMetrics>) {
        (self.hits, self.metrics)
    }

    /// The declared cell as the pinned generation holds it; present exactly when the plan carried a claim lane.
    pub fn claim(&self) -> Option<&ClaimOutcome> {
        self.claim.as_ref()
    }

    /// Moves the claim answer out; call before `into_parts`.
    pub fn take_claim(&mut self) -> Option<ClaimOutcome> {
        self.claim.take()
    }
}

/// One declared cell read from the pinned generation. Claims whose evidence memories are all forgotten
/// or inactive in that generation are absent, and a cell left with no claim reads as an explicit empty cell.
#[derive(Debug)]
pub struct ClaimOutcome {
    qname: String,
    predicate: Option<PredicateId>,
    reading: CellReading,
    dropped_forgotten: u64,
}

impl ClaimOutcome {
    fn empty(subject: EntityId, qname: &str) -> Self {
        Self {
            qname: qname.to_owned(),
            predicate: None,
            reading: CellReading::absent(DeclaredCell::new(subject, PredicateId::default())),
            dropped_forgotten: 0,
        }
    }

    /// The declared predicate as `namespace:name`.
    pub fn qname(&self) -> &str {
        &self.qname
    }

    /// The generation-local predicate id, or `None` when the generation never interned the predicate.
    pub fn predicate(&self) -> Option<PredicateId> {
        self.predicate
    }

    /// The cell's rows and citations; every cited memory is active in the pinned generation.
    pub fn reading(&self) -> &CellReading {
        &self.reading
    }

    pub fn claims(&self) -> &[CellClaim] {
        &self.reading.claims
    }

    /// Claims removed because none of their evidence memories is active.
    pub fn dropped_forgotten(&self) -> u64 {
        self.dropped_forgotten
    }

    pub fn into_reading(self) -> CellReading {
        self.reading
    }
}

#[derive(Clone, Copy)]
enum ObservedOperator {
    LexicalAccess,
    LexicalFilter,
    StatementAccess,
    SemanticAccess,
    SemanticFilter,
    GraphExpand,
    SingleLaneRrf,
    Fuse,
    TxnOverlay,
    Limit,
    Hydrate,
    ClaimLookup,
}

impl ObservedOperator {
    const ALL: [Self; 12] = [
        Self::LexicalAccess,
        Self::LexicalFilter,
        Self::StatementAccess,
        Self::SemanticAccess,
        Self::SemanticFilter,
        Self::GraphExpand,
        Self::SingleLaneRrf,
        Self::Fuse,
        Self::TxnOverlay,
        Self::Limit,
        Self::Hydrate,
        Self::ClaimLookup,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::LexicalAccess => "lexical-access",
            Self::LexicalFilter => "lexical-filter",
            Self::StatementAccess => "statement-access",
            Self::SemanticAccess => "semantic-access",
            Self::SemanticFilter => "semantic-filter",
            Self::GraphExpand => "graph-expand",
            Self::SingleLaneRrf => "single-lane-rrf",
            Self::Fuse => "fuse",
            Self::TxnOverlay => "txn-overlay",
            Self::Limit => "limit",
            Self::Hydrate => "hydrate",
            Self::ClaimLookup => "claim-lookup",
        }
    }

    /// The graph lane applies the row predicate while it expands, so a filter
    /// over any lane other than lexical or semantic is observed as its access.
    fn filter(self) -> Self {
        match self {
            Self::LexicalAccess => Self::LexicalFilter,
            Self::SemanticAccess => Self::SemanticFilter,
            access => access,
        }
    }
}

fn access_operator(plan: &PhysicalPlan) -> ObservedOperator {
    let PhysicalPlan::Access(node) = plan else {
        return ObservedOperator::SemanticAccess;
    };
    match node.strategy() {
        AccessStrategy::GenerationPostings => ObservedOperator::LexicalAccess,
        AccessStrategy::StatementPostings => ObservedOperator::StatementAccess,
        AccessStrategy::Vector(_) => ObservedOperator::SemanticAccess,
        AccessStrategy::Graph => ObservedOperator::GraphExpand,
        AccessStrategy::Claim => ObservedOperator::ClaimLookup,
    }
}

fn observation(
    rows: u64,
    candidates: u64,
    bytes: u64,
    fanout: u64,
    elapsed: Duration,
) -> OperatorMetrics {
    let counts = OperatorBudget::new(rows, candidates, bytes, fanout);
    OperatorMetrics::new(counts, counts, elapsed).expect("observation fits its own counts")
}

/// One memory of a recall's admitted set as its question-level judgements
/// read it: its row, the text a page hit of it carries, and the answered
/// question that matched it.
struct AdmittedMemory {
    row: MemoryMetadata,
    text: String,
    question: Option<MatchedQuestion>,
}

#[derive(Default)]
pub struct ExactRecallMetrics {
    elapsed: Duration,
    observations: [Option<(Estimate, Option<OperatorMetrics>)>; ObservedOperator::ALL.len()],
    lexical: Option<RecallLaneMetrics>,
    lexical_source: Option<&'static str>,
    statements: Vec<(&'static str, RecallLaneMetrics)>,
    statement_sources: Vec<RecallTraceStatementSource>,
    semantic: Option<RecallLaneMetrics>,
    graph: Option<RecallLaneMetrics>,
    claim: Option<RecallLaneMetrics>,
    fusion: Option<OperatorMetrics>,
    limit: Option<OperatorMetrics>,
    hydration: Option<OperatorMetrics>,
    fusion_details: Vec<FusedItem>,
    dropped_by_limit: Vec<RankedItemId>,
    weighing: WeighingAccount,
    graph_only: Vec<RankedItemId>,
    occurrence: brain_protocol::ops::memory::RecallTraceOccurrence,
    diagnostics: RecallTraceDiagnostics,
    membership: Option<membership::MembershipAccount>,
    shape: Option<shape::ShapeAccount>,
}

impl ExactRecallMetrics {
    /// What the recall's shape decided, bounded and capped; `None` when it
    /// ranked no candidates.
    pub fn shape(&self) -> Option<&shape::ShapeAccount> {
        self.shape.as_ref()
    }

    /// What the recall's membership read and decided; `None` when it ran no
    /// membership.
    pub fn membership(&self) -> Option<&membership::MembershipAccount> {
        self.membership.as_ref()
    }

    pub fn occurrence(&self) -> &brain_protocol::ops::memory::RecallTraceOccurrence {
        &self.occurrence
    }

    pub fn diagnostics(&self) -> &RecallTraceDiagnostics {
        &self.diagnostics
    }

    /// Maximum statement source pairs recorded in a recall trace.
    pub const STATEMENT_TRACE_LIMIT: usize = TRACE_SAMPLE;

    /// Returns bounded, deduplicated promotion and support pairs for returned memories.
    pub fn statement_sources(&self) -> &[RecallTraceStatementSource] {
        &self.statement_sources
    }

    fn register(&mut self, plan: &PhysicalPlan) {
        let slot = match plan {
            PhysicalPlan::Access(_) => access_operator(plan),
            PhysicalPlan::Unary(node) => {
                self.register(node.input());
                match node.operator() {
                    UnaryOperator::Filter(_) => access_operator(node.input()).filter(),
                    UnaryOperator::SingleLaneRrf { .. } => ObservedOperator::SingleLaneRrf,
                    UnaryOperator::TxnOverlay => ObservedOperator::TxnOverlay,
                    UnaryOperator::Limit(_) => ObservedOperator::Limit,
                    UnaryOperator::Hydrate { .. } => ObservedOperator::Hydrate,
                }
            }
            PhysicalPlan::Fuse(node) => {
                for input in node.inputs() {
                    self.register(input);
                }
                ObservedOperator::Fuse
            }
            PhysicalPlan::Rows(_) => return,
        };
        self.observations[slot as usize] = Some((plan.estimate(), None));
    }

    fn record(&mut self, slot: ObservedOperator, measurement: OperatorMetrics) {
        if let Some((_, observed)) = &mut self.observations[slot as usize] {
            *observed = Some(measurement);
        }
    }

    fn record_lane(
        &mut self,
        access: ObservedOperator,
        filter: ObservedOperator,
        work: &LaneWork,
        candidates: u64,
        elapsed: Duration,
    ) {
        let mut access_elapsed = elapsed;
        if self.observations[filter as usize].is_some() {
            let predicate = &work.predicate;
            let evaluated = predicate.evaluations();
            self.record(
                filter,
                observation(predicate.accepted(), evaluated, 0, 0, predicate.elapsed()),
            );
            access_elapsed = elapsed.saturating_sub(predicate.elapsed());
        }
        self.record(
            access,
            observation(work.access_rows(), candidates, 0, 0, access_elapsed),
        );
    }

    pub fn observations(
        &self,
    ) -> impl Iterator<Item = (&'static str, Estimate, Option<OperatorMetrics>)> + '_ {
        ObservedOperator::ALL.into_iter().filter_map(|slot| {
            self.observations[slot as usize]
                .map(|(estimate, measured)| (slot.name(), estimate, measured))
        })
    }

    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }
    pub fn lexical_source(&self) -> Option<&'static str> {
        self.lexical_source
    }
    pub fn lexical(&self) -> Option<&RecallLaneMetrics> {
        self.lexical.as_ref()
    }
    pub fn semantic(&self) -> Option<&RecallLaneMetrics> {
        self.semantic.as_ref()
    }
    /// Claim lane: rows read from the cell index against the cell row limit; dead rows are dropped claims.
    pub fn claim(&self) -> Option<&RecallLaneMetrics> {
        self.claim.as_ref()
    }
    pub fn graph_only(&self) -> &[RankedItemId] {
        &self.graph_only
    }
    pub fn fusion(&self) -> Option<OperatorMetrics> {
        self.fusion
    }
    pub fn limit(&self) -> Option<OperatorMetrics> {
        self.limit
    }
    pub fn hydration(&self) -> Option<OperatorMetrics> {
        self.hydration
    }
    pub fn lanes(&self) -> impl Iterator<Item = (Retriever, &RecallLaneMetrics)> {
        [
            (Retriever::Semantic, self.semantic.as_ref()),
            (Retriever::Lexical, self.lexical.as_ref()),
        ]
        .into_iter()
        .filter_map(|(retriever, metrics)| metrics.map(|metrics| (retriever, metrics)))
        .chain(
            self.statement_lanes()
                .map(|(_, metrics)| (Retriever::Statement, metrics)),
        )
        .chain(self.graph.iter().map(|metrics| (Retriever::Graph, metrics)))
    }
    pub fn statement_lanes(&self) -> impl Iterator<Item = (&'static str, &RecallLaneMetrics)> {
        self.statements.iter().map(|(tag, metrics)| (*tag, metrics))
    }
    pub fn fusion_details(&self) -> &[FusedItem] {
        &self.fusion_details
    }
    pub fn dropped_by_limit(&self) -> &[RankedItemId] {
        &self.dropped_by_limit
    }
    /// What weighing kept and removed between fusion and the page limit.
    pub fn weighing(&self) -> &WeighingAccount {
        &self.weighing
    }
}

/// The candidates fusion produced and those weighing removed before the page
/// limit: under the salience floor, then summaries every source of which ranks
/// ahead. Each removal list holds at most `TRACE_SAMPLE` ids; the counts are
/// exact.
#[derive(Default)]
pub struct WeighingAccount {
    fused: u64,
    under_salience: u64,
    trailing_summaries: u64,
    dropped_by_salience: Vec<RankedItemId>,
    dropped_by_summary: Vec<RankedItemId>,
}

impl WeighingAccount {
    /// `fused` candidates, of which `under_salience` fell under the salience
    /// floor and `trailing_summaries` were withheld behind their sources.
    pub fn new(fused: u64, under_salience: &[MemoryId], trailing_summaries: &[MemoryId]) -> Self {
        let sample = |ids: &[MemoryId]| {
            ids.iter()
                .take(TRACE_SAMPLE)
                .map(|&id| RankedItemId::Memory(id))
                .collect()
        };
        Self {
            fused,
            under_salience: under_salience.len() as u64,
            trailing_summaries: trailing_summaries.len() as u64,
            dropped_by_salience: sample(under_salience),
            dropped_by_summary: sample(trailing_summaries),
        }
    }

    fn of(fused: u64, drops: &WeighingDrops) -> Self {
        Self::new(fused, drops.under_salience(), drops.trailing_summaries())
    }

    /// Every candidate fusion produced.
    pub fn fused(&self) -> u64 {
        self.fused
    }

    /// Candidates left after the salience floor.
    pub fn after_salience(&self) -> u64 {
        self.fused.saturating_sub(self.under_salience)
    }

    /// Candidates left after trailing summaries are withheld.
    pub fn after_summary(&self) -> u64 {
        self.after_salience()
            .saturating_sub(self.trailing_summaries)
    }

    pub fn dropped_by_salience(&self) -> &[RankedItemId] {
        &self.dropped_by_salience
    }

    pub fn dropped_by_summary(&self) -> &[RankedItemId] {
        &self.dropped_by_summary
    }
}

pub struct RecallLaneMetrics {
    operator: OperatorMetrics,
    limit: OperatorBudget,
    candidates: Vec<RankedItem>,
    work: LaneWork,
    statement_exhaustion: Option<StatementExhaustion>,
}

impl RecallLaneMetrics {
    /// Returns the allowance that stopped statement work while preserving partial results.
    pub fn statement_exhaustion(&self) -> Option<StatementExhaustion> {
        self.statement_exhaustion
    }

    pub fn operator(&self) -> OperatorMetrics {
        self.operator
    }
    pub fn limit(&self) -> OperatorBudget {
        self.limit
    }
    pub fn candidates(&self) -> &[RankedItem] {
        &self.candidates
    }
    pub fn rows_visited(&self) -> u64 {
        self.work.rows_visited
    }
    pub fn posting_entries(&self) -> u64 {
        self.work.posting_entries
    }
    pub fn dead_rows(&self) -> u64 {
        self.work.dead_rows
    }
    pub fn frame_opens(&self) -> u64 {
        self.work.frame_opens
    }
    pub fn rows_scored(&self) -> u64 {
        self.work.rows_scored
    }
    /// Segment descriptors opened or reopened by this lane.
    pub fn segment_opens(&self) -> u64 {
        self.work.segment_opens
    }
    /// Frames authenticated and decoded by this lane.
    pub fn frame_decodes(&self) -> u64 {
        self.work.frame_decodes
    }
    /// Vector reads this lane served from an already decoded frame.
    pub fn cache_hits(&self) -> u64 {
        self.work.cache_hits
    }
    pub fn predicate_evaluations(&self) -> u64 {
        self.work.predicate.evaluations()
    }
    pub fn predicate_rejections(&self) -> u64 {
        self.work.predicate.rejections()
    }
    pub fn confidence_rejections(&self) -> u64 {
        self.work.confidence_rejections
    }
}

#[derive(Default)]
struct LaneWork {
    rows_visited: u64,
    posting_entries: u64,
    dead_rows: u64,
    frame_opens: u64,
    rows_scored: u64,
    segment_opens: u64,
    frame_decodes: u64,
    cache_hits: u64,
    predicate: PredicateWork,
    confidence_rejections: u64,
}

impl LaneWork {
    fn access_rows(&self) -> u64 {
        self.rows_visited.saturating_add(self.posting_entries)
    }

    fn observe_vector_row_state(&mut self, active: bool) {
        self.dead_rows = self.dead_rows.saturating_add(u64::from(!active));
    }

    fn score_vector_row(&mut self, retained: bool) {
        self.frame_opens = self.frame_opens.saturating_add(1);
        self.rows_scored = self.rows_scored.saturating_add(1);
        self.confidence_rejections = self
            .confidence_rejections
            .saturating_add(u64::from(!retained));
    }

    fn record_vector_reads(&mut self, rows_visited: u64, reads: FrameReadWork) {
        self.rows_visited = rows_visited;
        self.segment_opens = self.segment_opens.saturating_add(reads.segment_opens());
        self.frame_decodes = self.frame_decodes.saturating_add(reads.frame_decodes());
        self.cache_hits = self.cache_hits.saturating_add(reads.cache_hits());
    }

    fn finish(
        self,
        limit: OperatorBudget,
        candidates: &[RankedItem],
        elapsed: Duration,
    ) -> RecallLaneMetrics {
        RecallLaneMetrics {
            operator: observation(self.access_rows(), candidates.len() as u64, 0, 0, elapsed),
            limit,
            candidates: candidates.iter().take(TRACE_SAMPLE).cloned().collect(),
            work: self,
            statement_exhaustion: None,
        }
    }
}

struct SemanticLane<'a> {
    /// The access path the plan chose for the lane.
    access: VectorAccess,
    rows: VectorRows<'a, MatchFacet>,
    /// When the plan's share starts; the lane's own start when the plan was made elsewhere.
    share_from: Option<Instant>,
    budget: OperatorBudget,
    vector: QueryVector<'a>,
    /// A candidate is retained only when its cosine score reaches this value.
    threshold: f32,
}

struct RecallPipeline<'a, 'inputs> {
    statements: Vec<AdmittedStatementLane<'a, 'inputs>>,
    work: Option<&'a RankedRecallWork>,
    lexical: Option<OperatorBudget>,
    semantic: Option<SemanticLane<'a>>,
    fusion: OperatorBudget,
    rrf_k: u32,
    limit: NonZeroUsize,
    include_edges: bool,
    graph_budget: Option<OperatorBudget>,
    hydration: OperatorBudget,
    /// The caller's cap on edges returned across all hits; hydration applies the lower of it and the plan's.
    returned_edges: u64,
}

/// One read phase of a recall: the deadline-checked context, the pinned snapshot, and its memory table.
#[derive(Clone, Copy)]
pub struct RecallRead<'a> {
    context: &'a ExecutionContext<'a>,
    snapshot: &'a RecordsPhaseSnapshot<'a>,
    table: &'a MemoryTable,
    memories: &'a MemoryRead<'a>,
    admitted: Option<&'a ResidentRecallRead<'a>>,
    overlay: Option<&'a RecallTxnOverlay>,
    restorable_tombstones: bool,
}

impl RecallRead<'_> {
    fn ranked_memory(
        &self,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        if self
            .overlay
            .is_some_and(|overlay| overlay.is_tombstoned(id))
        {
            return Ok(None);
        }
        Ok(self
            .memories
            .source(id, self.restorable_tombstones)?
            .filter(|row| {
                self.admitted
                    .is_none_or(|read| read.admits_candidate(row, false))
            }))
    }

    fn pending(&self, row: &MemoryMetadata) -> Result<bool, ResidentSpaceRecordsError> {
        Ok(!self
            .overlay
            .is_some_and(|overlay| overlay.is_tombstoned(row.memory_id()))
            && self.memories.pending(row)?
            && self
                .admitted
                .is_none_or(|read| read.admits_candidate(row, true)))
    }

    fn recheck_committed(
        &self,
        id: MemoryId,
        current: &MemoryMetadata,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        if self
            .overlay
            .is_some_and(|overlay| overlay.is_tombstoned(id))
        {
            return Ok(None);
        }
        Ok(self
            .memories
            .recheck(id, current, self.restorable_tombstones)?
            .filter(|row| {
                self.admitted
                    .is_none_or(|read| read.admits_candidate(row, false))
            }))
    }
}

impl RecordsPhaseSnapshot<'_> {
    fn project_hit_rows(
        &self,
        hits: &[ResidentMemoryHit],
        project: &HitRowProjector<'_>,
        check: impl Fn() -> Result<(), crate::executor::QueryInterrupted>,
    ) -> RecallResult<()> {
        for hit in hits {
            check()?;
            project(self.txn, &hit.row, hit.speaker.as_deref(), hit.row_source)?;
        }
        Ok(())
    }
}

/// The payload key for the current row's subject. Rows sharing a subject reuse the key fetched
/// for the first of them; a change of subject fetches the next.
pub struct RecallKeys<'f, K, F> {
    fetch: &'f mut F,
    last: Option<(Option<SubjectId>, K)>,
}

impl<'f, K, F> RecallKeys<'f, K, F>
where
    K: SubjectDataKeys,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    fn new(fetch: &'f mut F) -> Self {
        Self { fetch, last: None }
    }

    fn for_subject(
        &mut self,
        context: &ExecutionContext<'_>,
        subject: Option<SubjectId>,
    ) -> RecallResult<&K> {
        context.check()?;
        if self
            .last
            .as_ref()
            .is_none_or(|(previous, _)| *previous != subject)
        {
            let key = (self.fetch)(subject).map_err(ResidentSpaceRecordsError::from)?;
            context.check()?;
            self.last = Some((subject, key));
        }
        Ok(&self
            .last
            .as_ref()
            .expect("payload key acquired for the current subject")
            .1)
    }

    /// The row's source context, opened with `text` when it is the row's
    /// whole text and read from the snapshot otherwise. `None` when the row
    /// declares none.
    fn source_context(
        &mut self,
        read: RecallRead<'_>,
        row: &MemoryMetadata,
        text: Option<&str>,
    ) -> RecallResult<Option<SourceContext>> {
        if row.sealed_source_context().is_empty() {
            return Ok(None);
        }
        let keys = self.for_subject(read.context, row.subject())?;
        let source = match text.filter(|text| text.len() == row.text_size as usize) {
            Some(text) => row.open_source_context(Some(keys), text),
            None => read_source_context(read.snapshot.txn, row, Some(keys)),
        };
        Ok(source.map_err(ResidentSpaceRecordsError::from)?)
    }
}

impl<'a, 'inputs> RecallPipeline<'a, 'inputs> {
    fn validate(
        plan: &PhysicalPlan,
        inputs: &'a ExactRecallInputs<'inputs>,
        envelope: QueryBudget,
        (work, admitted): (
            Option<&'a RankedRecallWork>,
            Option<&ResidentRecallRead<'_>>,
        ),
    ) -> RecallResult<Self> {
        let invalid = QueryExecutionError::InvalidRecallPlan;
        let PhysicalPlan::Unary(hydrate) = plan else {
            return Err(invalid);
        };
        let UnaryOperator::Hydrate { include_edges } = hydrate.operator() else {
            return Err(invalid);
        };
        let PhysicalPlan::Unary(limit_node) = hydrate.input() else {
            return Err(invalid);
        };
        let UnaryOperator::Limit(limit) = limit_node.operator() else {
            return Err(invalid);
        };
        let ranked = limit_node.input();
        let (ranked, has_overlay) = match ranked {
            PhysicalPlan::Unary(node) if node.operator() == UnaryOperator::TxnOverlay => {
                (node.input(), true)
            }
            ranked => (ranked, false),
        };
        if has_overlay != inputs.overlay.is_some() {
            return Err(invalid);
        }
        if inputs
            .overlay
            .as_ref()
            .is_some_and(|overlay| overlay.entries > TXN_OVERLAY_ENTRIES)
        {
            return Err(overlay_refusal());
        }
        let (lanes, rrf_k) = match ranked {
            PhysicalPlan::Fuse(node) => {
                (node.inputs().iter().collect::<Vec<_>>(), node.rrf_k().get())
            }
            PhysicalPlan::Unary(node) => {
                let UnaryOperator::SingleLaneRrf { rrf_k } = node.operator() else {
                    return Err(invalid);
                };
                if ranked.budget().candidates() < node.input().budget().candidates() {
                    return Err(invalid);
                }
                (vec![node.input()], rrf_k.get())
            }
            PhysicalPlan::Access(_) | PhysicalPlan::Rows(_) => return Err(invalid),
        };
        let fusion = ranked.budget();

        let mut lexical = None;
        let mut statement_budget = None;
        let mut semantic = None;
        let mut graph_budget = None;
        for lane in lanes {
            let leaf = match lane {
                PhysicalPlan::Unary(filter)
                    if filter.operator()
                        == UnaryOperator::Filter(RowPredicateSummary::Filtered)
                        && lane.budget() == filter.input().budget() =>
                {
                    filter.input()
                }
                lane => lane,
            };
            let PhysicalPlan::Access(access) = leaf else {
                return Err(invalid);
            };
            let budget = leaf.budget();
            match access.strategy() {
                AccessStrategy::GenerationPostings if lexical.is_none() => {
                    if budget.rows() != u64::MAX {
                        return Err(invalid);
                    }
                    envelope.admit(&[OperatorBudget::new(
                        0,
                        budget.candidates(),
                        budget.bytes(),
                        budget.fanout(),
                    )])?;
                    enforce_ceiling(budget.candidates(), LEXICAL_CANDIDATES)?;
                    lexical = Some(budget);
                }
                AccessStrategy::Vector(access) if semantic.is_none() => {
                    let rows = match VectorRows::validate(
                        access,
                        inputs.vector_match_facet,
                        inputs.memory_pin.as_ref(),
                    )? {
                        Some(rows) => rows,
                        None => VectorRows::Prepared(
                            inputs
                                .prepared_vector
                                .as_ref()
                                .ok_or(QueryExecutionError::InvalidRecallPlan)?,
                        ),
                    };
                    envelope.admit(&[budget])?;
                    enforce_ceiling(budget.candidates(), VECTOR_CANDIDATES)?;
                    semantic = Some(SemanticLane {
                        access,
                        rows,
                        share_from: inputs.vector_share_from,
                        budget,
                        vector: inputs
                            .vector
                            .ok_or(QueryExecutionError::InvalidRecallPlan)?,
                        threshold: inputs.threshold,
                    });
                }
                AccessStrategy::StatementPostings if statement_budget.is_none() => {
                    envelope.admit(&[budget])?;
                    enforce_ceiling(budget.candidates(), STATEMENT_CANDIDATES)?;
                    enforce_ceiling(budget.candidates(), budget.rows())?;
                    statement_budget = Some(budget);
                }
                AccessStrategy::Graph if graph_budget.is_none() => {
                    envelope.admit(&[budget])?;
                    enforce_ceiling(budget.rows(), GRAPH_EDGE_ENTRIES as u64)?;
                    enforce_ceiling(budget.candidates(), GRAPH_EDGE_ENTRIES as u64)?;
                    if budget.fanout() == 0 {
                        return Err(invalid);
                    }
                    enforce_ceiling(budget.fanout(), GRAPH_FANOUT as u64)?;
                    graph_budget = Some(budget);
                }
                _ => return Err(invalid),
            }
        }
        let statements = if let Some(budget) = statement_budget {
            let candidates = budget.candidates().min(inputs.statement_candidates.get());
            let kinds = work.map_or_else(
                || StatementKindBudgets::new(candidates),
                RankedRecallWork::statements,
            );
            enforce_ceiling(kinds.total().candidates(), candidates)?;
            let unbound = RecallSlots::unbound(RowPredicateSummary::Unfiltered);
            let probe = StatementLaneProbe::new(
                work.map_or(&unbound, RankedRecallWork::slots),
                admitted.map(|read| (read.transaction(), read.scope())),
            );
            inputs.statements.admit(kinds, &probe)?
        } else {
            Vec::new()
        };
        if lexical.is_some() && inputs.cue.is_empty() {
            return Err(invalid);
        }
        if graph_budget.is_some()
            && lexical.is_none()
            && semantic.is_none()
            && statements.is_empty()
        {
            return Err(invalid);
        }

        let limit_budget = hydrate.input().budget();
        let hydration = plan.budget();
        for budget in [limit_budget, hydration, fusion] {
            envelope.admit(&[budget])?;
        }
        enforce_ceiling(limit.get() as u64, limit_budget.candidates())?;
        Ok(Self {
            lexical,
            statements,
            work,
            semantic,
            fusion,
            rrf_k,
            limit,
            include_edges,
            graph_budget,
            hydration,
            returned_edges: inputs.limits.returned_edges,
        })
    }
}

/// The claim lane of a plan: one declared cell, read by lookup within the claim row limit.
struct ClaimReadPlan<'a> {
    rows: &'a crate::query::RowPlan,
    subject: EntityId,
    qname: String,
    namespace: String,
    name: String,
    budget: OperatorBudget,
}

impl<'a> ClaimReadPlan<'a> {
    fn validate(lane: &'a ClaimLane, envelope: QueryBudget) -> RecallResult<Self> {
        let invalid = QueryExecutionError::InvalidRecallPlan;
        let PhysicalPlan::Access(access) = lane.leaf() else {
            return Err(invalid);
        };
        let budget = lane.leaf().budget();
        if access.strategy() != AccessStrategy::Claim || budget.rows() != CLAIM_ROWS as u64 {
            return Err(invalid);
        }
        envelope.admit(&[budget])?;
        let cell = lane.cell();
        let (namespace, name) = cell
            .predicate()
            .split_once(':')
            .ok_or(QueryExecutionError::InvalidRecallPlan)?;
        Ok(Self {
            rows: lane.rows(),
            subject: EntityId::from(*cell.subject()),
            qname: cell.predicate().to_owned(),
            namespace: namespace.to_owned(),
            name: name.to_owned(),
            budget,
        })
    }
}

/// Predicate ids are interned per generation file. A generation without the predicate, or without
/// a predicate table, holds no claim in the cell.
fn claim_predicate(
    txn: &redb::ReadTransaction,
    lane: &ClaimReadPlan<'_>,
    scope: RowScope,
) -> RecallResult<Option<PredicateId>> {
    match predicate_lookup_by_qname(
        txn,
        DeclScope::space(&lane.namespace, scope.space_id_bytes),
        &lane.name,
    ) {
        Ok(found) => Ok(found.map(|predicate| predicate.id)),
        Err(PredicateOpError::Table(redb::TableError::TableDoesNotExist(_))) => Ok(None),
        Err(PredicateOpError::Table(error)) => Err(ResidentSpaceRecordsError::from(error).into()),
        Err(PredicateOpError::Storage(error)) => Err(ResidentSpaceRecordsError::from(error).into()),
        Err(_) => Err(QueryExecutionError::InvalidRecallPlan),
    }
}

/// Keeps each claim with only the cites `is_live` accepts; a claim left with none is dropped.
#[cfg(test)]
fn retain_live_cites(
    claims: Vec<CellClaim>,
    mut is_live: impl FnMut(MemoryId) -> RecallResult<bool>,
) -> RecallResult<Vec<CellClaim>> {
    let mut kept = Vec::with_capacity(claims.len());
    for mut claim in claims {
        let mut live = Vec::with_capacity(claim.cites.len());
        for id in claim.cites.drain(..) {
            if is_live(id)? {
                live.push(id);
            }
        }
        if !live.is_empty() {
            claim.cites = live;
            kept.push(claim);
        }
    }
    Ok(kept)
}

/// The bounds one graph walk runs under: the lower of the plan's and the caller's edge-entry
/// limit, and the plan's per-seed fanout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GraphWalkLimits {
    edge_entries: usize,
    fanout: usize,
}

impl GraphWalkLimits {
    fn new(budget: OperatorBudget, limits: RecallLimits) -> Self {
        let bound = |value: u64| usize::try_from(value).unwrap_or(usize::MAX);
        Self {
            edge_entries: limits.graph_edge_entries.min(bound(budget.rows())),
            fanout: bound(budget.fanout()),
        }
    }
}

fn enforce_ceiling(count: u64, ceiling: u64) -> Result<(), QueryBudgetError> {
    if count > ceiling {
        return Err(QueryBudgetError::CeilingExceeded);
    }
    Ok(())
}

fn exact_recall_budget() -> QueryBudget {
    EXACT_RECALL_BUDGET
}

/// Binds the plan's slots as the recall's first execution stage. A plan that binds nothing
/// gets unbound slots and charges no binding. Otherwise binding runs against the admitted
/// read's inventory until the end of its share of the time left, measured from the shard's
/// binding, the planned memory-vector lane and the space's rest costs, or until the request
/// deadline when binding is unmeasured; its time is recorded into the shard's binding cost.
fn bind_slots(
    ranked: &RankedRecallPlan,
    bound: &BoundQuery,
    admitted: Option<&ResidentRecallRead<'_>>,
    access: Option<&MemoryAccess<'_>>,
    lane: Option<Duration>,
    deadline: &QueryDeadline,
    inputs: &ExactRecallInputs<'_>,
) -> RecallResult<(RankedRecallWork, Option<SlotBinding>)> {
    let bind_rows = |slots: RecallSlots, until| {
        let projection = inputs
            .checked_projection
            .unwrap_or(CheckedProjection::Value);
        ranked
            .bind(slots)
            .bind_checked_rows(
                bound,
                inputs.said_at_window,
                inputs.record_as_of,
                inputs.graph_enabled,
                ranked.binding().candidates(),
                until,
                projection,
            )
            .map_err(|_| QueryExecutionError::InvalidRecallPlan)
    };
    let Some(request) = ranked.binding().request() else {
        return Ok((
            bind_rows(
                RecallSlots::unbound(bound.row_predicate()),
                deadline.expires_at(),
            )?,
            None,
        ));
    };
    let read = admitted.ok_or(QueryExecutionError::InvalidRecallPlan)?;
    let started = Instant::now();
    let expires = deadline.expires_at();
    let share = access.and_then(|access| access.costs.bind_share(access.vectors, lane));
    let until = share.map_or(expires, |share| {
        started
            .checked_add(share.of(expires.saturating_duration_since(started)))
            .map_or(expires, |until| until.min(expires))
    });
    let slots = read
        .with_inventory(|inventory| {
            let inventory = RecallInventory::new(inventory, read.transaction());
            RecallSlotInput::from_request(request, &inventory).resolve_until(bound, until)
        })
        .map_err(|error| {
            QueryExecutionError::from(ResidentSpaceRecordsError::SearchIndex(error.to_string()))
        })?;
    let stop = match slots.status() {
        RecallSlotStatus::Partial { stop, .. } => Some(stop),
        _ => None,
    };
    let work = bind_rows(slots, until)?;
    let elapsed = started.elapsed();
    if let Some(access) = access {
        access.costs.record_bind(elapsed);
    }
    Ok((work, Some(SlotBinding { elapsed, stop })))
}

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

impl ResidentSpaceRead {
    /// Plans from the space's published planning statistics before the snapshot opens,
    /// then binds and executes on one snapshot and authorized overlay. A recall on a
    /// space with an absent term summary marks it wanted for the shard's build job.
    /// The lexical leaf plans from the row bound until the summary is ready.
    pub fn plan_and_execute_recall<K, E>(
        &self,
        deadline: QueryDeadline,
        inputs: ExactRecallInputs<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        capture_trace: bool,
        (plan, map_error): (
            impl FnOnce(SpaceStats) -> Result<PlannedRecall, E>,
            impl Fn(QueryExecutionError) -> E,
        ),
    ) -> Result<ExactRecallOutput, E>
    where
        K: SubjectDataKeys,
    {
        let planned = self.plan_recall(&deadline, &inputs, (plan, &map_error))?;
        let snapshot = self
            .pin_snapshot()
            .map_err(QueryExecutionError::from)
            .map_err(&map_error)?;
        self.execute_planned_recall(
            &snapshot,
            planned,
            deadline,
            inputs,
            accepts,
            keys,
            capture_trace,
            None,
        )
        .map_err(map_error)
    }

    /// Plans from the published in-memory statistics and pins the vector index state.
    pub fn plan_recall<E>(
        &self,
        deadline: &QueryDeadline,
        inputs: &ExactRecallInputs<'_>,
        (plan, map_error): (
            impl FnOnce(SpaceStats) -> Result<PlannedRecall, E>,
            impl Fn(QueryExecutionError) -> E,
        ),
    ) -> Result<PlannedSpaceRecall, E> {
        deadline
            .check()
            .map_err(QueryExecutionError::from)
            .map_err(&map_error)?;
        if let Some(eligibility) = &inputs.eligibility {
            eligibility
                .check_generation(self.identity())
                .map_err(&map_error)?;
        }
        let planning_started = Instant::now();
        let memory = inputs
            .memory_access
            .as_ref()
            .map(|access| PlannedMemoryAccess {
                pin: access.vectors.memory_ann().pin(),
                planned_at: Instant::now(),
            });
        let vector_access =
            inputs
                .memory_access
                .as_ref()
                .zip(memory.as_ref())
                .map(|(access, memory)| {
                    let historical = inputs.record_as_of.is_some();
                    let stats = access.stats(memory, deadline, historical);
                    if let Some(facet) = inputs.vector_match_facet.filter(|_| !historical) {
                        let matches = self.predicate_matches(facet);
                        if matches.upper().is_some() {
                            return stats.with_admitted(AdmittedRows::Filtered {
                                matches,
                                tombstones: inputs.restorable_tombstones,
                            });
                        }
                    }
                    stats
                });
        let stats = self
            .planning_stats(inputs.cue)
            .map_err(QueryExecutionError::from)
            .map_err(&map_error)?;
        let stats = match vector_access {
            Some(access) => stats.with_vector_access(access),
            None => stats,
        };
        let statistics = planning_started.elapsed();
        let planned = plan(stats)?;
        let planning = RecallPlanning {
            statistics,
            total: planning_started.elapsed(),
        };
        let vector_access = planned.plan().pipeline().and_then(planned_vector_access);
        if let Some(access) = vector_access {
            VectorRows::validate(
                access,
                inputs.vector_match_facet,
                memory.as_ref().map(|memory| &memory.pin),
            )
            .map_err(&map_error)?;
        }
        deadline
            .check()
            .map_err(QueryExecutionError::from)
            .map_err(map_error)?;
        Ok(PlannedSpaceRecall {
            planned,
            planning,
            vector_access,
            memory,
        })
    }

    /// Bind and carry out the plan on the caller's snapshot of the admitted generation.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_planned_recall<K: SubjectDataKeys>(
        &self,
        snapshot: &PinnedRecordsSnapshot,
        planned: PlannedSpaceRecall,
        deadline: QueryDeadline,
        mut inputs: ExactRecallInputs<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        capture_trace: bool,
        prepared: Option<PreparedVectorLane>,
    ) -> RecallResult<ExactRecallOutput> {
        let resident = &self.resident;
        let scope = QueryScope::from_authorized(self.identity());
        let context = ExecutionContext::from_pinned(
            scope,
            resident,
            deadline.clone(),
            exact_recall_budget(),
            snapshot,
        )?;
        if let Some(eligibility) = &inputs.eligibility {
            eligibility.check_generation(self.identity())?;
        }
        let PlannedSpaceRecall {
            planned,
            planning,
            vector_access,
            memory,
        } = planned;
        if planned.plan().scope() != scope {
            return Err(QueryExecutionError::ScopeMismatch);
        }
        match (vector_access.map(|access| access.path()), prepared.as_ref()) {
            (Some(VectorPath::Ivf { lists }), Some(lane)) if lists == lane.lists => {}
            (Some(VectorPath::Ivf { .. }), _) | (_, Some(_)) => {
                return Err(QueryExecutionError::InvalidRecallPlan);
            }
            (_, None) => {}
        }
        inputs.prepared_vector = prepared;
        if let Some(memory) = memory {
            inputs.memory_pin = Some(memory.pin);
            inputs.vector_share_from = Some(memory.planned_at);
        }
        inputs.record_as_of = inputs.record_as_of.or_else(|| {
            planned
                .ranked_plan()?
                .binding()
                .request()?
                .time()
                .record_as_of_unix_nanos
        });
        let retrieval_end = inputs.retrieval_end.take();
        context.with_snapshot(|snapshot| {
            let check = inputs.candidate_check(snapshot.txn);
            let accepts = |row: &MemoryMetadata| accepts(row) && check.accepts(row);
            let admitted = resident.admitted_recall_read(snapshot, &inputs, &accepts, &deadline)?;
            let (work, binding) = match planned.ranked_plan() {
                Some(ranked) => {
                    let lane =
                        vector_access.map_or(Some(Duration::ZERO), |access| access.estimate());
                    let (work, binding) = bind_slots(
                        ranked,
                        planned.bound(),
                        admitted.as_ref(),
                        inputs.memory_access.as_ref(),
                        lane,
                        &deadline,
                        &inputs,
                    )?;
                    (Some(work), binding)
                }
                None => (None, None),
            };
            let mut keys = keys;
            let required = match (work.as_ref(), admitted.as_ref(), planned.plan().pipeline()) {
                (Some(work), Some(read), Some(plan))
                    if planned.plan().claim().is_none()
                        && matches!(work.rows().outcome(), BindingOutcome::Bound(_)) =>
                {
                    let pin = (&context, snapshot, read);
                    let source = (&check, &accepts, &mut keys);
                    Some(match inputs.checked_projection {
                        Some(projection) => RequiredPassages::read_checked(
                            resident,
                            pin,
                            work.rows(),
                            plan,
                            work.slots(),
                            &inputs,
                            source,
                            projection,
                        )?,
                        None => RequiredPassages::read(
                            resident,
                            pin,
                            work.rows(),
                            plan,
                            work.slots(),
                            &inputs,
                            source,
                        )?,
                    })
                }
                _ => {
                    if let Some(work) = &work {
                        passage::trace_discovery(work.rows().outcome(), inputs.trace_identity);
                    }
                    None
                }
            };
            let execute = Instant::now();
            let ranked_required = required.as_ref().filter(|proof| {
                inputs.checked_projection.is_none() || proof.complete || !proof.hits.is_empty()
            });
            let can_rank = ranked_required.is_none_or(|required| {
                required.residual.sources() > 0 && required.residual.bytes() > 0
            });
            let ranked = if can_rank {
                resident.execute_recall(
                    (&context, &deadline),
                    (planned.plan(), work.as_ref()),
                    (&inputs, admitted.as_ref(), retrieval_end, ranked_required),
                    &accepts,
                    keys,
                    capture_trace,
                )
            } else {
                if let Some(end) = retrieval_end {
                    *end = Some(Instant::now());
                }
                Ok(ExactRecallOutput::empty())
            };
            let mut output = match ranked {
                Ok(output) => output,
                Err(error) if ranked_required.is_some() => {
                    context.check()?;
                    tracing::debug!(error = %error, "optional recall context unavailable");
                    ExactRecallOutput::empty()
                }
                Err(error) => return Err(error),
            };
            if let Some(access) = &inputs.memory_access {
                access.record(output.vector, execute.elapsed());
            }
            if capture_trace && output.metrics.is_none() {
                let (build, request) = inputs.trace_identity.unwrap_or(("", ServerRequestId(0)));
                let mut trace = RecallTraceSink::for_execution(
                    capture_trace,
                    build,
                    request,
                    &context,
                    inputs.trace_overlay,
                    TraceLimits::default(),
                )?;
                if let (Some(trace), Some(work)) = (trace.as_mut(), work.as_ref()) {
                    record_slots(trace, work.slots());
                }
                output.metrics = Some(ExactRecallMetrics {
                    elapsed: execute.elapsed(),
                    diagnostics: RecallTraceDiagnostics {
                        multihop: trace.map(RecallTraceSink::finish),
                        ..Default::default()
                    },
                    ..Default::default()
                });
            }
            output.planning = Some(planning);
            output.binding = binding;
            if inputs.checked_projection.is_some() {
                output.checked_answer = Some(
                    work.as_ref()
                        .map_or(
                            Some(CheckedAnswer::Incomplete(CheckedAnswerIncomplete::Unbound)),
                            |work| CheckedAnswer::from_binding(work.rows().outcome()),
                        )
                        .unwrap_or(CheckedAnswer::Incomplete(
                            CheckedAnswerIncomplete::Unavailable,
                        )),
                );
            }
            if let Some(read) = admitted.as_ref() {
                let walk = output.walk.take();
                let members = std::mem::take(&mut output.members);
                let optional = output
                    .hits
                    .iter()
                    .map(|hit| (&hit.row, hit.matched_statements.as_slice()));
                if let Some(mut required) = required {
                    output.evidence = if required.complete {
                        required.evidence.with_optional(
                            read,
                            work.as_ref().map(|work| (work, context.scope())),
                            optional,
                            None,
                            members,
                        )
                    } else if inputs.checked_projection.is_some() && required.hits.is_empty() {
                        RecallEvidence::read(
                            read,
                            work.as_ref().map(|work| (work, context.scope())),
                            optional,
                            walk,
                            members,
                        )
                    } else {
                        required.evidence
                    };
                    output.premise = Some(required.premise);
                    output.required_evidence_complete = Some(required.complete);
                    output.checked_answer = required.checked_answer;
                    if !required.hits.is_empty() {
                        output.relevance = Relevance::Matched;
                        required.hits.append(&mut output.hits);
                        output.hits = required.hits;
                    }
                } else {
                    output.evidence = RecallEvidence::read(
                        read,
                        work.as_ref().map(|work| (work, context.scope())),
                        optional,
                        walk,
                        members,
                    );
                }
            }
            if let Some(project) = inputs.hit_row_projector {
                snapshot.project_hit_rows(&output.hits, project, || context.check())?;
            }
            context.check()?;
            check.check()?;
            Ok(output)
        })
    }
}

impl ResidentSpaceUse {
    fn admitted_recall_read<'a>(
        &self,
        snapshot: &'a RecordsPhaseSnapshot<'a>,
        inputs: &'a ExactRecallInputs<'_>,
        accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
        deadline: &'a QueryDeadline,
    ) -> RecallResult<Option<ResidentRecallRead<'a>>> {
        let Some(keys) = inputs.inventory_keys else {
            return Ok(None);
        };
        let policy = RecallReadPolicy::new(
            keys,
            inputs.admits_mention,
            accepts,
            deadline,
            inputs.read_at_unix_nanos,
        )
        .with_overlay(inputs.overlay.as_ref())
        .with_graph(inputs.graph_enabled)
        .with_record_as_of(inputs.record_as_of);
        Ok(Some(self.recall_read(snapshot, policy)?))
    }

    pub fn execute_exact_recall<K: SubjectDataKeys>(
        &self,
        plan: &ExactRecallPlan,
        deadline: QueryDeadline,
        mut inputs: ExactRecallInputs<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        capture_trace: bool,
    ) -> RecallResult<ExactRecallOutput> {
        let context =
            ExecutionContext::new(plan.scope(), self, deadline.clone(), exact_recall_budget())?;
        if let Some(eligibility) = &inputs.eligibility {
            eligibility.check_generation(context.scope().identity())?;
        }
        inputs.memory_pin = inputs
            .memory_access
            .as_ref()
            .map(|access| access.vectors.memory_ann().pin());
        let retrieval_end = inputs.retrieval_end.take();
        context.with_snapshot(|snapshot| {
            let check = inputs.candidate_check(snapshot.txn);
            let accepts = |row: &MemoryMetadata| accepts(row) && check.accepts(row);
            let admitted = self.admitted_recall_read(snapshot, &inputs, &accepts, &deadline)?;
            let execute = Instant::now();
            let output = self.execute_recall(
                (&context, &deadline),
                (plan, None),
                (&inputs, admitted.as_ref(), retrieval_end, None),
                &accepts,
                keys,
                capture_trace,
            )?;
            if let Some(access) = &inputs.memory_access {
                access.record(output.vector, execute.elapsed());
            }
            if let Some(project) = inputs.hit_row_projector {
                snapshot.project_hit_rows(&output.hits, project, || context.check())?;
            }
            check.check()?;
            Ok(output)
        })
    }

    fn execute_recall<K: SubjectDataKeys>(
        &self,
        (context, deadline): (&ExecutionContext<'_>, &QueryDeadline),
        (plan, work): (&ExactRecallPlan, Option<&RankedRecallWork>),
        (inputs, admitted, mut retrieval_end, required): (
            &ExactRecallInputs<'_>,
            Option<&ResidentRecallRead<'_>>,
            Option<&mut Option<Instant>>,
            Option<&RequiredPassages>,
        ),
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        mut keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        capture_trace: bool,
    ) -> RecallResult<ExactRecallOutput> {
        if plan.scope() != context.scope() {
            return Err(QueryExecutionError::ScopeMismatch);
        }
        let occurrence_deadline = deadline.expires_at();
        context.check()?;
        if !(0.0..=1.0).contains(&inputs.threshold) || !(0.0..=1.0).contains(&inputs.salience_floor)
        {
            return Err(QueryExecutionError::InvalidRecallPlan);
        }

        let claim_lane = plan
            .claim()
            .map(|lane| ClaimReadPlan::validate(lane, context.budget()))
            .transpose()?;
        let started = capture_trace.then(Instant::now);
        let mut metrics = capture_trace.then(ExactRecallMetrics::default);
        let (build, request) = inputs.trace_identity.unwrap_or(("", ServerRequestId(0)));
        let new_trace = || {
            RecallTraceSink::for_execution(
                capture_trace,
                build,
                request,
                context,
                inputs.trace_overlay,
                TraceLimits::default(),
            )
        };
        let mut trace = new_trace()?;
        let mut walk_outcome = None;
        let mut members = Vec::new();
        let mut hits = Vec::new();
        let mut relevance = Relevance::Unjudged;
        let mut premise = None;
        let mut vector_outcome = None;
        if let (Some(metrics), Some(claim)) = (&mut metrics, plan.claim()) {
            metrics.register(claim.leaf());
        }
        let claim = match &claim_lane {
            Some(lane) => Some(self.read_claim_lane(
                context,
                lane,
                (inputs, admitted),
                &mut keys,
                metrics.as_mut(),
            )?),
            None => None,
        };

        if let Some(plan) = plan.pipeline() {
            let pipeline =
                RecallPipeline::validate(plan, inputs, context.budget(), (work, admitted))?;
            let unbound = RecallSlots::unbound(RowPredicateSummary::Unfiltered);
            let slots = pipeline.work.map_or(&unbound, RankedRecallWork::slots);
            if let Some(trace) = trace.as_mut() {
                record_slots(trace, slots);
            }
            if let Some(metrics) = &mut metrics {
                metrics.register(plan);
            }
            let tokenize_start = pipeline.lexical.and(started).map(|_| Instant::now());
            let terms: HashSet<_> = if pipeline.lexical.is_some() {
                lexical_terms(inputs.cue).into_iter().collect()
            } else {
                HashSet::new()
            };
            let tokenize_elapsed = tokenize_start.map(|start| start.elapsed());

            let speakers = pipeline.lexical.map(|_| SpeakerCue::new(inputs.cue));
            if pipeline.semantic.is_some()
                || !terms.is_empty()
                || speakers.as_ref().is_some_and(|cue| !cue.is_empty())
                || !pipeline.statements.is_empty()
                || pipeline.graph_budget.is_some()
                || slots.has_structured_match()
            {
                let judged_premise;
                (hits, relevance, judged_premise) = context.with_snapshot(|snapshot| {
                    // The premise, judged while the snapshot can read predicates and,
                    // for a cue no memory answers, before the cutoff clears the hits.
                    let mut judged_premise = None;
                    let txn = snapshot.txn;
                    let table = txn
                        .open_table(MEMORIES_TABLE)
                        .map_err(ResidentSpaceRecordsError::from)?;
                    if let Some(overlay) = inputs.overlay.as_ref() {
                        overlay.refuse_committed_ids(context, self, &table)?;
                    }
                    let unkeyed;
                    let memories = if let Some(read) = admitted {
                        read.scoped().memories()
                    } else {
                        unkeyed = MemoryRead::open(txn, snapshot.scope(), inputs.record_as_of)
                            .map_err(ResidentSpaceRecordsError::from)?;
                        &unkeyed
                    };
                    let read = RecallRead {
                        context,
                        snapshot,
                        table: &table,
                        memories,
                        admitted,
                        overlay: inputs.overlay.as_ref(),
                        restorable_tombstones: inputs.restorable_tombstones
                            && inputs.eligibility.is_some(),
                    };
                    let owner = context.scope().identity();
                    let generation = LexicalGenerationIdentity::new(
                        *owner.namespace().as_bytes(),
                        *owner.space().0.as_bytes(),
                        *owner.generation().as_bytes(),
                    );
                    let weighted_cue = match generation {
                        Ok(generation)
                            if pipeline.lexical.is_some() || !pipeline.statements.is_empty() =>
                        {
                            let pending = inputs.overlay.as_ref();
                            let replacements = pending_replacements(self, &read, pending)?;
                            weigh_cue(
                                txn,
                                inputs.cue,
                                &mut keys,
                                (self.records.namespace, owner.space(), generation),
                                (
                                    inputs.memory_retriever,
                                    pending.map(|overlay| {
                                        LexicalOverlay::new(overlay, &replacements)
                                    }),
                                ),
                                || Ok(context.check()?),
                            )?
                        }
                        _ => WeightedCue::unweighed(inputs.cue),
                    };
                    if let (Some(metrics), Some(_)) = (&mut metrics, pipeline.lexical) {
                        metrics.diagnostics.lexical_terms = lexical_terms(inputs.cue)
                            .iter()
                            .filter(|term| weighted_cue.index_terms().contains(*term))
                            .take(TRACE_SAMPLE)
                            .map(|term| trace_text(term))
                            .collect();
                    }
                    let visible = |row: &MemoryMetadata| {
                        let pending = read.overlay.is_some_and(|overlay| {
                            overlay.encodes.contains_key(&row.memory_id())
                        });
                        if pending {
                            return read.pending(row).unwrap_or(false) && accepts(row);
                        }
                        read.recheck_committed(row.memory_id(), row)
                            .is_ok_and(|selected| selected.as_ref().is_some_and(accepts))
                    };
                    let mut lane_ordering = Duration::ZERO;
                    let mut overlay_elapsed = Duration::ZERO;
                    let mut lexical = Vec::new();
                    if let Some(budget) = pipeline.lexical {
                        let lexical_start = tokenize_elapsed.map(|_| Instant::now());
                        let mut counters = metrics.is_some().then(LexicalCounters::default);
                        let retriever = inputs.memory_retriever;
                        let previous = retriever.and_then(|retriever| {
                            let owner = read.context.scope().identity();
                            let identity = LexicalGenerationIdentity::new(
                                *owner.namespace().as_bytes(),
                                *owner.space().0.as_bytes(),
                                *owner.generation().as_bytes(),
                            )
                            .ok()?;
                            retriever.previous_memory_frontier(identity)
                        });
                        let search = MemoryLexicalSearch::new(retriever, inputs.sessions)
                            .with_kind(inputs.memory_kind);
                        let search = match previous {
                            Some(frontier) => search.with_previous(frontier),
                            None => search,
                        };
                        let accepts_lexical = |row: &MemoryMetadata| {
                            let pending = read.overlay.is_some_and(|overlay| {
                                overlay.encodes.contains_key(&row.memory_id())
                            });
                            (!pending || read.pending(row).unwrap_or(false)) && accepts(row)
                        };
                        let mut merge =
                            |search: MemoryLexicalSearch<'_>,
                             counters: Option<&mut LexicalCounters>,
                             trace: Option<&mut RecallTraceSink>| {
                                let work = MemoryLexicalWork::new(
                                    inputs.cue,
                                    &weighted_cue,
                                    budget.candidates() as usize,
                                    &accepts_lexical,
                                    &mut keys,
                                )
                                .with_speakers(speakers.as_ref())
                                .with_overlay(inputs.overlay.as_ref())
                                .with_counters(counters);
                                merge_memory_lexical((self, read), search, slots, work, trace)
                            };
                        let (ranking, provenance) =
                            merge(search, counters.as_mut(), trace.as_mut())?.into_parts();
                        context.check()?;
                        let (ranking, provenance) = match (retriever, provenance) {
                            (
                                Some(retriever),
                                MemoryLexicalProvenance::Partitioned { frontier, .. },
                            ) if !retriever.admit_memory_frontier(
                                brain_index::SpaceAddress::new(
                                    self.records.namespace,
                                    self.identity().space(),
                                ),
                                frontier,
                            ) =>
                            {
                                drop(ranking);
                                // Backend and clause rows describe the ranking admitted to fusion.
                                trace = new_trace()?;
                                if let Some(trace) = trace.as_mut() {
                                    record_slots(trace, slots);
                                }
                                let native = MemoryLexicalSearch::new(None, inputs.sessions)
                                    .with_kind(inputs.memory_kind);
                                let (ranking, _) =
                                    merge(native, counters.as_mut(), trace.as_mut())?.into_parts();
                                if let (Some(trace), Some(counters)) =
                                    (trace.as_mut(), counters.as_ref())
                                {
                                    trace.record(TraceRow::Lane(RecallTraceLaneBudget {
                                        lexical_fallback: None,
                                        lane: RecallTraceLane::MemoryLexical,
                                        statement_bucket: None,
                                        backend: Some(TraceReadBackend::NativePostings),
                                        work: RecallTraceWork::PostingVisits,
                                        ceiling: 2 * LOOKUP_STEPS,
                                        consumed: counters.posting_entries(),
                                        first_stop: None,
                                    }));
                                }
                                (
                                    ranking,
                                    MemoryLexicalProvenance::Native(
                                        MemoryLexicalFallback::Frontier(
                                            LexicalCoverageRefusal::Regressed,
                                        ),
                                    ),
                                )
                            }
                            (_, provenance) => (ranking, provenance),
                        };
                        if let Some(trace) = trace.as_mut() {
                            if let MemoryLexicalProvenance::Native(reason) = &provenance {
                                trace.record(TraceRow::Lane(RecallTraceLaneBudget {
                                    lane: RecallTraceLane::MemoryLexical,
                                    statement_bucket: None,
                                    backend: Some(TraceReadBackend::NativePostings),
                                    lexical_fallback: Some((*reason).into()),
                                    work: RecallTraceWork::Candidates,
                                    ceiling: budget.candidates().min(LEXICAL_DEPTH as u64),
                                    consumed: ranking.len() as u64,
                                    first_stop: None,
                                }));
                            }
                            record_raw_ranks(
                                trace,
                                RecallTraceLane::MemoryLexical,
                                &ranking,
                                Some(&provenance),
                            );
                        }
                        lexical = ranking;
                        if let Some(metrics) = &mut metrics {
                            metrics.lexical_source = Some(memory_lexical_source(&provenance));
                        }
                        let work = counters.map(|counters| {
                            overlay_elapsed = counters.overlay_elapsed();
                            LaneWork {
                                rows_visited: counters.source_rows(),
                                posting_entries: counters.posting_entries(),
                                dead_rows: counters.pending_dead(),
                                rows_scored: counters.pending_scored(),
                                predicate: counters.into_predicate(),
                                ..LaneWork::default()
                            }
                        });
                        context.check()?;
                        if let (Some(metrics), Some(work), Some(start), Some(tokenize)) =
                            (&mut metrics, work, lexical_start, tokenize_elapsed)
                        {
                            let elapsed = tokenize.saturating_add(start.elapsed());
                            metrics.record_lane(
                                ObservedOperator::LexicalAccess,
                                ObservedOperator::LexicalFilter,
                                &work,
                                lexical.len() as u64,
                                elapsed,
                            );
                            metrics.lexical = Some(work.finish(budget, &lexical, elapsed));
                        }
                    }

                    let scope = RowScope::new(self.records.namespace, self.identity().space());
                    let weigher = RecallWeigher::open(txn, scope, inputs)?
                        .with_claims(admitted.map(ResidentRecallRead::scoped), deadline.expires_at());
                    let mut payload_keys = RecallKeys::new(&mut keys);
                    let mut semantic = Vec::new();
                    let mut semantic_relevance = SemanticRelevance::default();
                    let limit = required.map_or(pipeline.limit.get(), |required| required.residual.sources());
                    let hydration = required.map_or(pipeline.hydration, |required| {
                        OperatorBudget::new(
                            pipeline.hydration.rows().min(limit as u64),
                            pipeline.hydration.candidates().min(limit as u64),
                            required.residual.bytes() as u64,
                            pipeline.hydration.fanout(),
                        )
                    });
                    if let Some(lane) = &pipeline.semantic {
                        if let (true, Some(rows), Some(access)) = (
                            lane.access.ann_wanted(),
                            lane.access.rows(),
                            &inputs.memory_access,
                        ) {
                            access.vectors.memory_ann().want(rows);
                        }
                        let start = metrics.is_some().then(Instant::now);
                        let mut work = metrics.is_some().then(LaneWork::default);
                        let mut share_from = lane.share_from;
                        let entity_reader;
                        let materialized_ids;
                        let rows = match lane.rows {
                            VectorRows::Matches { members: facet } => {
                                share_from.get_or_insert_with(Instant::now);
                                let members = match facet {
                                    MatchFacet::Entity(entity) => {
                                        entity_reader = snapshot.entity_facet(entity)?;
                                        Some(VectorFacetMembers::Entity(&entity_reader))
                                    }
                                    facet => {
                                        materialized_ids = snapshot.facet_matches(facet)?;
                                        materialized_ids
                                            .as_deref()
                                            .map(VectorFacetMembers::Materialized)
                                    }
                                };
                                match members {
                                    Some(members) => VectorRows::Matches { members },
                                    None => {
                                        tracing::debug!("vector match set unindexed; scanning");
                                        VectorRows::Scan
                                    }
                                }
                            }
                            VectorRows::Scan => VectorRows::Scan,
                            VectorRows::Ann { graph, ef } => VectorRows::Ann { graph, ef },
                            VectorRows::Prepared(lane) => VectorRows::Prepared(lane),
                        };
                        let visits = rows.estimated_visits(&table)?;
                        let mut relevance_scan =
                            inputs.answered_questions.and_then(|(questions, width)| {
                                let (model, vector) = lane.vector;
                                RelevanceScan::new(
                                    QuestionSample::new(questions.sample(model, QUESTION_SAMPLE)),
                                    vector,
                                    width,
                                    visits,
                                )
                            });
                        let (candidates, outcome) = self.read_recall_vectors(
                            read,
                            (lane, rows, share_from),
                            accepts,
                            &mut payload_keys,
                            (work.as_mut(), relevance_scan.as_mut()),
                        )?;
                        semantic = candidates;
                        vector_outcome = Some(outcome);
                        if let Some(scan) = relevance_scan {
                            semantic_relevance = scan.finish();
                        }
                        if let Some(overlay) = inputs.overlay.as_ref() {
                            let overlay_start = metrics.is_some().then(Instant::now);
                            overlay.vector_candidates(
                                context,
                                lane,
                                &visible,
                                &mut semantic,
                                work.as_mut(),
                            )?;
                            overlay.drop_tombstoned(&mut semantic);
                            if let Some(start) = overlay_start {
                                overlay_elapsed = overlay_elapsed.saturating_add(start.elapsed());
                            }
                        }
                        context.check()?;
                        if let Some(trace) = trace.as_mut() {
                            record_work(
                                trace,
                                RecallTraceLane::Semantic,
                                RecallTraceWork::Candidates,
                                lane.budget.candidates(),
                                semantic.len() as u64,
                                None,
                            );
                        }
                        let ordering_start = start.map(|_| Instant::now());
                        order_lane(&mut semantic);
                        context.check()?;
                        if let (Some(metrics), Some(work), Some(start), Some(ordering)) =
                            (&mut metrics, work, start, ordering_start)
                        {
                            let ordering_elapsed = ordering.elapsed();
                            lane_ordering = lane_ordering.saturating_add(ordering_elapsed);
                            let access_elapsed = ordering.duration_since(start);
                            metrics.record_lane(
                                ObservedOperator::SemanticAccess,
                                ObservedOperator::SemanticFilter,
                                &work,
                                semantic.len() as u64,
                                access_elapsed,
                            );
                            metrics.semantic = Some(work.finish(
                                lane.budget,
                                &semantic,
                                access_elapsed.saturating_add(ordering_elapsed),
                            ));
                        }
                    }

                    let mut statement_ranking = StatementRanking::default();
                    let mut by_memory: HashMap<MemoryId, Vec<StatementId>> = HashMap::new();
                    let mut questions = MatchedQuestions::default();
                    let mut seen_support = HashSet::new();
                    let mut statement_trace = StatementTracePairs::default();
                    let mut question_cosines: HashMap<MemoryId, f32> = HashMap::new();
                    let mut walk_memories: Vec<MemoryId> = Vec::new();
                    let statement_start = metrics.is_some().then(Instant::now);
                    let statement_view =
                        StatementMatchRead::new(self, read, (inputs, &weighted_cue), slots, accepts);
                    let matches = statement_matches(
                        &statement_view,
                        &pipeline.statements,
                        &mut payload_keys,
                        capture_trace,
                        trace.as_mut(),
                    )?;
                    let statement_elapsed =
                        statement_start.map_or(Duration::ZERO, |start| start.elapsed());
                    let mut statement_rows = 0_u64;
                    let mut statement_candidates = 0_u64;
                    for (lane, mut matches) in pipeline.statements.iter().zip(matches) {
                        let budget = lane.budget();
                        if let Some(trace) = trace.as_mut() {
                            record_raw_ranks(
                                trace,
                                statement_trace_lane(lane.tag()),
                                &matches.ranked,
                                None,
                            );
                        }
                        if let Some(metrics) = &mut metrics {
                            let work = LaneWork {
                                rows_visited: matches.candidates_read,
                                ..LaneWork::default()
                            };
                            statement_rows += matches.candidates_read;
                            statement_candidates += matches.ranked.len() as u64;
                            let mut lane_metrics =
                                work.finish(budget, &matches.ranked, Duration::ZERO);
                            lane_metrics.statement_exhaustion = matches.exhaustion;
                            metrics.statements.push((lane.tag(), lane_metrics));
                            let (promotions, support) = matches.take_trace_pairs();
                            let available =
                                TRACE_SAMPLE - metrics.diagnostics.scorer_promotions.len();
                            if available > 0 {
                                let groups = StatementTracePairs::scorer_promotions(
                                    read,
                                    lane.tag(),
                                    &promotions,
                                )?;
                                metrics
                                    .diagnostics
                                    .scorer_promotions
                                    .extend(groups.into_iter().take(available));
                            }
                            let available = TRACE_SAMPLE - statement_trace.promotions.len();
                            statement_trace
                                .promotions
                                .extend(promotions.into_iter().take(available));
                            let available = TRACE_SAMPLE - statement_trace.support.len();
                            statement_trace
                                .support
                                .extend(support.into_iter().take(available));
                        }
                        if lane.tag() == statements::HYPE_LANE {
                            for item in &matches.ranked {
                                if let RankedItemId::Memory(id) = item.id {
                                    let best = question_cosines.entry(id).or_insert(item.score);
                                    *best = best.max(item.score);
                                }
                            }
                        }
                        questions.add(lane.tag(), matches.take_questions());
                        for (memory, statements) in matches.take_support() {
                            by_memory.entry(memory).or_default().extend(
                                statements
                                    .into_iter()
                                    .filter(|&statement| seen_support.insert((statement, memory))),
                            );
                        }
                        statement_ranking.add(matches.ranked)?;
                    }
                    if let Some(metrics) = &mut metrics {
                        metrics.record(
                            ObservedOperator::StatementAccess,
                            observation(
                                statement_rows,
                                statement_candidates,
                                0,
                                0,
                                statement_elapsed,
                            ),
                        );
                    }
                    let mut reverse_ranked = Vec::new();
                    if let (Some(admitted), Some(work)) = (admitted, pipeline.work) {
                        let reverse =
                            reverse_candidates(admitted, slots, work.reverse(), trace.as_mut())?;
                        if matches!(
                            reverse.first_stop,
                            Some((_, RecallTraceStop::Deadline | RecallTraceStop::Cancelled))
                        ) {
                            context.check()?;
                        }
                        reverse_ranked.reserve(reverse.paths.len());
                        for (index, path) in reverse.paths.into_iter().enumerate() {
                            let mut item = ranked(path.memory, 1.0);
                            item.rank = (index + 1) as u32;
                            reverse_ranked.push(item);
                            if let ReverseSource::Fact { id, .. } = path.source {
                                if seen_support.insert((id, path.memory)) {
                                    by_memory.entry(path.memory).or_default().push(id);
                                }
                            }
                        }
                    }
                    let structured: HashSet<MemoryId> = reverse_ranked
                        .iter()
                        .filter_map(|item| match item.id {
                            RankedItemId::Memory(id) => Some(id),
                            _ => None,
                        })
                        .collect();
                    if let Some(end) = retrieval_end.as_deref_mut() {
                        *end = Some(Instant::now());
                    }
                    let fusion_start = metrics.is_some().then(Instant::now);
                    context.check()?;
                    let statements = statement_ranking.into_ranked();
                    let lanes = [
                        (Retriever::Semantic, &semantic[..]),
                        (Retriever::Lexical, &lexical[..]),
                        (Retriever::Statement, &statements[..]),
                        (Retriever::Statement, &reverse_ranked[..]),
                    ];
                    if let Some(trace) = trace.as_mut() {
                        for (lane, items) in [
                            (RecallTraceLane::Semantic, &semantic[..]),
                            (RecallTraceLane::ReverseIndex, &reverse_ranked[..]),
                        ] {
                            record_raw_ranks(trace, lane, items, None);
                        }
                    }
                    let fusion = RankedFusion::new(pipeline.rrf_k, pipeline.fusion.candidates() as usize);
                    let mut ranks = fuse_admitted(&lanes, fusion, || {
                        context.check().map_err(|error| match error {
                            crate::executor::QueryInterrupted::Cancelled => QueryStop::Cancelled,
                            crate::executor::QueryInterrupted::Deadline(_) => QueryStop::Deadline,
                        })
                    }).map_err(|error| match error {
                        PullError::Stopped(QueryStop::Rows) => QueryBudgetError::CeilingExceeded.into(),
                        PullError::Stopped(QueryStop::Cancelled) => crate::executor::QueryInterrupted::Cancelled.into(),
                        PullError::Stopped(QueryStop::Deadline) => context.check().expect_err("execution deadline elapsed").into(),
                        _ => QueryExecutionError::InvalidRecallPlan,
                    })?;
                    context.check()?;
                    let graph_start = metrics.is_some().then(Instant::now);
                    let occurrences = occurrences::execute_adjacency(
                        OccurrenceRead::new(
                            self,
                            read,
                            (inputs, &weighted_cue),
                            slots,
                            &visible,
                            occurrence_deadline,
                            pipeline.graph_budget,
                        ).with_bound_path(matches!(
                            pipeline.work.map(|work| work.rows().cue()), Some(CueProjection::Paths(_))
                        )),
                        &ranks,
                        &by_memory,
                        &weigher,
                        &mut payload_keys,
                        trace.as_mut(),
                    )?;
                    let graph_seeds: Vec<_> = occurrences
                        .seed_memories()
                        .iter()
                        .map(|id| id.raw())
                        .collect();
                    let (occurrence, promotions) = occurrences.merge(
                        &mut ranks,
                        pipeline.fusion.candidates() as usize,
                        trace.as_mut(),
                    );
                    let mut in_window = HashSet::new();
                    if let Some(window) = inputs.said_at_window {
                        let scope = RowScope::new(self.records.namespace, self.identity().space());
                        let overlay = inputs.overlay.as_ref();
                        let inside = said_at::said_in_window(
                            window,
                            (read.snapshot.txn, scope),
                            &ranks,
                            |id| overlay.is_some_and(|overlay| overlay.pending(id).is_some()),
                            |id| -> RecallResult<Option<i64>> {
                                if let Some((row, _)) = overlay.and_then(|overlay| overlay.pending(id)) {
                                    return Ok(row.said_at_unix_nanos());
                                }
                                Ok(read.ranked_memory(id)?.and_then(|row| row.said_at_unix_nanos()))
                            },
                        )?;
                        let occurred = said_at::occurred_in_window::<QueryExecutionError>(
                            window,
                            (read.snapshot.txn, scope),
                            &ranks,
                            |statement, memory| {
                                let Some(recall) = admitted else { return Ok(None) };
                                let mut budget = recall.cursor_budget(0, usize::MAX);
                                let item = recall
                                    .scoped()
                                    .claim(IndexKey::Source(memory), statement, None, &mut budget)
                                    .map_err(ResidentSpaceRecordsError::from)?;
                                Ok(match item {
                                    CursorItem::Claim(claim) => claim
                                        .row()
                                        .occurred()
                                        .map(|occurred| occurred.start_unix_nanos()),
                                    _ => None,
                                })
                            },
                        )?;
                        in_window = said_at::vote_window(&mut ranks, pipeline.rrf_k, inside, occurred);
                    }
                    if slots.time().resolved().and_then(|time| time.event_from_unix_nanos).is_some() {
                        let mut eventless = HashSet::new();
                        for item in &ranks {
                            context.check()?;
                            if let RankedItemId::Memory(id) = item.id {
                                if !promotions.contains_key(&id)
                                    && !occurrences::sources_events(read.snapshot.txn, id)?
                                {
                                    eventless.insert(id);
                                }
                            }
                        }
                        ranks.retain(|item| matches!(item.id, RankedItemId::Memory(id) if promotions.contains_key(&id) || eventless.contains(&id)));
                        by_memory.retain(|id, facts| {
                            let Some(promotion) = promotions.get(id) else { return eventless.contains(id) };
                            facts.retain(|fact| Some(*fact) == promotion.fact());
                            !facts.is_empty()
                        });
                    }
                    let walk_start = metrics.is_some().then(Instant::now);
                    let mut walked = match (
                        admitted,
                        pipeline.work.map(|work| work.rows().cue()),
                        pipeline.graph_budget,
                    ) {
                        (Some(recall), Some(CueProjection::Paths(plans)), Some(budget))
                            if recall.graph_enabled() =>
                        {
                            let rows = budget.rows().min(inputs.limits.graph_edge_entries as u64)
                                .saturating_sub(occurrence.visited as u64);
                            let grant = OperatorBudget::new(
                                rows,
                                EXACT_RECALL_BUDGET.ceiling().candidates(),
                                pipeline.hydration.bytes(),
                                budget.fanout(),
                            );
                            Some(paths::execute_paths(recall, context.scope(), slots, plans, grant)?)
                        }
                        _ => None,
                    };
                    if let Some(answer) = walked.as_ref()
                        .filter(|_| slots.needs_path_evidence())
                        .and_then(WalkReport::answer)
                    {
                        walk_memories = answer.reserved_memories();
                    }
                    let membership = match (admitted, inputs.vector) {
                        (Some(recall), Some(query)) => {
                            membership::read(recall, slots, query, inputs.statement_vectors)?
                        }
                        _ => None,
                    };
                    if let Some(membership) = &membership {
                        let added = membership.admit(&mut ranks);
                        let account = membership.account();
                        tracing::debug!(
                            entities = account.entities().len() as u64,
                            candidates = account.candidates(),
                            members = account.members(),
                            memories = membership.memories().len() as u64,
                            added = added as u64,
                            truncated = !account.truncated().is_empty(),
                            modalities = %account.modality_labels(),
                            admitted_modality_bound =
                                account.admitted(membership::MembershipAdmission::ModalityBound),
                            excluded_other_modality =
                                account.excluded(membership::MembershipExclusion::OtherModality),
                            excluded_mention_only =
                                account.excluded(membership::MembershipExclusion::MentionOnly),
                            "recall membership"
                        );
                    }
                    if let (Some(report), Some(start)) = (walked.as_ref(), walk_start) {
                        tracing::debug!(
                            reads = u64::from(report.reads()),
                            rows = u64::from(report.rows()),
                            paths = report.paths().len() as u64,
                            elapsed_us = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX),
                            "recall graph walk"
                        );
                    }
                    if let Some(filter) = inputs.source_time_filter {
                        let mut admitted_ranks = Vec::with_capacity(ranks.len());
                        for item in ranks {
                            context.check()?;
                            let id = memory_id_for_hydration(item.id)?;
                            let pending = inputs.overlay.as_ref().and_then(|overlay| overlay.pending(id));
                            let committed;
                            let row = if let Some((row, _)) = pending {
                                row
                            } else {
                                committed = read.ranked_memory(id)?;
                                let Some(row) = committed.as_ref() else { continue };
                                row
                            };
                            if row.is_active() && visible(row) {
                                let created_at = if let Some(pending) = inputs.overlay.as_ref().and_then(|overlay| overlay.encodes.get(&id)) {
                                    pending.source_context.as_ref().and_then(SourceContext::created_at).cloned()
                                } else {
                                    payload_keys
                                        .source_context(read, row, None)?
                                        .and_then(|source| source.created_at().cloned())
                                };
                                if filter(created_at.as_ref()) {
                                    admitted_ranks.push(item);
                                }
                            }
                        }
                        ranks = admitted_ranks;
                    }
                    let mut graph_elapsed = Duration::ZERO;
                    if let (Some(metrics), Some(budget), Some(start)) =
                        (&mut metrics, pipeline.graph_budget, graph_start)
                    {
                        graph_elapsed = start.elapsed();
                        metrics.diagnostics.graph_seed_ids = graph_seeds;
                        metrics.record(
                            ObservedOperator::GraphExpand,
                            observation(
                                occurrence.visited as u64,
                                occurrence.reached as u64,
                                0,
                                0,
                                graph_elapsed,
                            ),
                        );
                        let mut graph = ranks
                            .iter()
                            .filter_map(|item| {
                                let contribution = item
                                    .contributing
                                    .iter()
                                    .find(|vote| vote.retriever == Retriever::Graph)?;
                                Some(RankedItem {
                                    id: item.id,
                                    rank: contribution.rank,
                                    score: contribution.raw_score,
                                    snippet: None,
                                })
                            })
                            .collect::<Vec<_>>();
                        graph.sort_unstable_by_key(|item| item.rank);
                        graph.truncate(TRACE_SAMPLE);
                        metrics.graph_only.extend(ranks.iter().filter_map(|item| {
                            matches!(
                                item.contributing.as_slice(),
                                [vote] if vote.retriever == Retriever::Graph
                            )
                            .then_some(item.id)
                        }).take(TRACE_SAMPLE));
                        if let Some(trace) = trace.as_mut() {
                            record_raw_ranks(
                                trace,
                                RecallTraceLane::OccurrenceWalk,
                                &graph,
                                None,
                            );
                        }
                        metrics.diagnostics.graph_peer_ids = graph
                            .iter()
                            .filter_map(|item| match item.id {
                                RankedItemId::Memory(id) => Some(id.raw()),
                                _ => None,
                            })
                            .collect();
                        metrics.diagnostics.graph_truncations =
                            u64::from(occurrence.cap.is_some());
                        metrics.graph = Some(RecallLaneMetrics {
                            operator: observation(
                                occurrence.visited as u64,
                                occurrence.reached as u64,
                                0,
                                0,
                                graph_elapsed,
                            ),
                            limit: budget,
                            candidates: graph,
                            work: LaneWork {
                                rows_visited: occurrence.visited as u64,
                                ..LaneWork::default()
                            },
                            statement_exhaustion: None,
                        });
                        metrics.occurrence = occurrence;
                    }
                    let mut score_sample = metrics.as_ref().map(|_| HashMap::new());
                    if let Some(trace) = trace.as_mut() {
                        record_fused_ranks(trace, &ranks, RankStage::Fused);
                    }
                    if let (Some(metrics), Some(score_sample)) = (&mut metrics, &mut score_sample) {
                        for item in ranks.iter().take(TRACE_SAMPLE) {
                            let memory_id = memory_id_for_hydration(item.id)?.raw();
                            score_sample.insert(item.id, metrics.diagnostics.scores.len());
                            metrics.diagnostics.scores.push(RecallTraceScore {
                                memory_id,
                                before_weight: item.fused_score,
                                ..RecallTraceScore::default()
                            });
                        }
                    }
                    let mut reads = SnapshotReads {
                        read,
                        weigher: &weigher,
                        overlay: inputs.overlay.as_ref(),
                        edges: DerivedFromReads::new(txn, inputs.overlay.as_ref()),
                        matched: &by_memory,
                    };
                    let candidates = ranks.len() as u64;
                    // Weighing reads as deep as the coverage pool whatever the
                    // page size, so the successions and summaries it places, and
                    // every judgement over them, never depend on the page size.
                    let mut weighing = BoundedWeighing::new(COVERAGE_POOL);
                    weighing.weigh_candidates(&mut reads, ranks)?;
                    if let Some(membership) = &membership {
                        weighing.weigh_held(&mut reads, membership.memories().iter().copied())?;
                    }
                    let fused = weighing.len() as u64;
                    if let (Some(metrics), Some(start)) = (&mut metrics, fusion_start) {
                        let slot =
                            match metrics.observations[ObservedOperator::SingleLaneRrf as usize] {
                                Some(_) => ObservedOperator::SingleLaneRrf,
                                None => ObservedOperator::Fuse,
                            };
                        let elapsed = lane_ordering
                            .saturating_add(start.elapsed())
                            .saturating_sub(graph_elapsed);
                        let rank_inputs = lanes
                            .iter()
                            .fold(0_u64, |sum, (_, lane)| sum.saturating_add(lane.len() as u64))
                            .saturating_add(
                                metrics
                                    .graph
                                    .as_ref()
                                    .map_or(0, |lane| lane.operator.counts().candidates()),
                            );
                        metrics.record(slot, observation(fused, rank_inputs, 0, 0, elapsed));
                        metrics.fusion = Some(observation(0, fused, 0, 0, elapsed));
                        if let Some(overlay) = inputs.overlay.as_ref() {
                            metrics.record(
                                ObservedOperator::TxnOverlay,
                                observation(overlay.entries as u64, fused, 0, 0, overlay_elapsed),
                            );
                        }
                    }

                    let (mut ranks, weights, drops, history) = weighing.finish(&mut reads)?;
                    if let Some(required) = required {
                        let covered: HashSet<_> = required.hits.iter().map(|hit| hit.ranking.id).collect();
                        ranks.retain(|rank| !covered.contains(&rank.id));
                    }
                    let bound = pipeline.work.map_or(shape::BoundAnswer::Open, |work| {
                        shape::BoundAnswer::new(
                            work.evidence_need(),
                            required.is_some_and(|required| !required.hits.is_empty()),
                        )
                    });
                    let pool: Vec<MemoryId> = ranks
                        .iter()
                        .filter_map(|item| match item.id {
                            RankedItemId::Memory(id) => Some(id),
                            _ => None,
                        })
                        .take(COVERAGE_POOL)
                        .collect();
                    let shaped = shape::shape(
                        ranks,
                        membership.as_ref(),
                        &history,
                        bound,
                        pipeline.rrf_k,
                        &in_window,
                    );
                    if let Some(membership) = &membership {
                        members = membership.listings(|claim| shaped.lists(claim));
                    }
                    if let (Some(metrics), Some(membership)) = (&mut metrics, &membership) {
                        metrics.membership = Some(membership.account().clone());
                    }
                    let mut shape_account = shaped.account().clone();
                    let on_page = shaped
                        .ranks()
                        .iter()
                        .take(limit)
                        .filter(|item| {
                            walk_memories
                                .iter()
                                .any(|memory| item.id == RankedItemId::Memory(*memory))
                        })
                        .count();
                    let admitted_set = shaped.admitted().to_vec();
                    let ranks = shaped.into_ranks();
                    walk_outcome = walked.take().map(|report| RecalledWalk::new(report, on_page));
                    if let Some(metrics) = &mut metrics {
                        metrics.weighing = WeighingAccount::of(candidates, &drops);
                    }
                    let limit_inputs = ranks.len() as u64;
                    let limit_start = metrics.is_some().then(Instant::now);
                    if let Some(trace) = trace.as_mut() {
                        record_fused_ranks(trace, &ranks, RankStage::Weighted);
                    }
                    if let (Some(metrics), Some(score_sample)) = (&mut metrics, &score_sample) {
                        for (at, item) in ranks.iter().enumerate() {
                            if at.is_multiple_of(CHECKPOINT_INTERVAL) {
                                context.check()?;
                            }
                            if let Some(&slot) = score_sample.get(&item.id) {
                                let score = &mut metrics.diagnostics.scores[slot];
                                score.rank_before_diversity = Some(at as u32);
                                let weighed = matches!(item.id, RankedItemId::Memory(id) if weights.contains_key(&id));
                                score.after_weight = weighed.then_some(item.fused_score);
                            }
                        }
                    }
                    let ranked_ids = metrics.as_ref().map(|_| {
                        ranks
                            .iter()
                            .take(TRACE_SAMPLE + limit)
                            .map(|item| item.id)
                            .collect::<Vec<_>>()
                    });
                    let coverage =
                        CoverageRead::new(self, read, inputs, accepts, &weigher, &by_memory);
                    let selection = Diversity::select(
                        CoveragePool::new(ranks, coverage, &mut payload_keys),
                        limit,
                        hydration,
                        trace.as_mut(),
                    )?;
                    if let Some(trace) = trace.as_mut() {
                        let ceiling = u64::from(MAX_RECALL_RESULTS);
                        record_work(
                            trace,
                            RecallTraceLane::Coverage,
                            RecallTraceWork::Windows,
                            ceiling,
                            limit_inputs.min(ceiling),
                            (limit_inputs > ceiling).then_some(RecallTraceStop::WindowLimit),
                        );
                        record_work(
                            trace,
                            RecallTraceLane::Hydration,
                            RecallTraceWork::Tokens,
                            pipeline.hydration.bytes(),
                            selection.bytes_used(),
                            None,
                        );
                    }
                    if let (Some(metrics), Some(start), Some(ranked_ids), Some(score_sample)) =
                        (&mut metrics, limit_start, ranked_ids, &score_sample)
                    {
                        let selected: HashSet<_> = selection
                            .hits()
                            .iter()
                            .map(|hit| RankedItemId::Memory(hit.id()))
                            .collect();
                        metrics.dropped_by_limit = ranked_ids
                            .into_iter()
                            .filter(|id| !selected.contains(id))
                            .take(TRACE_SAMPLE)
                            .collect();
                        for (at, hit) in selection.hits().iter().enumerate() {
                            if let Some(&slot) = score_sample.get(&hit.ranking().id) {
                                metrics.diagnostics.scores[slot].rank_after_diversity =
                                    Some(at as u32);
                            }
                        }
                        metrics.fusion_details = selection
                            .hits()
                            .iter()
                            .take(TRACE_SAMPLE)
                            .map(|hit| hit.ranking().clone())
                            .collect();
                        let rows = selection.hits().len() as u64;
                        let elapsed = start.elapsed();
                        metrics.record(
                            ObservedOperator::Limit,
                            observation(rows, limit_inputs, 0, 0, elapsed),
                        );
                        metrics.limit = Some(observation(0, rows, 0, 0, elapsed));
                    }
                    shape_account.cap(selection.hits().len());
                    tracing::debug!(
                        shape = shape_account.shape().as_str(),
                        basis = shape_account.basis().as_str(),
                        lane_candidates = shape_account.lane_candidates(),
                        lane_admitted = shape_account.lane_admitted(),
                        lanes = shape_account.lanes().len() as u64,
                        semantic_floor = shape_account
                            .relevance_floor(Retriever::Semantic)
                            .map(f64::from),
                        lexical_floor = shape_account
                            .relevance_floor(Retriever::Lexical)
                            .map(f64::from),
                        statement_floor = shape_account
                            .relevance_floor(Retriever::Statement)
                            .map(f64::from),
                        graph_floor = shape_account
                            .relevance_floor(Retriever::Graph)
                            .map(f64::from),
                        member_groups = shape_account.member_groups(),
                        admitted = shape_account.admitted(),
                        capped = shape_account.capped(),
                        page = selection.hits().len() as u64,
                        limit = limit as u64,
                        "recall shape"
                    );
                    if let Some(metrics) = &mut metrics {
                        metrics.shape = Some(shape_account);
                    }
                    let trace_text_allowance =
                        selection.remaining_expansion().min(pipeline.hydration.bytes());
                    let mut hits = self.hydrate_recall(
                        read,
                        &pipeline,
                        inputs.overlay.as_ref(),
                        selection,
                        &weights,
                        &promotions,
                        &questions,
                        &mut payload_keys,
                        metrics.as_mut(),
                    )?;
                    let relevance = if claim_lane.is_none() {
                        // Every judgement about the question reads the
                        // admitted set, whatever the page holds.
                        let mut judged_read =
                            CoverageRead::new(self, read, inputs, accepts, &weigher, &by_memory);
                        let mut judged: Vec<AdmittedMemory> = Vec::with_capacity(admitted_set.len());
                        for &memory in &admitted_set {
                            if let Some(admitted) = self.admitted_memory(
                                &mut judged_read,
                                read,
                                &questions,
                                memory,
                                &mut payload_keys,
                            )? {
                                judged.push(admitted);
                            }
                        }
                        let measure = |semantic: &mut SemanticRelevance,
                                       memories: &[AdmittedMemory]|
                         -> RecallResult<()> {
                            if let (Some((vectors, _)), Some((questions, _)), Some(lane)) = (
                                inputs.statement_vectors,
                                inputs.answered_questions,
                                &pipeline.semantic,
                            ) {
                                let reads = EvidenceStatementVectors {
                                    weigher: &weigher,
                                    vectors,
                                    questions,
                                    model: lane.vector.0,
                                };
                                semantic.measure_statements(
                                    &reads,
                                    memories.iter().map(|memory| memory.row.memory_id()),
                                )?;
                            }
                            Ok(())
                        };
                        let judge = |semantic: &SemanticRelevance, memory: &AdmittedMemory| {
                            let id = memory.row.memory_id();
                            let question = memory
                                .question
                                .as_ref()
                                .map(|question| question.text.as_str());
                            let text: Vec<&str> =
                                std::iter::once(memory.text.as_str()).chain(question).collect();
                            HitEvidence::judge(
                                semantic,
                                &weighted_cue,
                                (
                                    id,
                                    question_cosines.get(&id).copied(),
                                    structured.contains(&id),
                                ),
                                &text,
                            )
                        };
                        measure(&mut semantic_relevance, &judged)?;
                        let mut evidence: Vec<HitEvidence> = judged
                            .iter()
                            .map(|memory| judge(&semantic_relevance, memory))
                            .collect();
                        let confidence: HashMap<MemoryId, f32> = judged
                            .iter()
                            .zip(&evidence)
                            .map(|(memory, evidence)| (memory.row.memory_id(), evidence.confidence()))
                            .collect();
                        for hit in &mut hits {
                            hit.confidence = confidence
                                .get(&hit.row.memory_id())
                                .copied()
                                .unwrap_or_default();
                        }
                        let relevance = Relevance::of(&evidence, &semantic_relevance);
                        if let Some(metrics) = &mut metrics {
                            metrics.diagnostics.relevance = Some(relevance::trace(
                                relevance,
                                &semantic_relevance,
                                judged.iter().map(|memory| memory.row.memory_id()).zip(&evidence),
                            ));
                        }
                        let premise_cue = PremiseCue::of(slots);
                        if admitted.is_some() && required.is_none() {
                            // The premise reads its strongest answering
                            // memories from the admitted set, then from the
                            // rest of the weighed candidates in weighted order.
                            let weighed = relevance == Relevance::Matched;
                            let answers = |evidence: &HitEvidence| {
                                !weighed || PremiseCheck::answers(evidence.confidence())
                            };
                            let (mut answering, wanted) = if relevance == Relevance::NoMatch {
                                (judged.len(), PREMISE_HITS)
                            } else {
                                (
                                    evidence.iter().filter(|evidence| answers(evidence)).count(),
                                    premise_cue.memories_wanted(),
                                )
                            };
                            let shaped: HashSet<MemoryId> = admitted_set.iter().copied().collect();
                            let mut rest = pool.iter().filter(|memory| !shaped.contains(memory));
                            while answering < wanted {
                                let Some(&memory) = rest.next() else { break };
                                let Some(admitted) = self.admitted_memory(
                                    &mut judged_read,
                                    read,
                                    &questions,
                                    memory,
                                    &mut payload_keys,
                                )?
                                else {
                                    continue;
                                };
                                measure(&mut semantic_relevance, std::slice::from_ref(&admitted))?;
                                let judged_evidence = judge(&semantic_relevance, &admitted);
                                if relevance == Relevance::NoMatch || answers(&judged_evidence) {
                                    answering += 1;
                                }
                                judged.push(admitted);
                                evidence.push(judged_evidence);
                            }
                        }
                        if let Some(premise_read) = admitted.filter(|_| required.is_none()) {
                        let lexicon = StoredLexicon::new(premise_read, inputs.cue, &premise_cue);
                        let space = self.identity();
                        // A memory's claims, with the references its assertions record
                        // for their subjects; any fault reads as a read fault.
                        let mut claims = |judged: &AdmittedMemory| -> EvidenceRead {
                            let row = &judged.row;
                            let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
                            let memory = row.memory_id();
                            let fault = ReadFault::new(memory);
                            let held = premise_read.scoped().memory_evidence(
                                memory,
                                &mut premise_read.cursor_budget(CLAIM_READS, usize::MAX),
                            ).map_err(|_| fault)?;
                            let keys = payload_keys
                                .for_subject(context, row.subject())
                                .map_err(|_| fault)?;
                            let whole;
                            let text = if judged.text.len() == row.text_size as usize {
                                judged.text.as_str()
                            } else {
                                whole = self
                                    .read_text(txn, row, keys)
                                    .ok()
                                    .flatten()
                                    .ok_or(fault)?;
                                whole.as_str()
                            };
                            let text = row
                                .derivation_text(Some(keys), text)
                                .map_err(|_| fault)?;
                            let assertions =
                                SpaceAssertionTable::for_generation(space, scope.namespace(), keys);
                            let references =
                                subject_references(txn, &assertions, row, &text, held.claims())
                                    .map_err(|_| fault)?;
                            Ok(held.with_references(references))
                        };
                        if relevance == Relevance::NoMatch {
                            judged_premise =
                                PremiseCheck::of_unanswered(&premise_cue, slots, &lexicon, || {
                                    judged.iter().take(PREMISE_HITS).map(&mut claims).collect()
                                });
                        } else {
                            // An unjudged recall weighed no memory, so its admitted memories answer the cue.
                            let weighed = relevance == Relevance::Matched;
                            judged_premise = PremiseCheck::of_slots(
                                &premise_cue,
                                slots,
                                &lexicon,
                                judged.iter().zip(&evidence).map(|(memory, evidence)| {
                                    (if weighed { evidence.confidence() } else { 1.0 }, memory)
                                }),
                                claims,
                            );
                        }
                        }
                        if relevance == Relevance::NoMatch {
                            hits.clear();
                        }
                        relevance
                    } else {
                        Relevance::Unjudged
                    };
                    if let Some(metrics) = &mut metrics {
                        metrics.statement_sources = statement_trace.project(&hits);
                        if inputs.include_text {
                            self.label_trace_candidates(
                                read,
                                inputs.overlay.as_ref(),
                                &mut payload_keys,
                                &hits,
                                metrics,
                                trace_text_allowance,
                            )?;
                        }
                    }
                    Ok((hits, relevance, judged_premise))
                })?;
                premise = judged_premise;
            } else if let (Some(metrics), Some(elapsed)) = (&mut metrics, tokenize_elapsed) {
                metrics.record(
                    ObservedOperator::LexicalAccess,
                    observation(0, 0, 0, 0, elapsed),
                );
            }
        }

        if let Some(end) = retrieval_end {
            end.get_or_insert_with(Instant::now);
        }
        if let (Some(metrics), Some(start)) = (&mut metrics, started) {
            metrics.elapsed = start.elapsed();
            metrics.diagnostics.multihop = trace.map(RecallTraceSink::finish);
        }
        context.check()?;
        Ok(ExactRecallOutput {
            hits,
            claim,
            metrics,
            relevance,
            premise,
            evidence: RecallEvidence::default(),
            walk: walk_outcome,
            vector: vector_outcome,
            planning: None,
            binding: None,
            required_evidence_complete: None,
            members,
            checked_answer: None,
        })
    }

    fn read_claim_lane<K: SubjectDataKeys>(
        &self,
        context: &ExecutionContext<'_>,
        lane: &ClaimReadPlan<'_>,
        (inputs, admitted): (&ExactRecallInputs<'_>, Option<&ResidentRecallRead<'_>>),
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        metrics: Option<&mut ExactRecallMetrics>,
    ) -> RecallResult<ClaimOutcome> {
        let started = Instant::now();
        let scope = RowScope::new(self.records.namespace, self.identity().space());
        let outcome = context.with_snapshot(|snapshot| {
            let txn = snapshot.txn;
            let Some(predicate) = claim_predicate(txn, lane, scope)? else {
                return Ok(ClaimOutcome::empty(lane.subject, &lane.qname));
            };
            context.check()?;
            let scoped;
            let payload_keys;
            let read = if let Some(read) = admitted {
                read.scoped()
            } else {
                payload_keys = keys(None).map_err(ResidentSpaceRecordsError::from)?;
                let admission =
                    ReadAdmission::for_payloads(&payload_keys, inputs.admits_mention, &|_| true)
                        .excluding(
                            inputs
                                .overlay
                                .as_ref()
                                .map(RecallTxnOverlay::forgotten_memories),
                        )
                        .with_evidence_limit(CLAIM_ROWS);
                scoped = ScopedRead::open(txn, scope, inputs.record_as_of, None, admission)
                    .map_err(ResidentSpaceRecordsError::from)?;
                &scoped
            };
            let (reading, dropped_forgotten) = read_scoped_cell(
                read,
                DeclaredCell::new(lane.subject, predicate),
                lane.rows,
                &lane.qname,
                context.deadline(),
            )
            .map_err(|error| match error {
                crate::resolution::cell::CellReadError::Scoped(cause) => {
                    ResidentSpaceRecordsError::from(cause)
                }
                fault => ResidentSpaceRecordsError::SearchIndex(fault.to_string()),
            })?;
            context.check()?;
            if reading.truncated {
                return Err(ResidentSpaceRecordsError::SearchBudget {
                    resource: "claim row",
                    limit: CLAIM_ROWS as u64,
                }
                .into());
            }
            Ok(ClaimOutcome {
                qname: lane.qname.clone(),
                predicate: Some(predicate),
                reading,
                dropped_forgotten,
            })
        })?;
        if let Some(metrics) = metrics {
            let rows = outcome.reading.index_rows_visited as u64;
            let measured = observation(
                rows,
                outcome.reading.claims.len() as u64,
                0,
                0,
                started.elapsed(),
            );
            metrics.record(ObservedOperator::ClaimLookup, measured);
            metrics.claim = Some(RecallLaneMetrics {
                operator: measured,
                limit: lane.budget,
                candidates: Vec::new(),
                statement_exhaustion: None,
                work: LaneWork {
                    rows_visited: rows,
                    dead_rows: outcome.dropped_forgotten,
                    ..LaneWork::default()
                },
            });
        }
        Ok(outcome)
    }

    /// Scores the planned scan, match set, or index candidates through the same row routine.
    /// Only rows the read admits, embedded by the cue's model and accepted by the caller are
    /// scored, from their sealed vector opened with the subject's key.
    fn read_recall_vectors<K, F>(
        &self,
        read: RecallRead<'_>,
        (lane, rows, share_from): (&SemanticLane<'_>, VectorRows<'_>, Option<Instant>),
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut RecallKeys<'_, K, F>,
        (mut work, mut relevance): (Option<&mut LaneWork>, Option<&mut RelevanceScan>),
    ) -> RecallResult<(Vec<RankedItem>, VectorLaneOutcome)>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let RecallRead {
            context,
            snapshot,
            table,
            ..
        } = read;
        let (model, vector) = lane.vector;
        let threshold = lane.threshold;
        context.check()?;
        let keep = usize::try_from(lane.budget.candidates()).unwrap_or(usize::MAX);
        let started = Instant::now();
        // A lane with a share waits for the generation's segment handles only until its
        // share ends; past it the lane answers partially, unread, like a scan stopped there.
        let share_end = match rows {
            VectorRows::Prepared(_) => None,
            _ => lane
                .access
                .share()
                .and_then(|share| share_from.unwrap_or(started).checked_add(share)),
        };
        let read_lane =
            |reader: &mut GenerationFrameReader<'_, '_>| -> RecallResult<VectorPathRun> {
                run_vector_path(
                    VectorPathPlan {
                        access: lane.access,
                        share_from,
                        rows,
                        query: vector,
                        keep,
                    },
                    table,
                    || Ok(context.check()?),
                    |id, row| {
                        self.check_search_row(id, row)?;
                        if let Some(work) = work.as_deref_mut() {
                            work.observe_vector_row_state(row.is_active());
                        }
                        let Some(row) = read.recheck_committed(id, row)? else {
                            return Ok(None);
                        };
                        if row.embedding_model_fp != model {
                            return Ok(None);
                        }
                        let row = &row;
                        let accepted = match work.as_deref_mut() {
                            Some(work) => work.predicate.evaluate(|| accepts(row)),
                            None => accepts(row),
                        };
                        if !accepted {
                            return Ok(None);
                        }
                        // A reranked probe row was opened from this snapshot at its pointer,
                        // so its similarity stands; the snapshot row only decides admission.
                        // The relevance populations need the vector itself.
                        let probed = match rows {
                            VectorRows::Prepared(lane) if relevance.is_none() => {
                                lane.exact_similarity(id)
                            }
                            _ => None,
                        };
                        let score = match probed {
                            Some(similarity) => vector_score(similarity, threshold),
                            None => {
                                let row_keys = keys.for_subject(context, row.subject())?;
                                let candidate = reader
                                    .read(row, row_keys)
                                    .map_err(ResidentSpaceRecordsError::from)?;
                                context.check()?;
                                let Some(candidate) = candidate else {
                                    return Ok(None);
                                };
                                if let Some(relevance) = relevance.as_deref_mut() {
                                    relevance.observe(id, &candidate);
                                }
                                exact_vector_score(vector, &candidate, threshold)
                            }
                        };
                        if let Some(work) = work.as_deref_mut() {
                            work.score_vector_row(score.is_some());
                        }
                        Ok(Some(score))
                    },
                )
            };
        let (lane_read, reads) = match share_end {
            Some(until) => match self.with_frame_reader_until(
                snapshot.txn,
                RECALL_FRAME_CACHE_BYTES,
                until,
                read_lane,
            ) {
                Some(read) => read,
                None => {
                    let outcome = VectorLaneOutcome {
                        path: lane.access.path(),
                        regime: match (rows, lane.access.regime()) {
                            (VectorRows::Scan, VectorRegime::OverMatches { .. }) => {
                                VectorRegime::ScanFiltered
                            }
                            (_, regime) => regime,
                        },
                        rows_visited: 0,
                        rows_scored: 0,
                        elapsed: started.elapsed(),
                        complete: false,
                        frame_decodes: 0,
                        frame_decode_time: Duration::ZERO,
                    };
                    return Ok((Vec::new(), outcome));
                }
            },
            None => self.with_frame_reader(snapshot.txn, RECALL_FRAME_CACHE_BYTES, read_lane),
        };
        let VectorPathRun {
            candidates,
            mut outcome,
        } = lane_read?;
        outcome.frame_decodes = reads.frame_decodes();
        outcome.frame_decode_time = reads.frame_decode_time();
        if let Some(work) = work {
            work.record_vector_reads(outcome.rows_visited(), reads);
        }
        Ok((candidates, outcome))
    }

    #[allow(clippy::too_many_arguments)]
    fn hydrate_recall<K, F>(
        &self,
        read: RecallRead<'_>,
        pipeline: &RecallPipeline<'_, '_>,
        overlay: Option<&RecallTxnOverlay>,
        selection: CoverageSelection,
        weights: &HashMap<MemoryId, RecallWeight>,
        promotions: &HashMap<MemoryId, occurrences::AssertionPromotion>,
        questions: &MatchedQuestions,
        keys: &mut RecallKeys<'_, K, F>,
        metrics: Option<&mut ExactRecallMetrics>,
    ) -> RecallResult<Vec<ResidentMemoryHit>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let RecallRead {
            context,
            snapshot,
            table,
            ..
        } = read;
        let started = metrics.is_some().then(Instant::now);
        let budget = pipeline.hydration;
        let count = selection.hits().len() as u64;
        let hydrated_bytes = selection.bytes_used();
        let mut hits = Vec::with_capacity(count as usize);
        let edge_limit = budget.fanout().min(pipeline.returned_edges);
        let mut edge_allowance = edge_limit;
        const EDGE_ENTRY_LIMIT: u64 = 16_384;
        let mut edge_entries_left = EDGE_ENTRY_LIMIT;
        for hit in selection.into_hits() {
            context.check()?;
            let id = hit.id();
            let edges = if pipeline.include_edges {
                context.check()?;
                let mut edges = list_memory_edges_from_checked(
                    snapshot.txn,
                    id,
                    None,
                    edge_allowance.max(1) as usize,
                    |error| QueryExecutionError::from(ResidentSpaceRecordsError::from(error)),
                    || {
                        context.check()?;
                        edge_entries_left = edge_entries_left.checked_sub(1).ok_or(
                            ResidentSpaceRecordsError::SearchBudget {
                                resource: "edge index entry",
                                limit: EDGE_ENTRY_LIMIT,
                            },
                        )?;
                        Ok(())
                    },
                )?;
                if let Some(overlay) = overlay {
                    let before = edges.rows.len();
                    edges.rows.retain(|(kind, peer, _)| {
                        !overlay.unlink_matches(id, *kind, *peer) && !overlay.is_tombstoned(*peer)
                    });
                    edges.total -= (before - edges.rows.len()) as u64;
                }
                edge_allowance = edge_allowance.checked_sub(edges.total).ok_or(
                    ResidentSpaceRecordsError::SearchBudget {
                        resource: "response edge",
                        limit: edge_limit,
                    },
                )?;
                for (offset, (_, peer, _)) in edges.rows.iter().enumerate() {
                    if offset % CHECKPOINT_INTERVAL == 0 {
                        context.check()?;
                    }
                    self.read_edge_peer(table, *peer)?;
                }
                if let Some(overlay) = overlay {
                    let added = overlay.apply_pending_edges(id, &mut edges.rows, |peer| {
                        let peer_is_live = if let Some((row, _)) = overlay.pending(peer) {
                            row.is_active() && !row.is_tombstoned()
                        } else {
                            let row = self.read_edge_peer(table, peer)?;
                            row.is_active() && !row.is_tombstoned()
                        };
                        if peer_is_live {
                            edge_allowance = edge_allowance.checked_sub(1).ok_or(
                                ResidentSpaceRecordsError::SearchBudget {
                                    resource: "response edge",
                                    limit: edge_limit,
                                },
                            )?;
                        }
                        Ok(peer_is_live)
                    })?;
                    edges.total += added;
                }
                context.check()?;
                Some(edges)
            } else {
                None
            };
            let weight = *weights
                .get(&id)
                .ok_or(QueryExecutionError::InvalidRecallPlan)?;
            let mut hit = hit.hydrate(edges, weight);
            if overlay.is_some_and(|overlay| overlay.encodes.contains_key(&id)) {
                hit.row_source = HitRowSource::Pending;
            }
            hit.publish_assertion(
                promotions
                    .get(&id)
                    .map(occurrences::AssertionPromotion::assertion),
            );
            if let Some(question) = questions.get(id) {
                hit.matched_question = self.matched_question(read, &hit.row, question, keys)?;
            }
            let source = match overlay.and_then(|overlay| overlay.encodes.get(&id)) {
                Some(pending) => pending.source_context.clone(),
                None => keys.source_context(read, &hit.row, Some(&hit.text))?,
            };
            if let Some(source) = source {
                hit.created_at = source.created_at().cloned();
                hit.attachments = source.attachments().to_vec();
            }
            for member in &mut hit.exchange {
                let member_id = member.memory_id;
                if member_id == id {
                    member.created_at = hit.created_at.clone();
                    member.attachments = hit.attachments.clone();
                } else {
                    if let Some(row) = self.read_memory_from(table, member_id)? {
                        if let Some(source) = keys.source_context(read, &row, Some(&member.text))? {
                            member.created_at = source.created_at().cloned();
                            member.attachments = source.attachments().to_vec();
                        }
                    }
                    member.assertion = promotions
                        .get(&member_id)
                        .map(occurrences::AssertionPromotion::assertion);
                }
            }
            hits.push(hit);
        }
        if let (Some(metrics), Some(start)) = (metrics, started) {
            let measured = observation(
                hits.len() as u64,
                count,
                hydrated_bytes,
                edge_limit - edge_allowance,
                start.elapsed(),
            );
            metrics.record(ObservedOperator::Hydrate, measured);
            metrics.hydration = Some(measured);
        }
        Ok(hits)
    }

    /// The admitted memory `memory` as the recall's question-level
    /// judgements read it: its row and text from `reader`, and the answered
    /// question that matched it. `None` when the read may not show it.
    fn admitted_memory<K, F>(
        &self,
        reader: &mut CoverageRead<'_, '_>,
        read: RecallRead<'_>,
        questions: &MatchedQuestions,
        memory: MemoryId,
        keys: &mut RecallKeys<'_, K, F>,
    ) -> RecallResult<Option<AdmittedMemory>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let Some((row, text)) = reader.judged(memory, keys)? else {
            return Ok(None);
        };
        let question = match questions.get(memory) {
            Some(question) => self.matched_question(read, &row, question, keys)?,
            None => None,
        };
        Ok(Some(AdmittedMemory {
            row,
            text,
            question,
        }))
    }

    /// Reads the stored answered question `question` of the hit's memory. `None`
    /// when it is no longer one of the memory's questions or the caller's keys
    /// cannot open it.
    fn matched_question<K, F>(
        &self,
        read: RecallRead<'_>,
        row: &MemoryMetadata,
        question: StatementId,
        keys: &mut RecallKeys<'_, K, F>,
    ) -> RecallResult<Option<MatchedQuestion>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let subject = row.subject();
        let subject_keys = keys.for_subject(read.context, subject)?;
        let stored = match brain_metadata::source_hype_question(
            read.snapshot.txn,
            self.identity(),
            RowScope::new(self.records.namespace, self.identity().space()),
            row.memory_id(),
            question,
            subject,
            subject_keys,
        ) {
            Ok(stored) => stored,
            Err(brain_metadata::SpaceDerivationError::Seal(
                MentionKeyError::NoSubjectKey
                | MentionKeyError::NoSpaceKey
                | MentionKeyError::Unreadable
                | MentionKeyError::VariantMismatch,
            )) => None,
            Err(error) => {
                return Err(ResidentSpaceRecordsError::SearchIndex(error.to_string()).into())
            }
        };
        Ok(stored.map(|(ordinal, document)| {
            let range = document.span().byte_range();
            MatchedQuestion {
                ordinal,
                source: MatchedQuestionSourceWire::Hyde,
                text: document.text().to_owned(),
                answer_range: InspectTextRangeWire {
                    start: range.start,
                    end: range.end,
                },
            }
        }))
    }

    /// Label surfaced memories with at most [`TRACE_TEXT_BYTES`] of text.
    /// Use the hydrated text for hits and the pinned snapshot for other
    /// candidates. Unreturned payload reads share a byte allowance. A memory
    /// is read at most once across the [`TRACE_SAMPLE`] candidates per lane.
    fn label_trace_candidates<K, F>(
        &self,
        read: RecallRead<'_>,
        overlay: Option<&RecallTxnOverlay>,
        keys: &mut RecallKeys<'_, K, F>,
        hits: &[ResidentMemoryHit],
        metrics: &mut ExactRecallMetrics,
        mut text_bytes_left: u64,
    ) -> RecallResult<()>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let returned: HashMap<MemoryId, &str> = hits
            .iter()
            .map(|hit| (hit.row.memory_id(), hit.text.as_str()))
            .collect();
        let mut labelled: HashMap<MemoryId, Option<String>> = HashMap::new();
        let lanes = [
            metrics.lexical.as_mut(),
            metrics.semantic.as_mut(),
            metrics.graph.as_mut(),
        ];
        for lane in lanes.into_iter().flatten() {
            for candidate in &mut lane.candidates {
                let RankedItemId::Memory(id) = candidate.id else {
                    continue;
                };
                let text = match labelled.get(&id) {
                    Some(text) => text.clone(),
                    None => {
                        let text = match returned.get(&id) {
                            Some(text) => Some(trace_text(text)),
                            None => {
                                self.read_trace_text(read, overlay, keys, id, &mut text_bytes_left)?
                            }
                        };
                        labelled.insert(id, text.clone());
                        text
                    }
                };
                candidate.snippet = text;
            }
        }
        Ok(())
    }

    /// The text of a memory no hit returned, cut to [`TRACE_TEXT_BYTES`];
    /// `None` when the memory is inactive or its text exceeds the remaining allowance.
    fn read_trace_text<K, F>(
        &self,
        read: RecallRead<'_>,
        overlay: Option<&RecallTxnOverlay>,
        keys: &mut RecallKeys<'_, K, F>,
        id: MemoryId,
        text_bytes_left: &mut u64,
    ) -> RecallResult<Option<String>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        read.context.check()?;
        if overlay.is_some_and(|overlay| overlay.is_tombstoned(id)) {
            return Ok(None);
        }
        if let Some((_, text)) = overlay.and_then(|overlay| overlay.pending(id)) {
            return Ok(Some(trace_text(text)));
        }
        let Some(row) = read.ranked_memory(id)? else {
            return Ok(None);
        };
        let Some(remaining) = text_bytes_left.checked_sub(u64::from(row.text_size)) else {
            return Ok(None);
        };
        *text_bytes_left = remaining;
        let row_keys = keys.for_subject(read.context, row.subject())?;
        Ok(self
            .read_text(read.snapshot.txn, &row, row_keys)?
            .map(|text| trace_text(&text)))
    }
}

/// `text` cut to at most [`TRACE_TEXT_BYTES`], on a character boundary.
fn trace_text(text: &str) -> String {
    let mut end = text.len().min(TRACE_TEXT_BYTES);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text[..end].to_owned()
}

fn memory_lexical_source(provenance: &MemoryLexicalProvenance) -> &'static str {
    use super::postings::LexicalCoverageRefusal as Frontier;
    use MemoryLexicalFallback as Fallback;

    match provenance {
        MemoryLexicalProvenance::Partitioned { .. } => "partitioned",
        MemoryLexicalProvenance::Native(reason) => match reason {
            Fallback::NoReader => "no_reader",
            Fallback::SearchFailed => "search_failed",
            Fallback::QueryRejected => "query_rejected",
            Fallback::SearchTimedOut => "search_timed_out",
            Fallback::UnprovenFrontier => "unproven_frontier",
            Fallback::RecordsFrontierUnavailable => "records_frontier_unavailable",
            Fallback::Frontier(Frontier::WrongGeneration) => "wrong_generation",
            Fallback::Frontier(Frontier::AheadOfRecords) => "ahead_of_records",
            Fallback::Frontier(Frontier::Regressed) => "regressed_frontier",
            Fallback::MalformedHits => "malformed_hits",
            Fallback::InconsistentCoveredHit => "inconsistent_covered_hit",
            Fallback::ShortlistLimit => "shortlist_limit",
            Fallback::MissingCoveredMatch => "missing_covered_match",
        },
    }
}

fn slot_resolution<T, U>(
    slot: &SlotResolution<T>,
    project: impl FnOnce(&T) -> U,
) -> RecallTraceSlotResolution<U> {
    match slot {
        SlotResolution::Unknown => RecallTraceSlotResolution::Unknown,
        SlotResolution::Ambiguous(values) => RecallTraceSlotResolution::Ambiguous {
            matches: values.len() as u64,
        },
        SlotResolution::Resolved(value) => RecallTraceSlotResolution::Resolved {
            value: project(value),
        },
    }
}

/// The relation slot as the trace reports it: one sense resolved, several
/// as their candidates.
fn relation_resolution(slots: &RecallSlots) -> SlotResolution<PredicateId> {
    match slots.relation().map(RelationSlot::senses) {
        None | Some([]) => SlotResolution::Unknown,
        Some([sense]) => SlotResolution::Resolved(*sense),
        Some(senses) => SlotResolution::Ambiguous(senses.to_vec()),
    }
}

fn record_slots(trace: &mut RecallTraceSink, slots: &RecallSlots) {
    if slots.status() == RecallSlotStatus::Unbound {
        return;
    }
    for (index, operand) in slots.subjects().iter().enumerate() {
        let direction = match operand.direction() {
            Some(TraversalDirection::Outgoing) => Some(EdgeDirectionWire::Outgoing),
            Some(TraversalDirection::Incoming) => Some(EdgeDirectionWire::Incoming),
            Some(TraversalDirection::Both) | None => None,
        };
        trace.record(TraceRow::Slot(RecallTraceSlot::Subject {
            operand: index as u32,
            direction,
            resolution: slot_resolution(operand.entity(), |id| {
                RecallTraceSlotEntity(id.to_bytes())
            }),
        }));
    }
    trace.record(TraceRow::Slot(RecallTraceSlot::Relation {
        resolution: slot_resolution(&relation_resolution(slots), |id| id.raw()),
    }));
    trace.record(TraceRow::Slot(RecallTraceSlot::AnswerType {
        resolution: slot_resolution(slots.answer_type(), |kind| match kind {
            AnswerTypeCandidate::EntityType(id) => id.raw(),
            AnswerTypeCandidate::Hierarchy(id) => id.raw(),
        }),
    }));
    trace.record(TraceRow::Slot(RecallTraceSlot::Time {
        resolution: slot_resolution(slots.time(), |time| TraceTimeBounds {
            from_unix_nanos: time.event_from_unix_nanos,
            until_unix_nanos: time.record_as_of_unix_nanos,
        }),
    }));
    let resolution = match AggregateOperator::plan(slots) {
        Some(_) => RecallTraceSlotResolution::Resolved {
            value: WantWire::Set,
        },
        None => RecallTraceSlotResolution::Unknown,
    };
    trace.record(TraceRow::Slot(RecallTraceSlot::Shape { resolution }));
}

fn record_work(
    trace: &mut RecallTraceSink,
    lane: RecallTraceLane,
    work: RecallTraceWork,
    ceiling: u64,
    consumed: u64,
    first_stop: Option<RecallTraceStop>,
) {
    trace.record(TraceRow::Lane(RecallTraceLaneBudget {
        lexical_fallback: None,
        lane,
        statement_bucket: None,
        backend: None,
        work,
        ceiling,
        consumed,
        first_stop,
    }));
}

fn record_raw_ranks(
    trace: &mut RecallTraceSink,
    lane: RecallTraceLane,
    items: &[RankedItem],
    lexical: Option<&MemoryLexicalProvenance>,
) {
    const SAMPLE: usize = 6;
    for item in items.iter().take(SAMPLE) {
        if let RankedItemId::Memory(id) = item.id {
            trace.record(TraceRow::Rank(RecallTraceRanks {
                backend: lexical.map(|provenance| match provenance {
                    MemoryLexicalProvenance::Partitioned { tantivy_ranks, .. }
                        if tantivy_ranks.contains(&item.rank) =>
                    {
                        TraceReadBackend::Tantivy
                    }
                    _ => TraceReadBackend::NativePostings,
                }),
                memory_id: id.raw(),
                lane: Some(lane),
                raw_rank: Some(item.rank),
                fused_rank: None,
                weighted_rank: None,
            }));
        }
    }
    omit_ranks(trace, items.len(), SAMPLE);
}

#[derive(Clone, Copy)]
enum RankStage {
    Fused,
    Weighted,
}

fn record_fused_ranks(trace: &mut RecallTraceSink, items: &[FusedItem], stage: RankStage) {
    const SAMPLE: usize = 12;
    trace.record(TraceRow::Executed(RecallTraceStage::Ranks));
    for (at, item) in items.iter().take(SAMPLE).enumerate() {
        if let RankedItemId::Memory(id) = item.id {
            let rank = Some(at as u32 + 1);
            let (fused_rank, weighted_rank) = match stage {
                RankStage::Fused => (rank, None),
                RankStage::Weighted => (None, rank),
            };
            trace.record(TraceRow::Rank(RecallTraceRanks {
                backend: None,
                memory_id: id.raw(),
                lane: None,
                raw_rank: None,
                fused_rank,
                weighted_rank,
            }));
        }
    }
    omit_ranks(trace, items.len(), SAMPLE);
}

fn omit_ranks(trace: &mut RecallTraceSink, observed: usize, sampled: usize) {
    if observed > sampled {
        trace.record(TraceRow::Omitted {
            stage: RecallTraceStage::Ranks,
            observed: (observed - sampled) as u64,
        });
    }
}

/// The candidate reads of one recall phase: rows from its memory table or
/// the transaction's pending writes, weights from its weigher, and
/// `DerivedFrom` edges from its snapshot.
struct SnapshotReads<'r> {
    read: RecallRead<'r>,
    weigher: &'r RecallWeigher<'r>,
    overlay: Option<&'r RecallTxnOverlay>,
    edges: DerivedFromReads<'r>,
    /// The statements the recall's statement and reverse lanes matched, per
    /// memory.
    matched: &'r HashMap<MemoryId, Vec<StatementId>>,
}

impl CandidateReads for SnapshotReads<'_> {
    fn weigh(&mut self, memory: MemoryId) -> RecallResult<Option<(RecallWeight, MemoryKind)>> {
        let committed;
        let (row, pending) = match self.overlay.and_then(|overlay| overlay.pending(memory)) {
            Some((row, _)) => (row, true),
            None => {
                committed = self
                    .read
                    .ranked_memory(memory)?
                    .ok_or(ResidentSpaceRecordsError::RankedMemoryMissing)?;
                (&committed, false)
            }
        };
        let Some(weight) = self.weigher.weigh(row, pending)? else {
            return Ok(None);
        };
        let kind = row.kind().map_err(|error| {
            ResidentSpaceRecordsError::SearchIndex(format!("memory {memory:?}: {error}"))
        })?;
        Ok(Some((weight, kind)))
    }

    fn evidence(&mut self, memory: MemoryId, weight: RecallWeight) -> RecallResult<RecallWeight> {
        if self
            .overlay
            .is_some_and(|overlay| overlay.pending(memory).is_some())
        {
            return Ok(weight);
        }
        let matched = self.matched.get(&memory).map_or(&[][..], Vec::as_slice);
        self.weigher.with_evidence(weight, memory, matched)
    }

    fn sources(&mut self, summary: MemoryId) -> RecallResult<Option<Vec<MemoryId>>> {
        self.edges.sources(summary)
    }

    fn successions(
        &mut self,
        ranked: &[MemoryId],
        page: usize,
    ) -> RecallResult<succession::Successions> {
        let overlay = self.overlay;
        let context = self.read.context;
        read_successions(
            self.weigher,
            self.matched,
            ranked,
            page,
            |memory| overlay.is_some_and(|overlay| overlay.pending(memory).is_some()),
            || Ok(context.check()?),
        )
    }

    fn check(&mut self) -> RecallResult<()> {
        Ok(self.read.context.check()?)
    }
}

/// The successions among `ranked`, every candidate with the weighed ones
/// first in weighted order: the cells of every statement `matched` holds for
/// a candidate are asked; the claims of every committed hit among the first
/// `page` are read, and a memory whose claim in an asked cell is retired is
/// succeeded by each candidate holding that cell's current claim. Each
/// current claim `matched` holds for a candidate brings its history: the
/// candidates evidencing the claims it displaced, newest first.
fn read_successions(
    weigher: &RecallWeigher<'_>,
    matched: &HashMap<MemoryId, Vec<StatementId>>,
    ranked: &[MemoryId],
    page: usize,
    pending: impl Fn(MemoryId) -> bool,
    mut check: impl FnMut() -> RecallResult<()>,
) -> RecallResult<succession::Successions> {
    let mut evidence = succession::SuccessionEvidence::default();
    let candidates: HashSet<MemoryId> = ranked.iter().copied().collect();
    let mut history = Vec::new();
    let mut traced = HashSet::new();
    for (at, (memory, statements)) in matched.iter().enumerate() {
        if at.is_multiple_of(CHECKPOINT_INTERVAL) {
            check()?;
        }
        if !candidates.contains(memory) {
            continue;
        }
        for &statement in statements {
            let statement = statement.to_bytes();
            let Some(claim) = weigher.cell_claim(&statement)? else {
                continue;
            };
            evidence.ask(claim.cell());
            evidence.hold(*memory, claim);
            if claim.is_current() && traced.insert(statement) {
                for earlier in weigher.displaced_evidence(&statement)? {
                    if earlier != *memory && candidates.contains(&earlier) {
                        history.push((*memory, earlier));
                    }
                }
            }
        }
    }
    let mut page_claims = Vec::new();
    for &memory in ranked.iter().take(page) {
        check()?;
        if pending(memory) {
            continue;
        }
        for claim in weigher.cell_claims(memory)? {
            page_claims.push((memory, claim));
        }
    }
    // A recall that matched no statement (its statement lanes were not
    // admitted or found none) asks the cells two or more of its page hits
    // state claims in: the page itself shows which value is in question.
    if evidence.is_empty() {
        let mut stating: HashMap<succession::Cell, HashSet<MemoryId>> = HashMap::new();
        for (memory, claim) in &page_claims {
            stating.entry(claim.cell()).or_default().insert(*memory);
        }
        for (cell, memories) in stating {
            if memories.len() > 1 {
                evidence.ask(cell);
            }
        }
        if evidence.is_empty() {
            return Ok(succession::Successions::new(Vec::new(), history));
        }
    }
    for (memory, claim) in page_claims {
        evidence.hold(memory, claim);
    }
    Ok(succession::Successions::new(evidence.pairs(), history))
}

/// Orders weighed hits by weighted score, highest first; ties keep their
/// fused order.
fn order_weighted(items: &mut [FusedItem]) {
    items.sort_by(|left, right| right.fused_score.total_cmp(&left.fused_score));
}

pub struct ExactVectorPeers {
    pub hits: Vec<(MemoryId, f32)>,
    pub rows_visited: u64,
    pub incomplete: bool,
}

#[derive(Clone, Copy, PartialEq)]
struct VectorPeer {
    id: MemoryId,
    score: f32,
}

impl Eq for VectorPeer {}

impl Ord for VectorPeer {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.id.cmp(&self.id))
    }
}

impl PartialOrd for VectorPeer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl ResidentSpaceRead {
    /// The configured restore window for this read's generation.
    pub fn recall_forget_grace(&self) -> ForgetGrace {
        self.resident.records.db.forget_grace()
    }

    /// Visit and rank exact-space vector peers in the caller's pinned snapshot.
    /// Mark the result incomplete when the space exceeds the row budget.
    /// The budget counts even rows excluded from scoring.
    pub fn exact_vector_peers(
        &self,
        txn: &redb::ReadTransaction,
        seed: &MemoryMetadata,
        keys: &dyn SubjectDataKeys,
        deadline: &QueryDeadline,
        limits: (u64, usize, f32),
        eligible: impl Fn(&MemoryMetadata) -> RecallResult<bool>,
    ) -> Result<ExactVectorPeers, QueryExecutionError> {
        let (row_budget, limit, min_score) = limits;
        let generation = self.identity();
        let scope = RowScope::new(seed.namespace(), generation.space());
        PublishedSpaceRecords::require_snapshot_owner(txn, generation)
            .map_err(ResidentSpaceRecordsError::from)?;
        deadline.check()?;
        let table = txn
            .open_table(MEMORIES_TABLE)
            .map_err(ResidentSpaceRecordsError::from)?;
        let memories =
            MemoryRead::open(txn, scope, None).map_err(ResidentSpaceRecordsError::from)?;
        let incomplete = table.len().map_err(ResidentSpaceRecordsError::from)? > row_budget;
        let (result, _) = self.with_frame_reader(txn, RECALL_FRAME_CACHE_BYTES, |reader| {
            deadline.check()?;
            let Some(vector) = reader
                .read(seed, keys)
                .map_err(ResidentSpaceRecordsError::from)?
            else {
                deadline.check()?;
                return Ok(ExactVectorPeers {
                    hits: Vec::new(),
                    rows_visited: 0,
                    incomplete,
                });
            };
            let mut candidates = BinaryHeap::new();
            let visited = visit_exact_vector_rows(
                &table,
                row_budget,
                || Ok(deadline.check()?),
                |id, row| {
                    if id != row.memory_id() {
                        return Err(ResidentSpaceRecordsError::MemoryKeyMismatch.into());
                    }
                    if id.namespace() != scope.namespace()
                        || row.namespace() != scope.namespace()
                        || row.space_id() != scope.space()
                    {
                        return Err(ResidentSpaceRecordsError::MemoryOwnerMismatch.into());
                    }
                    let Some(row) = memories
                        .recheck(id, row, false)
                        .map_err(ResidentSpaceRecordsError::from)?
                    else {
                        return Ok(());
                    };
                    if id == seed.memory_id()
                        || row.superseded_by().is_some()
                        || row.embedding_model_fp != seed.embedding_model_fp
                        || !eligible(&row)?
                    {
                        return Ok(());
                    }
                    let candidate = reader
                        .read(&row, keys)
                        .map_err(ResidentSpaceRecordsError::from)?;
                    deadline.check()?;
                    if let Some(candidate) = candidate {
                        if let Some(score) = exact_vector_score(&vector, &candidate, min_score) {
                            let peer = Reverse(VectorPeer { id, score });
                            if candidates.len() < limit {
                                candidates.push(peer);
                            } else if let Some(mut worst) = candidates.peek_mut() {
                                if peer < *worst {
                                    *worst = peer;
                                }
                            }
                        }
                    }
                    Ok(())
                },
            )?;
            let hits = candidates
                .into_sorted_vec()
                .into_iter()
                .map(|Reverse(peer)| (peer.id, peer.score))
                .collect();
            deadline.check()?;
            Ok(ExactVectorPeers {
                hits,
                rows_visited: visited,
                incomplete,
            })
        });
        result
    }
}

/// Visit at most the admitted row budget, including rows rejected before scoring.
fn visit_exact_vector_rows(
    table: &MemoryTable,
    row_budget: u64,
    checkpoint: impl Fn() -> RecallResult<()>,
    mut visit: impl FnMut(MemoryId, &MemoryMetadata) -> RecallResult<()>,
) -> RecallResult<u64> {
    let mut visited = 0;
    for entry in table
        .iter()
        .map_err(ResidentSpaceRecordsError::from)?
        .take(row_budget as usize)
    {
        if visited % CHECKPOINT_INTERVAL as u64 == 0 {
            checkpoint()?;
        }
        let (id, value) = entry.map_err(ResidentSpaceRecordsError::from)?;
        visit(MemoryId::from_be_bytes(id.value()), &value.value())?;
        visited += 1;
    }
    checkpoint()?;
    Ok(visited)
}

/// The snapshot rows covered by a validated vector path.
#[derive(Clone, Copy)]
enum VectorRows<'a, M = VectorFacetMembers<'a>> {
    Scan,
    Matches {
        members: M,
    },
    Ann {
        graph: &'a AnnGraph,
        ef: NonZeroUsize,
    },
    Prepared(&'a PreparedVectorLane),
}

#[derive(Clone, Copy)]
enum VectorFacetMembers<'a> {
    Materialized(&'a [MemoryId]),
    Entity(&'a EntityFacetReader<'a>),
}

impl<'a> VectorRows<'a, MatchFacet> {
    /// Validates the inline rows or reserves the IVF lane for a prepared probe.
    fn validate(
        access: VectorAccess,
        facet: Option<super::FacetPredicate>,
        pin: Option<&'a PinnedAnn>,
    ) -> RecallResult<Option<Self>> {
        let invalid = QueryExecutionError::InvalidRecallPlan;
        let rows = match (access.regime(), access.path()) {
            (VectorRegime::OverMatches { .. }, VectorPath::Exact | VectorPath::ExactBounded) => {
                Self::Matches {
                    members: facet.ok_or(invalid)?.facet(),
                }
            }
            (
                VectorRegime::Unfiltered | VectorRegime::ScanFiltered,
                VectorPath::Exact | VectorPath::ExactBounded,
            ) => Self::Scan,
            (
                VectorRegime::Unfiltered
                | VectorRegime::ScanFiltered
                | VectorRegime::Deepened { extra_round: false },
                VectorPath::Ann { ef },
            ) => {
                let graph = pin.and_then(PinnedAnn::graph).ok_or(invalid)?;
                Self::Ann { graph, ef }
            }
            (
                VectorRegime::Unfiltered
                | VectorRegime::Deepened { .. }
                | VectorRegime::MatchAware { .. },
                VectorPath::Ivf { .. },
            ) => return Ok(None),
            _ => return Err(invalid),
        };
        Ok(Some(rows))
    }
}

impl VectorRows<'_> {
    fn estimated_visits(self, table: &MemoryTable) -> RecallResult<u64> {
        Ok(match self {
            Self::Scan => table.len().map_err(ResidentSpaceRecordsError::from)?,
            Self::Matches { members } => match members {
                VectorFacetMembers::Materialized(ids) => ids.len() as u64,
                VectorFacetMembers::Entity(reader) => {
                    reader.total().map_err(ResidentSpaceRecordsError::from)?
                }
            },
            Self::Ann { ef, .. } => ef.get() as u64,
            Self::Prepared(lane) => lane.candidates().len() as u64,
        })
    }
}

/// The vector lane's planned path with what carrying it out needs.
#[derive(Clone, Copy)]
struct VectorPathPlan<'a> {
    access: VectorAccess,
    /// When the share starts; `None` starts it with the path.
    share_from: Option<Instant>,
    rows: VectorRows<'a>,
    query: &'a [f32; VECTOR_DIM],
    /// Candidates the lane keeps, best first by score.
    keep: usize,
}

/// One carried-out vector path: its best candidates, unordered, and what it read.
struct VectorPathRun {
    candidates: Vec<RankedItem>,
    outcome: VectorLaneOutcome,
}

/// Scores rows from the snapshot, visiting the scan and match set in key order.
/// `score` returns `None` for an unscored row and `Some(None)` for a discarded score.
/// Inline paths stop at their share measured from `share_from` when supplied. The prepared
/// probe bounds candidate discovery by its share. Its returned candidates are re-read and
/// scored under the request deadline, even when the probe returned a partial result.
/// The lane keeps its `keep` best candidates, compacting at twice that bound.
fn run_vector_path(
    plan: VectorPathPlan<'_>,
    table: &MemoryTable,
    mut checkpoint: impl FnMut() -> RecallResult<()>,
    mut score: impl FnMut(MemoryId, &MemoryMetadata) -> RecallResult<Option<Option<f32>>>,
) -> RecallResult<VectorPathRun> {
    let started = Instant::now();
    let (stop_at, mut complete) = match plan.rows {
        VectorRows::Prepared(lane) => (None, lane.outcome().complete()),
        _ => (
            plan.access
                .share()
                .and_then(|share| plan.share_from.unwrap_or(started).checked_add(share)),
            true,
        ),
    };
    let mut candidates = Vec::new();
    let mut rows_visited = 0_u64;
    let mut rows_scored = 0_u64;
    let mut visit = |id: MemoryId,
                     scanned: Option<redb::AccessGuard<'_, MemoryMetadata>>|
     -> RecallResult<bool> {
        // The share ends before the request deadline, so a lane past its share stops and
        // answers partially rather than letting the deadline interrupt the recall. It is
        // read before every row, so the lane overruns its share by at most one row.
        if stop_at.is_some_and(|end| Instant::now() >= end) {
            complete = false;
            return Ok(false);
        }
        if rows_visited.is_multiple_of(CHECKPOINT_INTERVAL as u64) {
            checkpoint()?;
        }
        let row = match scanned {
            Some(row) => Some(row),
            None => table
                .get(id.to_be_bytes())
                .map_err(ResidentSpaceRecordsError::from)?,
        };
        if row.is_some() || matches!(plan.rows, VectorRows::Matches { .. }) {
            rows_visited += 1;
        }
        let Some(row) = row else {
            return Ok(true);
        };
        if let Some(retained) = score(id, &row.value())? {
            rows_scored += 1;
            if let Some(score) = retained {
                candidates.push(ranked(id, score));
                if candidates.len() >= plan.keep.saturating_mul(2).max(1) {
                    keep_best(&mut candidates, plan.keep);
                }
            }
        }
        Ok(true)
    };
    match plan.rows {
        VectorRows::Scan => {
            for entry in table.iter().map_err(ResidentSpaceRecordsError::from)? {
                let (key, value) = entry.map_err(ResidentSpaceRecordsError::from)?;
                if !visit(MemoryId::from_be_bytes(key.value()), Some(value))? {
                    break;
                }
            }
        }
        VectorRows::Matches { members } => match members {
            VectorFacetMembers::Materialized(ids) => {
                for &id in ids {
                    if !visit(id, None)? {
                        break;
                    }
                }
            }
            VectorFacetMembers::Entity(reader) => {
                let members = reader
                    .members_after(None)
                    .map_err(ResidentSpaceRecordsError::from)?;
                for id in members {
                    if !visit(id.map_err(ResidentSpaceRecordsError::from)?, None)? {
                        break;
                    }
                }
            }
        },
        VectorRows::Ann { graph, ef } => {
            for id in graph.probe(plan.query, ef) {
                if !visit(id, None)? {
                    break;
                }
            }
        }
        VectorRows::Prepared(lane) => {
            for &(id, _) in lane.candidates() {
                if !visit(id, None)? {
                    break;
                }
            }
        }
    }
    keep_best(&mut candidates, plan.keep);
    Ok(VectorPathRun {
        candidates,
        outcome: VectorLaneOutcome {
            path: plan.access.path(),
            regime: match (plan.rows, plan.access.regime()) {
                (VectorRows::Scan, VectorRegime::OverMatches { .. }) => VectorRegime::ScanFiltered,
                (_, regime) => regime,
            },
            rows_visited,
            rows_scored,
            elapsed: started.elapsed(),
            complete: complete && !plan.access.capped_by_share(),
            frame_decodes: 0,
            frame_decode_time: Duration::ZERO,
        },
    })
}

fn exact_vector_score(
    query: &[f32; VECTOR_DIM],
    candidate: &[f32; VECTOR_DIM],
    threshold: f32,
) -> Option<f32> {
    vector_score(crate::vsa::cosine(query, candidate), threshold)
}

/// The lane's score for a row whose cosine similarity to the cue is `similarity`: kept when
/// finite, positive and at least `threshold`, capped at one.
fn vector_score(similarity: f32, threshold: f32) -> Option<f32> {
    (similarity.is_finite() && similarity > 0.0 && similarity >= threshold)
        .then(|| similarity.min(1.0))
}

pub fn ranked(id: MemoryId, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Memory(id),
        rank: 0,
        score,
        snippet: None,
    }
}

fn order_lane(items: &mut [RankedItem]) {
    items.sort_unstable_by(lane_order);
    for (index, item) in items.iter_mut().enumerate() {
        item.rank = index as u32 + 1;
    }
}

/// Best score first; equal scores in id order.
fn lane_order(left: &RankedItem, right: &RankedItem) -> std::cmp::Ordering {
    right
        .score
        .total_cmp(&left.score)
        .then_with(|| ranked_id_order(left.id, right.id))
}

/// Keeps the `ceiling` best items of a lane, in no particular order, and
/// returns how many it dropped. Linear in the items held.
pub fn keep_best(items: &mut Vec<RankedItem>, ceiling: usize) -> u64 {
    if items.len() <= ceiling {
        return 0;
    }
    let dropped = items.len() - ceiling;
    if let Some(last) = ceiling.checked_sub(1) {
        items.select_nth_unstable_by(last, lane_order);
    }
    items.truncate(ceiling);
    dropped as u64
}

fn ranked_id_order(left: RankedItemId, right: RankedItemId) -> std::cmp::Ordering {
    match (left, right) {
        (RankedItemId::Memory(a), RankedItemId::Memory(b)) => a.cmp(&b),
        (RankedItemId::Memory(_), _) => std::cmp::Ordering::Less,
        (_, RankedItemId::Memory(_)) => std::cmp::Ordering::Greater,
        (RankedItemId::Statement(a), RankedItemId::Statement(b)) => a.cmp(&b),
        (RankedItemId::Statement(_), _) => std::cmp::Ordering::Less,
        (_, RankedItemId::Statement(_)) => std::cmp::Ordering::Greater,
        (RankedItemId::Entity(a), RankedItemId::Entity(b)) => a.cmp(&b),
        (RankedItemId::Entity(_), RankedItemId::Relation(_)) => std::cmp::Ordering::Less,
        (RankedItemId::Relation(_), RankedItemId::Entity(_)) => std::cmp::Ordering::Greater,
        (RankedItemId::Relation(a), RankedItemId::Relation(b)) => a.cmp(&b),
    }
}

fn memory_id_for_hydration(id: RankedItemId) -> RecallResult<MemoryId> {
    match id {
        RankedItemId::Memory(id) => Ok(id),
        _ => Err(QueryExecutionError::InvalidRecallPlan),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{EntityId, MemoryId, SpaceId};
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use std::num::{NonZeroU32, NonZeroUsize};

    /// A trace candidate's text keeps whole characters and never exceeds the bound.
    #[test]
    fn trace_text_cuts_on_a_character_boundary() {
        assert_eq!(trace_text("orchard"), "orchard");
        let ascii = "a".repeat(TRACE_TEXT_BYTES + 10);
        assert_eq!(trace_text(&ascii).len(), TRACE_TEXT_BYTES);
        let wide = format!("{}é", "a".repeat(TRACE_TEXT_BYTES - 1));
        let cut = trace_text(&wide);
        assert_eq!(cut, "a".repeat(TRACE_TEXT_BYTES - 1));
    }

    fn physical_scope() -> (crate::query::BoundQuery, crate::query::QueryScope) {
        let namespace = NamespaceUuid::allocate();
        let identity = SpaceIdentity::new(
            namespace,
            SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(2),
        )
        .expect("valid identity");
        let scope = crate::query::QueryScope::from_authorized(identity);
        let bound = crate::query::BoundQuery::new(
            scope,
            Some("cue"),
            Some(VECTOR_DIM),
            RowPredicateSummary::Unfiltered,
            8,
            Instant::now() + Duration::from_secs(60),
        )
        .expect("valid query");
        (bound, scope)
    }

    fn plan_leaf(
        bound: &crate::query::BoundQuery,
        scope: crate::query::QueryScope,
        strategy: AccessStrategy,
    ) -> PhysicalPlan {
        let budget = match strategy {
            AccessStrategy::GenerationPostings => OperatorBudget::new(u64::MAX, 100, 100, 100),
            _ => OperatorBudget::new(100, 100, 100, 100),
        };
        PhysicalPlan::leaf(
            bound,
            scope,
            strategy,
            budget,
            crate::query::Estimate::Unknown,
        )
        .expect("valid leaf")
    }

    fn production_shape(ranked: PhysicalPlan) -> PhysicalPlan {
        let budget = OperatorBudget::new(500, 500, 500, 500);
        let limited = PhysicalPlan::unary(
            ranked,
            UnaryOperator::Limit(NonZeroUsize::new(8).unwrap()),
            budget,
            crate::query::Estimate::Unknown,
        )
        .unwrap();
        PhysicalPlan::unary(
            limited,
            UnaryOperator::Hydrate {
                include_edges: false,
            },
            budget,
            crate::query::Estimate::Unknown,
        )
        .unwrap()
    }

    fn recall_inputs() -> ExactRecallInputs<'static> {
        ExactRecallInputs::new("cue", Some(([3; 16], &[0.0; VECTOR_DIM])), 0.0)
    }

    #[test]
    fn overlay_recall_entry_limit_refuses() {
        let mut inputs = recall_inputs();
        for id in 0..TXN_OVERLAY_ENTRIES {
            inputs
                .overlay_tombstone(MemoryId::from_raw(id as u128 + 1))
                .unwrap();
        }
        assert!(
            matches!(inputs.overlay_tombstone(MemoryId::from_raw(9000)), Err(QueryExecutionError::Records(ResidentSpaceRecordsError::SearchBudget { resource: "txn overlay entry", limit })) if limit == TXN_OVERLAY_ENTRIES as u64)
        );
    }

    #[test]
    fn overlay_inputs_store_encode_link_unlink_tombstone() {
        let mut inputs = recall_inputs();
        let source = MemoryId::from_raw(1);
        let target = MemoryId::from_raw(2);
        let metadata = MemoryMetadata::new_active(
            source,
            brain_core::NamespaceId::from(1),
            SpaceId(uuid::Uuid::from_u128(1)),
            brain_core::SessionId::NONE,
            source.slot(),
            source.version(),
            None,
            brain_core::TrustTier::Observed,
            brain_core::MemoryKind::Episodic,
            [3; 16],
            0.5,
            4,
            1,
        );
        inputs
            .overlay_encode(
                metadata,
                "cue text".into(),
                [0.0; VECTOR_DIM],
                Vec::new(),
                None,
            )
            .unwrap();
        inputs
            .overlay_link(source, brain_core::EdgeKind::References, target, 1.0)
            .unwrap();
        inputs
            .overlay_unlink(source, brain_core::EdgeKind::References, target)
            .unwrap();
        inputs.overlay_tombstone(target).unwrap();
        let overlay = inputs.overlay.expect("overlay attached");
        assert!(overlay.edges_at(source).is_empty());
        assert!(overlay.edges_at(target).is_empty());
        assert_eq!(overlay.entries, 4);
        assert!(overlay.encodes[&source].terms.contains_key("cue"));
        assert!(overlay
            .unlinks
            .contains(&(source, brain_core::EdgeKind::References, target)));
        assert!(overlay.tombstones.contains(&target));
        assert!(overlay.encodes.contains_key(&source));
    }

    fn id(raw: u128) -> MemoryId {
        MemoryId::from_raw(raw)
    }

    fn committed_row(
        kind: EdgeKind,
        peer: MemoryId,
        weight: f32,
    ) -> (EdgeKind, MemoryId, EdgeData) {
        (
            kind,
            peer,
            EdgeData::new(weight, edge_origin::EXPLICIT, edge_derived_by::CLIENT, 7),
        )
    }

    #[test]
    fn pending_symmetric_link_is_listed_from_both_endpoints() {
        for (kind, weight) in [(EdgeKind::SimilarTo, 0.6), (EdgeKind::Contradicts, -0.4)] {
            let mut inputs = recall_inputs();
            inputs.overlay_link(id(1), kind, id(2), weight).unwrap();
            assert_eq!(inputs.pending_edges_from(id(1)), [(kind, id(2), weight)]);
            assert_eq!(inputs.pending_edges_from(id(2)), [(kind, id(1), weight)]);
            let overlay = inputs.overlay.as_ref().unwrap();
            let mut rows = Vec::new();
            let added = overlay
                .apply_pending_edges(id(2), &mut rows, |_| Ok(true))
                .unwrap();
            assert_eq!(added, 1);
            assert_eq!(rows.len(), 1);
            assert_eq!(
                (rows[0].0, rows[0].1, rows[0].2.weight),
                (kind, id(1), weight)
            );
        }
    }

    #[test]
    fn pending_asymmetric_link_is_not_listed_from_target() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_link(id(1), EdgeKind::Caused, id(2), 0.5)
            .unwrap();
        assert_eq!(
            inputs.pending_edges_from(id(1)),
            [(EdgeKind::Caused, id(2), 0.5)]
        );
        assert!(inputs.pending_edges_from(id(2)).is_empty());
    }

    #[test]
    fn pending_symmetric_self_edge_is_listed_once() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_link(id(1), EdgeKind::SimilarTo, id(1), 0.3)
            .unwrap();
        assert_eq!(
            inputs.pending_edges_from(id(1)),
            [(EdgeKind::SimilarTo, id(1), 0.3)]
        );
    }

    #[test]
    fn reversed_symmetric_unlink_removes_pending_link_from_both_ends() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_link(id(1), EdgeKind::SimilarTo, id(2), 0.6)
            .unwrap();
        inputs
            .overlay_unlink(id(2), EdgeKind::SimilarTo, id(1))
            .unwrap();
        assert!(inputs.pending_edges_from(id(1)).is_empty());
        assert!(inputs.pending_edges_from(id(2)).is_empty());
        let overlay = inputs.overlay.as_ref().unwrap();
        assert!(overlay.unlink_matches(id(1), EdgeKind::SimilarTo, id(2)));
        assert!(overlay.unlink_matches(id(2), EdgeKind::SimilarTo, id(1)));
    }

    #[test]
    fn pending_link_replaces_committed_weight() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_link(id(1), EdgeKind::References, id(2), 0.9)
            .unwrap();
        let overlay = inputs.overlay.as_ref().unwrap();
        let mut rows = vec![committed_row(EdgeKind::References, id(2), 0.2)];
        let added = overlay
            .apply_pending_edges(id(1), &mut rows, |_| {
                panic!("a replaced committed edge is not admitted again")
            })
            .unwrap();
        assert_eq!(added, 0);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].2, linked_edge_data(0.9));
    }

    #[test]
    fn repeated_pending_link_keeps_last_weight() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_link(id(1), EdgeKind::References, id(2), 0.3)
            .unwrap();
        inputs
            .overlay_link(id(1), EdgeKind::References, id(2), 0.8)
            .unwrap();
        assert_eq!(
            inputs.pending_edges_from(id(1)),
            [(EdgeKind::References, id(2), 0.8)]
        );
        let overlay = inputs.overlay.as_ref().unwrap();
        let mut admitted = 0;
        let mut rows = Vec::new();
        let added = overlay
            .apply_pending_edges(id(1), &mut rows, |_| {
                admitted += 1;
                Ok(true)
            })
            .unwrap();
        assert_eq!((added, admitted, rows.len()), (1, 1, 1));
        assert_eq!(rows[0].2.weight, 0.8);
    }

    #[test]
    fn pending_edges_skip_forgotten_and_refused_peers() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_link(id(1), EdgeKind::References, id(2), 0.3)
            .unwrap();
        inputs
            .overlay_link(id(1), EdgeKind::References, id(3), 0.4)
            .unwrap();
        inputs.overlay_tombstone(id(2)).unwrap();
        let overlay = inputs.overlay.as_ref().unwrap();
        let mut rows = Vec::new();
        let added = overlay
            .apply_pending_edges(id(1), &mut rows, |peer| {
                assert_eq!(peer, id(3));
                Ok(false)
            })
            .unwrap();
        assert_eq!(added, 0);
        assert!(rows.is_empty());
    }

    #[test]
    fn unlink_then_link_keeps_edge() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_unlink(id(1), EdgeKind::References, id(2))
            .unwrap();
        inputs
            .overlay_link(id(1), EdgeKind::References, id(2), 0.7)
            .unwrap();
        assert_eq!(
            inputs.pending_edges_from(id(1)),
            [(EdgeKind::References, id(2), 0.7)]
        );
        let overlay = inputs.overlay.as_ref().unwrap();
        assert!(!overlay.unlink_matches(id(1), EdgeKind::References, id(2)));

        let mut symmetric = recall_inputs();
        symmetric
            .overlay_unlink(id(2), EdgeKind::SimilarTo, id(1))
            .unwrap();
        symmetric
            .overlay_link(id(1), EdgeKind::SimilarTo, id(2), 0.5)
            .unwrap();
        let overlay = symmetric.overlay.as_ref().unwrap();
        assert!(!overlay.unlink_matches(id(2), EdgeKind::SimilarTo, id(1)));
        assert_eq!(
            symmetric.pending_edges_from(id(2)),
            [(EdgeKind::SimilarTo, id(1), 0.5)]
        );
    }

    #[test]
    fn link_then_unlink_drops_edge() {
        let mut inputs = recall_inputs();
        inputs
            .overlay_link(id(1), EdgeKind::References, id(2), 0.7)
            .unwrap();
        inputs
            .overlay_unlink(id(1), EdgeKind::References, id(2))
            .unwrap();
        assert!(inputs.pending_edges_from(id(1)).is_empty());
        let overlay = inputs.overlay.as_ref().unwrap();
        assert!(overlay.unlink_matches(id(1), EdgeKind::References, id(2)));

        let mut reversed = recall_inputs();
        reversed
            .overlay_link(id(1), EdgeKind::Caused, id(2), 0.7)
            .unwrap();
        reversed
            .overlay_unlink(id(2), EdgeKind::Caused, id(1))
            .unwrap();
        assert_eq!(
            reversed.pending_edges_from(id(1)),
            [(EdgeKind::Caused, id(2), 0.7)]
        );
    }

    fn cell_claim(cites: Vec<MemoryId>) -> CellClaim {
        let subject = EntityId::from_bytes([0x7A; 16]);
        let entry = brain_core::EvidenceEntry::from_parts(
            cites[0],
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            1,
            brain_core::ExtractorId::from(0),
        );
        let statement = brain_core::Statement::new_root(
            brain_core::StatementId::new(),
            brain_core::StatementKind::Attribute,
            brain_core::SubjectRef::Entity(subject),
            PredicateId::from(42),
            brain_core::StatementObject::Value(brain_core::StatementValue::Text("v".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.95,
            brain_core::EvidenceRef::inline_from_slice(&[entry]),
            brain_core::ExtractorId::from(0),
            1,
            1,
        );
        CellClaim { statement, cites }
    }

    #[test]
    fn claim_whose_cites_the_transaction_forgot_is_dropped() {
        let mut inputs = recall_inputs();
        inputs.overlay_tombstone(id(1)).unwrap();
        let overlay = inputs.overlay.as_ref().unwrap();
        let sole = cell_claim(vec![id(1)]);
        let shared = cell_claim(vec![id(1), id(2)]);
        let held = 2;
        let kept = retain_live_cites(vec![sole, shared.clone()], |cite| {
            Ok(!overlay.is_tombstoned(cite))
        })
        .unwrap();
        assert_eq!(held - kept.len(), 1);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].statement, shared.statement);
        assert_eq!(kept[0].cites, [id(2)]);
    }

    #[test]
    fn graph_walk_takes_the_lower_edge_limit_and_the_plan_fanout() {
        let budget = OperatorBudget::new(2, 2, 0, 1);
        let plan_lower = RecallLimits {
            graph_edge_entries: 5,
            ..RecallLimits::default()
        };
        let caller_lower = RecallLimits {
            graph_edge_entries: 1,
            ..RecallLimits::default()
        };
        assert_eq!(
            GraphWalkLimits::new(budget, plan_lower),
            GraphWalkLimits {
                edge_entries: 2,
                fanout: 1
            }
        );
        assert_eq!(
            GraphWalkLimits::new(budget, caller_lower),
            GraphWalkLimits {
                edge_entries: 1,
                fanout: 1
            }
        );
        assert_eq!(
            GraphWalkLimits::new(budget, recall_inputs().with_graph_edge_entries(9).limits),
            GraphWalkLimits::new(budget, recall_inputs().limits),
        );
    }

    #[test]
    fn validate_refuses_graph_fanout_over_ceiling() {
        let (bound, scope) = physical_scope();
        let budget = OperatorBudget::new(200, 200, 200, 200);
        let graph = |fanout: u64| {
            PhysicalPlan::leaf(
                &bound,
                scope,
                AccessStrategy::Graph,
                OperatorBudget::new(100, 100, 0, fanout),
                crate::query::Estimate::Unknown,
            )
            .expect("valid leaf")
        };
        let plan = |fanout| {
            production_shape(
                PhysicalPlan::fuse(
                    vec![
                        plan_leaf(&bound, scope, AccessStrategy::GenerationPostings),
                        graph(fanout),
                    ],
                    NonZeroU32::MIN,
                    budget,
                    crate::query::Estimate::Unknown,
                )
                .expect("two lane fuse"),
            )
        };
        let envelope = || QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000));
        let inputs = recall_inputs();
        let accepted = RecallPipeline::validate(
            &plan(GRAPH_FANOUT as u64),
            &inputs,
            envelope(),
            (None, None),
        )
        .expect("fanout at the ceiling validates");
        assert_eq!(
            accepted.graph_budget.map(|budget| budget.fanout()),
            Some(GRAPH_FANOUT as u64)
        );
        assert!(RecallPipeline::validate(
            &plan(GRAPH_FANOUT as u64 + 1),
            &recall_inputs(),
            envelope(),
            (None, None)
        )
        .is_err());
        assert!(matches!(
            RecallPipeline::validate(&plan(0), &recall_inputs(), envelope(), (None, None)),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));
    }

    #[test]
    fn non_memory_item_never_panics() {
        let mut items = [RankedItem {
            id: RankedItemId::Entity(EntityId::from([1; 16])),
            rank: 0,
            score: 1.0,
            snippet: None,
        }];
        order_lane(&mut items);
        assert!(matches!(
            memory_id_for_hydration(items[0].id),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));
        assert!(memory_id_for_hydration(RankedItemId::Memory(MemoryId::from_raw(1))).is_ok());
    }

    #[test]
    fn overlay_recall_with_empty_buffer_matches_committed() {
        let (bound, scope) = physical_scope();
        let budget = OperatorBudget::new(200, 200, 200, 200);
        let query_budget = || QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000));
        let ranked = || {
            PhysicalPlan::fuse(
                vec![
                    plan_leaf(&bound, scope, AccessStrategy::GenerationPostings),
                    plan_leaf(
                        &bound,
                        scope,
                        AccessStrategy::Vector(VectorAccess::unplanned()),
                    ),
                ],
                NonZeroU32::MIN,
                budget,
                crate::query::Estimate::Unknown,
            )
            .expect("two lane fuse")
        };
        let committed_plan = production_shape(ranked());
        let overlaid_plan = production_shape(
            PhysicalPlan::unary(
                ranked(),
                UnaryOperator::TxnOverlay,
                budget,
                crate::query::Estimate::Unknown,
            )
            .unwrap(),
        );

        let committed_inputs = recall_inputs();
        let committed = RecallPipeline::validate(
            &committed_plan,
            &committed_inputs,
            query_budget(),
            (None, None),
        )
        .expect("committed plan validates");
        let mut inputs = recall_inputs();
        inputs.attach_txn_overlay();
        assert!(inputs.overlay.as_ref().is_some_and(|o| o.entries == 0));
        let overlaid =
            RecallPipeline::validate(&overlaid_plan, &inputs, query_budget(), (None, None))
                .expect("empty overlay validates against the overlay plan");

        let lanes = |pipeline: &RecallPipeline<'_, '_>| {
            (pipeline.semantic.is_some(), pipeline.lexical.is_some())
        };
        assert_eq!(lanes(&overlaid), lanes(&committed));
    }

    #[test]
    fn validate_refuses_unimplemented_lanes() {
        let (bound, scope) = physical_scope();
        let budget = OperatorBudget::new(200, 200, 200, 200);
        let graph_only = PhysicalPlan::unary(
            plan_leaf(&bound, scope, AccessStrategy::Graph),
            UnaryOperator::SingleLaneRrf {
                rrf_k: NonZeroU32::MIN,
            },
            budget,
            crate::query::Estimate::Unknown,
        )
        .unwrap();
        assert!(matches!(
            RecallPipeline::validate(
                &production_shape(graph_only),
                &recall_inputs(),
                QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000)),
                (None, None)
            ),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));

        let graph = PhysicalPlan::fuse(
            vec![
                plan_leaf(&bound, scope, AccessStrategy::GenerationPostings),
                plan_leaf(&bound, scope, AccessStrategy::Graph),
            ],
            NonZeroU32::MIN,
            budget,
            crate::query::Estimate::Unknown,
        )
        .expect("two lane fuse");
        assert!(RecallPipeline::validate(
            &production_shape(graph),
            &recall_inputs(),
            QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000)),
            (None, None)
        )
        .is_ok());

        let ranked = PhysicalPlan::fuse(
            vec![
                plan_leaf(&bound, scope, AccessStrategy::GenerationPostings),
                plan_leaf(&bound, scope, AccessStrategy::Claim),
            ],
            NonZeroU32::MIN,
            budget,
            crate::query::Estimate::Unknown,
        )
        .expect("two lane fuse");
        let plan = production_shape(ranked);
        assert!(matches!(
            RecallPipeline::validate(
                &plan,
                &recall_inputs(),
                QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000)),
                (None, None)
            ),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));

        let single = PhysicalPlan::unary(
            plan_leaf(&bound, scope, AccessStrategy::GenerationPostings),
            UnaryOperator::SingleLaneRrf {
                rrf_k: NonZeroU32::MIN,
            },
            budget,
            crate::query::Estimate::Unknown,
        )
        .unwrap();
        let overlaid = PhysicalPlan::unary(
            single,
            UnaryOperator::TxnOverlay,
            budget,
            crate::query::Estimate::Unknown,
        )
        .unwrap();
        let plan = production_shape(overlaid);
        assert!(matches!(
            RecallPipeline::validate(
                &plan,
                &recall_inputs(),
                QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000)),
                (None, None)
            ),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));

        let semantic = plan_leaf(
            &bound,
            scope,
            AccessStrategy::Vector(VectorAccess::unplanned()),
        );
        let lexical = plan_leaf(&bound, scope, AccessStrategy::GenerationPostings);
        let ranked = PhysicalPlan::fuse(
            vec![lexical, semantic],
            NonZeroU32::MIN,
            budget,
            crate::query::Estimate::Unknown,
        )
        .expect("two lane fuse");
        let plan = production_shape(ranked);
        let inputs = recall_inputs();
        let pipeline = RecallPipeline::validate(
            &plan,
            &inputs,
            QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000)),
            (None, None),
        )
        .expect("reversed lane plan validates");
        let id = MemoryId::from_raw(1);
        let fused = fuse_recall_rrf(
            &[super::ranked(id, 0.8)],
            &[super::ranked(id, 0.9)],
            &[],
            &[],
            pipeline.rrf_k,
        );
        assert_eq!(
            fused[0]
                .contributing
                .iter()
                .map(|entry| entry.retriever)
                .collect::<Vec<_>>(),
            [Retriever::Semantic, Retriever::Lexical]
        );
    }

    /// Two hits that swap ranks across the semantic and lexical lanes tie on
    /// RRF; the higher semantic cosine goes first whatever the ids.
    #[test]
    fn a_fused_score_tie_orders_by_semantic_cosine() {
        let near = MemoryId::from_raw(2);
        let far = MemoryId::from_raw(1);
        let mut semantic = vec![super::ranked(far, 0.841), super::ranked(near, 0.977)];
        let mut lexical = vec![super::ranked(near, 0.4), super::ranked(far, 0.6)];
        order_lane(&mut semantic);
        order_lane(&mut lexical);
        let fused = fuse_recall_rrf(&semantic, &lexical, &[], &[], 30);
        assert_eq!(fused[0].fused_score, fused[1].fused_score);
        assert_eq!(
            fused.iter().map(|item| item.id).collect::<Vec<_>>(),
            [RankedItemId::Memory(near), RankedItemId::Memory(far)]
        );
    }
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn exact_recall_observation_counters_saturate() {
        let mut work = LaneWork {
            rows_visited: u64::MAX,
            dead_rows: u64::MAX - 1,
            posting_entries: 2,
            frame_opens: u64::MAX - 1,
            rows_scored: u64::MAX - 1,
            confidence_rejections: u64::MAX - 1,
            ..LaneWork::default()
        };
        for _ in 0..2 {
            work.observe_vector_row_state(false);
            work.score_vector_row(false);
        }
        let lane = work.finish(OperatorBudget::default(), &[], Duration::ZERO);
        assert_eq!(lane.rows_visited(), u64::MAX);
        assert_eq!(lane.operator().counts().rows(), u64::MAX);
        assert_eq!(lane.dead_rows(), u64::MAX);
        assert_eq!(lane.frame_opens(), u64::MAX);
        assert_eq!(lane.rows_scored(), u64::MAX);
        assert_eq!(lane.confidence_rejections(), u64::MAX);
    }
}

#[cfg(test)]
mod weight_tests {
    use super::*;
    use brain_core::{
        EvidenceEntry, EvidenceRef, ExtractorId, MemoryKind, NamespaceId, Polarity, PredicateId,
        RequestId, SessionId, SourceGroup, SpaceId, Statement, StatementId, StatementKind,
        StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use brain_metadata::space_usage::{
        commit_space_usage, SpaceUsageBatch, UsageFeedback, UsageTarget, UsageVerdict,
    };
    use brain_metadata::tables::entity_mention::fixture_entity_keys;
    use brain_metadata::tables::memory::MemoryVersion;
    use brain_metadata::tables::statement::{metadata_from_statement, StatementVersion};
    use brain_metadata::{MetadataDb, RecordStamp, VersionWriter};
    use brain_storage::wal::Lsn;
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    const T0: u64 = 1_700_000_000_000_000_000;
    const DAY: u64 = 86_400 * 1_000_000_000;

    struct Space {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        namespace: NamespaceId,
        space: SpaceId,
        scope: RowScope,
        published: std::cell::OnceCell<()>,
    }

    impl Space {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
            let namespace = NamespaceId::from(7);
            let space = SpaceId::new();
            Self {
                _dir: dir,
                db,
                namespace,
                space,
                scope: RowScope::new(namespace, space),
                published: std::cell::OnceCell::new(),
            }
        }

        fn memory(&self, slot: u64, salience: f32) -> MemoryMetadata {
            let id = MemoryId::pack(self.namespace.raw(), slot, 1);
            let row = MemoryMetadata::new_active(
                id,
                self.namespace,
                self.space,
                SessionId::NONE,
                id.slot(),
                id.version(),
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [3; 16],
                salience,
                4,
                T0,
            );
            let wtxn = self.db.write_txn().unwrap();
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&id.to_be_bytes(), &row)
                .unwrap();
            wtxn.commit().unwrap();
            row
        }

        fn feedback(&self, at: u64, items: &[(MemoryId, UsageVerdict)], lsn: u64) {
            let identity =
                SpaceIdentity::new(NamespaceUuid::allocate(), self.space, uuid::Uuid::now_v7())
                    .unwrap();
            let items: Vec<UsageFeedback> = items
                .iter()
                .map(|(memory, verdict)| UsageFeedback {
                    memory: *memory,
                    verdict: *verdict,
                })
                .collect();
            let batch = SpaceUsageBatch::feedback(
                UsageTarget {
                    identity,
                    namespace: self.namespace,
                    at_unix_nanos: at,
                },
                RequestId::from([lsn as u8; 16]),
                [lsn as u8; 32],
                &items,
            )
            .unwrap();
            commit_space_usage(self.db.write_txn().unwrap(), &batch, Lsn(lsn)).unwrap();
        }

        /// A claim citing `memory` and stored in state `currency`.
        fn claim(&self, memory: MemoryId, currency: u8) {
            self.store(memory, SubjectRef::Memory(memory), 1, currency, None);
        }

        /// A claim citing `memory` about `subject`'s `predicate`, stored in
        /// state `currency` and valid until `valid_to`.
        fn fact(
            &self,
            memory: MemoryId,
            subject: u8,
            predicate: u32,
            currency: u8,
            valid_to: Option<u64>,
        ) -> StatementId {
            let subject = SubjectRef::Entity(brain_core::EntityId::from_bytes([subject; 16]));
            self.store(memory, subject, predicate, currency, valid_to)
        }

        fn store(
            &self,
            memory: MemoryId,
            subject: SubjectRef,
            predicate: u32,
            currency: u8,
            valid_to: Option<u64>,
        ) -> StatementId {
            let id = StatementId::new();
            let statement = Statement::new_root(
                id,
                StatementKind::Attribute,
                subject,
                PredicateId::from(predicate),
                StatementObject::Value(StatementValue::Text("x".into())),
                Polarity::Affirmed,
                TrustTier::Asserted,
                WriterChannel::first_party(1),
                0.9,
                EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                    memory,
                    SourceGroup::from_group_id(1),
                    0.9,
                    T0,
                    ExtractorId::from(0),
                )]),
                ExtractorId::from(0),
                T0,
                1,
            );
            let mut row = metadata_from_statement(&statement, self.scope);
            row.currency = currency;
            row.is_current = u8::from(currency == currency_byte::CURRENT);
            row.valid_to_unix_nanos = valid_to;
            let wtxn = self.db.statement_write_txn().unwrap();
            wtxn.open_statement_rows_mut()
                .unwrap()
                .put_graph_row(&id.to_bytes(), &row)
                .unwrap();
            wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                .unwrap()
                .insert(
                    &(
                        self.scope.namespace_id,
                        self.scope.space_id_bytes,
                        memory.to_be_bytes(),
                        id.to_bytes(),
                    ),
                    &(),
                )
                .unwrap();
            wtxn.commit().unwrap();
            id
        }

        fn publish_fixture(&self) {
            self.published.get_or_init(|| {
                let read = self.db.read_txn().unwrap();
                let memories = read.open_table(MEMORIES_TABLE).unwrap();
                let statements = brain_metadata::space_stats::statement_snapshot(&read).unwrap();
                let mut publication = Vec::new();
                for row in statements.iter().unwrap() {
                    let (_, row) = row.unwrap();
                    let row = row.value();
                    if let Some(end) = row.record_invalidated_at_unix_nanos {
                        let mut prior = row.clone();
                        prior.currency = currency_byte::CURRENT;
                        prior.is_current = 1;
                        prior.superseded_by_bytes = None;
                        prior.record_invalidated_at_unix_nanos = None;
                        prior.valid_to_unix_nanos = None;
                        publication.push((prior.extracted_at_unix_nanos, prior));
                        publication.push((end, row));
                    } else {
                        publication.push((row.extracted_at_unix_nanos, row));
                    }
                }
                publication.sort_by_key(|(at, _)| *at);
                let write = self.db.write_txn().unwrap();
                let mut writer = VersionWriter::open(&write, self.scope).unwrap();
                for entry in memories.iter().unwrap() {
                    let (_, memory) = entry.unwrap();
                    MemoryVersion::publish(
                        &mut writer,
                        RecordStamp::new(T0, 1, 0),
                        &memory.value(),
                    )
                    .unwrap();
                }
                for (offset, (at, row)) in publication.into_iter().enumerate() {
                    StatementVersion::publish(
                        &write,
                        &mut writer,
                        RecordStamp::new(at, offset as u64 + 2, 0),
                        row,
                        &fixture_entity_keys(),
                    )
                    .unwrap();
                }
                drop(writer);
                write.commit().unwrap();
            });
        }

        fn claim_fixture<'a>(
            &self,
            txn: &'a redb::ReadTransaction,
            keys: &'a dyn EntityKeys,
            cutoff: Option<u64>,
        ) -> ScopedRead<'a> {
            ScopedRead::open(
                txn,
                self.scope,
                cutoff,
                None,
                ReadAdmission::new(keys, &|_, _| true, &|_| true)
                    .with_evidence_limit(brain_core::INLINE_EVIDENCE_CAP),
            )
            .unwrap()
        }

        fn weigh(&self, row: &MemoryMetadata, at: u64, floor: f32) -> Option<RecallWeight> {
            self.publish_fixture();
            let txn = self.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0)
                .read_at(at)
                .with_salience_floor(floor);
            let keys = fixture_entity_keys();
            let scoped = self.claim_fixture(&txn, &keys, inputs.record_as_of);
            let weigher = RecallWeigher::open(&txn, self.scope, &inputs)
                .unwrap()
                .with_claims(Some(&scoped), Instant::now() + Duration::from_secs(10));
            weigher
                .weigh(row, false)
                .unwrap()
                .map(|weight| weigher.with_evidence(weight, row.memory_id(), &[]).unwrap())
        }

        /// Restamps `statement` as extracted at the record instant
        /// `extracted_at` and, when `ended_at` is given, as withdrawn at that
        /// record instant.
        fn restamp(&self, statement: StatementId, extracted_at: u64, ended_at: Option<u64>) {
            let wtxn = self.db.statement_write_txn().unwrap();
            {
                let mut rows = wtxn.open_statement_rows_mut().unwrap();
                let mut row = rows.get(statement.to_bytes()).unwrap().unwrap().value();
                row.extracted_at_unix_nanos = extracted_at;
                row.state_since_unix_nanos = ended_at.unwrap_or(extracted_at);
                row.record_invalidated_at_unix_nanos = ended_at;
                rows.put_graph_row(&statement.to_bytes(), &row).unwrap();
            }
            wtxn.commit().unwrap();
        }

        /// Records that `later` displaced `earlier` in its cell.
        fn chain(&self, later: StatementId, earlier: StatementId) {
            let wtxn = self.db.statement_write_txn().unwrap();
            {
                let mut rows = wtxn.open_statement_rows_mut().unwrap();
                let mut row = rows.get(later.to_bytes()).unwrap().unwrap().value();
                row.supersedes_bytes = Some(earlier.to_bytes());
                rows.put_graph_row(&later.to_bytes(), &row).unwrap();
                let mut row = rows.get(earlier.to_bytes()).unwrap().unwrap().value();
                row.superseded_by_bytes = Some(later.to_bytes());
                rows.put_graph_row(&earlier.to_bytes(), &row).unwrap();
            }
            wtxn.commit().unwrap();
        }

        /// The share of `memory`'s claims withdrawn as a recall reading the
        /// record at `as_of` sees it, judged on `matched`.
        fn withdrawn_share(
            &self,
            memory: &MemoryMetadata,
            as_of: Option<u64>,
            matched: &[StatementId],
        ) -> f32 {
            self.publish_fixture();
            let txn = self.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0)
                .read_at(T0 + 100)
                .with_record_as_of(as_of);
            let keys = fixture_entity_keys();
            let scoped = self.claim_fixture(&txn, &keys, inputs.record_as_of);
            let weigher = RecallWeigher::open(&txn, self.scope, &inputs)
                .unwrap()
                .with_claims(Some(&scoped), Instant::now() + Duration::from_secs(10));
            let weight = weigher.weigh(memory, false).unwrap().unwrap();
            weigher
                .with_evidence(weight, memory.memory_id(), matched)
                .unwrap()
                .withdrawn_share()
        }
    }

    #[test]
    fn salience_floor_skips_usage_and_evidence_at_two_sizes() {
        let space = Space::new();
        let passing = space.memory(1, 0.75);
        let below_floor: Vec<_> = (2..=17).map(|slot| space.memory(slot, 0.25)).collect();

        for count in [4, 16] {
            space.publish_fixture();
            let txn = space.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0)
                .read_at(T0)
                .with_salience_floor(0.5);
            let keys = fixture_entity_keys();
            let scoped = space.claim_fixture(&txn, &keys, inputs.record_as_of);
            let weigher = RecallWeigher::open(&txn, space.scope, &inputs)
                .unwrap()
                .with_claims(Some(&scoped), Instant::now() + Duration::from_secs(10));
            let mut row_visits = 0;
            let mut surviving = Vec::new();
            for row in below_floor[..count].iter().chain(std::iter::once(&passing)) {
                row_visits += 1;
                if let Some(weight) = weigher.weigh(row, false).unwrap() {
                    let id = row.memory_id();
                    assert!(!weigher.with_evidence(weight, id, &[]).unwrap().is_stale());
                    surviving.push(id);
                }
            }
            assert_eq!(row_visits, count + 1);
            assert_eq!(weigher.usage_lookups.get(), 1);
            assert_eq!(weigher.evidence_accesses.get(), 1);
            assert_eq!(surviving, [passing.memory_id()]);
        }
    }

    fn fused(id: MemoryId, weight: RecallWeight) -> FusedItem {
        FusedItem {
            id: RankedItemId::Memory(id),
            fused_score: weight.factor() / 60.0,
            contributing: Vec::new(),
            rerank_score: None,
        }
    }

    #[test]
    fn used_outranks_not_used_wrong_demoted() {
        let space = Space::new();
        let [used, neutral, not_used, wrong] = [1, 2, 3, 4].map(|slot| space.memory(slot, 0.6));
        space.feedback(
            T0,
            &[
                (used.memory_id(), UsageVerdict::Used),
                (not_used.memory_id(), UsageVerdict::NotUsed),
                (wrong.memory_id(), UsageVerdict::Used),
            ],
            1,
        );
        space.feedback(T0, &[(wrong.memory_id(), UsageVerdict::Wrong)], 2);

        let weights = [&wrong, &not_used, &neutral, &used]
            .map(|row| (row.memory_id(), space.weigh(row, T0, 0.0).unwrap()));
        assert_eq!(weights[3].1.prior(), 4.0 / 3.0);
        assert_eq!(weights[2].1.prior(), 1.0);
        assert_eq!(weights[1].1.prior(), 2.0 / 3.0);
        assert_eq!(weights[0].1.prior(), 4.0 / 3.0 * 0.25);
        assert_eq!(weights[3].1.usage().used, 1);

        let mut items = weights.map(|(id, weight)| fused(id, weight));
        order_weighted(&mut items);
        assert_eq!(
            items.map(|item| item.id),
            [&used, &neutral, &not_used, &wrong].map(|row| RankedItemId::Memory(row.memory_id()))
        );
    }

    #[test]
    fn salience_floor_reads_salience_at_the_read_time() {
        let space = Space::new();
        let [idle, used] = [1, 2].map(|slot| space.memory(slot, 0.8));
        space.feedback(T0 + 50 * DAY, &[(used.memory_id(), UsageVerdict::Used)], 1);
        let read_at = T0 + 60 * DAY;

        let idle_weight = space.weigh(&idle, read_at, 0.0).unwrap();
        assert!((idle_weight.salience_now() - 0.2).abs() < 1e-6);
        assert!((idle_weight.factor() - 0.6).abs() < 1e-6);
        assert_eq!(space.weigh(&idle, read_at, 0.3), None);
        assert_eq!(space.weigh(&idle, T0, 0.3).unwrap().salience_now(), 0.8);

        let used_weight = space.weigh(&used, read_at, 0.3).unwrap();
        assert!((used_weight.salience_now() - 0.8 * (-10.0_f32 / 30.0).exp2()).abs() < 1e-6);
    }

    #[test]
    fn stale_evidence_is_flagged_and_demoted() {
        let space = Space::new();
        let [retracted, displaced, contested, uncited, unsupported, many] =
            [1, 2, 3, 4, 5, 6].map(|slot| space.memory(slot, 0.6));
        space.claim(retracted.memory_id(), currency_byte::RETRACTED);
        space.claim(displaced.memory_id(), currency_byte::SUPERSEDED);
        space.claim(displaced.memory_id(), currency_byte::VOIDED);
        space.claim(contested.memory_id(), currency_byte::RETRACTED);
        space.claim(contested.memory_id(), currency_byte::CONTESTED);
        space.claim(unsupported.memory_id(), currency_byte::UNSUPPORTED);
        for _ in 0..=STALE_EVIDENCE_CLAIMS {
            space.claim(many.memory_id(), currency_byte::RETRACTED);
        }

        let stale = |row: &MemoryMetadata| space.weigh(row, T0, 0.0).unwrap();
        assert!(stale(&retracted).is_stale());
        assert!(stale(&displaced).is_stale());
        assert!(!stale(&contested).is_stale());
        assert!(!stale(&uncited).is_stale());
        assert!(!stale(&unsupported).is_stale());
        assert!(!stale(&many).is_stale());
        assert_eq!(stale(&retracted).factor() * 2.0, stale(&uncited).factor());

        let mut items = [
            fused(retracted.memory_id(), stale(&retracted)),
            fused(contested.memory_id(), stale(&contested)),
        ];
        order_weighted(&mut items);
        assert_eq!(
            items.map(|item| item.id),
            [contested.memory_id(), retracted.memory_id()].map(RankedItemId::Memory)
        );
    }

    /// A memory whose stated value a later memory superseded ranks below an
    /// equally matched memory whose claims all hold, even when its other
    /// claims are current: the sensor note whose reading was replaced, the
    /// contract note whose price was renegotiated.
    #[test]
    fn a_memory_with_a_superseded_claim_ranks_below_an_equal_current_memory() {
        let space = Space::new();
        let [earlier, later] = [1, 2].map(|slot| space.memory(slot, 0.6));
        space.claim(earlier.memory_id(), currency_byte::SUPERSEDED);
        space.claim(earlier.memory_id(), currency_byte::CURRENT);
        space.claim(earlier.memory_id(), currency_byte::CURRENT);
        space.claim(later.memory_id(), currency_byte::CURRENT);
        space.claim(later.memory_id(), currency_byte::CURRENT);

        let weigh = |row: &MemoryMetadata| space.weigh(row, T0, 0.0).unwrap();
        assert!(!weigh(&earlier).is_stale());
        assert!((weigh(&earlier).withdrawn_share() - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(weigh(&later).withdrawn_share(), 0.0);
        assert!(weigh(&earlier).factor() < weigh(&later).factor());

        let mut items = [
            fused(earlier.memory_id(), weigh(&earlier)),
            fused(later.memory_id(), weigh(&later)),
        ];
        order_weighted(&mut items);
        assert_eq!(
            items.map(|item| item.id),
            [later.memory_id(), earlier.memory_id()].map(RankedItemId::Memory)
        );
    }

    /// In three unrelated domains — a sensor reading superseded by a later
    /// reading, a notice period whose contest a later agreement settled, a
    /// dose whose validity ended — the memory holding the cell's current
    /// claim takes the place of the memory whose claim no longer holds, when
    /// the recall matched a statement in that cell. A cell the recall did not
    /// match reorders nothing.
    #[test]
    fn the_current_claim_holder_ranks_above_the_memory_it_succeeds() {
        for (domain, (subject, predicate), retired, valid_to) in [
            ("sensor reading", (1, 11), currency_byte::SUPERSEDED, None),
            ("notice period", (2, 22), currency_byte::CONTESTED, None),
            ("dose", (3, 33), currency_byte::CURRENT, Some(T0 - DAY)),
        ] {
            let space = Space::new();
            let [earlier, unrelated, later] = [1, 2, 3].map(|slot| space.memory(slot, 0.6));
            space.fact(earlier.memory_id(), subject, predicate, retired, valid_to);
            space.fact(
                earlier.memory_id(),
                subject,
                90,
                currency_byte::CURRENT,
                None,
            );
            space.fact(unrelated.memory_id(), 9, 99, currency_byte::CURRENT, None);
            let current = space.fact(
                later.memory_id(),
                subject,
                predicate,
                currency_byte::CURRENT,
                None,
            );
            let item = |row: &MemoryMetadata, score: f64| FusedItem {
                id: RankedItemId::Memory(row.memory_id()),
                fused_score: score,
                contributing: Vec::new(),
                rerank_score: None,
            };
            let ranked = [
                item(&earlier, 0.9),
                item(&unrelated, 0.5),
                item(&later, 0.3),
            ];

            let elsewhere = space.fact(unrelated.memory_id(), 9, 98, currency_byte::CURRENT, None);

            space.publish_fixture();
            let txn = space.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0).read_at(T0);
            let keys = fixture_entity_keys();
            let scoped = space.claim_fixture(&txn, &keys, inputs.record_as_of);
            let weigher = RecallWeigher::open(&txn, space.scope, &inputs)
                .unwrap()
                .with_claims(Some(&scoped), Instant::now() + Duration::from_secs(10));
            let ids = ranked
                .each_ref()
                .map(|item| memory_id_for_hydration(item.id).unwrap());
            let successions = |matched: &HashMap<MemoryId, Vec<StatementId>>| {
                read_successions(&weigher, matched, &ids, 10, |_| false, || Ok(())).unwrap()
            };

            let asked = HashMap::from([(later.memory_id(), vec![current])]);
            let found = successions(&asked);
            assert_eq!(
                found.displaced(),
                [(later.memory_id(), earlier.memory_id())],
                "{domain}"
            );
            let mut ordered = ranked.to_vec();
            succession::order(&mut ordered, found.displaced());
            assert_eq!(
                ordered.iter().map(|item| item.id).collect::<Vec<_>>(),
                [&later, &unrelated, &earlier].map(|row| RankedItemId::Memory(row.memory_id())),
                "{domain}"
            );

            let unasked = HashMap::from([(unrelated.memory_id(), vec![elsewhere])]);
            assert!(successions(&unasked).displaced().is_empty(), "{domain}");
        }
    }

    /// A recall reading the record as it stood before a move weighs the
    /// memory that stated the old home on the record of that time: the
    /// residence claim a later memory superseded was current then, so the
    /// memory is not demoted, and the later memory holding the new value
    /// does not succeed it. Read at present, the same memory is demoted and
    /// succeeded.
    #[test]
    fn an_as_of_read_weighs_a_claim_superseded_later_as_it_stood_then() {
        let space = Space::new();
        let [stated, moved] = [1, 2].map(|slot| space.memory(slot, 0.6));
        let residence = space.fact(
            stated.memory_id(),
            1,
            10,
            currency_byte::SUPERSEDED,
            Some(T0 + 10),
        );
        let employer = space.fact(stated.memory_id(), 1, 20, currency_byte::CURRENT, None);
        let new_home = space.fact(moved.memory_id(), 1, 10, currency_byte::CURRENT, None);
        space.restamp(residence, T0, Some(T0 + 10));
        space.restamp(employer, T0, None);
        space.restamp(new_home, T0 + 10, None);
        let before_the_move = Some(T0 + 5);

        assert_eq!(space.withdrawn_share(&stated, None, &[residence]), 1.0);
        assert_eq!(space.withdrawn_share(&stated, None, &[]), 0.5);
        assert_eq!(
            space.withdrawn_share(&stated, before_the_move, &[residence]),
            0.0
        );
        assert_eq!(space.withdrawn_share(&stated, before_the_move, &[]), 0.0);
        assert_eq!(
            space.withdrawn_share(&stated, Some(T0 + 10), &[residence]),
            1.0
        );

        let ranked = [&stated, &moved].map(|row| row.memory_id());
        let successions = |as_of: Option<u64>| {
            space.publish_fixture();
            let txn = space.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0)
                .read_at(T0 + 100)
                .with_record_as_of(as_of);
            let keys = fixture_entity_keys();
            let scoped = space.claim_fixture(&txn, &keys, inputs.record_as_of);
            let weigher = RecallWeigher::open(&txn, space.scope, &inputs)
                .unwrap()
                .with_claims(Some(&scoped), Instant::now() + Duration::from_secs(10));
            let asked = HashMap::from([(stated.memory_id(), vec![residence])]);
            read_successions(&weigher, &asked, &ranked, 10, |_| false, || Ok(())).unwrap()
        };
        assert_eq!(
            successions(None).displaced(),
            [(moved.memory_id(), stated.memory_id())]
        );
        assert!(successions(before_the_move).displaced().is_empty());
    }

    /// A current claim the recall matched brings the memories of the claims
    /// it displaced, newest first, along its `supersedes` chain: where
    /// someone lived before the move, the price before the renegotiation.
    /// The history stops at a claim not yet recorded at an as-of read, and a
    /// matched claim that displaced nothing brings no history.
    #[test]
    fn a_matched_current_claim_brings_the_memories_of_the_claims_it_displaced() {
        let space = Space::new();
        let [oldest, previous, current, unrelated] =
            [1, 2, 3, 4].map(|slot| space.memory(slot, 0.6));
        let first = space.fact(oldest.memory_id(), 1, 10, currency_byte::SUPERSEDED, None);
        let second = space.fact(previous.memory_id(), 1, 10, currency_byte::SUPERSEDED, None);
        let now = space.fact(current.memory_id(), 1, 10, currency_byte::CURRENT, None);
        let alone = space.fact(unrelated.memory_id(), 2, 20, currency_byte::CURRENT, None);
        space.chain(second, first);
        space.chain(now, second);
        space.restamp(first, T0, Some(T0 + 20));
        space.restamp(second, T0 + 10, Some(T0 + 30));
        space.restamp(now, T0 + 30, None);

        let ranked = [&unrelated, &current, &previous, &oldest].map(|row| row.memory_id());
        let history = |as_of: Option<u64>, matched: (MemoryId, StatementId)| {
            space.publish_fixture();
            let txn = space.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0)
                .read_at(T0 + 100)
                .with_record_as_of(as_of);
            let keys = fixture_entity_keys();
            let scoped = space.claim_fixture(&txn, &keys, inputs.record_as_of);
            let weigher = RecallWeigher::open(&txn, space.scope, &inputs)
                .unwrap()
                .with_claims(Some(&scoped), Instant::now() + Duration::from_secs(10));
            let asked = HashMap::from([(matched.0, vec![matched.1])]);
            read_successions(&weigher, &asked, &ranked, 10, |_| false, || Ok(()))
                .unwrap()
                .history()
                .to_vec()
        };
        assert_eq!(
            history(None, (current.memory_id(), now)),
            [
                (current.memory_id(), previous.memory_id()),
                (current.memory_id(), oldest.memory_id())
            ]
        );
        assert_eq!(
            history(Some(T0 + 35), (current.memory_id(), now)),
            [
                (current.memory_id(), previous.memory_id()),
                (current.memory_id(), oldest.memory_id())
            ]
        );
        assert!(history(Some(T0 + 5), (current.memory_id(), now)).is_empty());
        assert!(history(None, (unrelated.memory_id(), alone)).is_empty());
        assert!(history(None, (previous.memory_id(), second)).is_empty());
    }

    /// A claim extracted after a recall's as-of instant never counts toward
    /// a memory's weight at that instant, however it later stands; a
    /// withdrawal recorded by the instant counts, one recorded after it does
    /// not.
    #[test]
    fn a_claim_extracted_after_the_as_of_instant_never_weighs_the_memory() {
        let space = Space::new();
        let note = space.memory(1, 0.6);
        let held = space.fact(note.memory_id(), 1, 10, currency_byte::CURRENT, None);
        let later = space.fact(note.memory_id(), 1, 20, currency_byte::RETRACTED, None);
        space.restamp(held, T0, None);
        space.restamp(later, T0 + 10, Some(T0 + 20));

        assert_eq!(space.withdrawn_share(&note, None, &[]), 0.5);
        assert_eq!(space.withdrawn_share(&note, Some(T0 + 5), &[]), 0.0);
        assert_eq!(space.withdrawn_share(&note, Some(T0 + 5), &[later]), 0.0);
        assert_eq!(space.withdrawn_share(&note, Some(T0 + 15), &[]), 0.0);
        assert_eq!(space.withdrawn_share(&note, Some(T0 + 20), &[]), 0.5);
        assert_eq!(space.withdrawn_share(&note, Some(T0 + 20), &[later]), 1.0);
    }

    /// A memory holding one superseded and one current claim is not demoted
    /// for a cue that matched its current claim — a patient's current
    /// medication beside a replaced reading, a contract's current signer
    /// beside a renegotiated price, a sensor's current location beside a
    /// replaced reading — and is still demoted when the cue matched the
    /// superseded claim or matched nothing in it.
    #[test]
    fn a_memory_is_weighed_on_the_claims_the_cue_matched() {
        for (domain, subject) in [("medication", 1), ("contract", 2), ("sensor", 3)] {
            let space = Space::new();
            let mixed = space.memory(1, 0.6);
            let replaced = space.fact(
                mixed.memory_id(),
                subject,
                10,
                currency_byte::SUPERSEDED,
                None,
            );
            let current = space.fact(mixed.memory_id(), subject, 20, currency_byte::CURRENT, None);
            space.publish_fixture();
            let txn = space.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0).read_at(T0);
            let keys = fixture_entity_keys();
            let scoped = space.claim_fixture(&txn, &keys, inputs.record_as_of);
            let weigher = RecallWeigher::open(&txn, space.scope, &inputs)
                .unwrap()
                .with_claims(Some(&scoped), Instant::now() + Duration::from_secs(10));
            let share = |matched: &[StatementId]| {
                let weight = weigher.weigh(&mixed, false).unwrap().unwrap();
                weigher
                    .with_evidence(weight, mixed.memory_id(), matched)
                    .unwrap()
                    .withdrawn_share()
            };
            assert_eq!(share(&[current]), 0.0, "{domain}");
            assert_eq!(share(&[replaced]), 1.0, "{domain}");
            assert_eq!(share(&[]), 0.5, "{domain}");
            assert_eq!(share(&[StatementId::new()]), 0.5, "{domain}");
        }
    }
}
