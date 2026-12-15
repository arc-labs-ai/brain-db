use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_core::{EntityId, MemoryKind, PredicateId, StatementId};
use brain_index::tantivy_shard::{tokenizer::lexical_terms, SpeakerCue};
use brain_index::{LexicalRetriever, RankedItem, RankedItemId};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::space_usage::{
    salience_now, usage_prior, SpaceMemoryUsage, SpaceUsageError, SpaceUsageReader,
};
#[cfg(test)]
use brain_metadata::statement::resolve::currency_byte;
use brain_metadata::statement::withdrawn_by_operation;
use brain_metadata::tables::edge::{
    derived_by as edge_derived_by, list_memory_edges_from_checked, origin as edge_origin,
    visit_memory_incident_edges_bounded, EdgeData, MemoryEdgePage,
};
use brain_metadata::tables::memory_artifacts::ArtifactQuestionSource;
use brain_metadata::tables::statement::{
    subject_kind_byte, OpenStatementRows, StatementMetadata, STATEMENTS_BY_EVIDENCE_TABLE,
};
use brain_metadata::{
    predicate_lookup_by_qname, DeclScope, PredicateOpError, QUESTION_PREDICATE,
    RELATION_DOCUMENT_PREDICATE,
};
use brain_protocol::envelope::response::{
    RecallTraceDiagnostics, RecallTraceScore, RecallTraceScorerPromotion,
    RecallTraceStatementSource,
};
use brain_protocol::{
    ExchangeMember, MatchedQuestion, MatchedQuestionSourceWire, MatchedStatement,
    MAX_EXCHANGE_TEXT_BYTES,
};

use crate::config::StatementCandidateLimit;
use crate::executor::{ExecutionContext, QueryDeadline, QueryExecutionError};
use crate::query::{
    AccessStrategy, ClaimLane, Estimate, ExactRecallPlan, OperatorBudget, OperatorMetrics,
    PhysicalPlan, QueryBudget, QueryBudgetError, RowPredicateSummary, UnaryOperator,
};
use crate::recall_limits::{
    CANDIDATES, CLAIM_ROWS, GRAPH_EDGE_ENTRIES, GRAPH_FANOUT, GRAPH_SEEDS, LEXICAL_CANDIDATES,
    RETURNED_EDGES, SCAN_ROWS, STALE_EVIDENCE_CLAIMS, STATEMENT_CANDIDATES, TEXT_BYTES,
    TXN_OVERLAY_ENTRIES,
};
use crate::resolution::{read_cell, CellClaim, CellReading, DeclaredCell};
use crate::retrieval::fusion::{fuse_rrf, sort_by_fused_score, FusedItem, RetrieverContribution};
use crate::retrieval::router::{PerRetrieverWeights, Retriever};

use super::postings::{Bm25Scorer, LexicalCounters, LexicalTraversal, PredicateWork};
use super::*;

#[path = "resident_exact_recall_consolidated.rs"]
mod consolidated;
#[path = "resident_exact_recall_diversity.rs"]
mod diversity;
#[path = "resident_exact_recall_occurrences.rs"]
mod occurrences;
#[path = "resident_exact_recall_statements.rs"]
pub mod statements;
#[path = "resident_exact_recall_weighing.rs"]
mod weighing;
use consolidated::DerivedFromReads;
use diversity::Diversity;
use statements::{
    statement_matches, AdmittedStatementLane, ClaimEvidenceRanking, StatementEvidencePair,
    StatementExhaustion, StatementLane, StatementLanes, StatementProjection,
};
use weighing::{weigh_at_salience_floor, BoundedWeighing, CandidateReads};

const CHECKPOINT_INTERVAL: usize = 64;
const TRACE_SAMPLE: usize = 64;
/// Longest text, in bytes, a traced RECALL gives one lane candidate.
const TRACE_TEXT_BYTES: usize = 256;
/// Decoded vector frames one RECALL may keep for reuse. The plaintext lives only
/// for that RECALL; frames beyond the bound are decoded again on demand.
const RECALL_FRAME_CACHE_BYTES: usize = 8 * 1024 * 1024;

type RecallResult<T> = Result<T, QueryExecutionError>;
type MemoryTable = redb::ReadOnlyTable<[u8; 16], MemoryMetadata>;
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
        if self.fault.borrow().is_some() {
            return false;
        }
        match self.evaluate(row) {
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

type QueryVector<'a> = ([u8; 16], &'a [f32; VECTOR_DIM]);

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
        memory_id: row.memory_id().raw(),
        text: text[..len].to_owned(),
        occurred_at_unix_nanos: row.occurred_at_unix_nanos,
        created_at_unix_nanos: row.created_at_unix_nanos,
        speaker,
        matched,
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

pub struct ExactRecallInputs<'a> {
    cue: &'a str,
    eligibility: Option<RecallEligibility<'a>>,
    restorable_tombstones: bool,
    hit_row_projector: Option<&'a HitRowProjector<'a>>,
    statements: StatementLanes<'a>,
    statement_candidates: StatementCandidateLimit,
    vector: Option<QueryVector<'a>>,
    threshold: f32,
    overlay: Option<RecallTxnOverlay>,
    limits: RecallLimits,
    read_at_unix_nanos: u64,
    occurrence_as_of: Option<u64>,
    occurrence_names: Option<&'a dyn brain_metadata::NameTagKey>,
    salience_floor: f32,
    retrieval_end: Option<&'a mut Option<Instant>>,
    include_text: bool,
    diversity_threshold: f32,
    question_aids: Option<&'a brain_metadata::AidsCache>,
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
    speaker: Option<String>,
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
            eligibility: None,
            restorable_tombstones: false,
            hit_row_projector: None,
            statements: StatementLanes::default(),
            statement_candidates: StatementCandidateLimit::default(),
            vector,
            threshold,
            overlay: None,
            limits: RecallLimits::default(),
            read_at_unix_nanos: 0,
            occurrence_as_of: None,
            occurrence_names: None,
            salience_floor: 0.0,
            retrieval_end: None,
            include_text: true,
            diversity_threshold: 0.0,
            question_aids: None,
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

    /// Name each semantic hit's best-matching generated question from the
    /// namespace's retrieval aids. Without them every hit has no matched
    /// question; the hits and their order are unchanged.
    #[must_use]
    pub fn with_question_aids(mut self, aids: &'a brain_metadata::AidsCache) -> Self {
        self.question_aids = Some(aids);
        self
    }

    #[must_use]
    pub fn with_text(mut self, include_text: bool) -> Self {
        self.include_text = include_text;
        self
    }

    /// Cosine threshold for near-duplicate detection. Zero disables diversity.
    #[must_use]
    pub fn with_diversity_threshold(mut self, threshold: f32) -> Self {
        self.diversity_threshold = threshold;
        self
    }

    pub fn with_occurrence_scope(
        mut self,
        names: Option<&'a dyn brain_metadata::NameTagKey>,
        as_of: Option<u64>,
    ) -> Self {
        self.occurrence_names = names;
        self.occurrence_as_of = as_of;
        self
    }

    pub fn with_statement_search(
        mut self,
        retriever: &'a dyn LexicalRetriever,
        sessions: &'a [u64],
        record_time: Option<u64>,
    ) -> Self {
        self.statements
            .set_lexical(retriever, sessions, record_time);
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
        speaker: Option<String>,
    ) -> RecallResult<()> {
        let id = metadata.memory_id();
        let analyzed = lexical_terms(&text);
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
                speaker,
                row: metadata,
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
            .and_then(|pending| pending.speaker.clone())
    }

    fn pending(&self, id: MemoryId) -> Option<(&MemoryMetadata, &str)> {
        self.encodes
            .get(&id)
            .map(|pending| (&pending.row, pending.text.as_str()))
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
                    .speaker
                    .as_ref()
                    .is_some_and(|name| speakers.is_some_and(|cue| cue.names(name)))
            {
                score = 1.0;
            }
            if let Some(work) = work.as_deref_mut() {
                work.score_pending();
            }
            if score > 0.0 {
                if out.len() as u64 >= ceiling {
                    return Err(ResidentSpaceRecordsError::SearchBudget {
                        resource: "lexical candidate",
                        limit: ceiling,
                    }
                    .into());
                }
                out.push(ranked(*id, score as f32));
            }
        }
        Ok(())
    }

    fn vector_candidates(
        &self,
        checkpoint: impl Fn() -> RecallResult<()>,
        lane: &SemanticLane<'_>,
        accepts: &impl Fn(&MemoryMetadata) -> RecallResult<bool>,
        out: &mut Vec<RankedItem>,
        mut work: Option<&mut LaneWork>,
        diversity: &mut Diversity,
    ) -> RecallResult<()> {
        let (model, query_vector) = lane.vector;
        let threshold = lane.threshold;
        let ceiling = lane.budget.candidates();
        for (id, pending) in &self.encodes {
            let (row, vector) = (&pending.row, &pending.vector);
            checkpoint()?;
            if let Some(work) = work.as_deref_mut() {
                work.rows_visited = work.rows_visited.saturating_add(1);
            }
            if self.is_tombstoned(*id) || !row.is_active() || row.embedding_model_fp != model {
                continue;
            }
            if !LaneWork::check_candidate(work.as_deref_mut(), || accepts(row))? {
                continue;
            }
            diversity.note(row, vector)?;
            let score = crate::vsa::cosine(query_vector, vector);
            let retained = score.is_finite() && score > 0.0 && score >= threshold;
            if let Some(work) = work.as_deref_mut() {
                work.rows_scored = work.rows_scored.saturating_add(1);
                work.confidence_rejections = work
                    .confidence_rejections
                    .saturating_add(u64::from(!retained));
            }
            if retained {
                enforce_ceiling(out.len() as u64 + 1, ceiling)?;
                out.push(ranked(*id, score.min(1.0)));
            }
        }
        Ok(())
    }

    /// Pending encodes belong to this generation and use identifiers it has never held.
    fn validate_encodes(
        &self,
        context: &ExecutionContext<'_>,
        resident: &ResidentSpaceUse,
        table: &MemoryTable,
    ) -> RecallResult<()> {
        for (&id, encode) in &self.encodes {
            context.check()?;
            resident.check_search_row(id, &encode.row)?;
            if resident.read_memory_row_from(table, id)?.is_some() {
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
/// hit's [`RecallWeight::factor`]; a `Consolidated` hit ranks at the best such
/// score among itself and the sources it replaced in the page.
pub struct ResidentMemoryHit {
    speaker: Option<String>,
    matched_statements: Vec<MatchedStatement>,
    exchange: Vec<ExchangeMember>,
    statement_supported: bool,
    row: MemoryMetadata,
    row_source: HitRowSource,
    text: String,
    ranking: FusedItem,
    edges: Option<MemoryEdgePage>,
    weight: RecallWeight,
}

impl ResidentMemoryHit {
    fn new(
        row: MemoryMetadata,
        row_source: HitRowSource,
        text: String,
        ranking: FusedItem,
        edges: Option<MemoryEdgePage>,
        weight: RecallWeight,
    ) -> Self {
        Self {
            speaker: None,
            row,
            row_source,
            text,
            ranking,
            matched_statements: Vec::new(),
            exchange: Vec::new(),
            statement_supported: false,
            edges,
            weight,
        }
    }

    /// What the recall read about this hit beyond its fused rank.
    pub fn weight(&self) -> RecallWeight {
        self.weight
    }

    pub fn take_speaker(&mut self) -> Option<String> {
        self.speaker.take()
    }

    pub fn take_exchange(&mut self) -> Vec<ExchangeMember> {
        std::mem::take(&mut self.exchange)
    }

    pub fn take_matched_statements(&mut self) -> Vec<MatchedStatement> {
        std::mem::take(&mut self.matched_statements)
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
/// read time. Nothing here is stored: salience decays and the stale flag
/// follows the claims as they stand when the recall runs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecallWeight {
    salience_now: f32,
    usage: SpaceMemoryUsage,
    stale: bool,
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
        self.stale
    }

    /// The largest [`factor`](Self::factor) any weight reaches: full
    /// salience, the highest usage prior, current evidence.
    pub const MAX_FACTOR: f64 = 1.5;

    /// The multiplier on the hit's RRF score:
    /// `(0.5 + 0.5·salience_now) · prior`, halved for stale evidence, with
    /// `salience_now` read within `[0, 1]`. Never above [`Self::MAX_FACTOR`].
    pub fn factor(&self) -> f64 {
        let salience = 0.5 + 0.5 * f64::from(self.salience_now.clamp(0.0, 1.0));
        let stale = if self.stale { 0.5 } else { 1.0 };
        salience * f64::from(self.prior()) * stale
    }
}

/// The hits a recall hydrates, in order, with the weight each was ranked by.
struct WeighedRanks {
    statements: HashMap<MemoryId, Vec<StatementId>>,
    statement_trace: StatementTracePairs,
    items: Vec<FusedItem>,
    weights: HashMap<MemoryId, RecallWeight>,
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

/// `(namespace, space, memory, statement)` evidence index key.
type EvidenceKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// Reads hits' weights inside one recall snapshot, each table opened once.
struct RecallWeigher {
    usage: SpaceUsageReader,
    evidence: redb::ReadOnlyTable<EvidenceKey, ()>,
    statements: redb::ReadOnlyTable<[u8; 16], StatementMetadata>,
    scope: RowScope,
    read_at_unix_nanos: u64,
    salience_floor: f32,
    #[cfg(test)]
    usage_lookups: std::cell::Cell<usize>,
    #[cfg(test)]
    evidence_accesses: std::cell::Cell<usize>,
}

impl RecallWeigher {
    fn open(
        txn: &redb::ReadTransaction,
        scope: RowScope,
        inputs: &ExactRecallInputs<'_>,
    ) -> RecallResult<Self> {
        Ok(Self {
            usage: SpaceUsageReader::open(txn, scope).map_err(usage_fault)?,
            evidence: txn
                .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                .map_err(ResidentSpaceRecordsError::from)?,
            statements: brain_metadata::space_stats::statement_snapshot(txn)
                .map_err(ResidentSpaceRecordsError::from)?,
            scope,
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
                row.created_at_unix_nanos,
                &usage,
                self.read_at_unix_nanos,
            );
            if salience_now < self.salience_floor {
                return Ok(None);
            }
            Ok(Some(RecallWeight {
                salience_now,
                usage,
                stale: false,
            }))
        })
    }

    /// `weight` with its stale flag read from the claims committed `memory`
    /// evidences.
    fn with_evidence(
        &self,
        mut weight: RecallWeight,
        memory: MemoryId,
    ) -> RecallResult<RecallWeight> {
        #[cfg(test)]
        self.evidence_accesses.set(self.evidence_accesses.get() + 1);
        weight.stale = self.evidence_withdrawn(memory)?;
        Ok(weight)
    }

    /// Whether `memory` evidences between one and [`STALE_EVIDENCE_CLAIMS`]
    /// claims and every one was withdrawn by an operation.
    fn evidence_withdrawn(&self, memory: MemoryId) -> RecallResult<bool> {
        let memory = memory.to_be_bytes();
        let (namespace, space) = (self.scope.namespace_id, self.scope.space_id_bytes);
        let entries = self
            .evidence
            .range((namespace, space, memory, [0; 16])..=(namespace, space, memory, [0xFF; 16]))
            .map_err(ResidentSpaceRecordsError::from)?;
        let mut claims = 0_usize;
        for entry in entries {
            let (key, _) = entry.map_err(ResidentSpaceRecordsError::from)?;
            let Some(claim) = self
                .statements
                .get(&key.value().3)
                .map_err(ResidentSpaceRecordsError::from)?
            else {
                continue;
            };
            claims += 1;
            if claims > STALE_EVIDENCE_CLAIMS || !withdrawn_by_operation(claim.value().currency) {
                return Ok(false);
            }
        }
        Ok(claims > 0)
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
    matched_questions: HashMap<MemoryId, (MatchedQuestion, f32)>,
    claim: Option<ClaimOutcome>,
    metrics: Option<ExactRecallMetrics>,
}

impl ExactRecallOutput {
    pub fn into_parts(self) -> (Vec<ResidentMemoryHit>, Option<ExactRecallMetrics>) {
        (self.hits, self.metrics)
    }

    /// Takes the winning committed questions and their exact similarity scores.
    pub fn take_matched_questions(&mut self) -> HashMap<MemoryId, (MatchedQuestion, f32)> {
        std::mem::take(&mut self.matched_questions)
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
        AccessStrategy::ExactVectorScan { .. } | AccessStrategy::Ann => {
            ObservedOperator::SemanticAccess
        }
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

#[derive(Default)]
pub struct ExactRecallMetrics {
    elapsed: Duration,
    observations: [Option<(Estimate, Option<OperatorMetrics>)>; ObservedOperator::ALL.len()],
    lexical: Option<RecallLaneMetrics>,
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
    graph_only: Vec<RankedItemId>,
    occurrence: brain_protocol::ops::memory::RecallTraceOccurrence,
    diagnostics: RecallTraceDiagnostics,
}

impl ExactRecallMetrics {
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
    fn check_candidate(
        work: Option<&mut Self>,
        predicate: impl FnOnce() -> RecallResult<bool>,
    ) -> RecallResult<bool> {
        let Some(work) = work else {
            return predicate();
        };
        let mut result = Ok(false);
        work.predicate.evaluate(|| {
            result = predicate();
            matches!(result, Ok(true))
        });
        result
    }

    fn access_rows(&self) -> u64 {
        self.rows_visited.saturating_add(self.posting_entries)
    }

    fn visit_vector_row(&mut self, active: bool) {
        self.rows_visited = self.rows_visited.saturating_add(1);
        self.dead_rows = self.dead_rows.saturating_add(u64::from(!active));
    }

    fn score_vector_row(&mut self, retained: bool) {
        self.frame_opens = self.frame_opens.saturating_add(1);
        self.rows_scored = self.rows_scored.saturating_add(1);
        self.confidence_rejections = self
            .confidence_rejections
            .saturating_add(u64::from(!retained));
    }

    fn record_frame_reads(&mut self, reads: FrameReadWork) {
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
    row_cap: u64,
    budget: OperatorBudget,
    vector: QueryVector<'a>,
    /// A candidate is retained only when its cosine score reaches this value.
    threshold: f32,
}

struct RecallPipeline<'a, 'inputs> {
    statements: Vec<AdmittedStatementLane<'a, 'inputs>>,
    lexical: Option<OperatorBudget>,
    semantic: Option<SemanticLane<'inputs>>,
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
    restorable_tombstones: bool,
}

impl RecallRead<'_> {
    fn ranked_memory(
        self,
        resident: &ResidentSpaceUse,
        id: MemoryId,
    ) -> Result<Option<MemoryMetadata>, ResidentSpaceRecordsError> {
        if self.restorable_tombstones {
            resident.read_memory_row_from(self.table, id)
        } else {
            resident.read_memory_from(self.table, id)
        }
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
}

impl<'a, 'inputs> RecallPipeline<'a, 'inputs> {
    fn validate(
        plan: &PhysicalPlan,
        inputs: &'a ExactRecallInputs<'inputs>,
        envelope: QueryBudget,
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
            PhysicalPlan::Access(_) => return Err(invalid),
        };
        let fusion = ranked.budget();

        let mut lexical = None;
        let mut statements = None;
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
                AccessStrategy::ExactVectorScan { row_cap } if semantic.is_none() => {
                    envelope.admit(&[budget])?;
                    enforce_ceiling(budget.rows(), SCAN_ROWS)?;
                    enforce_ceiling(budget.candidates(), SCAN_ROWS)?;
                    semantic = Some(SemanticLane {
                        row_cap,
                        budget,
                        vector: inputs
                            .vector
                            .ok_or(QueryExecutionError::InvalidRecallPlan)?,
                        threshold: inputs.threshold,
                    });
                }
                AccessStrategy::StatementPostings if statements.is_none() => {
                    envelope.admit(&[budget])?;
                    enforce_ceiling(
                        budget.candidates(),
                        (limit.get() as u64).min(STATEMENT_CANDIDATES),
                    )?;
                    enforce_ceiling(budget.candidates(), budget.rows())?;
                    statements = Some(
                        inputs
                            .statements
                            .admit(budget.candidates().min(inputs.statement_candidates.get()))?,
                    );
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
        let statements = statements.unwrap_or_default();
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
struct ClaimReadPlan {
    subject: EntityId,
    qname: String,
    namespace: String,
    name: String,
    budget: OperatorBudget,
}

impl ClaimReadPlan {
    fn validate(lane: &ClaimLane, envelope: QueryBudget) -> RecallResult<Self> {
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
    lane: &ClaimReadPlan,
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

/// Keeps a claim only while one of its evidence memories is active in the pinned generation and
/// not forgotten by the reading transaction, and cites only those.
fn retain_active_claims(
    context: &ExecutionContext<'_>,
    memories: &MemoryTable,
    scope: RowScope,
    overlay: Option<&RecallTxnOverlay>,
    claims: Vec<CellClaim>,
) -> RecallResult<Vec<CellClaim>> {
    let kept = retain_live_cites(claims, |id| {
        context.check()?;
        if overlay.is_some_and(|overlay| overlay.is_tombstoned(id)) {
            return Ok(false);
        }
        let row = memories
            .get(id.to_be_bytes())
            .map_err(ResidentSpaceRecordsError::from)?
            .map(|row| row.value());
        Ok(row.is_some_and(|row| {
            row.is_active()
                && row.namespace_id == scope.namespace_id
                && row.space_id_bytes == scope.space_id_bytes
        }))
    })?;
    context.check()?;
    Ok(kept)
}

/// Keeps each claim with only the cites `is_live` accepts; a claim left with none is dropped.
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

#[derive(Default)]
struct RecallGraphWalk {
    peers: HashMap<MemoryId, f64>,
    entries: usize,
    truncated: u64,
}

impl ResidentSpaceUse {
    fn expand_graph(
        &self,
        read: RecallRead<'_>,
        seeds: &[FusedItem],
        accepts: &impl Fn(&MemoryMetadata) -> RecallResult<bool>,
        limits: GraphWalkLimits,
        overlay: Option<&RecallTxnOverlay>,
    ) -> RecallResult<RecallGraphWalk> {
        let RecallRead {
            context,
            snapshot,
            table,
            ..
        } = read;
        let mut walk = RecallGraphWalk::default();
        for item in seeds {
            context.check()?;
            let seed = memory_id_for_hydration(item.id)?;
            let allowance = limits.fanout.min(limits.edge_entries - walk.entries);
            let pending = overlay.map_or(&[][..], |overlay| overlay.edges_at(seed));
            let mut committed_seen = HashSet::new();
            let mut visit = |from, kind, to| -> RecallResult<()> {
                if overlay.is_some_and(|overlay| overlay.unlink_matches(from, kind, to)) {
                    return Ok(());
                }
                let peer = if from == seed { to } else { from };
                if peer == seed || overlay.is_some_and(|overlay| overlay.is_tombstoned(peer)) {
                    return Ok(());
                }
                let committed;
                let row = match overlay.and_then(|overlay| overlay.pending(peer)) {
                    Some((row, _)) => row,
                    None => {
                        committed = self.read_edge_peer(table, peer)?;
                        &committed
                    }
                };
                if row.is_active() && !row.is_tombstoned() && accepts(row)? {
                    // The strongest supporting seed contributes at most half its unweighted score.
                    let contribution = item.fused_score * 0.5;
                    walk.peers
                        .entry(peer)
                        .and_modify(|score| *score = score.max(contribution))
                        .or_insert(contribution);
                }
                Ok(())
            };
            let (mut visited, mut truncated) = visit_memory_incident_edges_bounded(
                snapshot.txn,
                seed,
                |error| QueryExecutionError::from(ResidentSpaceRecordsError::from(error)),
                || context.check().map_err(QueryExecutionError::from),
                allowance,
                |incoming, kind, peer, _| {
                    let (from, to) = if incoming { (peer, seed) } else { (seed, peer) };
                    if !pending.is_empty() {
                        committed_seen.insert((from, kind, to));
                    }
                    visit(from, kind, to)
                },
            )?;
            if !truncated {
                for edge in pending {
                    if visited == allowance {
                        truncated = true;
                        break;
                    }
                    visited += 1;
                    context.check()?;
                    if !committed_seen.contains(&(edge.from, edge.kind, edge.to))
                        && !(edge.kind.is_symmetric()
                            && committed_seen.contains(&(edge.to, edge.kind, edge.from)))
                    {
                        visit(edge.from, edge.kind, edge.to)?;
                    }
                }
            }
            walk.entries += visited;
            walk.truncated += u64::from(truncated);
        }
        Ok(walk)
    }

    pub fn execute_exact_recall<K: SubjectDataKeys>(
        &self,
        plan: &ExactRecallPlan,
        deadline: QueryDeadline,
        mut inputs: ExactRecallInputs<'_>,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        mut keys: impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        capture_trace: bool,
    ) -> Result<ExactRecallOutput, QueryExecutionError> {
        let budget = QueryBudget::new(OperatorBudget::new(
            CANDIDATES,
            CANDIDATES,
            TEXT_BYTES,
            RETURNED_EDGES,
        ));
        let occurrence_deadline = deadline.expires_at();
        let context = ExecutionContext::new(plan.scope(), self, deadline, budget)?;
        context.check()?;
        if let Some(eligibility) = &inputs.eligibility {
            eligibility.check_generation(context.scope().identity())?;
        }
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
        let mut hits = Vec::new();
        let mut matched_questions = HashMap::new();
        if let (Some(metrics), Some(claim)) = (&mut metrics, plan.claim()) {
            metrics.register(claim.leaf());
        }
        let mut retrieval_end = inputs.retrieval_end.take();
        if let Some(plan) = plan.pipeline() {
            let pipeline = RecallPipeline::validate(plan, &inputs, context.budget())?;
            if let Some(metrics) = &mut metrics {
                metrics.register(plan);
            }
            let tokenize_start = pipeline.lexical.and(started).map(|_| Instant::now());
            let terms: HashSet<_> = if pipeline.lexical.is_some() {
                let terms = lexical_terms(inputs.cue);
                if let Some(metrics) = &mut metrics {
                    metrics.diagnostics.lexical_terms = terms
                        .iter()
                        .take(TRACE_SAMPLE)
                        .map(|term| trace_text(term))
                        .collect();
                }
                terms.into_iter().collect()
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
            {
                hits = context.with_snapshot(|snapshot| {
                    let txn = snapshot.txn;
                    let check = CandidateCheck {
                        snapshot: txn,
                        predicate: inputs
                            .eligibility
                            .as_ref()
                            .map(|eligibility| eligibility.predicate),
                        fault: RefCell::new(None),
                    };
                    let candidate = |row: &MemoryMetadata| accepts(row) && check.accepts(row);
                    let eligible = |row: &MemoryMetadata| {
                        if !accepts(row) {
                            return Ok(false);
                        }
                        if check.predicate.is_some() {
                            let accepted = check.evaluate(row)?;
                            context.check()?;
                            return Ok(accepted);
                        }
                        Ok(true)
                    };
                    let checkpoint = || -> RecallResult<()> {
                        check.check()?;
                        Ok(context.check()?)
                    };
                    let table = txn
                        .open_table(MEMORIES_TABLE)
                        .map_err(ResidentSpaceRecordsError::from)?;
                    if let Some(overlay) = inputs.overlay.as_ref() {
                        overlay.validate_encodes(&context, self, &table)?;
                    }
                    if let Some(lane) = &pipeline.semantic {
                        let rows = table.len().map_err(ResidentSpaceRecordsError::from)?;
                        if rows > lane.row_cap {
                            return Err(ResidentSpaceRecordsError::SearchBudget {
                                resource: "row",
                                limit: lane.row_cap,
                            }
                            .into());
                        }
                    }

                    let mut lane_ordering = Duration::ZERO;
                    let mut overlay_elapsed = Duration::ZERO;
                    let mut lexical = Vec::new();
                    if let Some(budget) = pipeline.lexical {
                        let lexical_start = tokenize_elapsed.map(|_| Instant::now());
                        let mut counters = metrics.is_some().then(LexicalCounters::default);
                        let traversal =
                            LexicalTraversal::new(budget.candidates() as usize, checkpoint)
                                .with_speakers(speakers.as_ref());
                        let traversal = match counters.as_mut() {
                            Some(counters) => traversal.with_counters(counters),
                            None => traversal,
                        };
                        let traversal = match inputs.overlay.as_ref() {
                            Some(overlay) => traversal.with_overlay(overlay),
                            None => traversal,
                        };
                        lexical = self.lexical_candidates_checked(
                            txn, &table, &terms, &candidate, &mut keys, traversal,
                        )?;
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
                        let ordering_start = lexical_start.map(|_| Instant::now());
                        order_lane(&mut lexical);
                        context.check()?;
                        if let (
                            Some(metrics),
                            Some(work),
                            Some(start),
                            Some(tokenize),
                            Some(ordering),
                        ) = (
                            &mut metrics,
                            work,
                            lexical_start,
                            tokenize_elapsed,
                            ordering_start,
                        ) {
                            lane_ordering = ordering.elapsed();
                            let access_elapsed =
                                tokenize.saturating_add(ordering.duration_since(start));
                            if terms.is_empty() {
                                metrics.record(
                                    ObservedOperator::LexicalAccess,
                                    observation(0, 0, 0, 0, access_elapsed),
                                );
                            } else {
                                metrics.record_lane(
                                    ObservedOperator::LexicalAccess,
                                    ObservedOperator::LexicalFilter,
                                    &work,
                                    lexical.len() as u64,
                                    access_elapsed,
                                );
                            }
                            metrics.lexical = Some(work.finish(
                                budget,
                                &lexical,
                                access_elapsed.saturating_add(lane_ordering),
                            ));
                        }
                    }

                    let read = RecallRead {
                        context: &context,
                        snapshot,
                        table: &table,
                        restorable_tombstones: inputs.restorable_tombstones
                            && check.predicate.is_some(),
                    };
                    let scope = RowScope::new(self.records.namespace, self.identity().space());
                    let weigher = RecallWeigher::open(txn, scope, &inputs)?;
                    let mut payload_keys = RecallKeys::new(&mut keys);
                    let mut semantic = Vec::new();
                    let limit = pipeline.limit.get();
                    let mut diversity = Diversity::new(if limit > 1 {
                        inputs.diversity_threshold
                    } else {
                        0.0
                    });
                    if let Some(lane) = &pipeline.semantic {
                        let start = metrics.is_some().then(Instant::now);
                        let mut work = metrics.is_some().then(LaneWork::default);
                        let committed = table.len().map_err(ResidentSpaceRecordsError::from)?;
                        let pending_rows = inputs
                            .overlay
                            .as_ref()
                            .map_or(0, |overlay| overlay.encodes.len() as u64);
                        if committed.saturating_add(pending_rows) > lane.row_cap {
                            return Err(ResidentSpaceRecordsError::SearchBudget {
                                resource: "row",
                                limit: lane.row_cap,
                            }
                            .into());
                        }
                        semantic = self.scan_recall_vectors(
                            read,
                            lane,
                            &eligible,
                            &mut payload_keys,
                            work.as_mut(),
                            &mut diversity,
                        )?;
                        if let Some(overlay) = inputs.overlay.as_ref() {
                            let overlay_start = metrics.is_some().then(Instant::now);
                            overlay.vector_candidates(
                                checkpoint,
                                lane,
                                &eligible,
                                &mut semantic,
                                work.as_mut(),
                                &mut diversity,
                            )?;
                            overlay.drop_tombstoned(&mut semantic);
                            if let Some(start) = overlay_start {
                                overlay_elapsed = overlay_elapsed.saturating_add(start.elapsed());
                            }
                        }
                        checkpoint()?;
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

                    let mut claim_evidence = ClaimEvidenceRanking::default();
                    let mut by_memory: HashMap<MemoryId, Vec<StatementId>> = HashMap::new();
                    let mut seen_support = HashSet::new();
                    let mut statement_trace = StatementTracePairs::default();
                    let mut statement_rows = 0_u64;
                    let mut statement_candidates = 0_u64;
                    let mut statement_elapsed = Duration::ZERO;
                    for lane in &pipeline.statements {
                        let budget = lane.budget();
                        let start = metrics.is_some().then(Instant::now);
                        let mut matches = tracing::trace_span!("statement_lane", lane = lane.tag())
                            .in_scope(|| {
                                statement_matches(
                                    self,
                                    read,
                                    &inputs,
                                    lane,
                                    &eligible,
                                    &mut payload_keys,
                                    capture_trace,
                                )
                            })?;
                        if let (Some(metrics), Some(start)) = (&mut metrics, start) {
                            let elapsed = start.elapsed();
                            let work = LaneWork {
                                rows_visited: matches.candidates_read,
                                ..LaneWork::default()
                            };
                            statement_rows += matches.candidates_read;
                            statement_candidates += matches.ranked.len() as u64;
                            statement_elapsed += elapsed;
                            let mut lane_metrics = work.finish(budget, &matches.ranked, elapsed);
                            lane_metrics.statement_exhaustion = lane.exhaustion();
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
                            statement_trace.promotions.extend(promotions);
                            statement_trace.support.extend(support);
                        }
                        for (memory, statements) in matches.take_support() {
                            by_memory.entry(memory).or_default().extend(
                                statements
                                    .into_iter()
                                    .filter(|&statement| seen_support.insert((statement, memory))),
                            );
                        }
                        claim_evidence.add(matches.ranked)?;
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
                    if let Some(end) = retrieval_end.as_deref_mut() {
                        *end = Some(Instant::now());
                    }
                    let fusion_start = metrics.is_some().then(Instant::now);
                    context.check()?;
                    let mut lanes = fusion_lanes(&pipeline, semantic, lexical);
                    if !pipeline.statements.is_empty() {
                        lanes.push((Retriever::Statement, claim_evidence.into_ranked()));
                    }
                    admit_fusion(&context, &lanes, pipeline.fusion.candidates())?;
                    let mut ranks =
                        fuse_rrf(&lanes, pipeline.rrf_k, &PerRetrieverWeights::default());
                    context.check()?;
                    let occurrences = occurrences::occurrence_walk(
                        self,
                        read,
                        &inputs,
                        &candidate,
                        occurrence_deadline,
                        &ranks,
                        &weigher,
                    );
                    checkpoint()?;
                    let occurrences = occurrences?;
                    let mut graph_elapsed = Duration::ZERO;
                    if let Some(graph_budget) = pipeline.graph_budget {
                        let graph_start = metrics.is_some().then(Instant::now);
                        let seeds = &ranks[..ranks.len().min(GRAPH_SEEDS)];
                        let walk = self.expand_graph(
                            read,
                            seeds,
                            &eligible,
                            GraphWalkLimits::new(graph_budget, inputs.limits),
                            inputs.overlay.as_ref(),
                        )?;
                        if let Some(metrics) = &mut metrics {
                            metrics.diagnostics.graph_seed_ids = seeds
                                .iter()
                                .map(|item| memory_id_for_hydration(item.id).map(|id| id.raw()))
                                .collect::<RecallResult<_>>()?;
                            metrics.diagnostics.graph_truncations = walk.truncated;
                        }
                        let peers = walk.peers;
                        let mut graph_ranked: Vec<_> = peers
                            .iter()
                            .map(|(&id, &score)| ranked(id, score as f32))
                            .collect();
                        order_lane(&mut graph_ranked);
                        let mut direct = HashMap::new();
                        if !peers.is_empty() {
                            for (at, item) in ranks.iter().enumerate() {
                                if at.is_multiple_of(CHECKPOINT_INTERVAL) {
                                    context.check()?;
                                }
                                let id = memory_id_for_hydration(item.id)?;
                                if peers.contains_key(&id) {
                                    direct.insert(id, at);
                                }
                            }
                        }
                        for item in &graph_ranked {
                            let id = memory_id_for_hydration(item.id)?;
                            let score = peers[&id];
                            let contribution = RetrieverContribution {
                                retriever: Retriever::Graph,
                                rank: item.rank,
                                raw_score: item.score,
                            };
                            if let Some(&at) = direct.get(&id) {
                                ranks[at].fused_score += score;
                                ranks[at].contributing.push(contribution);
                            } else if ranks.len() < pipeline.fusion.candidates() as usize {
                                ranks.push(FusedItem {
                                    id: item.id,
                                    fused_score: score,
                                    contributing: vec![contribution],
                                    rerank_score: None,
                                });
                                if let Some(metrics) = &mut metrics {
                                    metrics.graph_only.push(item.id);
                                }
                            } else {
                                if let Some(metrics) = &mut metrics {
                                    metrics.diagnostics.graph_truncations += 1;
                                }
                                continue;
                            }
                            if let Some(metrics) = &mut metrics {
                                if metrics.diagnostics.graph_peer_ids.len() < TRACE_SAMPLE {
                                    metrics.diagnostics.graph_peer_ids.push(id.raw());
                                }
                            }
                        }
                        if !graph_ranked.is_empty() {
                            sort_by_fused_score(&mut ranks);
                        }
                        if let (Some(metrics), Some(start)) = (&mut metrics, graph_start) {
                            graph_elapsed = start.elapsed();
                            let work = LaneWork {
                                rows_visited: walk.entries as u64,
                                ..LaneWork::default()
                            };
                            metrics.record(
                                ObservedOperator::GraphExpand,
                                observation(
                                    work.access_rows(),
                                    graph_ranked.len() as u64,
                                    0,
                                    0,
                                    graph_elapsed,
                                ),
                            );
                            metrics.graph =
                                Some(work.finish(graph_budget, &graph_ranked, graph_elapsed));
                        }
                    }
                    let occurrence =
                        occurrences.merge(&mut ranks, pipeline.fusion.candidates() as usize);
                    if let Some(metrics) = &mut metrics {
                        metrics.occurrence = occurrence;
                    }
                    let mut score_sample = HashMap::new();
                    if let Some(metrics) = &mut metrics {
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
                        space: self,
                        read,
                        weigher: &weigher,
                        overlay: inputs.overlay.as_ref(),
                        edges: DerivedFromReads::new(txn, inputs.overlay.as_ref()),
                    };
                    let mut weighing =
                        BoundedWeighing::new(limit).require_complete(diversity.active(limit));
                    weighing.weigh_candidates(&mut reads, ranks)?;
                    let fused = weighing.len() as u64;
                    if let (Some(metrics), Some(start)) = (&mut metrics, fusion_start) {
                        let ranked_lanes =
                            lanes.len() + usize::from(pipeline.graph_budget.is_some());
                        let slot = if ranked_lanes == 1 {
                            ObservedOperator::SingleLaneRrf
                        } else {
                            ObservedOperator::Fuse
                        };
                        let elapsed = lane_ordering
                            .saturating_add(start.elapsed())
                            .saturating_sub(graph_elapsed);
                        let rank_inputs = lanes
                            .iter()
                            .fold(0_u64, |sum, (_, lane)| {
                                sum.saturating_add(lane.len() as u64)
                            })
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

                    let (mut ranks, weights) = weighing.finish(|| Ok(context.check()?))?;
                    let limit_inputs = ranks.len() as u64;
                    let limit_start = metrics.is_some().then(Instant::now);
                    if let Some(metrics) = &mut metrics {
                        for (at, item) in ranks.iter().enumerate() {
                            if at.is_multiple_of(CHECKPOINT_INTERVAL) {
                                context.check()?;
                            }
                            if let Some(&slot) = score_sample.get(&item.id) {
                                let score = &mut metrics.diagnostics.scores[slot];
                                score.rank_before_diversity = Some(at as u32);
                                let id = memory_id_for_hydration(item.id)?;
                                if weights.contains_key(&id) {
                                    score.after_weight = Some(item.fused_score);
                                }
                            }
                        }
                    }
                    diversity.promote(&mut ranks, limit, || Ok(context.check()?))?;
                    if let Some(metrics) = &mut metrics {
                        for (at, item) in ranks.iter().enumerate() {
                            if at.is_multiple_of(CHECKPOINT_INTERVAL) {
                                context.check()?;
                            }
                            if let Some(&slot) = score_sample.get(&item.id) {
                                metrics.diagnostics.scores[slot].rank_after_diversity =
                                    Some(at as u32);
                            }
                        }
                    }
                    drop(diversity);
                    let survivors = ranks.len().min(limit);
                    if let Some(metrics) = &mut metrics {
                        let (kept, dropped) = ranks.split_at(survivors);
                        let mut kept_ranks = Vec::with_capacity(kept.len());
                        for batch in kept.chunks(CHECKPOINT_INTERVAL) {
                            context.check()?;
                            kept_ranks.extend_from_slice(batch);
                        }
                        metrics.dropped_by_limit = Vec::with_capacity(dropped.len());
                        for batch in dropped.chunks(CHECKPOINT_INTERVAL) {
                            context.check()?;
                            metrics
                                .dropped_by_limit
                                .extend(batch.iter().map(|item| item.id));
                        }
                        context.check()?;
                        metrics.fusion_details = std::mem::replace(&mut ranks, kept_ranks);
                    } else {
                        ranks.truncate(survivors);
                    }
                    if let (Some(metrics), Some(start)) = (&mut metrics, limit_start) {
                        let rows = ranks.len() as u64;
                        let elapsed = start.elapsed();
                        metrics.record(
                            ObservedOperator::Limit,
                            observation(rows, limit_inputs, 0, 0, elapsed),
                        );
                        metrics.limit = Some(observation(0, rows, 0, 0, elapsed));
                    }
                    let mut hits = self.hydrate_recall(
                        read,
                        &pipeline,
                        inputs.overlay.as_ref(),
                        WeighedRanks {
                            statements: by_memory,
                            statement_trace,
                            items: ranks,
                            weights,
                        },
                        &mut payload_keys,
                        metrics.as_mut(),
                    )?;
                    self.hydrate_exchanges(
                        read,
                        &mut hits,
                        &eligible,
                        &weigher,
                        &mut payload_keys,
                        &inputs,
                    )?;
                    if let Some(project) = inputs.hit_row_projector {
                        snapshot.project_hit_rows(&hits, project, || context.check())?;
                    }
                    if let (Some(lane), Some(aids)) = (&pipeline.semantic, inputs.question_aids) {
                        let vectors = aids.read_txn().map_err(ResidentSpaceRecordsError::from)?;
                        for hit in &hits {
                            context.check()?;
                            if hit.row_source.is_pending()
                                || hit.ranking.contributing.iter().all(|contribution| {
                                    contribution.retriever == Retriever::Statement
                                })
                            {
                                continue;
                            }
                            let keys = payload_keys.for_subject(&context, hit.row.subject())?;
                            let questions =
                                committed_recall_questions(&vectors, txn, scope, &hit.row, keys)?;
                            if let Some(winner) = best_recall_question(questions, lane.vector.1) {
                                matched_questions.insert(hit.row.memory_id(), winner);
                            }
                        }
                    }
                    Ok(hits)
                })?;
            } else if let (Some(metrics), Some(elapsed)) = (&mut metrics, tokenize_elapsed) {
                metrics.record(
                    ObservedOperator::LexicalAccess,
                    observation(0, 0, 0, 0, elapsed),
                );
            }
        }

        let claim = match &claim_lane {
            Some(lane) => Some(self.read_claim_lane(
                &context,
                lane,
                inputs.overlay.as_ref(),
                metrics.as_mut(),
            )?),
            None => None,
        };

        if let Some(end) = retrieval_end {
            end.get_or_insert_with(Instant::now);
        }
        if let (Some(metrics), Some(start)) = (&mut metrics, started) {
            metrics.elapsed = start.elapsed();
        }
        context.check()?;
        Ok(ExactRecallOutput {
            hits,
            matched_questions,
            claim,
            metrics,
        })
    }

    fn read_claim_lane(
        &self,
        context: &ExecutionContext<'_>,
        lane: &ClaimReadPlan,
        overlay: Option<&RecallTxnOverlay>,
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
            let mut reading = read_cell(txn, scope, DeclaredCell::new(lane.subject, predicate))
                .map_err(|error| ResidentSpaceRecordsError::SearchIndex(error.to_string()))?;
            context.check()?;
            if reading.truncated {
                return Err(ResidentSpaceRecordsError::SearchBudget {
                    resource: "claim row",
                    limit: CLAIM_ROWS as u64,
                }
                .into());
            }
            let memories = txn
                .open_table(MEMORIES_TABLE)
                .map_err(ResidentSpaceRecordsError::from)?;
            let held = reading.claims.len() + reading.contesting.len();
            reading.claims =
                retain_active_claims(context, &memories, scope, overlay, reading.claims)?;
            reading.contesting =
                retain_active_claims(context, &memories, scope, overlay, reading.contesting)?;
            let dropped = held - reading.claims.len() - reading.contesting.len();
            if reading.claims.is_empty() {
                reading.cardinality = None;
            }
            Ok(ClaimOutcome {
                qname: lane.qname.clone(),
                predicate: Some(predicate),
                reading,
                dropped_forgotten: dropped as u64,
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

    fn scan_recall_vectors<K, F>(
        &self,
        read: RecallRead<'_>,
        lane: &SemanticLane<'_>,
        accepts: &impl Fn(&MemoryMetadata) -> RecallResult<bool>,
        keys: &mut RecallKeys<'_, K, F>,
        mut work: Option<&mut LaneWork>,
        diversity: &mut Diversity,
    ) -> RecallResult<Vec<RankedItem>>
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
        let (scan, reads) = self.with_frame_reader(
            snapshot.txn,
            RECALL_FRAME_CACHE_BYTES,
            |reader| -> RecallResult<Vec<RankedItem>> {
                let mut candidates = Vec::new();
                visit_exact_vector_rows(
                    table,
                    lane.row_cap,
                    || Ok(context.check()?),
                    |id, row| {
                        self.check_search_row(id, row)?;
                        if let Some(work) = work.as_deref_mut() {
                            work.visit_vector_row(row.is_active());
                        }
                        if !(row.is_active()
                            || (read.restorable_tombstones && !row.is_hard_forgotten()))
                            || row.embedding_model_fp != model
                        {
                            return Ok(());
                        }
                        if !LaneWork::check_candidate(work.as_deref_mut(), || accepts(row))? {
                            return Ok(());
                        }

                        let row_keys = keys.for_subject(context, row.subject())?;
                        let candidate = reader
                            .read(row, row_keys)
                            .map_err(ResidentSpaceRecordsError::from)?;
                        context.check()?;
                        if let Some(candidate) = candidate {
                            diversity.note(row, &candidate)?;
                            let score = exact_vector_score(vector, &candidate, threshold);
                            if let Some(work) = work.as_deref_mut() {
                                work.score_vector_row(score.is_some());
                            }
                            if let Some(score) = score {
                                enforce_ceiling(
                                    candidates.len() as u64 + 1,
                                    lane.budget.candidates(),
                                )?;
                                candidates.push(ranked(id, score));
                            }
                        }
                        Ok(())
                    },
                )?;
                Ok(candidates)
            },
        );
        if let Some(work) = work {
            work.record_frame_reads(reads);
        }
        scan
    }

    fn hydrate_exchanges<K, F>(
        &self,
        read: RecallRead<'_>,
        hits: &mut [ResidentMemoryHit],
        eligible: &impl Fn(&MemoryMetadata) -> RecallResult<bool>,
        weigher: &RecallWeigher,
        keys: &mut RecallKeys<'_, K, F>,
        inputs: &ExactRecallInputs<'_>,
    ) -> RecallResult<()>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        for hit in hits {
            read.context.check()?;
            let [before, after] = hit.row.exchange_neighbours();
            let mut exchange = Vec::with_capacity(
                1 + usize::from(before.is_some()) + usize::from(after.is_some()),
            );
            let mut remaining = MAX_EXCHANGE_TEXT_BYTES;
            exchange.push(exchange_member(
                &hit.row,
                if inputs.include_text { &hit.text } else { "" },
                hit.speaker.clone(),
                true,
                &mut remaining,
            ));
            for (position, neighbour) in [(0, before), (1, after)] {
                let Some(id) = neighbour else { continue };
                if inputs
                    .overlay
                    .as_ref()
                    .is_some_and(|overlay| overlay.is_tombstoned(id))
                {
                    continue;
                }
                tracing::trace!(
                    target: "brain_planner::exchange_lookup",
                    anchor_slot = hit.row.slot_id,
                    "read exchange neighbour"
                );
                let Some(row) = self.read_memory_from(read.table, id)? else {
                    continue;
                };
                if row.subject() != hit.row.subject()
                    || row.session_id != hit.row.session_id
                    || !eligible(&row)?
                    || (inputs.salience_floor > 0.0 && weigher.weigh(&row, false)?.is_none())
                {
                    continue;
                }
                let row_keys = keys.for_subject(read.context, row.subject())?;
                let speaker = row
                    .open_speaker(Some(row_keys))
                    .map_err(ResidentSpaceRecordsError::from)?;
                let text = if inputs.include_text && remaining > 0 {
                    self.read_text(read.snapshot.txn, &row, row_keys)?
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                let member = exchange_member(&row, &text, speaker, false, &mut remaining);
                if position == 0 {
                    exchange.insert(0, member);
                } else {
                    exchange.push(member);
                }
            }
            hit.exchange = exchange;
            if !inputs.include_text {
                hit.text.clear();
            }
        }
        Ok(())
    }

    fn hydrate_recall<K, F>(
        &self,
        read: RecallRead<'_>,
        pipeline: &RecallPipeline<'_, '_>,
        overlay: Option<&RecallTxnOverlay>,
        ranks: WeighedRanks,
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
        let WeighedRanks {
            mut statements,
            statement_trace,
            items: ranks,
            weights,
        } = ranks;
        let count = ranks.len() as u64;
        enforce_ceiling(count, budget.rows().min(budget.candidates()))?;
        let mut hits = Vec::with_capacity(ranks.len());
        let mut text_allowance = budget.bytes();
        let edge_limit = budget.fanout().min(pipeline.returned_edges);
        let mut edge_allowance = edge_limit;
        const EDGE_ENTRY_LIMIT: u64 = 16_384;
        let mut edge_entries_left = EDGE_ENTRY_LIMIT;
        let mut hydrated_bytes = 0_u64;
        for ranking in ranks {
            context.check()?;
            let id = memory_id_for_hydration(ranking.id)?;
            let pending = overlay.and_then(|overlay| overlay.pending(id));
            let (row, row_source) = match pending {
                Some((row, _)) => (row.clone(), HitRowSource::Pending),
                None => (
                    read.ranked_memory(self, id)?
                        .ok_or(ResidentSpaceRecordsError::RankedMemoryMissing)?,
                    HitRowSource::Committed,
                ),
            };
            if overlay.is_some_and(|overlay| overlay.is_tombstoned(id)) {
                continue;
            }
            let text_refusal = || ResidentSpaceRecordsError::SearchBudget {
                resource: "response text byte",
                limit: budget.bytes(),
            };
            text_allowance = text_allowance
                .checked_sub(u64::from(row.text_size))
                .ok_or_else(text_refusal)?;
            let (text, speaker) = if let Some((_, text)) = pending {
                (
                    text.to_owned(),
                    overlay.and_then(|overlay| overlay.pending_speaker(id)),
                )
            } else {
                let row_keys = keys.for_subject(context, row.subject())?;
                let text = self
                    .read_text(snapshot.txn, &row, row_keys)?
                    .unwrap_or_default();
                let speaker = row
                    .open_speaker(Some(row_keys))
                    .map_err(ResidentSpaceRecordsError::from)?;
                (text, speaker)
            };
            context.check()?;
            if metrics.is_some() {
                hydrated_bytes = hydrated_bytes.saturating_add(text.len() as u64);
            }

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
            let mut hit = ResidentMemoryHit::new(row, row_source, text, ranking, edges, weight);
            hit.speaker = speaker;
            hits.push(hit);
        }
        let mut fact_text_exhausted = false;
        if !statements.is_empty() {
            let scope = RowScope::new(self.records.namespace, self.identity().space());
            let mut projection = None;
            let before = text_allowance;
            for hit in &mut hits {
                let id = hit.row.memory_id();
                let Some(ids) = statements.remove(&id) else {
                    continue;
                };
                hit.statement_supported = true;
                if fact_text_exhausted || text_allowance == 0 {
                    fact_text_exhausted = true;
                    continue;
                }
                let projector = match &projection {
                    Some(projector) => projector,
                    None => projection.insert(StatementProjection::open(snapshot.txn)?),
                };
                let row_keys = keys.for_subject(context, hit.row.subject())?;
                (hit.matched_statements, fact_text_exhausted) =
                    projector.project(context, scope, id, row_keys, &ids, &mut text_allowance)?;
            }
            hydrated_bytes += before - text_allowance;
        }
        if let Some(metrics) = metrics {
            metrics.statement_sources = statement_trace.project(&hits);
            if fact_text_exhausted {
                for (_, lane) in &mut metrics.statements {
                    lane.statement_exhaustion
                        .get_or_insert(StatementExhaustion::TextBytes);
                }
            }
            if let Some(start) = started {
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
            self.label_trace_candidates(read, overlay, keys, &hits, metrics)?;
        }
        Ok(hits)
    }

    /// Give each memory a lane surfaced its text, cut to [`TRACE_TEXT_BYTES`]:
    /// a returned memory's hydrated text, otherwise one row read in this
    /// recall's snapshot. A memory hidden by the transaction keeps an empty text. At most [`TRACE_SAMPLE`] candidates
    /// per lane are read, whatever the space holds, and each memory once.
    fn label_trace_candidates<K, F>(
        &self,
        read: RecallRead<'_>,
        overlay: Option<&RecallTxnOverlay>,
        keys: &mut RecallKeys<'_, K, F>,
        hits: &[ResidentMemoryHit],
        metrics: &mut ExactRecallMetrics,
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
                            None => self.read_trace_text(read, overlay, keys, id)?,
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

    /// The text of a ranked candidate outside the returned hits, cut to [`TRACE_TEXT_BYTES`].
    fn read_trace_text<K, F>(
        &self,
        read: RecallRead<'_>,
        overlay: Option<&RecallTxnOverlay>,
        keys: &mut RecallKeys<'_, K, F>,
        id: MemoryId,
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
        let Some(row) = read.ranked_memory(self, id)? else {
            return Ok(None);
        };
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

/// The candidate reads of one recall phase: rows from its memory table or
/// the transaction's pending writes, weights from its weigher, and
/// `DerivedFrom` edges from its snapshot.
struct SnapshotReads<'r> {
    space: &'r ResidentSpaceUse,
    read: RecallRead<'r>,
    weigher: &'r RecallWeigher,
    overlay: Option<&'r RecallTxnOverlay>,
    edges: DerivedFromReads<'r>,
}

impl CandidateReads for SnapshotReads<'_> {
    fn weigh(&mut self, memory: MemoryId) -> RecallResult<Option<(RecallWeight, MemoryKind)>> {
        let committed;
        let (row, pending) = match self.overlay.and_then(|overlay| overlay.pending(memory)) {
            Some((row, _)) => (row, true),
            None => {
                committed = self
                    .read
                    .ranked_memory(self.space, memory)?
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
        self.weigher.with_evidence(weight, memory)
    }

    fn sources(&mut self, summary: MemoryId) -> RecallResult<Option<Vec<MemoryId>>> {
        self.edges.sources(summary)
    }

    fn check(&mut self) -> RecallResult<()> {
        Ok(self.read.context.check()?)
    }
}

fn admit_fusion(
    context: &ExecutionContext<'_>,
    lanes: &[(Retriever, Vec<RankedItem>)],
    ceiling: u64,
) -> RecallResult<()> {
    if lanes.iter().map(|(_, lane)| lane.len()).sum::<usize>() as u64 <= ceiling {
        return Ok(());
    }

    let mut distinct = HashSet::new();
    for (offset, item) in lanes.iter().flat_map(|(_, lane)| lane.iter()).enumerate() {
        if offset % CHECKPOINT_INTERVAL == 0 {
            context.check()?;
        }
        if distinct.len() as u64 == ceiling && !distinct.contains(&item.id) {
            return Err(QueryBudgetError::CeilingExceeded.into());
        }
        distinct.insert(item.id);
    }
    context.check()?;
    Ok(())
}

/// Orders weighed hits by weighted score, highest first; ties keep their
/// fused order.
fn order_weighted(items: &mut [FusedItem]) {
    items.sort_by(|left, right| right.fused_score.total_cmp(&left.fused_score));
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
        let row_budget = row_budget.min(SCAN_ROWS);
        let generation = self.identity();
        let scope = RowScope::new(seed.namespace(), generation.space());
        PublishedSpaceRecords::require_snapshot_owner(txn, generation)
            .map_err(ResidentSpaceRecordsError::from)?;
        deadline.check()?;
        let table = txn
            .open_table(MEMORIES_TABLE)
            .map_err(ResidentSpaceRecordsError::from)?;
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
                    if id == seed.memory_id()
                        || !row.is_active()
                        || row.superseded_by().is_some()
                        || row.embedding_model_fp != seed.embedding_model_fp
                        || !eligible(row)?
                    {
                        return Ok(());
                    }
                    let candidate = reader
                        .read(row, keys)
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

fn best_recall_question(
    questions: Vec<brain_metadata::HypeStoredQuestion>,
    query: &[f32; VECTOR_DIM],
) -> Option<(MatchedQuestion, f32)> {
    questions
        .into_iter()
        .filter_map(|question| {
            let source = match question.source {
                ArtifactQuestionSource::Hyde => MatchedQuestionSourceWire::Hyde,
                ArtifactQuestionSource::Turn => MatchedQuestionSourceWire::Turn,
                ArtifactQuestionSource::Templated => return None,
            };
            let score = crate::vsa::cosine(query, &question.vector);
            score.is_finite().then_some((
                MatchedQuestion {
                    ordinal: u32::from(question.ordinal),
                    source,
                    text: question.text,
                },
                score,
            ))
        })
        .max_by(|(a, score_a), (b, score_b)| {
            score_a
                .partial_cmp(score_b)
                .expect("question scores are finite")
                .then_with(|| b.ordinal.cmp(&a.ordinal))
        })
}

fn exact_vector_score(
    query: &[f32; VECTOR_DIM],
    candidate: &[f32; VECTOR_DIM],
    threshold: f32,
) -> Option<f32> {
    let score = crate::vsa::cosine(query, candidate);
    (score.is_finite() && score > 0.0 && score >= threshold).then(|| score.min(1.0))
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
    items.sort_unstable_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| ranked_id_order(left.id, right.id))
    });
    for (index, item) in items.iter_mut().enumerate() {
        item.rank = index as u32 + 1;
    }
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
        );
        PhysicalPlan::unary(
            limited,
            UnaryOperator::Hydrate {
                include_edges: false,
            },
            budget,
            crate::query::Estimate::Unknown,
        )
    }

    fn recall_inputs() -> ExactRecallInputs<'static> {
        ExactRecallInputs::new("cue", Some(([3; 16], &[0.0; VECTOR_DIM])), 0.0)
    }

    #[test]
    fn memories_recall_row_snapshot() {
        use brain_metadata::{apply_memory_count_delta, read_memory_counts, MemoryCountDelta};

        let (_, query_scope) = physical_scope();
        let identity = query_scope.identity();
        let namespace = NamespaceId::from(7);
        let scope = RowScope::new(namespace, identity.space());
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let id = |slot| MemoryId::pack(namespace.raw(), slot, 1);
        let seed = db.write_txn().unwrap();
        {
            let mut table = seed.open_table(MEMORIES_TABLE).unwrap();
            for slot in 1..=10 {
                let row = MemoryMetadata::new_active(
                    id(slot),
                    namespace,
                    identity.space(),
                    brain_core::SessionId::DEFAULT,
                    slot,
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                table.insert(id(slot).to_be_bytes(), row).unwrap();
                apply_memory_count_delta(
                    &seed,
                    scope,
                    identity,
                    id(slot),
                    MemoryCountDelta::new(0, 0, slot as i64, 0, 0),
                )
                .unwrap();
            }
        }
        seed.commit().unwrap();
        let counts = |txn: &redb::ReadTransaction, memory| {
            read_memory_counts(txn, scope, identity, identity, memory).unwrap()
        };

        let projected = RefCell::new(Vec::new());
        let project = |txn: &redb::ReadTransaction,
                       row: &MemoryMetadata,
                       speaker: Option<&str>,
                       source: HitRowSource| {
            assert_eq!(speaker, Some("Alice"));
            let memory = row.memory_id();
            let stored_counts = match source {
                HitRowSource::Committed => Some(counts(txn, memory)),
                HitRowSource::Pending => None,
            };
            projected.borrow_mut().push((memory, source, stored_counts));
            Ok(())
        };
        let inputs = recall_inputs().with_hit_row_projector(&project);

        let expected = RecordsPhaseSnapshot::read(&db, QueryExecutionError::from, |snapshot| {
            let table = snapshot.txn.open_table(MEMORIES_TABLE).unwrap();
            let pending_id = id(11);
            assert!(table.get(pending_id.to_be_bytes()).unwrap().is_none());
            let hits: Vec<_> = [
                (id(2), HitRowSource::Committed),
                (pending_id, HitRowSource::Pending),
                (id(1), HitRowSource::Committed),
            ]
            .into_iter()
            .map(|(memory, source)| {
                let row = match source {
                    HitRowSource::Committed => {
                        table.get(memory.to_be_bytes()).unwrap().unwrap().value()
                    }
                    HitRowSource::Pending => MemoryMetadata::new_active(
                        memory,
                        namespace,
                        identity.space(),
                        brain_core::SessionId::DEFAULT,
                        11,
                        1,
                        None,
                        brain_core::TrustTier::Observed,
                        MemoryKind::Episodic,
                        [0; 16],
                        0.5,
                        0,
                        1,
                    ),
                };
                let ranking = FusedItem {
                    id: RankedItemId::Memory(memory),
                    fused_score: 0.5,
                    contributing: Vec::new(),
                    rerank_score: None,
                };
                let weight = RecallWeight {
                    salience_now: 0.5,
                    usage: SpaceMemoryUsage::default(),
                    stale: false,
                };
                let mut hit =
                    ResidentMemoryHit::new(row, source, String::new(), ranking, None, weight);
                hit.speaker = Some("Alice".into());
                hit
            })
            .collect();
            let first_counts = counts(snapshot.txn, id(2));
            let last_counts = counts(snapshot.txn, id(1));
            assert_eq!([first_counts.relations(), last_counts.relations()], [2, 1]);
            let expected = [
                (id(2), HitRowSource::Committed, Some(first_counts)),
                (pending_id, HitRowSource::Pending, None),
                (id(1), HitRowSource::Committed, Some(last_counts)),
            ];

            let late = db.write_txn().unwrap();
            apply_memory_count_delta(
                &late,
                scope,
                identity,
                id(1),
                MemoryCountDelta::new(0, 0, 5, 0, 0),
            )
            .unwrap();
            late.commit().unwrap();
            assert_eq!(counts(&db.read_txn().unwrap(), id(1)).relations(), 6);

            snapshot.project_hit_rows(&hits, inputs.hit_row_projector.unwrap(), || Ok(()))?;
            Ok(expected)
        })
        .unwrap();
        assert_eq!(projected.into_inner(), expected);
    }

    #[test]
    fn overlay_vector_candidates_check_eligibility_before_scoring() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use crate::executor::QueryInterrupted;

        let (_, scope) = physical_scope();
        let generation = scope.identity();
        let foreign = SpaceIdentity::new(
            generation.namespace(),
            generation.space(),
            uuid::Uuid::from_u128(3),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let snapshot = db.read_txn().unwrap();
        let snapshot_address = std::ptr::from_ref(&snapshot).addr();
        let mut needle = [0.0; VECTOR_DIM];
        needle[0] = 1.0;
        let model = [3; 16];
        let id = |slot| MemoryId::pack(7, slot, 1);

        for size in [10_u64, 15] {
            let visits = AtomicUsize::new(0);
            let cancel = Arc::new(AtomicBool::new(false));
            let deadline = QueryDeadline::new(
                Instant::now() + Duration::from_secs(10),
                Arc::clone(&cancel),
            );
            let predicate = |txn: &redb::ReadTransaction, row: &MemoryMetadata| {
                assert_eq!(std::ptr::from_ref(txn).addr(), snapshot_address);
                visits.fetch_add(1, Ordering::Relaxed);
                Ok(row.memory_id() == id(10))
            };
            let mut inputs = ExactRecallInputs::new("", Some((model, &needle)), 0.0)
                .with_eligibility(generation, &predicate);
            for slot in 1..=size {
                let mut vector = needle;
                if slot == 10 {
                    vector[1] = 1.0;
                }
                let row = MemoryMetadata::new_active(
                    id(slot),
                    NamespaceId::from(7),
                    generation.space(),
                    brain_core::SessionId::DEFAULT,
                    slot,
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    MemoryKind::Episodic,
                    if slot <= 10 { model } else { [4; 16] },
                    0.5,
                    0,
                    1,
                );
                inputs
                    .overlay_encode(row, String::new(), vector, vec![], None)
                    .unwrap();
            }

            let eligibility = inputs.eligibility.as_ref().unwrap();
            eligibility.check_generation(generation).unwrap();
            assert!(matches!(
                eligibility.check_generation(foreign),
                Err(QueryExecutionError::ScopeMismatch)
            ));
            let check = CandidateCheck {
                snapshot: &snapshot,
                predicate: Some(eligibility.predicate),
                fault: RefCell::new(None),
            };
            let lane = SemanticLane {
                row_cap: size,
                budget: OperatorBudget::new(size, 1, 0, 0),
                vector: (model, &needle),
                threshold: 0.0,
            };
            let overlay = inputs.overlay.as_ref().unwrap();
            let mut candidates = Vec::new();
            let mut work = LaneWork::default();
            let mut diversity = Diversity::new(0.0);
            overlay
                .vector_candidates(
                    || Ok(deadline.check()?),
                    &lane,
                    &|row| check.evaluate(row),
                    &mut candidates,
                    Some(&mut work),
                    &mut diversity,
                )
                .unwrap();
            order_lane(&mut candidates);
            assert_eq!(candidates.len(), 1);
            assert_eq!(candidates[0].id, RankedItemId::Memory(id(10)));
            assert!((candidates[0].score - 1.0 / 2.0_f32.sqrt()).abs() < 1e-6);
            assert_eq!(
                (
                    work.rows_visited,
                    visits.load(Ordering::Relaxed),
                    work.rows_scored
                ),
                (size, 10, 1)
            );

            assert_eq!(work.predicate.evaluations(), 10);
            assert_eq!(work.predicate.rejections(), 9);

            cancel.store(true, Ordering::Relaxed);
            candidates.clear();
            assert!(matches!(
                overlay.vector_candidates(
                    || Ok(deadline.check()?),
                    &lane,
                    &|row| check.evaluate(row),
                    &mut candidates,
                    None,
                    &mut diversity,
                ),
                Err(QueryExecutionError::Interrupted(
                    QueryInterrupted::Cancelled
                ))
            ));
            assert!(candidates.is_empty());
            assert_eq!(visits.load(Ordering::Relaxed), 10);

            let expired = QueryDeadline::new(Instant::now(), Arc::default());
            assert!(matches!(
                overlay.vector_candidates(
                    || Ok(expired.check()?),
                    &lane,
                    &|row| check.evaluate(row),
                    &mut candidates,
                    None,
                    &mut diversity,
                ),
                Err(QueryExecutionError::Interrupted(QueryInterrupted::Deadline))
            ));
            assert!(candidates.is_empty());
            assert_eq!(visits.load(Ordering::Relaxed), 10);

            let refuse = |_: &redb::ReadTransaction, _: &MemoryMetadata| {
                Err(QueryExecutionError::ScopeMismatch)
            };
            let faulting = CandidateCheck {
                snapshot: &snapshot,
                predicate: Some(&refuse),
                fault: RefCell::new(None),
            };
            assert!(matches!(
                overlay.vector_candidates(
                    || Ok(()),
                    &lane,
                    &|row| faulting.evaluate(row),
                    &mut candidates,
                    None,
                    &mut diversity,
                ),
                Err(QueryExecutionError::ScopeMismatch)
            ));
            assert!(candidates.is_empty());
        }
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
            brain_core::SessionId::DEFAULT,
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
        let accepted = RecallPipeline::validate(&plan(GRAPH_FANOUT as u64), &inputs, envelope())
            .expect("fanout at the ceiling validates");
        assert_eq!(
            accepted.graph_budget.map(|budget| budget.fanout()),
            Some(GRAPH_FANOUT as u64)
        );
        assert!(RecallPipeline::validate(
            &plan(GRAPH_FANOUT as u64 + 1),
            &recall_inputs(),
            envelope()
        )
        .is_err());
        assert!(matches!(
            RecallPipeline::validate(&plan(0), &recall_inputs(), envelope()),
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
                        AccessStrategy::ExactVectorScan { row_cap: 100 },
                    ),
                ],
                NonZeroU32::MIN,
                budget,
                crate::query::Estimate::Unknown,
            )
            .expect("two lane fuse")
        };
        let committed_plan = production_shape(ranked());
        let overlaid_plan = production_shape(PhysicalPlan::unary(
            ranked(),
            UnaryOperator::TxnOverlay,
            budget,
            crate::query::Estimate::Unknown,
        ));

        let committed_inputs = recall_inputs();
        let committed =
            RecallPipeline::validate(&committed_plan, &committed_inputs, query_budget())
                .expect("committed plan validates");
        let mut inputs = recall_inputs();
        inputs.attach_txn_overlay();
        assert!(inputs.overlay.as_ref().is_some_and(|o| o.entries == 0));
        let overlaid = RecallPipeline::validate(&overlaid_plan, &inputs, query_budget())
            .expect("empty overlay validates against the overlay plan");

        let lanes = |pipeline: &RecallPipeline<'_, '_>| {
            fusion_lanes(
                pipeline,
                vec![super::ranked(MemoryId::from_raw(2), 0.8)],
                vec![super::ranked(MemoryId::from_raw(1), 0.9)],
            )
            .into_iter()
            .map(|(retriever, items)| {
                (
                    retriever,
                    items.iter().map(|item| item.id).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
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
        );
        assert!(matches!(
            RecallPipeline::validate(
                &production_shape(graph_only),
                &recall_inputs(),
                QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000))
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
            QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000))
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
                QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000))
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
        );
        let overlaid = PhysicalPlan::unary(
            single,
            UnaryOperator::TxnOverlay,
            budget,
            crate::query::Estimate::Unknown,
        );
        let plan = production_shape(overlaid);
        assert!(matches!(
            RecallPipeline::validate(
                &plan,
                &recall_inputs(),
                QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000))
            ),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));

        let semantic = plan_leaf(
            &bound,
            scope,
            AccessStrategy::ExactVectorScan { row_cap: 100 },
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
        )
        .expect("reversed lane plan validates");
        assert_eq!(
            fusion_lanes(
                &pipeline,
                vec![super::ranked(MemoryId::from_raw(2), 0.8)],
                vec![super::ranked(MemoryId::from_raw(1), 0.9)],
            )
            .iter()
            .map(|(retriever, _)| *retriever)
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
        let fused = fuse_rrf(
            &[
                (Retriever::Semantic, semantic),
                (Retriever::Lexical, lexical),
            ],
            30,
            &PerRetrieverWeights::default(),
        );
        assert_eq!(fused[0].fused_score, fused[1].fused_score);
        assert_eq!(
            fused.iter().map(|item| item.id).collect::<Vec<_>>(),
            [RankedItemId::Memory(near), RankedItemId::Memory(far)]
        );
    }
}

fn fusion_lanes(
    pipeline: &RecallPipeline<'_, '_>,
    semantic: Vec<RankedItem>,
    lexical: Vec<RankedItem>,
) -> Vec<(Retriever, Vec<RankedItem>)> {
    let mut lanes = Vec::with_capacity(4);
    if pipeline.semantic.is_some() {
        lanes.push((Retriever::Semantic, semantic));
    }
    if pipeline.lexical.is_some() {
        lanes.push((Retriever::Lexical, lexical));
    }
    lanes
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn exact_recall_observation_counters_saturate() {
        let mut work = LaneWork {
            rows_visited: u64::MAX - 1,
            dead_rows: u64::MAX - 1,
            posting_entries: 2,
            frame_opens: u64::MAX - 1,
            rows_scored: u64::MAX - 1,
            confidence_rejections: u64::MAX - 1,
            ..LaneWork::default()
        };
        for _ in 0..2 {
            work.visit_vector_row(false);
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
    use brain_metadata::tables::statement::metadata_from_statement;
    use brain_metadata::MetadataDb;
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
            }
        }

        fn memory(&self, slot: u64, salience: f32) -> MemoryMetadata {
            let id = MemoryId::pack(self.namespace.raw(), slot, 1);
            let row = MemoryMetadata::new_active(
                id,
                self.namespace,
                self.space,
                SessionId::DEFAULT,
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
            let id = StatementId::new();
            let statement = Statement::new_root(
                id,
                StatementKind::Attribute,
                SubjectRef::Memory(memory),
                PredicateId::from(1),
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
        }

        fn weigh(&self, row: &MemoryMetadata, at: u64, floor: f32) -> Option<RecallWeight> {
            let txn = self.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0)
                .read_at(at)
                .with_salience_floor(floor);
            let weigher = RecallWeigher::open(&txn, self.scope, &inputs).unwrap();
            weigher
                .weigh(row, false)
                .unwrap()
                .map(|weight| weigher.with_evidence(weight, row.memory_id()).unwrap())
        }
    }

    #[test]
    fn salience_floor_skips_usage_and_evidence_at_two_sizes() {
        let space = Space::new();
        let passing = space.memory(1, 0.75);
        let below_floor: Vec<_> = (2..=17).map(|slot| space.memory(slot, 0.25)).collect();

        for count in [4, 16] {
            let txn = space.db.read_txn().unwrap();
            let inputs = ExactRecallInputs::new("cue", None, 0.0)
                .read_at(T0)
                .with_salience_floor(0.5);
            let weigher = RecallWeigher::open(&txn, space.scope, &inputs).unwrap();
            let mut row_visits = 0;
            let mut surviving = Vec::new();
            for row in below_floor[..count].iter().chain(std::iter::once(&passing)) {
                row_visits += 1;
                if let Some(weight) = weigher.weigh(row, false).unwrap() {
                    let id = row.memory_id();
                    assert!(!weigher.with_evidence(weight, id).unwrap().stale);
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
}
