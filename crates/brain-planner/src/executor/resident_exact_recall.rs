use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_core::{EntityId, PredicateId};
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_index::{RankedItem, RankedItemId};
use brain_metadata::tables::edge::{
    derived_by as edge_derived_by, list_memory_edges_from_checked, origin as edge_origin,
    visit_memory_incident_edges, EdgeData, MemoryEdgePage,
};
use brain_metadata::{predicate_lookup_by_qname, DeclScope, PredicateOpError};

use crate::executor::{ExecutionContext, QueryDeadline, QueryExecutionError};
use crate::query::{
    AccessStrategy, ClaimLane, Estimate, ExactRecallPlan, OperatorBudget, OperatorMetrics,
    PhysicalPlan, QueryBudget, QueryBudgetError, RowPredicateSummary, UnaryOperator,
};
use crate::recall_limits::{
    CANDIDATES, CLAIM_ROWS, GRAPH_DEPTH, GRAPH_EDGE_ENTRIES, GRAPH_FANOUT, GRAPH_SEEDS,
    LEXICAL_CANDIDATES, RETURNED_EDGES, SCAN_ROWS, TEXT_BYTES, TXN_OVERLAY_ENTRIES,
};
use crate::resolution::{read_cell, CellClaim, CellReading, DeclaredCell};
use crate::retrieval::fusion::{fuse_rrf, FusedItem, RetrieverContribution};
use crate::retrieval::router::{PerRetrieverWeights, Retriever};

use super::postings::{LexicalCounters, LexicalTraversal, PredicateWork};
use super::*;

const CHECKPOINT_INTERVAL: usize = 64;
const TRACE_SAMPLE: usize = 64;
/// Decoded vector frames one RECALL may keep for reuse. The plaintext lives only
/// for that RECALL; frames beyond the bound are decoded again on demand.
const RECALL_FRAME_CACHE_BYTES: usize = 8 * 1024 * 1024;

type RecallResult<T> = Result<T, QueryExecutionError>;
type MemoryTable = redb::ReadOnlyTable<[u8; 16], MemoryMetadata>;
type QueryVector<'a> = ([u8; 16], &'a [f32; VECTOR_DIM]);

pub struct ExactRecallInputs<'a> {
    cue: &'a str,
    vector: Option<QueryVector<'a>>,
    threshold: f32,
    overlay: Option<RecallTxnOverlay>,
    limits: RecallLimits,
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

struct PendingEncode {
    row: MemoryMetadata,
    text: String,
    vector: [f32; VECTOR_DIM],
    terms: HashSet<String>,
}

#[derive(Clone, Copy)]
struct PendingEdge {
    from: MemoryId,
    kind: EdgeKind,
    to: MemoryId,
    weight: f32,
}

#[derive(Default)]
struct RecallTxnOverlay {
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
            vector,
            threshold,
            overlay: None,
            limits: RecallLimits::default(),
        }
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
    ) -> RecallResult<()> {
        let id = metadata.memory_id();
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
        let terms = lexical_terms(&text).into_iter().collect();
        overlay.encodes.insert(
            id,
            PendingEncode {
                row: metadata,
                text,
                vector,
                terms,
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

    fn is_tombstoned(&self, id: MemoryId) -> bool {
        self.tombstones.contains(&id)
    }

    fn drop_tombstoned(&self, lane: &mut Vec<RankedItem>) {
        lane.retain(|item| match item.id {
            RankedItemId::Memory(id) => !self.is_tombstoned(id),
            _ => true,
        });
    }

    fn pending(&self, id: MemoryId) -> Option<(&MemoryMetadata, &str)> {
        self.encodes
            .get(&id)
            .map(|pending| (&pending.row, pending.text.as_str()))
    }

    fn lexical_candidates(
        &self,
        context: &ExecutionContext<'_>,
        terms: &HashSet<String>,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        ceiling: u64,
        out: &mut Vec<RankedItem>,
        mut work: Option<&mut LaneWork>,
    ) -> RecallResult<()> {
        if terms.is_empty() {
            return Ok(());
        }
        let mut present: HashSet<RankedItemId> = out.iter().map(|item| item.id).collect();
        for (id, pending) in &self.encodes {
            let row = &pending.row;
            context.check()?;
            if let Some(work) = work.as_deref_mut() {
                work.rows_visited = work.rows_visited.saturating_add(1);
            }
            if self.is_tombstoned(*id) || !row.is_active() || row.text_size == 0 {
                if let Some(work) = work.as_deref_mut() {
                    work.dead_rows = work
                        .dead_rows
                        .saturating_add(u64::from(!row.is_active() || self.is_tombstoned(*id)));
                }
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
                Some(work) => work.predicate.evaluate(|| accepts(row)),
                None => accepts(row),
            };
            if !accepted {
                continue;
            }
            let overlap = terms
                .iter()
                .filter(|term| pending.terms.contains(*term))
                .count();
            if let Some(work) = work.as_deref_mut() {
                work.rows_scored = work.rows_scored.saturating_add(1);
            }
            if overlap > 0 {
                if present.insert(RankedItemId::Memory(*id)) && out.len() as u64 >= ceiling {
                    return Err(ResidentSpaceRecordsError::SearchBudget {
                        resource: "lexical candidate",
                        limit: ceiling,
                    }
                    .into());
                }
                out.push(ranked(*id, overlap as f32 / terms.len() as f32));
            }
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
                enforce_ceiling(out.len() as u64 + 1, ceiling)?;
                out.push(ranked(*id, score.min(1.0)));
            }
        }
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

pub struct ResidentMemoryHit {
    row: MemoryMetadata,
    text: String,
    ranking: FusedItem,
    edges: Option<MemoryEdgePage>,
}

impl ResidentMemoryHit {
    pub fn new(
        row: MemoryMetadata,
        text: String,
        ranking: FusedItem,
        edges: Option<MemoryEdgePage>,
    ) -> Self {
        Self {
            row,
            text,
            ranking,
            edges,
        }
    }

    pub fn into_parts(self) -> (MemoryMetadata, String, FusedItem, Option<MemoryEdgePage>) {
        (self.row, self.text, self.ranking, self.edges)
    }
}

pub struct ExactRecallOutput {
    hits: Vec<ResidentMemoryHit>,
    claim: Option<ClaimOutcome>,
    metrics: Option<ExactRecallMetrics>,
}

impl ExactRecallOutput {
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
    const ALL: [Self; 11] = [
        Self::LexicalAccess,
        Self::LexicalFilter,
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
    semantic: Option<RecallLaneMetrics>,
    graph: Option<RecallLaneMetrics>,
    claim: Option<RecallLaneMetrics>,
    fusion: Option<OperatorMetrics>,
    limit: Option<OperatorMetrics>,
    hydration: Option<OperatorMetrics>,
    fusion_details: Vec<FusedItem>,
    dropped_by_limit: Vec<RankedItemId>,
    graph_only: Vec<RankedItemId>,
}

impl ExactRecallMetrics {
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
        .chain(self.graph.iter().map(|metrics| (Retriever::Graph, metrics)))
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
}

impl RecallLaneMetrics {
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

struct RecallPipeline<'a> {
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
struct RecallRead<'a> {
    context: &'a ExecutionContext<'a>,
    snapshot: &'a RecordsPhaseSnapshot<'a>,
    table: &'a MemoryTable,
}

/// The payload key for the current row's subject. Rows sharing a subject reuse the key fetched
/// for the first of them; a change of subject fetches the next.
struct RecallKeys<'f, K, F> {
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

impl<'a> RecallPipeline<'a> {
    fn validate(
        plan: &PhysicalPlan,
        inputs: &ExactRecallInputs<'a>,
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
        if lexical.is_some() && inputs.cue.is_empty() {
            return Err(invalid);
        }
        if graph_budget.is_some() && lexical.is_none() && semantic.is_none() {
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

impl ResidentSpaceUse {
    fn expand_graph(
        &self,
        read: RecallRead<'_>,
        direct: &[FusedItem],
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        limits: GraphWalkLimits,
        overlay: Option<&RecallTxnOverlay>,
    ) -> RecallResult<(Vec<(MemoryId, usize)>, u64)> {
        let RecallRead {
            context,
            snapshot,
            table,
        } = read;
        let txn = snapshot.txn;
        let direct_ids: HashSet<_> = direct
            .iter()
            .filter_map(|item| match item.id {
                RankedItemId::Memory(id) => Some(id),
                _ => None,
            })
            .collect();
        let mut reached = HashMap::<MemoryId, usize>::new();
        let mut seeds = HashSet::new();
        let mut frontier = Vec::new();
        for item in direct {
            if let RankedItemId::Memory(id) = item.id {
                if seeds.insert(id) {
                    frontier.push(id);
                    if frontier.len() == GRAPH_SEEDS {
                        break;
                    }
                }
            }
        }
        let mut entries = 0usize;
        let mut overlay_edges_seen = HashSet::new();
        for depth in 1..=GRAPH_DEPTH {
            context.check()?;
            frontier.sort_unstable();
            let mut next = Vec::new();
            for seed in frontier {
                let mut fanout = 0usize;
                let mut visit =
                    |from: MemoryId, kind: EdgeKind, to: MemoryId| -> RecallResult<()> {
                        entries += 1;
                        if entries > limits.edge_entries {
                            return Err(ResidentSpaceRecordsError::SearchBudget {
                                resource: "graph edge entry",
                                limit: limits.edge_entries as u64,
                            }
                            .into());
                        }
                        fanout += 1;
                        if fanout > limits.fanout {
                            return Err(ResidentSpaceRecordsError::SearchBudget {
                                resource: "graph fanout",
                                limit: limits.fanout as u64,
                            }
                            .into());
                        }
                        context.check()?;
                        if overlay.is_some_and(|overlay| overlay.unlink_matches(from, kind, to)) {
                            return Ok(());
                        }
                        let peer = if from == seed { to } else { from };
                        if overlay.is_some_and(|overlay| overlay.is_tombstoned(peer)) {
                            return Ok(());
                        }
                        let row = match overlay.and_then(|overlay| overlay.pending(peer)) {
                            Some((row, _)) => row.clone(),
                            None => self.read_edge_peer(table, peer)?,
                        };
                        if row.is_active()
                            && !row.is_tombstoned()
                            && accepts(&row)
                            && !direct_ids.contains(&peer)
                            && !reached.contains_key(&peer)
                        {
                            reached.insert(peer, depth);
                            next.push(peer);
                        }
                        Ok(())
                    };
                let pending = overlay.map_or(&[][..], |overlay| overlay.edges_at(seed));
                let mut committed_seen = HashSet::new();
                visit_memory_incident_edges(
                    txn,
                    seed,
                    |error| QueryExecutionError::from(ResidentSpaceRecordsError::from(error)),
                    || context.check().map_err(QueryExecutionError::from),
                    |incoming, kind, peer, _| {
                        let (from, to) = if incoming { (peer, seed) } else { (seed, peer) };
                        if !pending.is_empty() {
                            committed_seen.insert((from, kind, to));
                        }
                        visit(from, kind, to)
                    },
                )?;
                for edge in pending {
                    let key = (edge.from, edge.kind, edge.to);
                    if committed_seen.contains(&key)
                        || (edge.kind.is_symmetric()
                            && committed_seen.contains(&(edge.to, edge.kind, edge.from)))
                        || !overlay_edges_seen.insert(key)
                    {
                        continue;
                    }
                    visit(edge.from, edge.kind, edge.to)?;
                }
            }
            next.sort_unstable();
            next.dedup();
            frontier = next;
        }
        let mut result: Vec<_> = reached.into_iter().collect();
        result.sort_unstable_by_key(|(id, depth)| (*depth, *id));
        Ok((result, entries as u64))
    }

    pub fn execute_exact_recall<K: SubjectDataKeys>(
        &self,
        plan: &ExactRecallPlan,
        deadline: QueryDeadline,
        inputs: ExactRecallInputs<'_>,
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
        let context = ExecutionContext::new(plan.scope(), self, deadline, budget)?;
        context.check()?;
        if !(0.0..=1.0).contains(&inputs.threshold) {
            return Err(QueryExecutionError::InvalidRecallPlan);
        }

        let claim_lane = plan
            .claim()
            .map(|lane| ClaimReadPlan::validate(lane, context.budget()))
            .transpose()?;
        let started = capture_trace.then(Instant::now);
        let mut metrics = capture_trace.then(ExactRecallMetrics::default);
        let mut hits = Vec::new();
        if let (Some(metrics), Some(claim)) = (&mut metrics, plan.claim()) {
            metrics.register(claim.leaf());
        }
        if let Some(plan) = plan.pipeline() {
            let pipeline = RecallPipeline::validate(plan, &inputs, context.budget())?;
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

            if pipeline.semantic.is_some() || !terms.is_empty() || pipeline.graph_budget.is_some() {
                hits = context.with_snapshot(|snapshot| {
                    let txn = snapshot.txn;
                    let table = txn
                        .open_table(MEMORIES_TABLE)
                        .map_err(ResidentSpaceRecordsError::from)?;
                    if let Some(overlay) = inputs.overlay.as_ref() {
                        overlay.refuse_committed_ids(&context, self, &table)?;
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
                        let traversal = LexicalTraversal::new(budget.candidates() as usize, || {
                            Ok::<_, QueryExecutionError>(context.check()?)
                        });
                        let traversal = match counters.as_mut() {
                            Some(counters) => traversal.with_counters(counters),
                            None => traversal,
                        };
                        lexical = self.lexical_candidates_checked(
                            txn, &table, &terms, &accepts, &mut keys, traversal,
                        )?;
                        let mut work = counters.map(|counters| LaneWork {
                            rows_visited: counters.source_rows(),
                            posting_entries: counters.posting_entries(),
                            predicate: counters.into_predicate(),
                            ..LaneWork::default()
                        });
                        if let Some(overlay) = inputs.overlay.as_ref() {
                            let overlay_start = metrics.is_some().then(Instant::now);
                            overlay.drop_tombstoned(&mut lexical);
                            overlay.lexical_candidates(
                                &context,
                                &terms,
                                &accepts,
                                budget.candidates(),
                                &mut lexical,
                                work.as_mut(),
                            )?;
                            overlay.drop_tombstoned(&mut lexical);
                            if let Some(start) = overlay_start {
                                overlay_elapsed = overlay_elapsed.saturating_add(start.elapsed());
                            }
                        }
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
                    };
                    let mut payload_keys = RecallKeys::new(&mut keys);
                    let mut semantic = Vec::new();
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
                            &accepts,
                            &mut payload_keys,
                            work.as_mut(),
                        )?;
                        if let Some(overlay) = inputs.overlay.as_ref() {
                            let overlay_start = metrics.is_some().then(Instant::now);
                            overlay.vector_candidates(
                                &context,
                                lane,
                                &accepts,
                                &mut semantic,
                                work.as_mut(),
                            )?;
                            overlay.drop_tombstoned(&mut semantic);
                            if let Some(start) = overlay_start {
                                overlay_elapsed = overlay_elapsed.saturating_add(start.elapsed());
                            }
                        }
                        context.check()?;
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

                    let fusion_start = metrics.is_some().then(Instant::now);
                    context.check()?;
                    let lanes = fusion_lanes(&pipeline, semantic, lexical);
                    admit_fusion(&context, &lanes, pipeline.fusion.candidates())?;
                    let mut ranks =
                        fuse_rrf(&lanes, pipeline.rrf_k, &PerRetrieverWeights::default());
                    context.check()?;
                    let mut graph_elapsed = Duration::ZERO;
                    if let Some(graph_budget) = pipeline.graph_budget {
                        let graph_start = metrics.is_some().then(Instant::now);
                        let (graph_items, edge_entries) = self.expand_graph(
                            read,
                            &ranks,
                            &accepts,
                            GraphWalkLimits::new(graph_budget, inputs.limits),
                            inputs.overlay.as_ref(),
                        )?;
                        enforce_ceiling(
                            (ranks.len() + graph_items.len()) as u64,
                            pipeline.fusion.candidates(),
                        )?;
                        let last_direct_score = ranks.last().map_or(0.0, |item| item.fused_score);
                        // Graph-only raw scores are inverse hop distance; fused scores stay behind direct hits.
                        let mut graph_ranked: Vec<_> = graph_items
                            .iter()
                            .map(|(id, hop)| RankedItem {
                                id: RankedItemId::Memory(*id),
                                rank: *hop as u32,
                                score: 1.0 / (*hop as f32 + 1.0),
                                snippet: None,
                            })
                            .collect();
                        order_lane(&mut graph_ranked);
                        if let (Some(metrics), Some(start)) = (&mut metrics, graph_start) {
                            graph_elapsed = start.elapsed();
                            let work = LaneWork {
                                rows_visited: edge_entries,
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
                            metrics.graph_only = graph_ranked.iter().map(|item| item.id).collect();
                            metrics.graph =
                                Some(work.finish(graph_budget, &graph_ranked, graph_elapsed));
                        }
                        for item in graph_ranked {
                            ranks.push(FusedItem {
                                id: item.id,
                                fused_score: last_direct_score * f64::from(item.score),
                                contributing: vec![RetrieverContribution {
                                    retriever: Retriever::Graph,
                                    rank: item.rank,
                                    raw_score: item.score,
                                }],
                                rerank_score: None,
                            });
                        }
                    }
                    let fused = ranks.len() as u64;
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
                            .saturating_add(metrics.graph_only.len() as u64);
                        metrics.record(slot, observation(fused, rank_inputs, 0, 0, elapsed));
                        metrics.fusion = Some(observation(0, fused, 0, 0, elapsed));
                        if let Some(overlay) = inputs.overlay.as_ref() {
                            metrics.record(
                                ObservedOperator::TxnOverlay,
                                observation(overlay.entries as u64, fused, 0, 0, overlay_elapsed),
                            );
                        }
                    }

                    let limit_start = metrics.is_some().then(Instant::now);
                    let survivors = ranks.len().min(pipeline.limit.get());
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
                            observation(rows, fused, 0, 0, elapsed),
                        );
                        metrics.limit = Some(observation(0, rows, 0, 0, elapsed));
                    }
                    self.hydrate_recall(
                        read,
                        &pipeline,
                        inputs.overlay.as_ref(),
                        ranks,
                        &mut payload_keys,
                        metrics.as_mut(),
                    )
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

        if let (Some(metrics), Some(start)) = (&mut metrics, started) {
            metrics.elapsed = start.elapsed();
        }
        context.check()?;
        Ok(ExactRecallOutput {
            hits,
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
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut RecallKeys<'_, K, F>,
        mut work: Option<&mut LaneWork>,
    ) -> RecallResult<Vec<RankedItem>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let RecallRead {
            context,
            snapshot,
            table,
        } = read;
        let (model, vector) = lane.vector;
        let threshold = lane.threshold;
        context.check()?;
        let (scan, reads) = self.with_frame_reader(
            snapshot.txn,
            RECALL_FRAME_CACHE_BYTES,
            |reader| -> RecallResult<Vec<RankedItem>> {
                let mut candidates = Vec::new();
                for (offset, entry) in table
                    .iter()
                    .map_err(ResidentSpaceRecordsError::from)?
                    .enumerate()
                {
                    if offset % CHECKPOINT_INTERVAL == 0 {
                        context.check()?;
                    }
                    let (id, value) = entry.map_err(ResidentSpaceRecordsError::from)?;
                    let id = MemoryId::from_be_bytes(id.value());
                    let row = value.value();
                    self.check_search_row(id, &row)?;
                    if let Some(work) = work.as_deref_mut() {
                        work.visit_vector_row(row.is_active());
                    }
                    if !row.is_active() || row.embedding_model_fp != model {
                        continue;
                    }
                    let accepted = match work.as_deref_mut() {
                        Some(work) => work.predicate.evaluate(|| accepts(&row)),
                        None => accepts(&row),
                    };
                    if !accepted {
                        continue;
                    }

                    let row_keys = keys.for_subject(context, row.subject())?;
                    let candidate = reader
                        .read(&row, row_keys)
                        .map_err(ResidentSpaceRecordsError::from)?;
                    context.check()?;
                    if let Some(candidate) = candidate {
                        let score = crate::vsa::cosine(vector, &candidate);
                        let retained = score.is_finite() && score > 0.0 && score >= threshold;
                        if let Some(work) = work.as_deref_mut() {
                            work.score_vector_row(retained);
                        }
                        if retained {
                            enforce_ceiling(candidates.len() as u64 + 1, lane.budget.candidates())?;
                            candidates.push(ranked(id, score.min(1.0)));
                        }
                    }
                }
                Ok(candidates)
            },
        );
        if let Some(work) = work {
            work.record_frame_reads(reads);
        }
        scan
    }

    fn hydrate_recall<K, F>(
        &self,
        read: RecallRead<'_>,
        pipeline: &RecallPipeline<'_>,
        overlay: Option<&RecallTxnOverlay>,
        ranks: Vec<FusedItem>,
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
        } = read;
        let started = metrics.is_some().then(Instant::now);
        let budget = pipeline.hydration;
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
            let row = if let Some((row, _)) = pending {
                row.clone()
            } else {
                self.read_memory_from(table, id)?
                    .ok_or(ResidentSpaceRecordsError::RankedMemoryMissing)?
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
            let text = if let Some((_, text)) = pending {
                text.to_owned()
            } else {
                let row_keys = keys.for_subject(context, row.subject())?;
                self.read_text(snapshot.txn, &row, row_keys)?
                    .unwrap_or_default()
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
            hits.push(ResidentMemoryHit::new(row, text, ranking, edges));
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
            .overlay_encode(metadata, "cue text".into(), [0.0; VECTOR_DIM], Vec::new())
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
        assert!(overlay.encodes[&source].terms.contains("cue"));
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
        let accepted =
            RecallPipeline::validate(&plan(GRAPH_FANOUT as u64), &recall_inputs(), envelope())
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

        let committed = RecallPipeline::validate(&committed_plan, &recall_inputs(), query_budget())
            .expect("committed plan validates");
        let mut inputs = recall_inputs();
        inputs.attach_txn_overlay();
        assert!(inputs.overlay.as_ref().is_some_and(|o| o.entries == 0));
        let overlaid = RecallPipeline::validate(&overlaid_plan, &inputs, query_budget())
            .expect("empty overlay validates against the overlay plan");

        let lanes = |pipeline: &RecallPipeline<'_>| {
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
        let pipeline = RecallPipeline::validate(
            &plan,
            &recall_inputs(),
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
    pipeline: &RecallPipeline<'_>,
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
