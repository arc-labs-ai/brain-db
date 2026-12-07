use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_index::{RankedItem, RankedItemId};
use brain_metadata::tables::edge::{
    list_memory_edges_from_checked, visit_memory_incident_edges, MemoryEdgePage,
};

use crate::executor::{ExecutionContext, QueryDeadline, QueryExecutionError};
use crate::query::{
    AccessStrategy, Estimate, ExactRecallPlan, OperatorBudget, OperatorMetrics, PhysicalPlan,
    QueryBudget, QueryBudgetError, RowPredicateSummary, UnaryOperator,
};
use crate::recall_limits::{
    CANDIDATES, GRAPH_DEPTH, GRAPH_EDGE_ENTRIES, GRAPH_FANOUT, GRAPH_SEEDS, LEXICAL_CANDIDATES,
    RETURNED_EDGES, SCAN_ROWS, TEXT_BYTES, TXN_OVERLAY_ENTRIES,
};
use crate::retrieval::fusion::{fuse_rrf, FusedItem, RetrieverContribution};
use crate::retrieval::router::{PerRetrieverWeights, Retriever};

use super::postings::{LexicalCounters, LexicalTraversal, PredicateWork};
use super::*;

const CHECKPOINT_INTERVAL: usize = 64;
const TRACE_SAMPLE: usize = 64;

type RecallResult<T> = Result<T, QueryExecutionError>;
type MemoryTable = redb::ReadOnlyTable<[u8; 16], MemoryMetadata>;
type QueryVector<'a> = ([u8; 16], &'a [f32; VECTOR_DIM]);

pub struct ExactRecallInputs<'a> {
    cue: &'a str,
    vector: Option<QueryVector<'a>>,
    threshold: f32,
    overlay: Option<RecallTxnOverlay>,
}

#[derive(Default)]
struct RecallTxnOverlay {
    encodes: HashMap<
        MemoryId,
        (
            MemoryMetadata,
            String,
            [f32; VECTOR_DIM],
            Vec<(EdgeKind, MemoryId, f32)>,
        ),
    >,
    links: Vec<(MemoryId, EdgeKind, MemoryId, f32)>,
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
        }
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
            .ok_or_else(|| overlay_refusal())?;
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
        self.overlay_mut()
            .encodes
            .insert(id, (metadata, text, vector, edges));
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
        self.overlay_mut()
            .links
            .push((source, kind, target, weight));
        Ok(())
    }

    pub fn overlay_unlink(
        &mut self,
        source: MemoryId,
        kind: EdgeKind,
        target: MemoryId,
    ) -> RecallResult<()> {
        self.reserve_overlay_entries(1)?;
        self.overlay_mut().unlinks.insert((source, kind, target));
        Ok(())
    }

    pub fn overlay_tombstone(&mut self, id: MemoryId) -> RecallResult<()> {
        self.reserve_overlay_entries(1)?;
        self.overlay_mut().tombstones.insert(id);
        Ok(())
    }
}

impl RecallTxnOverlay {
    fn unlink_matches(&self, from: MemoryId, kind: EdgeKind, to: MemoryId) -> bool {
        self.unlinks.contains(&(from, kind, to))
            || (kind.is_symmetric() && self.unlinks.contains(&(to, kind, from)))
    }

    fn visit_pending_edges<E>(
        &self,
        id: MemoryId,
        mut visit: impl FnMut(MemoryId, EdgeKind, MemoryId, f32) -> Result<(), E>,
    ) -> Result<(), E> {
        for (from, (_, _, _, inline)) in &self.encodes {
            for (kind, to, weight) in inline {
                if *from == id || *to == id {
                    visit(*from, *kind, *to, *weight)?;
                }
            }
        }
        for (from, kind, to, weight) in &self.links {
            if *from == id || *to == id {
                visit(*from, *kind, *to, *weight)?;
            }
        }
        Ok(())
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
            .map(|(row, text, _, _)| (row, text.as_str()))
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
        for (id, (row, text, _, _)) in &self.encodes {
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
            let encoded_terms: HashSet<_> = lexical_terms(text).into_iter().collect();
            let overlap = terms
                .iter()
                .filter(|term| encoded_terms.contains(*term))
                .count();
            if let Some(work) = work.as_deref_mut() {
                work.rows_scored = work.rows_scored.saturating_add(1);
            }
            if overlap > 0 {
                if !out
                    .iter()
                    .any(|candidate| candidate.id == RankedItemId::Memory(*id))
                    && out.len() as u64 >= ceiling
                {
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
        model: [u8; 16],
        query_vector: &[f32; VECTOR_DIM],
        threshold: f32,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        ceiling: u64,
        out: &mut Vec<RankedItem>,
        mut work: Option<&mut LaneWork>,
    ) -> RecallResult<u64> {
        let mut rows = 0;
        for (id, (row, _, vector, _)) in &self.encodes {
            context.check()?;
            rows += 1;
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
        Ok(rows)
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
    metrics: Option<ExactRecallMetrics>,
}

impl ExactRecallOutput {
    pub fn into_parts(self) -> (Vec<ResidentMemoryHit>, Option<ExactRecallMetrics>) {
        (self.hits, self.metrics)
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
                    });
                }
                AccessStrategy::Graph if graph_budget.is_none() => {
                    envelope.admit(&[budget])?;
                    enforce_ceiling(budget.rows(), GRAPH_EDGE_ENTRIES as u64)?;
                    enforce_ceiling(budget.candidates(), GRAPH_EDGE_ENTRIES as u64)?;
                    enforce_ceiling(budget.fanout(), GRAPH_EDGE_ENTRIES as u64)?;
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
        })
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
        context: &ExecutionContext<'_>,
        txn: &redb::ReadTransaction,
        table: &MemoryTable,
        direct: &[FusedItem],
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        edge_limit: usize,
        overlay: Option<&RecallTxnOverlay>,
    ) -> RecallResult<(Vec<(MemoryId, usize)>, u64)> {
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
                let mut visit_committed =
                    |incoming: bool, kind: EdgeKind, peer: MemoryId| -> RecallResult<()> {
                        entries += 1;
                        if entries > edge_limit {
                            return Err(ResidentSpaceRecordsError::SearchBudget {
                                resource: "graph edge entry",
                                limit: edge_limit as u64,
                            }
                            .into());
                        }
                        fanout += 1;
                        if fanout > GRAPH_FANOUT {
                            return Err(ResidentSpaceRecordsError::SearchBudget {
                                resource: "graph fanout",
                                limit: GRAPH_FANOUT as u64,
                            }
                            .into());
                        }
                        context.check()?;
                        let edge_from = if incoming { peer } else { seed };
                        let edge_to = if incoming { seed } else { peer };
                        if overlay
                            .is_some_and(|overlay| overlay.unlink_matches(edge_from, kind, edge_to))
                        {
                            return Ok(());
                        }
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
                visit_memory_incident_edges(
                    txn,
                    seed,
                    |error| QueryExecutionError::from(ResidentSpaceRecordsError::from(error)),
                    || context.check().map_err(QueryExecutionError::from),
                    |incoming, kind, peer, _| visit_committed(incoming, kind, peer),
                )?;
                if let Some(overlay) = overlay {
                    overlay.visit_pending_edges::<QueryExecutionError>(
                        seed,
                        |from, kind, to, _| {
                            if !overlay_edges_seen.insert((from, kind, to)) {
                                return Ok(());
                            }
                            entries += 1;
                            if entries > edge_limit {
                                return Err(ResidentSpaceRecordsError::SearchBudget {
                                    resource: "graph edge entry",
                                    limit: edge_limit as u64,
                                }
                                .into());
                            }
                            fanout += 1;
                            if fanout > GRAPH_FANOUT {
                                return Err(ResidentSpaceRecordsError::SearchBudget {
                                    resource: "graph fanout",
                                    limit: GRAPH_FANOUT as u64,
                                }
                                .into());
                            }
                            context.check()?;
                            if overlay.unlink_matches(from, kind, to) {
                                return Ok(());
                            }
                            let peer = if from == seed { to } else { from };
                            if overlay.is_tombstoned(peer) {
                                return Ok(());
                            }
                            let row = match overlay.pending(peer) {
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
                        },
                    )?;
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

                    let mut last_key = None;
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
                            &context,
                            snapshot,
                            &table,
                            lane,
                            inputs.threshold,
                            &accepts,
                            &mut keys,
                            &mut last_key,
                            work.as_mut(),
                        )?;
                        if let Some(overlay) = inputs.overlay.as_ref() {
                            let overlay_start = metrics.is_some().then(Instant::now);
                            overlay.vector_candidates(
                                &context,
                                lane.vector.0,
                                lane.vector.1,
                                inputs.threshold,
                                &accepts,
                                lane.budget.candidates(),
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
                            &context,
                            txn,
                            &table,
                            &ranks,
                            &accepts,
                            graph_budget.fanout() as usize,
                            inputs.overlay.as_ref(),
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
                        &context,
                        snapshot,
                        &table,
                        &pipeline,
                        inputs.overlay.as_ref(),
                        ranks,
                        &mut keys,
                        &mut last_key,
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

        if let (Some(metrics), Some(start)) = (&mut metrics, started) {
            metrics.elapsed = start.elapsed();
        }
        context.check()?;
        Ok(ExactRecallOutput { hits, metrics })
    }

    fn scan_recall_vectors<K: SubjectDataKeys>(
        &self,
        context: &ExecutionContext<'_>,
        snapshot: &RecordsPhaseSnapshot<'_>,
        table: &MemoryTable,
        lane: &SemanticLane<'_>,
        threshold: f32,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        last_key: &mut Option<(Option<SubjectId>, K)>,
        mut work: Option<&mut LaneWork>,
    ) -> RecallResult<Vec<RankedItem>> {
        let (model, vector) = lane.vector;
        let mut candidates = Vec::new();
        context.check()?;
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

            let row_keys = recall_key(context, row.subject(), keys, last_key)?;
            let candidate = brain_metadata::memory_frames::read_generation_memory_frame(
                self.records.pin.generation(),
                snapshot.txn,
                self.records.namespace,
                &row,
                row_keys,
            )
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
    }

    fn hydrate_recall<K: SubjectDataKeys>(
        &self,
        context: &ExecutionContext<'_>,
        snapshot: &RecordsPhaseSnapshot<'_>,
        table: &MemoryTable,
        pipeline: &RecallPipeline<'_>,
        overlay: Option<&RecallTxnOverlay>,
        ranks: Vec<FusedItem>,
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        last_key: &mut Option<(Option<SubjectId>, K)>,
        metrics: Option<&mut ExactRecallMetrics>,
    ) -> RecallResult<Vec<ResidentMemoryHit>> {
        let started = metrics.is_some().then(Instant::now);
        let budget = pipeline.hydration;
        let count = ranks.len() as u64;
        enforce_ceiling(count, budget.rows().min(budget.candidates()))?;
        let mut hits = Vec::with_capacity(ranks.len());
        let mut text_allowance = budget.bytes();
        let mut edge_allowance = budget.fanout();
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
                let row_keys = recall_key(context, row.subject(), keys, last_key)?;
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
                        limit: budget.fanout(),
                    },
                )?;
                for (offset, (_, peer, _)) in edges.rows.iter().enumerate() {
                    if offset % CHECKPOINT_INTERVAL == 0 {
                        context.check()?;
                    }
                    self.read_edge_peer(table, *peer)?;
                }
                if let Some(overlay) = overlay {
                    let mut overlay_edge_keys = HashSet::new();
                    overlay.visit_pending_edges::<QueryExecutionError>(
                        id,
                        |from, kind, peer, weight| {
                            if from != id
                                || !overlay_edge_keys.insert((from, kind, peer))
                                || overlay.unlink_matches(from, kind, peer)
                                || overlay.is_tombstoned(peer)
                            {
                                return Ok(());
                            }
                            if edges.rows.iter().any(|(existing_kind, existing_peer, _)| {
                                *existing_kind == kind && *existing_peer == peer
                            }) {
                                return Ok(());
                            }
                            let peer_is_live = if let Some((row, _)) = overlay.pending(peer) {
                                row.is_active() && !row.is_tombstoned()
                            } else {
                                let row = self.read_edge_peer(table, peer)?;
                                row.is_active() && !row.is_tombstoned()
                            };
                            if !peer_is_live {
                                return Ok(());
                            }
                            edge_allowance = edge_allowance.checked_sub(1).ok_or(
                                ResidentSpaceRecordsError::SearchBudget {
                                    resource: "response edge",
                                    limit: budget.fanout(),
                                },
                            )?;
                            edges.total += 1;
                            edges.rows.push((
                                kind,
                                peer,
                                brain_metadata::tables::edge::EdgeData::new(
                                    weight,
                                    brain_metadata::tables::edge::origin::EXPLICIT,
                                    brain_metadata::tables::edge::derived_by::CLIENT,
                                    0,
                                ),
                            ));
                            Ok(())
                        },
                    )?;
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
                budget.fanout() - edge_allowance,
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

fn recall_key<'a, K: SubjectDataKeys>(
    context: &ExecutionContext<'_>,
    subject: Option<SubjectId>,
    keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    last: &'a mut Option<(Option<SubjectId>, K)>,
) -> RecallResult<&'a K> {
    context.check()?;
    if last
        .as_ref()
        .is_none_or(|(previous, _)| *previous != subject)
    {
        let key = keys(subject).map_err(ResidentSpaceRecordsError::from)?;
        context.check()?;
        *last = Some((subject, key));
    }
    Ok(&last
        .as_ref()
        .expect("payload key acquired for the current subject")
        .1)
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
        assert!(overlay
            .links
            .contains(&(source, brain_core::EdgeKind::References, target, 1.0)));
        assert!(overlay
            .unlinks
            .contains(&(source, brain_core::EdgeKind::References, target)));
        assert!(overlay.tombstones.contains(&target));
        assert!(overlay.encodes.contains_key(&source));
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
        assert!(matches!(
            memory_id_for_hydration(RankedItemId::Memory(MemoryId::from_raw(1))),
            Ok(_)
        ));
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

        for strategy in [AccessStrategy::Claim] {
            let ranked = PhysicalPlan::fuse(
                vec![
                    plan_leaf(&bound, scope, AccessStrategy::GenerationPostings),
                    plan_leaf(&bound, scope, strategy),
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
        }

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
