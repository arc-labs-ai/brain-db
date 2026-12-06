use std::collections::HashSet;
use std::time::{Duration, Instant};

use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_index::{RankedItem, RankedItemId};
use brain_metadata::tables::edge::list_memory_edges_from_checked;

use crate::executor::{ExecutionContext, QueryDeadline, QueryExecutionError};
use crate::query::{
    AccessStrategy, ExactRecallPlan, OperatorBudget, OperatorMetrics, PhysicalPlan, QueryBudget,
    QueryBudgetError, RowPredicateSummary, UnaryOperator,
};
use crate::recall_limits::{CANDIDATES, LEXICAL_CANDIDATES, RETURNED_EDGES, SCAN_ROWS, TEXT_BYTES};
use crate::retrieval::fusion::{fuse_rrf, FusedItem};
use crate::retrieval::router::{PerRetrieverWeights, Retriever};

use super::postings::{LexicalCounters, LexicalTraversal};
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
        }
    }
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

#[derive(Default)]
pub struct ExactRecallMetrics {
    elapsed: Duration,
    lexical: Option<RecallLaneMetrics>,
    semantic: Option<RecallLaneMetrics>,
    fusion: Option<OperatorMetrics>,
    limit: Option<OperatorMetrics>,
    hydration: Option<OperatorMetrics>,
    fusion_details: Vec<FusedItem>,
    dropped_by_limit: Vec<RankedItemId>,
}

impl ExactRecallMetrics {
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }
    pub fn lexical(&self) -> Option<&RecallLaneMetrics> {
        self.lexical.as_ref()
    }
    pub fn semantic(&self) -> Option<&RecallLaneMetrics> {
        self.semantic.as_ref()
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
    pub fn fusion_details(&self) -> &[FusedItem] {
        &self.fusion_details
    }
    pub fn dropped_by_limit(&self) -> &[RankedItemId] {
        &self.dropped_by_limit
    }
}

pub struct RecallLaneMetrics {
    operator: OperatorMetrics,
    candidates: Vec<RankedItem>,
    work: LaneWork,
}

impl RecallLaneMetrics {
    pub fn operator(&self) -> OperatorMetrics {
        self.operator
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
        self.work.predicate_evaluations
    }
    pub fn predicate_rejections(&self) -> u64 {
        self.work.predicate_rejections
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
    predicate_evaluations: u64,
    predicate_rejections: u64,
    confidence_rejections: u64,
}

impl LaneWork {
    fn finish(
        self,
        ceiling: OperatorBudget,
        candidates: &[RankedItem],
        elapsed: Duration,
    ) -> RecallResult<RecallLaneMetrics> {
        let counts = OperatorBudget::new(
            self.rows_visited + self.posting_entries,
            candidates.len() as u64,
            0,
            0,
        );
        Ok(RecallLaneMetrics {
            operator: OperatorMetrics::new(ceiling, counts, elapsed)?,
            candidates: candidates.iter().take(TRACE_SAMPLE).cloned().collect(),
            work: self,
        })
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
    limit_budget: OperatorBudget,
    include_edges: bool,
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
        let (lanes, rrf_k) = match ranked {
            PhysicalPlan::Fuse(node) => {
                let [first, second] = node.inputs();
                ([Some(first), Some(second)], node.rrf_k().get())
            }
            PhysicalPlan::Unary(node) => {
                let UnaryOperator::SingleLaneRrf { rrf_k } = node.operator() else {
                    return Err(invalid);
                };
                if ranked.budget().candidates() < node.input().budget().candidates() {
                    return Err(invalid);
                }
                ([Some(node.input()), None], rrf_k.get())
            }
            PhysicalPlan::Access(_) => return Err(invalid),
        };
        let fusion = ranked.budget();

        let mut lexical = None;
        let mut semantic = None;
        for lane in lanes.into_iter().flatten() {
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
                _ => return Err(invalid),
            }
        }
        if lexical.is_some() && inputs.cue.is_empty() {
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
            limit_budget,
            include_edges,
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
        if let Some(plan) = plan.pipeline() {
            let pipeline = RecallPipeline::validate(plan, &inputs, context.budget())?;
            let tokenize_start = pipeline.lexical.and(started).map(|_| Instant::now());
            let terms: HashSet<_> = if pipeline.lexical.is_some() {
                lexical_terms(inputs.cue).into_iter().collect()
            } else {
                HashSet::new()
            };
            let tokenize_elapsed = tokenize_start.map(|start| start.elapsed());

            if pipeline.semantic.is_some() || !terms.is_empty() {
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
                        context.check()?;
                        order_lane(&mut lexical);
                        context.check()?;
                        if let (Some(metrics), Some(counters), Some(start), Some(tokenize)) =
                            (&mut metrics, counters, lexical_start, tokenize_elapsed)
                        {
                            metrics.lexical = Some(
                                LaneWork {
                                    rows_visited: counters.source_rows(),
                                    posting_entries: counters.posting_entries(),
                                    predicate_evaluations: counters.predicate_evaluations(),
                                    predicate_rejections: counters.predicate_rejections(),
                                    ..LaneWork::default()
                                }
                                .finish(
                                    budget,
                                    &lexical,
                                    tokenize + start.elapsed(),
                                )?,
                            );
                        }
                    }

                    let mut last_key = None;
                    let mut semantic = Vec::new();
                    if let Some(lane) = &pipeline.semantic {
                        let start = metrics.is_some().then(Instant::now);
                        let mut work = metrics.is_some().then(LaneWork::default);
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
                        context.check()?;
                        order_lane(&mut semantic);
                        context.check()?;
                        if let (Some(metrics), Some(work), Some(start)) =
                            (&mut metrics, work, start)
                        {
                            metrics.semantic =
                                Some(work.finish(lane.budget, &semantic, start.elapsed())?);
                        }
                    }

                    let fusion_start = metrics.is_some().then(Instant::now);
                    context.check()?;
                    admit_fusion(&context, &semantic, &lexical, pipeline.fusion.candidates())?;
                    let lanes = [
                        (Retriever::Semantic, semantic),
                        (Retriever::Lexical, lexical),
                    ];
                    let start = usize::from(pipeline.semantic.is_none());
                    let end = lanes.len() - usize::from(pipeline.lexical.is_none());
                    let mut ranks = fuse_rrf(
                        &lanes[start..end],
                        pipeline.rrf_k,
                        &PerRetrieverWeights::default(),
                    );
                    context.check()?;
                    let fused = ranks.len() as u64;
                    if let (Some(metrics), Some(start)) = (&mut metrics, fusion_start) {
                        metrics.fusion = Some(OperatorMetrics::new(
                            pipeline.fusion,
                            OperatorBudget::new(0, fused, 0, 0),
                            start.elapsed(),
                        )?);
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
                        metrics.limit = Some(OperatorMetrics::new(
                            pipeline.limit_budget,
                            OperatorBudget::new(0, ranks.len() as u64, 0, 0),
                            start.elapsed(),
                        )?);
                    }
                    self.hydrate_recall(
                        &context,
                        snapshot,
                        &table,
                        &pipeline,
                        ranks,
                        &mut keys,
                        &mut last_key,
                        metrics.as_mut(),
                    )
                })?;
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
                work.rows_visited += 1;
                work.dead_rows += u64::from(!row.is_active());
            }
            if !row.is_active() || row.embedding_model_fp != model {
                continue;
            }
            let accepted = accepts(&row);
            if let Some(work) = work.as_deref_mut() {
                work.predicate_evaluations += 1;
                work.predicate_rejections += u64::from(!accepted);
            }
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
                    work.frame_opens += 1;
                    work.rows_scored += 1;
                    work.confidence_rejections += u64::from(!retained);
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
        let mut hydrated_bytes = 0;
        for ranking in ranks {
            context.check()?;
            let RankedItemId::Memory(id) = ranking.id else {
                return Err(QueryExecutionError::InvalidRecallPlan);
            };
            let row = self
                .read_memory_from(table, id)?
                .ok_or(ResidentSpaceRecordsError::RankedMemoryMissing)?;
            let text_refusal = || ResidentSpaceRecordsError::SearchBudget {
                resource: "response text byte",
                limit: budget.bytes(),
            };
            text_allowance = text_allowance
                .checked_sub(u64::from(row.text_size))
                .ok_or_else(text_refusal)?;
            let row_keys = recall_key(context, row.subject(), keys, last_key)?;
            let text = self
                .read_text(snapshot.txn, &row, row_keys)?
                .unwrap_or_default();
            context.check()?;
            hydrated_bytes += text.len() as u64;

            let edges = if pipeline.include_edges {
                context.check()?;
                let edges = list_memory_edges_from_checked(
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
                context.check()?;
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
                Some(edges)
            } else {
                None
            };
            hits.push(ResidentMemoryHit::new(row, text, ranking, edges));
        }
        if let (Some(metrics), Some(start)) = (metrics, started) {
            metrics.hydration = Some(OperatorMetrics::new(
                budget,
                OperatorBudget::new(
                    count,
                    count,
                    hydrated_bytes,
                    budget.fanout() - edge_allowance,
                ),
                start.elapsed(),
            )?);
        }
        Ok(hits)
    }
}

fn admit_fusion(
    context: &ExecutionContext<'_>,
    semantic: &[RankedItem],
    lexical: &[RankedItem],
    ceiling: u64,
) -> RecallResult<()> {
    if (semantic.len() + lexical.len()) as u64 <= ceiling {
        return Ok(());
    }

    let mut distinct = HashSet::new();
    for (offset, item) in semantic.iter().chain(lexical).enumerate() {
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
            .then_with(|| match (left.id, right.id) {
                (RankedItemId::Memory(left), RankedItemId::Memory(right)) => left.cmp(&right),
                _ => unreachable!("space memory search only ranks memory rows"),
            })
    });
    for (index, item) in items.iter_mut().enumerate() {
        item.rank = index as u32 + 1;
    }
}
