//! Unit tests for the retrieval query executor.

use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::thread;
use std::time::Duration;

use brain_core::{EntityId, EntityType, MemoryId, MemoryKind, SessionId, SpaceId};
use brain_index::semantic_retriever::SemanticRetrieval;
use brain_index::{
    GraphError, GraphQuery, GraphRetriever, GraphRetrieverConfig, LexicalError, LexicalQuery,
    LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItem, RankedItemId,
    SemanticError, SemanticQuery, SemanticRetriever, SemanticRetrieverConfig, SemanticScope,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use tempfile::TempDir;

use super::{execute, QueryMetadata, QueryResult, RetrievalExecutorContext, RetrieverStatus};
use crate::retrieval::planner::{plan, RetrieverConfig};
use crate::retrieval::router::{GraphAnchorMode, QueryRequest, Retriever, RetrieverSelection};

/// One lane invocation, exactly as the executor handed it over. The
/// planner's forwarding contract is asserted against these records.
#[derive(Debug, Clone)]
struct SemanticCall {
    scope: SemanticScope,
    config: SemanticRetrieverConfig,
}

#[derive(Debug, Clone)]
struct LexicalCall {
    namespace: brain_core::NamespaceId,
    spaces: Vec<SpaceId>,
    scope: LexicalScope,
    query: LexicalQuery,
    config: LexicalRetrieverConfig,
}

#[derive(Debug, Clone)]
struct GraphCall {
    query: GraphQuery,
    config: GraphRetrieverConfig,
}

/// A lane's invocation log. A mock owns one; `calls()` hands out a clone
/// of the handle so a test can read the log after the mock has been moved
/// into the executor context.
struct Calls<T>(Arc<StdMutex<Vec<T>>>);

impl<T> Clone for Calls<T> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<T> Default for Calls<T> {
    fn default() -> Self {
        Self(Arc::new(StdMutex::new(Vec::new())))
    }
}

impl<T: Clone> Calls<T> {
    fn record(&self, call: T) {
        self.0.lock().expect("lock").push(call);
    }

    fn all(&self) -> Vec<T> {
        self.0.lock().expect("lock").clone()
    }

    /// The lane's first invocation — the plan's fan-out call.
    fn first(&self) -> T {
        self.all()
            .into_iter()
            .next()
            .expect("lane was never invoked")
    }
}

// ---------------------------------------------------------------------------
// Mock retrievers.
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MockSemantic {
    response: Arc<StdMutex<Result<Vec<RankedItem>, String>>>,
    delay: Option<Duration>,
    calls: Calls<SemanticCall>,
}

impl SemanticRetriever for MockSemantic {
    fn retrieve(
        &self,
        _query: &SemanticQuery,
        scope: SemanticScope,
        config: &SemanticRetrieverConfig,
        _arena: Option<&dyn brain_index::SpaceVectorSource>,
    ) -> Result<SemanticRetrieval, SemanticError> {
        self.calls.record(SemanticCall {
            scope,
            config: config.clone(),
        });
        if let Some(d) = self.delay {
            thread::sleep(d);
        }
        match self.response.lock().expect("lock").clone() {
            Ok(items) => Ok(SemanticRetrieval::new(items, Default::default())),
            Err(msg) => Err(SemanticError::Internal(msg)),
        }
    }
}

#[derive(Clone)]
struct MockLexical {
    response: Arc<StdMutex<Result<Vec<RankedItem>, String>>>,
    calls: Calls<LexicalCall>,
}

impl LexicalRetriever for MockLexical {
    fn retrieve(
        &self,
        namespace: brain_core::NamespaceId,
        spaces: &[SpaceId],
        query: &LexicalQuery,
        scope: LexicalScope,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        self.calls.record(LexicalCall {
            namespace,
            spaces: spaces.to_vec(),
            scope,
            query: query.clone(),
            config: *config,
        });
        match self.response.lock().expect("lock").clone() {
            Ok(items) => Ok(items),
            Err(msg) => Err(LexicalError::Internal(msg)),
        }
    }
}

#[derive(Clone)]
struct MockGraph {
    response: Arc<StdMutex<Result<Vec<RankedItem>, String>>>,
    calls: Calls<GraphCall>,
}

impl GraphRetriever for MockGraph {
    fn retrieve(
        &self,
        query: &GraphQuery,
        config: &GraphRetrieverConfig,
    ) -> Result<Vec<RankedItem>, GraphError> {
        self.calls.record(GraphCall {
            query: query.clone(),
            config: config.clone(),
        });
        match self.response.lock().expect("lock").clone() {
            Ok(items) => Ok(items),
            Err(msg) => Err(GraphError::Internal(msg)),
        }
    }
}

/// A lexical lane that applies the tantivy scope rule: the memory-text
/// scope refuses the statement axes, the statement-text scope refuses the
/// memory creation-time window, and a refused filter fails the query. Lets
/// a test assert the executor never projects a filter onto a probe that
/// would reject it.
#[derive(Clone, Default)]
struct StrictLexical;

impl LexicalRetriever for StrictLexical {
    fn retrieve(
        &self,
        _namespace: brain_core::NamespaceId,
        _spaces: &[SpaceId],
        query: &LexicalQuery,
        scope: LexicalScope,
        _config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        let f = &query.filters;
        let refused: Option<&str> = match scope {
            LexicalScope::MemoryText => {
                if f.statement_kind.is_some() {
                    Some("statement_kind")
                } else if f.predicate_id.is_some() {
                    Some("predicate_id")
                } else if f.confidence_bucket.is_some() {
                    Some("confidence_bucket")
                } else if f.extracted_at_ms.is_some() {
                    Some("extracted_at_ms")
                } else {
                    None
                }
            }
            LexicalScope::StatementText => {
                if f.memory_kind.is_some() {
                    Some("memory_kind")
                } else if f.created_at_ms.is_some() {
                    Some("created_at_ms")
                } else {
                    None
                }
            }
        };
        match refused {
            Some(name) => Err(LexicalError::QueryParseFailed(format!(
                "{name} filter does not apply to {scope:?}"
            ))),
            None => Ok(Vec::new()),
        }
    }
}

impl MockSemantic {
    fn ok(items: Vec<RankedItem>) -> Self {
        Self {
            response: Arc::new(StdMutex::new(Ok(items))),
            delay: None,
            calls: Calls::default(),
        }
    }

    fn delayed(items: Vec<RankedItem>, delay: Duration) -> Self {
        Self {
            response: Arc::new(StdMutex::new(Ok(items))),
            delay: Some(delay),
            calls: Calls::default(),
        }
    }

    fn calls(&self) -> Calls<SemanticCall> {
        self.calls.clone()
    }
}

impl MockLexical {
    fn ok(items: Vec<RankedItem>) -> Self {
        Self {
            response: Arc::new(StdMutex::new(Ok(items))),
            calls: Calls::default(),
        }
    }

    fn err(msg: &str) -> Self {
        Self {
            response: Arc::new(StdMutex::new(Err(msg.to_owned()))),
            calls: Calls::default(),
        }
    }

    fn calls(&self) -> Calls<LexicalCall> {
        self.calls.clone()
    }
}

impl MockGraph {
    fn ok(items: Vec<RankedItem>) -> Self {
        Self {
            response: Arc::new(StdMutex::new(Ok(items))),
            calls: Calls::default(),
        }
    }

    fn calls(&self) -> Calls<GraphCall> {
        self.calls.clone()
    }
}

fn ranked_memory(slot: u64, rank: u32, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 0)),
        rank,
        score,
        snippet: None,
    }
}

/// Semantic mock whose result depth tracks the config — it returns one
/// ranked hit per requested `top_k` slot (slots `1..=top_k`) and counts
/// invocations. Lets the dynamic-k tests observe both the deeper page a
/// re-query produces and whether a second pass ran at all.
#[derive(Clone)]
struct CountingSemantic {
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl SemanticRetriever for CountingSemantic {
    fn retrieve(
        &self,
        _query: &SemanticQuery,
        _scope: SemanticScope,
        config: &SemanticRetrieverConfig,
        _arena: Option<&dyn brain_index::SpaceVectorSource>,
    ) -> Result<SemanticRetrieval, SemanticError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let items = (1..=config.top_k as u64)
            .map(|slot| ranked_memory(slot, slot as u32, 0.9))
            .collect();
        Ok(SemanticRetrieval::new(items, Default::default()))
    }
}

/// Seed only the given slots as live ACTIVE rows. Unlike
/// [`seed_active_memories`] (a contiguous range) this leaves gaps so the
/// always-on tombstone filter thins a retriever's page predictably.
fn seed_active_slots(metadata: &mut MetadataDb, slots: impl IntoIterator<Item = u64>) {
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open");
        for slot in slots {
            let id = MemoryId::pack(0, slot, 0);
            let row = MemoryMetadata::new_active(
                id,
                brain_core::NamespaceId::SYSTEM,
                // The caller's own space, which every ctx in this module
                // builds as the default. A fresh space per row made each one
                // foreign to the caller, which the text read now refuses —
                // the tenant wall the rerank and PRF paths did not have.
                SpaceId::default(),
                SessionId::from(0),
                id.slot(),
                id.version(),
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Semantic,
                [0u8; 16],
                0.5,
                0,
                0,
            );
            t.insert(&id.raw().to_be_bytes(), &row).expect("insert");
        }
    }
    wtxn.commit().expect("commit");
}

/// Seed `slots` as live (ACTIVE) memory rows so the executor's
/// always-on tombstone filter keeps mock retriever hits — it drops any
/// candidate whose row is absent (`memory_active` → None → drop). Ids
/// mirror the `MemoryId::pack(0, slot, 0)` the mock retrievers emit.
fn seed_active_memories(metadata: &mut MetadataDb, slots: std::ops::Range<u64>) {
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open");
        for slot in slots {
            let id = MemoryId::pack(0, slot, 0);
            let row = MemoryMetadata::new_active(
                id,
                brain_core::NamespaceId::SYSTEM,
                // The caller's own space, which every ctx in this module
                // builds as the default. A fresh space per row made each one
                // foreign to the caller, which the text read now refuses —
                // the tenant wall the rerank and PRF paths did not have.
                SpaceId::default(),
                SessionId::from(0),
                id.slot(),
                id.version(),
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Semantic,
                [0u8; 16],
                0.5,
                0,
                0,
            );
            t.insert(&id.raw().to_be_bytes(), &row).expect("insert");
        }
    }
    wtxn.commit().expect("commit");
}

fn make_ctx(
    semantic: Option<MockSemantic>,
    lexical: Option<MockLexical>,
    graph: Option<MockGraph>,
) -> (TempDir, RetrievalExecutorContext) {
    make_ctx_scoped(
        semantic,
        lexical,
        graph,
        brain_core::NamespaceId::SYSTEM.raw(),
        brain_core::SpaceId::default(),
        brain_metadata::ScopeMode::Space,
    )
}

fn make_ctx_scoped(
    semantic: Option<MockSemantic>,
    lexical: Option<MockLexical>,
    graph: Option<MockGraph>,
    caller_namespace: u32,
    caller_space: SpaceId,
    scope_mode: brain_metadata::ScopeMode,
) -> (TempDir, RetrievalExecutorContext) {
    let dir = TempDir::new().expect("tempdir");
    let mut metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open")
        .with_entity_keys(Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
    // The executor's always-on tombstone filter drops any memory hit
    // whose row is absent from metadata (`memory_active` → None → drop).
    // The mock retrievers return ids `MemoryId::pack(0, slot, 0)` for
    // small slots, so seed those slots as live rows; otherwise every
    // fused candidate is filtered out and the executor returns nothing.
    seed_active_memories(&mut metadata, 0..256);
    let sem_arc: Arc<dyn SemanticRetriever> = match semantic {
        Some(m) => Arc::new(m),
        None => Arc::new(MockSemantic::ok(Vec::new())),
    };
    let lex_arc: Arc<dyn LexicalRetriever> = match lexical {
        Some(m) => Arc::new(m),
        None => Arc::new(MockLexical::ok(Vec::new())),
    };
    let graph_arc: Arc<dyn GraphRetriever> = match graph {
        Some(m) => Arc::new(m),
        None => Arc::new(MockGraph::ok(Vec::new())),
    };
    let ctx = RetrievalExecutorContext {
        semantic: sem_arc,
        lexical: lex_arc,
        graph: graph_arc,
        metadata: Arc::new(metadata),
        caller_namespace,
        caller_space,
        scope_mode,
        #[cfg(feature = "rerank")]
        cross_encoder: None,
        space_vectors: None,
        semantic_query: Some(SemanticQuery::Text("test query".into())),
    };
    (dir, ctx)
}

/// A context whose lexical lane the caller supplies directly, for a lane
/// the `make_ctx` mocks cannot express.
fn make_ctx_lexical(lexical: Arc<dyn LexicalRetriever>) -> (TempDir, RetrievalExecutorContext) {
    let (dir, mut ctx) = make_ctx(None, None, None);
    ctx.lexical = lexical;
    (dir, ctx)
}

fn outcome_status(metadata: &QueryMetadata, r: Retriever) -> Option<RetrieverStatus> {
    metadata
        .retriever_outcomes
        .iter()
        .find(|o| o.retriever == r)
        .map(|o| o.status.clone())
}

// ---------------------------------------------------------------------------
// Happy path.
// ---------------------------------------------------------------------------

#[test]
fn executes_single_semantic_retriever() {
    let sem = MockSemantic::ok(vec![ranked_memory(1, 1, 0.95), ranked_memory(2, 2, 0.80)]);
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        text: Some("budget".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result: QueryResult =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(result.items.len(), 2);
    assert_eq!(result.metadata.retriever_latencies_ms.len(), 1);
    assert_eq!(
        outcome_status(&result.metadata, Retriever::Semantic),
        Some(RetrieverStatus::Success)
    );
}

#[test]
fn executes_configured_fusion_k() {
    use crate::retrieval::explain::render_trace;
    use crate::retrieval::router::FusionConfig;

    let sem = MockSemantic::ok(vec![ranked_memory(1, 1, 0.95)]);
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    for k in [None, Some(15), Some(30), Some(60), Some(90)] {
        let req = QueryRequest {
            text: Some("budget".into()),
            limit: 1,
            retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
            fusion_config: k.map(|k| FusionConfig {
                k,
                weights: Default::default(),
            }),
            ..Default::default()
        };
        let qp = plan(&req).expect("plan");
        let result = futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx))
            .expect("execute");

        assert_eq!(qp.fusion.k, k.unwrap_or(30));
        assert_eq!(result.metadata.effective_fusion_k, qp.fusion.k);
        assert_eq!(result.items.len(), 1);
        let expected = f64::from(qp.fusion.weights.semantic) / (f64::from(qp.fusion.k) + 1.0);
        assert!((result.items[0].fused_score - expected).abs() < 1e-9);
        let trace = render_trace(&qp, &req, &result.metadata);
        assert!(
            trace.contains(&format!("FUSION: RRF(k={}", qp.fusion.k)),
            "configured k {:?}; trace fusion line mismatch:\n{trace}",
            k
        );
    }
}

#[test]
fn executes_three_retrievers_and_fuses() {
    // Three retrievers each return a hit with the same memory id
    // but different ranks → fused once.
    let same_id = MemoryId::pack(0, 7, 0);
    let item = |rank: u32| RankedItem {
        id: RankedItemId::Memory(same_id),
        rank,
        score: 0.9,
        snippet: None,
    };
    let sem = MockSemantic::ok(vec![item(1)]);
    let lex = MockLexical::ok(vec![item(2)]);
    let gr = MockGraph::ok(vec![item(3)]);
    let (_dir, ctx) = make_ctx(Some(sem), Some(lex), Some(gr));

    let req = QueryRequest {
        text: Some("topic".into()),
        entity_anchor: Some(EntityId::new()),
        retrievers: RetrieverSelection::Explicit(vec![
            Retriever::Semantic,
            Retriever::Lexical,
            Retriever::Graph,
        ]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(result.items.len(), 1);
    assert_eq!(result.items[0].contributing.len(), 3);
    assert_eq!(result.metadata.retriever_outcomes.len(), 3);
}

#[test]
fn trace_detail_false_leaves_full_detail_fields_empty() {
    // Same three-retriever fixture as `executes_three_retrievers_and_fuses`.
    // With `trace_detail = false` (the default/fast path) none of the
    // opt-in full-detail fields should collect anything — this is the
    // zero-cost-when-off guarantee.
    let same_id = MemoryId::pack(0, 7, 0);
    let item = |rank: u32| RankedItem {
        id: RankedItemId::Memory(same_id),
        rank,
        score: 0.9,
        snippet: None,
    };
    let sem = MockSemantic::ok(vec![item(1)]);
    let lex = MockLexical::ok(vec![item(2)]);
    let gr = MockGraph::ok(vec![item(3)]);
    let (_dir, ctx) = make_ctx(Some(sem), Some(lex), Some(gr));

    let req = QueryRequest {
        text: Some("topic".into()),
        entity_anchor: Some(EntityId::new()),
        retrievers: RetrieverSelection::Explicit(vec![
            Retriever::Semantic,
            Retriever::Lexical,
            Retriever::Graph,
        ]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert!(result.metadata.retriever_candidates.is_empty());
    assert!(result.metadata.fusion_breakdown.is_empty());
    assert!(result.metadata.rerank_before_order.is_empty());
    assert!(result.metadata.rerank_after_order.is_empty());
    assert!(result.metadata.filter_stats.dropped_by_type.is_empty());
    assert!(result.metadata.filter_stats.dropped_by_tombstone.is_empty());
}

#[test]
fn trace_detail_true_populates_per_item_fields() {
    // Same fixture as `executes_three_retrievers_and_fuses`, but with
    // `trace_detail = true`: the executor should surface the raw
    // per-lane candidates and the per-fused-item lane breakdown, not
    // just counts.
    let same_id = MemoryId::pack(0, 7, 0);
    let item = |rank: u32, score: f32| RankedItem {
        id: RankedItemId::Memory(same_id),
        rank,
        score,
        snippet: None,
    };
    let sem = MockSemantic::ok(vec![item(1, 0.9)]);
    let lex = MockLexical::ok(vec![item(2, 0.8)]);
    let gr = MockGraph::ok(vec![item(3, 0.7)]);
    let (_dir, ctx) = make_ctx(Some(sem), Some(lex), Some(gr));

    let req = QueryRequest {
        text: Some("topic".into()),
        entity_anchor: Some(EntityId::new()),
        retrievers: RetrieverSelection::Explicit(vec![
            Retriever::Semantic,
            Retriever::Lexical,
            Retriever::Graph,
        ]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, true, &ctx)).expect("execute");

    // Every lane's raw (id, score) candidate surfaced, not just a count.
    assert_eq!(result.metadata.retriever_candidates.len(), 3);
    for (retriever, candidates) in &result.metadata.retriever_candidates {
        assert_eq!(
            candidates.len(),
            1,
            "lane {retriever:?} should have one raw hit"
        );
        assert_eq!(candidates[0].0, RankedItemId::Memory(same_id));
        let expected_score = match retriever {
            Retriever::Semantic => 0.9,
            Retriever::Lexical => 0.8,
            Retriever::Graph => 0.7,
            Retriever::Statement => panic!("exact statement postings are absent from this plan"),
        };
        assert!(
            (candidates[0].1 - expected_score).abs() < 1e-6,
            "lane {retriever:?} score mismatch: {}",
            candidates[0].1
        );
    }

    // One fused item, three contributing lanes with their own raw scores.
    assert_eq!(result.metadata.fusion_breakdown.len(), 1);
    let (id, fused_score, lanes) = &result.metadata.fusion_breakdown[0];
    assert_eq!(*id, RankedItemId::Memory(same_id));
    assert!(*fused_score > 0.0);
    assert_eq!(lanes.len(), 3);
    let mut lane_scores: Vec<(Retriever, f32)> = lanes.clone();
    lane_scores.sort_by_key(|(r, _)| format!("{r:?}"));
    assert!(lane_scores.contains(&(Retriever::Semantic, 0.9)));
    assert!(lane_scores.contains(&(Retriever::Lexical, 0.8)));
    assert!(lane_scores.contains(&(Retriever::Graph, 0.7)));

    // The pair brackets the whole post-fusion region, so it is populated with
    // no cross-encoder loaded. This fixture carries neither a temporal cue nor
    // list intent, so nothing after fusion reorders it and the two agree.
    let only = RankedItemId::Memory(same_id);
    assert!(result.metadata.rerank.is_none());
    assert_eq!(result.metadata.rerank_before_order, vec![only]);
    assert_eq!(result.metadata.rerank_after_order, vec![only]);
}

#[test]
fn trace_detail_true_populates_dropped_by_limit_at_real_truncation() {
    // `apply_filter_chain` runs with `limit = 0` so rerank can see the full
    // filtered set (its own dead `dropped_by_limit` capture never fires on
    // this path); the real cut is the bare `items.truncate(plan.limit)`
    // right before the executor returns. This proves that real cut now
    // snapshots what it drops when `trace_detail = true`.
    let sem = MockSemantic::ok(vec![
        ranked_memory(1, 1, 0.95),
        ranked_memory(2, 2, 0.80),
        ranked_memory(3, 3, 0.60),
    ]);
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        text: Some("budget".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        limit: 1,
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, true, &ctx)).expect("execute");

    assert_eq!(result.items.len(), 1);
    assert_eq!(result.metadata.filter_stats.dropped_by_limit.len(), 2);
    let dropped: std::collections::HashSet<RankedItemId> = result
        .metadata
        .filter_stats
        .dropped_by_limit
        .iter()
        .copied()
        .collect();
    assert!(dropped.contains(&RankedItemId::Memory(MemoryId::pack(0, 2, 0))));
    assert!(dropped.contains(&RankedItemId::Memory(MemoryId::pack(0, 3, 0))));
    assert!(!dropped.contains(&RankedItemId::Memory(MemoryId::pack(0, 1, 0))));
}

#[test]
fn trace_detail_false_leaves_dropped_by_limit_empty_at_real_truncation() {
    // Same fixture, `trace_detail = false`: the real truncation site must
    // not pay the snapshot cost on the default fast path.
    let sem = MockSemantic::ok(vec![
        ranked_memory(1, 1, 0.95),
        ranked_memory(2, 2, 0.80),
        ranked_memory(3, 3, 0.60),
    ]);
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        text: Some("budget".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        limit: 1,
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(result.items.len(), 1);
    assert!(result.metadata.filter_stats.dropped_by_limit.is_empty());
}

/// Rewrite one already-seeded slot with a source creation time. Recency reads
/// the source's own `created_at`, and `seed_active_memories` writes rows that
/// carry none, so no seeded candidate is boosted; the recency boost needs a
/// real age spread.
fn set_memory_created_at(metadata: &MetadataDb, slot: u64, created_at_unix_nanos: u64) {
    use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts, Zone};
    use brain_core::time::{TimePoint, TimePrecision, ZoneOffset};
    use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
    use brain_metadata::tables::memory::MemorySubject;

    let id = MemoryId::pack(0, slot, 0);
    let subject = MemorySubject::new(FIXTURE_SUBJECT).expect("fixture subject");
    let scope = brain_metadata::RowScope::new(brain_core::NamespaceId::SYSTEM, SpaceId::default());
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(
                CreatedAt::new(
                    TimePoint::Instant(i128::from(created_at_unix_nanos)),
                    TimePrecision::Nanos,
                    Some(Zone::Offset(ZoneOffset::UTC)),
                )
                .expect("source time"),
            ),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        "",
    )
    .expect("source context");
    let sealed = brain_metadata::recovery::memory::seal_encode_source_context(
        metadata.subject_keys(),
        scope,
        id,
        Some(subject),
        Some(&source),
    )
    .expect("seal source context");
    let row = MemoryMetadata::new_active(
        id,
        scope.namespace(),
        scope.space(),
        SessionId::from(0),
        id.slot(),
        id.version(),
        Some(subject),
        brain_core::TrustTier::Observed,
        MemoryKind::Semantic,
        [0u8; 16],
        0.5,
        0,
        created_at_unix_nanos,
    )
    .with_sealed_source_context(sealed);
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open");
        t.insert(&id.raw().to_be_bytes(), &row).expect("insert");
    }
    wtxn.commit().expect("commit");
}

/// `rerank_before_order` / `rerank_after_order` bracket EVERY post-fusion
/// reorder, not the rerank step alone, and they do it on a shard that loads no
/// cross-encoder — which is the shipping default. A pair gated on the
/// cross-encoder is always empty there, and a reorder that happens anyway
/// reaches the caller with nothing on the wire to show it.
///
/// Fixture: the semantic lane returns slot 1 at rank 1 and slot 2 at rank 2, so
/// fusion ranks 1 above 2. Slot 1 keeps the seeded `created_at = 0` and slot 2
/// is rewritten at wall-clock now, and the query text carries a temporal cue,
/// so `apply_recency_boost` runs and lifts slot 2 over slot 1. No cross-encoder
/// is loaded, so that reorder is the only thing in the bracket.
#[test]
fn post_fusion_reorder_is_bracketed_with_no_cross_encoder() {
    let sem = MockSemantic::ok(vec![ranked_memory(1, 1, 0.95), ranked_memory(2, 2, 0.80)]);
    let (_dir, ctx) = make_ctx(Some(sem), None, None);
    #[cfg(feature = "rerank")]
    assert!(
        ctx.cross_encoder.is_none(),
        "fixture must load no cross-encoder"
    );

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_nanos() as u64;
    set_memory_created_at(ctx.metadata.as_ref(), 2, now);

    let req = QueryRequest {
        text: Some("what did we decide yesterday".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    assert!(
        qp.routing.temporal_pushdown,
        "fixture must gate the recency boost"
    );

    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, true, &ctx)).expect("execute");

    let one = RankedItemId::Memory(MemoryId::pack(0, 1, 0));
    let two = RankedItemId::Memory(MemoryId::pack(0, 2, 0));

    // The cross-encoder never ran and nothing was dropped, so the only thing
    // that could have moved an id is the post-fusion reorder.
    assert!(result.metadata.rerank.is_none());
    assert_eq!(result.metadata.filter_stats.before, 2);
    assert_eq!(result.items.len(), 2);

    // Both ends of the bracket are populated, and they differ.
    assert_eq!(result.metadata.rerank_before_order, vec![one, two]);
    assert_eq!(result.metadata.rerank_after_order, vec![two, one]);
    assert_ne!(
        result.metadata.rerank_before_order,
        result.metadata.rerank_after_order
    );

    // The closing order is the order the caller received.
    let returned: Vec<RankedItemId> = result.items.iter().map(|f| f.id).collect();
    assert_eq!(returned, result.metadata.rerank_after_order);
}

// ---------------------------------------------------------------------------
// Skips.
// ---------------------------------------------------------------------------

#[test]
fn graph_runs_in_memory_mode_when_no_entity_anchor() {
    // Text + no entity anchor → graph runs in
    // MemoryFromSemantic mode, anchored at semantic top-K.
    // The graph mock returns a hit regardless of input — we
    // assert graph succeeded (not skipped) and its hit shows
    // up in the fused result.
    let sem = MockSemantic::ok(vec![ranked_memory(1, 1, 0.9)]);
    let lex = MockLexical::ok(vec![ranked_memory(2, 1, 0.9)]);
    let gr = MockGraph::ok(vec![ranked_memory(3, 1, 0.9)]);
    let (_dir, ctx) = make_ctx(Some(sem), Some(lex), Some(gr));

    let req = QueryRequest {
        text: Some("budget".into()),
        // No entity_anchor.
        retrievers: RetrieverSelection::Explicit(vec![
            Retriever::Semantic,
            Retriever::Lexical,
            Retriever::Graph,
        ]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(
        outcome_status(&result.metadata, Retriever::Graph),
        Some(RetrieverStatus::Success)
    );
    // Semantic + Lexical + Graph each produced one hit with
    // distinct ids → three fused entries.
    assert_eq!(result.items.len(), 3);
}

#[test]
fn memory_anchor_graph_skips_when_semantic_returns_nothing() {
    // Semantic returns no hits → there are no memory anchors
    // → graph in memory-anchor mode has nothing to walk from.
    // Skipped, not failed: the absence of anchors is a
    // signal, not an error.
    let sem = MockSemantic::ok(Vec::new());
    let gr = MockGraph::ok(vec![ranked_memory(3, 1, 0.9)]);
    let (_dir, ctx) = make_ctx(Some(sem), None, Some(gr));

    let req = QueryRequest {
        text: Some("budget".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Graph]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(
        outcome_status(&result.metadata, Retriever::Graph),
        Some(RetrieverStatus::Skipped(
            "no memory hits from semantic to anchor graph walk"
        ))
    );
}

#[test]
fn skips_semantic_when_no_text() {
    let sem = MockSemantic::ok(vec![ranked_memory(1, 1, 0.9)]);
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    // Request has only an anchor (no text). Plan will pick
    // Semantic (Rule 1) but execute should skip semantic
    // because there's no text to embed.
    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");
    assert_eq!(
        outcome_status(&result.metadata, Retriever::Semantic),
        Some(RetrieverStatus::Skipped("no query text"))
    );
    assert!(result.items.is_empty());
}

#[test]
fn skips_semantic_when_query_was_not_prepared() {
    let sem = MockSemantic::ok(vec![ranked_memory(1, 1, 0.9)]);
    let (_dir, mut ctx) = make_ctx(Some(sem), None, None);
    ctx.semantic_query = None;

    let req = QueryRequest {
        text: Some("budget".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");
    assert_eq!(
        outcome_status(&result.metadata, Retriever::Semantic),
        Some(RetrieverStatus::Skipped("semantic query not prepared"))
    );
    assert!(result.items.is_empty());
}

// ---------------------------------------------------------------------------
// Failures + timeouts.
// ---------------------------------------------------------------------------

#[test]
fn failing_retriever_returns_partial_results() {
    let sem = MockSemantic::ok(vec![ranked_memory(1, 1, 0.9)]);
    let lex = MockLexical::err("boom");
    let (_dir, ctx) = make_ctx(Some(sem), Some(lex), None);

    let req = QueryRequest {
        text: Some("topic".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Lexical]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    // Semantic succeeds with one hit; lexical failed →
    // partial fused result.
    assert_eq!(result.items.len(), 1);
    match outcome_status(&result.metadata, Retriever::Lexical) {
        Some(RetrieverStatus::Failure(msg)) => assert!(msg.contains("boom"), "got {msg}"),
        other => panic!("expected Failure, got {other:?}"),
    }
}

#[test]
fn timeout_records_status() {
    let sem = MockSemantic::delayed(vec![ranked_memory(1, 1, 0.9)], Duration::from_millis(60));
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        text: Some("topic".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    };
    // Force a tight semantic budget so the mock's 60 ms delay trips the
    // soft timeout deterministically — the planner default is 1 s, far
    // above any sleep we'd want in a unit test.
    let mut qp = plan(&req).expect("plan");
    for r in &mut qp.retrievers {
        if let RetrieverConfig::Semantic { timeout_ms, .. } = &mut r.config {
            *timeout_ms = 10;
        }
    }
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");
    assert_eq!(
        outcome_status(&result.metadata, Retriever::Semantic),
        Some(RetrieverStatus::Timeout)
    );
    // Items still included — soft timeout.
    assert_eq!(result.items.len(), 1);
}

// ---------------------------------------------------------------------------
// Metadata sanity.
// ---------------------------------------------------------------------------

#[test]
fn total_latency_at_least_sum_of_per_retriever() {
    let sem = MockSemantic::delayed(vec![ranked_memory(1, 1, 0.9)], Duration::from_millis(5));
    let lex = MockLexical::ok(vec![ranked_memory(2, 1, 0.9)]);
    let (_dir, ctx) = make_ctx(Some(sem), Some(lex), None);

    let req = QueryRequest {
        text: Some("topic".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Lexical]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    let sum: f64 = result
        .metadata
        .retriever_latencies_ms
        .iter()
        .map(|(_, ms)| *ms)
        .sum();
    assert!(
        result.metadata.total_latency_ms >= sum - 0.5,
        "total {} should be ≥ sum {}",
        result.metadata.total_latency_ms,
        sum,
    );
}

#[test]
fn empty_retriever_result_doesnt_break_fusion() {
    let sem = MockSemantic::ok(Vec::new());
    let lex = MockLexical::ok(vec![ranked_memory(1, 1, 0.9)]);
    let (_dir, ctx) = make_ctx(Some(sem), Some(lex), None);

    let req = QueryRequest {
        text: Some("topic".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Lexical]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");
    assert_eq!(result.items.len(), 1);
    assert_eq!(
        outcome_status(&result.metadata, Retriever::Semantic),
        Some(RetrieverStatus::Success)
    );
}

#[test]
fn lexical_terms_drop_stopwords_and_question_words() {
    let terms = super::lexical_content_terms("When did Caroline go to the LGBTQ support group?");
    assert_eq!(terms, vec!["caroline", "go", "lgbtq", "support", "group"]);
}

#[test]
fn lexical_terms_dedup_preserves_first_seen_order() {
    let terms = super::lexical_content_terms("Paris loves Paris and London");
    // "and" dropped; second "paris" deduped; order preserved.
    assert_eq!(terms, vec!["paris", "loves", "london"]);
}

#[test]
fn lexical_terms_preserve_inner_apostrophe_and_hyphen() {
    let terms = super::lexical_content_terms("Caroline's co-worker, Bob.");
    assert_eq!(terms, vec!["caroline's", "co-worker", "bob"]);
}

#[test]
fn lexical_terms_all_stopwords_falls_back_to_raw_split() {
    // A cue made entirely of stopwords must not yield an empty term
    // set; the raw whitespace split is preserved as a fallback.
    let terms = super::lexical_content_terms("What did you do?");
    assert_eq!(terms, vec!["What", "did", "you", "do?"]);
}

/// An empty space scope is no constraint, never a wildcard: pushing an
/// unconstrained set into a filter set that already names a space leaves
/// that space in place. The projection narrows a probe's universe and can
/// never widen it, whatever order the executor writes the two halves in.
#[test]
fn an_empty_space_scope_never_replaces_a_scope_already_set() {
    use crate::retrieval::planner::PreFilterSet;

    let pinned = SpaceId::new();

    let mut vectors = brain_index::SemanticFilters {
        space_ids: vec![pinned],
        ..Default::default()
    };
    super::apply_pre_filter_to_semantic(&PreFilterSet::default(), &mut vectors);
    assert_eq!(vectors.space_ids, vec![pinned]);
}

// ---------------------------------------------------------------------------
// Dynamic-k runtime deepening.
// ---------------------------------------------------------------------------

#[test]
fn dynamic_k_deepens_when_filters_thin_the_pool() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::retrieval::planner::RetrieverConfig;

    // Only every 10th slot is a live row, so the tombstone filter keeps
    // ~top_n/10 of a returned page. A 100-deep first pass yields 10
    // survivors (< limit 15); the deeper 200-pass yields 20 (truncated
    // to 15). Without deepening the caller would get only 10.
    let dir = TempDir::new().expect("tempdir");
    let mut metadata = MetadataDb::open(dir.path().join("metadata.redb")).expect("open");
    seed_active_slots(&mut metadata, (10..=400).step_by(10).map(|s| s as u64));

    let calls = Arc::new(AtomicUsize::new(0));
    let ctx = RetrievalExecutorContext {
        semantic: Arc::new(CountingSemantic {
            calls: calls.clone(),
        }),
        lexical: Arc::new(MockLexical::ok(Vec::new())),
        graph: Arc::new(MockGraph::ok(Vec::new())),
        metadata: Arc::new(metadata),
        caller_namespace: brain_core::NamespaceId::SYSTEM.raw(),
        caller_space: brain_core::SpaceId::default(),
        scope_mode: brain_metadata::ScopeMode::Space,
        #[cfg(feature = "rerank")]
        cross_encoder: None,
        space_vectors: None,
        semantic_query: Some(SemanticQuery::Text("test query".into())),
    };

    let req = QueryRequest {
        text: Some("budget".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        limit: 15,
        ..Default::default()
    };
    let mut qp = plan(&req).expect("plan");
    // Pin the first pass below the ceiling so there is room to deepen,
    // independent of how the router classified the query.
    for r in &mut qp.retrievers {
        r.top_n = 100;
        if let RetrieverConfig::Semantic { ef_search, .. } = &mut r.config {
            *ef_search = 100;
        }
    }

    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "under-target + saturated first pass should trigger one deeper re-query"
    );
    assert_eq!(
        result.items.len(),
        15,
        "the deeper pass surfaces enough survivors to fill the limit"
    );
}

#[test]
fn dynamic_k_no_deepen_when_first_pass_fills_limit() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::retrieval::planner::RetrieverConfig;

    // All returned slots are live (default 0..256 seed), so a 100-deep
    // first pass already returns far more survivors than the limit. No
    // saturation-driven deepening: the retriever runs exactly once.
    let (_dir, ctx) = make_ctx(Some(MockSemantic::ok(Vec::new())), None, None);
    let calls = Arc::new(AtomicUsize::new(0));
    let ctx = RetrievalExecutorContext {
        semantic: Arc::new(CountingSemantic {
            calls: calls.clone(),
        }),
        ..ctx
    };

    let req = QueryRequest {
        text: Some("budget".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        limit: 10,
        ..Default::default()
    };
    let mut qp = plan(&req).expect("plan");
    for r in &mut qp.retrievers {
        r.top_n = 100;
        if let RetrieverConfig::Semantic { ef_search, .. } = &mut r.config {
            *ef_search = 100;
        }
    }

    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "a first pass that already fills the limit must not re-query"
    );
    assert_eq!(result.items.len(), 10);
}

#[test]
fn union_deepened_keeps_shallow_survivor_dropped_by_deep_truncation() {
    use crate::retrieval::executor::{QueryMetadata, QueryResult};
    use crate::retrieval::fusion::{FusedItem, RetrieverContribution};

    // Build a fused item for a slot. The two passes can rank shared hits
    // differently as lane candidates change; we model that directly.
    let fi = |slot: u64| FusedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 0)),
        fused_score: 1.0,
        contributing: vec![RetrieverContribution {
            retriever: Retriever::Semantic,
            rank: 1,
            raw_score: 0.9,
        }],
        rerank_score: None,
    };
    let result = |slots: &[u64]| QueryResult {
        items: slots.iter().map(|s| fi(*s)).collect(),
        metadata: QueryMetadata::default(),
    };
    let slot_of = |f: &FusedItem| match f.id {
        RankedItemId::Memory(m) => m.slot(),
        _ => unreachable!(),
    };

    // Shallow pass under-filled (2 < limit 3) with survivors {1, 2}. The
    // deep pass, with different lane candidates and truncated to limit, is
    // [1, 5, 6] — it kept shallow slot 1 but dropped shallow slot 2 past
    // the cut. Returning `retry` wholesale (the old behaviour) would lose
    // slot 2; the union must keep it.
    let shallow = result(&[1, 2]);
    let deep = result(&[1, 5, 6]);

    let out = super::union_deepened(shallow, deep, 3);

    let out_slots: std::collections::HashSet<u64> = out.items.iter().map(slot_of).collect();
    assert!(out.items.len() <= 3, "must not exceed limit: {out_slots:?}");
    assert!(
        out_slots.contains(&2),
        "shallow survivor dropped by deep truncation must be preserved: {out_slots:?}"
    );
    // Both shallow survivors kept.
    assert!(out_slots.contains(&1) && out_slots.contains(&2));
    // A deep-only item fills the remaining slot (deep order preferred).
    assert!(out_slots.contains(&5));
    // after_limit reflects the unioned length.
    assert_eq!(
        out.metadata.filter_stats.after_limit,
        out.items.len() as u32
    );
}

// ---------------------------------------------------------------------------
// Cue→anchor entity-graph expansion.
// ---------------------------------------------------------------------------

fn graph_anchor_mode_of(plan: &crate::retrieval::planner::QueryPlan) -> Option<GraphAnchorMode> {
    plan.retrievers.iter().find_map(|r| match &r.config {
        RetrieverConfig::Graph { anchor_mode, .. } => Some(*anchor_mode),
        _ => None,
    })
}

fn cue_ctx(metadata: MetadataDb) -> RetrievalExecutorContext {
    RetrievalExecutorContext {
        semantic: Arc::new(MockSemantic::ok(Vec::new())),
        lexical: Arc::new(MockLexical::ok(Vec::new())),
        graph: Arc::new(MockGraph::ok(Vec::new())),
        metadata: Arc::new(metadata),
        caller_namespace: brain_core::NamespaceId::SYSTEM.raw(),
        caller_space: brain_core::SpaceId::default(),
        scope_mode: brain_metadata::ScopeMode::Space,
        #[cfg(feature = "rerank")]
        cross_encoder: None,
        space_vectors: None,
        semantic_query: Some(SemanticQuery::Text("test query".into())),
    }
}

fn cue_request(text: &str) -> QueryRequest {
    QueryRequest {
        text: Some(text.into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Graph]),
        ..Default::default()
    }
}

/// Write one named entity through the mention-backed put: a name now lives in
/// an encrypted mention, so a fixture has to name the subject whose key opens
/// it.
fn put_named_entity(
    wtxn: &redb::WriteTransaction,
    metadata: &MetadataDb,
    id: EntityId,
    name: &str,
) {
    brain_metadata::test_support::fixture_entity_types(wtxn, __ts().namespace_id);
    brain_metadata::entity_put(
        wtxn,
        metadata.entity_keys().expect("entity keys"),
        __ts(),
        id,
        EntityType::PERSON_ID,
        &brain_metadata::entity::ops::MentionWrite::named(
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
            brain_core::SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            0,
            name,
        ),
    )
    .expect("put");
}

#[test]
fn cue_anchor_upgrades_blind_graph_to_resolved_entity() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open")
        .with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
    let sarah_id = EntityId::new();
    {
        let wtxn = metadata.write_txn().expect("wtxn");
        put_named_entity(&wtxn, &metadata, sarah_id, "Sarah");
        wtxn.commit().expect("commit");
    }
    let ctx = cue_ctx(metadata);

    let req = cue_request("Tell me about Sarah");
    let qp = plan(&req).expect("plan");
    // A blind memory-from-semantic graph lane is what the resolver upgrades.
    assert_eq!(
        graph_anchor_mode_of(&qp),
        Some(GraphAnchorMode::MemoryFromSemantic)
    );

    let rewritten = super::resolve_cue_anchor(&qp, &req, &ctx).expect("Sarah resolves");
    assert_eq!(
        graph_anchor_mode_of(&rewritten),
        Some(GraphAnchorMode::MemoryFromEntityCue(sarah_id)),
        "the named subject becomes the graph anchor"
    );
}

#[test]
fn cue_anchor_falls_back_when_no_entity_matches() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = MetadataDb::open(dir.path().join("metadata.redb")).expect("open");
    let ctx = cue_ctx(metadata);

    let req = cue_request("Tell me about Nobody");
    let qp = plan(&req).expect("plan");
    // No entity named in the query exists → keep the original plan.
    assert!(super::resolve_cue_anchor(&qp, &req, &ctx).is_none());
}

#[test]
fn cue_anchor_falls_back_on_two_distinct_entities() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open")
        .with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
    for name in ["Sarah", "Aurora"] {
        let wtxn = metadata.write_txn().expect("wtxn");
        put_named_entity(&wtxn, &metadata, EntityId::new(), name);
        wtxn.commit().expect("commit");
    }
    let ctx = cue_ctx(metadata);

    // Two known entities named → ambiguous for a single-anchor walk → fall back.
    let req = cue_request("Did Sarah meet Aurora");
    let qp = plan(&req).expect("plan");
    assert!(super::resolve_cue_anchor(&qp, &req, &ctx).is_none());
}

// ---------------------------------------------------------------------------
// Pseudo-relevance feedback (non-LLM read-time query expansion).
// ---------------------------------------------------------------------------

/// Lexical mock that records the term set of every call and replays a
/// queued response per call (the last response repeats once drained).
/// Lets a PRF test observe both the bare probe and the expanded re-probe.
#[derive(Clone)]
struct RecordingLexical {
    captured: Arc<StdMutex<Vec<Vec<String>>>>,
    responses: Arc<StdMutex<std::collections::VecDeque<Vec<RankedItem>>>>,
}

impl LexicalRetriever for RecordingLexical {
    fn retrieve(
        &self,
        _namespace: brain_core::NamespaceId,
        _spaces: &[SpaceId],
        query: &LexicalQuery,
        _scope: LexicalScope,
        _config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        self.captured
            .lock()
            .expect("lock")
            .push(query.terms.clone());
        let mut r = self.responses.lock().expect("lock");
        let resp = if r.len() > 1 {
            r.pop_front().unwrap_or_default()
        } else {
            r.front().cloned().unwrap_or_default()
        };
        Ok(resp)
    }
}

/// Write text payloads for the given `(slot, text)` pairs so the PRF feedback
/// harvest has something to mine.
///
/// `seed_active_memories` writes the rows these belong to, and those rows name
/// no subject — so the payload seals under the SPACE-level payload key §3c
/// decides for that form. A row that DID name a subject would seal under that
/// subject's data key, and the other variant on it would refuse at read
/// rather than fall back.
fn seed_texts<'a>(metadata: &MetadataDb, rows: impl IntoIterator<Item = (u64, &'a str)>) {
    let wtxn = metadata.write_txn().expect("wtxn");
    for (slot, text) in rows {
        let id = MemoryId::pack(0, slot, 0);
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
            id,
            text.as_bytes(),
        )
        .expect("insert text");
    }
    wtxn.commit().expect("commit");
}

fn prf_request(text: &str) -> QueryRequest {
    QueryRequest {
        text: Some(text.into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Lexical]),
        limit: 10,
        ..Default::default()
    }
}

#[test]
fn prf_expansion_terms_keeps_recurring_topical_words() {
    let texts = [
        "a gift from my grandma in my home country sweden",
        "i still miss sweden and the long winters there",
        "we moved away from sweden many years ago",
    ];
    let refs: Vec<&str> = texts.to_vec();
    let query = vec!["caroline".to_string(), "move".to_string()];
    let terms = super::prf_expansion_terms(&refs, &query);
    // "sweden" recurs across all three feedback docs → survives the
    // doc-freq >= 2 bar; single-doc words ("grandma", "winters") do not.
    assert!(terms.contains(&"sweden".to_string()), "got {terms:?}");
    assert!(!terms.contains(&"grandma".to_string()), "got {terms:?}");
    // Query terms are never re-harvested.
    assert!(!terms.contains(&"caroline".to_string()));
    assert!(terms.len() <= super::PRF_EXPANSION_TERMS);
}

#[test]
fn prf_expansion_terms_drops_short_and_stopwords() {
    let texts = ["the of an it sweden id ok", "the of an it sweden by no"];
    let refs: Vec<&str> = texts.to_vec();
    let terms = super::prf_expansion_terms(&refs, &[]);
    // Only "sweden" clears the stopword + min-length filters in both docs.
    assert_eq!(terms, vec!["sweden".to_string()]);
}

#[test]
fn prf_expansion_terms_empty_without_recurrence() {
    // Each topical word appears in exactly one doc → nothing clears the
    // doc-freq >= 2 bar → no expansion (fail-open to the bare query).
    let texts = ["alpha beta", "gamma delta"];
    let refs: Vec<&str> = texts.to_vec();
    assert!(super::prf_expansion_terms(&refs, &[]).is_empty());
}

#[test]
fn merge_lexical_hits_is_recall_additive_and_reranked() {
    let mut existing = vec![ranked_memory(1, 1, 3.0), ranked_memory(2, 2, 1.0)];
    // slot 2 reappears with a higher score; slot 9 is new.
    let expanded = vec![ranked_memory(2, 1, 5.0), ranked_memory(9, 2, 2.0)];
    super::merge_lexical_hits(&mut existing, expanded, 10);
    let ids: Vec<u64> = existing
        .iter()
        .map(|it| match it.id {
            RankedItemId::Memory(m) => m.slot(),
            _ => unreachable!(),
        })
        .collect();
    // No original hit dropped; new id added.
    assert!(ids.contains(&1) && ids.contains(&2) && ids.contains(&9));
    // Re-sorted by (best) score: slot2 (5.0) > slot1 (3.0) > slot9 (2.0).
    assert_eq!(ids, vec![2, 1, 9]);
    // Dense 1-based ranks.
    assert_eq!(existing[0].rank, 1);
    assert_eq!(existing[2].rank, 3);
}

#[test]
fn prf_reprobes_lexical_with_expansion_on_low_specificity_query() {
    let dir = TempDir::new().expect("tempdir");
    let mut metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open")
        .with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
    seed_active_memories(&mut metadata, 0..256);
    seed_texts(
        &metadata,
        [
            (1, "a gift from my grandma in my home country sweden"),
            (2, "i still miss sweden and the long winters there"),
            (3, "we moved away from sweden many years ago"),
        ],
    );

    // Semantic supplies the feedback set (slots 1-3); bare lexical is
    // empty, the expanded re-probe surfaces the answer (slot 42).
    let semantic = MockSemantic::ok(vec![
        ranked_memory(1, 1, 0.9),
        ranked_memory(2, 2, 0.8),
        ranked_memory(3, 3, 0.7),
    ]);
    let captured = Arc::new(StdMutex::new(Vec::new()));
    let mut responses = std::collections::VecDeque::new();
    responses.push_back(Vec::new()); // bare probe: no lexical hit
    responses.push_back(vec![ranked_memory(42, 1, 2.5)]); // expanded probe
    let lexical = RecordingLexical {
        captured: captured.clone(),
        responses: Arc::new(StdMutex::new(responses)),
    };

    let ctx = RetrievalExecutorContext {
        semantic: Arc::new(semantic),
        lexical: Arc::new(lexical),
        graph: Arc::new(MockGraph::ok(Vec::new())),
        metadata: Arc::new(metadata),
        caller_namespace: brain_core::NamespaceId::SYSTEM.raw(),
        caller_space: brain_core::SpaceId::default(),
        scope_mode: brain_metadata::ScopeMode::Space,
        #[cfg(feature = "rerank")]
        cross_encoder: None,
        space_vectors: None,
        semantic_query: Some(SemanticQuery::Text("test query".into())),
    };

    let req = prf_request("Where did Caroline move from?");
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    let calls = captured.lock().expect("lock").clone();
    assert_eq!(calls.len(), 2, "bare probe + one PRF re-probe: {calls:?}");
    assert!(
        calls[1].iter().any(|t| t == "sweden"),
        "re-probe carries the harvested term: {:?}",
        calls[1]
    );
    let has_answer = result.items.iter().any(|it| match it.id {
        RankedItemId::Memory(m) => m.slot() == 42,
        _ => false,
    });
    assert!(has_answer, "PRF-surfaced answer reaches the result set");
}

#[test]
fn an_expanded_lane_reports_the_total_fusion_received() {
    let dir = TempDir::new().expect("tempdir");
    let mut metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open")
        .with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
    seed_active_memories(&mut metadata, 0..256);
    seed_texts(
        &metadata,
        [
            (1, "a gift from my grandma in my home country sweden"),
            (2, "i still miss sweden and the long winters there"),
            (3, "we moved away from sweden many years ago"),
        ],
    );

    // The bare probe matches nothing and the expanded re-probe carries the
    // lane's only two candidates, so a total taken before the merge would
    // report a lane that produced nothing.
    let semantic = MockSemantic::ok(vec![
        ranked_memory(1, 1, 0.9),
        ranked_memory(2, 2, 0.8),
        ranked_memory(3, 3, 0.7),
    ]);
    let captured = Arc::new(StdMutex::new(Vec::new()));
    let mut responses = std::collections::VecDeque::new();
    responses.push_back(Vec::new());
    responses.push_back(vec![ranked_memory(42, 1, 2.5), ranked_memory(43, 2, 1.5)]);
    let lexical = RecordingLexical {
        captured,
        responses: Arc::new(StdMutex::new(responses)),
    };

    let ctx = RetrievalExecutorContext {
        semantic: Arc::new(semantic),
        lexical: Arc::new(lexical),
        graph: Arc::new(MockGraph::ok(Vec::new())),
        metadata: Arc::new(metadata),
        caller_namespace: brain_core::NamespaceId::SYSTEM.raw(),
        caller_space: brain_core::SpaceId::default(),
        scope_mode: brain_metadata::ScopeMode::Space,
        #[cfg(feature = "rerank")]
        cross_encoder: None,
        space_vectors: None,
        semantic_query: Some(SemanticQuery::Text("test query".into())),
    };

    let req = prf_request("Where did Caroline move from?");
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, true, &ctx)).expect("execute");

    let total = result
        .metadata
        .retriever_total_results
        .iter()
        .find(|(r, _)| *r == Retriever::Lexical)
        .map(|(_, c)| *c)
        .expect("lexical total");
    let candidates = result
        .metadata
        .retriever_candidates
        .iter()
        .find(|(r, _)| *r == Retriever::Lexical)
        .map(|(_, c)| c.len())
        .expect("lexical candidates");
    assert_eq!(
        total, candidates,
        "the reported total counts the candidates fusion received",
    );
    assert_eq!(total, 2, "both expanded hits are counted");
}

#[test]
fn a_declining_lane_reports_no_candidates() {
    let dir = TempDir::new().expect("tempdir");
    let mut metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open")
        .with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
    seed_active_memories(&mut metadata, 0..256);

    // A lane with no vector to probe contributes nothing, so re-reading the
    // post-merge lanes must not invent a total for it.
    let ctx = RetrievalExecutorContext {
        semantic: Arc::new(MockSemantic::ok(vec![ranked_memory(1, 1, 0.9)])),
        lexical: Arc::new(MockLexical::ok(vec![ranked_memory(7, 1, 3.0)])),
        graph: Arc::new(MockGraph::ok(Vec::new())),
        metadata: Arc::new(metadata),
        caller_namespace: brain_core::NamespaceId::SYSTEM.raw(),
        caller_space: brain_core::SpaceId::default(),
        scope_mode: brain_metadata::ScopeMode::Space,
        #[cfg(feature = "rerank")]
        cross_encoder: None,
        space_vectors: None,
        semantic_query: None,
    };

    let req = prf_request("a cue whose content terms are plentiful enough to skip expansion");
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, true, &ctx)).expect("execute");

    let semantic_total = result
        .metadata
        .retriever_total_results
        .iter()
        .find(|(r, _)| *r == Retriever::Semantic)
        .map(|(_, c)| *c)
        .expect("semantic total");
    assert_eq!(semantic_total, 0, "a lane that never ran reports zero");
    assert!(
        result
            .metadata
            .retriever_outcomes
            .iter()
            .any(|o| o.retriever == Retriever::Semantic
                && matches!(o.status, RetrieverStatus::Skipped(_))),
        "the skipped lane still names itself in the outcome ledger",
    );
}

#[test]
fn prf_skips_high_specificity_query() {
    let dir = TempDir::new().expect("tempdir");
    let mut metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open")
        .with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ));
    seed_active_memories(&mut metadata, 0..256);
    seed_texts(&metadata, [(1, "sweden sweden sweden")]);

    let semantic = MockSemantic::ok(vec![ranked_memory(1, 1, 0.9)]);
    let captured = Arc::new(StdMutex::new(Vec::new()));
    let mut responses = std::collections::VecDeque::new();
    responses.push_back(vec![ranked_memory(5, 1, 1.0)]);
    let lexical = RecordingLexical {
        captured: captured.clone(),
        responses: Arc::new(StdMutex::new(responses)),
    };
    let ctx = RetrievalExecutorContext {
        semantic: Arc::new(semantic),
        lexical: Arc::new(lexical),
        graph: Arc::new(MockGraph::ok(Vec::new())),
        metadata: Arc::new(metadata),
        caller_namespace: brain_core::NamespaceId::SYSTEM.raw(),
        caller_space: brain_core::SpaceId::default(),
        scope_mode: brain_metadata::ScopeMode::Space,
        #[cfg(feature = "rerank")]
        cross_encoder: None,
        space_vectors: None,
        semantic_query: Some(SemanticQuery::Text("test query".into())),
    };

    // Six content words → above the low-specificity gate → no PRF pass.
    let req = prf_request("What special gift did grandma send Caroline from Sweden");
    let qp = plan(&req).expect("plan");
    let _ =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert_eq!(
        captured.lock().expect("lock").len(),
        1,
        "high-specificity query must not trigger a PRF re-probe",
    );
}

fn __ts() -> brain_metadata::RowScope {
    // Match the executor context's default caller scope (system
    // namespace + default/zero space) so seeded entities + statements
    // are reachable by the cue-anchor / graph-expansion read paths,
    // which read under `ctx.caller_scope()`.
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0u8; 16])
}

#[test]
fn correct_derived_lexical_keeps_genuine_drops_prf_echo() {
    use crate::retrieval::fusion::{FusedItem, RetrieverContribution};
    use std::collections::HashSet;

    // Each item carries a Semantic lane plus one Lexical lane; provenance
    // decides what happens to that Lexical tag.
    let mk = |slot: u64| FusedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 0)),
        fused_score: 1.0,
        contributing: vec![
            RetrieverContribution {
                retriever: Retriever::Semantic,
                rank: 1,
                raw_score: 0.5,
            },
            RetrieverContribution {
                retriever: Retriever::Lexical,
                rank: 1,
                raw_score: 0.5,
            },
        ],
        rerank_score: None,
    };
    let id = |slot: u64| RankedItemId::Memory(MemoryId::pack(0, slot, 0));
    // slot 1: genuine original-query lexical hit; slot 2: PRF-only (echo).
    let mut fused = vec![mk(1), mk(2)];
    let orig: HashSet<RankedItemId> = [id(1)].into_iter().collect();

    super::correct_derived_lexical(&mut fused, &orig);

    let lanes = |f: &FusedItem| {
        f.contributing
            .iter()
            .map(|c| c.retriever)
            .collect::<Vec<_>>()
    };
    // Original lexical hit keeps its independent Lexical lane.
    assert_eq!(
        lanes(&fused[0]),
        vec![Retriever::Semantic, Retriever::Lexical]
    );
    // PRF-only echo loses the Lexical tag entirely (circular, not independent).
    assert_eq!(lanes(&fused[1]), vec![Retriever::Semantic]);
    // fused_score is never touched — recall/ranking preserved.
    assert!(fused
        .iter()
        .all(|f| (f.fused_score - 1.0).abs() < f32::EPSILON as f64));
}

#[test]
fn correct_derived_lexical_preserves_graph_tag() {
    use crate::retrieval::fusion::{FusedItem, RetrieverContribution};
    use std::collections::HashSet;

    // A graph-expansion hit arrives already tagged Graph — it is routed
    // into the GRAPH lane upstream, so fusion stamps it Graph before this
    // runs. It also picked up a PRF-echo Lexical tag (not in orig). The
    // echo lexical tag must be dropped while the independent Graph tag
    // survives, so graph-expansion hits stay tagged Graph.
    let mut fused = vec![FusedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, 3, 0)),
        fused_score: 1.0,
        contributing: vec![
            RetrieverContribution {
                retriever: Retriever::Graph,
                rank: 1,
                raw_score: 0.7,
            },
            RetrieverContribution {
                retriever: Retriever::Lexical,
                rank: 2,
                raw_score: 0.4,
            },
        ],
        rerank_score: None,
    }];
    let orig: HashSet<RankedItemId> = HashSet::new();

    super::correct_derived_lexical(&mut fused, &orig);

    let lanes: Vec<Retriever> = fused[0].contributing.iter().map(|c| c.retriever).collect();
    assert_eq!(lanes, vec![Retriever::Graph]);
}

// ---------------------------------------------------------------------------
// Planner → retriever forwarding.
//
// Each test names one thing the planner guarantees a lane is handed, and
// fails if the executor stops handing it over. The stubs record every
// invocation, so the assertions read the config a lane actually received
// rather than the results it happened to return.
// ---------------------------------------------------------------------------

/// A cue with enough signal for every lane, planned with exactly the
/// listed retrievers.
fn forwarding_request(retrievers: Vec<Retriever>) -> QueryRequest {
    QueryRequest {
        text: Some("quarterly budget review with Caroline in Sweden".into()),
        retrievers: RetrieverSelection::Explicit(retrievers),
        ..Default::default()
    }
}

/// A session scope that names the space's default session alongside a
/// real one: `0` is an ordinary selectable member, never "any session".
fn forwarding_sessions() -> Vec<u64> {
    vec![7, 0]
}

fn run(
    qp: &crate::retrieval::planner::QueryPlan,
    req: &QueryRequest,
    include_statements: bool,
    ctx: &RetrievalExecutorContext,
) {
    futures_lite::future::block_on(execute(qp, req, include_statements, false, ctx))
        .expect("execute");
}

/// The lexical lane's probe of the memory corpus — the plan's fan-out call.
fn memory_probe(calls: &Calls<LexicalCall>) -> LexicalCall {
    calls
        .all()
        .into_iter()
        .find(|c| c.scope == LexicalScope::MemoryText)
        .expect("lexical lane never probed the memory corpus")
}

/// The lexical lane's probe of the statement corpus. Exactly one per
/// invocation that searches statements.
fn statement_probe(calls: &Calls<LexicalCall>) -> LexicalCall {
    let probes: Vec<LexicalCall> = calls
        .all()
        .into_iter()
        .filter(|c| c.scope == LexicalScope::StatementText)
        .collect();
    assert_eq!(
        probes.len(),
        1,
        "statement corpus must be probed exactly once"
    );
    probes.into_iter().next().expect("statement probe")
}

// --- Semantic lane ---------------------------------------------------------

#[test]
fn semantic_lane_receives_the_request_session_scope() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        session_filter: forwarding_sessions(),
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert_eq!(calls.first().config.filters.0.session_ids, vec![7, 0]);
}

#[test]
fn semantic_lane_widens_ef_search_under_a_session_scope() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        session_filter: forwarding_sessions(),
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let mut qp = plan(&req).expect("plan");
    for r in &mut qp.retrievers {
        if let RetrieverConfig::Semantic { ef_search, .. } = &mut r.config {
            *ef_search = 50;
        }
    }
    run(&qp, &req, false, &ctx);

    // A session-gated vector search visits ineligible nodes, so the beam
    // widens fourfold over the planned `ef`.
    assert_eq!(calls.first().config.ef_search, 200);
}

#[test]
fn semantic_lane_receives_the_request_space_scope() {
    let space = SpaceId::new();
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        space_filter: vec![space],
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert_eq!(calls.first().config.filters.0.space_ids, vec![space]);
}

#[test]
fn semantic_lane_pins_the_caller_space_when_the_request_names_none() {
    let caller_space = SpaceId::new();
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx_scoped(
        Some(sem),
        None,
        None,
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = forwarding_request(vec![Retriever::Semantic]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    // A single-space read stays in the caller's space.
    assert_eq!(calls.first().config.filters.0.space_ids, vec![caller_space]);
}

#[test]
fn semantic_lane_leaves_space_open_under_a_namespace_wide_read() {
    let caller_space = SpaceId::new();
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx_scoped(
        Some(sem),
        None,
        None,
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Namespace,
    );

    let req = forwarding_request(vec![Retriever::Semantic]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    // A namespace-wide read admits every space the caller owns; the
    // namespace wall below still holds.
    assert!(
        calls.first().config.filters.0.space_ids.is_empty(),
        "namespace-wide read must not pin a space: {:?}",
        calls.first().config.filters.0.space_ids
    );
}

#[test]
fn semantic_lane_receives_the_caller_namespace() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx_scoped(
        Some(sem),
        None,
        None,
        4242,
        SpaceId::default(),
        brain_metadata::ScopeMode::Space,
    );

    let req = forwarding_request(vec![Retriever::Semantic]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    // The tenant wall: the vector lane admits only the caller's namespace.
    assert_eq!(calls.first().config.filters.0.namespace_id, 4242);
}

/// The vector lane ranks memories and statements in one probe under one
/// filter set, so a statement-only axis is not pushed into it: a memory row
/// carries no statement kind and would be gated out by one. The axis is
/// enforced after fusion instead.
#[test]
fn semantic_lane_does_not_receive_the_statement_kind_pre_filter() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        kind_filter: vec![brain_core::StatementKind::Preference],
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    // The probe spans both vector corpora, and takes no statement axis.
    assert_eq!(calls.first().scope, SemanticScope::Both);
    assert_eq!(calls.first().config.filters.0.statement_kind, None);
    // Unenforced nowhere: the chain still carries it.
    assert_eq!(
        qp.post_filters.kind_filter,
        vec![brain_core::StatementKind::Preference]
    );
}

/// Same for the predicate axis: it is a statement axis, and the vector
/// lane's single filter set also gates memory rows.
#[test]
fn semantic_lane_does_not_receive_the_predicate_pre_filter() {
    let predicate = brain_core::PredicateId::from(7_u32);
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        predicate_filter: vec![predicate],
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    assert_eq!(calls.first().scope, SemanticScope::Both);
    assert_eq!(calls.first().config.filters.0.predicate_id, None);
    assert_eq!(qp.post_filters.predicate_filter, vec![predicate]);
}

/// A request that names a space and a time window pushes both: naming one
/// axis never suppresses the other.
#[test]
fn semantic_lane_receives_the_space_and_temporal_pre_filters_together() {
    let space = SpaceId::new();
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        space_filter: vec![space],
        time_filter: Some(crate::retrieval::router::TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    let filters = calls.first().config.filters.0.clone();
    assert_eq!(filters.space_ids, vec![space]);
    assert_eq!(filters.created_at_ms, Some(100..=900));
}

#[test]
fn semantic_lane_receives_the_temporal_pre_filter() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        time_filter: Some(crate::retrieval::router::TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert_eq!(
        calls.first().config.filters.0.created_at_ms,
        Some(100..=900)
    );
}

#[test]
fn semantic_lane_receives_the_tombstone_gate() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = QueryRequest {
        include_tombstoned: true,
        ..forwarding_request(vec![Retriever::Semantic])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    // An admin read that asks for soft-forgotten rows gets them from the
    // vector lane rather than having them excluded at source.
    assert!(calls.first().config.filters.0.include_tombstoned);
}

#[test]
fn semantic_lane_receives_the_planned_depth_and_knobs() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = forwarding_request(vec![Retriever::Semantic]);
    let mut qp = plan(&req).expect("plan");
    for r in &mut qp.retrievers {
        r.top_n = 137;
        if let RetrieverConfig::Semantic {
            ef_search,
            similarity_threshold,
            timeout_ms,
        } = &mut r.config
        {
            *ef_search = 77;
            *similarity_threshold = 0.42;
            *timeout_ms = 123;
        }
    }
    run(&qp, &req, false, &ctx);

    let call = calls.first();
    assert_eq!(call.config.top_k, 137);
    assert_eq!(call.config.ef_search, 77);
    assert!(
        (call.config.similarity_threshold - 0.42).abs() < 1e-6,
        "similarity threshold: {}",
        call.config.similarity_threshold
    );
    assert_eq!(call.config.timeout_ms, 123);
    // The RECALL default excludes soft-forgotten rows.
    assert!(!call.config.filters.0.include_tombstoned);
}

#[test]
fn semantic_lane_searches_memories_only_for_a_plain_recall() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = forwarding_request(vec![Retriever::Semantic]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert_eq!(calls.first().scope, SemanticScope::Memory);
}

#[test]
fn semantic_lane_spans_statements_for_a_typed_graph_query() {
    let sem = MockSemantic::ok(Vec::new());
    let calls = sem.calls();
    let (_dir, ctx) = make_ctx(Some(sem), None, None);

    let req = forwarding_request(vec![Retriever::Semantic]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    assert_eq!(calls.first().scope, SemanticScope::Both);
}

// --- Lexical lane ----------------------------------------------------------

#[test]
fn lexical_lane_receives_the_request_session_scope() {
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = QueryRequest {
        session_filter: forwarding_sessions(),
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert_eq!(memory_probe(&calls).query.filters.session_ids, vec![7, 0]);
}

/// The lexical probe is issued against the caller's own namespace.
///
/// The namespace selects the index, so a probe issued against the wrong one
/// would read another tenant's documents with no filter standing between
/// them. It comes from the authenticated context and never from the query.
#[test]
fn the_lexical_probe_carries_the_callers_namespace() {
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, mut ctx) = make_ctx(None, Some(lex), None);
    ctx.caller_namespace = 4242;

    let req = forwarding_request(vec![Retriever::Lexical]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    let expected = brain_core::NamespaceId::from(ctx.caller_namespace);
    let recorded = calls.all();
    assert!(
        !recorded.is_empty(),
        "no lexical probe ran, so this test checked nothing",
    );
    assert!(
        recorded.iter().all(|call| call.namespace == expected),
        "every lexical probe must use the caller namespace"
    );
}

#[test]
fn lexical_lane_receives_the_request_space_scope() {
    let space = SpaceId::new();
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = QueryRequest {
        space_filter: vec![space],
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert_eq!(memory_probe(&calls).spaces, vec![space]);
}

#[test]
fn lexical_lane_receives_the_temporal_pre_filter() {
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = QueryRequest {
        time_filter: Some(crate::retrieval::router::TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert_eq!(
        memory_probe(&calls).query.filters.created_at_ms,
        Some(100..=900)
    );
}

#[test]
fn lexical_lane_receives_the_planned_depth_and_knobs() {
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = forwarding_request(vec![Retriever::Lexical]);
    let mut qp = plan(&req).expect("plan");
    for r in &mut qp.retrievers {
        r.top_n = 137;
        if let RetrieverConfig::Lexical {
            bm25_k1,
            bm25_b,
            min_score,
            timeout_ms,
        } = &mut r.config
        {
            *bm25_k1 = 2.5;
            *bm25_b = 0.33;
            *min_score = Some(1.5);
            *timeout_ms = 123;
        }
    }
    run(&qp, &req, false, &ctx);

    let call = memory_probe(&calls);
    assert_eq!(call.config.top_k, 137);
    assert!(
        (call.config.bm25_k1 - 2.5).abs() < 1e-6,
        "k1: {}",
        call.config.bm25_k1
    );
    assert!(
        (call.config.bm25_b - 0.33).abs() < 1e-6,
        "b: {}",
        call.config.bm25_b
    );
    assert_eq!(call.config.min_score, Some(1.5));
    assert_eq!(call.config.timeout_ms, 123);
}

#[test]
fn lexical_statement_probe_carries_the_caller_space_and_session_scope() {
    let caller_space = SpaceId::new();
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        Some(lex),
        None,
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = QueryRequest {
        session_filter: forwarding_sessions(),
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    // The memory corpus is ranked first, then the statement corpus under
    // the same session scope and inside the caller's space.
    assert_eq!(calls.first().scope, LexicalScope::MemoryText);
    let stmt = statement_probe(&calls);
    assert_eq!(stmt.query.filters.session_ids, vec![7, 0]);
    assert_eq!(stmt.spaces, vec![caller_space]);
    // Both corpora rank the same term set.
    assert_eq!(stmt.query.terms, memory_probe(&calls).query.terms);
}

#[test]
fn lexical_lane_skips_the_statement_probe_for_a_plain_recall() {
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = forwarding_request(vec![Retriever::Lexical]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert!(
        calls
            .all()
            .iter()
            .all(|c| c.scope == LexicalScope::MemoryText),
        "RECALL ranks memories only: {:?}",
        calls.all().iter().map(|c| c.scope).collect::<Vec<_>>()
    );
}

/// The memory-text probe ranks memories, which carry neither a statement
/// kind nor a predicate. Those axes never travel on its query; the chain
/// enforces them.
#[test]
fn lexical_memory_probe_receives_no_statement_axis() {
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = QueryRequest {
        kind_filter: vec![brain_core::StatementKind::Preference],
        predicate_filter: vec![brain_core::PredicateId::from(7_u32)],
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    let memory = memory_probe(&calls);
    assert_eq!(memory.query.filters.statement_kind, None);
    assert_eq!(memory.query.filters.predicate_id, None);
    assert_eq!(qp.post_filters.kind_filter.len(), 1);
    assert_eq!(qp.post_filters.predicate_filter.len(), 1);
}

/// The statement-text probe is the target that ranks statements on their own
/// kind and predicate, so a typed-graph query's kind and predicate axes
/// bound which statements enter its top-k.
#[test]
fn lexical_statement_probe_receives_the_statement_axes() {
    let predicate = brain_core::PredicateId::from(7_u32);
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = QueryRequest {
        kind_filter: vec![brain_core::StatementKind::Preference],
        predicate_filter: vec![predicate],
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    let stmt = statement_probe(&calls);
    assert_eq!(
        stmt.query.filters.statement_kind,
        Some(brain_core::StatementKind::Preference)
    );
    assert_eq!(stmt.query.filters.predicate_id, Some(predicate.raw()));
}

/// A named space does not suppress the statement axes: the statement-text
/// probe ranks inside the space *and* inside the requested kind.
#[test]
fn lexical_statement_probe_receives_the_space_and_the_statement_axes_together() {
    let space = SpaceId::new();
    let predicate = brain_core::PredicateId::from(7_u32);
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = QueryRequest {
        space_filter: vec![space],
        kind_filter: vec![brain_core::StatementKind::Preference],
        predicate_filter: vec![predicate],
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    let stmt = statement_probe(&calls);
    assert_eq!(stmt.spaces, vec![space]);
    assert_eq!(
        stmt.query.filters.statement_kind,
        Some(brain_core::StatementKind::Preference)
    );
    assert_eq!(stmt.query.filters.predicate_id, Some(predicate.raw()));
}

/// A creation-time window is a memory axis. It bounds the memory-text probe
/// and never travels on the statement-text query, which has no such field.
#[test]
fn lexical_statement_probe_receives_no_creation_time_window() {
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx(None, Some(lex), None);

    let req = QueryRequest {
        time_filter: Some(crate::retrieval::router::TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);

    assert_eq!(
        memory_probe(&calls).query.filters.created_at_ms,
        Some(100..=900)
    );
    assert_eq!(statement_probe(&calls).query.filters.created_at_ms, None);
    assert!(qp.post_filters.time_filter.is_some());
}

/// Precedence guard. With every axis named at once, no probe receives a
/// filter its scope refuses — asserted against a lane that applies the
/// tantivy scope rule and fails the query, exactly as the real index does.
#[test]
fn no_probe_receives_a_filter_its_scope_refuses() {
    let (_dir, ctx) = make_ctx_lexical(Arc::new(StrictLexical));

    let req = QueryRequest {
        space_filter: vec![SpaceId::new()],
        session_filter: forwarding_sessions(),
        kind_filter: vec![brain_core::StatementKind::Preference],
        predicate_filter: vec![brain_core::PredicateId::from(7_u32)],
        time_filter: Some(crate::retrieval::router::TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..forwarding_request(vec![Retriever::Lexical])
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, true, false, &ctx)).expect("execute");

    match outcome_status(&result.metadata, Retriever::Lexical) {
        Some(RetrieverStatus::Success) => {}
        other => panic!("a refused filter reached a probe: {other:?}"),
    }
}

// --- Graph lane ------------------------------------------------------------

/// The walk takes the space scope and nothing else: its config has no field
/// for a creation-time window, a statement kind or a predicate, so those
/// axes stay with the post-fusion chain.
#[test]
fn graph_lane_receives_only_the_space_scope() {
    let caller_space = SpaceId::new();
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        None,
        Some(gr),
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![caller_space],
        kind_filter: vec![brain_core::StatementKind::Preference],
        predicate_filter: vec![brain_core::PredicateId::from(7_u32)],
        time_filter: Some(crate::retrieval::router::TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    // The walk still ran: a named-but-unpushable axis never turns into a
    // refusal, only the space scope can do that.
    let call = calls.first();
    let expected: [u8; 16] = caller_space.into();
    assert_eq!(call.config.caller_space_bytes, expected);
    assert!(!call.config.namespace_wide);
    // Everything the walk cannot rank on is enforced after fusion.
    assert_eq!(qp.post_filters.kind_filter.len(), 1);
    assert_eq!(qp.post_filters.predicate_filter.len(), 1);
    assert!(qp.post_filters.time_filter.is_some());
}

#[test]
fn graph_lane_receives_the_request_session_scope() {
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx(None, None, Some(gr));

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        session_filter: forwarding_sessions(),
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    // A walk scoped to one conversation is built only from that
    // conversation's evidence.
    assert_eq!(calls.first().config.session_ids, vec![7, 0]);
}

#[test]
fn graph_lane_receives_the_caller_namespace_and_space() {
    let caller_space = SpaceId::new();
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        None,
        Some(gr),
        4242,
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    let call = calls.first();
    let expected_space: [u8; 16] = caller_space.into();
    assert_eq!(call.config.caller_namespace, 4242);
    assert_eq!(call.config.caller_space_bytes, expected_space);
    // A single-space read pins the walk to the caller's space.
    assert!(!call.config.namespace_wide);
}

#[test]
fn graph_lane_widens_across_spaces_under_a_namespace_wide_read() {
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        None,
        Some(gr),
        brain_core::NamespaceId::SYSTEM.raw(),
        SpaceId::new(),
        brain_metadata::ScopeMode::Namespace,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert!(calls.first().config.namespace_wide);
}

#[test]
fn graph_lane_receives_the_planned_depth_and_knobs() {
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx(None, None, Some(gr));

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        ..forwarding_request(vec![Retriever::Graph])
    };
    let mut qp = plan(&req).expect("plan");
    for r in &mut qp.retrievers {
        r.top_n = 137;
        if let RetrieverConfig::Graph {
            max_depth,
            max_branching,
            timeout_ms,
            ..
        } = &mut r.config
        {
            *max_depth = 2;
            *max_branching = 11;
            *timeout_ms = 123;
        }
    }
    run(&qp, &req, false, &ctx);

    let call = calls.first();
    assert_eq!(call.config.top_k, 137);
    assert_eq!(call.config.max_depth, 2);
    assert_eq!(call.config.max_branching, 11);
    assert_eq!(call.config.timeout_ms, 123);
}

#[test]
fn graph_lane_receives_the_planned_traversal_spec() {
    let anchor = EntityId::new();
    let relation = brain_core::RelationTypeId::from(9_u32);
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx(None, None, Some(gr));

    let req = QueryRequest {
        entity_anchor: Some(anchor),
        ..forwarding_request(vec![Retriever::Graph])
    };
    let mut qp = plan(&req).expect("plan");
    for r in &mut qp.retrievers {
        if let RetrieverConfig::Graph {
            max_depth,
            direction,
            relation_types,
            include_statements,
            ..
        } = &mut r.config
        {
            *max_depth = 2;
            *direction = brain_index::Direction::Incoming;
            *relation_types = Some(vec![relation]);
            *include_statements = false;
        }
    }
    run(&qp, &req, false, &ctx);

    match &calls.first().query {
        GraphQuery::Star {
            anchor: got_anchor,
            depth,
            direction,
            relation_types,
            include_statements,
        } => {
            assert_eq!(*got_anchor, brain_index::GraphAnchor::Entity(anchor));
            assert_eq!(*depth, 2);
            assert_eq!(*direction, brain_index::Direction::Incoming);
            assert_eq!(relation_types.as_deref(), Some(&[relation][..]));
            assert!(!include_statements);
        }
        other => panic!("entity-anchored plan must walk a star: {other:?}"),
    }
}

/// A request naming the caller's own space is the production shape: the
/// walk is pinned to that space and reports the same scope the vector lane
/// received.
#[test]
fn graph_lane_walks_the_space_the_request_named() {
    let caller_space = SpaceId::new();
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        None,
        Some(gr),
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![caller_space],
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    let call = calls.first();
    let expected: [u8; 16] = caller_space.into();
    assert_eq!(call.config.caller_space_bytes, expected);
    assert!(!call.config.namespace_wide);
}

/// A named space set pins the walk even under a namespace-wide read: the
/// request asked for one space, so the walk may not widen to every space
/// the caller owns.
#[test]
fn graph_lane_pins_a_named_space_under_a_namespace_wide_read() {
    let caller_space = SpaceId::new();
    let gr = MockGraph::ok(Vec::new());
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        None,
        Some(gr),
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Namespace,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![caller_space],
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    assert!(
        !calls.first().config.namespace_wide,
        "a request naming one space must not widen the walk across spaces"
    );
}

/// The walk names one space; a request naming a different one is refused
/// rather than answered from the caller's space. The lane contributes
/// nothing and says so — it never returns rows from a space nobody asked
/// for.
#[test]
fn graph_lane_refuses_a_space_it_cannot_walk() {
    let caller_space = SpaceId::new();
    let other_space = SpaceId::new();
    let gr = MockGraph::ok(vec![ranked_memory(3, 1, 0.9)]);
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        None,
        Some(gr),
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![other_space],
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert!(
        calls.all().is_empty(),
        "the walk must not run with a space scope it cannot enforce"
    );
    assert!(result.items.is_empty());
    match outcome_status(&result.metadata, Retriever::Graph) {
        Some(RetrieverStatus::Failure(msg)) => {
            assert!(msg.contains("one space"), "got {msg}");
        }
        other => panic!("expected Failure, got {other:?}"),
    }
}

/// A multi-space request is refused for the same reason: the walk cannot
/// name a set.
#[test]
fn graph_lane_refuses_a_multi_space_scope() {
    let caller_space = SpaceId::new();
    let gr = MockGraph::ok(vec![ranked_memory(3, 1, 0.9)]);
    let calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        None,
        Some(gr),
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![caller_space, SpaceId::new()],
        ..forwarding_request(vec![Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    let result =
        futures_lite::future::block_on(execute(&qp, &req, false, false, &ctx)).expect("execute");

    assert!(calls.all().is_empty());
    match outcome_status(&result.metadata, Retriever::Graph) {
        Some(RetrieverStatus::Failure(_)) => {}
        other => panic!("expected Failure, got {other:?}"),
    }
}

/// The space the walk receives is the space the request asked for — the
/// two sources can never name different spaces.
#[test]
fn graph_lane_space_agrees_with_the_semantic_lane() {
    let caller_space = SpaceId::new();
    let sem = MockSemantic::ok(Vec::new());
    let gr = MockGraph::ok(Vec::new());
    let sem_calls = sem.calls();
    let gr_calls = gr.calls();
    let (_dir, ctx) = make_ctx_scoped(
        Some(sem),
        None,
        Some(gr),
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        brain_metadata::ScopeMode::Space,
    );

    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![caller_space],
        ..forwarding_request(vec![Retriever::Semantic, Retriever::Graph])
    };
    let qp = plan(&req).expect("plan");
    run(&qp, &req, false, &ctx);

    let semantic_spaces = sem_calls.first().config.filters.0.space_ids.clone();
    assert_eq!(semantic_spaces, vec![caller_space]);
    let walked: [u8; 16] = gr_calls.first().config.caller_space_bytes;
    let expected: [u8; 16] = semantic_spaces[0].into();
    assert_eq!(
        walked, expected,
        "the graph walk and the vector lane must search the same space"
    );
}

// ---------------------------------------------------------------------------
// Lexical space selection: each space has its own index, so the probe names
// the spaces it reads.
// ---------------------------------------------------------------------------

fn lexical_spaces_for(
    scope_mode: brain_metadata::ScopeMode,
    registered: &[SpaceId],
) -> (SpaceId, Vec<SpaceId>) {
    let caller_space = SpaceId::new();
    let lex = MockLexical::ok(Vec::new());
    let calls = lex.calls();
    let (_dir, ctx) = make_ctx_scoped(
        None,
        Some(lex),
        None,
        brain_core::NamespaceId::SYSTEM.raw(),
        caller_space,
        scope_mode,
    );
    {
        let wtxn = ctx.metadata.write_txn().expect("wtxn");
        let keys = brain_metadata::registry::keys::InMemorySpaceKeys::new();
        for (i, space) in registered.iter().enumerate() {
            brain_metadata::space_create(
                &wtxn,
                &keys,
                ctx.caller_namespace,
                (*space).into(),
                format!("space-{i}"),
                0,
                None,
            )
            .expect("register space");
        }
        wtxn.commit().expect("commit");
    }
    let req = forwarding_request(vec![Retriever::Lexical]);
    let qp = plan(&req).expect("plan");
    run(&qp, &req, true, &ctx);
    let recorded = calls.all();
    assert_eq!(recorded.len(), 2, "a memory probe and a statement probe");
    assert_eq!(recorded[0].spaces, recorded[1].spaces);
    (caller_space, recorded[0].spaces.clone())
}

#[test]
fn a_single_space_read_probes_only_the_caller_space_index() {
    let (caller, spaces) = lexical_spaces_for(brain_metadata::ScopeMode::Space, &[]);
    assert_eq!(spaces, vec![caller]);
}

#[test]
fn a_fused_read_probes_the_caller_and_knowledge_space_indexes() {
    let (caller, spaces) = lexical_spaces_for(
        brain_metadata::ScopeMode::SpaceAndKnowledge,
        &[SpaceId::new()],
    );
    let knowledge = SpaceId::from(brain_metadata::knowledge_space(
        brain_core::NamespaceId::SYSTEM.raw(),
    ));
    assert_eq!(spaces, vec![caller, knowledge]);
}

#[test]
fn a_namespace_wide_read_probes_every_registered_space_index() {
    let sibling = SpaceId::new();
    let (caller, spaces) = lexical_spaces_for(brain_metadata::ScopeMode::Namespace, &[sibling]);
    let knowledge = SpaceId::from(brain_metadata::knowledge_space(
        brain_core::NamespaceId::SYSTEM.raw(),
    ));
    assert_eq!(spaces, vec![caller, knowledge, sibling]);
}
