//! Scoped retrieval latency and work for published graphs at two occupancies.

use std::future::Future;
use std::hint::black_box;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedFuture, VECTOR_DIM};
use brain_index::{
    HnswIndex, IndexParams, SemanticFilters, SemanticFiltersConfigSlot, SemanticQuery,
    SemanticRetriever, SemanticRetrieverConfig, SemanticScope, SharedHnsw, SpaceVectorSource,
};
use brain_metadata::tables::memory::{
    memory_scope_index_put, space_timeline_key, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE,
    MEMORIES_TABLE,
};
use brain_metadata::{FrameCrypto, MetadataDb, RowScope, SealedUnder, VectorPointer};
use brain_ops::index::semantic_retriever::{install_space_graph_budget, BrainSemanticRetriever};
use brain_planner::executor::context::{FixtureKeySources, NamespaceStores, QueryCue, QueryCues};
use brain_planner::executor::{execute_reason, ExecutorContext, WriterError, WriterHandle};
use brain_planner::plan::common::SessionScope;
use brain_planner::plan::path::{EvidenceResponseStep, TraversalStep};
use brain_planner::plan::reason::{AggregationStep, ReasonPlan};
use brain_protocol::envelope::request::ObservationInput;
use brain_storage::frames::pipeline::FrameAppender;
use brain_storage::frames::writer::FrameKey;
use criterion::{BenchmarkId, Criterion};
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

const NS: NamespaceId = NamespaceId::SYSTEM;
const EF: usize = 32;
const LATENCY_SAMPLES: usize = 256;
const SPACE_ROWS: [usize; 4] = [1_000, 5_000, 20_000, 21_000];
const SCOPED_SESSION: u64 = 1;
const UNKNOWN_SESSION: u64 = 99;
const UNPUBLISHED_SESSION: u64 = 98;
const CUE: &str = "The release is blocked";

struct FixedDispatcher([f32; VECTOR_DIM]);

impl Dispatcher for FixedDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> EmbedFuture<'a> {
        Box::pin(async move { Ok(self.0) })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![self.0; texts.len()]) })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

struct ReadOnly;

impl WriterHandle for ReadOnly {
    fn reserve_memory_id(
        &self,
        _: NamespaceId,
    ) -> Pin<Box<dyn Future<Output = Result<MemoryId, WriterError>> + '_>> {
        unreachable!("scoped searches never reserve memory IDs")
    }
}

struct FrameReadPath;

impl SpaceVectorSource for FrameReadPath {
    fn vector_at(&self, _: u64, _: u32) -> Option<[f32; VECTOR_DIM]> {
        None
    }
}

fn vector(mut seed: u64) -> [f32; VECTOR_DIM] {
    let mut v = std::array::from_fn(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1 << 24) as f32 - 0.5
    });
    v[0] = 12.0;
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn space_id(index: usize) -> SpaceId {
    SpaceId::from([(index + 1) as u8; 16])
}

fn populate(ctx: &ExecutorContext, graph: &mut HnswIndex, published: usize) {
    let tenant = ctx.tenant_store().expect("tenant store");
    let paths = ctx.stores.namespace_paths(NS).expect("namespace paths");
    let fallback_start = SPACE_ROWS[..3].iter().sum::<usize>();
    let scoped_rows = fallback_start + SPACE_ROWS[3];
    let total = (published + 1).max(scoped_rows);
    let eligible_total = total - 1;
    let mut start = 0;
    for (space_index, rows) in SPACE_ROWS
        .into_iter()
        .chain(std::iter::once(total - scoped_rows))
        .enumerate()
        .filter(|&(_, rows)| rows > 0)
    {
        let space = space_id(space_index);
        let name = format!("bench-{space_index}");
        let key = FrameKey {
            space,
            subject: None,
        };
        let crypto = FrameCrypto::new(RowScope::new(NS, space), tenant.subject_keys().unwrap());
        let mut frames = FrameAppender::open(paths.space(space), space, "memory_embedding")
            .expect("frame appender");
        let mut named_rows = 0;
        for offset in (0..rows).step_by(1_024) {
            let txn = tenant.write_txn().unwrap();
            let mut placements = Vec::new();
            for position in offset..rows.min(offset + 1_024) {
                let ordinal = start + position;
                // Every scope size is present at both graph occupancies.
                let unpublished = space_index == 3 && position == 0;
                let eligible_ordinal = if ordinal >= fallback_start {
                    ordinal - 1
                } else {
                    ordinal
                };
                let publish = !unpublished
                    && (eligible_ordinal + 1) * published / eligible_total
                        > eligible_ordinal * published / eligible_total;
                // Arm D has one live memory outside the published graph.
                let session = if unpublished {
                    UNPUBLISHED_SESSION
                } else if publish && named_rows < 5 && space_index != 3 {
                    named_rows += 1;
                    SCOPED_SESSION
                } else {
                    0
                };
                let slot = ordinal as u64 + 1;
                let id = MemoryId::pack(NS.raw(), slot, 1);
                let row = MemoryMetadata::new_active(
                    id,
                    NS,
                    space,
                    SessionId::from(session),
                    id.slot(),
                    id.version(),
                    None,
                    TrustTier::Observed,
                    MemoryKind::Semantic,
                    [0; 16],
                    0.5,
                    0,
                    slot,
                );
                txn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(id.to_be_bytes(), &row)
                    .unwrap();
                let timeline =
                    space_timeline_key(NS.raw(), space.into(), slot, session, id.to_be_bytes());
                txn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                    .unwrap()
                    .insert(&timeline[..], &())
                    .unwrap();
                memory_scope_index_put(&txn, NS.raw(), space.into(), id.to_be_bytes()).unwrap();
                brain_metadata::touch_on_write(
                    &txn,
                    tenant.space_keys(),
                    NS.raw(),
                    space.into(),
                    &name,
                    session,
                    slot,
                    true,
                )
                .unwrap();
                let embedding = vector(slot + 1);
                placements.extend(frames.push(&crypto, key, id.raw(), embedding).unwrap());
                if publish {
                    graph.insert(id, &embedding).unwrap();
                }
            }
            placements.extend(frames.flush(&crypto).unwrap());
            for placement in placements {
                let pointer = VectorPointer::new(
                    placement.segment,
                    placement.frame_offset,
                    placement.row_index,
                    SealedUnder::Space,
                )
                .unwrap();
                brain_metadata::memory_vector_pointer_put(
                    &txn,
                    MemoryId::from_raw(placement.row_id),
                    pointer,
                )
                .unwrap();
            }
            txn.commit().unwrap();
        }
        assert_eq!(
            named_rows,
            if space_index == 3 { 0 } else { 5 },
            "space {space_index} named-row count"
        );
        start += rows;
    }
    assert_eq!(graph.len(), published);
}

fn reason_plan(k: usize, sessions: &[u64]) -> ReasonPlan {
    let traversal = TraversalStep {
        edge_kinds: Vec::new(),
        max_depth: 0,
        bidirectional: false,
        max_paths: 0,
    };
    ReasonPlan {
        session_scope: SessionScope(sessions.iter().copied().map(SessionId::from).collect()),
        observation: ObservationInput::ByText(CUE.into()),
        depth: 0,
        confidence_threshold: 0.0,
        max_inferences: k as u32,
        budget_wall_time_ms: 1_000,
        embedding: None,
        base_recall: None,
        supports_traversal: traversal.clone(),
        contradicts_traversal: traversal,
        aggregation: AggregationStep {
            max_supporting: k / 2,
            max_contradicting: k - k / 2,
            include_aggregate_confidence: false,
        },
        response: EvidenceResponseStep {
            include_paths: false,
            include_text: false,
            include_metadata: false,
        },
        estimated_cost_ms: 0.0,
    }
}

#[derive(Default)]
struct Work {
    admissions: Option<u64>,
    traversals: Option<u64>,
    frames_opened: Option<u64>,
    message: String,
}

impl Visit for Work {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "admission_checks" => self.admissions = Some(value),
            "traversals" => self.traversals = Some(value),
            "frames_opened" => self.frames_opened = Some(value),
            _ => {}
        }
    }
}

#[derive(Clone, Default)]
struct WorkCollector(Arc<Mutex<Work>>);

impl Subscriber for WorkCollector {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_event() && *metadata.level() == tracing::Level::DEBUG
    }

    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut fields = Work::default();
        event.record(&mut fields);
        let mut totals = self.0.lock().unwrap();
        if let Some(value) = fields.admissions {
            *totals.admissions.get_or_insert(0) += value;
            totals.frames_opened.get_or_insert(0);
        }
        if let Some(value) = fields.traversals {
            *totals.traversals.get_or_insert(0) += value;
        }
        if let Some(value) = fields.frames_opened {
            *totals.frames_opened.get_or_insert(0) += value;
            if fields.message.contains("single-space scan stage costs") {
                totals.admissions.get_or_insert(0);
            }
        }
    }
}

fn report(case: &str, mut search: impl FnMut() -> usize) {
    let mut samples = [0; LATENCY_SAMPLES];
    black_box(search());
    for sample in &mut samples {
        let started = Instant::now();
        black_box(search());
        *sample = started.elapsed().as_nanos();
    }
    samples.sort_unstable();
    let work = WorkCollector::default();
    let hits = tracing::subscriber::with_default(work.clone(), search);
    let work = work.0.lock().unwrap();
    let p50_ns = samples[(LATENCY_SAMPLES * 50).div_ceil(100) - 1];
    let p99_ns = samples[(LATENCY_SAMPLES * 99).div_ceil(100) - 1];
    let admissions = work
        .admissions
        .map_or_else(|| "n/a".into(), |v| v.to_string());
    let traversals = work.traversals.unwrap_or(0);
    let frames_opened = work
        .frames_opened
        .map_or_else(|| "n/a".into(), |v| v.to_string());
    println!(
        "{case} p50_ns={p50_ns} p99_ns={p99_ns} admissions={admissions} traversals={traversals} frames_opened={frames_opened} hits={hits}",
    );
}

fn scoped_search(c: &mut Criterion) {
    assert!(install_space_graph_budget(0));
    for published in [10_000, 100_000] {
        let dir = tempfile::tempdir().unwrap();
        let shard = Arc::new(MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let query = vector(1);
        let embedder = Arc::new(FixedDispatcher(query));
        let params = IndexParams::default_v1();
        let (shared, _) = SharedHnsw::new(params).unwrap();
        let stores = NamespaceStores::new(shard, dir.path().to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        let retriever = Arc::new(BrainSemanticRetriever::new(
            embedder.clone(),
            shared.clone(),
            None,
            stores.clone(),
        ));
        let mut cues = QueryCues::new();
        cues.insert(
            CUE.to_owned(),
            QueryCue::new(embedder.fingerprint(), query.to_vec()).unwrap(),
        )
        .unwrap();
        let ctx = ExecutorContext::new(embedder, shared.clone(), stores, Arc::new(ReadOnly))
            .with_space_vectors(Rc::new(FrameReadPath))
            .with_semantic_retriever(retriever.clone())
            .with_query_cues(cues);
        let mut graph = HnswIndex::with_capacity_hint(params, published).unwrap();
        populate(&ctx, &mut graph, published);
        shared.swap(graph);
        let query = SemanticQuery::Vector(Box::new(query));
        let mut group = c.benchmark_group(format!("scoped_search/N={published}"));
        group.sample_size(10);
        group.warm_up_time(std::time::Duration::from_millis(500));
        group.measurement_time(std::time::Duration::from_secs(1));

        for (arm, index, sessions) in [
            ("A", 0, &[UNKNOWN_SESSION][..]),
            ("B", 0, &[SCOPED_SESSION]),
            ("B", 1, &[SCOPED_SESSION]),
            ("B", 2, &[SCOPED_SESSION]),
            ("C", 0, &[]),
            ("C", 1, &[]),
            ("C", 2, &[]),
            ("D", 3, &[UNPUBLISHED_SESSION]),
        ] {
            let space = space_id(index);
            let ctx = ctx.clone().with_caller_space(space);
            for k in [5, 10] {
                let plan = reason_plan(k, sessions);
                let config = SemanticRetrieverConfig {
                    top_k: k,
                    ef_search: EF,
                    filters: SemanticFiltersConfigSlot(SemanticFilters {
                        namespace_id: NS.raw(),
                        space_ids: vec![space],
                        session_ids: sessions.to_vec(),
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                let retrieve = || {
                    let hits = retriever
                        .retrieve(&query, SemanticScope::Memory, &config, Some(&FrameReadPath))
                        .unwrap();
                    hits.len()
                };
                let reason = || {
                    futures_lite::future::block_on(execute_reason(plan.clone(), &ctx, false))
                        .unwrap()
                        .base_memories
                        .len()
                };
                let case = format!("{arm}/rows={}/k={k}", SPACE_ROWS[index]);
                for (path, search) in [
                    ("retrieve", &retrieve as &dyn Fn() -> usize),
                    ("reason", &reason as &dyn Fn() -> usize),
                ] {
                    let label = format!("scoped_search/N={published}/{path}/{case}");
                    let mut reported = false;
                    group.bench_function(BenchmarkId::new(path, &case), |b| {
                        if !reported {
                            report(&label, search);
                            reported = true;
                        }
                        b.iter(|| black_box(search()));
                    });
                }
            }
        }
        group.finish();
    }
}

fn main() {
    let mut criterion = Criterion::default().configure_from_args();
    scoped_search(&mut criterion);
    criterion.final_summary();
}
