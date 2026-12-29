//! Planning time of one exact recall against in-memory planning state.
//!
//! Each size is a space of `rows` memories with a synthetic vocabulary of `rows` terms,
//! each memory filing `TERMS_PER_MEMORY` distinct terms drawn log-uniformly from the
//! vocabulary, so a few terms are frequent and most are rare. The term summary is sized
//! from this machine's per-space budget, as a resident space's summary is. Planning is the
//! work a recall does before execution: the in-memory statistics read (counts plus one
//! summary estimate per distinct cue term), binding the query shape, and lowering it with
//! its slot-binding plan.
//!
//! Criterion reports the mean; the percentile pass after it times each plan on its own and
//! prints p50, p90, p99, p99.9 and the maximum per size. The quiet pass runs on one thread.
//! The contended pass adds one thread filing into the summary throughout, the way a
//! concurrent commit does.
//!
//! ```text
//! cargo bench -p brain-planner --bench plan_recall
//! ```

use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use brain_core::bounds::SlotStoreBounds;
use brain_core::{SpaceId, VECTOR_DIM};
use brain_metadata::{
    ensure_lexical_key, lexical_key, BuildStep, InMemoryEntityKeys, LexicalAnalyzer,
    PostingsTotals, TermDigest, TermSummary, TermSummaryBuild,
};
use brain_planner::executor::{
    PlanningCounts, ProcessLexicalAnalyzer, SpacePlanning, TermSummaryInstall,
};
use brain_planner::plan::recall::{ReadInstant, SlotRequest};
use brain_planner::query::{
    AnnState, AnnTopK, BoundQuery, Fuse, Hydrate, LexicalState, LexicalTopK, Limit, LogicalPlan,
    PhysicalPlan, PlannedRecall, QueryScope, RowPredicateSummary, SpacePlanContext,
    VectorAccessStats, VectorCosts, EXACT_RECALL_BUDGET,
};
use brain_planner::PlannerConfig;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use redb::{Database, ReadableDatabase};
use tempfile::TempDir;
use uuid::Uuid;

/// The space sizes the planning target is stated for.
const SIZES: [u64; 3] = [1_000, 50_000, 1_000_000];
/// Synthetic workload: distinct terms one memory files.
const TERMS_PER_MEMORY: usize = 8;
/// Synthetic workload: ranks spread over five orders of magnitude, so the cue mixes
/// frequent, rare and (in the smaller spaces) absent terms with the same term count at
/// every size.
const CUE: &str = "term0 term1 term10 term100 term1000 term10000 term100000 term0 unseen";
/// Synthetic request: the result page size.
const LIMIT: usize = 10;
/// Timed plans per size in the percentile pass.
const SAMPLES: usize = 200_000;

struct Space {
    planning: SpacePlanning,
    access: VectorAccessStats,
    config: PlannerConfig,
    scope: QueryScope,
    _dir: TempDir,
}

fn word(rank: usize) -> String {
    format!("term{rank}")
}

fn digests(summary: &TermSummary, text: &str) -> Vec<TermDigest> {
    let mut terms = Vec::new();
    ProcessLexicalAnalyzer.terms(text, &mut terms);
    terms.iter().map(|term| summary.digest(term)).collect()
}

/// splitmix64 (Steele, Lea and Flood, OOPSLA 2014): a reproducible synthetic stream.
fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A rank drawn log-uniformly from `0..vocabulary`.
fn rank(state: &mut u64, vocabulary: usize) -> usize {
    let unit = (next(state) >> 11) as f64 / (1u64 << 53) as f64;
    ((vocabulary as f64).powf(unit) as usize).saturating_sub(1)
}

fn space(rows: u64) -> Space {
    let budget_bytes = SlotStoreBounds::for_machine(brain_core::bounds::active())
        .segment_index_bytes()
        .get();
    let dir = TempDir::new().unwrap();
    let db = Database::create(dir.path().join("records.redb")).unwrap();
    let keys = InMemoryEntityKeys::new([0; brain_crypto::DATA_KEY_LEN]);
    let namespace_id = 1;
    let space_id = SpaceId(Uuid::nil());
    let write = db.begin_write().unwrap();
    ensure_lexical_key(&write, Some(&keys), namespace_id, space_id).unwrap();
    write.commit().unwrap();
    let read = db.begin_read().unwrap();
    let key = lexical_key(&read, Some(&keys), namespace_id, space_id).unwrap();
    let mut build = TermSummaryBuild::start(read, key, budget_bytes).unwrap();
    while build.step(NonZeroUsize::MAX).unwrap() == BuildStep::More {}
    let summary = build.finish().unwrap();

    let vocabulary = rows as usize;
    let by_rank: Vec<Vec<TermDigest>> = (0..vocabulary)
        .map(|rank| digests(&summary, &word(rank)))
        .collect();
    let mut stream = rows;
    let mut memory = Vec::with_capacity(TERMS_PER_MEMORY);
    for _ in 0..rows {
        memory.clear();
        while memory.len() < TERMS_PER_MEMORY.min(vocabulary) {
            let drawn = rank(&mut stream, vocabulary);
            for digest in &by_rank[drawn] {
                if !memory.contains(digest) {
                    memory.push(*digest);
                }
            }
        }
        summary.file(&memory);
    }

    let counts = PlanningCounts::new(
        rows,
        rows / 2,
        rows,
        LexicalState::Ready,
        rows,
        rows,
        PostingsTotals::default(),
    );
    let planning = SpacePlanning::new(counts, budget_bytes);
    planning.stats("", &ProcessLexicalAnalyzer).unwrap();
    let ticket = planning.pin().unwrap();
    assert_eq!(
        planning.install(ticket, summary, counts),
        TermSummaryInstall::Installed
    );

    let identity = SpaceIdentity::new(
        NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap(),
        SpaceId(Uuid::from_u128(2)),
        Uuid::from_u128(3),
    )
    .unwrap();
    // Synthetic measured costs: the exact-scan row cost observed at 50k memories
    // (FINDINGS WP-new-7d, 12-13 µs per row), an index probe, and the rest of a recall.
    let access = VectorAccessStats::new(
        AnnState::Ready {
            nodes: rows,
            tombstoned: 0,
        },
        VectorCosts::new(
            Some(Duration::from_micros(12)),
            Some(Duration::from_micros(400)),
            Some(Duration::from_millis(5)),
        ),
        Duration::from_secs(1),
        NonZeroUsize::MIN,
    );
    Space {
        planning,
        access,
        config: PlannerConfig::default(),
        scope: QueryScope::from_authorized(identity),
        _dir: dir,
    }
}

fn recall(bound: &BoundQuery) -> LogicalPlan {
    let lanes = vec![
        LogicalPlan::AnnTopK(AnnTopK::new(bound, VECTOR_DIM, LIMIT).unwrap()),
        LogicalPlan::LexicalTopK(LexicalTopK::new(bound, LIMIT).unwrap()),
    ];
    let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(fused, LIMIT).unwrap());
    LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap())
}

fn plan(space: &Space) -> PlannedRecall {
    let stats = space
        .planning
        .stats(CUE, &ProcessLexicalAnalyzer)
        .unwrap()
        .with_vector_access(space.access);
    let bound = BoundQuery::new(
        space.scope,
        Some(CUE),
        Some(VECTOR_DIM),
        RowPredicateSummary::Unfiltered,
        LIMIT,
        Instant::now() + Duration::from_secs(1),
    )
    .unwrap();
    let logical = recall(&bound);
    let context = SpacePlanContext::new(&space.config, stats, EXACT_RECALL_BUDGET);
    let request = SlotRequest::new(space.scope, CUE, ReadInstant::at_unix_nanos(1));
    PhysicalPlan::lower_exact_recall_planned_with_slots(
        &bound,
        &logical,
        None,
        &context,
        request,
        Some(Duration::from_micros(800)),
    )
    .unwrap()
}

fn percentile(sorted: &[Duration], per_mille: usize) -> Duration {
    sorted[(sorted.len() * per_mille / 1000).min(sorted.len() - 1)]
}

fn report(rows: u64, pass: &str, space: &Space, mut samples: Vec<Duration>) {
    samples.sort_unstable();
    let serving = space.planning.serving().unwrap();
    let micros = |d: Duration| d.as_secs_f64() * 1e6;
    println!(
        "plan_recall rows={rows} pass={pass} samples={} p50_us={:.2} p90_us={:.2} p99_us={:.2} \
         p999_us={:.2} max_us={:.2} summary_counters={} tracked={} min_count={} lexical_estimate={:?}",
        samples.len(),
        micros(percentile(&samples, 500)),
        micros(percentile(&samples, 900)),
        micros(percentile(&samples, 990)),
        micros(percentile(&samples, 999)),
        micros(*samples.last().unwrap()),
        serving.capacity(),
        serving.tracked(),
        serving.min_count(),
        space
            .planning
            .stats(CUE, &ProcessLexicalAnalyzer)
            .unwrap()
            .lexical_postings(),
    );
}

fn timed(space: &Space) -> Vec<Duration> {
    (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            black_box(plan(space));
            start.elapsed()
        })
        .collect()
}

/// One filer thread counting memories into the serving summary while the bench plans.
fn with_filer<T>(space: &Space, work: impl FnOnce() -> T) -> T {
    let summary: Arc<TermSummary> = space.planning.serving().unwrap();
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            let filed = digests(&summary, "term1 term2 term3 term4 term5 term6 term7 term8");
            while !stop.load(Ordering::Relaxed) {
                summary.file(&filed);
            }
        });
        let out = work();
        stop.store(true, Ordering::Relaxed);
        out
    })
}

fn plan_recall(c: &mut Criterion) {
    let mut group = c.benchmark_group("plan_recall");
    for rows in SIZES {
        let space = space(rows);
        group.bench_with_input(BenchmarkId::new("quiet", rows), &space, |b, space| {
            b.iter(|| black_box(plan(space)));
        });
        report(rows, "quiet", &space, timed(&space));
        let samples = with_filer(&space, || timed(&space));
        report(rows, "one_concurrent_filer", &space, samples);
    }
    group.finish();
}

criterion_group!(benches, plan_recall);
criterion_main!(benches);
