//! The memory-vector lane carries out exactly the path its plan chose, over a space of any
//! size: an exact scan bounded by its share of the deadline, or a probe of the generation's
//! index whose every candidate is re-read and re-scored from the snapshot.

use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::bounds::SlotStoreBounds;
use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId, TrustTier, VECTOR_DIM};
use brain_index::IndexParams;
use brain_metadata::memory_frames::GenerationFrameReader;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{MetadataDb, RowScope, SpacePlacements};
use brain_storage::frames::SegmentHandles;
use brain_storage::{NamespacePaths, SpaceIdentity};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

use super::{
    admits_vector_row, exact_vector_score, run_vector_path, ExactRecallInputs, RecallPipeline,
    VectorPathPlan, VectorPathRun, CHECKPOINT_INTERVAL, RECALL_FRAME_CACHE_BYTES,
};
use crate::config::PlannerConfig;
use crate::executor::resident_space_vectors::fixture::{
    axis, id, keys, random, space, toward, Generation, Memory, MODEL, NAMESPACE,
};
use crate::executor::{
    AnnBuildStep, AnnGraph, MemoryAnn, QueryDeadline, QueryExecutionError, ResidentSpaceVectors,
    VectorAccessCosts, VectorBudget,
};
use crate::query::{
    AccessStrategy, AnnState, AnnTopK, BoundQuery, Estimate, Hydrate, Limit, LogicalPlan,
    OperatorBudget, PhysicalPlan, QueryBudget, QueryScope, RowPredicateSummary, SpacePlanContext,
    UnaryOperator, VectorAccess, VectorAccessStats, VectorCosts, VectorPath, EXACT_RECALL_BUDGET,
};

/// The narrowest accepted graph, so debug builds insert quickly.
fn narrow() -> IndexParams {
    IndexParams {
        m: 4,
        ef_construction: 50,
        ..IndexParams::default()
    }
}

/// Builds `ann` over `g` until it leaves `Building`, under a budget no test space fills.
fn build(g: &Generation, ann: &MemoryAnn) {
    ann.want();
    assert!(ann.begin_build(&VectorBudget::new(u64::MAX)));
    loop {
        match g.snapshot(|s| ann.build_step(s)).unwrap() {
            AnnBuildStep::Building { .. } => {}
            AnnBuildStep::Ready => return,
            step => panic!("the build ended {step:?}"),
        }
    }
}

/// A generation holding `memories` and its built index.
fn indexed(memories: &[Memory]) -> (Generation, MemoryAnn) {
    let g = Generation::new(1);
    g.add(memories);
    let ann = MemoryAnn::new(g.identity, narrow()).unwrap();
    build(&g, &ann);
    (g, ann)
}

fn stats(ann: AnnState, exact_row: Option<Duration>, time_left: Duration) -> VectorAccessStats {
    VectorAccessStats::new(
        ann,
        VectorCosts::new(exact_row, None, None),
        time_left,
        NonZeroUsize::new(narrow().ef_search).unwrap(),
    )
}

/// Plans a lane over `g`'s rows whose measured probe is cheaper than the exact scan, so a
/// ready index is probed.
fn ann_plan(rows: u64, ann: &MemoryAnn, limit: NonZeroUsize) -> VectorAccess {
    let access = VectorAccess::plan(
        rows,
        &VectorAccessStats::new(
            ann.pin().state(),
            VectorCosts::new(
                Some(Duration::from_secs(1)),
                Some(Duration::from_millis(1)),
                None,
            ),
            Duration::from_secs(1),
            NonZeroUsize::new(narrow().ef_search).unwrap(),
        ),
        limit,
    );
    assert!(
        matches!(access.path(), VectorPath::Ann { .. }),
        "{access:?}"
    );
    access
}

/// Carries out `access` over `g`'s snapshot with the executor's runner and row admission,
/// scoring each admitted row from its sealed vector; `slow` is spent on every row first.
fn carry_out(
    g: &Generation,
    access: VectorAccess,
    graph: Option<&AnnGraph>,
    query: &[f32; VECTOR_DIM],
    slow: Duration,
) -> (VectorPathRun, Duration) {
    let txn = g.db.read_txn().unwrap();
    let table = txn.open_table(MEMORIES_TABLE).unwrap();
    let store = SlotStoreBounds::default();
    let mut handles = SegmentHandles::new(
        g.frames.clone(),
        space(),
        store.segment_handles().get(),
        store.segment_index_bytes().get(),
    );
    let mut scan = handles.scan();
    let mut reader = GenerationFrameReader::new(
        &mut scan,
        &txn,
        RowScope::new(NAMESPACE, space()),
        RECALL_FRAME_CACHE_BYTES,
    );
    let keys = keys();
    let mut slowest = Duration::ZERO;
    let run = run_vector_path(
        VectorPathPlan {
            access,
            share_from: None,
            graph,
            query,
            keep: usize::MAX / 2,
        },
        &table,
        || Ok(()),
        |_, row: &MemoryMetadata| {
            let started = Instant::now();
            if !slow.is_zero() {
                std::thread::sleep(slow);
            }
            let scored = if admits_vector_row(row, false, MODEL) {
                reader
                    .read(row, &keys)
                    .map_err(crate::executor::ResidentSpaceRecordsError::from)?
                    .map(|vector| exact_vector_score(query, &vector, 0.0))
            } else {
                None
            };
            slowest = slowest.max(started.elapsed());
            Ok(scored)
        },
    )
    .unwrap();
    (run, slowest)
}

fn ids(run: &VectorPathRun) -> Vec<MemoryId> {
    let mut ranked = run.candidates.clone();
    ranked.sort_unstable_by(super::lane_order);
    ranked
        .iter()
        .map(|item| match item.id {
            brain_index::RankedItemId::Memory(id) => id,
            other => panic!("the vector lane ranks memories only, got {other:?}"),
        })
        .collect()
}

#[test]
fn the_executed_vector_path_is_the_planned_path() {
    let memories: Vec<_> = (1..=48)
        .map(|slot| Memory::new(slot, random(slot)))
        .collect();
    let (g, ready) = indexed(&memories);
    let rows = memories.len() as u64;
    let absent = MemoryAnn::new(g.identity, narrow()).unwrap();
    let mut runner = TestRunner::new(Config::with_cases(48));
    let plans = (
        any::<bool>(),
        prop_oneof![
            Just(None),
            (1u64..5_000_000)
                .prop_map(Duration::from_nanos)
                .prop_map(Some)
        ],
        (0u64..2_000_000).prop_map(Duration::from_micros),
        1usize..64,
        any::<u64>(),
    );
    runner
        .run(&plans, |(built, exact_row, time_left, limit, seed)| {
            let ann = if built { &ready } else { &absent };
            let pin = ann.pin();
            let limit = NonZeroUsize::new(limit).unwrap();
            let access = VectorAccess::plan(rows, &stats(pin.state(), exact_row, time_left), limit);
            let (run, _) = carry_out(
                &g,
                access,
                pin.graph().map(Arc::as_ref),
                &random(seed),
                Duration::ZERO,
            );
            prop_assert_eq!(run.outcome.path(), access.path());
            prop_assert!(run.outcome.rows_visited() <= rows);
            let exact = matches!(access.path(), VectorPath::Exact | VectorPath::ExactBounded);
            if exact && run.outcome.complete() {
                prop_assert_eq!(run.outcome.rows_visited(), rows);
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn an_index_path_executes_only_over_the_index_it_was_planned_on() {
    let g = Generation::new(1);
    g.add(
        &(1..=8)
            .map(|slot| Memory::new(slot, axis(slot as usize)))
            .collect::<Vec<_>>(),
    );
    let vectors = ResidentSpaceVectors::new(g.identity, SlotStoreBounds::default());
    build(&g, vectors.memory_ann());
    let access = ann_plan(8, vectors.memory_ann(), NonZeroUsize::MIN);
    let (bound, scope) = bound_query();
    let plan = recall_plan(&bound, scope, access);
    let envelope = || QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000));
    let vector = axis(1);

    let unpinned = ExactRecallInputs::new("cue", Some((MODEL, &vector)), 0.0);
    assert!(matches!(
        RecallPipeline::validate(&plan, &unpinned, envelope(), (None, None)),
        Err(QueryExecutionError::InvalidRecallPlan)
    ));

    let costs = VectorAccessCosts::default();
    let pinned = ExactRecallInputs::new("cue", Some((MODEL, &vector)), 0.0)
        .with_memory_access(&vectors, &costs);
    let lane = RecallPipeline::validate(&plan, &pinned, envelope(), (None, None))
        .unwrap()
        .semantic
        .expect("the plan reads vectors");
    assert_eq!(lane.access.path(), access.path());
    assert!(lane.graph.is_some());

    // The index dropped after the pin: the recall still probes the graph it pinned.
    vectors.memory_ann().invalidate();
    let lane = RecallPipeline::validate(&plan, &pinned, envelope(), (None, None))
        .unwrap()
        .semantic
        .unwrap();
    let (run, _) = carry_out(
        &g,
        lane.access,
        lane.graph.as_deref(),
        &vector,
        Duration::ZERO,
    );
    assert_eq!(ids(&run).first().copied(), Some(id(1)));
}

#[test]
fn a_small_space_recall_completes_its_semantic_lane_after_large_recalls_on_the_shard() {
    let rows = 100;
    let cue = "fixture";
    let query = axis(1);
    let memories: Vec<_> = (1..=rows).map(|slot| Memory::new(slot, query)).collect();
    let (records, _dir) = Generation::resident(&memories, cue);
    let identity = records.identity();
    let read = records.try_read(identity).unwrap();
    let store = SlotStoreBounds::default();
    let small = ResidentSpaceVectors::new(identity, store);
    let large_identity = SpaceIdentity::new(
        identity.namespace(),
        SpaceId::from([9; 16]),
        identity.generation(),
    )
    .unwrap();
    let large = ResidentSpaceVectors::new(large_identity, store);
    let costs = VectorAccessCosts::default();
    // The 50k-row scan costs about 12 µs per row and has about one second of other work.
    let large_rows = 50_000;
    costs.record_exact(
        Duration::from_micros(12) * large_rows,
        u64::from(large_rows),
    );
    for rest in [Duration::from_millis(950), Duration::from_millis(1050)] {
        large.recall_costs().record_rest(rest);
    }
    let large_rest = large.recall_costs().rest();
    assert!(large_rest.0.unwrap() >= Duration::from_secs(1));

    let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(1), Arc::default());
    let scope = QueryScope::from_authorized(identity);
    let limit = NonZeroUsize::MIN.get();
    let bound = BoundQuery::new(
        scope,
        Some(cue),
        Some(VECTOR_DIM),
        RowPredicateSummary::Unfiltered,
        limit,
        deadline.expires_at(),
    )
    .unwrap();
    let semantic = LogicalPlan::AnnTopK(AnnTopK::new(&bound, VECTOR_DIM, limit).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(semantic, limit).unwrap());
    let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let inputs =
        ExactRecallInputs::new(cue, Some((MODEL, &query)), 0.0).with_memory_access(&small, &costs);
    let config = PlannerConfig::default();
    let answer = read
        .plan_and_execute_recall(
            deadline,
            inputs,
            |_| true,
            |_| Ok(keys()),
            false,
            (
                |stats| {
                    let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
                    Ok(
                        PhysicalPlan::lower_exact_recall_planned(&bound, &logical, None, &context)
                            .unwrap(),
                    )
                },
                |error| error,
            ),
        )
        .unwrap();

    let lane = answer
        .vector_outcome()
        .expect("the recall ran its semantic lane");
    assert_eq!(lane.path(), VectorPath::Exact);
    assert_eq!(lane.rows_visited(), rows);
    assert_eq!(lane.rows_scored(), rows);
    // A complete exact lane carries no semantic degraded marker.
    assert!(lane.complete());
    assert_eq!(answer.into_parts().0.len(), limit);
    assert!(small.recall_costs().rest().0.is_some());
    assert_eq!(large.recall_costs().rest(), large_rest);
}

#[test]
fn a_recall_plans_before_its_snapshot_opens() {
    let cue = "fixture";
    let query = axis(1);
    let (records, dir) = Generation::resident(&[Memory::new(1, query)], cue);
    let identity = records.identity();
    let read = records.try_read(identity).unwrap();
    let namespace = NamespacePaths::at(dir.path(), identity.namespace());
    let control = MetadataDb::open(namespace.metadata_db()).unwrap();
    let placement = SpacePlacements::new(control.db(), identity.namespace(), NonZeroU64::MIN)
        .unwrap()
        .lookup(identity.space())
        .unwrap()
        .unwrap();

    let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(30), Arc::default());
    let scope = QueryScope::from_authorized(identity);
    let limit = NonZeroUsize::MIN.get();
    let bound = BoundQuery::new(
        scope,
        Some(cue),
        Some(VECTOR_DIM),
        RowPredicateSummary::Unfiltered,
        limit,
        deadline.expires_at(),
    )
    .unwrap();
    let semantic = LogicalPlan::AnnTopK(AnnTopK::new(&bound, VECTOR_DIM, limit).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(semantic, limit).unwrap());
    let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let vectors = ResidentSpaceVectors::new(identity, SlotStoreBounds::default());
    let costs = VectorAccessCosts::default();
    let inputs = ExactRecallInputs::new(cue, Some((MODEL, &query)), 0.0)
        .with_memory_access(&vectors, &costs);
    let config = PlannerConfig::default();
    let answer = read
        .plan_and_execute_recall(
            deadline,
            inputs,
            |_| true,
            |_| Ok(keys()),
            false,
            (
                |stats| {
                    assert_eq!(stats.rows(), Some(1));
                    let writer = records.try_write(identity).unwrap();
                    writer.resident().commit_with_records(
                        placement,
                        QueryExecutionError::from,
                        |_, txn| {
                            let memory = id(2);
                            let row = MemoryMetadata::new_active(
                                memory,
                                NAMESPACE,
                                identity.space(),
                                SessionId(1),
                                2,
                                1,
                                None,
                                TrustTier::Observed,
                                MemoryKind::Episodic,
                                [0; 16],
                                0.5,
                                0,
                                1,
                            );
                            txn.open_table(MEMORIES_TABLE)
                                .unwrap()
                                .insert(memory.to_be_bytes(), &row)
                                .unwrap();
                            txn.commit().unwrap();
                            Ok(())
                        },
                    )?;
                    let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
                    Ok(
                        PhysicalPlan::lower_exact_recall_planned(&bound, &logical, None, &context)
                            .unwrap(),
                    )
                },
                std::convert::identity,
            ),
        )
        .unwrap();

    let lane = answer
        .vector_outcome()
        .expect("the recall ran its semantic lane");
    assert_eq!(lane.path(), VectorPath::Exact);
    assert!(lane.complete());
    assert_eq!(lane.rows_visited(), 2);
}

#[test]
fn recall_planning_reads_no_store() {
    let stats = include_str!("resident_space_records/planning.rs");
    for forbidden in [
        "redb",
        "ReadTransaction",
        "StoreRead",
        "RecordsPhaseSnapshot",
        "SlotInventory",
        "ScopedRecallInventory",
        "ResidentRecallRead",
        "MetadataDb",
        "open_table",
        "read_txn",
    ] {
        assert!(
            !stats.contains(forbidden),
            "planning statistics name {forbidden}"
        );
    }

    let source = include_str!("resident_exact_recall.rs");
    let (_, implementation) = source
        .split_once("pub fn plan_and_execute_recall")
        .expect("the resident recall entry point");
    let (body, _) = implementation
        .split_once("\n    }\n}")
        .expect("the end of the resident recall implementation");
    let snapshot = body
        .find("with_snapshot(")
        .expect("the recall opens a snapshot");
    for planning in ["planning_stats(", "plan(stats"] {
        assert!(
            body.find(planning).expect("a recall planning step") < snapshot,
            "{planning} must run before the snapshot opens"
        );
    }
    for forbidden in ["recall_stats(", "cue_document_frequency("] {
        assert!(
            !body.contains(forbidden),
            "recall planning calls {forbidden}"
        );
    }
}

#[test]
fn no_vector_path_exceeds_its_deadline_share() {
    let rows = 600_u64;
    let g = Generation::new(1);
    g.add(
        &(1..=rows)
            .map(|slot| Memory::new(slot, random(slot)))
            .collect::<Vec<_>>(),
    );
    // A scan no share fits: one second per row against a few milliseconds left.
    let time_left = Duration::from_millis(4);
    let access = VectorAccess::plan(
        rows,
        &stats(AnnState::Absent, Some(Duration::from_secs(1)), time_left),
        NonZeroUsize::MIN,
    );
    assert_eq!(access.path(), VectorPath::ExactBounded);
    assert!(access.ann_wanted());
    let share = access.share().unwrap();
    // Each row takes long enough that the whole space cannot fit the share.
    let per_row = Duration::from_micros(100);
    let (run, slowest) = carry_out(&g, access, None, &random(7), per_row);
    assert!(!run.outcome.complete());
    assert!(run.outcome.rows_visited() < rows);
    // The clock is read before every checkpoint interval of rows, so a lane overruns its
    // share by at most one interval of rows.
    let overrun = slowest * (CHECKPOINT_INTERVAL as u32 + 1);
    assert!(
        run.outcome.elapsed() <= share + overrun,
        "{:?} past a share of {share:?} (+{overrun:?})",
        run.outcome.elapsed()
    );

    // The same scan with a share it fits reads every row and is complete.
    let roomy = VectorAccess::plan(
        rows,
        &stats(
            AnnState::Absent,
            Some(Duration::from_nanos(1)),
            Duration::from_secs(60),
        ),
        NonZeroUsize::MIN,
    );
    assert_eq!(roomy.path(), VectorPath::Exact);
    let (run, _) = carry_out(&g, roomy, None, &random(7), Duration::ZERO);
    assert!(run.outcome.complete());
    assert_eq!(run.outcome.rows_visited(), rows);
}

#[test]
fn forgotten_memories_never_surface_from_either_vector_path() {
    let mut runner = TestRunner::new(Config::with_cases(12));
    let spaces = (8u64..40).prop_flat_map(|rows| {
        (
            Just(rows),
            proptest::collection::vec((any::<bool>(), any::<bool>()), rows as usize),
        )
    });
    runner
        .run(&spaces, |(rows, fates)| {
            let memories: Vec<_> = (1..=rows)
                .map(|slot| Memory::new(slot, random(slot)))
                .collect();
            let (g, ann) = indexed(&memories);
            let mut forgotten = Vec::new();
            for (slot, (forget, index_knows)) in (1..=rows).zip(&fates) {
                if *forget {
                    g.forget(slot);
                    forgotten.push(slot);
                    if *index_knows {
                        ann.retire(&[id(slot)]);
                    }
                }
            }
            // A vector the index holds for a memory the snapshot has never stored.
            let unseen = random(rows + 1);
            ann.admit([(id(rows + 1), &unseen)]);
            let pin = ann.pin();
            let graph = pin.graph().map(Arc::as_ref);
            let exact = VectorAccess::unplanned();
            let probe = ann_plan(
                rows + 1,
                &ann,
                NonZeroUsize::new(rows as usize + 1).unwrap(),
            );
            let gone: Vec<_> = forgotten
                .iter()
                .map(|slot| id(*slot))
                .chain([id(rows + 1)])
                .collect();
            for query in forgotten.iter().map(|slot| random(*slot)).chain([unseen]) {
                for access in [exact, probe] {
                    let (run, _) = carry_out(&g, access, graph, &query, Duration::ZERO);
                    let surfaced = ids(&run);
                    for gone in &gone {
                        prop_assert!(
                            !surfaced.contains(gone),
                            "{gone:?} surfaced from {:?}",
                            access.path()
                        );
                    }
                }
            }
            Ok(())
        })
        .unwrap();
}

/// Memories in `clusters` clusters, each memory at cosine 0.9 to its cluster's axis with the
/// rest along a lane of its own, and the `target` memory exactly on its cluster's axis. A
/// query along that axis scores the target 1, its cluster 0.9 and every other cluster 0.
fn separated(rows: u64, target: u64, clusters: u64) -> (Vec<Memory>, [f32; VECTOR_DIM]) {
    let cluster = |slot: u64| (slot % clusters) as usize;
    let own_lane = |slot: u64| clusters as usize + (slot / clusters) as usize;
    assert!(
        own_lane(rows) < VECTOR_DIM,
        "every memory keeps a lane of its own"
    );
    let memories = (1..=rows)
        .map(|slot| {
            let vector = if slot == target {
                axis(cluster(slot))
            } else {
                toward(cluster(slot), own_lane(slot), 0.9)
            };
            Memory::new(slot, vector)
        })
        .collect();
    (memories, axis(cluster(target)))
}

/// Both paths over `rows` separated memories return `target` first.
fn agree_on_the_top_hit(rows: u64, target: u64, clusters: u64) -> (VectorPathRun, VectorPathRun) {
    let (memories, query) = separated(rows, target, clusters);
    let (g, ann) = indexed(&memories);
    let (exact, _) = carry_out(&g, VectorAccess::unplanned(), None, &query, Duration::ZERO);
    let probe = ann_plan(rows, &ann, NonZeroUsize::MIN);
    let pin = ann.pin();
    let (approximate, _) = carry_out(
        &g,
        probe,
        pin.graph().map(Arc::as_ref),
        &query,
        Duration::ZERO,
    );
    assert_eq!(approximate.outcome.path(), probe.path());
    (exact, approximate)
}

#[test]
fn exact_and_ann_agree_on_the_top_hit_for_separated_vectors() {
    let mut runner = TestRunner::new(Config::with_cases(8));
    let spaces = (16u64..160).prop_flat_map(|rows| (Just(rows), 1..=rows, 1u64..8));
    runner
        .run(&spaces, |(rows, target, clusters)| {
            let (exact, approximate) = agree_on_the_top_hit(rows, target, clusters);
            prop_assert_eq!(ids(&exact).first().copied(), Some(id(target)));
            prop_assert_eq!(ids(&approximate).first().copied(), Some(id(target)));
            prop_assert!(approximate.outcome.rows_visited() <= rows);
            Ok(())
        })
        .unwrap();
}

#[test]
fn a_space_past_the_old_scan_cap_is_answered_by_both_paths() {
    // A page of rows past the old 4,096-row refusal.
    let rows = 4_096 + 512;
    let target = rows / 2;
    let (exact, approximate) = agree_on_the_top_hit(rows, target, 8);
    assert!(exact.outcome.complete());
    assert_eq!(exact.outcome.rows_visited(), rows);
    assert_eq!(ids(&exact).first().copied(), Some(id(target)));
    assert!(approximate.outcome.complete());
    assert!(approximate.outcome.rows_visited() < rows);
    assert_eq!(ids(&approximate).first().copied(), Some(id(target)));
}

fn bound_query() -> (BoundQuery, QueryScope) {
    let scope = QueryScope::from_authorized(
        crate::executor::resident_space_vectors::fixture::identity(1),
    );
    let bound = BoundQuery::new(
        scope,
        Some("cue"),
        Some(VECTOR_DIM),
        RowPredicateSummary::Unfiltered,
        8,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap();
    (bound, scope)
}

/// A hydrated two-lane recall whose vector lane carries `access`.
fn recall_plan(bound: &BoundQuery, scope: QueryScope, access: VectorAccess) -> PhysicalPlan {
    let leaf = |strategy, budget| {
        PhysicalPlan::leaf(bound, scope, strategy, budget, Estimate::Unknown).unwrap()
    };
    let fused = PhysicalPlan::fuse(
        vec![
            leaf(
                AccessStrategy::GenerationPostings,
                OperatorBudget::new(u64::MAX, 100, 100, 100),
            ),
            leaf(
                AccessStrategy::Vector(access),
                OperatorBudget::new(100, 100, 100, 100),
            ),
        ],
        NonZeroU32::MIN,
        OperatorBudget::new(200, 200, 200, 200),
        Estimate::Unknown,
    )
    .unwrap();
    let budget = OperatorBudget::new(500, 500, 500, 500);
    let limited = PhysicalPlan::unary(
        fused,
        UnaryOperator::Limit(NonZeroUsize::new(8).unwrap()),
        budget,
        Estimate::Unknown,
    );
    PhysicalPlan::unary(
        limited,
        UnaryOperator::Hydrate {
            include_edges: false,
        },
        budget,
        Estimate::Unknown,
    )
}
