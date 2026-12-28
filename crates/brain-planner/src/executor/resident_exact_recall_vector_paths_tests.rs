//! The memory-vector lane carries out exactly the path its plan chose, over a space of any
//! size: an exact scan bounded by its share of the deadline, or a probe of the generation's
//! index whose every candidate is re-read and re-scored from the snapshot.

use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::bounds::SlotStoreBounds;
use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId, TrustTier, VECTOR_DIM};
use brain_index::IndexParams;
use brain_index::RankedItemId;
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::memory_frames::GenerationFrameReader;
use brain_metadata::query_access::MemoryRead;
use brain_metadata::space_stats::purge_space_stats;
use brain_metadata::tables::memory::{restore_deadline, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{MetadataDb, RowScope, SpacePlacements};
use brain_storage::frames::SegmentHandles;
use brain_storage::{NamespacePaths, SpaceIdentity};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};
use redb::ReadableTable;

use super::super::planning::predicate_matches_tests::{resident_with_facets, soft_forget};
use super::{
    exact_vector_score, run_vector_path, ExactRecallInputs, RecallPipeline, VectorPathPlan,
    VectorPathRun, VectorRows, CHECKPOINT_INTERVAL, RECALL_FRAME_CACHE_BYTES,
};
use crate::config::PlannerConfig;
use crate::executor::resident_space_vectors::fixture::{
    axis, id, keys, random, space, toward, Generation, Memory, MODEL, NAMESPACE,
};
use crate::executor::{
    ann_bytes_per_node, with_vector_snapshot, AnnBuildStart, AnnBuildStep, AnnGraph,
    ExactRecallOutput, ExactSimilarities, MatchFacet, MemoryAnn, PlannedSpaceRecall,
    PreparedVectorLane, ProbeCandidates, ProbeOutcome, QueryDeadline, QueryExecutionError,
    RecallSnapshot, ResidentSpaceRead, ResidentSpaceRecordsError, ResidentSpaceVectors,
    VectorAccessCosts, VectorBudget,
};
use crate::query::{
    AccessStrategy, AdmittedRows, AnnState, AnnTopK, BoundQuery, Estimate, ExactRecallPlan,
    Hydrate, IvfAccess, IvfCosts, IvfReady, Limit, LogicalPlan, OperatorBudget, PhysicalPlan,
    PredicateMatches, QueryBudget, QueryScope, RowPredicateSummary, SpacePlanContext,
    UnaryOperator, VectorAccess, VectorAccessStats, VectorCosts, VectorPath, VectorRegime,
    EXACT_RECALL_BUDGET,
};

/// The shipped neighbour count with the narrowest accepted construction beam, so debug builds
/// insert quickly and a graph over codes keeps every node of a crowded cluster reachable.
fn narrow() -> IndexParams {
    IndexParams {
        ef_construction: 50,
        ..IndexParams::default()
    }
}

/// Builds `ann` over `g`'s `rows` rows until it leaves `Building`, under a budget no test
/// space fills.
fn build(g: &Generation, ann: &MemoryAnn, rows: u64) {
    ann.want(rows);
    assert_eq!(
        ann.begin_build(&VectorBudget::new(u64::MAX)),
        AnnBuildStart::Started
    );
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
    build(&g, &ann, memories.len() as u64);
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
/// ready index is probed, under a deadline that does not bind, so the lane answers in full.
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
            Duration::from_secs(30),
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
    let scope = RowScope::new(NAMESPACE, space());
    let pin = MemoryRead::open(&txn, scope, None).unwrap();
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
    let rows = match access.path() {
        VectorPath::Exact | VectorPath::ExactBounded => VectorRows::Scan,
        VectorPath::Ann { ef } => VectorRows::Ann {
            graph: graph.unwrap(),
            ef,
        },
        VectorPath::Ivf { .. } => panic!("the resident path cannot probe IVF"),
    };
    let run = run_vector_path(
        VectorPathPlan {
            access,
            share_from: None,
            rows,
            query,
            keep: usize::MAX / 2,
        },
        &table,
        || Ok(()),
        |id, row: &MemoryMetadata| {
            let started = Instant::now();
            if !slow.is_zero() {
                std::thread::sleep(slow);
            }
            let row = pin
                .recheck(id, row, false)
                .map_err(ResidentSpaceRecordsError::from)?;
            let scored = if let Some(row) = row.filter(|row| row.embedding_model_fp == MODEL) {
                reader
                    .read(&row, &keys)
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
    let query = axis(1);
    let memories: Vec<_> = (1..=8)
        .map(|slot| Memory::new(slot, axis(slot as usize)))
        .collect();
    let (records, _dir) = Generation::resident(&memories, "cue");
    let identity = records.identity();
    let read = records.try_read(identity).unwrap();
    let vectors = ResidentSpaceVectors::new(identity, SlotStoreBounds::default());
    let ann = vectors.memory_ann();
    ann.want(memories.len() as u64);
    assert_eq!(
        ann.begin_build(&VectorBudget::new(u64::MAX)),
        AnnBuildStart::Started
    );
    loop {
        match with_vector_snapshot(&read, &keys(), |snapshot| ann.build_step(snapshot)).unwrap() {
            AnnBuildStep::Building { .. } => {}
            AnnBuildStep::Ready => break,
            step => panic!("the build ended {step:?}"),
        }
    }
    let costs = VectorAccessCosts::default();
    let inputs = || {
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0)
            .with_memory_access(&vectors, &costs)
    };
    let ann_stats = VectorAccessStats::new(
        ann.pin().state(),
        VectorCosts::new(
            Some(Duration::from_secs(1)),
            Some(Duration::from_millis(1)),
            None,
        ),
        Duration::from_secs(30),
        NonZeroUsize::MIN,
    );
    let (plan, deadline) = plan_vector_recall(&read, &inputs(), Some(ann_stats));
    let path = plan.vector_access().unwrap().path();
    assert!(matches!(path, VectorPath::Ann { .. }));

    ann.invalidate();
    assert!(ann.pin().graph().is_none());
    let snapshot = read.open_recall_snapshot(Arc::new(keys())).unwrap();
    let result = read
        .execute_planned_recall(
            snapshot.records(),
            plan,
            deadline,
            inputs(),
            |_| true,
            |_| Ok(keys()),
            false,
            None,
        )
        .unwrap();
    let lane = result.vector_outcome().unwrap();
    assert_eq!(lane.path(), path);
    assert!(lane.complete());
    assert_eq!(hits(result)[0].0, id(1));
}

fn counted_matches(stats: VectorAccessStats, matches: PredicateMatches) -> VectorAccessStats {
    stats.with_admitted(AdmittedRows::Filtered {
        matches,
        tombstones: false,
    })
}

fn execute_vector_recall(
    read: &ResidentSpaceRead,
    access: VectorAccess,
    inputs: ExactRecallInputs<'_>,
    accepts: impl Fn(&MemoryMetadata) -> bool,
) -> ExactRecallOutput {
    let scope = QueryScope::from_authorized(read.identity());
    let bound = bound_in(scope);
    let plan = ExactRecallPlan::Pipeline(recall_plan(&bound, scope, access));
    read.execute_exact_recall(
        &plan,
        QueryDeadline::new(bound.deadline(), Arc::default()),
        inputs,
        accepts,
        |_| Ok(keys()),
        true,
    )
    .unwrap()
}

fn semantic_facet() -> MatchFacet {
    MatchFacet::Kinds([MemoryKind::Semantic].into_iter().collect())
}

/// Distinct scores on two semantic rows in a space dominated by episodic rows.
fn kind_fixture() -> (Vec<(Memory, MemoryKind)>, [f32; VECTOR_DIM], [MemoryId; 2]) {
    let query = axis(1);
    let admitted = [id(12), id(1)];
    let memories = (1..=32)
        .map(|slot| {
            let (vector, kind) = match slot {
                1 => (toward(1, 2, 0.7), MemoryKind::Semantic),
                12 => (toward(1, 2, 0.9), MemoryKind::Semantic),
                _ => (query, MemoryKind::Episodic),
            };
            (Memory::new(slot, vector), kind)
        })
        .collect();
    (memories, query, admitted)
}

fn is_semantic(row: &MemoryMetadata) -> bool {
    row.kind().is_ok_and(|kind| kind == MemoryKind::Semantic)
}

#[test]
fn an_exact_read_over_counted_matches_visits_only_the_admitted_rows() {
    let (memories, query, admitted) = kind_fixture();
    let (records, _dir, _placement) = resident_with_facets(&memories, "fixture");
    let read = records.try_read(records.identity()).unwrap();
    let facet = semantic_facet();
    let matches = read.planning_counts().predicate_matches(facet);
    let count = admitted.len() as u64;
    let inputs =
        || ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0).with_vector_match_facet(facet);
    let plan = |time_left| {
        VectorAccess::plan(
            memories.len() as u64,
            &counted_matches(
                stats(AnnState::Absent, Some(Duration::from_micros(1)), time_left),
                matches,
            ),
            NonZeroUsize::MIN,
        )
    };
    let access = plan(Duration::from_secs(30));
    assert_eq!(access.path(), VectorPath::Exact);
    assert_eq!(
        access.regime(),
        VectorRegime::OverMatches { matches: count }
    );

    let output = execute_vector_recall(&read, access, inputs(), is_semantic);
    let outcome = output.vector_outcome().unwrap();
    assert_eq!(outcome.rows_visited(), count);
    assert_eq!(outcome.rows_scored(), count);
    assert!(outcome.complete());
    let (_, metrics) = output.into_parts();
    let metrics = metrics.unwrap();
    let lane = metrics.semantic().unwrap();
    assert_eq!(lane.rows_visited(), count);
    assert_eq!(
        lane.candidates()
            .iter()
            .map(|item| item.id)
            .collect::<Vec<_>>(),
        admitted.map(RankedItemId::Memory),
    );

    let bounded = plan(Duration::ZERO);
    assert_eq!(bounded.path(), VectorPath::ExactBounded);
    assert_eq!(
        bounded.regime(),
        VectorRegime::OverMatches { matches: count }
    );
    let output = execute_vector_recall(&read, bounded, inputs(), is_semantic);
    let outcome = output.vector_outcome().unwrap();
    assert_eq!(outcome.rows_visited(), 0);
    assert!(!outcome.complete());
}

fn plan_filtered_vector_recall(
    read: &ResidentSpaceRead,
    inputs: ExactRecallInputs<'_>,
    rows: usize,
    accepts: impl Fn(&MemoryMetadata) -> bool,
) -> ExactRecallOutput {
    let identity = read.identity();
    let vectors = ResidentSpaceVectors::new(identity, SlotStoreBounds::default());
    let costs = VectorAccessCosts::default();
    // One microsecond per row for both the scan and the exact match-read estimate.
    costs.record_exact(Duration::from_micros(rows as u64), rows as u64);
    let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(30), Arc::default());
    let limit = 8;
    let bound = BoundQuery::new(
        QueryScope::from_authorized(identity),
        Some("cue"),
        Some(VECTOR_DIM),
        RowPredicateSummary::Filtered,
        limit,
        deadline.expires_at(),
    )
    .unwrap();
    let semantic = LogicalPlan::AnnTopK(AnnTopK::new(&bound, VECTOR_DIM, limit).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(semantic, limit).unwrap());
    let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let config = PlannerConfig::default();
    read.plan_and_execute_recall(
        deadline,
        inputs.with_memory_access(&vectors, &costs),
        accepts,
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
            std::convert::identity,
        ),
    )
    .unwrap()
}

fn hits(output: ExactRecallOutput) -> Vec<(MemoryId, f64, Option<f32>)> {
    output
        .into_parts()
        .0
        .into_iter()
        .map(|hit| {
            let (row, _, ranking, _) = hit.into_parts();
            (
                row.memory_id(),
                ranking.fused_score,
                ranking.semantic_cosine(),
            )
        })
        .collect()
}

#[test]
fn a_selective_speaker_filter_plans_over_matches_and_returns_the_scan_answer() {
    use super::super::planning::predicate_matches_tests::build_facets;
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_metadata::tables::lexical_postings::{
        ensure_lexical_key, insert_speaker, LexicalCandidateFilter,
    };

    let (memories, query, admitted) = kind_fixture();
    let (records, _dir, placement) = resident_with_facets(&memories, "fixture");
    let identity = records.identity();
    let keys = keys();
    let speaker = SourceIdentity::new("Áda Example".into()).unwrap();
    let another = SourceIdentity::new("Another Speaker".into()).unwrap();
    records
        .try_write(identity)
        .unwrap()
        .resident()
        .commit_usage(placement, std::convert::identity, |txn| {
            let key =
                ensure_lexical_key(&txn, Some(&keys), NAMESPACE.raw(), identity.space()).unwrap();
            for (memory, _) in &memories {
                let id = id(memory.slot);
                let creator = if admitted.contains(&id) {
                    &speaker
                } else {
                    &another
                };
                insert_speaker(
                    &txn,
                    &keys,
                    NAMESPACE.raw(),
                    identity.space(),
                    id,
                    &key.speaker(creator),
                )
                .unwrap();
            }
            txn.commit().unwrap();
            Ok(())
        })
        .unwrap();
    build_facets(&records);

    let read = records.try_read(identity).unwrap();
    let name = "  A\u{301}DA   example ";
    let facet = read.speaker_match_facet(name).unwrap();
    let count = admitted.len() as u64;
    assert_eq!(
        read.predicate_matches(facet.into()),
        PredicateMatches::exactly(count)
    );
    let normalized = brain_core::nodes::source_context::normalize_speaker_name(name);
    let scope = RowScope::new(NAMESPACE, identity.space());
    let eligible = |txn: &redb::ReadTransaction, row: &MemoryMetadata| {
        Ok(
            LexicalCandidateFilter::open(txn, scope, Some(&keys), None, Some(&normalized))
                .unwrap()
                .matches(row.memory_id())
                .unwrap(),
        )
    };
    let inputs = || {
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0)
            .with_eligibility(identity, &eligible)
    };
    let matched = plan_filtered_vector_recall(
        &read,
        inputs().with_vector_match_facet(facet),
        memories.len(),
        |_| true,
    );
    let scan = plan_filtered_vector_recall(&read, inputs(), memories.len(), |_| true);
    let outcome = matched.vector_outcome().unwrap();
    assert_eq!(outcome.regime, VectorRegime::OverMatches { matches: count });
    assert_eq!(outcome.path, VectorPath::Exact);
    assert_eq!(outcome.rows_visited(), count);
    assert_eq!(
        scan.vector_outcome().unwrap().regime,
        VectorRegime::ScanFiltered
    );
    let matched = hits(matched);
    assert!(!matched.is_empty());
    assert_eq!(matched, hits(scan));
}

#[test]
fn a_selective_entity_filter_streams_distinct_members_and_returns_the_scan_answer() {
    use super::super::planning::predicate_matches_tests::build_facets;
    use crate::executor::resident_space_vectors::fixture::entity;
    use brain_metadata::statement::evidence::EntityEvidenceReader;
    use brain_metadata::tables::entity_mention::{
        put_mention_and_citation, EntityMentionRow, MentionAad, MentionCitation,
        MentionCitationRow, MentionIdentity, MentionPayload, MentionSequence,
    };
    use brain_metadata::SubjectDataKeys;

    let (memories, query, expected) = kind_fixture();
    let (records, _dir, placement) = resident_with_facets(&memories, "fixture");
    let identity = records.identity();
    let scope = RowScope::new(NAMESPACE, identity.space());
    let cited_entity = entity(1);
    let unrelated_entity = entity(2);
    let archived = memories[5].0;
    let keys = keys();
    records
        .try_write(identity)
        .unwrap()
        .resident()
        .commit_with_records(placement, std::convert::identity, |_, txn| {
            for (memory, _) in &memories {
                let id = id(memory.slot);
                let matches = expected.contains(&id) || memory.slot == archived.slot;
                let entity = if matches {
                    cited_entity
                } else {
                    unrelated_entity
                };
                for sequence in 0..=u128::from(matches) {
                    let sequence = MentionSequence::from_key_bytes(sequence.to_be_bytes());
                    let mention = || MentionIdentity::new(scope, entity, memory.at, sequence, None);
                    let cited = || MentionCitation::new(id, SessionId(memory.session), memory.at);
                    let aad = MentionAad::stable(scope, entity, None, memory.at, sequence);
                    let name = MentionPayload::named("entity").encode();
                    let row = EntityMentionRow::new(
                        mention(),
                        keys.seal_mention(None, &aad, &name).unwrap(),
                    );
                    let aad = MentionAad::citation(mention(), cited());
                    let attributes = MentionPayload::named("").encode();
                    let citation = MentionCitationRow::new(
                        &row,
                        cited(),
                        keys.seal_mention(None, &aad, &attributes).unwrap(),
                    );
                    put_mention_and_citation(&txn, scope, Some(identity), &row, &citation).unwrap();
                }
            }
            txn.commit().unwrap();
            Ok(())
        })
        .unwrap();
    build_facets(&records);
    soft_forget(&records, placement, id(archived.slot), archived.at + 1);

    let read = records.try_read(identity).unwrap();
    let facet = MatchFacet::Entity(cited_entity);
    let members = expected.len() as u64 + 1;
    assert_eq!(
        read.predicate_matches(facet.into()),
        PredicateMatches::at_most(members)
    );
    let eligible = |txn: &redb::ReadTransaction, row: &MemoryMetadata| {
        Ok(EntityEvidenceReader::open(txn, scope, cited_entity)
            .unwrap()
            .contains(row.memory_id())
            .unwrap())
    };
    let inputs = || {
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0)
            .with_eligibility(identity, &eligible)
    };
    let indexed = plan_filtered_vector_recall(
        &read,
        inputs().with_vector_match_facet(facet),
        memories.len(),
        |_| true,
    );
    let scan = plan_filtered_vector_recall(&read, inputs(), memories.len(), |_| true);
    let indexed_work = indexed.vector_outcome().unwrap();
    let scan_work = scan.vector_outcome().unwrap();
    let indexed = hits(indexed);
    assert_eq!(indexed, hits(scan));
    assert_bounded_prefix(&indexed, &expected);
    assert_eq!(
        indexed_work.regime,
        VectorRegime::OverMatches { matches: members }
    );
    assert_eq!(indexed_work.rows_visited(), members);
    assert_eq!(indexed_work.rows_scored(), expected.len() as u64);
    assert!(indexed_work.complete());
    assert_eq!(scan_work.regime, VectorRegime::ScanFiltered);
    assert_eq!(scan_work.rows_visited(), memories.len() as u64);
    assert!(scan_work.complete());
}

/// The recall's page is its shape's bound: the most relevant of the
/// eligible memories, never one the filter refuses.
fn assert_bounded_prefix(page: &[(MemoryId, f64, Option<f32>)], eligible: &[MemoryId]) {
    assert!(!page.is_empty(), "a relevant memory stands out");
    assert!(page.len() <= eligible.len());
    assert!(page
        .iter()
        .zip(eligible)
        .all(|(hit, memory)| hit.0 == *memory));
}

#[test]
fn a_selective_kind_filter_plans_over_matches_and_returns_the_scan_answer() {
    let (memories, query, admitted) = kind_fixture();
    let (records, _dir, _placement) = resident_with_facets(&memories, "fixture");
    let read = records.try_read(records.identity()).unwrap();
    let inputs = || ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0);
    let matched = plan_filtered_vector_recall(
        &read,
        inputs().with_vector_match_facet(semantic_facet()),
        memories.len(),
        is_semantic,
    );
    let scan = plan_filtered_vector_recall(&read, inputs(), memories.len(), is_semantic);
    let outcome = matched.vector_outcome().unwrap();
    let count = admitted.len() as u64;
    assert_eq!(outcome.regime, VectorRegime::OverMatches { matches: count });
    assert_eq!(outcome.rows_visited(), count);
    assert!(outcome.complete());
    let scanned = scan.vector_outcome().unwrap();
    assert_eq!(scanned.regime, VectorRegime::ScanFiltered);
    assert_eq!(scanned.rows_visited(), memories.len() as u64);
    assert!(scanned.complete());
    let matched = hits(matched);
    assert_bounded_prefix(&matched, &admitted);
    assert_eq!(matched, hits(scan));
}

#[test]
fn a_filtered_recall_without_a_count_still_scans() {
    let (memories, query, admitted) = kind_fixture();
    let (records, _dir, _placement) = resident_with_facets(&memories, "fixture");
    let read = records.try_read(records.identity()).unwrap();
    let output = plan_filtered_vector_recall(
        &read,
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0),
        memories.len(),
        is_semantic,
    );
    let outcome = output.vector_outcome().unwrap();
    assert_eq!(outcome.regime, VectorRegime::ScanFiltered);
    assert_eq!(outcome.rows_visited(), memories.len() as u64);
    assert_eq!(outcome.rows_scored(), admitted.len() as u64);
    assert!(outcome.complete());
}

#[test]
fn a_forgotten_facet_returns_the_restorable_memory_over_matches() {
    let (memories, query, _) = kind_fixture();
    let (records, _dir, placement) = resident_with_facets(&memories, "fixture");
    let forgotten = id(memories[0].0.slot);
    let at = memories[0].0.at + 1;
    soft_forget(&records, placement, forgotten, at);
    let read = records.try_read(records.identity()).unwrap();
    let now = at + 1;
    let eligible = |_: &redb::ReadTransaction, row: &MemoryMetadata| {
        Ok(!row.is_active()
            && !row.is_hard_forgotten()
            && row
                .tombstoned_at_unix_nanos
                .is_some_and(|then| now < restore_deadline(then, ForgetGrace::DEFAULT.as_nanos())))
    };
    let inputs = ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0)
        .read_at(now)
        .with_eligibility(read.identity(), &eligible)
        .with_restorable_tombstones()
        .with_vector_match_facet(MatchFacet::Forgotten);
    let output = plan_filtered_vector_recall(&read, inputs, memories.len(), |_| true);
    let outcome = output.vector_outcome().unwrap();
    assert_eq!(outcome.regime, VectorRegime::OverMatches { matches: 1 });
    assert_eq!(outcome.rows_visited(), 1);
    assert!(outcome.complete());
    assert_eq!(
        hits(output).iter().map(|hit| hit.0).collect::<Vec<_>>(),
        [forgotten]
    );
}

#[test]
fn an_over_matches_plan_scans_when_its_facet_becomes_unindexed() {
    let (memories, query, admitted) = kind_fixture();
    let (records, _dir, placement) = resident_with_facets(&memories, "fixture");
    let identity = records.identity();
    let facet = semantic_facet();
    let read = records.try_read(identity).unwrap();
    let count = read.planning_counts().predicate_matches(facet);
    let access = VectorAccess::plan(
        memories.len() as u64,
        &counted_matches(
            stats(
                AnnState::Absent,
                Some(Duration::from_micros(1)),
                Duration::from_secs(30),
            ),
            count,
        ),
        NonZeroUsize::MIN,
    );
    assert_eq!(
        access.regime(),
        VectorRegime::OverMatches {
            matches: admitted.len() as u64
        }
    );

    let writer = records.try_write(identity).unwrap();
    writer
        .resident()
        .commit_usage(placement, std::convert::identity, |txn| {
            purge_space_stats(&txn, RowScope::new(NAMESPACE, identity.space())).unwrap();
            txn.commit().unwrap();
            Ok(())
        })
        .unwrap();
    drop(writer);

    let inputs =
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0).with_vector_match_facet(facet);
    let output = execute_vector_recall(&read, access, inputs, is_semantic);
    let outcome = output.vector_outcome().unwrap();
    assert_eq!(outcome.regime, VectorRegime::ScanFiltered);
    assert_eq!(outcome.rows_visited(), memories.len() as u64);
    assert!(outcome.complete());
    assert_bounded_prefix(&hits(output), &admitted);
}

#[test]
fn an_over_matches_plan_without_its_match_set_is_refused() {
    let access = VectorAccess::plan(
        2,
        &counted_matches(
            stats(
                AnnState::Absent,
                Some(Duration::from_micros(1)),
                Duration::from_secs(30),
            ),
            PredicateMatches::exactly(1),
        ),
        NonZeroUsize::MIN,
    );
    assert_eq!(access.regime(), VectorRegime::OverMatches { matches: 1 });
    let (bound, scope) = bound_query();
    let plan = recall_plan(&bound, scope, access);
    let query = axis(1);
    let inputs = ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0);
    let budget = QueryBudget::new(OperatorBudget::new(1000, 1000, 1000, 1000));
    assert!(matches!(
        RecallPipeline::validate(&plan, &inputs, budget, (None, None)),
        Err(QueryExecutionError::InvalidRecallPlan)
    ));
}

#[test]
fn a_deepened_beam_probes_with_the_widened_ef() {
    // A half-selective predicate doubles the beam, with enough nodes to run it in full.
    let beam = NonZeroUsize::new(8).unwrap();
    let rows = 4 * beam.get() as u64;
    let query = axis(1);
    let memories: Vec<_> = (1..=rows)
        .map(|slot| Memory::new(slot, toward(1, 2, slot as f32 / (rows + 1) as f32)))
        .collect();
    let (records, _dir) = Generation::resident(&memories, "fixture");
    let identity = records.identity();
    let read = records.try_read(identity).unwrap();
    let vectors = ResidentSpaceVectors::new(identity, SlotStoreBounds::default());
    let ann = vectors.memory_ann();
    ann.want(memories.len() as u64);
    assert_eq!(
        ann.begin_build(&VectorBudget::new(u64::MAX)),
        AnnBuildStart::Started
    );
    loop {
        match with_vector_snapshot(&read, &keys(), |snapshot| ann.build_step(snapshot)).unwrap() {
            AnnBuildStep::Building { .. } => {}
            AnnBuildStep::Ready => break,
            step => panic!("the build ended {step:?}"),
        }
    }
    let stats = VectorAccessStats::new(
        ann.pin().state(),
        VectorCosts::new(
            Some(Duration::from_millis(1)),
            Some(Duration::from_micros(1)),
            None,
        ),
        Duration::from_secs(30),
        beam,
    );
    let unfiltered = VectorAccess::plan(rows, &stats, beam);
    assert_eq!(unfiltered.path(), VectorPath::Ann { ef: beam });
    let filtered = VectorAccess::plan(
        rows,
        &counted_matches(stats, PredicateMatches::exactly(rows / 2)),
        beam,
    );
    let VectorPath::Ann { ef } = filtered.path() else {
        panic!("the counted plan must probe");
    };
    assert_eq!(
        filtered.regime(),
        VectorRegime::Deepened { extra_round: false }
    );
    assert_eq!(ef.get(), 2 * beam.get());

    let costs = VectorAccessCosts::default();
    let inputs = || {
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0)
            .with_memory_access(&vectors, &costs)
    };
    let base = execute_vector_recall(&read, unfiltered, inputs(), |_| true);
    let admitted: Vec<_> = (2..=rows).step_by(2).map(id).collect();
    let output = execute_vector_recall(&read, filtered, inputs(), |row| {
        admitted.binary_search(&row.memory_id()).is_ok()
    });
    let outcome = output.vector_outcome().unwrap();
    assert!(outcome.complete());
    let pin = ann.pin();
    let depth = |ef| pin.graph().unwrap().probe(&query, ef).len() as u64;
    // Every candidate the probe returns for the widened beam is visited.
    assert_eq!(outcome.rows_visited(), depth(ef));
    assert_eq!(base.vector_outcome().unwrap().rows_visited(), depth(beam));
    assert!(outcome.rows_visited() > base.vector_outcome().unwrap().rows_visited());
    let expected: Vec<_> = pin
        .graph()
        .unwrap()
        .probe(&query, ef)
        .into_iter()
        .filter(|id| admitted.binary_search(id).is_ok())
        .map(RankedItemId::Memory)
        .collect();
    assert!(!expected.is_empty());
    assert!(expected.len() < ef.get());
    assert_eq!(outcome.rows_scored(), expected.len() as u64);
    let (_, metrics) = output.into_parts();
    let metrics = metrics.unwrap();
    let candidates = metrics.semantic().unwrap().candidates();
    assert_eq!(candidates.len(), expected.len());
    assert!(candidates.iter().all(|item| expected.contains(&item.id)));
}

#[test]
fn an_ivf_plan_without_a_prepared_lane_is_refused() {
    // One code per list, cheaper to scan than an exact row, with half the rows admitted.
    let lists = NonZeroU64::new(4).unwrap();
    let matches = PredicateMatches::exactly(lists.get() / 2);
    let ready = IvfReady::new(
        lists,
        lists.get(),
        0,
        0,
        0,
        0,
        0,
        NonZeroU64::MIN,
        0,
        Some(0),
        None,
    )
    .unwrap();
    let code = Duration::from_nanos(1);
    let costs = VectorCosts::new(Some(code * 2), None, Some(Duration::ZERO)).with_ivf(
        IvfCosts::new(None, None, None, None, Some(code), None, None),
    );
    let stats = VectorAccessStats::new(
        AnnState::Absent,
        costs,
        Duration::from_secs(30),
        NonZeroUsize::MIN,
    );
    let query = axis(1);
    let memories: Vec<_> = (1..=lists.get())
        .map(|slot| Memory::new(slot, query))
        .collect();
    let (records, _dir) = Generation::resident(&memories, "cue");
    let read = records.try_read(records.identity()).unwrap();
    let snapshot = read.open_recall_snapshot(Arc::new(keys())).unwrap();
    let inputs = || ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0);
    for (stats, regime) in [
        (
            stats.with_ivf(IvfAccess::Ready(ready)),
            VectorRegime::Unfiltered,
        ),
        (
            counted_matches(stats, matches).with_ivf(IvfAccess::Ready(ready)),
            VectorRegime::Deepened { extra_round: false },
        ),
        (
            counted_matches(stats, matches)
                .with_ivf(IvfAccess::Ready(ready.with_current_list_map())),
            VectorRegime::MatchAware {
                matches: lists.get() / 2,
            },
        ),
    ] {
        let (plan, deadline) = plan_vector_recall(&read, &inputs(), Some(stats));
        let access = plan.vector_access().unwrap();
        assert_eq!(access.regime(), regime);
        assert!(matches!(access.path(), VectorPath::Ivf { .. }));
        assert!(matches!(
            read.execute_planned_recall(
                snapshot.records(),
                plan,
                deadline,
                inputs(),
                |_| true,
                |_| Ok(keys()),
                false,
                None,
            ),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));
    }
}

fn plan_vector_recall(
    read: &ResidentSpaceRead,
    inputs: &ExactRecallInputs<'_>,
    vector_stats: Option<VectorAccessStats>,
) -> (PlannedSpaceRecall, QueryDeadline) {
    let bound = bound_in(QueryScope::from_authorized(read.identity()));
    let deadline = QueryDeadline::new(bound.deadline(), Arc::default());
    let limit = bound.limit().get();
    let semantic = LogicalPlan::AnnTopK(AnnTopK::new(&bound, VECTOR_DIM, limit).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(semantic, limit).unwrap());
    let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let config = PlannerConfig::default();
    let plan = read
        .plan_recall(
            &deadline,
            inputs,
            (
                |stats| {
                    let stats =
                        vector_stats.map_or(stats, |vector| stats.with_vector_access(vector));
                    let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
                    Ok(
                        PhysicalPlan::lower_exact_recall_planned(&bound, &logical, None, &context)
                            .unwrap(),
                    )
                },
                std::convert::identity::<QueryExecutionError>,
            ),
        )
        .unwrap();
    (plan, deadline)
}

fn ready_ivf_stats() -> VectorAccessStats {
    // The indexed path reads one list of one code, cheaper than either row of an exact scan.
    let lists = NonZeroU64::MIN;
    let ready = IvfReady::new(lists, lists.get(), 0, 0, 0, 0, 0, lists, 0, Some(0), None).unwrap();
    let costs = VectorCosts::new(Some(Duration::from_millis(1)), None, Some(Duration::ZERO))
        .with_ivf(IvfCosts::new(
            None,
            None,
            None,
            None,
            Some(Duration::from_nanos(1)),
            None,
            None,
        ));
    VectorAccessStats::new(
        AnnState::Absent,
        costs,
        Duration::from_secs(30),
        NonZeroUsize::MIN,
    )
    .with_ivf(IvfAccess::Ready(ready))
}

#[test]
fn executing_a_plan_uses_the_share_start_from_planning() {
    let query = axis(1);
    let (records, _dir) = Generation::resident(&[Memory::new(1, query)], "cue");
    let read = records.try_read(records.identity()).unwrap();
    let vectors = ResidentSpaceVectors::new(read.identity(), SlotStoreBounds::default());
    let costs = VectorAccessCosts::default();
    let inputs = || {
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0)
            .with_memory_access(&vectors, &costs)
    };
    // A measured rest of zero reserves the supplied time left for the vector lane.
    let share = Duration::from_millis(100);
    let stats = VectorAccessStats::new(
        AnnState::Absent,
        VectorCosts::new(Some(Duration::from_micros(1)), None, Some(Duration::ZERO)),
        share,
        NonZeroUsize::MIN,
    );
    let (plan, deadline) = plan_vector_recall(&read, &inputs(), Some(stats));
    let start = plan.vector_share_start().unwrap();
    let access = plan.vector_access().unwrap();
    assert_eq!(access.path(), VectorPath::Exact);
    assert_eq!(access.share(), Some(share));
    let snapshot = read.open_recall_snapshot(Arc::new(keys())).unwrap();

    std::thread::sleep(share.saturating_sub(start.elapsed()));
    let output = read
        .execute_planned_recall(
            snapshot.records(),
            plan,
            deadline,
            inputs(),
            |_| true,
            |_| Ok(keys()),
            false,
            None,
        )
        .unwrap();
    let lane = output.vector_outcome().unwrap();
    assert_eq!(lane.rows_visited(), 0);
    assert!(!lane.complete());
}

#[test]
fn a_prepared_ivf_lane_is_admitted_and_scored_on_the_snapshot() {
    let query = axis(1);
    let memories = [
        (Memory::new(1, toward(1, 2, 0.7)), MemoryKind::Episodic),
        (Memory::new(2, query), MemoryKind::Episodic),
    ];
    let (records, _dir, placement) = resident_with_facets(&memories, "cue");
    soft_forget(&records, placement, id(2), memories[1].0.at + 1);
    let read = records.try_read(records.identity()).unwrap();
    let inputs = || ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0);
    let snapshot = read.open_recall_snapshot(Arc::new(keys())).unwrap();
    let (exact, deadline) = plan_vector_recall(&read, &inputs(), None);
    assert_eq!(exact.vector_access().unwrap().path(), VectorPath::Exact);
    let expected = hits(
        read.execute_planned_recall(
            snapshot.records(),
            exact,
            deadline,
            inputs(),
            |_| true,
            |_| Ok(keys()),
            false,
            None,
        )
        .unwrap(),
    );
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].0, id(1));

    // Both probe results propose a snapshot miss, a forgotten row, and a live row.
    let candidates = vec![(id(3), 0.0), (id(2), 0.1), (id(1), 0.2)];
    for candidates in [
        ProbeCandidates::Exact(candidates.clone()),
        ProbeCandidates::EstimatedNeedsSnapshotCheck(candidates),
    ] {
        let (plan, deadline) = plan_vector_recall(&read, &inputs(), Some(ready_ivf_stats()));
        let path = plan.vector_access().unwrap().path();
        let VectorPath::Ivf { lists } = path else {
            panic!("expected an IVF plan, got {path:?}");
        };
        let prepared = PreparedVectorLane {
            lists,
            candidates,
            similarities: ExactSimilarities::default(),
            outcome: ProbeOutcome::default(),
        };
        let output = read
            .execute_planned_recall(
                snapshot.records(),
                plan,
                deadline,
                inputs(),
                |_| true,
                |_| Ok(keys()),
                false,
                Some(prepared),
            )
            .unwrap();
        let outcome = output.vector_outcome().unwrap();
        assert_eq!(outcome.path(), path);
        assert_eq!(outcome.rows_visited(), 2);
        assert_eq!(outcome.rows_scored(), 1);
        assert!(!outcome.complete());
        assert_eq!(hits(output), expected);
    }
}

#[test]
fn a_prepared_lane_for_another_path_is_refused() {
    let query = axis(1);
    let (records, _dir) =
        Generation::resident(&[Memory::new(1, query), Memory::new(2, query)], "cue");
    let read = records.try_read(records.identity()).unwrap();
    let snapshot = read.open_recall_snapshot(Arc::new(keys())).unwrap();
    let inputs = || ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0);
    let (ivf, deadline) = plan_vector_recall(&read, &inputs(), Some(ready_ivf_stats()));
    let VectorPath::Ivf { lists } = ivf.vector_access().unwrap().path() else {
        panic!("expected an IVF plan");
    };
    let prepared = |lists| PreparedVectorLane {
        lists,
        candidates: ProbeCandidates::Exact(Vec::new()),
        similarities: ExactSimilarities::default(),
        outcome: ProbeOutcome::default(),
    };
    let wrong_depth = NonZeroUsize::new(lists.get() + 1).unwrap();
    let (exact, _) = plan_vector_recall(&read, &inputs(), None);
    for (plan, lane) in [(exact, prepared(lists)), (ivf, prepared(wrong_depth))] {
        assert!(matches!(
            read.execute_planned_recall(
                snapshot.records(),
                plan,
                deadline.clone(),
                inputs(),
                |_| true,
                |_| Ok(keys()),
                false,
                Some(lane),
            ),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));
    }
}

#[test]
fn a_recall_snapshot_moves_between_blocking_steps() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}
    assert_send_sync::<RecallSnapshot<brain_metadata::GenerationReadKeys>>();
    assert_send::<PlannedSpaceRecall>();
    assert_send::<PreparedVectorLane>();

    let memory = Memory::new(1, axis(1));
    let (records, _dir, placement) = resident_with_facets(&[(memory, MemoryKind::Episodic)], "cue");
    let read = records.try_read(records.identity()).unwrap();
    let snapshot = std::thread::spawn(move || read.open_recall_snapshot(Arc::new(keys())).unwrap())
        .join()
        .unwrap();
    soft_forget(&records, placement, id(1), memory.at + 1);
    let is_active = |snapshot: &RecallSnapshot<_>| {
        snapshot
            .records()
            .phase()
            .transaction()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(id(1).to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
            .is_active()
    };
    let read = records.try_read(records.identity()).unwrap();
    assert!(!is_active(
        &read.open_recall_snapshot(Arc::new(keys())).unwrap()
    ));
    assert!(std::thread::spawn(move || is_active(&snapshot))
        .join()
        .unwrap());

    let (other, _other_dir) = Generation::resident(&[], "cue");
    let other_read = other.try_read(other.identity()).unwrap();
    let other_snapshot = other_read.open_recall_snapshot(Arc::new(keys())).unwrap();
    let query = axis(1);
    let inputs = ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0);
    let (plan, deadline) = plan_vector_recall(&read, &inputs, None);
    assert!(matches!(
        read.execute_planned_recall(
            other_snapshot.records(),
            plan,
            deadline,
            inputs,
            |_| true,
            |_| Ok(keys()),
            false,
            None,
        ),
        Err(QueryExecutionError::Records(
            ResidentSpaceRecordsError::RecallSnapshotMismatch
        ))
    ));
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
    // The recall measured one rest: one more sample makes the small space's rest known.
    assert_eq!(small.recall_costs().rest().0, None);
    small.recall_costs().record_rest(Duration::from_millis(1));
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
    let function = |name| {
        source
            .split_once(name)
            .unwrap()
            .1
            .split_once("\n    }\n")
            .unwrap()
            .0
    };
    let composition = function("pub fn plan_and_execute_recall");
    let snapshot = composition
        .find("pin_snapshot(")
        .expect("the recall opens a snapshot");
    assert!(composition.find("plan_recall(").unwrap() < snapshot);
    assert!(snapshot < composition.find("execute_planned_recall(").unwrap());

    let planning = function("pub fn plan_recall");
    for step in ["planning_stats(", "plan(stats"] {
        assert!(planning.contains(step), "recall planning omits {step}");
    }
    for forbidden in [
        "pin_snapshot(",
        "open_recall_snapshot(",
        "with_snapshot(",
        "recall_stats(",
        "cue_document_frequency(",
    ] {
        assert!(
            !planning.contains(forbidden),
            "recall planning calls {forbidden}"
        );
    }
    for forbidden in ["recall_stats(", "cue_document_frequency("] {
        assert!(
            !composition.contains(forbidden),
            "recall composition calls {forbidden}"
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
fn pending_and_committed_versions_use_the_same_snapshot() {
    use crate::executor::resident_space_vectors::fixture::AT;

    let g = Generation::new(1);
    g.add(&[Memory::new(1, random(1))]);
    let scope = RowScope::new(NAMESPACE, space());
    let txn = g.db.read_txn().unwrap();
    let pin = MemoryRead::open(&txn, scope, None).unwrap();
    let mut pending = pin.source(id(1), false).unwrap().unwrap();
    assert!(!pin.pending(&pending).unwrap());
    pending.memory_id_bytes = id(2).to_be_bytes();
    assert!(pin.pending(&pending).unwrap());
    assert!(pin.source(id(2), false).unwrap().is_none());

    g.add(&[Memory::new(2, random(2))]);
    g.forget(1);
    assert!(pin.pending(&pending).unwrap());
    assert!(pin.source(id(1), false).unwrap().is_some());
    assert!(pin.source(id(2), false).unwrap().is_none());

    let after = g.db.read_txn().unwrap();
    let current = MemoryRead::open(&after, scope, None).unwrap();
    assert!(!current.pending(&pending).unwrap());
    assert!(current.source(id(1), false).unwrap().is_none());
    assert!(current.source(id(2), false).unwrap().is_some());

    pending.memory_id_bytes = id(3).to_be_bytes();
    let historical = MemoryRead::open(&after, scope, Some(AT - 1)).unwrap();
    assert!(!historical.pending(&pending).unwrap());
    assert!(historical.source(id(2), false).unwrap().is_none());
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

/// A budget that holds every row's eight-bit code but not half of its `f32` vectors: the index is built, the plan probes it, and the lane's ranking over the probe's
/// candidates, each re-scored exactly, is the exact scan's. The space holds more rows than
/// the widest probe window, so a probe never visits them all.
#[test]
fn an_index_that_fits_the_budget_only_as_codes_serves_ann_recall_with_the_exact_ranking() {
    let rows = narrow().ef_search_max as u64 + 100;
    let memories: Vec<_> = (1..=rows)
        .map(|slot| Memory::new(slot, random(slot)))
        .collect();
    let g = Generation::new(1);
    g.add(&memories);
    let ann = MemoryAnn::new(g.identity, narrow()).unwrap();
    let budget = VectorBudget::new(rows * ann_bytes_per_node(narrow()));
    assert!(budget.capacity() < rows * (VECTOR_DIM * std::mem::size_of::<f32>()) as u64 / 2);
    ann.want(rows);
    assert_eq!(ann.begin_build(&budget), AnnBuildStart::Started);
    while let AnnBuildStep::Building { .. } = g.snapshot(|s| ann.build_step(s)).unwrap() {}
    assert_eq!(ann.pin().state().live_nodes(), rows);

    let limit = NonZeroUsize::new(10).unwrap();
    let pin = ann.pin();
    for seed in [3, 29, 101, 977] {
        let query = toward(1, 2, 0.5);
        let query = if seed == 3 {
            query
        } else {
            random(seed + rows)
        };
        let probe = ann_plan(rows, &ann, limit);
        let (approximate, _) = carry_out(
            &g,
            probe,
            pin.graph().map(Arc::as_ref),
            &query,
            Duration::ZERO,
        );
        let (exact, _) = carry_out(&g, VectorAccess::unplanned(), None, &query, Duration::ZERO);
        assert_eq!(approximate.outcome.path(), probe.path());
        assert!(approximate.outcome.rows_visited() < rows);
        let top = |run: &VectorPathRun| {
            let mut ranked = run.candidates.clone();
            ranked.sort_unstable_by(super::lane_order);
            ranked.truncate(limit.get());
            ranked
                .into_iter()
                .map(|item| (item.id, item.score))
                .collect::<Vec<_>>()
        };
        assert_eq!(top(&approximate), top(&exact), "seed {seed}");
    }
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
    (bound_in(scope), scope)
}

fn bound_in(scope: QueryScope) -> BoundQuery {
    BoundQuery::new(
        scope,
        Some("cue"),
        Some(VECTOR_DIM),
        RowPredicateSummary::Unfiltered,
        8,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap()
}

/// A hydrated semantic recall whose vector lane carries `access`.
fn recall_plan(bound: &BoundQuery, scope: QueryScope, access: VectorAccess) -> PhysicalPlan {
    let budget = OperatorBudget::new(100, 100, 100, 100);
    let leaf = PhysicalPlan::leaf(
        bound,
        scope,
        AccessStrategy::Vector(access),
        budget,
        Estimate::Unknown,
    )
    .unwrap();
    let ranked = PhysicalPlan::unary(
        leaf,
        UnaryOperator::SingleLaneRrf {
            rrf_k: NonZeroU32::MIN,
        },
        budget,
        Estimate::Unknown,
    )
    .unwrap();
    let limited = PhysicalPlan::unary(
        ranked,
        UnaryOperator::Limit(NonZeroUsize::new(8).unwrap()),
        budget,
        Estimate::Unknown,
    )
    .unwrap();
    PhysicalPlan::unary(
        limited,
        UnaryOperator::Hydrate {
            include_edges: false,
        },
        budget,
        Estimate::Unknown,
    )
    .unwrap()
}

/// Before the shard has timed a probe, the plan prices each row the probe re-scores at the
/// shard's measured cost of a row read by id: the decode of the row's own frame plus a scanned
/// row's other work. The scan's row cost shares each frame's decode among the frame's rows, so
/// pricing a re-read at it underestimates a probe by about the rows per frame. Vectors sealed
/// eight to a frame, as small committed batches seal them, make that gap visible: the exact
/// scan measures a row read by id above a scanned row, and the first probe is priced at the
/// former for each row it is expected to re-score.
#[test]
fn the_first_probe_is_priced_at_the_measured_row_read_by_id_for_each_row_it_rescores() {
    let rows = 1_024_u64;
    let memories: Vec<_> = (1..=rows)
        .map(|slot| Memory::new(slot, random(slot)))
        .collect();
    let (records, _dir) = Generation::resident_in_frames(&memories, "cue", 8);
    let identity = records.identity();
    let read = records.try_read(identity).unwrap();
    let vectors = ResidentSpaceVectors::new(identity, SlotStoreBounds::default());
    let costs = VectorAccessCosts::default();
    let query = random(rows + 1);
    let inputs = || {
        ExactRecallInputs::new("cue", Some((MODEL, &query)), 0.0)
            .with_memory_access(&vectors, &costs)
    };
    let execute = |plan: PlannedSpaceRecall, deadline: QueryDeadline| {
        let snapshot = read.open_recall_snapshot(Arc::new(keys())).unwrap();
        read.execute_planned_recall(
            snapshot.records(),
            plan,
            deadline,
            inputs(),
            |_| true,
            |_| Ok(keys()),
            false,
            None,
        )
        .unwrap()
        .vector_outcome()
        .unwrap()
    };

    let (plan, deadline) = plan_vector_recall(&read, &inputs(), None);
    assert_eq!(plan.vector_access().unwrap().path(), VectorPath::Exact);
    assert!(execute(plan, deadline).complete());
    let measured = costs
        .access_stats(&vectors, AnnState::Absent, Duration::from_secs(30), None)
        .costs();
    let (exact_row, random_row) = (
        measured.exact_row().unwrap(),
        measured.random_row().unwrap(),
    );
    assert!(
        random_row > exact_row,
        "{random_row:?} against {exact_row:?}"
    );

    let ann = vectors.memory_ann();
    ann.want(rows);
    assert_eq!(
        ann.begin_build(&VectorBudget::new(u64::MAX)),
        AnnBuildStart::Started
    );
    loop {
        match with_vector_snapshot(&read, &keys(), |snapshot| ann.build_step(snapshot)).unwrap() {
            AnnBuildStep::Building { .. } => {}
            AnnBuildStep::Ready => break,
            step => panic!("the build ended {step:?}"),
        }
    }
    let (plan, deadline) = plan_vector_recall(&read, &inputs(), None);
    let access = plan.vector_access().unwrap();
    assert!(
        matches!(access.path(), VectorPath::Ann { .. }),
        "{access:?}"
    );
    let VectorPath::Ann { ef } = access.path() else {
        unreachable!("the path is an index probe");
    };
    let rescored = access.rescore_rows().unwrap();
    assert_eq!(rescored, ef.get() as u64);
    assert_eq!(
        access.estimate(),
        Some(random_row * u32::try_from(rescored).unwrap()),
        "{access:?}"
    );
    assert!(execute(plan, deadline).complete());
}

/// While another reader holds the generation's segment handles, a lane with a share waits for
/// them only until its share ends: it reads no row, answers partially, and the recall answers
/// within its deadline instead of waiting for the holder.
#[test]
fn a_lane_waits_for_held_segment_handles_only_until_its_share_ends() {
    let rows = 100;
    let cue = "fixture";
    let query = axis(1);
    let memories: Vec<_> = (1..=rows).map(|slot| Memory::new(slot, query)).collect();
    let (records, _dir) = Generation::resident(&memories, cue);
    let identity = records.identity();
    let read = records.try_read(identity).unwrap();
    let vectors = ResidentSpaceVectors::new(identity, SlotStoreBounds::default());
    let costs = VectorAccessCosts::default();
    // A scan far longer than the request, and a measured rest of execution that leaves the
    // lane about a tenth of the deadline.
    costs.record_exact(Duration::from_secs(3600), 1);
    for _ in 0..2 {
        vectors
            .recall_costs()
            .record_rest(Duration::from_millis(900));
    }

    let (held, holding) = std::sync::mpsc::channel();
    let (release, released) = std::sync::mpsc::channel::<()>();
    let lane = std::thread::scope(|scope| {
        let holder = &read;
        scope.spawn(move || {
            holder
                .with_scoped_snapshot(
                    |error| error,
                    |txn, _| {
                        let (held_for, _) = holder.with_frame_reader(txn, 0, |_| {
                            held.send(()).unwrap();
                            let _ = released.recv_timeout(Duration::from_secs(5));
                            Ok::<(), ResidentSpaceRecordsError>(())
                        });
                        held_for
                    },
                )
                .unwrap();
        });
        holding.recv().unwrap();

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
                        let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
                        Ok(PhysicalPlan::lower_exact_recall_planned(
                            &bound, &logical, None, &context,
                        )
                        .unwrap())
                    },
                    |error| error,
                ),
            )
            .unwrap();
        release.send(()).unwrap();
        answer
            .vector_outcome()
            .expect("the recall ran its semantic lane")
    });
    assert_eq!(lane.path(), VectorPath::ExactBounded);
    assert!(!lane.complete());
    assert_eq!(lane.rows_visited(), 0);
    assert_eq!(lane.rows_scored(), 0);
}
