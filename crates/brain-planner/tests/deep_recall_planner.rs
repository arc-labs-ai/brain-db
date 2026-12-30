//! The recall pipeline's internal stages, each driven with deterministic stub inputs and
//! asserted on exact order and exact set membership.
//!
//! Guarantees this file proves:
//!
//! - **fusion** — reciprocal rank fusion orders by fused score, breaks every tie by the
//!   semantic cosine and then the ascending id, and returns the same order whatever order
//!   its lanes or their items arrive in; a lane that returns nothing leaves the others'
//!   order untouched.
//! - **result_bounds** — a page of one, a page exactly the space's size and a page larger
//!   than the space are each bounded by `min(page, rows)`; each lane is sized to the page
//!   times the fusion window, never past the candidate pool cap; a page past the cap or a
//!   page of zero is refused.
//! - **lanes** — a query whose every lane is empty plans no access at all; one empty lane
//!   leaves a single-lane rank over the other; the statement lane joins fusion sized by the
//!   committed claims.
//! - **committed_statistics** — a generation with no committed rows plans as empty, and
//!   the vector lane plans over the committed vector rows only.
//! - **deadline_shares** — the vector lane's share is what the rest of the recall's measured
//!   execution leaves of the time left, split equally while neither is measured; a scan that
//!   cannot finish in its share is planned partial (`exact-bounded`), never refused.
//! - **vector_path_choice** — the lane takes the cheaper path by estimate, at both sides of
//!   every threshold: probe vs scan, one beam vs the space, an index wanted vs not; an index
//!   is wanted only when a probe is cheaper and its saving is material: the scan does not fit
//!   its share, or the saving exceeds the rest of the recall's spread from recall to recall
//!   (any saving while that spread is unmeasured).
//! - **frame_cache_budget** — a recall's frame reader never retains more decoded plaintext
//!   than its budget, evicts the frames decoded longest ago first, and returns the right
//!   vector on every read.
//! - **supersession** — with a superseded claim and its correction both present, the cell
//!   answers the correction; the superseded memory is never its evidence, and passages keep
//!   both memories in fused order.

mod support {
    use std::num::NonZeroUsize;
    use std::time::{Duration, Instant};

    use brain_core::SpaceId;
    use brain_planner::config::PlannerConfig;
    use brain_planner::query::{
        AccessStrategy, AnnTopK, BoundQuery, Estimate, ExactRecallPlan, Fuse, Hydrate,
        LexicalState, LexicalTopK, Limit, LogicalPlan, PhysicalPlan, PlannedRecall, QueryScope,
        RowPredicateSummary, SpaceCounts, SpacePlanContext, SpaceStats, UnaryOperator,
        VectorAccessStats, VectorResidency, EXACT_RECALL_BUDGET,
    };
    use brain_storage::wal::Lsn;
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use uuid::Uuid;

    pub const DIMENSION: usize = 8;

    pub fn scope() -> QueryScope {
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId(Uuid::from_u128(2)),
            Uuid::from_u128(3),
        )
        .unwrap();
        QueryScope::from_authorized(identity)
    }

    /// A bound recall over [`scope`] with a cue, a vector of [`DIMENSION`] and `limit`.
    pub fn bound(limit: usize) -> BoundQuery {
        bound_with(Some("cue"), Some(DIMENSION), limit)
    }

    pub fn bound_with(cue: Option<&str>, dimension: Option<usize>, limit: usize) -> BoundQuery {
        BoundQuery::new(
            scope(),
            cue,
            dimension,
            RowPredicateSummary::Unfiltered,
            limit,
            Instant::now() + Duration::from_secs(60),
        )
        .unwrap()
    }

    pub fn vector_lane(bound: &BoundQuery) -> LogicalPlan {
        LogicalPlan::AnnTopK(AnnTopK::new(bound, DIMENSION, 12).unwrap())
    }

    pub fn lexical_lane(bound: &BoundQuery) -> LogicalPlan {
        LogicalPlan::LexicalTopK(LexicalTopK::new(bound, 12).unwrap())
    }

    /// `Hydrate(Limit(Fuse(lanes), limit))`, or the lone lane without a Fuse.
    pub fn ranked(lanes: Vec<LogicalPlan>, limit: usize) -> LogicalPlan {
        let input = if lanes.len() == 1 {
            lanes.into_iter().next().unwrap()
        } else {
            LogicalPlan::Fuse(Fuse::new(lanes).unwrap())
        };
        let limited = LogicalPlan::Limit(Limit::new(input, limit).unwrap());
        LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap())
    }

    /// Statistics of a generation holding `rows` committed memories (each with a vector)
    /// and `claims` committed claims.
    pub fn observed(
        rows: u64,
        claims: u64,
        lexical: LexicalState,
        access: Option<VectorAccessStats>,
    ) -> SpaceStats {
        let counts = SpaceCounts::new(rows, rows, 0, claims).unwrap();
        let stats =
            SpaceStats::observed(counts, lexical, VectorResidency::OnDisk, Lsn(rows + 1), 0)
                .unwrap();
        match access {
            Some(access) => stats.with_vector_access(access),
            None => stats,
        }
    }

    pub fn lower(bound: &BoundQuery, logical: &LogicalPlan, stats: SpaceStats) -> PlannedRecall {
        let config = PlannerConfig::default();
        let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
        PhysicalPlan::lower_exact_recall_planned(bound, logical, None, &context).unwrap()
    }

    pub fn pipeline(planned: &PlannedRecall) -> &PhysicalPlan {
        match planned.plan() {
            ExactRecallPlan::Pipeline(plan) => plan,
            other => panic!("expected a ranked pipeline, got {other:?}"),
        }
    }

    /// The input of `plan`, which must be the unary `operator`.
    pub fn peel(plan: &PhysicalPlan, operator: UnaryOperator) -> &PhysicalPlan {
        let PhysicalPlan::Unary(node) = plan else {
            panic!("expected {operator:?}, got {plan:?}");
        };
        assert_eq!(node.operator(), operator);
        node.input()
    }

    pub fn strategy(plan: &PhysicalPlan) -> AccessStrategy {
        let PhysicalPlan::Access(node) = plan else {
            panic!("expected an access leaf, got {plan:?}");
        };
        node.strategy()
    }

    pub fn fused(plan: &PhysicalPlan) -> &[PhysicalPlan] {
        let PhysicalPlan::Fuse(node) = plan else {
            panic!("expected a fusion, got {plan:?}");
        };
        node.inputs()
    }

    /// The ranked input below `Hydrate` and `Limit(limit)`, with both operators' estimate.
    pub fn below_limit(plan: &PhysicalPlan, limit: usize) -> (&PhysicalPlan, Estimate) {
        let hydrate_estimate = plan.estimate();
        let limited = peel(
            plan,
            UnaryOperator::Hydrate {
                include_edges: false,
            },
        );
        assert_eq!(limited.estimate(), hydrate_estimate);
        let ranked = peel(
            limited,
            UnaryOperator::Limit(NonZeroUsize::new(limit).unwrap()),
        );
        (ranked, hydrate_estimate)
    }
}

mod fusion {
    use brain_core::{MemoryId, StatementId};
    use brain_index::{RankedItem, RankedItemId};
    use brain_planner::retrieval::fusion::{fuse_recall_rrf, sort_by_fused_score, DEFAULT_K};
    use brain_planner::retrieval::router::Retriever;

    fn memory(slot: u64) -> RankedItemId {
        RankedItemId::Memory(MemoryId::pack(0, slot, 0))
    }

    fn item(slot: u64, rank: u32, score: f32) -> RankedItem {
        RankedItem {
            id: memory(slot),
            rank,
            score,
            snippet: None,
        }
    }

    fn ids(fused: &[brain_planner::retrieval::fusion::FusedItem]) -> Vec<RankedItemId> {
        fused.iter().map(|item| item.id).collect()
    }

    #[test]
    fn equal_fused_scores_order_by_semantic_cosine_then_ascending_id() {
        // Every item holds exactly one vote at rank 1, so every fused score is equal.
        let semantic = [item(7, 1, 0.2), item(6, 1, 0.8)];
        let lexical = [item(3, 1, 9.0)];
        let statements = [item(4, 1, 1.0)];
        let reverse = [item(1, 1, 1.0)];
        let fused = fuse_recall_rrf(&semantic, &lexical, &statements, &reverse, DEFAULT_K);
        assert_eq!(
            ids(&fused),
            vec![memory(6), memory(7), memory(1), memory(3), memory(4)]
        );
        let score = 1.0 / f64::from(DEFAULT_K + 1);
        assert!(fused.iter().all(|item| item.fused_score == score));
    }

    #[test]
    fn the_fused_order_is_the_same_on_every_run_and_every_input_order() {
        let semantic: Vec<RankedItem> = (1..=12)
            .map(|slot| item(slot, (13 - slot) as u32, slot as f32 / 20.0))
            .collect();
        let lexical: Vec<RankedItem> = (6..=18)
            .map(|slot| item(slot, (slot % 5) as u32 + 1, 1.0))
            .collect();
        let statements: Vec<RankedItem> = (15..=20).map(|slot| item(slot, 1, 1.0)).collect();
        let reference = ids(&fuse_recall_rrf(
            &semantic,
            &lexical,
            &statements,
            &[],
            DEFAULT_K,
        ));
        assert_eq!(reference.len(), 20);
        let reversed = |lane: &[RankedItem]| lane.iter().rev().cloned().collect::<Vec<_>>();
        for _ in 0..25 {
            assert_eq!(
                ids(&fuse_recall_rrf(
                    &semantic,
                    &lexical,
                    &statements,
                    &[],
                    DEFAULT_K
                )),
                reference
            );
            assert_eq!(
                ids(&fuse_recall_rrf(
                    &reversed(&semantic),
                    &reversed(&lexical),
                    &reversed(&statements),
                    &[],
                    DEFAULT_K,
                )),
                reference
            );
        }
        // The statement ranking and the reverse witnesses share one contribution family,
        // so moving a ranking between them changes nothing.
        assert_eq!(
            ids(&fuse_recall_rrf(
                &semantic,
                &lexical,
                &[],
                &statements,
                DEFAULT_K
            )),
            reference
        );
    }

    #[test]
    fn agreement_across_lanes_outranks_a_better_single_rank() {
        let semantic = [item(1, 1, 0.9), item(2, 2, 0.8)];
        let lexical = [item(2, 2, 3.0)];
        let fused = fuse_recall_rrf(&semantic, &lexical, &[], &[], DEFAULT_K);
        assert_eq!(ids(&fused), vec![memory(2), memory(1)]);
        assert_eq!(fused[0].fused_score, 2.0 / f64::from(DEFAULT_K + 2));
        assert_eq!(fused[1].fused_score, 1.0 / f64::from(DEFAULT_K + 1));
    }

    #[test]
    fn the_smoothing_constant_decides_between_a_top_rank_and_lane_agreement() {
        let semantic = [item(1, 1, 0.9)];
        let lexical = [item(2, 3, 1.0)];
        let statements = [item(2, 3, 1.0)];
        // k = 0: 1/1 against 2/3 — the top rank wins.
        let sharp = fuse_recall_rrf(&semantic, &lexical, &statements, &[], 0);
        assert_eq!(ids(&sharp), vec![memory(1), memory(2)]);
        // k = 30: 1/31 against 2/33 — agreement wins.
        let smooth = fuse_recall_rrf(&semantic, &lexical, &statements, &[], DEFAULT_K);
        assert_eq!(ids(&smooth), vec![memory(2), memory(1)]);
    }

    #[test]
    fn a_memory_in_both_statement_rankings_keeps_both_votes() {
        let statements = [item(5, 2, 1.0)];
        let reverse = [item(5, 4, 1.0)];
        let fused = fuse_recall_rrf(&[], &[], &statements, &reverse, DEFAULT_K);
        assert_eq!(fused.len(), 1);
        let k = f64::from(DEFAULT_K);
        assert_eq!(fused[0].fused_score, 1.0 / (k + 2.0) + 1.0 / (k + 4.0));
        let votes: Vec<(Retriever, u32)> = fused[0]
            .contributing
            .iter()
            .map(|vote| (vote.retriever, vote.rank))
            .collect();
        assert_eq!(
            votes,
            vec![(Retriever::Statement, 2), (Retriever::Statement, 4)]
        );
        assert_eq!(fused[0].semantic_cosine(), None);
    }

    #[test]
    fn a_memory_gets_at_most_one_lexical_vote() {
        let lexical = [item(9, 1, 4.0), item(9, 5, 1.0), item(8, 2, 3.0)];
        let fused = fuse_recall_rrf(&[], &lexical, &[], &[], DEFAULT_K);
        assert_eq!(ids(&fused), vec![memory(9), memory(8)]);
        assert_eq!(fused[0].contributing.len(), 1);
        assert_eq!(fused[0].contributing[0].rank, 1);
        assert_eq!(fused[0].fused_score, 1.0 / f64::from(DEFAULT_K + 1));
    }

    #[test]
    fn an_empty_lane_leaves_the_other_lanes_order_untouched_and_all_empty_fuses_nothing() {
        let lexical = [item(3, 1, 5.0), item(1, 2, 4.0), item(2, 3, 3.0)];
        let fused = fuse_recall_rrf(&[], &lexical, &[], &[], DEFAULT_K);
        assert_eq!(ids(&fused), vec![memory(3), memory(1), memory(2)]);
        assert!(fused.iter().all(|item| item.contributing.len() == 1
            && item.contributing[0].retriever == Retriever::Lexical));
        assert!(fuse_recall_rrf(&[], &[], &[], &[], DEFAULT_K).is_empty());
    }

    #[test]
    fn a_memory_ties_ahead_of_a_statement_and_a_rescore_resorts_by_rank_order() {
        let statement = RankedItem {
            id: RankedItemId::Statement(StatementId::from([0; 16])),
            rank: 1,
            score: 1.0,
            snippet: None,
        };
        let mut fused = fuse_recall_rrf(
            &[],
            &[],
            &[statement],
            &[item(u64::from(u32::MAX), 1, 1.0)],
            DEFAULT_K,
        );
        // Equal scores, no cosine on either: a memory id sorts before every statement id.
        assert_eq!(fused[0].id, memory(u64::from(u32::MAX)));
        assert!(matches!(fused[1].id, RankedItemId::Statement(_)));
        // A post-fusion pass that lifts the statement restores rank order on re-sort.
        fused[1].fused_score += 1.0;
        sort_by_fused_score(&mut fused);
        assert!(matches!(fused[0].id, RankedItemId::Statement(_)));
        assert_eq!(fused[1].id, memory(u64::from(u32::MAX)));
    }
}

mod result_bounds {
    use std::num::NonZeroUsize;
    use std::time::{Duration, Instant};

    use brain_planner::query::{
        BoundQuery, Estimate, LexicalState, Limit, LogicalPlan, LogicalPlanError, PhysicalPlan,
        QueryScopeError, RowPredicateSummary, MAX_LOGICAL_K, MAX_RECALL_RESULTS,
    };

    use super::support::{
        below_limit, bound, bound_with, lexical_lane, lower, observed, pipeline, ranked, scope,
        vector_lane, DIMENSION,
    };

    /// The Hydrate estimate and the Limit and Hydrate budgets of a page of `limit` over a
    /// space of `rows`.
    fn page(limit: usize, rows: u64) -> (Estimate, u64, u64) {
        let bound = bound(limit);
        let logical = ranked(vec![vector_lane(&bound), lexical_lane(&bound)], limit);
        let planned = lower(
            &bound,
            &logical,
            observed(rows, 0, LexicalState::Ready, None),
        );
        let plan = pipeline(&planned);
        let hydrate_rows = plan.budget().rows();
        let (_, estimate) = below_limit(plan, limit);
        let PhysicalPlan::Unary(hydrate) = plan else {
            panic!("expected Hydrate");
        };
        (
            estimate,
            hydrate.input().budget().candidates(),
            hydrate_rows,
        )
    }

    #[test]
    fn a_page_of_one_returns_at_most_one_row() {
        assert_eq!(page(1, 20), (Estimate::Estimated(1), 1, 1));
    }

    #[test]
    fn a_page_exactly_the_space_returns_every_row() {
        assert_eq!(page(20, 20), (Estimate::Estimated(20), 20, 20));
    }

    #[test]
    fn a_page_larger_than_the_space_is_bounded_by_its_rows() {
        // The budget reserves the page asked; the estimate says only the rows held return.
        assert_eq!(page(25, 20), (Estimate::Estimated(20), 25, 25));
        assert_eq!(page(1, 0), (Estimate::Estimated(0), 1, 1));
    }

    #[test]
    fn a_page_at_the_candidate_pool_cap_is_accepted_and_past_it_or_zero_refused() {
        let bound = bound(1);
        assert!(Limit::new(vector_lane(&bound), MAX_LOGICAL_K).is_ok());
        assert_eq!(
            Limit::new(vector_lane(&bound), MAX_LOGICAL_K + 1).err(),
            Some(LogicalPlanError::KTooLarge {
                actual: MAX_LOGICAL_K + 1,
                max: MAX_LOGICAL_K,
            })
        );
        assert_eq!(
            Limit::new(vector_lane(&bound), 0).err(),
            Some(LogicalPlanError::ZeroK)
        );
        assert_eq!(
            BoundQuery::new(
                scope(),
                None,
                Some(DIMENSION),
                RowPredicateSummary::Unfiltered,
                0,
                Instant::now() + Duration::from_secs(1),
            ),
            Err(QueryScopeError::ZeroLimit)
        );
        // The largest page the server forwards always lowers.
        assert!(MAX_RECALL_RESULTS as usize <= MAX_LOGICAL_K);
        let largest = MAX_RECALL_RESULTS as usize;
        let bound = bound_with(Some("cue"), Some(DIMENSION), largest);
        let logical = ranked(vec![vector_lane(&bound), lexical_lane(&bound)], largest);
        let planned = lower(&bound, &logical, observed(20, 0, LexicalState::Ready, None));
        let (_, estimate) = below_limit(pipeline(&planned), largest);
        assert_eq!(estimate, Estimate::Estimated(20));
    }

    /// The k of every ranked lane under `Hydrate(Limit(Fuse(..)))` after the rewrite.
    fn lane_widths(plan: &LogicalPlan) -> Vec<usize> {
        let LogicalPlan::Hydrate(hydrate) = plan else {
            panic!("expected Hydrate");
        };
        let LogicalPlan::Limit(limit) = hydrate.input() else {
            panic!("expected Limit");
        };
        let LogicalPlan::Fuse(fuse) = limit.input() else {
            panic!("expected Fuse");
        };
        fuse.inputs()
            .iter()
            .map(|lane| match lane {
                LogicalPlan::AnnTopK(node) => node.k().get(),
                LogicalPlan::LexicalTopK(node) => node.k().get(),
                other => panic!("expected a ranked lane, got {other:?}"),
            })
            .collect()
    }

    #[test]
    fn each_lane_is_sized_to_the_page_times_the_window_and_never_past_the_pool_cap() {
        let window = NonZeroUsize::new(4).unwrap();
        let widths = |limit: usize| {
            let bound = bound(limit);
            let logical = ranked(vec![vector_lane(&bound), lexical_lane(&bound)], limit);
            lane_widths(&logical.rewrite(window))
        };
        assert_eq!(widths(1), vec![4, 4]);
        assert_eq!(
            widths(MAX_LOGICAL_K / 4),
            vec![MAX_LOGICAL_K, MAX_LOGICAL_K]
        );
        assert_eq!(
            widths(MAX_LOGICAL_K / 4 + 1),
            vec![MAX_LOGICAL_K, MAX_LOGICAL_K]
        );
        assert_eq!(widths(MAX_LOGICAL_K), vec![MAX_LOGICAL_K, MAX_LOGICAL_K]);
    }
}

mod lanes {
    use std::num::{NonZeroU32, NonZeroUsize};

    use brain_planner::query::{
        AccessStrategy, Estimate, ExactRecallPlan, Filter, LexicalState, LogicalPlan,
        RowPredicateSummary, SpaceStats, UnaryOperator, VectorAccess,
    };
    use brain_planner::retrieval::fusion::DEFAULT_K;

    use super::support::{
        below_limit, bound, bound_with, fused, lexical_lane, lower, observed, peel, pipeline,
        ranked, scope, strategy, vector_lane, DIMENSION,
    };

    fn contradictory(lane: LogicalPlan) -> LogicalPlan {
        LogicalPlan::Filter(Filter::new(lane, RowPredicateSummary::Contradictory).unwrap())
    }

    fn window() -> NonZeroUsize {
        NonZeroUsize::new(4).unwrap()
    }

    fn single_lane_rrf() -> UnaryOperator {
        UnaryOperator::SingleLaneRrf {
            rrf_k: NonZeroU32::new(DEFAULT_K).unwrap(),
        }
    }

    #[test]
    fn a_query_whose_every_lane_is_empty_plans_no_access() {
        let bound = bound(10);
        let logical = ranked(
            vec![
                contradictory(vector_lane(&bound)),
                contradictory(lexical_lane(&bound)),
            ],
            10,
        )
        .rewrite(window());
        assert!(matches!(logical, LogicalPlan::Empty(_)));
        let planned = lower(&bound, &logical, observed(20, 5, LexicalState::Ready, None));
        assert_eq!(planned.plan(), &ExactRecallPlan::Empty(scope()));
        assert!(planned.plan().pipeline().is_none());
        assert!(planned.ranked_plan().is_none());
    }

    #[test]
    fn one_empty_lane_leaves_a_single_lane_rank_over_the_other() {
        let bound = bound(10);
        let logical = ranked(
            vec![contradictory(vector_lane(&bound)), lexical_lane(&bound)],
            10,
        )
        .rewrite(window());
        let planned = lower(&bound, &logical, SpaceStats::unknown());
        let (ranked, _) = below_limit(pipeline(&planned), 10);
        let lane = peel(ranked, single_lane_rrf());
        assert_eq!(strategy(lane), AccessStrategy::GenerationPostings);
    }

    #[test]
    fn the_statement_lane_joins_fusion_sized_by_the_committed_claims() {
        let bound = bound(10);
        let logical = ranked(vec![vector_lane(&bound), lexical_lane(&bound)], 10);
        for (claims, candidates) in [(5, 5), (5_000, 1_000)] {
            let planned = lower(
                &bound,
                &logical,
                observed(20, claims, LexicalState::Ready, None),
            );
            let (ranked, _) = below_limit(pipeline(&planned), 10);
            let inputs = fused(ranked);
            let strategies: Vec<AccessStrategy> = inputs.iter().map(strategy).collect();
            assert_eq!(
                strategies,
                vec![
                    AccessStrategy::Vector(VectorAccess::unplanned()),
                    AccessStrategy::GenerationPostings,
                    AccessStrategy::StatementPostings,
                ]
            );
            assert_eq!(inputs[2].estimate(), Estimate::Estimated(candidates));
            assert_eq!(inputs[2].budget().candidates(), candidates);
        }
    }

    #[test]
    fn a_cueless_recall_runs_no_statement_lane_whatever_the_claims() {
        let bound = bound_with(None, Some(DIMENSION), 10);
        let logical = ranked(vec![vector_lane(&bound)], 10);
        let planned = lower(&bound, &logical, observed(20, 5, LexicalState::Ready, None));
        let (ranked, _) = below_limit(pipeline(&planned), 10);
        let lane = peel(ranked, single_lane_rrf());
        assert!(matches!(strategy(lane), AccessStrategy::Vector(_)));
    }
}

mod committed_statistics {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use brain_planner::query::{
        AccessStrategy, AnnState, Estimate, LexicalState, SpaceStats, VectorAccess,
        VectorAccessStats, VectorCosts,
    };

    use super::support::{
        below_limit, bound, fused, lexical_lane, lower, observed, pipeline, ranked, strategy,
        vector_lane,
    };

    #[test]
    fn a_generation_without_committed_rows_plans_as_empty() {
        let bound = bound(10);
        let logical = ranked(vec![vector_lane(&bound), lexical_lane(&bound)], 10);
        let planned = lower(&bound, &logical, observed(0, 0, LexicalState::Absent, None));
        let (ranked, estimate) = below_limit(pipeline(&planned), 10);
        assert_eq!(estimate, Estimate::Estimated(0));
        let inputs = fused(ranked);
        assert_eq!(inputs.len(), 2, "no committed claim, so no statement lane");
        // The vector row count is published per commit, not read from the snapshot.
        assert_eq!(inputs[0].estimate(), Estimate::Estimated(0));
        assert_eq!(inputs[1].estimate(), Estimate::Unknown);
        assert_eq!(strategy(&inputs[1]), AccessStrategy::GenerationPostings);
    }

    #[test]
    fn the_vector_lane_plans_over_the_committed_vector_rows() {
        let access = VectorAccessStats::new(
            AnnState::Absent,
            VectorCosts::new(Some(Duration::from_micros(1)), None, None),
            Duration::from_secs(1),
            NonZeroUsize::new(64).unwrap(),
        );
        let bound = bound(10);
        let logical = ranked(vec![vector_lane(&bound), lexical_lane(&bound)], 10);
        let planned = lower(
            &bound,
            &logical,
            observed(20, 0, LexicalState::Ready, Some(access)),
        );
        let (ranked, _) = below_limit(pipeline(&planned), 10);
        let vector = &fused(ranked)[0];
        let expected = VectorAccess::plan(20, &access, NonZeroUsize::new(10).unwrap());
        assert_eq!(strategy(vector), AccessStrategy::Vector(expected));
        assert_eq!(expected.rows(), Some(20));
        assert_eq!(vector.estimate(), Estimate::Estimated(20));
        // Ready postings over 20 rows estimate every row.
        assert_eq!(fused(ranked)[1].estimate(), Estimate::Estimated(20));
    }

    #[test]
    fn unknown_statistics_plan_the_unplanned_exact_scan_and_estimate_nothing() {
        let bound = bound(10);
        let logical = ranked(vec![vector_lane(&bound), lexical_lane(&bound)], 10);
        let planned = lower(&bound, &logical, SpaceStats::unknown());
        let (ranked, estimate) = below_limit(pipeline(&planned), 10);
        assert_eq!(estimate, Estimate::Unknown);
        let vector = &fused(ranked)[0];
        assert_eq!(
            strategy(vector),
            AccessStrategy::Vector(VectorAccess::unplanned())
        );
        assert_eq!(vector.estimate(), Estimate::Unknown);
        assert_eq!(VectorAccess::unplanned().share(), None);
    }
}

mod deadline_shares {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use brain_planner::query::{
        AnnState, VectorAccess, VectorAccessStats, VectorCosts, VectorPath,
    };

    fn stats(
        row: Option<Duration>,
        rest: Option<Duration>,
        time_left: Duration,
    ) -> VectorAccessStats {
        VectorAccessStats::new(
            AnnState::Absent,
            VectorCosts::new(row, None, rest),
            time_left,
            NonZeroUsize::new(64).unwrap(),
        )
    }

    fn page() -> NonZeroUsize {
        NonZeroUsize::new(10).unwrap()
    }

    #[test]
    fn a_lane_and_a_rest_both_unmeasured_split_the_time_left_equally() {
        let access = VectorAccess::plan(
            1_000_000,
            &stats(None, None, Duration::from_millis(8)),
            page(),
        );
        assert_eq!(access.path(), VectorPath::Exact);
        assert_eq!(access.estimate(), None);
        assert_eq!(access.share(), Some(Duration::from_millis(4)));
    }

    #[test]
    fn an_unmeasured_lane_gets_what_the_measured_rest_leaves() {
        let access = VectorAccess::plan(
            1_000_000,
            &stats(
                None,
                Some(Duration::from_millis(3)),
                Duration::from_millis(8),
            ),
            page(),
        );
        assert_eq!(access.path(), VectorPath::Exact);
        assert_eq!(access.estimate(), None);
        // The rest keeps its measured 3 ms of the 8 ms left.
        assert_eq!(access.share(), Some(Duration::from_millis(5)));
    }

    #[test]
    fn a_measured_lane_gets_what_the_measured_rest_leaves_whatever_its_own_cost() {
        let row = Some(Duration::from_micros(1));
        let rest = Some(Duration::from_millis(3));
        for rows in [1_000, 4_000] {
            let access =
                VectorAccess::plan(rows, &stats(row, rest, Duration::from_millis(8)), page());
            assert_eq!(access.estimate(), Some(Duration::from_micros(rows)));
            assert_eq!(
                access.share(),
                Some(Duration::from_millis(5)),
                "{rows} rows"
            );
            assert_eq!(access.path(), VectorPath::Exact);
        }
    }

    #[test]
    fn a_scan_that_cannot_finish_in_its_share_is_planned_partial_never_refused() {
        let row = Some(Duration::from_micros(1));
        let rest = Some(Duration::from_millis(3));
        let left = Duration::from_millis(8);
        // 5 ms + 3 ms is exactly the time left: the scan's share is exactly its estimate.
        let fits = VectorAccess::plan(5_000, &stats(row, rest, left), page());
        assert_eq!(fits.path(), VectorPath::Exact);
        assert_eq!(fits.share(), Some(Duration::from_millis(5)));
        let past = VectorAccess::plan(5_001, &stats(row, rest, left), page());
        assert_eq!(past.path(), VectorPath::ExactBounded);
        assert_eq!(past.path().name(), "exact-bounded");
        assert!(past.share().unwrap() < past.estimate().unwrap());
        assert_eq!(past.rows(), Some(5_001));
        // No index exists and one beam is cheaper than the scan, so the plan asks for one.
        assert!(past.ann_wanted());
    }

    #[test]
    fn no_time_left_plans_a_zero_share_and_still_a_path() {
        let access = VectorAccess::plan(
            10,
            &stats(Some(Duration::from_micros(1)), None, Duration::ZERO),
            page(),
        );
        assert_eq!(access.path(), VectorPath::ExactBounded);
        assert_eq!(access.share(), Some(Duration::ZERO));
        // Ten rows cost less than one 64-row beam: no index is worth building.
        assert!(!access.ann_wanted());
    }
}

mod vector_path_choice {
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use brain_planner::query::{
        AnnState, VectorAccess, VectorAccessStats, VectorCosts, VectorPath,
    };

    const EF_SEARCH: usize = 64;

    fn stats(ann: AnnState, probe: Option<Duration>) -> VectorAccessStats {
        VectorAccessStats::new(
            ann,
            VectorCosts::new(Some(Duration::from_micros(1)), probe, None),
            Duration::from_secs(3600),
            NonZeroUsize::new(EF_SEARCH).unwrap(),
        )
    }

    fn ready(nodes: u64, tombstoned: u64) -> AnnState {
        AnnState::Ready { nodes, tombstoned }
    }

    fn plan(rows: u64, stats: &VectorAccessStats, limit: usize) -> VectorAccess {
        VectorAccess::plan(rows, stats, NonZeroUsize::new(limit).unwrap())
    }

    fn ann(ef: usize) -> VectorPath {
        VectorPath::Ann {
            ef: NonZeroUsize::new(ef).unwrap(),
        }
    }

    #[test]
    fn a_measured_probe_is_taken_only_when_strictly_cheaper_than_the_scan() {
        // 1,000 rows at 1 us is a 1 ms scan.
        let cheaper = plan(
            1_000,
            &stats(ready(1_000, 0), Some(Duration::from_micros(999))),
            10,
        );
        assert_eq!(cheaper.path(), ann(EF_SEARCH));
        assert_eq!(cheaper.estimate(), Some(Duration::from_micros(999)));
        assert!(!cheaper.ann_wanted());
        let equal = plan(
            1_000,
            &stats(ready(1_000, 0), Some(Duration::from_millis(1))),
            10,
        );
        assert_eq!(equal.path(), VectorPath::Exact);
        assert_eq!(equal.estimate(), Some(Duration::from_millis(1)));
        assert!(
            !equal.ann_wanted(),
            "a ready index is never asked for again"
        );
    }

    #[test]
    fn before_any_probe_a_probe_costs_one_beam_of_exact_rows() {
        let at_beam = plan(64, &stats(ready(64, 0), None), 10);
        assert_eq!(at_beam.path(), VectorPath::Exact);
        let past_beam = plan(65, &stats(ready(65, 0), None), 10);
        assert_eq!(past_beam.path(), ann(EF_SEARCH));
        assert_eq!(past_beam.estimate(), Some(Duration::from_micros(64)));
    }

    /// [`stats`] with the rest of the recall measured at 1 ms, straying `spread` from recall
    /// to recall, and `time_left` to spend.
    fn stats_with_spread(
        ann: AnnState,
        spread: Duration,
        time_left: Duration,
    ) -> VectorAccessStats {
        VectorAccessStats::new(
            ann,
            VectorCosts::new(
                Some(Duration::from_micros(1)),
                None,
                Some(Duration::from_millis(1)),
            )
            .with_rest_spread(spread),
            time_left,
            NonZeroUsize::new(EF_SEARCH).unwrap(),
        )
    }

    #[test]
    fn an_index_is_asked_for_only_when_a_probe_saves_more_than_the_recalls_spread() {
        // A 64-row beam costs 64 us before any probe ran; the rest strays 10 us between
        // recalls, so a probe's saving is material from 75 rows (75 - 64 > 10).
        let spread = Duration::from_micros(10);
        let hour = Duration::from_secs(3600);
        let absent = |rows| plan(rows, &stats_with_spread(AnnState::Absent, spread, hour), 10);
        assert!(
            !absent(64).ann_wanted(),
            "one beam is not cheaper than 64 rows"
        );
        assert!(
            !absent(74).ann_wanted(),
            "a 10 us saving is within the spread"
        );
        assert!(
            absent(75).ann_wanted(),
            "an 11 us saving exceeds the spread"
        );
        assert_eq!(absent(75).path(), VectorPath::Exact);
        // An index refused for budget is asked for again on the same terms.
        let over_budget = |rows| {
            plan(
                rows,
                &stats_with_spread(AnnState::OverBudget, spread, hour),
                10,
            )
        };
        assert!(!over_budget(74).ann_wanted());
        assert!(over_budget(75).ann_wanted());
        assert_eq!(over_budget(75).path(), VectorPath::Exact);
        for state in [AnnState::Building, ready(75, 75)] {
            let access = plan(75, &stats_with_spread(state, spread, hour), 10);
            assert_eq!(access.path(), VectorPath::Exact, "{state:?}");
            assert!(!access.ann_wanted(), "{state:?}");
        }
    }

    #[test]
    fn a_saving_within_the_recalls_spread_never_asks_for_an_index() {
        // A 1 us saving against a 1 ms spread and an hour's share: the space stays exact.
        let minor = plan(
            65,
            &stats_with_spread(
                AnnState::Absent,
                Duration::from_millis(1),
                Duration::from_secs(3600),
            ),
            10,
        );
        assert_eq!(minor.path(), VectorPath::Exact);
        assert!(!minor.ann_wanted());
    }

    #[test]
    fn a_scan_past_its_share_asks_for_an_index_whatever_the_spread() {
        // 65 us of scan with 10 us left after the 1 ms rest: the scan does not fit its share,
        // so even a saving inside a 1 s spread is material.
        let past = plan(
            65,
            &stats_with_spread(
                AnnState::Absent,
                Duration::from_secs(1),
                Duration::from_micros(1_010),
            ),
            10,
        );
        assert_eq!(past.path(), VectorPath::ExactBounded);
        assert_eq!(past.share(), Some(Duration::from_micros(10)));
        assert!(past.ann_wanted());
    }

    #[test]
    fn before_the_spread_is_measured_only_a_scan_past_its_share_asks_for_an_index() {
        // An unknown spread is not a material saving: a cheaper probe alone asks for nothing.
        let within_share = plan(65, &stats(AnnState::Absent, None), 10);
        assert_eq!(within_share.path(), VectorPath::Exact);
        assert!(!within_share.ann_wanted());
        // 65 us of scan against a 10 us share (1 ms rest of 1.01 ms left), spread unmeasured.
        let past_share = |rows| {
            plan(
                rows,
                &VectorAccessStats::new(
                    AnnState::Absent,
                    VectorCosts::new(
                        Some(Duration::from_micros(1)),
                        None,
                        Some(Duration::from_millis(1)),
                    ),
                    Duration::from_micros(1_010),
                    NonZeroUsize::new(EF_SEARCH).unwrap(),
                ),
                10,
            )
        };
        let past = past_share(65);
        assert_eq!(past.path(), VectorPath::ExactBounded);
        assert!(past.ann_wanted());
        // Past its share, a probe no cheaper than the scan still asks for nothing.
        let not_cheaper = past_share(64);
        assert_eq!(not_cheaper.path(), VectorPath::ExactBounded);
        assert!(!not_cheaper.ann_wanted());
    }

    #[test]
    fn the_probe_beam_widens_by_the_inverse_live_ratio_and_never_past_the_nodes() {
        let cheap = Some(Duration::from_nanos(1));
        assert_eq!(
            plan(1_000, &stats(ready(1_000, 0), cheap), 10).path(),
            ann(64)
        );
        assert_eq!(
            plan(1_000, &stats(ready(1_000, 500), cheap), 10).path(),
            ann(128)
        );
        // 64 x 100 / 50 is 128, more than the index holds.
        assert_eq!(
            plan(1_000, &stats(ready(100, 50), cheap), 10).path(),
            ann(100)
        );
    }

    #[test]
    fn a_page_wider_than_the_default_beam_widens_the_probe_to_the_page() {
        let access = plan(
            10_000,
            &stats(ready(10_000, 0), Some(Duration::from_nanos(1))),
            200,
        );
        assert_eq!(access.path(), ann(200));
    }

    #[test]
    fn the_first_plan_on_a_cold_shard_is_exact_whatever_the_space_or_index() {
        let cold = VectorAccessStats::new(
            ready(10_000_000, 0),
            VectorCosts::default(),
            Duration::from_millis(1),
            NonZeroUsize::new(EF_SEARCH).unwrap(),
        );
        let access = VectorAccess::plan(10_000_000, &cold, NonZeroUsize::MIN);
        assert_eq!(access.path(), VectorPath::Exact);
        assert_eq!(access.estimate(), None);
        assert!(!access.ann_wanted());
    }
}

mod frame_cache_budget {
    use std::sync::Arc;

    use brain_core::{
        MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier, VECTOR_DIM,
    };
    use brain_metadata::memory_frames::{GenerationFrameReader, MemoryFrameSink};
    use brain_metadata::tables::entity_mention::{MintingFixtureKeys, FIXTURE_SUBJECT};
    use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
    use brain_metadata::{MetadataDb, RowScope};
    use brain_storage::frames::SegmentHandles;
    use brain_storage::layout::SpacePaths;

    const ROW_BYTES: usize = std::mem::size_of::<(u128, [f32; VECTOR_DIM])>();

    struct Frames {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        /// Rows by frame, in write order.
        frames: Vec<Vec<(MemoryMetadata, [f32; VECTOR_DIM])>>,
    }

    fn scope() -> RowScope {
        RowScope::new(NamespaceId::SYSTEM, SpaceId::default())
    }

    fn paths(db: &MetadataDb) -> SpacePaths {
        SpacePaths::at(db.path().parent().unwrap(), scope().space())
    }

    /// One frame per entry of `sizes`, each holding that many memories; every vector is
    /// filled with its memory's slot.
    fn frames(sizes: &[usize]) -> Frames {
        let dir = tempfile::tempdir().unwrap();
        let keys = Arc::new(MintingFixtureKeys::new());
        let db = MetadataDb::open(dir.path().join("metadata.redb"))
            .unwrap()
            .with_entity_keys(keys);
        let sink = MemoryFrameSink::new(paths(&db), scope().space());
        let txn = db.write_txn().unwrap();
        let mut slot = 0u64;
        let mut out = Vec::new();
        for &size in sizes {
            let mut frame = Vec::new();
            for _ in 0..size {
                slot += 1;
                let id = MemoryId::pack(0, slot, 0);
                let row = MemoryMetadata::new_active(
                    id,
                    NamespaceId::SYSTEM,
                    SpaceId::default(),
                    SessionId::NONE,
                    id.slot(),
                    id.version(),
                    Some(MemorySubject::new(FIXTURE_SUBJECT).unwrap()),
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    4,
                    1,
                );
                txn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(id.to_be_bytes(), &row)
                    .unwrap();
                frame.push((row, [slot as f32; VECTOR_DIM]));
            }
            let batch: Vec<(MemoryId, &[f32; VECTOR_DIM])> = frame
                .iter()
                .map(|(row, vector)| (row.memory_id(), vector))
                .collect();
            sink.append(&txn, scope(), &*db.subject_keys(scope()).unwrap(), &batch)
                .unwrap();
            out.push(frame);
        }
        txn.commit().unwrap();
        Frames {
            _dir: dir,
            db,
            frames: out,
        }
    }

    /// Reads `(frame, row)` in order under `budget`, checking every vector and the budget
    /// after every read; returns `(decodes, hits, cached_bytes)` after each read.
    fn read(fixture: &Frames, budget: usize, order: &[(usize, usize)]) -> Vec<(u64, u64, usize)> {
        let txn = fixture.db.read_txn().unwrap();
        let mut handles = SegmentHandles::new(paths(&fixture.db), scope().space(), 4, 1 << 20);
        let mut scan = handles.scan();
        let mut reader = GenerationFrameReader::new(&mut scan, &txn, scope(), budget);
        let keys = fixture.db.subject_keys(scope()).unwrap();
        let keys = &*keys;
        let mut steps = Vec::new();
        for &(frame, row) in order {
            let (metadata, vector) = &fixture.frames[frame][row];
            assert_eq!(reader.read(metadata, keys).unwrap(), Some(*vector));
            assert!(reader.cached_bytes() <= budget);
            steps.push((reader.decodes(), reader.hits(), reader.cached_bytes()));
        }
        steps
    }

    #[test]
    fn eviction_drops_the_frame_decoded_longest_ago_even_when_it_was_just_read() {
        let fixture = frames(&[3, 3, 3]);
        let (a, b, c) = (0, 1, 2);
        let steps = read(
            &fixture,
            6 * ROW_BYTES,
            &[(a, 0), (b, 0), (a, 1), (c, 0), (b, 1), (a, 2)],
        );
        let decodes_hits: Vec<(u64, u64)> = steps.iter().map(|s| (s.0, s.1)).collect();
        // C evicts A (decoded first) although A was read after B; B is still held.
        assert_eq!(
            decodes_hits,
            vec![(1, 0), (2, 0), (2, 1), (3, 1), (3, 2), (4, 2)]
        );
        assert!(steps.iter().all(|s| s.2 <= 6 * ROW_BYTES));
        assert_eq!(steps.last().unwrap().2, 6 * ROW_BYTES);
    }

    #[test]
    fn a_read_in_write_order_decodes_each_frame_once_under_a_one_frame_budget() {
        let fixture = frames(&[3, 3, 3, 3]);
        let order: Vec<(usize, usize)> = (0..4)
            .flat_map(|frame| (0..3).map(move |row| (frame, row)))
            .collect();
        let steps = read(&fixture, 3 * ROW_BYTES, &order);
        let last = *steps.last().unwrap();
        assert_eq!((last.0, last.1, last.2), (4, 8, 3 * ROW_BYTES));
    }

    #[test]
    fn a_frame_exactly_the_budget_is_kept_and_one_byte_over_is_never_kept() {
        let fixture = frames(&[3]);
        let order = [(0, 0), (0, 1), (0, 2)];
        let exact = read(&fixture, 3 * ROW_BYTES, &order);
        assert_eq!(*exact.last().unwrap(), (1, 2, 3 * ROW_BYTES));
        let short = read(&fixture, 3 * ROW_BYTES - 1, &order);
        assert_eq!(*short.last().unwrap(), (3, 0, 0));
    }

    #[test]
    fn a_large_frame_evicts_as_many_small_frames_as_it_needs() {
        let fixture = frames(&[1, 1, 3]);
        let steps = read(&fixture, 3 * ROW_BYTES, &[(0, 0), (1, 0), (2, 0), (0, 0)]);
        let cached: Vec<usize> = steps.iter().map(|s| s.2).collect();
        assert_eq!(
            cached,
            vec![ROW_BYTES, 2 * ROW_BYTES, 3 * ROW_BYTES, ROW_BYTES]
        );
        assert_eq!(
            steps.last().unwrap().0,
            4,
            "the small frame was decoded again"
        );
    }

    #[test]
    fn a_zero_budget_retains_nothing_and_still_returns_every_vector() {
        let fixture = frames(&[2, 2]);
        let steps = read(&fixture, 0, &[(0, 0), (0, 1), (1, 0), (0, 0)]);
        assert_eq!(*steps.last().unwrap(), (4, 0, 0));
    }
}

mod supersession {
    use brain_core::{
        Currency, EntityId, EvidenceEntry, EvidenceRef, ExtractorId, KindCardinality, MemoryId,
        Polarity, PredicateId, Statement, StatementId, StatementKind, StatementObject,
        StatementValue, SubjectRef, TrustTier, WriterChannel,
    };
    use brain_index::RankedItemId;
    use brain_planner::resolution::{
        resolve, CellClaim, CellReading, DeclaredCell, Resolution, Shape, ShapeOutcome, Want,
    };

    const NOW: u64 = 1_700_000_000_000_000_000;

    fn cell() -> DeclaredCell {
        DeclaredCell::new(EntityId::from_bytes([0x7A; 16]), PredicateId::from(42))
    }

    fn memory(n: u128) -> RankedItemId {
        RankedItemId::Memory(MemoryId::from_raw(n))
    }

    fn claim(object: &str, cites: u128) -> CellClaim {
        let cites = MemoryId::from_raw(cites);
        let entry = EvidenceEntry::from_parts(
            cites,
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            NOW,
            ExtractorId::from(0),
        );
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Attribute,
            SubjectRef::Entity(cell().subject),
            cell().predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.95,
            EvidenceRef::inline_from_slice(&[entry]),
            ExtractorId::from(0),
            NOW,
            1,
        );
        CellClaim {
            statement,
            cites: vec![cites],
        }
    }

    /// `old` superseded by `new`; `stored` is the state `old` was left in.
    fn corrected(old: &mut CellClaim, new: &mut CellClaim, stored: Currency) {
        old.statement.superseded_by = Some(new.statement.id);
        old.statement.currency = stored;
        new.statement.supersedes = Some(old.statement.id);
    }

    fn reading(claims: Vec<CellClaim>, cardinality: KindCardinality) -> CellReading {
        CellReading {
            cell: cell(),
            index_rows_visited: claims.len(),
            claims,
            contesting: Vec::new(),
            cardinality: Some(cardinality),
            truncated: false,
        }
    }

    fn text(statement: &Statement) -> &str {
        match &statement.object {
            StatementObject::Value(StatementValue::Text(text)) => text,
            other => panic!("fixture objects are text, got {other:?}"),
        }
    }

    fn superseded_and_correction(stored: Currency) -> CellReading {
        let mut old = claim("Lisbon", 1);
        let mut new = claim("Porto", 2);
        corrected(&mut old, &mut new, stored);
        reading(vec![old, new], KindCardinality::Single)
    }

    #[test]
    fn the_cell_answers_the_correction_and_never_cites_the_superseded_memory() {
        let cell = superseded_and_correction(Currency::Superseded);
        // The superseded memory ranked first in fusion.
        let candidates = [memory(1), memory(2)];
        let answer =
            resolve(&Resolution::of_cell(Want::Singular, &cell, NOW).with_candidates(&candidates))
                .unwrap();
        let Shape::Singular(current) = &answer.shape else {
            panic!("expected the correction, got {:?}", answer.shape);
        };
        assert_eq!(text(current), "Porto");
        assert_eq!(answer.evidence, vec![memory(2)]);
        assert!(answer.evidence_complete);
        assert!(answer.gaps.is_empty());
        assert_eq!(answer.reason.outcome, ShapeOutcome::Honoured);
    }

    #[test]
    fn a_stored_current_state_behind_a_superseded_pointer_still_folds_to_the_correction() {
        let cell = superseded_and_correction(Currency::Current);
        let candidates = [memory(1), memory(2)];
        let answer =
            resolve(&Resolution::of_cell(Want::Singular, &cell, NOW).with_candidates(&candidates))
                .unwrap();
        let Shape::Singular(current) = &answer.shape else {
            panic!(
                "a superseded pointer must not make the cell contested: {:?}",
                answer.shape
            );
        };
        assert_eq!(text(current), "Porto");
        assert_eq!(answer.evidence, vec![memory(2)]);
    }

    #[test]
    fn a_correction_missing_from_the_candidates_is_a_gap_not_a_fallback_to_the_old_value() {
        let cell = superseded_and_correction(Currency::Superseded);
        let candidates = [memory(1)];
        let answer =
            resolve(&Resolution::of_cell(Want::Singular, &cell, NOW).with_candidates(&candidates))
                .unwrap();
        let Shape::Singular(current) = &answer.shape else {
            panic!("expected the correction, got {:?}", answer.shape);
        };
        assert_eq!(text(current), "Porto");
        assert!(answer.evidence.is_empty());
        assert!(!answer.evidence_complete);
        let gaps: Vec<RankedItemId> = answer.gaps.iter().map(|gap| gap.item).collect();
        assert_eq!(gaps, vec![memory(2)]);
    }

    #[test]
    fn passages_keep_both_the_superseded_and_correction_memories_in_fused_order() {
        let cell = superseded_and_correction(Currency::Superseded);
        let candidates = [memory(1), memory(3), memory(2)];
        let answer =
            resolve(&Resolution::of_cell(Want::Passages, &cell, NOW).with_candidates(&candidates))
                .unwrap();
        assert_eq!(answer.shape, Shape::Passages(candidates.to_vec()));
        assert_eq!(answer.evidence, candidates.to_vec());
        assert!(answer.evidence_complete);
    }

    #[test]
    fn a_set_with_one_value_superseded_reports_only_the_live_values_in_claim_order() {
        let mut old = claim("peanut", 1);
        let other = claim("latex", 2);
        let mut new = claim("tree nut", 3);
        corrected(&mut old, &mut new, Currency::Superseded);
        let cell = reading(vec![old, other, new], KindCardinality::Set);
        let candidates = [memory(3), memory(1), memory(2)];
        let answer =
            resolve(&Resolution::of_cell(Want::Set, &cell, NOW).with_candidates(&candidates))
                .unwrap();
        let Shape::Set { claims, cursor } = &answer.shape else {
            panic!("expected a set, got {:?}", answer.shape);
        };
        let values: Vec<&str> = claims.iter().map(text).collect();
        assert_eq!(values, vec!["latex", "tree nut"]);
        assert_eq!(cursor, &None);
        // Evidence keeps the fused order and drops the superseded memory.
        assert_eq!(answer.evidence, vec![memory(3), memory(2)]);
        assert!(answer.evidence_complete);
    }
}
