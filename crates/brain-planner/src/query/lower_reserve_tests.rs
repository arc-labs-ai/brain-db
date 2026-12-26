use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use proptest::prelude::*;
use uuid::Uuid;

use super::*;
use crate::config::PlannerConfig;
use crate::plan::recall::{
    ReadInstant, RecallSlots, ReverseReserve, ReverseWorkBudget, SlotRequest,
};
use crate::recall_limits::LEXICAL_CANDIDATES;

fn scope() -> QueryScope {
    let namespace = NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap();
    let identity =
        SpaceIdentity::new(namespace, SpaceId(Uuid::from_u128(2)), Uuid::from_u128(3)).unwrap();
    QueryScope::from_authorized(identity)
}

fn recall(bound: &BoundQuery) -> LogicalPlan {
    let mut lanes = Vec::new();
    if let Some(dimension) = bound.vector_dimension() {
        lanes.push(LogicalPlan::AnnTopK(
            AnnTopK::new(bound, dimension, 12).unwrap(),
        ));
    }
    lanes.push(LogicalPlan::LexicalTopK(
        LexicalTopK::new(bound, 12).unwrap(),
    ));
    let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(fused, bound.limit().get()).unwrap());
    LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap())
}

fn lexical_candidates(plan: &PhysicalPlan) -> Option<u64> {
    match plan {
        PhysicalPlan::Access(leaf) => (leaf.strategy() == AccessStrategy::GenerationPostings)
            .then(|| plan.budget().candidates()),
        PhysicalPlan::Unary(node) => lexical_candidates(node.input()),
        PhysicalPlan::Fuse(node) => node.inputs().iter().find_map(lexical_candidates),
        PhysicalPlan::Rows(_) => None,
    }
}

fn stats(
    counts: Option<(u64, u64, u64)>,
    lexical: LexicalState,
    estimate: Option<u64>,
) -> SpaceStats {
    let Some((rows, edges, claims)) = counts else {
        return SpaceStats::unknown();
    };
    let mut counts = SpaceCounts::new(rows, rows, edges, claims).unwrap();
    if let Some(postings) = estimate {
        counts = counts.with_lexical_postings_estimate(
            brain_metadata::space_stats::PublishedCount::new(postings, Lsn(1)),
        );
    }
    SpaceStats::observed(counts, lexical, VectorResidency::OnDisk, Lsn(1), 1).unwrap()
}

fn lexical_state() -> impl Strategy<Value = LexicalState> {
    prop_oneof![Just(LexicalState::Ready), Just(LexicalState::Absent)]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Whatever the space's statistics, the lexical lane's planned depth plus the reverse
    /// reserve never exceeds the lexical capacity. The executor runs the lexical lane at the
    /// planned depth, and binding without a structured match keeps the reserve unused.
    #[test]
    fn the_lexical_lane_never_takes_capacity_reserved_for_reverse(
        counts in prop::option::of((0u64..=1_000_000_000, 0u64..=1_000_000_000, prop_oneof![Just(0u64), 1u64..=1_000_000_000])),
        lexical in lexical_state(),
        estimate in prop::option::of(0u64..=u64::MAX / 2),
        vector in any::<bool>(),
        slot_request in any::<bool>(),
    ) {
        let config = PlannerConfig::default();
        let bound = BoundQuery::new(
            scope(),
            Some("cue"),
            vector.then_some(8),
            RowPredicateSummary::Unfiltered,
            10,
            Instant::now() + Duration::from_secs(60),
        )
        .unwrap();
        let logical = recall(&bound);
        let stats = stats(counts, lexical, estimate);
        let claims = stats.claims();
        let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
        let lowered = if slot_request {
            let request = SlotRequest::new(bound.scope(), "cue", ReadInstant::at_unix_nanos(1));
            PhysicalPlan::lower_exact_recall_planned_with_slots(
                &bound, &logical, None, &context, request, None,
            )
        } else {
            PhysicalPlan::lower_exact_recall_planned(&bound, &logical, None, &context)
        };
        // A plan the cost model refuses reserves nothing and runs nothing.
        let Ok(planned) = lowered else {
            return Ok(());
        };
        let ranked = planned.ranked_plan().unwrap();
        let reserve = ranked.reverse().budget().candidates();
        let lexical = lexical_candidates(planned.plan().pipeline().unwrap()).unwrap();

        prop_assert!(lexical + reserve <= LEXICAL_CANDIDATES);
        let reserved = slot_request && claims != Some(0);
        prop_assert_eq!(
            ranked.reverse(),
            if reserved {
                ReverseReserve::Reserved(ReverseWorkBudget::reserve())
            } else {
                ReverseReserve::None
            }
        );
        prop_assert_eq!(lexical, LEXICAL_CANDIDATES - reserve);

        let work = ranked.bind(RecallSlots::unbound(RowPredicateSummary::Unfiltered));
        prop_assert_eq!(work.reverse(), ranked.reverse().budget());
        prop_assert!(lexical + work.reverse().candidates() <= LEXICAL_CANDIDATES);
    }
}
