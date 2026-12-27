use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_metadata::space_stats::PublishedCount;
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::*;
use crate::config::PlannerConfig;
use crate::error::PlanError;
use crate::plan::recall::{
    ReadInstant, ReverseReserve, ReverseWorkBudget, SlotBindingPlan, SlotRequest,
};
use crate::query::{AdmittedRows, PredicateMatches, VectorRegime};
use crate::recall_limits::{
    CLAIM_ROWS, GRAPH_EDGE_ENTRIES, GRAPH_FANOUT, LEXICAL_CANDIDATES, TXN_OVERLAY_ENTRIES,
};
use crate::retrieval::fusion::DEFAULT_K;

const RRF_K: NonZeroU32 = NonZeroU32::new(DEFAULT_K).expect("positive default RRF constant");

fn bound(generation: u128, dimension: Option<usize>) -> BoundQuery {
    bound_with(generation, dimension, RowPredicateSummary::Filtered)
}

fn bound_with(
    generation: u128,
    dimension: Option<usize>,
    predicate: RowPredicateSummary,
) -> BoundQuery {
    let namespace = NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap();
    let identity = SpaceIdentity::new(
        namespace,
        SpaceId(Uuid::from_u128(2)),
        Uuid::from_u128(generation),
    )
    .unwrap();
    BoundQuery::new(
        QueryScope::from_authorized(identity),
        Some("cue"),
        dimension,
        predicate,
        3,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap()
}

fn lexical(bound: &BoundQuery) -> LogicalPlan {
    LogicalPlan::LexicalTopK(LexicalTopK::new(bound, 12).unwrap())
}

fn recall(bound: &BoundQuery, include_edges: bool) -> LogicalPlan {
    let mut lanes = Vec::new();
    if let Some(dimension) = bound.vector_dimension() {
        let vector = LogicalPlan::AnnTopK(AnnTopK::new(bound, dimension, 12).unwrap());
        lanes.push(LogicalPlan::Filter(
            Filter::new(vector, bound.row_predicate()).unwrap(),
        ));
    }
    lanes.push(LogicalPlan::Filter(
        Filter::new(lexical(bound), bound.row_predicate()).unwrap(),
    ));
    let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(fused, bound.limit().get()).unwrap());
    LogicalPlan::Hydrate(Hydrate::new(limited, include_edges).unwrap())
}

/// The fusion of the unfiltered vector and lexical lanes a graph lane seeds from.
fn seeds(bound: &BoundQuery) -> LogicalPlan {
    let mut lanes = Vec::new();
    if let Some(dimension) = bound.vector_dimension() {
        lanes.push(LogicalPlan::AnnTopK(
            AnnTopK::new(bound, dimension, 12).unwrap(),
        ));
    }
    lanes.push(lexical(bound));
    LogicalPlan::Fuse(Fuse::new(lanes).unwrap())
}

fn unary(plan: &PhysicalPlan, operator: UnaryOperator) -> &PhysicalPlan {
    let PhysicalPlan::Unary(node) = plan else {
        panic!("expected {operator:?}, got {plan:?}");
    };
    assert_eq!(node.operator(), operator);
    node.input()
}

fn access(plan: &PhysicalPlan, strategy: AccessStrategy) {
    let PhysicalPlan::Access(node) = plan else {
        panic!("expected {strategy:?}, got {plan:?}");
    };
    assert_eq!(node.strategy(), strategy);
}

fn unary_budget(plan: &PhysicalPlan, operator: UnaryOperator) -> OperatorBudget {
    let PhysicalPlan::Unary(node) = plan else {
        panic!("expected {operator:?}, got {plan:?}");
    };
    assert_eq!(node.operator(), operator);
    plan.budget()
}

fn visit(plan: &PhysicalPlan, check: &mut impl FnMut(&PhysicalPlan)) {
    check(plan);
    match plan {
        PhysicalPlan::Access(_) | PhysicalPlan::Rows(_) => {}
        PhysicalPlan::Unary(node) => visit(node.input(), check),
        PhysicalPlan::Fuse(node) => {
            for input in node.inputs() {
                visit(input, check);
            }
        }
    }
}

#[test]
fn lowering_reads_no_inventory() {
    let source = include_str!("lower.rs");
    for inventory_api in [
        "RecallSlotInput",
        "SlotInventory",
        "ScopedRecallInventory",
        "ResidentRecallRead",
        "with_inventory",
        "RecallSlots",
    ] {
        assert!(!source.contains(inventory_api), "{inventory_api}");
    }
}

#[test]
fn a_ranked_recall_plans_its_binding_and_reverse_reserve_without_binding() {
    let query = bound(3, None);
    let logical = recall(&query, false);
    let request = SlotRequest::new(query.scope(), "cue", ReadInstant::at_unix_nanos(1));
    let estimate = Some(Duration::from_micros(5));
    let config = PlannerConfig::default();
    let reserve = ReverseWorkBudget::reserve();

    for (claims, reverse) in [
        (5, ReverseReserve::Reserved(reserve)),
        (0, ReverseReserve::None),
    ] {
        let stats = SpaceStats::observed(
            SpaceCounts::new(10, 0, 0, claims).unwrap(),
            LexicalState::Ready,
            VectorResidency::OnDisk,
            Lsn(1),
            1,
        )
        .unwrap();
        let context = SpacePlanContext::new(&config, stats, recall_envelope());
        let planned = PhysicalPlan::lower_exact_recall_planned_with_slots(
            &query,
            &logical,
            None,
            &context,
            request.clone(),
            estimate,
        )
        .unwrap();
        let ranked = planned.ranked_plan().unwrap();
        assert_eq!(
            ranked.binding(),
            &SlotBindingPlan::unbound(request.clone(), estimate)
        );
        assert_eq!(ranked.reverse(), reverse);
        let mut lexical_candidates = None;
        visit(planned.plan().pipeline().unwrap(), &mut |node| {
            if let PhysicalPlan::Access(leaf) = node {
                if leaf.strategy() == AccessStrategy::GenerationPostings {
                    lexical_candidates = Some(node.budget().candidates());
                }
            }
        });
        assert_eq!(
            lexical_candidates,
            Some(LEXICAL_CANDIDATES - reverse.budget().candidates())
        );

        let without_request =
            PhysicalPlan::lower_exact_recall_planned(&query, &logical, None, &context).unwrap();
        let ranked = without_request.ranked_plan().unwrap();
        assert_eq!(ranked.binding(), &SlotBindingPlan::NoCue);
        assert_eq!(ranked.reverse(), ReverseReserve::None);

        let other_scope = bound(4, None).scope();
        let other_request = SlotRequest::new(other_scope, "cue", ReadInstant::at_unix_nanos(1));
        assert_eq!(
            PhysicalPlan::lower_exact_recall_planned_with_slots(
                &query,
                &logical,
                None,
                &context,
                other_request,
                estimate,
            ),
            Err(ExactRecallLoweringError::Physical(
                PhysicalPlanError::ScopeMismatch
            ))
        );
    }
}

#[test]
fn a_recall_without_a_cue_plans_no_binding() {
    let query = BoundQuery::new(
        bound(3, None).scope(),
        None,
        Some(384),
        RowPredicateSummary::Filtered,
        3,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap();
    let lane = LogicalPlan::AnnTopK(AnnTopK::new(&query, 384, 12).unwrap());
    let logical = hydrate_ranked(&query, lane);
    let request = SlotRequest::new(query.scope(), "", ReadInstant::at_unix_nanos(1));
    let config = PlannerConfig::default();
    let context = SpacePlanContext::new(&config, SpaceStats::unknown(), recall_envelope());
    let planned = PhysicalPlan::lower_exact_recall_planned_with_slots(
        &query, &logical, None, &context, request, None,
    )
    .unwrap();

    let binding = planned.ranked_plan().unwrap().binding();
    assert_eq!(binding, &SlotBindingPlan::NoCue);
    assert_eq!(binding.probes(), 0);
}

#[test]
fn exact_recall_lowers_to_current_pipeline() {
    let bound = bound(3, Some(384));
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, true)).unwrap();
    let physical = outcome.pipeline().unwrap();
    let limited = unary(
        physical,
        UnaryOperator::Hydrate {
            include_edges: true,
        },
    );
    let PhysicalPlan::Fuse(fuse) = unary(limited, UnaryOperator::Limit(bound.limit())) else {
        panic!("expected two-lane fusion");
    };
    assert_eq!(fuse.rrf_k().get(), DEFAULT_K);
    let [vector, lexical] = fuse.inputs() else {
        panic!("expected two lanes")
    };
    let filter = UnaryOperator::Filter(bound.row_predicate());
    access(
        unary(vector, filter),
        AccessStrategy::Vector(VectorAccess::unplanned()),
    );
    access(unary(lexical, filter), AccessStrategy::GenerationPostings);
}

#[test]
fn lowering_preserves_scope_on_every_leaf() {
    let authorized = bound(3, Some(384));
    let other_generation = bound(4, Some(384));
    let logical = recall(&authorized, true);
    let outcome = PhysicalPlan::lower_exact_recall(&authorized, &logical).unwrap();
    let physical = outcome.pipeline().unwrap();

    let mut leaves = 0;
    visit(physical, &mut |node| {
        if let PhysicalPlan::Access(_) = node {
            assert_eq!(node.scope(), authorized.scope());
            leaves += 1;
        }
    });
    assert_eq!(leaves, 2);
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&other_generation, &logical),
        Err(ExactRecallLoweringError::Physical(
            PhysicalPlanError::ScopeMismatch
        ))
    );
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound(3, None), &logical),
        Err(ExactRecallLoweringError::VectorDimensionMismatch)
    );
}

#[test]
fn lowering_builds_graph_overlay_lanes() {
    let bound = bound(3, None);
    let graph = LogicalPlan::GraphExpand(GraphExpand::new(seeds(&bound), 1, 1).unwrap());
    let overlay = LogicalPlan::TxnOverlay(TxnOverlay::new(lexical(&bound)).unwrap());

    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound, &hydrate_ranked(&bound, graph)),
        Err(ExactRecallLoweringError::InvalidShape {
            operator: "GraphExpand",
            cause: UnsupportedShape::GraphInputNotDirectLanes,
        })
    );

    let overlay_outcome =
        PhysicalPlan::lower_exact_recall(&bound, &hydrate_ranked(&bound, overlay)).unwrap();
    let overlay_plan = overlay_outcome.pipeline().unwrap();
    let overlay_ranked = unary(
        unary(
            overlay_plan,
            UnaryOperator::Hydrate {
                include_edges: true,
            },
        ),
        UnaryOperator::Limit(bound.limit()),
    );
    let overlay_node = unary(overlay_ranked, UnaryOperator::TxnOverlay);
    assert_eq!(
        unary_budget(overlay_ranked, UnaryOperator::TxnOverlay).candidates(),
        TXN_OVERLAY_ENTRIES as u64
    );
    let overlay_lane = unary(overlay_node, UnaryOperator::SingleLaneRrf { rrf_k: RRF_K });
    access(overlay_lane, AccessStrategy::GenerationPostings);
}

#[test]
fn lowering_fuses_three_ranked_lanes() {
    let bound = bound(3, Some(384));
    let graph = LogicalPlan::GraphExpand(GraphExpand::new(seeds(&bound), 1, 1).unwrap());
    let vector = LogicalPlan::AnnTopK(AnnTopK::new(&bound, 384, 12).unwrap());
    let lanes = vec![vector, lexical(&bound), graph];
    let logical = hydrate_ranked(&bound, LogicalPlan::Fuse(Fuse::new(lanes).unwrap()));
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &logical).unwrap();
    let plan = outcome.pipeline().unwrap();
    let ranked = unary(
        unary(
            plan,
            UnaryOperator::Hydrate {
                include_edges: true,
            },
        ),
        UnaryOperator::Limit(bound.limit()),
    );
    let PhysicalPlan::Fuse(fuse) = ranked else {
        panic!("expected four-lane fusion");
    };
    assert_eq!(fuse.inputs().len(), 3);
    assert_eq!(fuse.rrf_k().get(), DEFAULT_K);
    let [vector, lexical_lane, graph_lane] = fuse.inputs() else {
        panic!("expected three lanes");
    };
    access(vector, AccessStrategy::Vector(VectorAccess::unplanned()));
    access(lexical_lane, AccessStrategy::GenerationPostings);
    access(graph_lane, AccessStrategy::Graph);

    let graph = LogicalPlan::GraphExpand(GraphExpand::new(seeds(&bound), 1, 1).unwrap());
    let overlay_fuse = LogicalPlan::Fuse(
        Fuse::new(vec![
            LogicalPlan::AnnTopK(AnnTopK::new(&bound, 384, 12).unwrap()),
            lexical(&bound),
            graph,
        ])
        .unwrap(),
    );
    let overlay = LogicalPlan::TxnOverlay(TxnOverlay::new(overlay_fuse).unwrap());
    let overlay_logical = hydrate_ranked(&bound, overlay);
    let overlay_outcome = PhysicalPlan::lower_exact_recall(&bound, &overlay_logical).unwrap();
    let overlay_plan = overlay_outcome.pipeline().unwrap();
    let ranked = unary(
        unary(
            overlay_plan,
            UnaryOperator::Hydrate {
                include_edges: true,
            },
        ),
        UnaryOperator::Limit(bound.limit()),
    );
    let overlay_node = unary(ranked, UnaryOperator::TxnOverlay);
    let PhysicalPlan::Fuse(fuse) = overlay_node else {
        panic!("expected overlay over three-lane fusion");
    };
    assert_eq!(fuse.inputs().len(), 3);
    assert_eq!(fuse.rrf_k().get(), DEFAULT_K);
    assert_eq!(
        unary_budget(ranked, UnaryOperator::TxnOverlay).candidates(),
        TXN_OVERLAY_ENTRIES as u64
    );
}

#[test]
fn lowered_budget_matches_resident_limits() {
    let bound = bound(3, Some(384));
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, true)).unwrap();
    let physical = outcome.pipeline().unwrap();
    assert_eq!(
        physical.budget(),
        OperatorBudget::new(3, 3, 8 * 1024 * 1024, 4096)
    );
    let limited = unary(
        physical,
        UnaryOperator::Hydrate {
            include_edges: true,
        },
    );
    assert_eq!(limited.budget(), OperatorBudget::new(0, 3, 0, 0));
    let fused = unary(limited, UnaryOperator::Limit(bound.limit()));
    assert_eq!(
        fused.budget(),
        OperatorBudget::new(0, VECTOR_CANDIDATES + LEXICAL_CANDIDATES, 0, 0)
    );
    let PhysicalPlan::Fuse(fuse) = fused else {
        panic!("expected two-lane fusion");
    };
    let [vector, lexical] = fuse.inputs() else {
        panic!("expected two lanes")
    };
    let filter = UnaryOperator::Filter(bound.row_predicate());
    for (filtered, strategy, budget) in [
        (
            vector,
            AccessStrategy::Vector(VectorAccess::unplanned()),
            OperatorBudget::new(0, VECTOR_CANDIDATES, 0, 0),
        ),
        (
            lexical,
            AccessStrategy::GenerationPostings,
            OperatorBudget::new(u64::MAX, 65_536, 0, 0),
        ),
    ] {
        assert_eq!(filtered.budget(), budget);
        let leaf = unary(filtered, filter);
        assert_eq!(leaf.budget(), budget);
        access(leaf, strategy);
    }
}

#[test]
fn cue_only_recall_omits_vector_lane() {
    let bound = bound(3, None);
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, false)).unwrap();
    let physical = outcome.pipeline().unwrap();
    let limited = unary(
        physical,
        UnaryOperator::Hydrate {
            include_edges: false,
        },
    );
    let ranked = unary(limited, UnaryOperator::Limit(bound.limit()));
    let filtered = unary(ranked, UnaryOperator::SingleLaneRrf { rrf_k: RRF_K });
    access(
        unary(filtered, UnaryOperator::Filter(bound.row_predicate())),
        AccessStrategy::GenerationPostings,
    );

    let no_cue = BoundQuery::new(
        bound.scope(),
        None,
        None,
        bound.row_predicate(),
        bound.limit().get(),
        bound.deadline(),
    )
    .unwrap();
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&no_cue, &recall(&bound, false)),
        Err(ExactRecallLoweringError::MissingCue)
    );
}

#[test]
fn rewritten_k_preserves_complete_exact_recall_lanes() {
    let bound = bound(3, Some(384));
    let logical = recall(&bound, true);
    let original = PhysicalPlan::lower_exact_recall(&bound, &logical).unwrap();
    let rewritten = logical.rewrite(NonZeroUsize::new(2).unwrap());
    let lowered = PhysicalPlan::lower_exact_recall(&bound, &rewritten).unwrap();
    assert_eq!(lowered, original);
}

fn hydrate_ranked(bound: &BoundQuery, ranked: LogicalPlan) -> LogicalPlan {
    let limited = LogicalPlan::Limit(Limit::new(ranked, bound.limit().get()).unwrap());
    LogicalPlan::Hydrate(Hydrate::new(limited, true).unwrap())
}

#[test]
fn rewritten_pruned_recall_preserves_surviving_lane_ranking() {
    let authorized = bound(3, Some(384));
    let contradictory = RowPredicateSummary::Contradictory;
    let filtered = authorized.row_predicate();
    let rewritten_recall = |vector_predicate, lexical_predicate| {
        let vector = LogicalPlan::AnnTopK(AnnTopK::new(&authorized, 384, 12).unwrap());
        let lanes = vec![
            LogicalPlan::Filter(Filter::new(vector, vector_predicate).unwrap()),
            LogicalPlan::Filter(Filter::new(lexical(&authorized), lexical_predicate).unwrap()),
        ];
        let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
        hydrate_ranked(&authorized, fused).rewrite(NonZeroUsize::new(2).unwrap())
    };

    let empty = rewritten_recall(contradictory, contradictory);
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&authorized, &empty),
        Ok(ExactRecallPlan::Empty(authorized.scope()))
    );
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound(4, Some(384)), &empty),
        Err(ExactRecallLoweringError::Physical(
            PhysicalPlanError::ScopeMismatch
        ))
    );
    let fused_empty = LogicalPlan::Fuse(Fuse::new(vec![empty]).unwrap());
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&authorized, &hydrate_ranked(&authorized, fused_empty)),
        Ok(ExactRecallPlan::Empty(authorized.scope()))
    );

    for (logical, strategy, candidates, has_filter) in [
        (
            rewritten_recall(contradictory, filtered),
            AccessStrategy::GenerationPostings,
            LEXICAL_CANDIDATES,
            true,
        ),
        (
            rewritten_recall(filtered, contradictory),
            AccessStrategy::Vector(VectorAccess::unplanned()),
            VECTOR_CANDIDATES,
            true,
        ),
        (
            hydrate_ranked(&authorized, lexical(&authorized)),
            AccessStrategy::GenerationPostings,
            LEXICAL_CANDIDATES,
            false,
        ),
    ] {
        let outcome = PhysicalPlan::lower_exact_recall(&authorized, &logical).unwrap();
        assert_eq!(outcome.scope(), authorized.scope());
        let plan = outcome.pipeline().unwrap();
        let limited = unary(
            plan,
            UnaryOperator::Hydrate {
                include_edges: true,
            },
        );
        let ranked = unary(limited, UnaryOperator::Limit(authorized.limit()));
        assert_eq!(ranked.budget(), OperatorBudget::new(0, candidates, 0, 0));
        let lane = unary(ranked, UnaryOperator::SingleLaneRrf { rrf_k: RRF_K });
        let leaf = if has_filter {
            unary(lane, UnaryOperator::Filter(filtered))
        } else {
            lane
        };
        access(leaf, strategy);
    }
}

#[test]
fn lowering_unsupported_shape_keeps_cause() {
    let bound = bound(3, Some(384));
    let fused = || LogicalPlan::Fuse(Fuse::new(vec![lexical(&bound)]).unwrap());
    for (operator, logical, expected_cause) in [
        (
            "LexicalTopK",
            lexical(&bound),
            UnsupportedShape::ExpectedHydrate,
        ),
        (
            "Limit",
            LogicalPlan::Limit(Limit::new(lexical(&bound), bound.limit().get()).unwrap()),
            UnsupportedShape::ExpectedHydrate,
        ),
        (
            "LexicalTopK",
            LogicalPlan::Hydrate(Hydrate::new(lexical(&bound), false).unwrap()),
            UnsupportedShape::ExpectedLimit,
        ),
        (
            "Fuse",
            hydrate_ranked(&bound, LogicalPlan::Fuse(Fuse::new(vec![fused()]).unwrap())),
            UnsupportedShape::NotARetrievalLane,
        ),
    ] {
        let Err(ExactRecallLoweringError::InvalidShape {
            operator: actual_operator,
            cause,
        }) = PhysicalPlan::lower_exact_recall(&bound, &logical)
        else {
            panic!("expected InvalidShape with cause");
        };
        assert_eq!(actual_operator, operator);
        assert_eq!(cause, expected_cause);
    }
    let overlay_in_fuse = LogicalPlan::Fuse(
        Fuse::new(vec![
            lexical(&bound),
            LogicalPlan::TxnOverlay(TxnOverlay::new(lexical(&bound)).unwrap()),
        ])
        .unwrap(),
    );
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound, &hydrate_ranked(&bound, overlay_in_fuse)),
        Err(ExactRecallLoweringError::InvalidShape {
            operator: "TxnOverlay",
            cause: UnsupportedShape::OverlayInsideLane,
        })
    );
    let duplicate = LogicalPlan::Fuse(Fuse::new(vec![lexical(&bound), lexical(&bound)]).unwrap());
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound, &hydrate_ranked(&bound, duplicate)),
        Err(ExactRecallLoweringError::InvalidFusionInputs)
    );
}

fn declared_cell() -> ClaimCell {
    ClaimCell::new([7; 16], "ns:name").unwrap()
}

#[test]
fn lowering_keeps_claim_lane_outside_fusion() {
    let bound = bound(3, Some(384));
    let claim = ClaimLookup::new(&bound, declared_cell()).unwrap();
    let graph = LogicalPlan::GraphExpand(GraphExpand::new(seeds(&bound), 1, 1).unwrap());
    let lanes = vec![
        LogicalPlan::AnnTopK(AnnTopK::new(&bound, 384, 12).unwrap()),
        lexical(&bound),
        graph,
    ];
    let logical = hydrate_ranked(&bound, LogicalPlan::Fuse(Fuse::new(lanes).unwrap()));

    let plain = PhysicalPlan::lower_exact_recall(&bound, &logical).unwrap();
    let claimed =
        PhysicalPlan::lower_exact_recall_with_claims(&bound, &logical, Some(&claim)).unwrap();
    assert_eq!(claimed.pipeline(), plain.pipeline());
    let mut strategies = Vec::new();
    visit(claimed.pipeline().unwrap(), &mut |node| {
        if let PhysicalPlan::Access(access) = node {
            strategies.push(access.strategy());
        }
    });
    assert_eq!(strategies.len(), 3);
    assert!(!strategies.contains(&AccessStrategy::Claim));

    let lane = claimed.claim().expect("claim lane beside the pipeline");
    access(lane.leaf(), AccessStrategy::Claim);
    assert_eq!(lane.cell(), &declared_cell());
    assert_eq!(lane.row_limit(), CLAIM_ROWS as u64);
    assert_eq!(lane.leaf().scope(), bound.scope());

    let pruned = hydrate_ranked(
        &bound,
        LogicalPlan::Filter(
            Filter::new(lexical(&bound), RowPredicateSummary::Contradictory).unwrap(),
        ),
    )
    .rewrite(NonZeroUsize::new(2).unwrap());
    let only = PhysicalPlan::lower_exact_recall_with_claims(&bound, &pruned, Some(&claim)).unwrap();
    assert!(only.pipeline().is_none());
    assert_eq!(only.claim().unwrap().cell(), &declared_cell());

    let in_fusion = Fuse::new(vec![
        lexical(&bound),
        LogicalPlan::ClaimLookup(ClaimLookup::new(&bound, declared_cell()).unwrap()),
    ]);
    assert_eq!(
        in_fusion,
        Err(crate::query::logical::LogicalPlanError::IncompatibleInput { operator: "Fuse" })
    );
}

fn graph_recall(bound: &BoundQuery, graph_seeds: LogicalPlan, fanout: usize) -> LogicalPlan {
    let graph = LogicalPlan::GraphExpand(GraphExpand::new(graph_seeds, 1, fanout).unwrap());
    let lanes = vec![
        LogicalPlan::AnnTopK(AnnTopK::new(bound, 384, 12).unwrap()),
        lexical(bound),
        graph,
    ];
    hydrate_ranked(bound, LogicalPlan::Fuse(Fuse::new(lanes).unwrap()))
}

fn graph_leaf_budget(plan: &ExactRecallPlan) -> OperatorBudget {
    let mut budget = None;
    visit(plan.pipeline().unwrap(), &mut |node| {
        if let PhysicalPlan::Access(access) = node {
            if access.strategy() == AccessStrategy::Graph {
                budget = Some(node.budget());
            }
        }
    });
    budget.expect("graph access leaf")
}

#[test]
fn graph_leaf_budget_carries_node_fanout() {
    let bound = bound(3, Some(384));
    for fanout in [1, GRAPH_FANOUT] {
        let outcome =
            PhysicalPlan::lower_exact_recall(&bound, &graph_recall(&bound, seeds(&bound), fanout))
                .unwrap();
        let budget = graph_leaf_budget(&outcome);
        assert_eq!(budget.fanout(), fanout as u64);
        assert_eq!(budget.rows(), GRAPH_EDGE_ENTRIES as u64);
        assert_eq!(budget.candidates(), GRAPH_EDGE_ENTRIES as u64);
    }

    let logical = graph_recall(&bound, seeds(&bound), 1);
    let rewritten = logical.rewrite(NonZeroUsize::new(2).unwrap());
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &rewritten).unwrap();
    assert_eq!(graph_leaf_budget(&outcome).fanout(), 1);
}

#[test]
fn graph_seeds_must_be_the_sibling_direct_lanes() {
    let bound = bound(3, Some(384));
    let vector = || LogicalPlan::AnnTopK(AnnTopK::new(&bound, 384, 12).unwrap());
    let reordered = LogicalPlan::Fuse(Fuse::new(vec![lexical(&bound), vector()]).unwrap());
    assert!(PhysicalPlan::lower_exact_recall(&bound, &graph_recall(&bound, reordered, 1)).is_ok());

    let filtered = || {
        vec![
            LogicalPlan::Filter(Filter::new(vector(), RowPredicateSummary::Filtered).unwrap()),
            LogicalPlan::Filter(
                Filter::new(lexical(&bound), RowPredicateSummary::Filtered).unwrap(),
            ),
        ]
    };
    let graph_seeds = LogicalPlan::Fuse(Fuse::new(filtered()).unwrap());
    let mut lanes = filtered();
    lanes.push(LogicalPlan::GraphExpand(
        GraphExpand::new(graph_seeds, 1, GRAPH_FANOUT).unwrap(),
    ));
    let production = hydrate_ranked(&bound, LogicalPlan::Fuse(Fuse::new(lanes).unwrap()));
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &production).unwrap();
    assert_eq!(graph_leaf_budget(&outcome).fanout(), GRAPH_FANOUT as u64);

    let mismatched = [
        lexical(&bound),
        LogicalPlan::Fuse(Fuse::new(vec![vector()]).unwrap()),
        LogicalPlan::Fuse(Fuse::new(vec![lexical(&bound), lexical(&bound), vector()]).unwrap()),
        LogicalPlan::Fuse(
            Fuse::new(vec![
                vector(),
                LogicalPlan::Filter(
                    Filter::new(lexical(&bound), RowPredicateSummary::Filtered).unwrap(),
                ),
            ])
            .unwrap(),
        ),
    ];
    for graph_seeds in mismatched {
        assert_eq!(
            PhysicalPlan::lower_exact_recall(&bound, &graph_recall(&bound, graph_seeds, 1)),
            Err(ExactRecallLoweringError::InvalidShape {
                operator: "GraphExpand",
                cause: UnsupportedShape::GraphInputNotDirectLanes,
            })
        );
    }
}

fn recall_envelope() -> QueryBudget {
    EXACT_RECALL_BUDGET
}

fn observed(rows: u64, vector_rows: u64, lexical: LexicalState) -> SpaceStats {
    SpaceStats::observed(
        SpaceCounts::new(rows, vector_rows, 0, 0).unwrap(),
        lexical,
        VectorResidency::OnDisk,
        Lsn(1),
        1,
    )
    .unwrap()
}

fn planned(
    bound: &BoundQuery,
    logical: &LogicalPlan,
    claim: Option<&ClaimLookup>,
    stats: SpaceStats,
) -> Result<ExactRecallPlan, ExactRecallLoweringError> {
    let config = PlannerConfig::default();
    let context = SpacePlanContext::new(&config, stats, recall_envelope());
    PhysicalPlan::lower_exact_recall_planned(bound, logical, claim, &context)
        .map(|planned| planned.into_plan())
}

fn leaf_estimates(plan: &PhysicalPlan) -> Vec<(AccessStrategy, Estimate)> {
    let mut leaves = Vec::new();
    visit(plan, &mut |node| {
        if let PhysicalPlan::Access(access) = node {
            leaves.push((access.strategy(), node.estimate()));
        }
    });
    leaves
}

/// Planning reads the space's statistics as values only, so lowering a recall over a
/// million rows takes no longer than the slowest of the same plans over a thousand.
#[test]
fn planning_time_does_not_grow_with_the_space_row_count() {
    use std::time::Instant;
    // Odd, so the median is one observed plan; large enough that the thousand-row run's
    // slowest plan covers scheduler noise on the test host.
    const SAMPLES: usize = 1001;
    let bound = bound(3, Some(384));
    let logical = recall(&bound, true);
    let stats = |rows: u64| {
        observed(rows, rows, LexicalState::Ready).with_vector_access(VectorAccessStats::new(
            AnnState::Ready {
                nodes: rows,
                tombstoned: 0,
            },
            VectorCosts::new(
                Some(Duration::from_micros(1)),
                Some(Duration::from_millis(1)),
                Some(Duration::from_millis(1)),
            ),
            Duration::from_secs(30),
            NonZeroUsize::new(64).unwrap(),
        ))
    };
    let time = |rows: u64| {
        let mut samples: Vec<Duration> = (0..SAMPLES)
            .map(|_| {
                let stats = stats(rows);
                let started = Instant::now();
                let plan = planned(&bound, &logical, None, stats).unwrap();
                let elapsed = started.elapsed();
                std::hint::black_box(plan);
                elapsed
            })
            .collect();
        samples.sort_unstable();
        samples
    };
    time(1_000);
    let small = time(1_000);
    let large = time(1_000_000);
    let slowest_small = *small.last().unwrap();
    let median_large = large[SAMPLES / 2];
    assert!(
        median_large <= slowest_small,
        "planning over 1M rows (median {median_large:?}) is slower than the slowest plan over 1k rows ({slowest_small:?})"
    );
}

#[test]
fn a_space_past_any_row_count_lowers_a_vector_lane() {
    let bound = bound(3, Some(384));
    let claim = ClaimLookup::new(&bound, declared_cell()).unwrap();
    let limit = bound.limit();
    let exact_row = Duration::from_micros(1);
    let stats = VectorAccessStats::new(
        AnnState::Absent,
        VectorCosts::new(Some(exact_row), None, None),
        Duration::from_millis(50),
        NonZeroUsize::MIN,
    );
    for rows in [0, 10, LEXICAL_CANDIDATES + 1, u64::from(u32::MAX), u64::MAX] {
        for logical in [
            recall(&bound, true),
            graph_recall(&bound, seeds(&bound), 1),
            hydrate_ranked(
                &bound,
                LogicalPlan::AnnTopK(AnnTopK::new(&bound, 384, 12).unwrap()),
            ),
        ] {
            for claim in [None, Some(&claim)] {
                let unplanned = planned(
                    &bound,
                    &logical,
                    claim,
                    observed(rows, rows, LexicalState::Ready),
                )
                .unwrap();
                assert_eq!(
                    vector_leaf(unplanned.pipeline().unwrap()),
                    (VectorAccess::unplanned(), Estimate::Estimated(rows))
                );
                let with_access =
                    observed(rows, rows, LexicalState::Ready).with_vector_access(stats);
                let chosen = planned(&bound, &logical, claim, with_access).unwrap();
                assert_eq!(
                    vector_leaf(chosen.pipeline().unwrap()),
                    (
                        VectorAccess::plan(rows, &stats.for_filtered_read(), limit),
                        Estimate::Estimated(rows)
                    )
                );
            }
        }
    }
}

proptest::proptest! {
    /// Unfiltered reads can probe a ready index. A filtered recall without counted matches
    /// scans every row and applies the predicate to the results.
    #[test]
    fn only_an_unfiltered_recall_probes_the_index(
        rows in 1_000u64..100_000_000,
        dead in 0u64..1_000,
    ) {
        let stats = VectorAccessStats::new(
            AnnState::Ready { nodes: rows, tombstoned: dead.min(rows - 1) },
            VectorCosts::new(
                Some(Duration::from_micros(5)),
                Some(Duration::from_micros(500)),
                Some(Duration::from_millis(5)),
            ),
            Duration::from_secs(30),
            NonZeroUsize::new(64).unwrap(),
        );
        for (predicate, probes) in [
            (RowPredicateSummary::Unfiltered, true),
            (RowPredicateSummary::Filtered, false),
        ] {
            let bound = bound_with(3, Some(384), predicate);
            let lane = LogicalPlan::AnnTopK(AnnTopK::new(&bound, 384, 12).unwrap());
            let plan = planned(
                &bound,
                &hydrate_ranked(&bound, lane),
                None,
                observed(rows, rows, LexicalState::Ready).with_vector_access(stats),
            )
            .unwrap();
            let (access, _) = vector_leaf(plan.pipeline().unwrap());
            let regime = if probes { VectorRegime::Unfiltered } else { VectorRegime::ScanFiltered };
            proptest::prop_assert_eq!(access.regime(), regime);
            proptest::prop_assert_eq!(
                matches!(access.path(), VectorPath::Ann { .. }),
                probes,
                "{:?}",
                predicate
            );
        }
    }
}

#[test]
fn a_filtered_recall_with_counted_matches_plans_by_selectivity() {
    let bound = bound(3, Some(384));
    let lane = LogicalPlan::AnnTopK(AnnTopK::new(&bound, 384, 12).unwrap());
    let logical = hydrate_ranked(&bound, lane);
    let row = Duration::from_micros(1);
    let beam = bound.limit();
    // A probe costs one row read per beam candidate. With twice as many rows as beam
    // candidates, a single match is cheapest to enumerate; admitting all rows favors ANN.
    let rows = 2 * beam.get() as u64;
    let stats = VectorAccessStats::new(
        AnnState::Ready {
            nodes: rows,
            tombstoned: 0,
        },
        VectorCosts::new(Some(row), None, None),
        Duration::from_secs(1),
        beam,
    );
    let access = |count| {
        let counted = stats.with_admitted(AdmittedRows::Filtered {
            matches: PredicateMatches::exactly(count),
            tombstones: false,
        });
        let plan = planned(
            &bound,
            &logical,
            None,
            observed(rows, rows, LexicalState::Ready).with_vector_access(counted),
        )
        .unwrap();
        vector_leaf(plan.pipeline().unwrap()).0
    };
    assert_eq!(access(1).regime(), VectorRegime::OverMatches { matches: 1 });
    assert_eq!(access(rows).path(), VectorPath::Ann { ef: beam });
    assert_eq!(
        access(rows).regime(),
        VectorRegime::Deepened { extra_round: false }
    );
}

#[test]
fn a_vector_lane_without_known_rows_is_unplanned() {
    let bound = bound(3, Some(384));
    let plan = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, true)).unwrap();
    assert_eq!(
        vector_leaf(plan.pipeline().unwrap()),
        (VectorAccess::unplanned(), Estimate::Unknown)
    );
}

#[test]
fn lowering_estimates_preserve_the_index_publication_frontier() {
    let bound = bound_with(3, Some(384), RowPredicateSummary::Unfiltered);
    let limited = LogicalPlan::Limit(Limit::new(seeds(&bound), bound.limit().get()).unwrap());
    let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let rows = 100;
    let disk = SpaceCounts::new(rows, rows, 0, 0).unwrap();
    let retired = Lsn(4);
    let applied = Lsn(5);
    let access = VectorAccessStats::new(
        AnnState::Ready {
            nodes: rows,
            tombstoned: 0,
        },
        VectorCosts::new(
            Some(Duration::from_micros(1)),
            Some(Duration::from_nanos(1)),
            None,
        ),
        Duration::from_secs(1),
        NonZeroUsize::MIN,
    );
    let stats = |through| {
        SpaceStats::observed(
            disk.with_lexical_postings_estimate(PublishedCount::new(0, through)),
            LexicalState::Ready,
            VectorResidency::Resident {
                rows: 0,
                applied_lsn: through,
            },
            applied,
            0,
        )
        .unwrap()
        .with_vector_access(access)
    };
    let lagging = planned(&bound, &logical, None, stats(retired)).unwrap();
    let lagging = lagging.pipeline().unwrap();
    assert_eq!(
        vector_leaf(lagging),
        (VectorAccess::unplanned(), Estimate::Estimated(rows))
    );
    assert!(leaf_estimates(lagging).contains(&(
        AccessStrategy::GenerationPostings,
        Estimate::Estimated(rows)
    )));

    let current = planned(&bound, &logical, None, stats(applied)).unwrap();
    assert!(leaf_estimates(current.pipeline().unwrap())
        .contains(&(AccessStrategy::GenerationPostings, Estimate::Estimated(0))));
}

fn vector_leaf(plan: &PhysicalPlan) -> (VectorAccess, Estimate) {
    let vectors: Vec<_> = leaf_estimates(plan)
        .into_iter()
        .filter_map(|(strategy, estimate)| match strategy {
            AccessStrategy::Vector(access) => Some((access, estimate)),
            _ => None,
        })
        .collect();
    let [vector] = vectors.as_slice() else {
        panic!("expected one vector leaf, got {vectors:?}");
    };
    *vector
}

#[test]
fn planned_scan_leaves_estimate_from_the_published_counts() {
    let bound = bound(3, Some(384));
    for (rows, vector_rows) in [(0, 0), (10, 7), (1_000_009, 1_000_000)] {
        let plan = planned(
            &bound,
            &recall(&bound, true),
            None,
            observed(rows, vector_rows, LexicalState::Ready),
        )
        .unwrap();
        assert_eq!(
            leaf_estimates(plan.pipeline().unwrap()),
            vec![
                (
                    AccessStrategy::Vector(VectorAccess::unplanned()),
                    Estimate::Estimated(vector_rows)
                ),
                (
                    AccessStrategy::GenerationPostings,
                    Estimate::Estimated(rows.min(LEXICAL_CANDIDATES)),
                ),
            ]
        );
    }
    let huge = planned(
        &bound,
        &recall(&bound, true),
        None,
        observed(LEXICAL_CANDIDATES + 1, 1, LexicalState::Ready),
    )
    .unwrap();
    assert_eq!(
        leaf_estimates(huge.pipeline().unwrap())[1].1,
        Estimate::Estimated(LEXICAL_CANDIDATES)
    );
    let without_postings = planned(
        &bound,
        &recall(&bound, true),
        None,
        observed(10, 7, LexicalState::Absent),
    )
    .unwrap();
    assert_eq!(
        leaf_estimates(without_postings.pipeline().unwrap())[1].1,
        Estimate::Unknown
    );
}

#[test]
fn unknown_stats_lower_exactly_as_without_stats() {
    let cue_only = bound(4, None);
    let bound = bound(3, Some(384));
    let claim = ClaimLookup::new(&bound, declared_cell()).unwrap();
    let cases = [
        (&bound, recall(&bound, true), None),
        (&bound, recall(&bound, false), Some(&claim)),
        (&bound, graph_recall(&bound, seeds(&bound), 1), None),
        (&cue_only, recall(&cue_only, false), None),
    ];
    for (bound, logical, claim) in cases {
        let before = PhysicalPlan::lower_exact_recall_with_claims(bound, &logical, claim).unwrap();
        let unknown = planned(bound, &logical, claim, SpaceStats::unknown()).unwrap();
        assert_eq!(unknown, before);
        let no_stats = SpaceStats::unknown();
        assert_eq!(
            unknown.explain(bound.limit(), None, &no_stats),
            before.explain(bound.limit(), None, &no_stats)
        );
        let mut estimates = Vec::new();
        visit(unknown.pipeline().unwrap(), &mut |node| {
            estimates.push(node.estimate())
        });
        assert!(estimates
            .iter()
            .all(|estimate| *estimate == Estimate::Unknown));

        let known = planned(bound, &logical, claim, observed(10, 7, LexicalState::Ready)).unwrap();
        assert_ne!(known, before);
        let known_text = known
            .explain(bound.limit(), None, &no_stats)
            .replace("estimate=estimated(7)", "estimate=unknown")
            .replace("estimate=estimated(10)", "estimate=unknown")
            .replace("estimate=estimated(3)", "estimate=unknown");
        assert_eq!(known_text, before.explain(bound.limit(), None, &no_stats));
    }
}

#[test]
fn planned_limit_and_hydrate_estimate_the_rows_returned() {
    let bound = bound(3, Some(384));
    let limit = bound.limit().get() as u64;
    for (rows, returned) in [(0, 0), (limit - 1, limit - 1), (limit, limit), (10, limit)] {
        let plan = planned(
            &bound,
            &recall(&bound, true),
            None,
            observed(rows, rows, LexicalState::Ready),
        )
        .unwrap();
        let hydrate = plan.pipeline().unwrap();
        let PhysicalPlan::Unary(hydrate_node) = hydrate else {
            panic!("exact recall is rooted at Hydrate");
        };
        assert!(matches!(
            hydrate_node.operator(),
            UnaryOperator::Hydrate { .. }
        ));
        let PhysicalPlan::Unary(limit_node) = hydrate_node.input() else {
            panic!("Hydrate consumes Limit");
        };
        assert!(matches!(limit_node.operator(), UnaryOperator::Limit(_)));
        assert_eq!(
            hydrate.estimate(),
            Estimate::Estimated(returned),
            "rows={rows}"
        );
        assert_eq!(
            hydrate_node.input().estimate(),
            Estimate::Estimated(returned),
            "rows={rows}"
        );
    }
}

#[test]
fn planned_lowering_stores_the_admitted_estimate() {
    let bound = bound(3, Some(384));
    let config = PlannerConfig::default();
    for stats in [
        SpaceStats::unknown(),
        observed(1_000, 1_000, LexicalState::Ready),
    ] {
        let context = SpacePlanContext::new(&config, stats, recall_envelope());
        let planned =
            PhysicalPlan::lower_exact_recall_planned(&bound, &recall(&bound, true), None, &context)
                .unwrap();
        let recomputed = planned.plan().estimated_cost_ms(&stats, false);
        assert!(planned.estimated_cost_ms() > 0.0);
        assert!((planned.estimated_cost_ms() - recomputed).abs() < f32::EPSILON);
    }
}

#[test]
fn planned_lowering_refuses_plans_over_the_cost_budget() {
    let bound = bound(3, Some(384));
    let stats = observed(1_000_000, 1_000_000, LexicalState::Ready);
    let admitted_config = PlannerConfig::default();
    let admitted = SpacePlanContext::new(&admitted_config, stats, recall_envelope());
    let estimate =
        PhysicalPlan::lower_exact_recall_planned(&bound, &recall(&bound, true), None, &admitted)
            .unwrap()
            .estimated_cost_ms();
    for (budget_ms, refused) in [(estimate, false), (estimate - 0.5, true)] {
        let config = PlannerConfig {
            cost_budget_ms: budget_ms,
            ..PlannerConfig::default()
        };
        let context = SpacePlanContext::new(&config, stats, recall_envelope());
        let result =
            PhysicalPlan::lower_exact_recall_planned(&bound, &recall(&bound, true), None, &context);
        if refused {
            assert_eq!(
                result.unwrap_err(),
                ExactRecallLoweringError::Cost(PlanError::QueryTooExpensive {
                    estimated_ms: estimate,
                    budget_ms,
                })
            );
        } else {
            assert!(result.is_ok());
        }
    }
}

#[test]
fn planned_lexical_leaf_estimates_document_frequency() {
    let bound = bound(3, None);
    let stats = |counts| {
        SpaceStats::observed(
            counts,
            LexicalState::Ready,
            VectorResidency::OnDisk,
            Lsn(1),
            1,
        )
        .unwrap()
    };
    let counts = SpaceCounts::new(100_000, 0, 0, 0).unwrap();
    for (counts, expected) in [
        (counts, LEXICAL_CANDIDATES),
        (
            counts.with_lexical_postings_estimate(PublishedCount::new(40, Lsn(1))),
            40,
        ),
        (
            counts.with_lexical_postings_estimate(PublishedCount::new(
                LEXICAL_CANDIDATES + 1,
                Lsn(1),
            )),
            LEXICAL_CANDIDATES,
        ),
    ] {
        let plan = planned(&bound, &recall(&bound, false), None, stats(counts)).unwrap();
        assert_eq!(
            leaf_estimates(plan.pipeline().unwrap()),
            vec![(
                AccessStrategy::GenerationPostings,
                Estimate::Estimated(expected),
            )]
        );
    }
}

#[test]
fn statement_postings_are_planned_only_for_populated_spaces() {
    let bound = bound(3, None);
    for (claims, expected) in [(0, None), (1, Some(1)), (1000, Some(1000))] {
        let stats = SpaceStats::observed(
            SpaceCounts::new(5, 0, 0, claims).unwrap(),
            LexicalState::Ready,
            VectorResidency::OnDisk,
            Lsn(1),
            1,
        )
        .unwrap();
        let plan = planned(&bound, &recall(&bound, false), None, stats).unwrap();
        let mut statement_budget = None;
        visit(plan.pipeline().unwrap(), &mut |node| {
            if let PhysicalPlan::Access(access) = node {
                if access.strategy() == AccessStrategy::StatementPostings {
                    statement_budget = Some(node.budget().candidates());
                }
            }
        });
        assert_eq!(statement_budget, expected);
    }
}

mod costed_rows {
    use super::*;
    use brain_metadata::query_access::ReadWork;
    use brain_metadata::space_stats::{ObservedPrefixCount, PrefixCount, PrefixPublication};
    use brain_metadata::RecordStamp;

    const SEED: Var = Var(0);
    const FROM: Var = Var(1);
    const TO: Var = Var(2);
    const OUT: Var = Var(3);

    fn order(var: Var) -> SortKey {
        SortKey {
            var,
            direction: SortDirection::Ascending,
            nulls: NullOrder::Last,
        }
    }

    fn source(name: &str, slot: u32, fields: &[Var], keys: &[Var]) -> ReadSource {
        ReadSource::new(
            name,
            RelationOccurrence(slot),
            RowShape::new(
                fields
                    .iter()
                    .map(|&var| Field::required(var, ScalarType::Identity(IdentityType::Entity)))
                    .collect(),
            )
            .unwrap(),
            keys.iter().copied().map(order).collect(),
        )
        .unwrap()
    }

    fn point(id: u8) -> Scalar {
        let mut key = [0; 16];
        key[0] = id;
        Scalar::Identity(IdentityType::Entity, key)
    }

    fn scan(scope: QueryScope, source: ReadSource) -> RowPlan {
        RowPlan::new(scope, RowOperator::Scan(source), vec![]).unwrap()
    }

    fn same(var: Var, value: Scalar) -> Expr {
        Expr::Compare(
            Comparison::Equal,
            Operand::Field(var),
            Operand::Literal(value),
        )
    }

    fn filter(scope: QueryScope, expr: Expr, input: RowPlan) -> RowPlan {
        RowPlan::new(scope, RowOperator::Filter(expr), vec![input]).unwrap()
    }

    fn join(
        scope: QueryScope,
        left: RowPlan,
        right: RowPlan,
        left_key: Var,
        right_key: Var,
    ) -> RowPlan {
        RowPlan::new(
            scope,
            RowOperator::Join {
                kind: JoinKind::Inner,
                keys: Box::new([JoinKey {
                    left: left_key,
                    right: right_key,
                }]),
                residual: None,
            },
            vec![left, right],
        )
        .unwrap()
    }

    struct Inventory {
        scope: QueryScope,
        record: RecordStamp,
        indexes: [ReadSource; 2],
        forward: u64,
        reverse: u64,
        edges_per_key: u64,
    }

    impl RowStatistics for Inventory {
        fn scope(&self) -> QueryScope {
            self.scope
        }

        fn publication(&self) -> PrefixPublication {
            PrefixPublication {
                selected: Some(self.record),
                applied: Some(self.record),
            }
        }

        fn indexes(&self, source: &ReadSource) -> &[ReadSource] {
            if source.name() == "edges" {
                &self.indexes
            } else {
                &[]
            }
        }

        fn supports(&self, _: &ReadSource, _: RowAccessBounds<'_>) -> bool {
            true
        }

        fn next_key(&self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Option<Var> {
            let width = match seek {
                Some(SeekConstraint::Prefix(prefix)) => prefix.len(),
                _ => 0,
            };
            source.order().get(width).map(|key| key.var)
        }

        fn prefix(
            &self,
            source: &ReadSource,
            seek: Option<&SeekConstraint>,
            grant: &mut dyn ReadWork,
        ) -> Option<ObservedPrefixCount> {
            grant.charge().ok()?;
            let (postings, nonempty_children) = match (source.name(), seek) {
                ("by-from", Some(SeekConstraint::Prefix(_))) => (self.forward, 0),
                ("by-to", Some(SeekConstraint::Prefix(_))) => (self.reverse, 0),
                ("edges" | "by-from" | "by-to", None) => (1000, 1000 / self.edges_per_key),
                ("ids", Some(SeekConstraint::Prefix(_))) => (1, 0),
                ("large", None) => (500, 500),
                ("small", None) => (1, 1),
                ("medium", None) => (20, 20),
                _ => return None,
            };
            Some(ObservedPrefixCount::Exact(PrefixCount {
                postings,
                nonempty_children,
            }))
        }
    }

    fn inventory(scope: QueryScope, forward: u64, reverse: u64, edges_per_key: u64) -> Inventory {
        Inventory {
            scope,
            record: RecordStamp::new(1, 1, 0),
            indexes: [
                source("by-from", 1, &[FROM, TO], &[FROM]),
                source("by-to", 1, &[FROM, TO], &[TO]),
            ],
            forward,
            reverse,
            edges_per_key,
        }
    }

    fn lower(logical: &RowPlan, inventory: &Inventory, budget: OperatorBudget) -> PhysicalRowPlan {
        let PhysicalPlan::Rows(result) = PhysicalPlan::lower_rows(
            logical,
            Some(PinnedRowStats::new(inventory, inventory.publication())),
            QueryBudget::new(budget),
            Instant::now() + Duration::from_secs(15),
        )
        .unwrap() else {
            panic!("expected rows")
        };
        *result
    }

    #[test]
    fn reverse_and_split_require_a_bound_terminal_and_legal_order() {
        let scope = bound(3, None).scope();
        let plan = |depth: usize, terminal: bool| {
            let expansion = RowPlan::new(
                scope,
                RowOperator::Expand(Expansion {
                    seed: SEED,
                    from: FROM,
                    to: TO,
                    endpoint: OUT,
                    direction: Direction::Forward,
                    depth: Depth::new(depth, depth, NonZeroUsize::new(depth).unwrap()).unwrap(),
                    paths: PathSemantics::Simple,
                }),
                vec![
                    RowPlan::new(
                        scope,
                        RowOperator::Seek {
                            source: source("ids", 0, &[SEED], &[SEED]),
                            constraint: SeekConstraint::Prefix(Box::new([(SEED, point(1))])),
                        },
                        vec![],
                    )
                    .unwrap(),
                    scan(scope, source("edges", 1, &[FROM, TO], &[])),
                ],
            )
            .unwrap();
            if terminal {
                filter(scope, same(OUT, point(2)), expansion)
            } else {
                expansion
            }
        };
        let budget = OperatorBudget::new(100_000, 500_000, 4_000_000, 100_000);
        for (forward, reverse, use_terminal) in [(1, 90, false), (90, 1, true)] {
            let physical = lower(
                &plan(1, true),
                &inventory(scope, forward, reverse, 10),
                budget,
            );
            let child = &physical.inputs()[0];
            assert_eq!(
                child.contract().occurrences(),
                &[RelationOccurrence(0), RelationOccurrence(1)]
            );
            assert!(
                matches!(child.operator(), RowOperator::Expand(expansion) if expansion.direction == Direction::Forward)
            );
            match (use_terminal, child.strategy()) {
                (true, RowStrategy::Expand(ExpansionAccess::FromTerminal { lookup, .. })) => {
                    assert_eq!(lookup.source().name(), "by-to")
                }
                (
                    false,
                    RowStrategy::Expand(ExpansionAccess::FromSeed {
                        lookup: Some(lookup),
                    }),
                ) => assert_eq!(lookup.source().name(), "by-from"),
                (_, strategy) => panic!("unexpected strategy: {strategy:?}"),
            }
        }
        let unbound = lower(&plan(1, false), &inventory(scope, 90, 1, 10), budget);
        assert!(matches!(
            unbound.strategy(),
            RowStrategy::Expand(ExpansionAccess::FromSeed { .. })
        ));

        let long = plan(4, true);
        let stats = inventory(scope, 3, 3, 10);
        let split = lower(&long, &stats, budget);
        assert!(matches!(
            split.inputs()[0].strategy(),
            RowStrategy::Expand(ExpansionAccess::Split { seed_depth: 2, .. })
        ));
        let streaming = lower(
            &long,
            &stats,
            OperatorBudget::new(budget.rows(), budget.candidates(), 0, budget.fanout()),
        );
        assert!(!matches!(
            streaming.inputs()[0].strategy(),
            RowStrategy::Expand(ExpansionAccess::Split { .. })
        ));

        for depth in [1, 2, 3, 4, 6] {
            for skew in [1, 9, 90] {
                for (forward, reverse) in [(1, skew), (skew, 1)] {
                    let stats = inventory(scope, forward, reverse, 10);
                    let physical = lower(&plan(depth, false), &stats, budget);
                    assert!(matches!(
                        physical.strategy(),
                        RowStrategy::Expand(ExpansionAccess::FromSeed { .. })
                    ));
                }
            }
        }

        // The alternate index cannot substitute for a required order it does not provide.
        let (relation, _) = stats.indexes.split_at(1);
        let incompatible = Inventory {
            indexes: [
                relation[0].clone(),
                source("by-to", 1, &[FROM, TO], &[FROM, TO]),
            ],
            ..stats
        };
        let fallback = lower(&plan(4, true), &incompatible, budget);
        assert!(matches!(
            fallback.inputs()[0].strategy(),
            RowStrategy::Expand(ExpansionAccess::FromSeed { .. })
        ));

        let lagging = PinnedRowStats::new(
            &stats,
            PrefixPublication {
                selected: Some(RecordStamp::new(2, 2, 0)),
                applied: stats.publication().applied,
            },
        );
        let logical = plan(1, false);
        let PhysicalPlan::Rows(physical) = PhysicalPlan::lower_rows(
            &logical,
            Some(lagging),
            QueryBudget::new(budget),
            Instant::now() + Duration::from_secs(15),
        )
        .unwrap() else {
            panic!("expected rows")
        };
        assert_eq!(physical.estimate(), Estimate::Unknown);
        assert_eq!(physical.contract().coverage(), CandidateCoverage::Exact);
    }

    #[test]
    fn joins_choose_a_bounded_order_deterministically() {
        let scope = bound(3, None).scope();
        let make = |name, slot, key| scan(scope, source(name, slot, &[key], &[]));
        let conjunction = join(
            scope,
            join(
                scope,
                make("large", 0, SEED),
                make("medium", 1, FROM),
                SEED,
                FROM,
            ),
            make("small", 2, TO),
            FROM,
            TO,
        );
        let stats = inventory(scope, 80, 3, 10);
        let budget = OperatorBudget::new(50_000, 100_000, 100_000, 0);
        let reordered = lower(&conjunction, &stats, budget);
        assert_eq!(reordered, lower(&conjunction, &stats, budget));
        assert_eq!(reordered.contract(), conjunction.contract());
        let first_join = &reordered.inputs()[0];
        let first_leaf = &first_join.inputs()[0];
        assert!(matches!(first_leaf.strategy(), RowStrategy::Access(access)
            if access.source().name() == "small"));

        let tight = lower(&conjunction, &stats, OperatorBudget::new(50_000, 0, 0, 0));
        assert!(matches!(
            tight.strategy(),
            RowStrategy::Join(JoinAccess::NestedLoop {
                outer: InputSide::Left
            })
        ));
        assert!(matches!(
            tight.inputs()[0].strategy(),
            RowStrategy::Join(JoinAccess::NestedLoop {
                outer: InputSide::Left
            })
        ));
        assert_eq!(tight.contract(), conjunction.contract());

        let empty_search =
            PhysicalPlan::lower_rows(&conjunction, None, QueryBudget::new(budget), Instant::now());
        assert_eq!(empty_search, Err(RowLoweringError::Deadline));
    }
}
