use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::super::super::logical::{
    AnnTopK, ClaimCell, ClaimLookup, Filter, Fuse, GraphExpand, Hydrate, LexicalTopK, Limit,
    TxnOverlay,
};
use super::super::RowPredicateSummary;
use super::*;
use crate::recall_limits::GRAPH_FANOUT;

fn bound(generation: u128, dimension: Option<usize>) -> BoundQuery {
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
        RowPredicateSummary::Filtered,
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
    node.budget
}

fn visit(plan: &PhysicalPlan, check: &mut impl FnMut(&PhysicalPlan)) {
    check(plan);
    match plan {
        PhysicalPlan::Access(_) => {}
        PhysicalPlan::Unary(node) => visit(node.input(), check),
        PhysicalPlan::Fuse(node) => {
            for input in node.inputs() {
                visit(input, check);
            }
        }
    }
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
        AccessStrategy::ExactVectorScan { row_cap: 4096 },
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
            &overlay_plan,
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
            &plan,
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
    access(
        vector,
        AccessStrategy::ExactVectorScan { row_cap: SCAN_ROWS },
    );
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
    assert_eq!(fused.budget(), OperatorBudget::new(0, 69_632, 0, 0));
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
            AccessStrategy::ExactVectorScan { row_cap: 4096 },
            OperatorBudget::new(4096, 4096, 0, 0),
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
            AccessStrategy::ExactVectorScan { row_cap: SCAN_ROWS },
            SCAN_ROWS,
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
        assert!(plan
            .explain()
            .contains(&format!("SingleLaneRrf rrf_k={RRF_K}")));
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
