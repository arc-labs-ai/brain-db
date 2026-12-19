//! Unit tests for the query planner.

use brain_core::StatementKind;
use brain_core::{EntityId, PredicateId, SpaceId};

use super::{
    plan, pushdown_targets, PlanError, PushdownTarget, QueryPlan, Retriever, RetrieverConfig,
    MAX_TOP_N, MIN_TOP_N,
};
use crate::retrieval::fusion::DEFAULT_K;
use crate::retrieval::router::{
    FusionConfig, PerRetrieverWeights, QueryRequest, RetrieverSelection, TimeRange,
};

fn req_with_text(text: &str) -> QueryRequest {
    QueryRequest {
        text: Some(text.into()),
        ..Default::default()
    }
}

fn weight_of(plan: &QueryPlan, r: Retriever) -> Option<f32> {
    plan.retrievers
        .iter()
        .find(|p| p.retriever == r)
        .map(|p| p.weight)
}

fn has_retriever(plan: &QueryPlan, r: Retriever) -> bool {
    plan.retrievers.iter().any(|p| p.retriever == r)
}

// ---------------------------------------------------------------------------
// Routing rule coverage.
// ---------------------------------------------------------------------------

#[test]
fn default_free_text_plan() {
    let p = plan(&req_with_text("budget pushback")).expect("plan");
    // Free-text with no entity anchor is semantic + lexical only. The
    // unanchored memory-edge graph rider was dropped (it surfaced
    // low-precision neighbour memories that outranked direct hits);
    // similar-memory recall is the semantic retriever's job. Graph
    // fires only on a resolved entity anchor.
    assert_eq!(p.retrievers.len(), 2);
    assert_eq!(weight_of(&p, Retriever::Semantic), Some(1.0));
    // The rule's own weight. `a_free_text_cue_resolves_lexical_below_semantic`
    // pins what fusion ends up using, which is the max of this and the class
    // profile's.
    assert_eq!(weight_of(&p, Retriever::Lexical), Some(0.5));
    assert!(!has_retriever(&p, Retriever::Graph));
    assert_eq!(p.fusion.k, DEFAULT_K);
}

#[test]
fn entity_anchored_plan() {
    let req = QueryRequest {
        text: Some("meeting notes".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert_eq!(p.retrievers.len(), 3);
    assert_eq!(weight_of(&p, Retriever::Graph), Some(2.0));
    assert_eq!(weight_of(&p, Retriever::Semantic), Some(1.0));
    assert_eq!(weight_of(&p, Retriever::Lexical), Some(0.5));
}

#[test]
fn exact_id_plan_promotes_lexical() {
    let p = plan(&req_with_text("ticket ACME-1247 broke prod")).expect("plan");
    assert_eq!(weight_of(&p, Retriever::Lexical), Some(2.0));
    assert_eq!(weight_of(&p, Retriever::Semantic), Some(0.5));
}

#[test]
fn no_signal_returns_error() {
    let err = plan(&QueryRequest::default()).expect_err("no signal");
    assert!(matches!(err, PlanError::NoSignal));
}

#[test]
fn filter_only_request_also_returns_no_signal() {
    // Rule 4: type-filter alone adds no retriever; planning refuses the request.
    let req = QueryRequest {
        kind_filter: vec![StatementKind::Fact],
        ..Default::default()
    };
    let err = plan(&req).expect_err("filter alone supplies no retrieval signal");
    assert!(matches!(err, PlanError::NoSignal));
}

// ---------------------------------------------------------------------------
// Push-down decisions.
// ---------------------------------------------------------------------------

#[test]
fn temporal_filter_pushes_down_to_every_retriever() {
    let req = QueryRequest {
        text: Some("budget".into()),
        time_filter: Some(TimeRange {
            from_unix_ms: Some(0),
            to_unix_ms: Some(1000),
        }),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert!(p.temporal_pushed_down());
    for r in &p.retrievers {
        assert!(
            r.pre_filter.temporal.is_some(),
            "expected temporal pre-filter on {:?}",
            r.retriever
        );
    }
}

/// The creation-time window reaches the probes that carry a creation time
/// and no others; the statement-text probe and the walk refuse it, and the
/// post-fusion chain enforces it for them.
#[test]
fn temporal_pushes_into_the_probes_that_carry_a_creation_time() {
    let req = QueryRequest {
        text: Some("budget".into()),
        entity_anchor: Some(EntityId::new()),
        time_filter: Some(TimeRange {
            from_unix_ms: Some(0),
            to_unix_ms: Some(1000),
        }),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    for r in &p.retrievers {
        for target in pushdown_targets(r.retriever) {
            let projected = r.pre_filter.project(*target);
            let admits = matches!(
                target,
                PushdownTarget::SemanticVectors | PushdownTarget::LexicalMemoryText
            );
            assert_eq!(
                projected.temporal.is_some(),
                admits,
                "{target:?} temporal admission"
            );
        }
    }
    assert!(p.post_filters.time_filter.is_some());
}

/// The predicate axis reaches the statement-text probe, the only target
/// that ranks statements on their own predicate. Every other probe refuses
/// it and the post-fusion chain enforces it there.
#[test]
fn predicate_filter_pushes_to_the_statement_text_probe_only() {
    let req = QueryRequest {
        text: Some("note".into()),
        entity_anchor: Some(EntityId::new()),
        predicate_filter: vec![PredicateId::from(7)],
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    let mut admitted = 0_usize;
    for r in &p.retrievers {
        assert_eq!(
            r.pre_filter.predicate_ids.as_slice(),
            &[PredicateId::from(7)],
            "every lane carries the request's predicate axis"
        );
        for target in pushdown_targets(r.retriever) {
            let projected = r.pre_filter.project(*target);
            if *target == PushdownTarget::LexicalStatementText {
                assert_eq!(projected.predicate_ids.len(), 1);
                admitted += 1;
            } else {
                assert!(
                    projected.predicate_ids.is_empty(),
                    "{target:?} must not receive a predicate axis"
                );
            }
        }
    }
    assert_eq!(admitted, 1, "exactly one probe ranks on the predicate");
    assert_eq!(p.post_filters.predicate_filter.len(), 1);
}

/// Naming a time window does not suppress the predicate axis, and naming a
/// predicate does not suppress the window: the axes are independent and
/// each reaches the probes that admit it.
#[test]
fn temporal_and_predicate_both_push_down() {
    let req = QueryRequest {
        text: Some("note".into()),
        entity_anchor: Some(EntityId::new()),
        predicate_filter: vec![PredicateId::from(7)],
        time_filter: Some(TimeRange {
            from_unix_ms: Some(0),
            to_unix_ms: Some(1000),
        }),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    for r in &p.retrievers {
        assert!(r.pre_filter.temporal.is_some());
        assert_eq!(r.pre_filter.predicate_ids.len(), 1);
    }
    let lexical = p
        .retrievers
        .iter()
        .find(|r| r.retriever == Retriever::Lexical)
        .expect("lexical present");
    let memory = lexical
        .pre_filter
        .project(PushdownTarget::LexicalMemoryText);
    assert!(memory.temporal.is_some());
    assert!(memory.predicate_ids.is_empty());
    let statement = lexical
        .pre_filter
        .project(PushdownTarget::LexicalStatementText);
    assert!(statement.temporal.is_none());
    assert_eq!(statement.predicate_ids.len(), 1);
    // Both axes are enforced after fusion whatever the probes admitted.
    assert_eq!(p.post_filters.predicate_filter.len(), 1);
    assert!(p.post_filters.time_filter.is_some());
}

/// The space scope is the one axis every probe admits: it decides which
/// rows the caller may see at all, and the post-fusion chain does not
/// re-check it.
#[test]
fn space_filter_reaches_every_probe() {
    let space = SpaceId::new();
    let req = QueryRequest {
        text: Some("budget".into()),
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![space],
        ..Default::default()
    };
    let p = plan(&req).expect("plan");

    for r in &p.retrievers {
        assert_eq!(r.pre_filter.space_ids.as_slice(), &[space]);
        for target in pushdown_targets(r.retriever) {
            assert_eq!(
                r.pre_filter.project(*target).space_ids.as_slice(),
                &[space],
                "{target:?} must rank inside the requested space"
            );
        }
    }
}

/// An unconstrained request leaves every axis of every projection open.
/// The empty set is the no-constraint form, so no probe is handed a value
/// that would widen it past the request.
#[test]
fn an_unfiltered_request_pushes_nothing_down() {
    let req = QueryRequest {
        text: Some("budget".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    for r in &p.retrievers {
        assert!(r.pre_filter.space_ids.is_empty());
        assert!(r.pre_filter.temporal.is_none());
        assert!(r.pre_filter.statement_kinds.is_empty());
        assert!(r.pre_filter.predicate_ids.is_empty());
        for target in pushdown_targets(r.retriever) {
            let projected = r.pre_filter.project(*target);
            assert!(
                projected.space_ids.is_empty(),
                "{target:?} received a space scope"
            );
            assert!(projected.temporal.is_none(), "{target:?} received a window");
            assert!(
                projected.statement_kinds.is_empty(),
                "{target:?} received a kind"
            );
            assert!(
                projected.predicate_ids.is_empty(),
                "{target:?} received a predicate"
            );
        }
    }
}

/// Precedence guard. Every axis the request names survives into every
/// lane's set, and the union of the probes' projections loses nothing a
/// probe admits: no axis can be silently dropped by another axis being
/// present.
#[test]
fn no_axis_is_dropped_when_every_axis_is_named() {
    let space = SpaceId::new();
    let req = QueryRequest {
        text: Some("note".into()),
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![space],
        kind_filter: vec![StatementKind::Preference],
        predicate_filter: vec![PredicateId::from(7)],
        time_filter: Some(TimeRange {
            from_unix_ms: Some(0),
            to_unix_ms: Some(1000),
        }),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");

    for r in &p.retrievers {
        // The lane's set is the request, verbatim.
        assert_eq!(r.pre_filter.space_ids.as_slice(), &[space]);
        assert!(r.pre_filter.temporal.is_some());
        assert_eq!(
            r.pre_filter.statement_kinds.as_slice(),
            &[StatementKind::Preference]
        );
        assert_eq!(
            r.pre_filter.predicate_ids.as_slice(),
            &[PredicateId::from(7)]
        );
    }

    // Across the plan, every axis reaches at least one probe.
    let mut space_seen = false;
    let mut temporal_seen = false;
    let mut kind_seen = false;
    let mut predicate_seen = false;
    for r in &p.retrievers {
        for target in pushdown_targets(r.retriever) {
            let projected = r.pre_filter.project(*target);
            space_seen |= !projected.space_ids.is_empty();
            temporal_seen |= projected.temporal.is_some();
            kind_seen |= !projected.statement_kinds.is_empty();
            predicate_seen |= !projected.predicate_ids.is_empty();
        }
    }
    assert!(space_seen, "space axis reached no probe");
    assert!(temporal_seen, "temporal axis reached no probe");
    assert!(kind_seen, "statement-kind axis reached no probe");
    assert!(predicate_seen, "predicate axis reached no probe");

    // And every axis is enforced after fusion as well, bar the space scope
    // which every probe enforces itself.
    assert!(p.post_filters.time_filter.is_some());
    assert_eq!(p.post_filters.kind_filter.len(), 1);
    assert_eq!(p.post_filters.predicate_filter.len(), 1);
}

// ---------------------------------------------------------------------------
// Post-filter materialisation.
// ---------------------------------------------------------------------------

#[test]
fn post_filters_carry_request_fields() {
    let req = QueryRequest {
        text: Some("x".into()),
        kind_filter: vec![StatementKind::Fact],
        confidence_min: Some(0.5),
        include_tombstoned: true,
        include_superseded: false,
        time_filter: Some(TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: None,
        }),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert_eq!(p.post_filters.kind_filter, vec![StatementKind::Fact]);
    assert_eq!(p.post_filters.confidence_min, Some(0.5));
    assert!(p.post_filters.include_tombstoned);
    assert!(!p.post_filters.include_superseded);
    assert!(p.post_filters.time_filter.is_some());
}

// ---------------------------------------------------------------------------
// Fusion config precedence.
// ---------------------------------------------------------------------------

#[test]
fn request_fusion_k_overrides_default() {
    let req = QueryRequest {
        text: Some("x".into()),
        fusion_config: Some(FusionConfig {
            k: 30,
            weights: PerRetrieverWeights::default(),
        }),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert_eq!(p.fusion.k, 30);
}

#[test]
fn fusion_weights_are_max_of_request_and_router() {
    // Request says graph weight = 3.0; router will say 2.0
    // (entity-anchored rule). Max wins → 3.0.
    let req = QueryRequest {
        text: Some("x".into()),
        entity_anchor: Some(EntityId::new()),
        fusion_config: Some(FusionConfig {
            k: DEFAULT_K,
            weights: PerRetrieverWeights {
                semantic: 1.0,
                lexical: 1.0,
                graph: 3.0,
                temporal: 0.5,
            },
        }),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert!((p.fusion.weights.graph - 3.0).abs() < 1e-6);
}

#[test]
fn fusion_weights_take_router_value_when_request_default() {
    // Request leaves weights at defaults (1.0 each); router
    // gives Graph 2.0 → fusion uses 2.0.
    let req = QueryRequest {
        text: Some("x".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert!((p.fusion.weights.graph - 2.0).abs() < 1e-6);
}

/// A free-text cue with no anchor and no exact term is semantic-led: lexical
/// orders within its own lane and does not displace the semantic ordering.
///
/// The resolved weight is the MAXIMUM of the router rule's and the class
/// profile's, so this asserts the end-to-end value rather than either source:
/// a rule and a profile that disagree silently take the larger of the two.
#[test]
fn a_free_text_cue_resolves_lexical_below_semantic() {
    let req = QueryRequest {
        text: Some("how should I label a computed column".into()),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert!(
        (p.fusion.weights.lexical - 0.5).abs() < 1e-6,
        "free-text lexical weight resolved to {}, not 0.5 — a router rule or a \
         class profile is holding it up",
        p.fusion.weights.lexical,
    );
    assert!(
        p.fusion.weights.semantic > p.fusion.weights.lexical,
        "a free-text cue must stay semantic-led",
    );
    assert!(
        p.fusion.weights.lexical > 0.0,
        "lexical still reaches rows the semantic pool does not",
    );
}

// ---------------------------------------------------------------------------
// Explicit override.
// ---------------------------------------------------------------------------

#[test]
fn explicit_retrievers_carry_through_to_plan() {
    let req = QueryRequest {
        text: Some("x".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Graph]),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert!(p.is_explicit());
    assert!(has_retriever(&p, Retriever::Semantic));
    assert!(has_retriever(&p, Retriever::Graph));
    assert!(!has_retriever(&p, Retriever::Lexical));
}

// ---------------------------------------------------------------------------
// Limit + top_n.
// ---------------------------------------------------------------------------

#[test]
fn limit_zero_defaults_to_20() {
    let p = plan(&req_with_text("x")).expect("plan");
    assert_eq!(p.limit, super::DEFAULT_RESULT_LIMIT);
}

#[test]
fn limit_propagation_and_top_n_floor() {
    // limit = 10 → top_n_default = max(30, 100) = 100.
    let req = QueryRequest {
        text: Some("x".into()),
        limit: 10,
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    assert_eq!(p.limit, 10);
    for r in &p.retrievers {
        assert!(r.top_n >= MIN_TOP_N);
    }
}

#[test]
fn top_n_capped_at_max() {
    // limit = 500 → top_n = max(1500, 100) = 1500, capped to 200.
    let req = QueryRequest {
        text: Some("x".into()),
        limit: 500,
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    for r in &p.retrievers {
        assert!(r.top_n <= MAX_TOP_N);
    }
}

// ---------------------------------------------------------------------------
// Per-retriever config defaults.
// ---------------------------------------------------------------------------

#[test]
fn semantic_config_uses_spec_defaults() {
    let p = plan(&req_with_text("x")).expect("plan");
    let sem = p
        .retrievers
        .iter()
        .find(|r| r.retriever == Retriever::Semantic)
        .expect("semantic present");
    match sem.config {
        RetrieverConfig::Semantic {
            ef_search,
            similarity_threshold,
            ..
        } => {
            assert_eq!(ef_search, 64);
            assert!((similarity_threshold - 0.0).abs() < 1e-6);
        }
        ref other => panic!("expected Semantic config, got {other:?}"),
    }
}

#[test]
fn lexical_config_uses_spec_defaults() {
    let p = plan(&req_with_text("x")).expect("plan");
    let lex = p
        .retrievers
        .iter()
        .find(|r| r.retriever == Retriever::Lexical)
        .expect("lexical present");
    match lex.config {
        RetrieverConfig::Lexical {
            bm25_k1, bm25_b, ..
        } => {
            assert!((bm25_k1 - 1.2).abs() < 1e-6);
            assert!((bm25_b - 0.75).abs() < 1e-6);
        }
        ref other => panic!("expected Lexical config, got {other:?}"),
    }
}

#[test]
fn graph_config_uses_spec_defaults() {
    let req = QueryRequest {
        text: Some("x".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let p = plan(&req).expect("plan");
    let gr = p
        .retrievers
        .iter()
        .find(|r| r.retriever == Retriever::Graph)
        .expect("graph present");
    match gr.config {
        RetrieverConfig::Graph {
            max_depth,
            max_branching,
            ..
        } => {
            assert_eq!(max_depth, 3);
            assert_eq!(max_branching, 200);
        }
        ref other => panic!("expected Graph config, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Cost estimate.
// ---------------------------------------------------------------------------

#[test]
fn cost_estimate_is_positive() {
    let p = plan(&req_with_text("x")).expect("plan");
    assert!(p.estimated_cost_ms > 0.0);
}

#[test]
fn cost_estimate_tracks_a_measured_text_plan() {
    // The default text plan is the shape the router builds for nearly every
    // request: semantic at ef_search 64 and lexical, both at top_n 200. Measured
    // retrieval traces for that plan over a few hundred memories with warm HNSW
    // pages centre on ~11.5 ms. An estimate that drifts far from the figure a
    // run reports is worse than no estimate, because a caller budgets against it.
    let p = plan(&req_with_text("which weekly task runs in the small hours")).expect("plan");
    assert!(
        (8.0..=16.0).contains(&p.estimated_cost_ms),
        "estimate {} ms is outside the measured band for a default text plan; \
         re-measure RecallTrace::total_latency_ms before moving the coefficients",
        p.estimated_cost_ms
    );
}

#[test]
fn cost_estimate_ignores_the_result_limit() {
    // The filter chain walks the candidate pool the lanes surface; the result
    // limit truncates after that walk. Two plans differing only in `limit`
    // therefore cost the same, and a caller asking for more results is not
    // quoted a higher price for work nobody does.
    let few = plan(&QueryRequest {
        text: Some("x".into()),
        limit: 5,
        ..Default::default()
    })
    .expect("plan");
    let many = plan(&QueryRequest {
        text: Some("x".into()),
        limit: 50,
        ..Default::default()
    })
    .expect("plan");
    assert!(
        (few.estimated_cost_ms - many.estimated_cost_ms).abs() < f32::EPSILON,
        "limit moved the estimate: {} vs {}",
        few.estimated_cost_ms,
        many.estimated_cost_ms
    );
    assert_ne!(
        few.limit, many.limit,
        "the two plans must differ in `limit`"
    );
}

#[test]
fn cost_estimate_increases_with_retrievers() {
    let one_retriever = plan(&QueryRequest {
        text: Some("x".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    })
    .expect("plan");
    let three_retrievers = plan(&QueryRequest {
        text: Some("x".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    })
    .expect("plan");
    assert!(
        three_retrievers.estimated_cost_ms > one_retriever.estimated_cost_ms,
        "{} vs {}",
        three_retrievers.estimated_cost_ms,
        one_retriever.estimated_cost_ms
    );
}
