//! Unit tests for the rule-based query router.

use brain_core::EntityId;
use brain_core::StatementKind;

use super::{
    classify_query, entity_cue_candidates, route, GraphAnchorMode, OverrideKind, QueryClass,
    QueryRequest, RetrievalProfile, Retriever, RetrieverSelection, RoutingDecision, TimeRange,
    MAX_RETRIEVERS,
};
use crate::resolution::Want;

fn req_with_text(text: &str) -> QueryRequest {
    QueryRequest {
        text: Some(text.into()),
        ..Default::default()
    }
}

fn retriever_weight(decision: &super::RoutingDecision, r: Retriever) -> Option<f32> {
    decision
        .retrievers
        .iter()
        .find(|inv| inv.retriever == r)
        .map(|inv| inv.weight)
}

// ---------------------------------------------------------------------------
// Rule 1 — entity-anchored.
// ---------------------------------------------------------------------------

#[test]
fn rule_1_entity_anchor_selects_graph_and_semantic() {
    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(retriever_weight(&d, Retriever::Graph), Some(2.0));
    assert_eq!(retriever_weight(&d, Retriever::Semantic), Some(1.0));
    assert_eq!(retriever_weight(&d, Retriever::Lexical), None);
    assert_eq!(d.override_kind, OverrideKind::Auto);
}

#[test]
fn rule_1_with_text_also_adds_lexical() {
    let req = QueryRequest {
        text: Some("meeting notes".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(retriever_weight(&d, Retriever::Graph), Some(2.0));
    assert_eq!(retriever_weight(&d, Retriever::Semantic), Some(1.0));
    assert_eq!(retriever_weight(&d, Retriever::Lexical), Some(0.5));
}

// ---------------------------------------------------------------------------
// Default free-text.
// ---------------------------------------------------------------------------

#[test]
fn default_free_text_picks_semantic_lexical_only() {
    let d = route(&req_with_text("budget pushback"));
    assert_eq!(retriever_weight(&d, Retriever::Semantic), Some(1.0));
    // Semantic-led: a cue with no anchor and no exact term shares few words
    // with the passage that answers it, so lexical orders within its own lane
    // without displacing the semantic ordering.
    assert_eq!(retriever_weight(&d, Retriever::Lexical), Some(0.5));
    // No graph on the default free-text path: the graph lane needs a
    // resolved entity anchor, and the unanchored memory-edge walk buried
    // direct semantic/lexical hits.
    assert_eq!(retriever_weight(&d, Retriever::Graph), None);
    assert_eq!(d.graph_anchor_mode, None);
}

#[test]
fn entity_anchor_picks_entity_graph_mode() {
    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(d.graph_anchor_mode, Some(GraphAnchorMode::Entity));
}

#[test]
fn no_text_no_anchor_leaves_graph_anchor_unset() {
    // The empty-text path can't select graph (no retrievers
    // matched any rule); the router should report None.
    let req = QueryRequest::default();
    let d = route(&req);
    assert_eq!(d.graph_anchor_mode, None);
}

// ---------------------------------------------------------------------------
// Filter signals.
// ---------------------------------------------------------------------------

#[test]
fn time_filter_sets_temporal_pushdown() {
    let req = QueryRequest {
        text: Some("budget".into()),
        time_filter: Some(TimeRange {
            from_unix_ms: Some(0),
            to_unix_ms: Some(1_000),
        }),
        ..Default::default()
    };
    let d = route(&req);
    assert!(d.temporal_pushdown);
    assert!(d.features.has_time_filter);
}

#[test]
fn type_filter_only_returns_empty_retrievers() {
    let req = QueryRequest {
        kind_filter: vec![StatementKind::Fact],
        ..Default::default()
    };
    let d = route(&req);
    assert!(d.retrievers.is_empty());
    assert!(d.features.has_type_filter);
}

// ---------------------------------------------------------------------------
// 3-retriever cap.
// ---------------------------------------------------------------------------

#[test]
fn at_most_three_retrievers() {
    let req = QueryRequest {
        text: Some("Alice and Bob on ACME-1247".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let d = route(&req);
    assert!(d.retrievers.len() <= MAX_RETRIEVERS);
}

// ---------------------------------------------------------------------------
// Explicit override.
// ---------------------------------------------------------------------------

#[test]
fn explicit_override_skips_rules() {
    let req = QueryRequest {
        text: Some("ACME-1247".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic, Retriever::Graph]),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(d.override_kind, OverrideKind::Explicit);
    assert_eq!(d.retrievers.len(), 2);
    for inv in &d.retrievers {
        assert!((inv.weight - 1.0).abs() < 1e-6);
        assert!(matches!(
            inv.retriever,
            Retriever::Semantic | Retriever::Graph
        ));
    }
}

#[test]
fn explicit_override_dedupes_duplicates() {
    let req = QueryRequest {
        text: None,
        retrievers: RetrieverSelection::Explicit(vec![
            Retriever::Semantic,
            Retriever::Semantic,
            Retriever::Lexical,
        ]),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(d.retrievers.len(), 2);
}

#[test]
fn explicit_override_caps_at_max_retrievers() {
    // Cap is uniform — the explicit override does NOT bypass
    // MAX_RETRIEVERS. A raw
    // wire caller submitting 5 distinct retrievers (only 3 exist
    // but a future variant could push past the cap; simulate by
    // duplicating the unique ones) must see the result truncated
    // at MAX_RETRIEVERS.
    let req = QueryRequest {
        text: None,
        retrievers: RetrieverSelection::Explicit(vec![
            Retriever::Semantic,
            Retriever::Lexical,
            Retriever::Graph,
            Retriever::Semantic, // dedup'd — doesn't count toward the cap.
            Retriever::Lexical,  // dedup'd.
        ]),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(
        d.retrievers.len(),
        super::MAX_RETRIEVERS,
        "explicit override must be capped at MAX_RETRIEVERS post-dedup",
    );
}

#[test]
fn explicit_override_preserves_caller_order_on_dedup() {
    // Lexical first, then Semantic — caller order should survive
    // the dedup pass (it's a `Vec`-based contains-check, not a
    // HashSet).
    let req = QueryRequest {
        text: None,
        retrievers: RetrieverSelection::Explicit(vec![
            Retriever::Lexical,
            Retriever::Semantic,
            Retriever::Lexical,
        ]),
        ..Default::default()
    };
    let d = route(&req);
    let order: Vec<_> = d.retrievers.iter().map(|i| i.retriever).collect();
    assert_eq!(order, vec![Retriever::Lexical, Retriever::Semantic]);
}

// ---------------------------------------------------------------------------
// Empty / edge cases.
// ---------------------------------------------------------------------------

#[test]
fn empty_request_returns_empty_decision() {
    let d = route(&QueryRequest::default());
    assert!(d.retrievers.is_empty());
    assert!(!d.features.has_text);
    assert!(!d.features.has_entity_anchor);
}

// ---------------------------------------------------------------------------
// QueryClass + RetrievalProfile (W2.2 — adaptive top-K + weighted RRF).
// ---------------------------------------------------------------------------

#[test]
fn entity_anchored_profile_weights_graph_highest() {
    let p = RetrievalProfile::for_class(QueryClass::EntityAnchored, 10);
    assert_eq!(p.final_top_k, 10);
    assert_eq!(p.per_retriever_top_n, 50);
    assert!(p.weights.graph > p.weights.semantic);
    assert!(p.weights.graph > p.weights.lexical);
    assert!(p.weights.graph > p.weights.temporal);
}

#[test]
fn paraphrase_profile_weights_semantic_highest() {
    let p = RetrievalProfile::for_class(QueryClass::Paraphrase, 10);
    assert_eq!(p.per_retriever_top_n, 200);
    assert!(p.weights.semantic > p.weights.lexical);
    assert!(p.weights.semantic > p.weights.graph);
    assert!(p.weights.semantic > p.weights.temporal);
}

#[test]
fn default_profile_is_uniform_with_temporal_half() {
    let p = RetrievalProfile::for_class(QueryClass::Default, 7);
    assert_eq!(p.final_top_k, 7);
    assert_eq!(p.per_retriever_top_n, 100);
    assert!((p.weights.semantic - 1.0).abs() < 1e-6);
    assert!((p.weights.lexical - 1.0).abs() < 1e-6);
    assert!((p.weights.graph - 1.0).abs() < 1e-6);
    assert!((p.weights.temporal - 0.5).abs() < 1e-6);
}

#[test]
fn classify_routes_entity_anchored_when_anchor_present() {
    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(d.query_class, QueryClass::EntityAnchored);
    assert_eq!(classify_query(&d.features), QueryClass::EntityAnchored);
}

#[test]
fn classify_routes_paraphrase_for_freeform_lowercase_text() {
    let d = route(&req_with_text("how do i debug a flaky test"));
    assert_eq!(d.query_class, QueryClass::Paraphrase);
}

#[test]
fn classify_routes_default_when_request_is_empty() {
    let d = route(&QueryRequest::default());
    assert_eq!(d.query_class, QueryClass::Default);
}

#[test]
fn entity_anchor_without_text_selects_graph_and_semantic_only() {
    let req = QueryRequest {
        text: None,
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let d = route(&req);

    assert_eq!(
        retriever_weight(&d, Retriever::Graph),
        Some(2.0),
        "graph weight unchanged when text is absent",
    );
    assert_eq!(
        retriever_weight(&d, Retriever::Semantic),
        Some(1.0),
        "semantic still rides along on the anchor",
    );
    assert_eq!(
        retriever_weight(&d, Retriever::Lexical),
        None,
        "lexical requires text — must not be selected on anchor-only",
    );
    assert_eq!(
        d.graph_anchor_mode,
        Some(GraphAnchorMode::Entity),
        "anchor present → entity graph mode (no semantic anchoring)",
    );
}

#[test]
fn entity_cue_candidates_offer_every_word_span_longest_first() {
    assert_eq!(
        entity_cue_candidates("did sarah lead phoenix?"),
        vec![
            "did sarah lead phoenix",
            "did sarah lead",
            "sarah lead phoenix",
            "did sarah",
            "sarah lead",
            "lead phoenix",
            "did",
            "sarah",
            "lead",
            "phoenix",
        ],
    );
    // Casing decides nothing: a capitalised cue offers the same spans,
    // spelled as written.
    assert_eq!(
        entity_cue_candidates("Did Sarah lead Phoenix?").len(),
        entity_cue_candidates("did sarah lead phoenix?").len(),
    );
    // A script written without spaces offers its run whole.
    assert_eq!(
        entity_cue_candidates("「メトホルミン」"),
        vec!["メトホルミン"]
    );
    assert!(entity_cue_candidates("  ?! ").is_empty());
}

#[test]
fn entity_cue_candidates_are_bounded_per_query() {
    let long = (0..200)
        .map(|i| format!("w{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(entity_cue_candidates(&long).len(), super::CUE_SPANS_MAX);
}

// ---------------------------------------------------------------------------
// Weights follow the declared `want` and time window, never the cue's words.
// ---------------------------------------------------------------------------

/// Cues in several languages and domains, with question marks, capitals,
/// identifiers, dates, list and time words — none of which may move a weight.
const CUES: &[&str] = &[
    "budget pushback",
    "What did Sarah say about the Phoenix Project?",
    "list every incident from last week",
    "how many times did he visit Berlin yesterday",
    "ticket ACME-1247 broke prod",
    "ACME XYZ",
    "which patients on metformin had an HbA1c above 7% in 2024-03-15?",
    "¿Quién firmó el contrato de arrendamiento con el inquilino?",
    "Welche Klauseln regeln die Kündigung des Mietvertrags?",
    "会議は2024年5月3日でしたか",
    "2024년 5월 3일 회의에서 누가 발표했나요",
    "fn parse_config() returns Err when the TOML key is missing",
];

const WANTS: &[Option<Want>] = &[
    None,
    Some(Want::Passages),
    Some(Want::Singular),
    Some(Want::Set),
    Some(Want::Contested),
    Some(Want::Scalar),
];

/// Everything the router decides that a cue's words could have moved.
fn weights_of(d: &RoutingDecision) -> (Vec<(Retriever, f32)>, QueryClass, bool, bool) {
    (
        d.retrievers
            .iter()
            .map(|inv| (inv.retriever, inv.weight))
            .collect(),
        d.query_class,
        d.list_intent,
        d.temporal_pushdown,
    )
}

fn request(text: &str, want: Option<Want>, time_filter: Option<TimeRange>) -> QueryRequest {
    QueryRequest {
        text: Some(text.into()),
        want,
        time_filter,
        ..Default::default()
    }
}

#[test]
fn cue_text_in_any_language_or_domain_routes_the_same_for_the_same_want() {
    let window = Some(TimeRange {
        from_unix_ms: Some(0),
        to_unix_ms: Some(1_000),
    });
    for &want in WANTS {
        for time_filter in [None, window] {
            let expected = weights_of(&route(&request(CUES[0], want, time_filter)));
            for cue in CUES {
                assert_eq!(
                    weights_of(&route(&request(cue, want, time_filter))),
                    expected,
                    "{cue:?} with want {want:?}, window {time_filter:?}",
                );
            }
        }
    }
}

#[test]
fn set_shaped_want_selects_the_wide_pool_profile() {
    for want in [Want::Set, Want::Contested, Want::Scalar] {
        let d = route(&request("budget pushback", Some(want), None));
        assert!(d.list_intent, "{want:?} is set-shaped");
        assert!(d.features.wants_set);
        assert_eq!(d.query_class, QueryClass::ListAggregation, "{want:?}");
    }
}

#[test]
fn single_answer_or_passage_want_routes_like_no_want() {
    let none = weights_of(&route(&request("budget pushback", None, None)));
    for want in [Want::Singular, Want::Passages] {
        let d = route(&request("budget pushback", Some(want), None));
        assert!(!d.list_intent, "{want:?} is not set-shaped");
        assert_eq!(d.query_class, QueryClass::Paraphrase, "{want:?}");
        assert_eq!(weights_of(&d), none, "{want:?}");
    }
}

#[test]
fn set_want_on_an_anchor_keeps_the_graph_profile_and_widens_the_pool() {
    let req = QueryRequest {
        text: Some("budget pushback".into()),
        entity_anchor: Some(EntityId::new()),
        want: Some(Want::Set),
        ..Default::default()
    };
    let d = route(&req);
    assert_eq!(d.query_class, QueryClass::EntityAnchored);
    assert!(d.list_intent);
    assert_eq!(retriever_weight(&d, Retriever::Graph), Some(2.0));
}

#[test]
fn only_a_declared_time_window_pushes_the_temporal_predicate() {
    let without = route(&request("what did we decide yesterday", None, None));
    assert!(!without.temporal_pushdown);
    let with = route(&request(
        "budget pushback",
        None,
        Some(TimeRange {
            from_unix_ms: Some(0),
            to_unix_ms: None,
        }),
    ));
    assert!(with.temporal_pushdown);
}

#[test]
fn explicit_override_carries_the_declared_want_and_window() {
    let req = QueryRequest {
        text: Some("list every incident from last week".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    };
    let d = route(&req);
    assert!(!d.list_intent);
    assert!(!d.temporal_pushdown);

    let req = QueryRequest {
        want: Some(Want::Set),
        time_filter: Some(TimeRange::default()),
        ..req
    };
    let d = route(&req);
    assert!(d.list_intent);
    assert!(d.temporal_pushdown);
}
