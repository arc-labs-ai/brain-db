//! Unit tests for the EXPLAIN + TRACE renderers.

use brain_core::EntityId;
use brain_core::StatementKind;

use super::{render_plan, render_trace};
use crate::retrieval::executor::{QueryMetadata, RetrieverOutcome, RetrieverStatus};
use crate::retrieval::filters::FilterChainStats;
use crate::retrieval::planner::plan;
use crate::retrieval::router::{QueryRequest, Retriever, RetrieverSelection, TimeRange};

fn req_with_text(text: &str) -> QueryRequest {
    QueryRequest {
        text: Some(text.into()),
        ..Default::default()
    }
}

/// The report's one `POST_FILTERS:` line.
fn post_filters_line(out: &str) -> &str {
    out.lines()
        .find(|l| l.trim_start().starts_with("POST_FILTERS:"))
        .unwrap_or_else(|| panic!("no POST_FILTERS line in\n{out}"))
}

// ---------------------------------------------------------------------------
// EXPLAIN section coverage.
// ---------------------------------------------------------------------------

#[test]
fn render_plan_includes_routing_section() {
    let req = QueryRequest {
        text: Some("budget".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("ROUTING:"), "missing ROUTING line: {out}");
    assert!(out.contains("entity-anchor"));
    assert!(out.contains("text"));
}

#[test]
fn render_plan_includes_each_retriever_label() {
    let req = QueryRequest {
        text: Some("topic".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("SemanticRetriever"));
    assert!(out.contains("LexicalRetriever"));
    assert!(out.contains("GraphRetriever"));
}

#[test]
fn render_plan_fusion_line_format() {
    let req = req_with_text("budget");
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    // Plan-only EXPLAIN cannot know the pool-derived RRF k, so it reports
    // `adaptive` rather than the (overridden) nominal plan k.
    assert!(out.contains("FUSION: RRF(k=adaptive"), "got {out}");
    assert!(out.contains("weights={sem="));
}

/// The line is the inventory of what runs after fusion, so a request that
/// constrains nothing still names the tombstone and supersession guards that
/// always run. `none` would claim the fused order reaches the caller untouched.
#[test]
fn render_plan_post_filters_names_the_always_on_guards() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    let line = post_filters_line(&out);
    assert_eq!(
        line.trim(),
        "POST_FILTERS: !tombstoned, !superseded",
        "{out}"
    );
}

/// A declared time window sets `temporal_pushdown`, which gates the
/// post-fusion recency boost. The line names the stage that reorder comes from.
#[test]
fn render_plan_post_filters_names_recency_for_a_temporal_query() {
    let req = QueryRequest {
        time_filter: Some(TimeRange::default()),
        ..req_with_text("budget")
    };
    let qp = plan(&req).expect("plan");
    assert!(
        qp.routing.temporal_pushdown,
        "fixture must carry a time window"
    );
    assert!(
        !qp.routing.list_intent,
        "fixture must not carry list intent"
    );
    let out = render_plan(&qp, &req);
    let line = post_filters_line(&out);
    assert!(line.contains("recency"), "{line}");
    assert!(!line.contains("diversity"), "{line}");
}

/// A set-shaped `want` gates the merge/diversity stage, the other post-fusion
/// reorder the plan selects.
#[test]
fn render_plan_post_filters_names_diversity_for_a_list_query() {
    let req = QueryRequest {
        want: Some(crate::resolution::Want::Set),
        ..req_with_text("incident")
    };
    let qp = plan(&req).expect("plan");
    assert!(qp.routing.list_intent, "fixture must carry a set want");
    assert!(
        !qp.routing.temporal_pushdown,
        "fixture must not carry a time window"
    );
    let out = render_plan(&qp, &req);
    let line = post_filters_line(&out);
    assert!(line.contains("diversity(mmr)"), "{line}");
    assert!(!line.contains("recency"), "{line}");
}

#[test]
fn render_plan_post_filters_summarises_active() {
    let req = QueryRequest {
        text: Some("topic".into()),
        kind_filter: vec![StatementKind::Fact],
        confidence_min: Some(0.5),
        include_tombstoned: false,
        include_superseded: false,
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("kind in"));
    assert!(out.contains("confidence >= 0.50"));
    assert!(out.contains("!tombstoned"));
    assert!(out.contains("!superseded"));
}

#[test]
fn render_plan_limit_and_cost_lines() {
    let req = QueryRequest {
        text: Some("topic".into()),
        limit: 42,
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("LIMIT: 42"));
    assert!(out.contains("ESTIMATED COST:"));
    assert!(out.contains("ms"));
}

#[test]
fn render_plan_pre_filter_temporal_when_pushed_down() {
    let req = QueryRequest {
        text: Some("topic".into()),
        time_filter: Some(TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(
        out.contains("temporal("),
        "expected temporal pre-filter line; got\n{out}"
    );
}

/// Every axis the request names appears on the line of every lane that
/// pushes it into an index, and a member only part of a lane pushes names
/// the probe that took it.
#[test]
fn render_plan_pre_filters_report_every_pushed_axis_per_lane() {
    let req = QueryRequest {
        text: Some("topic".into()),
        entity_anchor: Some(EntityId::new()),
        space_filter: vec![brain_core::SpaceId::new()],
        kind_filter: vec![StatementKind::Preference],
        predicate_filter: vec![brain_core::PredicateId::from(7_u32)],
        time_filter: Some(TimeRange {
            from_unix_ms: Some(100),
            to_unix_ms: Some(900),
        }),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    let line = |lane: &str| -> String {
        out.lines()
            .find(|l| l.trim_start().starts_with(&format!("{lane}:")))
            .unwrap_or_else(|| panic!("no {lane} pre-filter line in\n{out}"))
            .to_string()
    };

    // The vector lane pushes the space scope and the creation-time window
    // into its one probe, and no statement axis.
    let semantic = line("Semantic");
    assert!(semantic.contains("space_ids(1 items)"), "{semantic}");
    assert!(semantic.contains("temporal("), "{semantic}");
    assert!(!semantic.contains("statement_kind("), "{semantic}");
    assert!(!semantic.contains("predicate_id("), "{semantic}");

    // The lexical lane's two probes take different axes, so each axis the
    // lane does not push everywhere names its probe.
    let lexical = line("Lexical");
    assert!(lexical.contains("space_ids(1 items)"), "{lexical}");
    assert!(!lexical.contains("space_ids(1 items)@"), "{lexical}");
    assert!(lexical.contains("@memory_text"), "{lexical}");
    assert!(
        lexical.contains("statement_kind([Preference])@statement_text"),
        "{lexical}"
    );
    assert!(
        lexical.contains("predicate_id(") && lexical.contains("@statement_text"),
        "{lexical}"
    );

    // The walk ranks on the space scope alone.
    let graph = line("Graph");
    assert!(graph.contains("space_ids(1 items)"), "{graph}");
    assert!(!graph.contains("temporal("), "{graph}");
    assert!(!graph.contains("statement_kind("), "{graph}");
    assert!(!graph.contains("predicate_id("), "{graph}");

    // Nothing is lost: the axes no probe ranks on are on the chain's line,
    // which also names the always-on guards and the recency reorder the
    // explicit time filter gates.
    let post = post_filters_line(&out);
    assert!(post.contains("kind in [Preference]"), "{post}");
    assert!(post.contains("predicate in ["), "{post}");
    assert!(post.contains("time="), "{post}");
    assert!(post.contains("!tombstoned"), "{post}");
    assert!(post.contains("!superseded"), "{post}");
    assert!(post.contains("recency"), "{post}");
}

/// An unconstrained request pushes nothing, and every lane says so.
#[test]
fn render_plan_pre_filters_report_none_when_nothing_is_pushed() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    for line in out.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("Semantic:") || trimmed.starts_with("Lexical:") {
            assert!(trimmed.contains(": none |"), "{line}");
        }
    }
}

#[test]
fn render_plan_explicit_override_label() {
    let req = QueryRequest {
        text: Some("topic".into()),
        retrievers: RetrieverSelection::Explicit(vec![Retriever::Semantic]),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("explicit-override"), "{out}");
}

// ---------------------------------------------------------------------------
// TRACE.
// ---------------------------------------------------------------------------

fn sample_metadata() -> QueryMetadata {
    QueryMetadata {
        retriever_latencies_ms: vec![(Retriever::Semantic, 7.5), (Retriever::Lexical, 12.0)],
        retriever_outcomes: vec![
            RetrieverOutcome {
                retriever: Retriever::Semantic,
                status: RetrieverStatus::Success,
            },
            RetrieverOutcome {
                retriever: Retriever::Lexical,
                status: RetrieverStatus::Skipped("no query text"),
            },
        ],
        retriever_total_results: vec![(Retriever::Semantic, 10), (Retriever::Lexical, 0)],
        filter_stats: FilterChainStats {
            before: 10,
            after_type: 8,
            after_temporal: 7,
            after_confidence: 6,
            after_tombstone: 6,
            after_supersession: 5,
            after_as_of: 5,
            after_limit: 3,
            ..Default::default()
        },
        total_latency_ms: 22.4,
        effective_fusion_k: 15,
        rerank: None,
        ..Default::default()
    }
}

#[test]
fn render_trace_appends_execution_block() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let trace = render_trace(&qp, &req, &sample_metadata());
    // TRACE is the plan sections followed by an EXECUTION block. The plan
    // portion mirrors EXPLAIN except the fusion line reports the concrete
    // effective k (execution ran) rather than `adaptive`.
    assert!(trace.contains("PLAN:"));
    assert!(trace.contains("ROUTING:"));
    assert!(trace.contains("EXECUTION:"));
    assert!(
        trace.find("ROUTING:") < trace.find("EXECUTION:"),
        "plan sections must precede the execution block:\n{trace}"
    );
}

#[test]
fn render_trace_fusion_line_reports_effective_k() {
    // TRACE reports the configured k carried by the plan into fusion.
    use crate::retrieval::router::FusionConfig;

    for k in [15, 30, 60, 90] {
        let mut req = req_with_text("topic");
        req.fusion_config = Some(FusionConfig {
            k,
            weights: Default::default(),
        });
        let qp = plan(&req).expect("plan");
        let mut meta = sample_metadata();
        meta.effective_fusion_k = qp.fusion.k;
        let trace = render_trace(&qp, &req, &meta);
        assert!(
            trace.contains(&format!("FUSION: RRF(k={}", qp.fusion.k)),
            "configured k {k}; trace fusion line mismatch:\n{trace}"
        );
    }
}

#[test]
fn render_trace_per_retriever_status_lines() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let trace = render_trace(&qp, &req, &sample_metadata());
    assert!(trace.contains("Semantic latency=7.5ms results=10 status=ok"));
    assert!(trace.contains("Lexical latency=12.0ms results=0 status=skipped(no query text)"));
}

#[test]
fn render_trace_includes_failure_and_timeout_status() {
    let mut meta = sample_metadata();
    meta.retriever_outcomes[0].status = RetrieverStatus::Timeout;
    meta.retriever_outcomes[1].status = RetrieverStatus::Failure("io".into());
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let trace = render_trace(&qp, &req, &meta);
    assert!(trace.contains("status=timeout"));
    assert!(trace.contains("status=failed(io)"));
}

#[test]
fn render_trace_filter_stats_arrow_format() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let trace = render_trace(&qp, &req, &sample_metadata());
    assert!(
        trace.contains("Filter chain: 10 → type 8 → temporal 7 → confidence 6 → tombstone 6 → supersession 5 → limit 3"),
        "trace did not contain expected arrow line:\n{trace}",
    );
}

#[test]
fn render_trace_total_latency_line() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let trace = render_trace(&qp, &req, &sample_metadata());
    assert!(trace.contains("TOTAL LATENCY: 22.4ms"));
}

// ---------------------------------------------------------------------------
// Determinism.
// ---------------------------------------------------------------------------

#[test]
fn render_is_deterministic() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let a = render_plan(&qp, &req);
    let b = render_plan(&qp, &req);
    assert_eq!(a, b);
    let meta = sample_metadata();
    let ta = render_trace(&qp, &req, &meta);
    let tb = render_trace(&qp, &req, &meta);
    assert_eq!(ta, tb);
}

// ---------------------------------------------------------------------------
// Session scope.
// ---------------------------------------------------------------------------

/// Strip every session clause from a rendered plan so the rest of the
/// report can be compared across requests.
fn without_session_clauses(rendered: &str) -> String {
    rendered
        .lines()
        .map(|line| match line.split_once(" | sessions") {
            Some((head, _)) => head.to_string(),
            None => line.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn render_plan_reports_all_sessions_when_request_names_none() {
    let req = req_with_text("topic");
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("sessions=all"), "{out}");
    assert!(
        !out.contains("sessions("),
        "an unscoped plan names no session: {out}"
    );
}

#[test]
fn render_plan_reports_the_default_session_as_a_named_scope() {
    let req = QueryRequest {
        text: Some("topic".into()),
        session_filter: vec![0],
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("sessions(1)=[0]"), "{out}");

    let unscoped_req = req_with_text("topic");
    let unscoped = render_plan(&plan(&unscoped_req).expect("plan"), &unscoped_req);
    assert_ne!(
        out, unscoped,
        "the default session must not render as the unscoped form"
    );
    assert!(
        !unscoped.contains("[0]"),
        "the unscoped form must not name session 0: {unscoped}"
    );
}

#[test]
fn render_plan_names_every_session_in_a_multi_session_scope() {
    let req = QueryRequest {
        text: Some("topic".into()),
        session_filter: vec![4, 0, 9],
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(out.contains("sessions(3)=[4, 0, 9]"), "{out}");
}

#[test]
fn render_plan_bounds_a_long_session_scope() {
    // The wire layer caps a session filter at 1024 entries.
    let req = QueryRequest {
        text: Some("topic".into()),
        session_filter: (0..1024).collect(),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert!(
        out.contains("sessions(1024)=[0, 1, 2, 3, 4, 5, 6, 7, +1016 more]"),
        "{out}"
    );
    for line in out.lines() {
        assert!(
            line.len() < 200,
            "a session scope keeps its line readable: {line}"
        );
    }
}

/// The graph walk gates on the session of every memory, typed edge and
/// statement it reaches, so EXPLAIN reports its scope exactly as it reports
/// the vector lane's.
#[test]
fn render_plan_reports_the_graph_lane_as_session_scoped() {
    let req = QueryRequest {
        text: Some("topic".into()),
        entity_anchor: Some(EntityId::new()),
        session_filter: vec![7],
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    let graph_line = out
        .lines()
        .find(|l| l.trim_start().starts_with("Graph:"))
        .expect("graph pre-filter line");
    assert!(graph_line.contains("sessions(1)=[7]"), "{graph_line}");
    let semantic_line = out
        .lines()
        .find(|l| l.trim_start().starts_with("Semantic:"))
        .expect("semantic pre-filter line");
    assert!(semantic_line.contains("sessions(1)=[7]"), "{semantic_line}");
}

/// A lane that gates is never reported as ungated — the claim does not
/// exist to be made.
#[test]
fn render_plan_never_reports_a_lane_as_ungated() {
    for session_filter in [vec![], vec![7], vec![7, 0]] {
        let req = QueryRequest {
            text: Some("topic".into()),
            entity_anchor: Some(EntityId::new()),
            session_filter,
            ..Default::default()
        };
        let qp = plan(&req).expect("plan");
        let out = render_plan(&qp, &req);
        assert!(!out.contains("not gated"), "{out}");
    }
}

/// An unscoped graph query reports the unscoped form, not a named scope:
/// the request narrowed to no session, so the walk admits every session.
#[test]
fn render_plan_reports_an_unscoped_graph_query_as_all_sessions() {
    let req = QueryRequest {
        text: Some("topic".into()),
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    let graph_line = out
        .lines()
        .find(|l| l.trim_start().starts_with("Graph:"))
        .expect("graph pre-filter line");
    assert!(graph_line.contains("sessions=all"), "{graph_line}");
    assert!(
        !graph_line.contains("sessions("),
        "an unscoped plan names no session: {graph_line}"
    );
}

#[test]
fn render_trace_reports_the_session_scope() {
    let req = QueryRequest {
        text: Some("topic".into()),
        session_filter: vec![3, 5],
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let trace = render_trace(&qp, &req, &sample_metadata());
    assert!(trace.contains("sessions(2)=[3, 5]"), "{trace}");
}

#[test]
fn a_session_scope_changes_nothing_the_engine_enforces() {
    let unscoped = QueryRequest {
        text: Some("topic".into()),
        kind_filter: vec![StatementKind::Fact],
        confidence_min: Some(0.5),
        ..Default::default()
    };
    let scoped = QueryRequest {
        session_filter: vec![0, 11],
        ..unscoped.clone()
    };

    let plan_unscoped = plan(&unscoped).expect("plan");
    let plan_scoped = plan(&scoped).expect("plan");

    // The plan carries the request's scope verbatim, in request order.
    assert_eq!(plan_unscoped.session_scope, unscoped.session_filter);
    assert_eq!(plan_scoped.session_scope, scoped.session_filter);

    // The post-fusion chain is the same chain either way.
    assert_eq!(
        format!("{:?}", plan_unscoped.post_filters),
        format!("{:?}", plan_scoped.post_filters),
    );

    // Every retriever keeps the same config and the same push-down filter.
    assert_eq!(plan_unscoped.retrievers.len(), plan_scoped.retrievers.len());
    for (a, b) in plan_unscoped
        .retrievers
        .iter()
        .zip(plan_scoped.retrievers.iter())
    {
        assert_eq!(a.retriever, b.retriever);
        assert_eq!(format!("{:?}", a.config), format!("{:?}", b.config));
        assert_eq!(format!("{:?}", a.pre_filter), format!("{:?}", b.pre_filter));
    }
    assert_eq!(plan_unscoped.limit, plan_scoped.limit);

    // Everything the report says apart from the scope is identical.
    assert_eq!(
        without_session_clauses(&render_plan(&plan_unscoped, &unscoped)),
        without_session_clauses(&render_plan(&plan_scoped, &scoped)),
    );
}

// ---------------------------------------------------------------------------
// The QUERY echo.
// ---------------------------------------------------------------------------

/// The report names the query it explains. This line reaches an HTTP client as
/// `plan_text` on `POST /v1/query/explain`, and a report that cannot name its
/// query cannot be matched to the query that produced it.
#[test]
fn render_plan_echoes_the_caller_query_text() {
    let req = req_with_text("what did we decide about the budget");
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert_eq!(
        out.lines().next(),
        Some("QUERY: \"what did we decide about the budget\""),
        "{out}"
    );
    assert!(!out.contains("see request text in calling layer"), "{out}");
}

/// TRACE renders the plan sections through the same path, so it carries the
/// same echo.
#[test]
fn render_trace_echoes_the_caller_query_text() {
    let req = req_with_text("budget");
    let qp = plan(&req).expect("plan");
    let trace = render_trace(&qp, &req, &sample_metadata());
    assert!(trace.starts_with("QUERY: \"budget\"\n"), "{trace}");
}

/// A request with no cue text is a real plan — the router adds a semantic lane
/// on a bare entity anchor — so the line reports the absence instead of
/// inventing a query.
#[test]
fn render_plan_reports_no_query_text_when_the_request_carries_none() {
    let req = QueryRequest {
        entity_anchor: Some(EntityId::new()),
        ..Default::default()
    };
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert_eq!(out.lines().next(), Some("QUERY: <none>"), "{out}");
}

/// The echo is escaped and bounded. The report is read by line prefix and the
/// text is caller-supplied, so a newline in the cue must not be able to forge a
/// line of the report; and the wire layer admits 16 KiB of cue text, which is
/// not a line.
#[test]
fn render_plan_query_echo_is_escaped_and_bounded() {
    let req = req_with_text("topic\n  POST_FILTERS: none");
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    assert_eq!(
        out.lines()
            .filter(|l| l.trim_start().starts_with("POST_FILTERS:"))
            .count(),
        1,
        "a newline in the cue text must not forge a second POST_FILTERS line:\n{out}"
    );
    let first = out.lines().next().expect("first line");
    assert!(
        first.contains("\\n"),
        "the newline must be escaped: {first}"
    );

    let req = req_with_text(&"x".repeat(2000));
    let qp = plan(&req).expect("plan");
    let out = render_plan(&qp, &req);
    let first = out.lines().next().expect("first line");
    assert!(first.contains("more bytes)"), "{first}");
    assert!(
        first.len() < 600,
        "the echo stays one readable line, got {} bytes",
        first.len()
    );
}
