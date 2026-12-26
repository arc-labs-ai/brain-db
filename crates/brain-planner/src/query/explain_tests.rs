use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::super::{
    AdmittedRows, AnnRefusal, AnnState, AnnTopK, BoundQuery, ClaimCell, ClaimLookup, Fuse,
    GraphExpand, Hydrate, IvfAccess, IvfCosts, IvfReady, LexicalTopK, Limit, OperatorBudget,
    PredicateMatches, RecallTarget, TxnOverlay, VectorAccessStats, VectorCosts,
};
use super::*;

fn bound(cue: &str, vector: &[f32]) -> BoundQuery {
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes(Uuid::from_u128(1).into_bytes()),
        SpaceId(Uuid::from_u128(2)),
        Uuid::from_u128(3),
    )
    .expect("valid test identity");
    BoundQuery::new(
        QueryScope::from_authorized(identity),
        Some(cue),
        Some(vector.len()),
        RowPredicateSummary::Unfiltered,
        1,
        Instant::now() + Duration::from_secs(60),
    )
    .expect("valid bound query")
}

fn physical(bound: &BoundQuery) -> PhysicalPlan {
    let budget = OperatorBudget::new(8, 4, 256, 2);
    let leaf = |strategy, estimate| {
        PhysicalPlan::leaf(bound, bound.scope(), strategy, budget, estimate).expect("valid access")
    };
    let fuse = PhysicalPlan::fuse(
        vec![
            leaf(
                AccessStrategy::Vector(VectorAccess::unplanned()),
                Estimate::Estimated(4),
            ),
            leaf(AccessStrategy::GenerationPostings, Estimate::Exact(0)),
        ],
        NonZeroU32::new(60).unwrap(),
        budget,
        Estimate::Unknown,
    )
    .expect("valid fusion");
    PhysicalPlan::unary(
        fuse,
        UnaryOperator::Limit(NonZeroUsize::MIN),
        budget,
        Estimate::Unknown,
    )
    .unwrap()
}

#[test]
fn physical_explain_is_deterministic() {
    let plan = ExactRecallPlan::Pipeline(physical(&bound("cue", &[1.0, 2.0])));
    let rendered = plan.explain(NonZeroUsize::MIN, None, &SpaceStats::unknown());
    assert_eq!(
        rendered,
        plan.explain(NonZeroUsize::MIN, None, &SpaceStats::unknown())
    );
    assert_eq!(
        rendered.lines().skip(2).collect::<Vec<_>>(),
        [
            "  Limit limit=1 budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "    Fuse rrf_k=60 budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "      Access strategy=Vector path=exact rows=unknown estimate_us=unknown share_us=deadline regime=unfiltered budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=estimated(4)",
            "      Access strategy=GenerationPostings budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=exact(0)",
        ],
    );
}

#[test]
fn explain_prints_the_vector_regime_and_its_parameters() {
    // One code per list, with half the rows admitted. A code costs half an exact read.
    let lists = NonZeroU64::new(4).unwrap();
    let matches = lists.get() / 2;
    let code = Duration::from_micros(1);
    let costs = VectorCosts::new(Some(code * 2), None, Some(Duration::ZERO)).with_ivf(
        IvfCosts::new(None, None, None, None, Some(code), None, None),
    );
    let stats = VectorAccessStats::new(
        AnnState::Absent,
        costs,
        Duration::from_secs(1),
        NonZeroUsize::MIN,
    );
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
    .unwrap()
    .with_target(RecallTarget::new(0.95).unwrap());
    let exact = stats.with_admitted(AdmittedRows::Filtered {
        matches: PredicateMatches::exactly(matches),
        tombstones: false,
    });
    let upper_bound = stats.with_admitted(AdmittedRows::Filtered {
        matches: PredicateMatches::at_most(matches),
        tombstones: false,
    });
    let bound = bound("cue", &[1.0]);
    for (stats, expected, parameters) in [
        (exact, "regime=over-matches", format!(" matches={matches}")),
        (
            exact.with_ivf(IvfAccess::Ready(ready.with_current_list_map())),
            "path=ivf regime=match-aware lists=2/4 target_r10=0.95 rerank_est=0 io_rounds=2 estimate_us=1 share_us=",
            format!(" matches={matches}"),
        ),
        (
            upper_bound.with_ivf(IvfAccess::Ready(ready)),
            "path=ivf regime=deepened lists=2/4 target_r10=0.95 rerank_est=0 io_rounds=2 estimate_us=2 share_us=",
            " extra_round=true".into(),
        ),
        (
            exact.with_ivf(IvfAccess::Ready(ready)),
            "path=ivf regime=deepened lists=2/4 target_r10=0.95 rerank_est=0 io_rounds=2 estimate_us=2 share_us=",
            String::new(),
        ),
        (stats.for_filtered_read(), "regime=scan-filtered", String::new()),
    ] {
        let access = VectorAccess::plan(lists.get(), &stats, bound.limit());
        let leaf = PhysicalPlan::leaf(
            &bound,
            bound.scope(),
            AccessStrategy::Vector(access),
            OperatorBudget::default(),
            Estimate::Unknown,
        )
        .unwrap();
        let rendered =
            ExactRecallPlan::Pipeline(leaf).explain(bound.limit(), None, &SpaceStats::unknown());
        assert!(
            rendered.contains(expected) && rendered.contains(&format!("{parameters} budget(")),
            "{rendered}"
        );
    }
}

#[test]
fn exact_recall_explain_marks_conditional_access_and_rank() {
    let cue = "cue sentinel";
    let vector = [987.125, -654.75];
    let bound = bound(cue, &vector);
    let known = ExactRecallPlan::Pipeline(
        PhysicalPlan::leaf(
            &bound,
            bound.scope(),
            AccessStrategy::GenerationPostings,
            OperatorBudget::new(8, 4, 256, 2),
            Estimate::Exact(0),
        )
        .unwrap(),
    );
    let conditional = ExactRecallPlan::Pipeline(physical(&bound));
    let stats = SpaceStats::unknown();
    let rendered = known.explain(bound.limit(), Some(&conditional), &stats);
    let known_cost = format!(
        "  effective_limit=1 cost={:.3}ms",
        known.estimated_cost_ms(&stats, false)
    );
    let conditional_cost = format!(
        "  If embedding is available choice=estimated/deferred cost={:.3}ms",
        conditional.estimated_cost_ms(&stats, false)
    );
    assert_eq!(
        rendered.lines().skip(1).collect::<Vec<_>>(),
        [
            known_cost.as_str(),
            "  Access strategy=GenerationPostings budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=exact(0)",
            conditional_cost.as_str(),
            "    Limit limit=1 budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "      Fuse rrf_k=60 choice=estimated/deferred budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "        Access strategy=Vector path=exact rows=unknown estimate_us=unknown share_us=deadline regime=unfiltered choice=estimated/deferred budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=estimated(4)",
            "        Access strategy=GenerationPostings budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=exact(0)",
        ],
    );
    assert!(!rendered.contains(cue));
    for component in vector {
        assert!(!rendered.contains(&component.to_string()));
    }
}

#[test]
fn explain_renders_four_lane_fuse() {
    let bound = bound("cue", &[1.0]);
    let budget = OperatorBudget::new(8, 4, 256, 2);
    let leaf = |strategy| {
        PhysicalPlan::leaf(&bound, bound.scope(), strategy, budget, Estimate::Unknown)
            .expect("valid access")
    };
    let plan = PhysicalPlan::fuse(
        vec![
            leaf(AccessStrategy::GenerationPostings),
            leaf(AccessStrategy::Vector(VectorAccess::unplanned())),
            leaf(AccessStrategy::Graph),
            leaf(AccessStrategy::Claim),
        ],
        NonZeroU32::new(60).unwrap(),
        budget,
        Estimate::Unknown,
    )
    .expect("valid four-lane fusion");

    let rendered =
        ExactRecallPlan::Pipeline(plan).explain(NonZeroUsize::MIN, None, &SpaceStats::unknown());
    let lines = rendered.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 7);
    for (line, prefix) in lines.iter().skip(2).zip([
        "  Fuse rrf_k=60 ",
        "    Access strategy=GenerationPostings ",
        "    Access strategy=Vector path=exact rows=unknown estimate_us=unknown share_us=deadline regime=unfiltered ",
        "    Access strategy=Graph ",
        "    Access strategy=Claim ",
    ]) {
        assert!(
            line.starts_with(prefix),
            "expected {prefix:?}, got {line:?}"
        );
    }
}

#[test]
fn explain_renders_txn_overlay() {
    let bound = bound("cue", &[1.0]);
    let budget = OperatorBudget::default();
    let input = PhysicalPlan::leaf(
        &bound,
        bound.scope(),
        AccessStrategy::GenerationPostings,
        budget,
        Estimate::Unknown,
    )
    .unwrap();
    let plan =
        PhysicalPlan::unary(input, UnaryOperator::TxnOverlay, budget, Estimate::Unknown).unwrap();

    let rendered =
        ExactRecallPlan::Pipeline(plan).explain(NonZeroUsize::MIN, None, &SpaceStats::unknown());
    let lines = rendered.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 4);
    assert!(lines[2].starts_with("  TxnOverlay budget("));
    assert!(lines[3].starts_with("    Access strategy=GenerationPostings"));
}

#[test]
fn exact_recall_explain_renders_graph_overlay_and_claim_lane() {
    let bound = bound("cue", &[1.0]);
    let ann = || LogicalPlan::AnnTopK(AnnTopK::new(&bound, 1, 4).unwrap());
    let lexical = || LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 4).unwrap());
    let seeds = LogicalPlan::Fuse(Fuse::new(vec![ann(), lexical()]).unwrap());
    let graph = LogicalPlan::GraphExpand(GraphExpand::new(seeds, 1, 1).unwrap());
    let fused = LogicalPlan::Fuse(Fuse::new(vec![ann(), lexical(), graph]).unwrap());
    let overlay = LogicalPlan::TxnOverlay(TxnOverlay::new(fused).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(overlay, 1).unwrap());
    let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let cell = ClaimCell::new([7; 16], "ns:private-predicate").unwrap();
    let claim = ClaimLookup::new(&bound, cell).unwrap();
    let plan = PhysicalPlan::lower_exact_recall_with_claims(&bound, &logical, Some(&claim))
        .expect("valid claimed plan");

    let rendered = plan.explain(bound.limit(), None, &SpaceStats::unknown());
    let operators = rendered
        .lines()
        .skip(2)
        .map(|line| line.split(" budget(").next().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        operators,
        [
            "  Hydrate include_edges=false",
            "    Limit limit=1",
            "      TxnOverlay",
            "        Fuse rrf_k=30",
            "          Access strategy=Vector path=exact rows=unknown estimate_us=unknown share_us=deadline regime=unfiltered",
            "          Access strategy=GenerationPostings",
            "          Access strategy=Graph",
            "  ClaimLookup beside=ranked",
            "    Access strategy=Claim",
        ],
    );
    assert!(!rendered.contains("private-predicate"));
}

#[test]
fn explain_omits_cue_and_vector() {
    let cue = "private query payload";
    let vector = [987.125, -654.75];
    let bound = bound(cue, &vector);
    let ann = LogicalPlan::AnnTopK(AnnTopK::new(&bound, vector.len(), 1).unwrap());
    let lexical = LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 1).unwrap());
    let logical = LogicalPlan::Fuse(Fuse::new(vec![ann, lexical]).unwrap());
    let rendered = logical.explain();
    assert_eq!(
        rendered.lines().skip(1).collect::<Vec<_>>(),
        [
            "  Fuse estimate=unknown",
            "    AnnTopK k=1 vector_dimension=2 estimate=unknown",
            "    LexicalTopK k=1 estimate=unknown",
        ],
    );
    for output in [
        rendered,
        ExactRecallPlan::Pipeline(physical(&bound)).explain(
            NonZeroUsize::MIN,
            None,
            &SpaceStats::unknown(),
        ),
    ] {
        assert!(!output.contains(cue));
        for component in vector {
            assert!(!output.contains(&component.to_string()));
        }
    }
}

#[test]
fn explain_marks_unknown_estimates() {
    let bound = bound("cue", &[1.0]);
    let plan = PhysicalPlan::leaf(
        &bound,
        bound.scope(),
        AccessStrategy::GenerationPostings,
        OperatorBudget::default(),
        Estimate::Unknown,
    )
    .unwrap();
    let rendered =
        ExactRecallPlan::Pipeline(plan).explain(NonZeroUsize::MIN, None, &SpaceStats::unknown());
    assert!(rendered.ends_with(" estimate=unknown\n"));
    assert_eq!(rendered.matches("estimate=").count(), 1);
}

#[test]
fn explain_names_generation_identity() {
    let bound = bound("cue", &[1.0]);
    let logical = LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 1).unwrap());
    let identity = bound.scope().identity();
    let expected_scope = format!(
        "namespace={} space={} generation={}",
        identity.namespace(),
        identity.space().0,
        identity.generation(),
    );
    assert_eq!(
        logical.explain().lines().next().unwrap(),
        format!("LogicalPlan {expected_scope}"),
    );
    assert_eq!(
        ExactRecallPlan::Pipeline(physical(&bound))
            .explain(NonZeroUsize::MIN, None, &SpaceStats::unknown())
            .lines()
            .next()
            .unwrap(),
        format!("PhysicalPlan {expected_scope}"),
    );
}

#[test]
fn exact_recall_explain_renders_each_cost() {
    use brain_storage::wal::Lsn;

    use super::super::{LexicalState, SpaceCounts, SpaceStats, VectorResidency};

    let bound = bound("cue", &[1.0, 2.0]);
    let hydrated = |ranked| {
        let limited = LogicalPlan::Limit(Limit::new(ranked, 1).unwrap());
        LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap())
    };
    let lexical = || LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 1).unwrap());
    let ann = LogicalPlan::AnnTopK(AnnTopK::new(&bound, 2, 1).unwrap());
    let known = PhysicalPlan::lower_exact_recall(&bound, &hydrated(lexical())).unwrap();
    let fused = LogicalPlan::Fuse(Fuse::new(vec![ann, lexical()]).unwrap());
    let embedded = PhysicalPlan::lower_exact_recall(&bound, &hydrated(fused)).unwrap();
    let stats = SpaceStats::observed(
        SpaceCounts::new(1_000, 1_000, 0, 0).unwrap(),
        LexicalState::Ready,
        VectorResidency::OnDisk,
        Lsn(1),
        0,
    )
    .unwrap();

    let rendered = known.explain(bound.limit(), Some(&embedded), &stats);
    let known_cost = known.estimated_cost_ms(&stats, false);
    let embedded_cost = embedded.estimated_cost_ms(&stats, false);
    assert!(known_cost > 0.0 && embedded_cost > known_cost);
    let lines = rendered.lines().collect::<Vec<_>>();
    assert_eq!(
        lines[1],
        format!("  effective_limit=1 cost={known_cost:.3}ms")
    );
    assert!(lines.contains(
        &format!("  If embedding is available choice=estimated/deferred cost={embedded_cost:.3}ms")
            .as_str()
    ));
}

#[test]
fn explain_shows_the_planned_vector_path_with_its_estimate_share_and_index_refusal() {
    let bound = bound("cue", &[1.0]);
    let rows = 10_000;
    let ef_search = NonZeroUsize::new(16).unwrap();
    let stats = VectorAccessStats::new(
        AnnState::Ready {
            nodes: rows,
            tombstoned: 0,
        },
        VectorCosts::new(
            Some(Duration::from_millis(1)),
            Some(Duration::from_millis(2)),
            Some(Duration::from_millis(3)),
        ),
        Duration::from_millis(100),
        ef_search,
    );
    let ann = VectorAccess::plan(rows, &stats, NonZeroUsize::MIN);
    let bounded = VectorAccess::plan(
        rows,
        &VectorAccessStats::new(
            AnnState::Absent,
            stats.costs(),
            stats.time_left(),
            ef_search,
        ),
        NonZeroUsize::MIN,
    );
    // A budget that holds a thousand nodes refuses the space's ten thousand before a build.
    let refusal = AnnRefusal::check(rows, 648, 648 * 1_000).unwrap_err();
    let refused = VectorAccess::plan(
        rows,
        &VectorAccessStats::new(
            AnnState::Refused(refusal),
            stats.costs(),
            stats.time_left(),
            ef_search,
        ),
        NonZeroUsize::MIN,
    );
    let micros = |value: Option<Duration>| value.unwrap().as_micros();
    for (access, expected) in [
        (
            refused,
            format!(
                "Access strategy=Vector path=exact-bounded rows={rows} estimate_us={} share_us={} regime=unfiltered index=disk(rows={rows} bytes_per_node=648 needed_bytes=6480000 available_bytes=648000)",
                micros(refused.estimate()),
                micros(refused.share()),
            ),
        ),
        (
            ann,
            format!(
                "Access strategy=Vector path=ann ef={ef_search} rescore_rows={ef_search} rows={rows} estimate_us={} share_us={} regime=unfiltered",
                micros(ann.estimate()),
                micros(ann.share()),
            ),
        ),
        (
            bounded,
            format!(
                "Access strategy=Vector path=exact-bounded rows={rows} estimate_us={} share_us={} regime=unfiltered",
                micros(bounded.estimate()),
                micros(bounded.share()),
            ),
        ),
    ] {
        let leaf = PhysicalPlan::leaf(
            &bound,
            bound.scope(),
            AccessStrategy::Vector(access),
            OperatorBudget::default(),
            Estimate::Exact(rows),
        )
        .unwrap();
        let rendered =
            ExactRecallPlan::Pipeline(leaf).explain(NonZeroUsize::MIN, None, &SpaceStats::unknown());
        let line = rendered.lines().nth(2).unwrap();
        assert_eq!(line.split(" budget(").next().unwrap().trim_start(), expected);
    }
}

#[test]
fn physical_row_explain_shows_the_seek_without_disclosing_its_key() {
    use super::super::{
        Field, NullOrder, QueryBudget, ReadSource, RelationOccurrence, RowOperator, RowShape,
        Scalar, ScalarType, SortDirection, SortKey, Var,
    };
    let query = bound("cue", &[1.0]);
    let scope = query.scope();
    let var = Var(0);
    let source = ReadSource::new(
        "ordered_values",
        RelationOccurrence(0),
        RowShape::new(vec![Field::required(var, ScalarType::Text)]).unwrap(),
        vec![SortKey {
            var,
            direction: SortDirection::Ascending,
            nulls: NullOrder::Last,
        }],
    )
    .unwrap();
    let rows = RowPlan::new(
        scope,
        RowOperator::Seek {
            source,
            constraint: SeekConstraint::Prefix(Box::new([(
                var,
                Scalar::Text("private-key".into()),
            )])),
        },
        vec![],
    )
    .unwrap();
    let plan = PhysicalPlan::lower_rows(
        &rows,
        None,
        QueryBudget::new(OperatorBudget::new(8, 8, 256, 0)),
        query.deadline(),
    )
    .unwrap();
    let rendered = plan.explain();
    assert!(
        rendered.contains("Seek access=prefix source=ordered_values work=unknown frontier_bytes=0")
    );
    assert!(!rendered.contains("private-key"));
}
