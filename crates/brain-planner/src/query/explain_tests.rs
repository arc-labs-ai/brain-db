use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::super::{AnnTopK, BoundQuery, Fuse, LexicalTopK, OperatorBudget};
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
        leaf(
            AccessStrategy::ExactVectorScan { row_cap: 6 },
            Estimate::Estimated(4),
        ),
        leaf(AccessStrategy::GenerationPostings, Estimate::Exact(0)),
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
}

#[test]
fn physical_explain_is_deterministic() {
    let plan = physical(&bound("cue", &[1.0, 2.0]));
    let rendered = plan.explain();
    assert_eq!(rendered, plan.explain());
    assert_eq!(
        rendered.lines().skip(1).collect::<Vec<_>>(),
        [
            "  Limit limit=1 budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "    Fuse rrf_k=60 budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "      Access strategy=ExactVectorScan row_cap=6 budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=estimated(4)",
            "      Access strategy=GenerationPostings budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=exact(0)",
        ],
    );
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
    let rendered = known.explain(bound.limit(), Some(&conditional));
    assert_eq!(
        rendered.lines().skip(1).collect::<Vec<_>>(),
        [
            "  effective_limit=1 cost=unknown",
            "  Access strategy=GenerationPostings budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=exact(0)",
            "  If embedding is available choice=estimated/deferred",
            "    Limit limit=1 budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "      Fuse rrf_k=60 choice=estimated/deferred budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=unknown",
            "        Access strategy=ExactVectorScan row_cap=6 choice=estimated/deferred budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=estimated(4)",
            "        Access strategy=GenerationPostings budget(rows=8, candidates=4, bytes=256, fanout=2) estimate=exact(0)",
        ],
    );
    assert!(!rendered.contains(cue));
    for component in vector {
        assert!(!rendered.contains(&component.to_string()));
    }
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
    for output in [rendered, physical(&bound).explain()] {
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
    let rendered = plan.explain();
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
        physical(&bound).explain().lines().next().unwrap(),
        format!("PhysicalPlan {expected_scope}"),
    );
}
