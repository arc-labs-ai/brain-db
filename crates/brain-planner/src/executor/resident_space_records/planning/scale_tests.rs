use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_metadata::{
    ensure_lexical_key, lexical_key, BuildStep, InMemoryEntityKeys, TermDigest, TermSummaryBuild,
};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use proptest::prelude::*;
use redb::{Database, ReadableDatabase};
use tempfile::TempDir;
use uuid::Uuid;

use super::*;
use crate::config::PlannerConfig;
use crate::executor::ProcessLexicalAnalyzer;
use crate::plan::recall::{ReadInstant, SlotRequest};
use crate::query::{
    AccessStrategy, AnnState, AnnTopK, BoundQuery, Fuse, Hydrate, LexicalTopK, Limit, LogicalPlan,
    PhysicalPlan, QueryScope, RowPredicateSummary, SpacePlanContext, VectorAccessStats,
    VectorCosts, EXACT_RECALL_BUDGET,
};

// The fixture files every term into a single namespace and space.
const NAMESPACE: u32 = 1;
const SPACE: SpaceId = SpaceId(Uuid::nil());
// The bound query's vector width only has to match its own ANN lane.
const DIMENSION: usize = 8;

/// The production analyzer, counting how often planning analyses a cue and how many
/// terms it hands back.
struct Counting {
    calls: AtomicUsize,
    terms: AtomicUsize,
}

impl LexicalAnalyzer for Counting {
    fn fingerprint(&self) -> brain_metadata::AnalyzerFingerprint {
        brain_metadata::AnalyzerFingerprint::new([0x17; 32])
    }

    fn terms(&self, text: &str, out: &mut Vec<String>) {
        let before = out.len();
        ProcessLexicalAnalyzer.terms(text, out);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.terms.fetch_add(out.len() - before, Ordering::Relaxed);
    }
}

fn word(rank: usize) -> String {
    format!("term{rank}")
}

fn analysed(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    ProcessLexicalAnalyzer.terms(text, &mut terms);
    terms.sort_unstable();
    terms.dedup();
    terms
}

/// A summary built from an empty generation under `budget_bytes`, then fed `filings`
/// memories whose distinct terms are drawn from `vocabulary` ranks. Rank r is filed into
/// `1 + r % spread` memories, so the vocabulary has frequent and rare terms.
fn summary(budget_bytes: usize, vocabulary: usize, spread: usize) -> (TermSummary, TempDir) {
    let dir = TempDir::new().unwrap();
    let db = Database::create(dir.path().join("records.redb")).unwrap();
    let keys = InMemoryEntityKeys::new([0; brain_crypto::DATA_KEY_LEN]);
    let write = db.begin_write().unwrap();
    ensure_lexical_key(&write, Some(&keys), NAMESPACE, SPACE).unwrap();
    write.commit().unwrap();
    let read = db.begin_read().unwrap();
    let key = lexical_key(&read, Some(&keys), NAMESPACE, SPACE).unwrap();
    let mut build = TermSummaryBuild::start(read, key, budget_bytes).unwrap();
    while build.step(NonZeroUsize::MAX).unwrap() == BuildStep::More {}
    let summary = build.finish().unwrap();

    for rank in 0..vocabulary {
        let digests: Vec<TermDigest> = analysed(&word(rank))
            .iter()
            .map(|term| summary.digest(term))
            .collect();
        for _ in 0..=rank % spread {
            summary.file(&digests);
        }
    }
    (summary, dir)
}

fn counts(rows: u64, edges: u64, claims: u64) -> PlanningCounts {
    PlanningCounts::new(
        rows,
        edges,
        claims,
        LexicalState::Ready,
        1,
        rows,
        PostingsTotals::default(),
    )
}

fn ready(planning: &SpacePlanning, summary: TermSummary) {
    planning.stats("", &ProcessLexicalAnalyzer).unwrap();
    let ticket = planning.pin().unwrap();
    assert_eq!(
        planning.install(ticket, summary, planning.counts()),
        TermSummaryInstall::Installed
    );
}

fn scope() -> QueryScope {
    let namespace = NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap();
    let identity =
        SpaceIdentity::new(namespace, SpaceId(Uuid::from_u128(2)), Uuid::from_u128(3)).unwrap();
    QueryScope::from_authorized(identity)
}

/// The operator tree of a plan, naming a vector leaf without its path: the vector path is
/// the one choice planning makes from the row count, by design.
fn shape(plan: &PhysicalPlan, out: &mut Vec<String>) {
    match plan {
        PhysicalPlan::Access(leaf) => out.push(match leaf.strategy() {
            AccessStrategy::Vector(_) => "vector".to_owned(),
            strategy => format!("{strategy:?}/{:?}", plan.budget()),
        }),
        PhysicalPlan::Unary(node) => {
            out.push(format!("{:?}", node.operator()));
            shape(node.input(), out);
        }
        PhysicalPlan::Fuse(node) => {
            out.push(format!("fuse/{}", node.inputs().len()));
            for input in node.inputs() {
                shape(input, out);
            }
        }
        PhysicalPlan::Rows(node) => out.push(node.contract().name().to_owned()),
    }
}

fn plan_shape(
    stats: SpaceStats,
    rows: u64,
    cue: &str,
    facet: Option<crate::query::PredicateMatches>,
) -> Vec<String> {
    let config = PlannerConfig::default();
    let bound = BoundQuery::new(
        scope(),
        Some(cue),
        Some(DIMENSION),
        facet.map_or(RowPredicateSummary::Unfiltered, |_| {
            RowPredicateSummary::Filtered
        }),
        10,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap();
    let lanes = vec![
        LogicalPlan::AnnTopK(AnnTopK::new(&bound, DIMENSION, 12).unwrap()),
        LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 12).unwrap()),
    ];
    let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(fused, 10).unwrap());
    let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let access = VectorAccessStats::new(
        AnnState::Ready {
            nodes: rows,
            tombstoned: 0,
        },
        VectorCosts::new(
            Some(Duration::from_micros(1)),
            Some(Duration::from_micros(50)),
            Some(Duration::from_millis(1)),
        ),
        Duration::from_millis(500),
        NonZeroUsize::MIN,
    );
    let access = facet.map_or(access, |matches| {
        access.with_admitted(crate::query::AdmittedRows::Filtered {
            matches,
            tombstones: false,
        })
    });
    let context = SpacePlanContext::new(
        &config,
        stats.with_vector_access(access),
        EXACT_RECALL_BUDGET,
    );
    let request = SlotRequest::new(bound.scope(), cue, ReadInstant::at_unix_nanos(1));
    let planned = PhysicalPlan::lower_exact_recall_planned_with_slots(
        &bound, &logical, None, &context, request, None,
    )
    .unwrap();
    let mut out = Vec::new();
    shape(planned.plan().pipeline().unwrap(), &mut out);
    out.push(format!("{:?}", planned.ranked_plan().unwrap().reverse()));
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Planning analyses the cue once and reads one summary estimate per distinct cue term.
    /// Neither the row counts nor the vocabulary size changes that work, its estimate, or the
    /// plan's operator tree.
    #[test]
    fn planning_work_is_independent_of_space_size(
        small_rows in 1u64..=1_000,
        large_rows in 1_000_000u64..=1_000_000_000,
        edges in 0u64..=1_000_000_000,
        claims in 1u64..=1_000_000_000,
        budget_bytes in 1_024usize..=16_384,
        vocabulary_per_counter in prop_oneof![Just(0usize), 1usize..=4],
        spread in 1usize..=7,
        cue in prop::collection::vec(0usize..=8_192, 1..12),
    ) {
        let (built, _dir) = summary(budget_bytes, 0, 1);
        let capacity = built.capacity();
        // A sparse summary holds every term exactly; a full one has evicted some.
        let vocabulary = if vocabulary_per_counter == 0 {
            capacity / 2
        } else {
            capacity * vocabulary_per_counter
        }
        .max(1);
        let (summary, _dir) = summary(budget_bytes, vocabulary, spread);
        let text = cue.iter().map(|&rank| word(rank)).collect::<Vec<_>>().join(" ");
        let distinct = analysed(&text);

        let planning = SpacePlanning::new(counts(small_rows, edges, claims), budget_bytes);
        ready(&planning, summary);
        let serving = planning.serving().unwrap();
        let expected = distinct.iter().fold(0u64, |sum, term| {
            sum.saturating_add(serving.estimate(&serving.digest(term)))
        });

        let mut observed = Vec::new();
        for rows in [small_rows, large_rows] {
            planning.publish(Ok::<_, &str>(counts(rows, edges, claims)));
            prop_assert_eq!(planning.state(), TermSummaryState::Ready);
            for repeated in [text.clone(), format!("{text} {text}")] {
                let analyzer = Counting {
                    calls: AtomicUsize::new(0),
                    terms: AtomicUsize::new(0),
                };
                let stats = planning.stats(&repeated, &analyzer).unwrap();
                prop_assert_eq!(analyzer.calls.load(Ordering::Relaxed), 1);
                prop_assert_eq!(
                    stats.counts().unwrap().lexical_postings_estimate(),
                    Some(expected)
                );
                prop_assert_eq!(stats.rows(), Some(rows));
                observed.push(plan_shape(stats, rows, &repeated, None));
            }
        }
        for shape in &observed[1..] {
            prop_assert_eq!(shape, &observed[0]);
        }
    }
}

#[test]
fn facet_filtered_planning_work_is_independent_of_space_size() {
    use super::{CurrentFacets, FacetSet, FacetTotals, MatchFacet};
    use crate::query::PredicateMatches;

    let small = 1_000;
    let large = 1_000_000;
    let planning = SpacePlanning::new(counts(small, 0, 0), 16_384);
    let ticket = planning.pin_facets().unwrap();
    let mut facets = FacetSet::new(planning.facet_budget_bytes(), None);
    let facet = MatchFacet::Session(brain_core::SessionId(1));
    facets.row_change(None, Some(CurrentFacets::new(1, 1)));
    facets.reconcile(
        FacetTotals {
            current: Some(1),
            speaker_postings: Some(0),
        },
        None,
    );
    assert!(planning.install_facets(ticket, 0, facets));

    let before = super::super::planning_count_reads_on_this_thread();
    let shapes = [small, large].map(|rows| {
        planning.publish(Ok::<_, &str>(counts(rows, 0, 0)));
        let observed = planning.predicate_matches(facet.into());
        assert_eq!(observed, PredicateMatches::exactly(1));
        plan_shape(
            counts(rows, 0, 0).space_stats(None).unwrap(),
            rows,
            "cue",
            Some(observed),
        )
    });
    assert_eq!(shapes[0], shapes[1]);
    assert_eq!(super::super::planning_count_reads_on_this_thread(), before);
}
