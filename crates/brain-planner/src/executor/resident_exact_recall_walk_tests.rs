use std::collections::HashMap;
use std::ops::Range;
use std::time::Duration;

use brain_core::{word_set, EntityId, EntityTypeId, MemoryId, PredicateId, StatementId};
use brain_metadata::tables::entity_mention::StoredValue;
use brain_metadata::{RefusalCounts, StepEdge, StepEnd, StepFar, StepOutcome};

use super::{walk, WalkCompletion, WalkGraph, WalkLimits, WalkReport, WalkStop};
use crate::plan::recall::{
    AnswerTypeCandidate, ChainAnchor, ChainAnswer, ChainStep, JoinedStep, RelationChain,
    SlotResolution, StepEnds,
};

/// One stored claim of an in-memory graph.
struct Claim {
    id: StatementId,
    subject: EntityId,
    predicate: PredicateId,
    object: StepFar,
    confidence: f32,
    evidence: Vec<MemoryId>,
    event_at: Option<u64>,
}

/// An in-memory graph that counts what a walk reads and charges each range
/// read `per_read` of the request's time.
struct Graph {
    claims: Vec<Claim>,
    classes: HashMap<EntityId, AnswerTypeCandidate>,
    spellings: HashMap<(EntityId, MemoryId), String>,
    time_left: Duration,
    per_read: Duration,
    reads: Vec<(EntityId, PredicateId, StepEnd, u32)>,
    rows: u32,
}

impl Graph {
    fn new() -> Self {
        Self {
            claims: Vec::new(),
            classes: HashMap::new(),
            spellings: HashMap::new(),
            time_left: Duration::from_secs(1),
            per_read: Duration::from_micros(10),
            reads: Vec::new(),
            rows: 0,
        }
    }

    fn claim(
        &mut self,
        subject: EntityId,
        predicate: PredicateId,
        object: EntityId,
    ) -> StatementId {
        self.weighted(subject, predicate, object, 0.9)
    }

    fn weighted(
        &mut self,
        subject: EntityId,
        predicate: PredicateId,
        object: EntityId,
        confidence: f32,
    ) -> StatementId {
        let id = StatementId::new();
        self.claims.push(Claim {
            id,
            subject,
            predicate,
            object: StepFar::Entity(object),
            confidence,
            evidence: vec![memory(self.claims.len() as u64 + 1)],
            event_at: None,
        });
        id
    }
}

impl WalkGraph for Graph {
    type Error = std::convert::Infallible;

    fn step(
        &mut self,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
        take: u32,
        out: &mut Vec<StepEdge>,
    ) -> Result<StepOutcome, Self::Error> {
        self.time_left = self.time_left.saturating_sub(self.per_read);
        self.reads.push((entity, sense, end, take));
        let mut outcome = StepOutcome::default();
        let range = self.claims.iter().filter(|claim| {
            claim.predicate == sense
                && match end {
                    StepEnd::Subject => claim.subject == entity,
                    StepEnd::Object => claim.object == StepFar::Entity(entity),
                }
        });
        for claim in range {
            if outcome.rows == take {
                outcome.more = true;
                break;
            }
            outcome.rows += 1;
            let far = match end {
                StepEnd::Subject => claim.object.clone(),
                StepEnd::Object => StepFar::Entity(claim.subject),
            };
            out.push(StepEdge::new(
                claim.id,
                claim.predicate,
                far,
                (claim.confidence, claim.evidence.len() as u32),
                &claim.evidence,
                claim.event_at,
            ));
        }
        self.rows += outcome.rows;
        Ok(outcome)
    }

    fn of_class(
        &mut self,
        entity: EntityId,
        classes: &[AnswerTypeCandidate],
    ) -> Result<bool, Self::Error> {
        Ok(self
            .classes
            .get(&entity)
            .is_some_and(|class| classes.contains(class)))
    }

    fn bridge_agrees(
        &mut self,
        bridge: EntityId,
        before: MemoryId,
        after: MemoryId,
    ) -> Result<Option<bool>, Self::Error> {
        let (Some(left), Some(right)) = (
            self.spellings.get(&(bridge, before)),
            self.spellings.get(&(bridge, after)),
        ) else {
            return Ok(None);
        };
        let (left, right) = (word_set(left), word_set(right));
        Ok(Some(left.is_subset(&right) || right.is_subset(&left)))
    }

    fn time_left(&mut self) -> Duration {
        self.time_left
    }
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(3, slot, 1)
}

fn sense(id: u32) -> PredicateId {
    PredicateId::from(id)
}

fn class(id: u32) -> AnswerTypeCandidate {
    AnswerTypeCandidate::EntityType(EntityTypeId::from(id))
}

fn step(tokens: Range<usize>, senses: &[PredicateId], ends: StepEnds) -> ChainStep {
    ChainStep::new(tokens, senses.to_vec(), ends).expect("a step names a sense")
}

/// A chain from `anchors` whose first step is `first` and whose other steps
/// are `pending`, one cue word each.
fn chain(
    anchors: &[(EntityId, u8)],
    first: (&[PredicateId], StepEnds),
    pending: &[(&[PredicateId], StepEnds)],
    answer: ChainAnswer,
) -> RelationChain {
    let anchors = anchors
        .iter()
        .map(|&(entity, alternatives)| (ChainAnchor::new(entity, 0, alternatives), Some(0..1)))
        .collect();
    let first = vec![JoinedStep::new(step(1..2, first.0, first.1), true)];
    let pending = pending
        .iter()
        .enumerate()
        .map(|(at, (senses, ends))| step(2 + at..3 + at, senses, *ends))
        .collect();
    RelationChain::plan(anchors, first, pending, answer).expect("a chain of two or more steps")
}

fn limits(rows: u32) -> WalkLimits {
    WalkLimits {
        rows,
        event_from_unix_nanos: None,
        first_reserve: Duration::from_millis(1),
        max_paths: 6,
    }
}

fn answers(report: &WalkReport) -> Vec<StepFar> {
    report
        .paths()
        .iter()
        .filter(|path| path.is_complete())
        .filter_map(|path| path.answer().cloned())
        .collect()
}

/// One domain's two-relation chain: the anchor, the relation it holds at
/// `first_end`, the bridge, the relation the bridge holds as subject, and
/// the answer.
struct Domain {
    name: &'static str,
    graph: Graph,
    anchor: EntityId,
    first: PredicateId,
    first_end: StepEnds,
    second: PredicateId,
    answer: EntityId,
}

/// The four fixtures every domain test walks:
/// - medical: Maria −seen_by→ Dr. Lena Brandt −prescribes→ apixaban;
/// - code: billing-api −depends_on→ ledger-db −runs_in→ eu-west-1;
/// - conversation: Rufo ←adopted− Priya −works_at→ Kestrel Logistics;
/// - Japanese: ルフォ ←引き取った− マリア・ロペス −勤める→ 港総合病院.
///
/// Each also holds a distractor: the bridge holds another relation, and the
/// anchor's neighbour holds the second relation to something else.
fn domains() -> Vec<Domain> {
    let mut out = Vec::new();
    for (name, first_end) in [
        ("medical", StepEnds::Subject),
        ("code", StepEnds::Subject),
        ("conversation", StepEnds::Object),
        ("japanese", StepEnds::Object),
    ] {
        let mut graph = Graph::new();
        let (anchor, bridge, answer, decoy) = (
            EntityId::new(),
            EntityId::new(),
            EntityId::new(),
            EntityId::new(),
        );
        let (first, second, other) = (sense(10), sense(20), sense(30));
        match first_end {
            StepEnds::Object => graph.claim(bridge, first, anchor),
            _ => graph.claim(anchor, first, bridge),
        };
        graph.claim(bridge, second, answer);
        graph.claim(bridge, other, decoy);
        graph.claim(decoy, second, EntityId::new());
        out.push(Domain {
            name,
            graph,
            anchor,
            first,
            first_end,
            second,
            answer,
        });
    }
    out
}

#[test]
fn a_two_step_chain_answers_from_the_bound_subject() {
    for mut domain in domains() {
        let chain = chain(
            &[(domain.anchor, 1)],
            (&[domain.first], domain.first_end),
            &[(&[domain.second], StepEnds::Either)],
            ChainAnswer::Any,
        );
        let report = walk(&mut domain.graph, &chain, limits(64)).unwrap();
        assert_eq!(
            answers(&report),
            vec![StepFar::Entity(domain.answer)],
            "{}: the chain answers with the far value",
            domain.name
        );
        let path = &report.paths()[0];
        assert_eq!(path.edges().len(), 2);
        assert_eq!(path.edges()[0].from(), domain.anchor);
        assert_eq!(report.stop(), None, "{}", domain.name);
    }
}

#[test]
fn a_chain_step_order_comes_from_the_graph_not_the_cue() {
    let mut graph = Graph::new();
    let (maria, brandt, clinic, berlin) = (
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
    );
    let (seen_by, works_at, located_in) = (sense(1), sense(2), sense(3));
    graph.claim(maria, seen_by, brandt);
    graph.claim(brandt, works_at, clinic);
    graph.claim(clinic, located_in, berlin);
    for pending in [
        [
            (&[works_at][..], StepEnds::Either),
            (&[located_in][..], StepEnds::Either),
        ],
        [
            (&[located_in][..], StepEnds::Either),
            (&[works_at][..], StepEnds::Either),
        ],
    ] {
        let chain = chain(
            &[(maria, 1)],
            (&[seen_by], StepEnds::Subject),
            &pending,
            ChainAnswer::Any,
        );
        let report = walk(&mut graph, &chain, limits(64)).unwrap();
        assert_eq!(answers(&report), vec![StepFar::Entity(berlin)]);
        let taken: Vec<_> = report.paths()[0]
            .edges()
            .iter()
            .map(|edge| edge.predicate())
            .collect();
        assert_eq!(taken, vec![seen_by, works_at, located_in]);
    }
}

#[test]
fn a_chain_can_answer_even_when_its_later_relation_also_joins_the_anchor() {
    for mut domain in domains() {
        domain
            .graph
            .claim(domain.anchor, domain.second, EntityId::new());
        let chain = RelationChain::plan(
            vec![(ChainAnchor::new(domain.anchor, 0, 1), Some(0..1))],
            vec![
                JoinedStep::new(step(1..2, &[domain.first], domain.first_end), true),
                JoinedStep::new(step(2..3, &[domain.second], StepEnds::Subject), true),
            ],
            Vec::new(),
            ChainAnswer::Any,
        )
        .expect("joining both spans to the anchor still admits a chain");
        let report = walk(&mut domain.graph, &chain, limits(64)).unwrap();
        assert_eq!(
            answers(&report),
            [StepFar::Entity(domain.answer)],
            "{}",
            domain.name
        );
        for path in report.paths().iter().filter(|path| path.is_complete()) {
            assert_eq!(path.edges().len(), chain.depth());
            assert_ne!(path.edges()[0].predicate(), path.edges()[1].predicate());
        }
    }
}

#[test]
fn a_chain_keeps_intermediate_hops_when_the_anchor_gains_another_sense() {
    let mut graph = Graph::new();
    let (anchor, bridge, next, answer, distractor) = (
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
    );
    let (first, middle, last, homograph) = (sense(10), sense(11), sense(12), sense(13));
    graph.claim(anchor, first, bridge);
    graph.claim(bridge, middle, next);
    graph.claim(next, last, answer);
    graph.claim(anchor, homograph, distractor);
    let chain = RelationChain::plan(
        vec![(ChainAnchor::new(anchor, 0, 1), Some(0..1))],
        vec![
            JoinedStep::new(step(1..2, &[first], StepEnds::Subject), true),
            JoinedStep::new(step(2..3, &[homograph], StepEnds::Subject), true)
                .with_continuation(vec![middle, homograph])
                .unwrap(),
        ],
        vec![step(3..4, &[last], StepEnds::Either)],
        ChainAnswer::Any,
    )
    .unwrap();
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert_eq!(answers(&report), [StepFar::Entity(answer)]);
    assert_eq!(
        report
            .answer()
            .unwrap()
            .edges()
            .iter()
            .map(|e| e.predicate())
            .collect::<Vec<_>>(),
        [first, middle, last]
    );
}

#[test]
fn every_step_reads_one_index_range_within_the_allowance() {
    for allowance in [1, 2, 3, 5, 8, 64] {
        for mut domain in domains() {
            let chain = chain(
                &[(domain.anchor, 1)],
                (&[domain.first], domain.first_end),
                &[(&[domain.second], StepEnds::Either)],
                ChainAnswer::Any,
            );
            let report = walk(&mut domain.graph, &chain, limits(allowance)).unwrap();
            assert_eq!(report.reads() as usize, domain.graph.reads.len());
            assert_eq!(report.rows(), domain.graph.rows);
            assert!(
                domain.graph.rows <= allowance,
                "{}: {} rows read within {allowance}",
                domain.name,
                domain.graph.rows
            );
            let allowed: u32 = report.depths().iter().map(|depth| depth.rows_read).sum();
            assert_eq!(allowed, domain.graph.rows);
        }
    }
}

/// A hub: the anchor prescribes six drugs of rising confidence, and each
/// drug is made by its own maker.
fn hub() -> (Graph, EntityId, Vec<EntityId>) {
    let mut graph = Graph::new();
    let anchor = EntityId::new();
    let mut makers = Vec::new();
    for at in 0..6_u8 {
        let drug = EntityId::new();
        let maker = EntityId::new();
        graph.weighted(anchor, sense(1), drug, 0.4 + f32::from(at) / 10.0);
        graph.claim(drug, sense(2), maker);
        makers.push(maker);
    }
    (graph, anchor, makers)
}

#[test]
fn beam_width_follows_the_row_allowance() {
    let expanded = |rows| {
        let (mut graph, anchor, _) = hub();
        let chain = chain(
            &[(anchor, 1)],
            (&[sense(1)], StepEnds::Subject),
            &[(&[sense(2)], StepEnds::Subject)],
            ChainAnswer::Any,
        );
        walk(&mut graph, &chain, limits(rows)).unwrap()
    };
    let mut previous = u32::MAX;
    for rows in [24, 12, 6, 3] {
        let report = expanded(rows);
        let states: u32 = report
            .depths()
            .iter()
            .map(|depth| depth.states_expanded)
            .sum();
        assert!(
            states <= previous,
            "halving rows to {rows} never expands more states ({states} > {previous})"
        );
        previous = states;
        let best = report.paths().first().expect("some path is found");
        let read_scores: Vec<f64> = report.paths().iter().map(|path| path.score()).collect();
        assert!(read_scores.windows(2).all(|pair| pair[0] >= pair[1]));
        assert!(
            best.is_complete(),
            "with {rows} rows a complete path is still found"
        );
    }
    let full = expanded(24);
    let (_, _, makers) = hub();
    assert_eq!(full.paths().len(), 6);
    assert_eq!(
        full.paths()[0].edges()[0].predicate(),
        sense(1),
        "the best-supported drug leads"
    );
    assert!(full.paths()[0].score() > full.paths()[5].score());
    assert_eq!(makers.len(), 6);
}

#[test]
fn a_hub_step_is_read_to_its_share_and_marked_truncated() {
    let (mut graph, anchor, _) = hub();
    let chain = chain(
        &[(anchor, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(6)).unwrap();
    assert_eq!(report.depths()[0].rows_allowed, 3);
    assert_eq!(report.depths()[0].rows_read, 3);
    assert_eq!(report.depths()[0].truncated, 1, "the hub was read in part");
    assert!(
        !report.paths().is_empty(),
        "the hub is read in part, never skipped"
    );
    assert!(report
        .paths()
        .iter()
        .all(|path| path.edges()[0].truncated() && path.truncated_steps() == 1));
}

#[test]
fn row_truncation_survives_later_exhaustion() {
    let mut graph = Graph::new();
    let (anchor, dead_end, bridge, target) = (
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
    );
    graph.claim(anchor, sense(1), dead_end);
    graph.claim(anchor, sense(1), bridge);
    graph.claim(bridge, sense(2), target);
    let chain = chain(
        &[(anchor, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(2)).unwrap();
    assert_eq!(report.stop(), Some((WalkStop::Rows, 1)));
    assert_eq!(
        report.paths()[0].completion(),
        WalkCompletion::Partial {
            reached: 1,
            of: 2,
            stop: WalkStop::Rows,
        }
    );
    assert!(report.answer().is_none());
    assert_eq!(report.rows(), 1);

    let full = walk(&mut graph, &chain, limits(6)).unwrap();
    assert_eq!(full.stop(), None);
    assert_eq!(answers(&full), vec![StepFar::Entity(target)]);
}

#[test]
fn row_truncation_keeps_a_complete_witness() {
    let (mut graph, anchor, makers) = hub();
    let chain = chain(
        &[(anchor, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(2)).unwrap();
    assert_eq!(report.stop(), Some((WalkStop::Rows, 1)));
    assert_eq!(report.rows(), 2);
    let path = report.answer().expect("the first branch has a witness");
    assert_eq!(path.answer(), Some(&StepFar::Entity(makers[0])));
    assert!(path.edges().iter().all(|edge| !edge.evidence().is_empty()));
}

#[test]
fn unvisited_ranges_are_reported_as_row_truncation() {
    let mut graph = Graph::new();
    let (anchor, first, second, target) = (
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
    );
    graph.claim(anchor, sense(1), first);
    graph.claim(second, sense(1), anchor);
    graph.claim(second, sense(2), target);
    let chain = chain(
        &[(anchor, 1)],
        (&[sense(1)], StepEnds::Either),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(2)).unwrap();
    assert!(report.depths().iter().all(|depth| depth.truncated == 0));
    assert_eq!(report.stop(), Some((WalkStop::Rows, 1)));
    assert!(report.answer().is_none());

    let full = walk(&mut graph, &chain, limits(6)).unwrap();
    assert_eq!(full.stop(), None);
    assert_eq!(answers(&full), vec![StepFar::Entity(target)]);
}

#[test]
fn deadline_takes_precedence_over_an_earlier_row_cap() {
    let (mut graph, anchor, _) = hub();
    graph.per_read = Duration::from_millis(10);
    graph.time_left = Duration::from_millis(20);
    let chain = chain(
        &[(anchor, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(2)).unwrap();
    assert_eq!(report.depths()[0].truncated, 1);
    assert_eq!(report.stop(), Some((WalkStop::Deadline, 2)));
    assert_eq!(graph.reads.len(), 1);
    assert!(report.answer().is_none());
}

#[test]
fn a_partial_walk_is_marked_and_reserves_no_place() {
    let mut graph = Graph::new();
    let (maria, brandt) = (EntityId::new(), EntityId::new());
    graph.claim(maria, sense(1), brandt);
    let chain = chain(
        &[(maria, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Either)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert_eq!(report.paths().len(), 1);
    let path = &report.paths()[0];
    assert_eq!(
        path.completion(),
        WalkCompletion::Partial {
            reached: 1,
            of: 2,
            stop: WalkStop::NoEdge
        }
    );
    assert_eq!(path.answer(), None, "a partial path answers nothing");
    assert!(
        report.answer().is_none(),
        "only an answer path reserves page places"
    );
    assert_eq!(report.stop(), Some((WalkStop::NoEdge, 2)));
}

#[test]
fn a_cycle_never_revisits_an_entity_on_one_path() {
    let mut graph = Graph::new();
    let (a, b, c) = (EntityId::new(), EntityId::new(), EntityId::new());
    graph.claim(a, sense(1), b);
    graph.claim(b, sense(2), a);
    graph.claim(b, sense(2), c);
    let chain = chain(
        &[(a, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Either)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert_eq!(answers(&report), vec![StepFar::Entity(c)]);
    assert!(report.cycles_skipped() >= 1);
    for path in report.paths() {
        let mut seen = vec![path.anchor().entity()];
        for edge in path.edges() {
            if let StepFar::Entity(to) = edge.to() {
                assert!(!seen.contains(to), "a path never revisits an entity");
                seen.push(*to);
            }
        }
    }
}

#[test]
fn ambiguous_anchors_and_senses_are_never_merged() {
    let mut graph = Graph::new();
    let (maria_a, maria_b, lee, kim, apixaban) = (
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
    );
    graph.claim(maria_a, sense(1), lee);
    graph.claim(maria_b, sense(1), kim);
    graph.claim(lee, sense(3), apixaban);
    graph.claim(kim, sense(3), apixaban);
    let chain_of_anchors = chain(
        &[(maria_a, 2), (maria_b, 2)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(3)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain_of_anchors, limits(64)).unwrap();
    let mut anchors: Vec<_> = report
        .paths()
        .iter()
        .map(|path| (path.anchor().entity(), path.anchor().is_ambiguous()))
        .collect();
    anchors.sort_by_key(|(entity, _)| entity.to_bytes());
    let mut expected = vec![(maria_a, true), (maria_b, true)];
    expected.sort_by_key(|(entity, _)| entity.to_bytes());
    assert_eq!(
        anchors, expected,
        "one path per anchor, never one merged answer"
    );

    let mut graph = Graph::new();
    let (maria, lee, kim, warfarin, apixaban) = (
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
        EntityId::new(),
    );
    graph.claim(maria, sense(1), lee);
    graph.claim(maria, sense(2), kim);
    graph.claim(lee, sense(3), warfarin);
    graph.claim(kim, sense(3), apixaban);
    let chain_of_senses = chain(
        &[(maria, 1)],
        (&[sense(1), sense(2)], StepEnds::Subject),
        &[(&[sense(3)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain_of_senses, limits(64)).unwrap();
    let mut found: Vec<_> = report
        .paths()
        .iter()
        .map(|path| (path.edges()[0].predicate(), path.answer().cloned()))
        .collect();
    found.sort_by_key(|(predicate, _)| predicate.raw());
    assert_eq!(
        found,
        vec![
            (sense(1), Some(StepFar::Entity(warfarin))),
            (sense(2), Some(StepFar::Entity(apixaban))),
        ],
        "each sense is its own path"
    );
}

#[test]
fn a_deadline_stops_before_the_next_read_and_keeps_complete_paths() {
    let mut graph = Graph::new();
    let (maria, brandt, apixaban) = (EntityId::new(), EntityId::new(), EntityId::new());
    graph.claim(maria, sense(1), brandt);
    graph.claim(brandt, sense(2), apixaban);
    graph.per_read = Duration::from_millis(10);
    graph.time_left = Duration::from_millis(25);
    let chain = chain(
        &[(maria, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Either)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert_eq!(
        graph.reads.len(),
        2,
        "the third read would end past the deadline less the slowest read"
    );
    assert_eq!(report.stop(), Some((WalkStop::Deadline, 2)));
    assert_eq!(answers(&report), vec![StepFar::Entity(apixaban)]);
    assert_eq!(report.slowest_read(), Duration::from_millis(10));
}

#[test]
fn an_edgeless_space_walks_no_path() {
    let mut graph = Graph::new();
    let maria = EntityId::new();
    let chain = chain(
        &[(maria, 1)],
        (&[sense(1)], StepEnds::Either),
        &[(&[sense(2)], StepEnds::Either)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert!(report.paths().is_empty());
    assert_eq!(report.stop(), Some((WalkStop::NoEdge, 1)));
    assert_eq!(report.reads(), 2, "one range per end of the first relation");
}

#[test]
fn a_path_carries_each_edge_statement_and_admitted_memories() {
    let mut graph = Graph::new();
    let (maria, brandt, apixaban) = (EntityId::new(), EntityId::new(), EntityId::new());
    let seen = graph.claim(maria, sense(1), brandt);
    let prescribed = graph.claim(brandt, sense(2), apixaban);
    graph.claims[1].evidence = vec![memory(40), memory(41), memory(42)];
    let chain = chain(
        &[(maria, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    let path = report.answer().expect("a complete path");
    let statements: Vec<_> = path.edges().iter().map(|edge| edge.statement()).collect();
    assert_eq!(statements, vec![seen, prescribed]);
    assert_eq!(path.edges()[1].evidence(), &[memory(40), memory(41)]);
    assert_eq!(
        path.reserved_memories(),
        vec![memory(40), memory(1)],
        "the last edge's evidence first"
    );
}

#[test]
fn a_terminal_of_another_class_is_kept_as_a_mismatch_and_answers_nothing() {
    let mut graph = Graph::new();
    let (maria, brandt, clinic) = (EntityId::new(), EntityId::new(), EntityId::new());
    graph.claim(maria, sense(1), brandt);
    graph.claim(brandt, sense(2), clinic);
    graph.classes.insert(clinic, class(7));
    let chain = chain(
        &[(maria, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Class(SlotResolution::Resolved(class(8))),
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert!(report.answer().is_none());
    assert_eq!(
        report.paths()[0].completion(),
        WalkCompletion::Partial {
            reached: 2,
            of: 2,
            stop: WalkStop::KindMismatch
        }
    );
    graph.classes.insert(clinic, class(8));
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert_eq!(answers(&report), vec![StepFar::Entity(clinic)]);
}

#[test]
fn a_bridge_whose_spellings_conflict_is_no_step() {
    let mut graph = Graph::new();
    let (company, depot, city) = (EntityId::new(), EntityId::new(), EntityId::new());
    graph.claim(company, sense(1), depot);
    graph.claim(depot, sense(2), city);
    graph.spellings.insert((depot, memory(1)), "Depot 4".into());
    graph.spellings.insert((depot, memory(2)), "Depot 7".into());
    let chain = chain(
        &[(company, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert!(report.answer().is_none());
    assert_eq!(report.witness_rejects(), 1);

    graph
        .spellings
        .insert((depot, memory(2)), "the depot 4".into());
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert_eq!(answers(&report), vec![StepFar::Entity(city)]);
}

#[test]
fn a_last_relation_outside_the_event_window_is_refused() {
    let mut graph = Graph::new();
    let (nate, tournament) = (EntityId::new(), EntityId::new());
    graph.claim(nate, sense(1), tournament);
    graph.claims.push(Claim {
        id: StatementId::new(),
        subject: tournament,
        predicate: sense(2),
        object: StepFar::Value(StoredValue::Time),
        confidence: 0.9,
        evidence: vec![memory(9)],
        event_at: Some(100),
    });
    let chain = chain(
        &[(nate, 1)],
        (&[sense(1)], StepEnds::Subject),
        &[(&[sense(2)], StepEnds::Subject)],
        ChainAnswer::Any,
    );
    let report = walk(&mut graph, &chain, limits(64)).unwrap();
    assert_eq!(answers(&report), vec![StepFar::Value(StoredValue::Time)]);
    let windowed = WalkLimits {
        event_from_unix_nanos: Some(200),
        ..limits(64)
    };
    let report = walk(&mut graph, &chain, windowed).unwrap();
    assert!(report.answer().is_none());
    assert_eq!(report.out_of_window(), 1);
    assert_eq!(report.refused(), RefusalCounts::default());
}

/// Walk guarantees over generated graphs: any claims, any liveness, any
/// chain shape, row allowance and clock.
mod properties {
    use std::collections::{HashMap, HashSet};
    use std::time::Duration;

    use brain_core::{EntityId, MemoryId, PredicateId, StatementId};
    use brain_metadata::{StepEdge, StepEnd, StepFar, StepOutcome};
    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    use super::super::{walk, WalkCompletion, WalkGraph, WalkLimits, WalkStop};
    use super::{chain, memory, sense};
    use crate::plan::recall::{AnswerTypeCandidate, ChainAnswer, StepEnds};

    /// A generated claim: subject, sense, object (entity indexes), whether
    /// it is live, and its confidence.
    type GenClaim = (usize, u32, usize, bool, f32);

    /// A port over generated claims that, like the step read, lists only
    /// live claims, and records the time left when each read began.
    struct Generated {
        claims: Vec<(
            StatementId,
            EntityId,
            PredicateId,
            EntityId,
            bool,
            f32,
            MemoryId,
        )>,
        time_left: Duration,
        per_read: Duration,
        read_starts: Vec<Duration>,
        rows: u32,
    }

    impl WalkGraph for Generated {
        type Error = std::convert::Infallible;

        fn step(
            &mut self,
            entity: EntityId,
            sense: PredicateId,
            end: StepEnd,
            take: u32,
            out: &mut Vec<StepEdge>,
        ) -> Result<StepOutcome, Self::Error> {
            self.read_starts.push(self.time_left);
            self.time_left = self.time_left.saturating_sub(self.per_read);
            let mut outcome = StepOutcome::default();
            for &(id, subject, predicate, object, live, confidence, cited) in &self.claims {
                let held = match end {
                    StepEnd::Subject => subject == entity,
                    StepEnd::Object => object == entity,
                };
                if predicate != sense || !held {
                    continue;
                }
                if outcome.rows == take {
                    outcome.more = true;
                    break;
                }
                outcome.rows += 1;
                if !live {
                    continue;
                }
                let far = match end {
                    StepEnd::Subject => object,
                    StepEnd::Object => subject,
                };
                out.push(StepEdge::new(
                    id,
                    predicate,
                    StepFar::Entity(far),
                    (confidence, 1),
                    &[cited],
                    None,
                ));
            }
            self.rows += outcome.rows;
            Ok(outcome)
        }

        fn of_class(
            &mut self,
            _entity: EntityId,
            _classes: &[AnswerTypeCandidate],
        ) -> Result<bool, Self::Error> {
            Ok(true)
        }

        fn bridge_agrees(
            &mut self,
            _bridge: EntityId,
            _before: MemoryId,
            _after: MemoryId,
        ) -> Result<Option<bool>, Self::Error> {
            Ok(None)
        }

        fn time_left(&mut self) -> Duration {
            self.time_left
        }
    }

    fn entity(index: usize) -> EntityId {
        EntityId::from_bytes([u8::try_from(index + 1).expect("small graph"); 16])
    }

    fn ends(code: u8) -> StepEnds {
        match code % 3 {
            0 => StepEnds::Subject,
            1 => StepEnds::Object,
            _ => StepEnds::Either,
        }
    }

    fn generated(claims: &[GenClaim], time_left: Duration, per_read: Duration) -> Generated {
        Generated {
            claims: claims
                .iter()
                .enumerate()
                .map(|(at, &(subject, predicate, object, live, confidence))| {
                    (
                        StatementId::new(),
                        entity(subject),
                        sense(predicate),
                        entity(object),
                        live,
                        confidence,
                        memory(at as u64 + 1),
                    )
                })
                .collect(),
            time_left,
            per_read,
            read_starts: Vec::new(),
            rows: 0,
        }
    }

    fn graph_strategy() -> impl Strategy<Value = Vec<GenClaim>> {
        pvec(
            (0usize..10, 1u32..4, 0usize..10, any::<bool>(), 0.05f32..1.0),
            0..60,
        )
    }

    /// A chain from entity 0: its first step's sense and ends, then one to
    /// three pending steps.
    fn chain_strategy() -> impl Strategy<Value = ((u32, u8), Vec<(u32, u8)>)> {
        ((1u32..4, any::<u8>()), pvec((1u32..4, any::<u8>()), 1..4))
    }

    fn planned(
        (first, pending): &((u32, u8), Vec<(u32, u8)>),
    ) -> crate::plan::recall::RelationChain {
        let first_senses = [sense(first.0)];
        let pending_senses: Vec<[PredicateId; 1]> =
            pending.iter().map(|&(id, _)| [sense(id)]).collect();
        let pending: Vec<(&[PredicateId], StepEnds)> = pending_senses
            .iter()
            .zip(pending)
            .map(|(senses, &(_, code))| (&senses[..], ends(code)))
            .collect();
        chain(
            &[(entity(0), 1)],
            (&first_senses, ends(first.1)),
            &pending,
            ChainAnswer::Any,
        )
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

        /// Every returned path is a connected chain of live claims from the
        /// anchor, each edge a claim of one of the chain's senses that holds
        /// the entity it leaves at the end it was read from, and no path
        /// visits an entity twice.
        #[test]
        fn every_returned_path_is_a_connected_chain_of_live_claims(
            claims in graph_strategy(),
            shape in chain_strategy(),
            rows in 1u32..256,
        ) {
            let chain = planned(&shape);
            let mut graph = generated(&claims, Duration::from_secs(1), Duration::from_micros(10));
            let live: HashMap<StatementId, (EntityId, PredicateId, EntityId)> = graph
                .claims
                .iter()
                .filter(|claim| claim.4)
                .map(|claim| (claim.0, (claim.1, claim.2, claim.3)))
                .collect();
            let senses: HashSet<PredicateId> = std::iter::once(shape.0.0)
                .chain(shape.1.iter().map(|step| step.0))
                .map(sense)
                .collect();
            let limits = WalkLimits { rows, ..super::limits(rows) };
            let report = walk(&mut graph, &chain, limits).unwrap();
            for path in report.paths() {
                prop_assert_eq!(path.anchor().entity(), entity(0));
                let mut at = entity(0);
                let mut visited = HashSet::from([at]);
                for edge in path.edges() {
                    let &(subject, predicate, object) = live
                        .get(&edge.statement())
                        .expect("a path edge is a live claim");
                    prop_assert!(senses.contains(&predicate));
                    prop_assert_eq!(edge.predicate(), predicate);
                    prop_assert_eq!(edge.from(), at);
                    let far = match edge.end() {
                        StepEnd::Subject => { prop_assert_eq!(subject, at); object }
                        StepEnd::Object => { prop_assert_eq!(object, at); subject }
                    };
                    prop_assert_eq!(edge.to(), &StepFar::Entity(far));
                    prop_assert!(visited.insert(far), "no entity is visited twice");
                    at = far;
                }
            }
        }

        /// A complete path takes one edge per relation and answers with its
        /// last edge's far end; any other path is marked partial with exactly
        /// the edges it reached, answers nothing, and is returned only when
        /// no path completed.
        #[test]
        fn a_path_short_of_the_chain_is_marked_partial_and_answers_nothing(
            claims in graph_strategy(),
            shape in chain_strategy(),
            rows in 1u32..256,
        ) {
            let chain = planned(&shape);
            let depth = chain.depth();
            let mut graph = generated(&claims, Duration::from_secs(1), Duration::from_micros(10));
            let report = walk(&mut graph, &chain, super::limits(rows)).unwrap();
            let complete = report.paths().iter().any(|path| path.is_complete());
            for path in report.paths() {
                match path.completion() {
                    WalkCompletion::Complete => {
                        prop_assert_eq!(path.edges().len(), depth);
                        prop_assert_eq!(path.answer(), path.edges().last().map(|edge| edge.to()));
                    }
                    WalkCompletion::Partial { reached, of, stop } => {
                        prop_assert!(!complete, "partials only when nothing completed");
                        prop_assert_eq!(usize::from(reached), path.edges().len());
                        prop_assert_eq!(usize::from(of), depth);
                        prop_assert!(reached < of || stop == WalkStop::KindMismatch);
                        prop_assert!(path.answer().is_none());
                        prop_assert!(report.answer().is_none());
                    }
                }
            }
        }

        /// The walk reads at most its row allowance, each depth within the
        /// share it was allowed, and begins no read once the time left is
        /// within the reserve: the first reserve, or the slowest read so far.
        #[test]
        fn the_beam_stays_within_its_rows_and_the_deadline(
            claims in graph_strategy(),
            shape in chain_strategy(),
            rows in 1u32..256,
            budget_us in 0u64..400,
            per_read_us in 1u64..60,
        ) {
            let chain = planned(&shape);
            let first_reserve = Duration::from_micros(50);
            let mut graph = generated(
                &claims,
                Duration::from_micros(budget_us),
                Duration::from_micros(per_read_us),
            );
            let limits = WalkLimits { first_reserve, ..super::limits(rows) };
            let report = walk(&mut graph, &chain, limits).unwrap();
            prop_assert!(graph.rows <= rows, "{} rows read of {}", graph.rows, rows);
            prop_assert_eq!(report.rows(), graph.rows);
            for depth in report.depths() {
                prop_assert!(depth.rows_read <= depth.rows_allowed);
            }
            let reserve = |at: usize| {
                if at == 0 { first_reserve } else { first_reserve.max(Duration::from_micros(per_read_us)) }
            };
            for (at, left) in graph.read_starts.iter().enumerate() {
                prop_assert!(*left > reserve(at), "read {} began with {:?} left", at, left);
            }
            if graph.read_starts.is_empty() && budget_us <= 50 {
                prop_assert!(report.paths().iter().all(|path| !path.is_complete()));
            }
        }
    }
}
