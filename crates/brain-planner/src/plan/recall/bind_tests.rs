use std::time::{Duration, Instant};

use brain_core::{EntityId, EntityTypeId, PredicateId, SpaceId};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::{bind_cell, entity_value, predicate_value, BoundRecall, ClaimFields, CueProjection};
use crate::plan::recall::{
    AnswerTypeCandidate, LinkEnd, RecallSlotInput, RecallSlots, RelationLink, SlotInventory,
    StoredEntityClass, StoredValue,
};
use crate::plan::recall::{
    RankedRecallPlan, RecallTimeConstraint, ReverseReserve, SaidAtWindow, SlotBindingPlan,
    StatementKindBudgets,
};
use crate::query::{
    BoundQuery, ClaimCell, Direction, Expr, QueryScope, RowOperator, RowPlan, RowPredicateSummary,
    Scalar, ScalarType, SeekConstraint, TimeAxis, Truth, Var,
};
use brain_metadata::tables::entity_mention::{CueStatement, StatedText};
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryLookupError, InventoryMatch,
};

/// What a stored claim holds at its object end.
#[derive(Clone, Copy)]
enum Far {
    Entity(EntityId),
    Literal,
}

/// A space of named entities, relation labels and stored claims, read the
/// way the recall inventory reads a space.
struct Space {
    names: Vec<(&'static str, EntityId, EntityTypeId)>,
    relations: Vec<(&'static str, PredicateId)>,
    claims: Vec<(EntityId, PredicateId, Far)>,
    stated_literal: Option<(&'static str, PredicateId)>,
}

impl Space {
    fn class(&self, entity: EntityId) -> StoredValue {
        let class = self
            .names
            .iter()
            .find(|(_, id, _)| *id == entity)
            .map(|(_, _, class)| *class)
            .expect("a stored entity");
        StoredValue::Entity(StoredEntityClass::new(class, None))
    }
}

impl SlotInventory for Space {
    fn subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        budget.probe()?;
        let found: Vec<EntityId> = self
            .names
            .iter()
            .filter(|(name, _, _)| *name == span)
            .map(|(_, id, _)| *id)
            .collect();
        Ok(match found.as_slice() {
            [] => InventoryMatch::Unknown,
            [one] => InventoryMatch::Unique(*one),
            _ => InventoryMatch::Ambiguous(found),
        })
    }

    fn relations(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        budget.probe()?;
        let senses: Vec<_> = self
            .relations
            .iter()
            .filter(|(label, _)| *label == span)
            .map(|(_, sense)| *sense)
            .collect();
        Ok(match senses.as_slice() {
            [] => InventoryMatch::Unknown,
            [sense] => InventoryMatch::Unique(*sense),
            _ => InventoryMatch::Ambiguous(senses),
        })
    }

    fn relation_links(
        &self,
        senses: &[PredicateId],
        entity: EntityId,
        _at: brain_metadata::ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        budget.probe()?;
        let mut links = Vec::new();
        for &(subject, sense, object) in &self.claims {
            if !senses.contains(&sense) {
                continue;
            }
            if subject == entity {
                let value = match object {
                    Far::Entity(object) => self.class(object),
                    Far::Literal => StoredValue::Literal,
                };
                links.push(RelationLink::new(sense, LinkEnd::Subject, vec![value]));
            }
            if matches!(object, Far::Entity(object) if object == entity) {
                links.push(RelationLink::new(
                    sense,
                    LinkEnd::Object,
                    vec![self.class(subject)],
                ));
            }
        }
        Ok(links)
    }

    fn stated_links(
        &self,
        senses: &[PredicateId],
        cue: CueStatement<'_>,
        _at: brain_metadata::ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        budget.probe()?;
        Ok(self
            .stated_literal
            .filter(|(word, sense)| cue.writes(word) && senses.contains(sense))
            .map(|(text, sense)| {
                RelationLink::new(sense, LinkEnd::Object, vec![self.class(entity(2))])
                    .with_stated_text(StatedText::Exact(text.into()))
            })
            .into_iter()
            .collect())
    }

    fn answer_types(
        &self,
        _span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        budget.probe()?;
        Ok(InventoryMatch::Unknown)
    }
}

const PERSON: EntityTypeId = EntityTypeId(1);
const THING: EntityTypeId = EntityTypeId(40);

fn entity(n: u8) -> EntityId {
    EntityId::from_bytes([n; 16])
}

/// One chain question per domain: the cue, the anchor's name, the relation
/// label the anchor's claim is stored under (the first step), the relation
/// label no claim joins to the anchor (the pending step) and where the
/// anchor sits in its claim.
struct Domain {
    name: &'static str,
    cue: &'static str,
    anchor: &'static str,
    first: &'static str,
    pending: &'static str,
    anchor_end: LinkEnd,
}

const DOMAINS: [Domain; 4] = [
    Domain {
        name: "medical",
        cue: "Which drug was prescribed by the doctor who saw Maria?",
        anchor: "maria",
        first: "saw",
        pending: "prescribed",
        anchor_end: LinkEnd::Subject,
    },
    Domain {
        name: "code",
        cue: "Which region does the database billing-api depends on run in?",
        anchor: "billing-api",
        first: "depends on",
        pending: "run in",
        anchor_end: LinkEnd::Subject,
    },
    Domain {
        name: "conversation",
        cue: "Where does the person who adopted Rufo work?",
        anchor: "rufo",
        first: "adopted",
        pending: "work",
        anchor_end: LinkEnd::Object,
    },
    Domain {
        name: "japanese",
        cue: "ルフォを引き取った人が勤める病院は",
        anchor: "ルフォ",
        first: "引き取った",
        pending: "勤める",
        anchor_end: LinkEnd::Object,
    },
];

/// The domain's space: the anchor, the bridge entity it shares the first
/// relation with, and the bridge's claim under the pending relation. With
/// `literal_first`, the anchor's claim holds a literal instead of the
/// bridge; with `both_join`, the anchor also holds a claim under the pending
/// relation.
fn space(domain: &Domain, literal_first: bool, both_join: bool) -> Space {
    let (anchor, bridge, answer) = (entity(1), entity(2), entity(3));
    let (first, pending) = (PredicateId::from(10), PredicateId::from(11));
    let first_claim = match (domain.anchor_end, literal_first) {
        (_, true) => (anchor, first, Far::Literal),
        (LinkEnd::Object, false) => (bridge, first, Far::Entity(anchor)),
        (_, false) => (anchor, first, Far::Entity(bridge)),
    };
    let mut claims = vec![first_claim, (bridge, pending, Far::Entity(answer))];
    if both_join {
        claims.push((anchor, pending, Far::Entity(answer)));
    }
    Space {
        names: vec![
            (domain.anchor, anchor, PERSON),
            ("the bridge", bridge, PERSON),
            ("the answer", answer, THING),
        ],
        relations: vec![(domain.first, first), (domain.pending, pending)],
        claims,
        stated_literal: None,
    }
}

fn scope() -> QueryScope {
    QueryScope::from_authorized(
        SpaceIdentity::new(
            NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001")
                .expect("valid test namespace"),
            SpaceId(Uuid::from_u128(1)),
            Uuid::from_u128(1),
        )
        .expect("valid test identity"),
    )
}

fn bind(inventory: &dyn SlotInventory, cue: &str) -> BoundRecall {
    bind_with(inventory, cue, RecallTimeConstraint::default(), None, 128)
}

fn bind_with(
    inventory: &dyn SlotInventory,
    cue: &str,
    time: RecallTimeConstraint,
    window: Option<&SaidAtWindow>,
    work: usize,
) -> BoundRecall {
    let deadline = Instant::now() + Duration::from_secs(60);
    let bound = BoundQuery::new(
        scope(),
        Some(cue),
        None,
        RowPredicateSummary::Unfiltered,
        10,
        deadline,
    )
    .unwrap();
    let slots: RecallSlots = RecallSlotInput::new(
        scope(),
        inventory,
        cue,
        brain_metadata::ReadInstant::at_unix_nanos(1),
    )
    .with_time(time)
    .resolve(&bound)
    .unwrap();
    let ranked = RankedRecallPlan::new(
        StatementKindBudgets::new(0),
        ReverseReserve::None,
        SlotBindingPlan::NoCue,
    );
    let work = ranked
        .bind(slots)
        .bind_rows(&bound, window, None, true, work, deadline)
        .unwrap();
    work.into_rows()
}

fn paths(bound: &BoundRecall) -> &[RowPlan] {
    let CueProjection::Paths(paths) = bound.cue() else {
        panic!("expected grounded paths, got {:?}", bound.cue());
    };
    paths
}

fn claims(bound: &BoundRecall) -> &[RowPlan] {
    let CueProjection::Claims(claims) = bound.cue() else {
        panic!("expected grounded claims, got {:?}", bound.cue());
    };
    claims
}

fn nodes(plan: &RowPlan) -> Vec<&RowPlan> {
    let mut nodes = vec![plan];
    for input in plan.inputs() {
        nodes.extend(self::nodes(input));
    }
    nodes
}

fn predicate_of(plan: &RowPlan) -> &Expr {
    let RowOperator::Filter(expr) = plan.operator() else {
        panic!("expected filter");
    };
    expr
}

fn first_hop(plan: &RowPlan) -> &RowPlan {
    nodes(plan)
        .into_iter()
        .find(|node| {
            matches!(node.operator(), RowOperator::Expand(_))
                && matches!(node.inputs()[0].operator(), RowOperator::Seek { .. })
        })
        .expect("path begins at a grounded seek")
}

fn expansion_accepts(plan: &RowPlan, sense: u32) -> bool {
    let RowOperator::Expand(expansion) = plan.operator() else {
        panic!("expected expansion");
    };
    let fields = ClaimFields::at(((expansion.from.0 - 1) / ClaimFields::WIDTH) as usize);
    let predicate = predicate_of(&plan.inputs()[1]);
    let sense = predicate_value(PredicateId::from(sense));
    let object = entity_value(entity(2));
    predicate
        .evaluate(|var| {
            if var == fields.predicate {
                Some(&sense)
            } else if var == fields.object {
                Some(&object)
            } else {
                None
            }
        })
        .unwrap()
        == Truth::True
}

#[test]
fn binding_requires_evidence_for_endpoint_roles_throughout_a_path() {
    for domain in &DOMAINS {
        let bound = bind(&space(domain, false, false), domain.cue);
        let alternatives = paths(&bound);
        assert_eq!(alternatives.len(), 2, "{}", domain.name);
        for branch in alternatives {
            assert!(matches!(branch.operator(), RowOperator::Project(_)));
            let first = first_hop(branch);
            let RowOperator::Expand(expansion) = first.operator() else {
                unreachable!();
            };
            let direction = match domain.anchor_end {
                LinkEnd::Subject => Direction::Forward,
                LinkEnd::Object => Direction::Reverse,
            };
            assert_eq!(expansion.direction, direction, "{}", domain.name);
            assert!(expansion_accepts(first, 10));
            assert!(!expansion_accepts(first, 11));
            let RowOperator::Seek { constraint, .. } = first.inputs()[0].operator() else {
                unreachable!();
            };
            assert_eq!(
                *constraint,
                SeekConstraint::Prefix(Box::new([(Var(0), entity_value(entity(1)))]))
            );
            let joined = &branch.inputs()[0];
            let RowOperator::Join { keys, .. } = joined.operator() else {
                panic!("terminal occurrence must join its bound predecessor");
            };
            assert_eq!(keys[0].left, expansion.endpoint);
            assert_ne!(keys[0].right, expansion.endpoint);
            assert_eq!(branch.contract().occurrences().len(), 3);
        }

        let literal = bind(&space(domain, true, false), domain.cue);
        assert_eq!(claims(&literal).len(), 1, "{}", domain.name);
        let unanchored = domain
            .cue
            .replace(domain.anchor, "unresolved")
            .replace(&capitalized(domain.anchor), "unresolved");
        let bound = bind(&space(domain, false, false), &unanchored);
        assert!(
            matches!(bound.cue(), CueProjection::Ranked),
            "{}",
            domain.name
        );
    }
}

#[test]
fn binding_requires_evidence_for_endpoint_roles_for_each_operand_and_sense() {
    for domain in &DOMAINS {
        let graph = space(domain, false, true);
        let bound = bind(&graph, domain.cue);
        let alternatives = paths(&bound);
        assert_eq!(alternatives.len(), 4);
        for branch in alternatives {
            let first = first_hop(branch);
            assert_ne!(expansion_accepts(first, 10), expansion_accepts(first, 11));
            assert_eq!(branch.contract().occurrences().len(), 3);
        }
        let denied = bind_with(&graph, domain.cue, RecallTimeConstraint::default(), None, 1);
        assert!(matches!(denied.cue(), CueProjection::Ranked));
    }

    let domain = &DOMAINS[0];
    let mut graph = space(domain, false, false);
    graph.relations.push((domain.first, PredicateId(12)));
    graph
        .claims
        .push((entity(2), PredicateId(12), Far::Entity(entity(1))));
    graph
        .claims
        .push((entity(3), PredicateId(12), Far::Entity(entity(2))));
    let bound = bind(&graph, domain.cue);
    for branch in paths(&bound) {
        let first = first_hop(branch);
        let RowOperator::Expand(expansion) = first.operator() else {
            unreachable!()
        };
        assert_eq!(
            expansion_accepts(first, 10),
            expansion.direction == Direction::Forward
        );
        assert_eq!(
            expansion_accepts(first, 12),
            expansion.direction == Direction::Reverse
        );
    }
    let ambiguous_id = entity(4);
    graph.names.push((domain.anchor, ambiguous_id, PERSON));
    let bound = bind(&graph, domain.cue);
    assert!(matches!(bound.cue(), CueProjection::Ranked));
}

#[test]
fn binding_requires_evidence_for_endpoint_roles_and_preserves_continuation_senses() {
    let domain = &DOMAINS[0];
    let mut graph = space(domain, false, false);
    let homograph = PredicateId(12);
    graph
        .relations
        .extend([(domain.pending, homograph), ("dispenses", PredicateId(13))]);
    graph
        .claims
        .push((entity(1), homograph, Far::Entity(entity(3))));
    let cue = format!("{} dispenses", domain.cue.trim_end_matches('?'));
    let bound = bind(&graph, &cue);
    let alternatives = paths(&bound);
    assert!(alternatives
        .iter()
        .any(|branch| expansion_accepts(first_hop(branch), 12)));
    let mut permutations = 0;
    for branch in alternatives
        .iter()
        .filter(|branch| expansion_accepts(first_hop(branch), 10))
    {
        let expands: Vec<_> = nodes(branch)
            .into_iter()
            .filter(|node| matches!(node.operator(), RowOperator::Expand(_)))
            .collect();
        assert_eq!(expands.len(), 2);
        if expansion_accepts(expands[0], 11) {
            assert!(expansion_accepts(expands[0], 12));
            permutations += 1;
        } else {
            assert!(expansion_accepts(expands[0], 13));
        }
        assert_eq!(branch.contract().occurrences().len(), 4);
    }
    assert!(permutations > 0);
}

#[test]
fn binding_requires_evidence_for_endpoint_roles_and_retains_exact_text() {
    let domain = &DOMAINS[0];
    let mut graph = space(domain, false, false);
    graph.stated_literal = Some(("apixaban", PredicateId(11)));
    let cue = format!("{} apixaban", domain.cue.trim_end_matches('?'));
    let bound = bind(&graph, &cue);
    let [branch] = paths(&bound) else {
        panic!("the stated object must be terminal")
    };
    let terminal = &branch.inputs()[0].inputs()[1];
    let predicate = predicate_of(terminal);
    let sense = predicate_value(PredicateId(11));
    let exact = Scalar::Text("apixaban".into());
    let different = Scalar::Text("Apixaban".into());
    let fields = ClaimFields::at(terminal.contract().occurrences()[0].0 as usize - 1);
    for (text, expected) in [(&exact, Truth::True), (&different, Truth::False)] {
        assert_eq!(
            predicate
                .evaluate(|var| {
                    if var == fields.predicate {
                        Some(&sense)
                    } else if var == fields.text {
                        Some(text)
                    } else {
                        None
                    }
                })
                .unwrap(),
            expected
        );
    }
}

#[test]
fn binding_requires_evidence_for_endpoint_roles_in_direct_and_declared_cells() {
    for domain in &DOMAINS {
        let cue = domain.cue.replace(domain.pending, "");
        let bound = bind(&space(domain, false, false), &cue);
        let [plan] = claims(&bound) else {
            panic!("one grounded relation")
        };
        assert!(nodes(plan)
            .iter()
            .all(|node| !matches!(node.operator(), RowOperator::Expand(_))));
    }

    let cell = ClaimCell::new(entity(1).to_bytes(), "catalog:registered_under").unwrap();
    let plan = bind_cell(scope(), &cell).unwrap();
    let expr = predicate_of(&plan.inputs()[0]);
    let fields = ClaimFields::at(0);
    let exact_name = Scalar::Text("catalog:registered_under".into());
    let other_name = Scalar::Text("another:registered_under".into());
    let exact_subject = entity_value(entity(1));
    let other_subject = entity_value(entity(2));
    for (subject, label, expected) in [
        (&exact_subject, &exact_name, Truth::True),
        (&exact_subject, &other_name, Truth::False),
        (&other_subject, &exact_name, Truth::False),
    ] {
        assert_eq!(
            expr.evaluate(|field| {
                if field == fields.subject {
                    Some(subject)
                } else if field == fields.label {
                    Some(label)
                } else {
                    None
                }
            })
            .unwrap(),
            expected
        );
    }
}

#[test]
fn binding_preserves_said_at_window_as_a_ranked_lane() {
    use brain_protocol::ops::memory::RecallTimeWindowWire;

    let domain = &DOMAINS[0];
    let window = SaidAtWindow::of_request(
        domain.cue,
        Some(&RecallTimeWindowWire {
            from_unix_nanos: Some(-3),
            until_unix_nanos: Some(2),
            reference_unix_nanos: None,
        }),
    )
    .unwrap();
    let bound = bind_with(
        &space(domain, false, false),
        domain.cue,
        RecallTimeConstraint {
            event_from_unix_nanos: Some(20),
            record_as_of_unix_nanos: Some(40),
        },
        Some(&window),
        128,
    );
    assert_eq!(bound.record_as_of(), Some(40));
    let lane = bound.said_at().unwrap();
    assert!(matches!(lane.operator(), RowOperator::Rank { .. }));
    let said_at = predicate_of(&lane.inputs()[0]);
    for instant in [-4, -3, 0, 1, 2] {
        let scalar = Scalar::Time(TimeAxis::SaidAt, TimeAxis::said_at_key(instant));
        assert_eq!(
            said_at.evaluate(|_| Some(&scalar)).unwrap(),
            Truth::from(window.contains(instant))
        );
    }

    let branch = &paths(&bound)[0];
    let event = predicate_of(&branch.inputs()[0].inputs()[1]);
    for (instant, expected) in [
        (Scalar::Time(TimeAxis::Event, 19), Truth::False),
        (Scalar::Time(TimeAxis::Event, 20), Truth::True),
        (Scalar::Null(ScalarType::Time(TimeAxis::Event)), Truth::True),
    ] {
        assert_eq!(event.evaluate(|_| Some(&instant)).unwrap(), expected);
    }

    let alternatives = SaidAtWindow::of_cue("on 07.05.2023", None).unwrap();
    let bound = bind_with(
        &space(domain, false, false),
        domain.cue,
        RecallTimeConstraint::default(),
        Some(&alternatives),
        128,
    );
    let predicate = predicate_of(&bound.said_at().unwrap().inputs()[0]);
    let Expr::Or(spans) = predicate else {
        panic!("calendar alternatives must retain their individual predicates")
    };
    assert_eq!(spans.len(), alternatives.spans().len());
    assert_eq!(spans.len(), 2);
    for span in alternatives.spans() {
        let scalar = Scalar::Time(
            TimeAxis::SaidAt,
            TimeAxis::said_at_key(span.from().unwrap()),
        );
        assert_eq!(predicate.evaluate(|_| Some(&scalar)).unwrap(), Truth::True);
    }
}

fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars).collect()
    })
}
