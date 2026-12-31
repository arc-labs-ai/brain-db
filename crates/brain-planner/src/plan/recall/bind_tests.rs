use std::cell::Cell;
use std::time::{Duration, Instant};

use brain_core::{EntityId, EntityTypeId, PredicateId, SpaceId};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::{
    bind_cell, entity_value, predicate_value, BoundRecall, CheckedProjection, ClaimFields,
    CueProjection,
};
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
use brain_metadata::schema::predicate::ObjectConstraint;
use brain_metadata::tables::entity_mention::{CueStatement, StatedText};
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryLookupError, InventoryMatch,
};
use brain_metadata::tables::predicate::PredicateDefinition;

/// What a stored claim holds at its object end.
#[derive(Clone, Copy)]
enum Far {
    Entity(EntityId),
    Literal,
}

/// A space of named entities, relation labels and stored claims, read the
/// way the recall inventory reads a space.
#[derive(Default)]
struct Space {
    names: Vec<(&'static str, EntityId, EntityTypeId)>,
    relations: Vec<(&'static str, PredicateId)>,
    claims: Vec<(EntityId, PredicateId, Far)>,
    stated_literal: Option<(&'static str, PredicateId)>,
    declarations: Vec<(PredicateId, EntityId, LinkEnd)>,
    predicates: Vec<PredicateDefinition>,
    inverses: Vec<(PredicateId, PredicateId)>,
    answer_types: Vec<(&'static str, EntityTypeId)>,
    membership_probes: Cell<usize>,
    /// Entities created from a name nothing matched, not yet resolved:
    /// Open. Every other entity is Confirmed.
    open: Vec<EntityId>,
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
    fn standing(
        &self,
        entity: EntityId,
        budget: &mut InventoryBudget,
    ) -> Result<brain_metadata::EntityStanding, InventoryLookupError> {
        budget.probe()?;
        Ok(if self.open.contains(&entity) {
            brain_metadata::EntityStanding::Open
        } else {
            brain_metadata::EntityStanding::Confirmed
        })
    }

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

    fn declared_ends(
        &self,
        predicate: PredicateId,
        entity: EntityId,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<LinkEnd>, InventoryLookupError> {
        budget.probe()?;
        Ok(self
            .declarations
            .iter()
            .filter_map(|&(sense, id, end)| (sense == predicate && id == entity).then_some(end))
            .collect())
    }

    fn declared_predicate(
        &self,
        predicate: PredicateId,
        budget: &mut InventoryBudget,
    ) -> Result<Option<PredicateDefinition>, InventoryLookupError> {
        budget.probe()?;
        Ok(self
            .predicates
            .iter()
            .find(|row| row.id() == predicate)
            .cloned())
    }

    fn declared_inverse(
        &self,
        predicate: PredicateId,
        budget: &mut InventoryBudget,
    ) -> Result<Option<PredicateId>, InventoryLookupError> {
        budget.probe()?;
        Ok(self
            .inverses
            .iter()
            .find_map(|&(id, inverse)| (id == predicate).then_some(inverse)))
    }

    fn relation_links(
        &self,
        senses: &[PredicateId],
        entity: EntityId,
        _at: brain_metadata::ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        self.membership_probes.set(self.membership_probes.get() + 1);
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
        self.membership_probes.set(self.membership_probes.get() + 1);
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
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        budget.probe()?;
        Ok(self
            .answer_types
            .iter()
            .find_map(|&(name, class)| {
                (name == span).then_some(InventoryMatch::Unique(AnswerTypeCandidate::EntityType(
                    class,
                )))
            })
            .unwrap_or(InventoryMatch::Unknown))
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
        cue: "Which drug was prescribed by the doctor who saw Neria?",
        anchor: "neria",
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
        declarations: Vec::new(),
        membership_probes: Cell::new(0),
        ..Space::default()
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
    bind_projection(inventory, cue, time, window, work, CheckedProjection::Value)
}

fn bind_projection(
    inventory: &dyn SlotInventory,
    cue: &str,
    time: RecallTimeConstraint,
    window: Option<&SaidAtWindow>,
    work: usize,
    projection: CheckedProjection,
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
        .bind_checked_rows(&bound, window, None, true, work, deadline, projection)
        .unwrap();
    work.into_rows()
}

fn paths(bound: &BoundRecall) -> &[RowPlan] {
    let CueProjection::Paths(paths) = bound.cue() else {
        panic!("expected grounded paths, got {:?}", bound.cue());
    };
    paths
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
fn a_declared_cell_binds_its_own_storage_prefix() {
    let cell = ClaimCell::new(entity(1).to_bytes(), "catalog:registered_under").unwrap();
    let plan = bind_cell(scope(), &cell).unwrap();
    let RowOperator::Seek {
        constraint: SeekConstraint::Prefix(prefix),
        ..
    } = plan.inputs()[0].operator()
    else {
        panic!("a declared cell must seek its own prefix");
    };
    let fields = ClaimFields::at(0);
    assert_eq!(
        prefix.as_ref(),
        &[
            (fields.subject, entity_value(entity(1))),
            (
                fields.label,
                Scalar::Text("catalog:registered_under".into())
            ),
        ]
    );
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

    // A claim's event time is the interval it cites: one ending where the
    // window starts is outside it, one starting there inside, and an unknown
    // time is kept.
    let branch = &paths(&bound)[0];
    let event = predicate_of(&branch.inputs()[0].inputs()[1]);
    let cited = |start, end| {
        Scalar::Interval(
            crate::query::TimeRange::new(TimeAxis::Event, Some(start), Some(end)).unwrap(),
        )
    };
    for (interval, expected) in [
        (cited(19, 20), Truth::False),
        (cited(20, 21), Truth::True),
        (
            Scalar::Null(ScalarType::Interval(TimeAxis::Event)),
            Truth::True,
        ),
    ] {
        assert_eq!(event.evaluate(|_| Some(&interval)).unwrap(), expected);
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

fn declared_empty_cells_bind_without_a_membership_probe() {
    use super::{AnswerCardinality, AnswerRole, AnswerType, BindingOutcome, RequiredProjection};
    use crate::plan::recall::{BindingCandidates, SlotIntent};

    for (size, senses, direction, name, cutoff) in [
        (0, 1, LinkEnd::Subject, "林", None),
        (0, 1, LinkEnd::Object, "ánu", Some(0)),
        (1, 2, LinkEnd::Object, "rün", Some(12)),
        (4, 1, LinkEnd::Subject, "koro", Some(19)),
        (12, 3, LinkEnd::Subject, "sava", Some(u64::MAX)),
    ] {
        let alias = "söl";
        let cue = if size == 4 {
            format!("{name} {alias} clasifica")
        } else {
            format!("{name} clasifica")
        };
        let mut inventory = Space {
            names: vec![(name, entity(1), PERSON), (alias, entity(1), PERSON)],
            relations: Vec::new(),
            claims: Vec::new(),
            stated_literal: None,
            declarations: Vec::new(),
            membership_probes: Cell::new(0),
            ..Space::default()
        };
        for number in 1..=senses {
            let sense = PredicateId::from(number);
            inventory.relations.push(("clasifica", sense));
            inventory.declarations.push((sense, entity(1), direction));
        }
        for number in 0..size {
            inventory
                .claims
                .push((entity(number + 2), PredicateId::from(1), Far::Literal));
        }
        let deadline = Instant::now() + Duration::from_secs(60);
        let bound = BoundQuery::new(
            scope(),
            Some(&cue),
            None,
            RowPredicateSummary::Unfiltered,
            10,
            deadline,
        )
        .unwrap();
        let slots = RecallSlotInput::new(
            scope(),
            &inventory,
            &cue,
            brain_metadata::ReadInstant::at_unix_nanos(1),
        )
        .with_subject_hint("[]");
        let intent = slots.resolve_intent(&bound, deadline);
        assert_eq!(inventory.membership_probes.get(), 0);
        let SlotIntent::Grounded(cell) = intent else {
            let SlotIntent::Ambiguous(BindingCandidates::Predicate(ids)) = intent else {
                panic!("expected competing senses");
            };
            assert_eq!(ids.len(), senses as usize);
            assert!(matches!(
                slots.bind_required(&bound, 10, deadline).unwrap().outcome(),
                BindingOutcome::Ambiguous(BindingCandidates::Predicate(_))
            ));
            continue;
        };
        assert_eq!(senses, 1);
        assert_eq!(cell.sense(), PredicateId::from(1));
        assert_eq!(
            cell.endpoints().subject(),
            (direction == LinkEnd::Subject).then(|| entity(1)),
        );
        assert_eq!(
            cell.endpoints().object(),
            (direction == LinkEnd::Object).then(|| entity(1)),
        );
        let planned = slots.bind_required(&bound, 10, deadline).unwrap();
        assert_eq!(inventory.membership_probes.get(), 0);
        let BindingOutcome::Bound(required) = planned.outcome() else {
            panic!("expected a checked required cell");
        };
        assert_eq!(required.projection(), RequiredProjection::Claims);
        let requirements = required.answer_requirements();
        assert_eq!(requirements.cardinality(), AnswerCardinality::Single);
        let [branch] = requirements.branches() else {
            panic!("expected a single interpretation");
        };
        let (kind, anchor) = match direction {
            LinkEnd::Subject => (AnswerType::ClaimObject, AnswerRole::Subject),
            LinkEnd::Object => (AnswerType::Scalar(super::ENTITY), AnswerRole::Object),
        };
        assert_eq!(branch.values()[0].kind(), kind);
        assert_eq!(branch.premise().unwrap().anchor(), anchor);
        assert_eq!(required.alternatives().len(), 1);
        assert!(!required.alternatives()[0]
            .contract()
            .occurrences()
            .is_empty());

        let cell = ClaimCell::new(entity(1).to_bytes(), "catalog:classifies").unwrap();
        let planned = BoundRecall::declared_cell(scope(), &cell, cutoff).unwrap();
        assert_eq!(planned.record_as_of(), cutoff);
        let BindingOutcome::Bound(required) = planned.outcome() else {
            panic!("declared keys bind at every selected recorded cutoff");
        };
        assert!(matches!(
            required.alternatives()[0].inputs()[0].operator(),
            RowOperator::Seek { .. }
        ));
    }
}

fn ambiguous_or_interrupted_binding_keeps_its_outcome() {
    use super::{BindingOutcome, RecallInputs};
    use crate::plan::recall::{BindingCandidates, BindingStop, BindingUnavailable, SlotStop};

    let mut inventory = Space {
        names: vec![("faro", entity(1), PERSON)],
        relations: vec![
            ("rango", PredicateId::from(1)),
            ("rango", PredicateId::from(2)),
        ],
        claims: Vec::new(),
        stated_literal: None,
        declarations: vec![
            (PredicateId::from(1), entity(1), LinkEnd::Subject),
            (PredicateId::from(2), entity(1), LinkEnd::Object),
        ],
        membership_probes: Cell::new(0),
        ..Space::default()
    };
    let cue = "faro rango";
    let ambiguous = bind(&inventory, cue);
    let BindingOutcome::Ambiguous(BindingCandidates::Endpoints(choices)) = ambiguous.outcome()
    else {
        panic!("different intended roles are ambiguous");
    };
    assert_eq!(choices.len(), 2);
    inventory.declarations[1].2 = LinkEnd::Subject;
    let coincident_roles = bind(&inventory, cue);
    assert!(
        matches!(coincident_roles.outcome(), BindingOutcome::Ambiguous(BindingCandidates::Predicate(ids)) if ids.len() == 2)
    );
    inventory.relations.truncate(1);
    let stopped = bind_with(&inventory, cue, RecallTimeConstraint::default(), None, 0);
    assert_eq!(
        stopped.outcome(),
        &BindingOutcome::Stopped(BindingStop::Plan(SlotStop::WorkLimit))
    );
    let historical = bind_with(
        &inventory,
        cue,
        RecallTimeConstraint {
            event_from_unix_nanos: None,
            record_as_of_unix_nanos: Some(1),
        },
        None,
        10,
    );
    assert_eq!(
        historical.outcome(),
        &BindingOutcome::Unavailable(BindingUnavailable::HistoricalVocabulary)
    );

    inventory.names.push(("faro", entity(2), THING));
    let ambiguous = bind(&inventory, cue);
    let BindingOutcome::Ambiguous(BindingCandidates::Entity(choices)) = ambiguous.outcome() else {
        panic!("a homonym retains the distinct admitted identities");
    };
    assert_eq!(choices, &[entity(1), entity(2)]);
    let malformed = bind(&inventory, "'[{}]'");
    assert_eq!(malformed.outcome(), &BindingOutcome::RankedDiscovery);

    let deadline = Instant::now();
    let query = BoundQuery::new(
        scope(),
        Some(cue),
        None,
        RowPredicateSummary::Unfiltered,
        10,
        deadline + Duration::from_secs(60),
    )
    .unwrap();
    let slots = RecallSlotInput::new(
        scope(),
        &inventory,
        cue,
        brain_metadata::ReadInstant::at_unix_nanos(1),
    )
    .resolve_until(&query, deadline)
    .unwrap();
    let interrupted = RecallInputs {
        slots: &slots,
        said_at: None,
        record_as_of: None,
        paths: true,
        work: 10,
        until: deadline,
    }
    .bind(scope(), super::CheckedProjection::Value)
    .unwrap();
    assert!(matches!(
        interrupted.outcome(),
        BindingOutcome::Stopped(BindingStop::Slot {
            reason: SlotStop::Deadline,
            ..
        })
    ));
}

fn declared_chain_inventory() -> Space {
    use brain_core::nodes::statement::Predicate;

    let terminal_class = EntityTypeId(41);
    let (first, second, reverse) = (
        PredicateId::from(10),
        PredicateId::from(11),
        PredicateId::from(12),
    );
    let predicate = |id, name: &str, subject: EntityTypeId, object: EntityTypeId| {
        PredicateDefinition::from_predicate(
            &Predicate {
                id,
                namespace: "catalog".into(),
                name: name.into(),
                kind_constraint: None,
                object_type_constraint_byte: ObjectConstraint::entity(object.raw())
                    .object_type_byte,
                object_entity_type_id: object.raw(),
                subject_entity_type_id: subject.raw(),
                schema_version: 1,
                description: String::new(),
                is_stateful: false,
                volatile: false,
            },
            1,
        )
    };
    Space {
        names: vec![("faro", entity(1), PERSON)],
        relations: vec![("conduce", first), ("inscribe", second)],
        declarations: vec![(first, entity(1), LinkEnd::Subject)],
        predicates: vec![
            predicate(first, "conduce", PERSON, THING),
            predicate(second, "inscribe", THING, terminal_class),
            predicate(reverse, "inscrito", terminal_class, THING),
        ],
        inverses: vec![(second, reverse)],
        answer_types: vec![("circuito", terminal_class), ("persona", PERSON)],
        ..Space::default()
    }
}

#[test]
fn checked_relationship_projection_preserves_cell_scope_time_and_citations() {
    use super::{
        AnswerCardinality, AnswerRole, BindingOutcome, RequiredProjection, SourceRequirement,
    };
    use crate::plan::recall::MEMBER_TOTAL;
    use crate::query::{AggregateExpr, OccurrenceTimePredicate, TimeForm, TimeRange, UnknownTime};

    let sense = PredicateId::from(17);
    let inventory = Space {
        names: vec![("faro", entity(1), THING), ("lina", entity(2), PERSON)],
        relations: vec![("clasifica", sense)],
        declarations: vec![
            (sense, entity(1), LinkEnd::Object),
            (sense, entity(2), LinkEnd::Subject),
        ],
        ..Space::default()
    };
    let from = 120_000_000_000;
    let time = RecallTimeConstraint {
        event_from_unix_nanos: Some(from),
        ..Default::default()
    };
    for projection in [CheckedProjection::List, CheckedProjection::Count] {
        let result = bind_projection(&inventory, "faro clasifica", time, None, 16, projection);
        let BindingOutcome::Bound(intent) = result.outcome() else {
            panic!("declared reverse cell must bind a checked projection");
        };
        let [plan] = intent.alternatives() else {
            panic!("expected one interpreted population");
        };
        let [branch] = intent.answer_requirements().branches() else {
            panic!("expected one proof branch");
        };
        let [claim] = branch.occurrences() else {
            panic!("one claim occurrence must supply the proof");
        };
        assert_eq!(plan.contract().scope(), scope());
        assert_eq!(claim.source(), SourceRequirement::CitingSource);
        assert_eq!(branch.premise().unwrap().anchor(), AnswerRole::Object);
        let [(event, predicate)] = claim.time() else {
            panic!("the event-time requirement must survive collection lowering");
        };
        let fields = ClaimFields::at(1);
        assert_eq!(*event, fields.event);
        assert_eq!(
            *predicate,
            OccurrenceTimePredicate::new(
                fields.occurrence,
                TimeRange::new(TimeAxis::Event, Some(from), None).unwrap(),
                TimeForm::Interval,
            )
            .unwrap()
            .with_unknown(UnknownTime::Exclude)
        );
        match projection {
            CheckedProjection::List => {
                assert_eq!(intent.projection(), RequiredProjection::Set);
                assert_eq!(
                    intent.answer_requirements().cardinality(),
                    AnswerCardinality::Set
                );
            }
            CheckedProjection::Count => {
                assert_eq!(intent.projection(), RequiredProjection::Aggregate);
                assert_eq!(
                    intent.answer_requirements().cardinality(),
                    AnswerCardinality::Aggregate
                );
                assert_eq!(branch.reduction().distinct()[0].var(), fields.subject);
                assert_eq!(
                    branch.reduction().aggregates(),
                    &[(
                        MEMBER_TOTAL,
                        AggregateExpr::Count {
                            value: Some(fields.subject)
                        }
                    )],
                );
            }
            CheckedProjection::Value => unreachable!("test exercises collection projections"),
        }
    }

    assert_eq!(
        bind_projection(
            &inventory,
            "lina clasifica faro",
            time,
            None,
            16,
            CheckedProjection::Count,
        )
        .outcome(),
        &BindingOutcome::RankedDiscovery
    );
}

#[test]
fn checked_relationship_projection_deduplicates_alternatives_before_counting() {
    use super::{AnswerCardinality, BindingOutcome, RequiredProjection, SourceRequirement};
    use crate::query::{CandidateCoverage, JoinKind};

    let mut inventory = declared_chain_inventory();
    let cue = "faro conduce inscribe circuito";
    let bind_count = |inventory: &Space| {
        bind_projection(
            inventory,
            cue,
            RecallTimeConstraint::default(),
            None,
            16,
            CheckedProjection::Count,
        )
    };
    let result = bind_count(&inventory);
    let BindingOutcome::Bound(intent) = result.outcome() else {
        panic!("expected a checked chain count");
    };
    assert_eq!(intent.projection(), RequiredProjection::Set);
    assert_eq!(
        intent.answer_requirements().cardinality(),
        AnswerCardinality::Set
    );
    assert_eq!(intent.alternatives().len(), 2);
    for (plan, branch) in intent
        .alternatives()
        .iter()
        .zip(intent.answer_requirements().branches())
    {
        assert_eq!(plan.contract().coverage(), CandidateCoverage::Exact);
        assert!(matches!(
            plan.inputs()[0].operator(),
            RowOperator::Join {
                kind: JoinKind::Semi,
                ..
            }
        ));
        assert_eq!(
            branch
                .occurrences()
                .iter()
                .map(|occurrence| occurrence.source())
                .collect::<Vec<_>>(),
            [
                SourceRequirement::CitingSource,
                SourceRequirement::CitingSource,
                SourceRequirement::Version
            ]
        );
        assert!(branch.reduction().aggregates().is_empty());
    }

    inventory.inverses.clear();
    let result = bind_count(&inventory);
    let BindingOutcome::Bound(intent) = result.outcome() else {
        panic!("expected a checked single-arm chain count");
    };
    assert_eq!(intent.projection(), RequiredProjection::Aggregate);
    let [branch] = intent.answer_requirements().branches() else {
        panic!("expected one count proof");
    };
    assert_eq!(
        branch.reduction().distinct()[0].var(),
        ClaimFields::at(2).object
    );
    assert_eq!(branch.occurrences().len(), 3);
}

#[test]
fn checked_relationship_projection_keeps_unresolved_cues_out_of_proof() {
    use super::BindingOutcome;

    let mut inventory = declared_chain_inventory();
    let project = |inventory: &Space, cue| {
        bind_projection(
            inventory,
            cue,
            RecallTimeConstraint::default(),
            None,
            16,
            CheckedProjection::List,
        )
    };
    assert_eq!(
        project(&inventory, "faro conduce inscribe desconocido").outcome(),
        &BindingOutcome::RankedDiscovery
    );
    inventory.names.push(("faro", entity(2), PERSON));
    assert!(matches!(
        project(&inventory, "faro conduce inscribe circuito").outcome(),
        BindingOutcome::Ambiguous(_)
    ));
}

#[test]
fn grounded_chain_terminal_class_is_checked_in_every_arm() {
    use super::BindingOutcome;
    use crate::plan::recall::{
        BindingStop, BindingUnavailable, SlotIntent, SlotStop, SourceRequirement,
    };
    use crate::query::{
        EvidenceProjection, JoinKind, PhysicalPlan, RelationOccurrence, EXACT_RECALL_BUDGET,
    };

    let terminal_class = EntityTypeId(41);
    let inventory = declared_chain_inventory();
    let cue = "faro conduce inscribe circuito";
    let deadline = Instant::now() + Duration::from_secs(10);
    let bound = BoundQuery::new(
        scope(),
        Some(cue),
        None,
        RowPredicateSummary::Unfiltered,
        10,
        deadline,
    )
    .unwrap();
    let slots = RecallSlotInput::new(
        scope(),
        &inventory,
        cue,
        brain_metadata::ReadInstant::at_unix_nanos(1),
    );
    let SlotIntent::Chain(chain) = slots.resolve_intent(&bound, deadline) else {
        panic!("schema-backed cue must bind a chain");
    };
    assert_eq!(chain.terminal_class(), Some(terminal_class));

    let result = bind_with(&inventory, cue, RecallTimeConstraint::default(), None, 6);
    let BindingOutcome::Bound(intent) = result.outcome() else {
        panic!("expected a checked path");
    };
    assert_eq!(intent.alternatives().len(), 2);
    let fields = ClaimFields::at(2);
    let claim_occurrences = [ClaimFields::at(1).occurrence, fields.occurrence];
    let class_occurrence = RelationOccurrence(fields.occurrence.0 + 1);
    for ((branch, plan), endpoint) in intent
        .answer_requirements()
        .branches()
        .iter()
        .zip(intent.alternatives())
        .zip([fields.object, fields.subject])
    {
        let RowOperator::Project(projection) = plan.operator() else {
            panic!("expected terminal projection");
        };
        assert_eq!(projection.values.as_ref(), &[endpoint]);
        let evidence_order = [claim_occurrences[0], claim_occurrences[1], class_occurrence];
        assert_eq!(
            projection.evidence,
            EvidenceProjection::Occurrences(Box::new(evidence_order))
        );
        assert_eq!(
            branch
                .occurrences()
                .iter()
                .map(|requirement| requirement.occurrence())
                .collect::<Vec<_>>(),
            evidence_order
        );
        for (requirement, source) in branch.occurrences().iter().zip([
            SourceRequirement::CitingSource,
            SourceRequirement::CitingSource,
            SourceRequirement::Version,
        ]) {
            assert_eq!(requirement.source(), source);
        }
        assert!(!branch
            .derivation()
            .satisfied::<std::convert::Infallible>(|occurrence| Ok(occurrence != class_occurrence))
            .unwrap());
        let membership = &plan.inputs()[0];
        let RowOperator::Join {
            kind: JoinKind::Semi,
            keys,
            ..
        } = membership.operator()
        else {
            panic!("expected terminal membership check");
        };
        assert_eq!(keys[0].left, endpoint);
        let RowOperator::Seek {
            source,
            constraint: SeekConstraint::Prefix(class),
        } = membership.inputs()[1].operator()
        else {
            panic!("expected membership lookup");
        };
        assert_eq!(source.name(), "entity_classes");
        assert_eq!(source.occurrence(), class_occurrence);
        assert_eq!(
            class.as_ref(),
            &[(
                source.shape().fields()[1].var(),
                Scalar::Unsigned(u64::from(terminal_class.raw()))
            )]
        );
        assert_eq!(keys[0].right, source.shape().fields()[0].var());
        let PhysicalPlan::Rows(physical) =
            PhysicalPlan::lower_rows(plan, None, EXACT_RECALL_BUDGET, deadline).unwrap()
        else {
            panic!("expected checked physical rows");
        };
        assert_eq!(
            physical.contract().coverage(),
            crate::query::CandidateCoverage::Exact
        );
        assert_eq!(
            physical.inputs()[0].inputs()[1].contract().occurrences(),
            &[class_occurrence]
        );
    }

    assert!(matches!(
        bind_with(&inventory, cue, RecallTimeConstraint::default(), None, 5).outcome(),
        BindingOutcome::Stopped(BindingStop::Plan(SlotStop::WorkLimit))
    ));
    let unqualified = bind_with(
        &inventory,
        "faro conduce inscribe",
        RecallTimeConstraint::default(),
        None,
        4,
    );
    let BindingOutcome::Bound(intent) = unqualified.outcome() else {
        panic!("classless path keeps its grant");
    };
    for plan in intent.alternatives() {
        let RowOperator::Project(projection) = plan.operator() else {
            panic!("expected projection");
        };
        assert_eq!(
            projection.evidence,
            EvidenceProjection::Occurrences(Box::new(claim_occurrences))
        );
    }
    for unresolved in [
        "faro conduce inscribe desconocido",
        "faro conduce inscribe persona",
    ] {
        assert!(matches!(
            bind(&inventory, unresolved).outcome(),
            BindingOutcome::RankedDiscovery
        ));
    }
    let historical = bind_with(
        &inventory,
        cue,
        RecallTimeConstraint {
            record_as_of_unix_nanos: Some(1),
            ..Default::default()
        },
        None,
        6,
    );
    assert!(matches!(
        historical.outcome(),
        BindingOutcome::Unavailable(BindingUnavailable::HistoricalVocabulary)
    ));
}

fn hard_time_predicates_keep_axis_boundaries_and_unknowns() {
    use super::{AnswerRole, DeclaredHop, DeclaredOccurrence, RequiredIntent, WitnessMultiplicity};
    use crate::query::{
        BindingError, EvidenceProjection, Field, IdentityType, OccurrenceTimePredicate,
        PathSemantics, ReadSource, RelationOccurrence, RowShape, TimeForm, TimeRange, UnknownTime,
    };

    let first = RelationOccurrence(9);
    let second = RelationOccurrence(3);
    let axis = TimeAxis::SaidAt;
    let form = TimeForm::Point;
    let signed = TimeRange::said_at(Some(-9), Some(0)).unwrap();
    let predicate = OccurrenceTimePredicate::new(first, signed, form).unwrap();
    let said_at = Var(3);
    let event = Var(8);
    let test = Expr::OccurrenceTime(predicate, said_at);
    for (instant, expected) in [
        (i64::MIN, Truth::False),
        (-10, Truth::False),
        (-9, Truth::True),
        (-1, Truth::True),
        (0, Truth::False),
        (i64::MAX, Truth::False),
    ] {
        let instant = Scalar::said_at(instant);
        assert_eq!(test.evaluate(|_| Some(&instant)), Ok(expected));
    }
    let unknown = Scalar::Null(ScalarType::Time(axis));
    assert_eq!(test.evaluate(|_| Some(&unknown)), Ok(Truth::Unknown));
    let includes = Expr::OccurrenceTime(predicate.with_unknown(UnknownTime::Include), said_at);
    assert_eq!(includes.evaluate(|_| Some(&unknown)), Ok(Truth::True));
    let missing = Scalar::MissingTime(axis, form);
    assert_eq!(
        includes.evaluate(|_| Some(&missing)),
        Err(BindingError::MissingTimeDerivation(axis))
    );

    let range = TimeRange::new(TimeAxis::Valid, Some(12), None).unwrap();
    let validity = Expr::OccurrenceTime(
        OccurrenceTimePredicate::new(second, range, TimeForm::Interval).unwrap(),
        event,
    );
    for (start, end, expected) in [
        (None, Some(12), Truth::False),
        (None, Some(13), Truth::True),
        (Some(3), None, Truth::True),
        (None, None, Truth::True),
        (Some(12), Some(13), Truth::True),
    ] {
        let interval = Scalar::Interval(TimeRange::new(TimeAxis::Valid, start, end).unwrap());
        assert_eq!(validity.evaluate(|_| Some(&interval)), Ok(expected));
    }
    for axis in [TimeAxis::Asserted, TimeAxis::Event] {
        let range = TimeRange::new(axis, None, Some(21)).unwrap();
        let test = Expr::OccurrenceTime(
            OccurrenceTimePredicate::new(second, range, form).unwrap(),
            event,
        );
        let before = Scalar::Time(axis, 20);
        let boundary = Scalar::Time(axis, 21);
        assert_eq!(test.evaluate(|_| Some(&before)), Ok(Truth::True));
        assert_eq!(test.evaluate(|_| Some(&boundary)), Ok(Truth::False));
    }
    let record = TimeRange::new(TimeAxis::Record, Some(1), None).unwrap();
    assert_eq!(
        OccurrenceTimePredicate::new(first, record, form),
        Err(BindingError::RecordTimePredicate),
    );

    let [start, intermediate, entry, terminal] = [Var(1), Var(2), Var(5), Var(6)];
    let entity_type = ScalarType::Identity(IdentityType::Entity);
    let scan = |name, id, fields| {
        RowPlan::new(
            scope(),
            RowOperator::Scan(
                ReadSource::new(name, id, RowShape::new(fields).unwrap(), Vec::new()).unwrap(),
            ),
            Vec::new(),
        )
        .unwrap()
    };
    let first_scan = || {
        scan(
            "initial",
            first,
            vec![
                Field::required(start, entity_type),
                Field::required(intermediate, entity_type),
                Field::time(said_at, first, TimeAxis::SaidAt, form),
            ],
        )
    };
    let second_scan = scan(
        "terminal",
        second,
        vec![
            Field::required(entry, entity_type),
            Field::required(terminal, ScalarType::Integer),
            Field::time(event, second, TimeAxis::Valid, TimeForm::Interval),
            Field::time(said_at, second, TimeAxis::SaidAt, form),
        ],
    );
    assert!(matches!(
        DeclaredOccurrence::new(second_scan)
            .unwrap()
            .time(said_at, predicate),
        Err(crate::query::RowPlanError::Binding(
            BindingError::TimeFieldOccurrence { .. }
        )),
    ));
    let predicate_field = Var(7);
    let next = |sense| {
        let source = scan(
            "terminal",
            second,
            vec![
                Field::required(entry, entity_type),
                Field::required(terminal, ScalarType::Integer),
                Field::required(predicate_field, ScalarType::Unsigned),
                Field::time(event, second, TimeAxis::Valid, TimeForm::Interval),
            ],
        );
        DeclaredOccurrence::new(source)
            .unwrap()
            .constrain(validity.clone())
            .unwrap()
            .bind(terminal, Scalar::Integer(-11))
            .unwrap()
            .bind(predicate_field, Scalar::Unsigned(sense))
            .unwrap()
            .orient(entry, terminal)
            .unwrap()
    };
    let head = || {
        DeclaredOccurrence::new(first_scan())
            .unwrap()
            .time(said_at, predicate)
            .unwrap()
            .bind(start, entity_value(entity(1)))
            .unwrap()
            .orient(start, intermediate)
            .unwrap()
    };
    let branches = [1, 3, 11]
        .into_iter()
        .map(|sense| {
            DeclaredHop::declared_path(head(), [next(sense)], PathSemantics::Simple, vec![terminal])
                .unwrap()
        })
        .collect::<Vec<_>>();
    let required = RequiredIntent::paths(branches, WitnessMultiplicity::Canonical).unwrap();
    assert_eq!(required.alternatives().len(), 3);
    for (id, alternative) in required.alternatives().iter().enumerate() {
        let branch = required
            .answer_requirements()
            .branch(crate::query::BranchId(id as u32))
            .unwrap();
        assert_eq!(
            branch
                .occurrences()
                .iter()
                .map(|item| item.occurrence())
                .collect::<Vec<_>>(),
            [first, second]
        );
        assert_eq!(branch.occurrences()[0].time(), &[(said_at, predicate)]);
        assert_eq!(branch.occurrences()[1].time()[0].1.axis(), TimeAxis::Valid);
        for (occurrence, endpoints) in branch
            .occurrences()
            .iter()
            .zip([[start, intermediate], [entry, terminal]])
        {
            for (role, var) in [AnswerRole::Entry, AnswerRole::Exit]
                .into_iter()
                .zip(endpoints)
            {
                assert!(occurrence
                    .roles()
                    .iter()
                    .any(|binding| binding.role() == role && binding.field().var() == var));
            }
        }
        let RowOperator::Project(projection) = alternative.operator() else {
            panic!("the path projects its own proof order");
        };
        assert_eq!(
            projection.evidence,
            EvidenceProjection::Occurrences(Box::new([first, second]))
        );
        let join = &alternative.inputs()[0];
        assert_eq!(join.inputs()[0].contract().occurrences(), &[first]);
        assert_eq!(join.inputs()[1].contract().occurrences(), &[second]);
        let all = nodes(alternative);
        assert!(all.iter().any(|node| matches!(node.operator(), RowOperator::Filter(Expr::OccurrenceTime(value, _)) if value.axis() == TimeAxis::SaidAt && value.occurrence() == first)));
        assert!(all.iter().any(|node| matches!(node.operator(), RowOperator::Filter(Expr::OccurrenceTime(value, _)) if value.axis() == TimeAxis::Valid && value.occurrence() == second)));
    }
}

#[test]
fn required_answer_plans_preserve_declared_roles_and_alternatives() {
    use super::{
        AnswerCardinality, AnswerDeclaration, AnswerNulls, AnswerType, DerivationRequirement,
        EventDistinctProjection, EventOperand, EventOperation, EventOperator, IntentError,
        RequiredIntent, RequiredProjection, WitnessMultiplicity,
    };
    use crate::plan::recall::{SetIntent, SetProjection};
    use crate::query::{Field, ReadSource, RelationOccurrence, RowShape};

    declared_empty_cells_bind_without_a_membership_probe();
    ambiguous_or_interrupted_binding_keeps_its_outcome();
    hard_time_predicates_keep_axis_boundaries_and_unknowns();

    let key = Var(3);
    let scan = |id, kind| {
        let source = ReadSource::new(
            "measurements",
            RelationOccurrence(id),
            RowShape::new(vec![Field::optional(key, kind)]).unwrap(),
            vec![],
        )
        .unwrap();
        RowPlan::new(scope(), RowOperator::Scan(source), vec![]).unwrap()
    };
    let readings = || {
        [3, 8, 5]
            .into_iter()
            .map(|id| scan(id, ScalarType::Integer))
            .collect()
    };
    let list = || SetIntent::new(readings(), vec![], vec![key], SetProjection::List).unwrap();
    let raw_union = list().into_plan(vec![]).unwrap();
    assert!(matches!(
        RequiredIntent::new(RequiredProjection::Set, vec![raw_union]),
        Err(IntentError::UndeclaredUnion)
    ));
    let exact = list().into_required(vec![]).unwrap();
    let [branch] = exact.answer_requirements().branches() else {
        panic!("expected one reduced root");
    };
    assert_eq!(
        branch.derivation(),
        &DerivationRequirement::Any(
            [3, 8, 5]
                .into_iter()
                .map(|id| DerivationRequirement::Occurrence(RelationOccurrence(id)))
                .collect()
        )
    );
    assert_eq!(branch.values()[0].nulls(), AnswerNulls::Equal);
    assert_eq!(branch.reduction().distinct()[0].var(), key);
    assert_eq!(branch.witnesses(), WitnessMultiplicity::All);

    let point = |kind| super::project(scope(), scan(3, kind), vec![key]).unwrap();
    let checked = |roles, output, plan| {
        let mut declaration = AnswerDeclaration::rows([output], WitnessMultiplicity::Canonical);
        declaration.roles = roles;
        RequiredIntent::checked(
            RequiredProjection::Claims,
            AnswerCardinality::Single,
            vec![(plan, declaration)],
        )
    };
    assert!(matches!(
        checked(vec![], Var(30), point(ScalarType::Integer)),
        Err(IntentError::Value(_))
    ));
    assert!(matches!(
        checked(
            vec![(RelationOccurrence(4), super::AnswerRole::Entry, key)],
            key,
            point(ScalarType::Integer)
        ),
        Err(IntentError::Rows(
            crate::query::RowPlanError::UnboundOccurrence(RelationOccurrence(4))
        ))
    ));
    assert!(matches!(
        RequiredIntent::new(
            RequiredProjection::Claims,
            vec![point(ScalarType::Integer), point(ScalarType::Text)]
        ),
        Err(IntentError::AlternativeContract)
    ));
    let limited = RowPlan::new(
        scope(),
        RowOperator::TopK {
            keys: Box::new([super::order(key)]),
            limit: std::num::NonZeroUsize::MIN,
            scope: crate::query::TopKScope::Display,
        },
        vec![scan(3, ScalarType::Integer)],
    )
    .unwrap();
    let limited = super::project(scope(), limited, vec![key]).unwrap();
    assert!(matches!(
        checked(vec![], key, limited),
        Err(IntentError::AlternativeContract)
    ));

    let projection = EventDistinctProjection::Value {
        schema_type: Some(THING),
    };
    let operand = EventOperand::default;
    let cases = [
        (
            EventOperation::List(operand()),
            AnswerCardinality::Set,
            AnswerType::EventKey(projection),
        ),
        (
            EventOperation::TimeWindow {
                operand: operand(),
                interval: brain_core::nodes::EventInterval::new(1, 2).unwrap(),
            },
            AnswerCardinality::Set,
            AnswerType::EventKey(projection),
        ),
        (
            EventOperation::Intersect(vec![operand(), operand()]),
            AnswerCardinality::Set,
            AnswerType::EventKey(projection),
        ),
        (
            EventOperation::CountDistinct(operand()),
            AnswerCardinality::Aggregate,
            AnswerType::Scalar(ScalarType::Unsigned),
        ),
    ];
    for (operation, cardinality, kind) in cases {
        let event = EventOperator::new(operation, projection)
            .unwrap()
            .bind_required(scope())
            .unwrap();
        let requirements = event.answer_requirements();
        assert_eq!(requirements.cardinality(), cardinality);
        assert_eq!(requirements.branches()[0].values()[0].kind(), kind);
    }
}

#[test]
fn evidence_need_follows_the_facts_the_intent_combines_not_the_answer_values_cardinality() {
    use crate::plan::recall::{bind_cell_intent, EvidenceNeed};
    // A patient's attending physician, a service's owner, a firm's counsel:
    // one attribute of one bound entity.
    for (holder, other, predicate) in [
        (entity(1), entity(2), "clinic:attended_by"),
        (entity(3), entity(4), "ops:owned_by"),
        (entity(5), entity(6), "legal:counsel"),
    ] {
        let lookup = bind_cell_intent(
            scope(),
            &ClaimCell::new(holder.to_bytes(), predicate).unwrap(),
        )
        .unwrap();
        assert_eq!(
            EvidenceNeed::of(Some(&lookup), &[holder], false),
            EvidenceNeed::Lookup
        );
        // The cue binds a second entity the lookup does not: the time
        // between two events, a comparison of two entities.
        assert_eq!(
            EvidenceNeed::of(Some(&lookup), &[holder, other], false),
            EvidenceNeed::Combined
        );
        // A state as of a time or over a period.
        assert_eq!(
            EvidenceNeed::of(Some(&lookup), &[holder], true),
            EvidenceNeed::Combined
        );
        // No intent: the operands still say whether facts combine.
        assert_eq!(
            EvidenceNeed::of(None, &[holder, other], false),
            EvidenceNeed::Combined
        );
        assert_eq!(
            EvidenceNeed::of(None, &[holder], true),
            EvidenceNeed::Combined
        );
        assert_eq!(EvidenceNeed::of(None, &[holder], false), EvidenceNeed::Open);
        assert_eq!(EvidenceNeed::of(None, &[], false), EvidenceNeed::Open);
    }
}

/// One "who/what does X <relation>" cue per domain whose subject span names
/// a stored entity, the relation's subject end declared for it.
const OPEN_SUBJECT_DOMAINS: [(&str, &str, &str); 4] = [
    ("medical", "neria", "prescribed"),
    ("software", "billing", "deploys"),
    ("travel", "jivara", "visited"),
    ("spanish", "söl", "clasifica"),
];

/// A space where `name` names each of `named`, `open` of them Open, and
/// `relation` is one sense whose subject end each named entity may hold.
fn standing_space(
    name: &'static str,
    relation: &'static str,
    named: &[EntityId],
    open: &[EntityId],
) -> Space {
    let sense = PredicateId::from(1);
    Space {
        names: named.iter().map(|entity| (name, *entity, PERSON)).collect(),
        relations: vec![(relation, sense)],
        declarations: named
            .iter()
            .map(|entity| (sense, *entity, LinkEnd::Subject))
            .collect(),
        open: open.to_vec(),
        ..Space::default()
    }
}

/// What binding `cue` over `inventory` decides: the grounded intent, the
/// required outcome, the first subject operand, and the evidence the
/// ranked work needs.
fn standing_binding(
    inventory: &Space,
    cue: &str,
) -> (
    crate::plan::recall::SlotIntent,
    bool,
    crate::plan::recall::SubjectOperand,
    crate::plan::recall::EvidenceNeed,
) {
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
    let input = RecallSlotInput::new(
        scope(),
        inventory,
        cue,
        brain_metadata::ReadInstant::at_unix_nanos(1),
    );
    let intent = input.resolve_intent(&bound, deadline);
    let required = matches!(
        input.bind_required(&bound, 10, deadline).unwrap().outcome(),
        super::BindingOutcome::Bound(_)
    );
    let slots = input.resolve(&bound).unwrap();
    let operand = slots.subjects()[0].clone();
    let work = RankedRecallPlan::new(
        StatementKindBudgets::new(0),
        ReverseReserve::None,
        SlotBindingPlan::NoCue,
    )
    .bind(slots)
    .bind_checked_rows(
        &bound,
        None,
        None,
        true,
        10,
        deadline,
        CheckedProjection::Value,
    )
    .unwrap();
    (intent, required, operand, work.evidence_need())
}

#[test]
fn a_subject_naming_a_confirmed_entity_grounds_a_single_claim_lookup() {
    use crate::plan::recall::{EvidenceNeed, SlotIntent, SlotResolution};
    let confirmed = entity(1);
    for (domain, name, relation) in OPEN_SUBJECT_DOMAINS {
        let inventory = standing_space(name, relation, &[confirmed], &[]);
        let (intent, required, operand, need) =
            standing_binding(&inventory, &format!("{name} {relation}"));
        let SlotIntent::Grounded(cell) = intent else {
            panic!("{domain}: a confirmed subject grounds its cell, got {intent:?}");
        };
        assert_eq!(cell.endpoints().subject(), Some(confirmed), "{domain}");
        assert!(required, "{domain}");
        assert_eq!(
            operand.entity(),
            &SlotResolution::Resolved(confirmed),
            "{domain}"
        );
        assert!(operand.unresolved().is_empty(), "{domain}");
        assert_eq!(need, EvidenceNeed::Lookup, "{domain}");
    }
}

#[test]
fn a_subject_naming_an_open_entity_alone_holding_the_name_grounds_like_a_confirmed_one() {
    use crate::plan::recall::{EvidenceNeed, SlotIntent, SlotResolution};
    let open = entity(2);
    for (domain, name, relation) in OPEN_SUBJECT_DOMAINS {
        let inventory = standing_space(name, relation, &[open], &[open]);
        let (intent, required, operand, need) =
            standing_binding(&inventory, &format!("{name} {relation}"));
        let SlotIntent::Grounded(cell) = intent else {
            panic!("{domain}: the one holder of the name grounds its cell, got {intent:?}");
        };
        assert_eq!(cell.endpoints().subject(), Some(open), "{domain}");
        assert!(required, "{domain}");
        assert_eq!(
            operand.entity(),
            &SlotResolution::Resolved(open),
            "{domain}"
        );
        assert!(operand.unresolved().is_empty(), "{domain}");
        assert_eq!(need, EvidenceNeed::Lookup, "{domain}");
    }
}

#[test]
fn a_subject_naming_open_entities_sharing_the_name_decides_no_shape_and_stays_evidence() {
    use crate::plan::recall::{EvidenceNeed, SlotIntent, SlotResolution};
    let (first, second) = (entity(2), entity(3));
    for (domain, name, relation) in OPEN_SUBJECT_DOMAINS {
        let inventory = standing_space(name, relation, &[first, second], &[first, second]);
        let (intent, required, operand, need) =
            standing_binding(&inventory, &format!("{name} {relation}"));
        assert_eq!(
            intent,
            SlotIntent::Discovery,
            "{domain}: no cell is grounded"
        );
        assert!(
            !required,
            "{domain}: no required read can answer singular or empty"
        );
        assert_eq!(operand.entity(), &SlotResolution::Unknown, "{domain}");
        assert_eq!(
            operand.unresolved(),
            [first, second],
            "{domain}: the unresolved entities stay found"
        );
        assert!(operand.only_unresolved(), "{domain}");
        assert_ne!(
            need,
            EvidenceNeed::Lookup,
            "{domain}: evidence decides the shape"
        );
    }
}

#[test]
fn a_subject_naming_confirmed_and_open_entities_is_decided_by_the_confirmed_one() {
    use crate::plan::recall::{EvidenceNeed, SlotIntent, SlotResolution};
    let confirmed = entity(1);
    let open = entity(2);
    for (domain, name, relation) in OPEN_SUBJECT_DOMAINS {
        let inventory = standing_space(name, relation, &[open, confirmed], &[open]);
        let (intent, required, operand, need) =
            standing_binding(&inventory, &format!("{name} {relation}"));
        let SlotIntent::Grounded(cell) = intent else {
            panic!("{domain}: the confirmed entity grounds the cell, got {intent:?}");
        };
        assert_eq!(cell.endpoints().subject(), Some(confirmed), "{domain}");
        assert!(required, "{domain}");
        assert_eq!(
            operand.entity(),
            &SlotResolution::Resolved(confirmed),
            "{domain}"
        );
        assert_eq!(operand.unresolved(), [open], "{domain}");
        assert_eq!(need, EvidenceNeed::Lookup, "{domain}");
    }
}

#[test]
fn a_cue_also_naming_an_unresolved_entity_grounds_no_cell_from_its_confirmed_one() {
    use crate::plan::recall::SlotIntent;
    // "Did Neria see the locum?": Neria is confirmed, "the locum" names two
    // Open entities; a cell read for Neria alone would answer another
    // question.
    let confirmed = entity(1);
    let (first, second) = (entity(2), entity(3));
    for (domain, name, other, relation) in [
        ("medical", "neria", "locum", "saw"),
        ("software", "billing", "runner", "calls"),
        ("travel", "jivara", "guide", "met"),
    ] {
        let sense = PredicateId::from(1);
        let inventory = Space {
            names: vec![
                (name, confirmed, PERSON),
                (other, first, PERSON),
                (other, second, PERSON),
            ],
            relations: vec![(relation, sense)],
            declarations: vec![
                (sense, confirmed, LinkEnd::Subject),
                (sense, first, LinkEnd::Object),
                (sense, second, LinkEnd::Object),
            ],
            open: vec![first, second],
            ..Space::default()
        };
        let (intent, required, _, _) =
            standing_binding(&inventory, &format!("{name} {relation} {other}"));
        assert_eq!(intent, SlotIntent::Discovery, "{domain}");
        assert!(!required, "{domain}");
        let sole = Space {
            names: vec![(name, confirmed, PERSON), (other, first, PERSON)],
            declarations: vec![
                (sense, confirmed, LinkEnd::Subject),
                (sense, first, LinkEnd::Object),
            ],
            open: vec![first],
            ..inventory
        };
        let (intent, _, _, _) = standing_binding(&sole, &format!("{name} {relation} {other}"));
        assert!(
            matches!(intent, SlotIntent::Grounded(_)),
            "{domain}: with the one Open holder of its name the cell is grounded, got {intent:?}"
        );
    }
}
