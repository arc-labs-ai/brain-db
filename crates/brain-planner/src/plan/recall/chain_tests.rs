use std::time::{Duration, Instant};

use brain_core::{EntityId, EntityTypeId, PredicateId, SpaceId};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::StepEnds;
use crate::plan::recall::{
    AnswerTypeCandidate, LinkEnd, RecallSlotInput, RecallSlots, RelationLink, SlotInventory,
    StoredEntityClass, StoredValue,
};
use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};
use brain_metadata::tables::entity_mention::CueStatement;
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
            .map(|(_, sense)| {
                RelationLink::new(sense, LinkEnd::Object, vec![self.class(entity(2))])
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
    anchor_end: StepEnds,
}

const DOMAINS: [Domain; 4] = [
    Domain {
        name: "medical",
        cue: "Which drug was prescribed by the doctor who saw Maria?",
        anchor: "maria",
        first: "saw",
        pending: "prescribed",
        anchor_end: StepEnds::Subject,
    },
    Domain {
        name: "code",
        cue: "Which region does the database billing-api depends on run in?",
        anchor: "billing-api",
        first: "depends on",
        pending: "run in",
        anchor_end: StepEnds::Subject,
    },
    Domain {
        name: "conversation",
        cue: "Where does the person who adopted Rufo work?",
        anchor: "rufo",
        first: "adopted",
        pending: "work",
        anchor_end: StepEnds::Object,
    },
    Domain {
        name: "japanese",
        cue: "ルフォを引き取った人が勤める病院は",
        anchor: "ルフォ",
        first: "引き取った",
        pending: "勤める",
        anchor_end: StepEnds::Object,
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
        (StepEnds::Object, false) => (bridge, first, Far::Entity(anchor)),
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

fn bind(inventory: &dyn SlotInventory, cue: &str) -> RecallSlots {
    let bound = BoundQuery::new(
        scope(),
        Some(cue),
        None,
        RowPredicateSummary::Unfiltered,
        10,
        Instant::now() + Duration::from_secs(60),
    )
    .expect("valid bound query");
    RecallSlotInput::new(
        scope(),
        inventory,
        cue,
        brain_metadata::ReadInstant::at_unix_nanos(1),
    )
    .resolve(&bound)
    .expect("binding reads no storage")
}

#[test]
fn a_chain_is_planned_only_when_a_step_joins_the_anchor() {
    for domain in &DOMAINS {
        let name = domain.name;
        let slots = bind(&space(domain, false, false), domain.cue);
        assert!(slots.has_unbound_chain_step(), "{name}");
        let chain = slots
            .chain()
            .unwrap_or_else(|| panic!("{name}: a joined step and a pending one make a chain"));
        let anchors: Vec<EntityId> = chain.anchors().iter().map(|a| a.entity()).collect();
        assert_eq!(
            anchors,
            vec![entity(1)],
            "{name}: the bound subject anchors"
        );
        assert!(!chain.anchors()[0].is_ambiguous(), "{name}");
        let first: Vec<(&[PredicateId], StepEnds)> = chain
            .steps(0)
            .map(|(_, senses, ends)| (senses, ends))
            .collect();
        assert_eq!(
            first,
            vec![(&[PredicateId::from(10)][..], domain.anchor_end)],
            "{name}: the first step is the joined relation, read from the anchor's end"
        );
        let pending: Vec<(&[PredicateId], StepEnds)> = chain
            .steps(chain.steps(0).next().unwrap().0)
            .map(|(_, senses, ends)| (senses, ends))
            .collect();
        assert_eq!(
            pending,
            vec![(&[PredicateId::from(11)][..], StepEnds::Either)],
            "{name}: the unjoined relation is pending, either end"
        );
        assert_eq!(chain.depth(), 2, "{name}");
        assert_eq!(chain.answer(), &super::ChainAnswer::Any, "{name}");
        let relation = slots.relation().expect("the joined relation binds");
        assert_eq!(relation.senses(), &[PredicateId::from(10)], "{name}");
        assert_eq!(relation.spans()[0].ends(), domain.anchor_end, "{name}");

        let literal = bind(&space(domain, true, false), domain.cue);
        assert!(
            literal.chain().is_none(),
            "{name}: a step ending in a literal ends the chain"
        );
        assert_eq!(
            literal
                .relation()
                .map(|relation| relation.senses().to_vec()),
            Some(vec![PredicateId::from(10)]),
            "{name}: without a chain the relation binds as before"
        );

        let unanchored = space(domain, false, false);
        let cue = domain.cue.replace(domain.anchor, "someone");
        let cue = cue.replace(&capitalized(domain.anchor), "someone");
        let slots = bind(&unanchored, &cue);
        assert!(
            slots.chain().is_none(),
            "{name}: with no bound subject nothing joins and no chain is planned"
        );
    }
}

#[test]
fn a_chain_keeps_its_steps_when_each_also_joins_the_anchor() {
    for domain in &DOMAINS {
        let both = bind(&space(domain, false, true), domain.cue);
        assert!(!both.has_unbound_chain_step(), "{}", domain.name);
        let chain = both.chain().expect("both joined spans can form a chain");
        assert_eq!(chain.depth(), 2);
        assert_eq!(chain.steps(0).count(), chain.depth());
        for (bit, start, _) in chain.steps(0) {
            let (next_bit, next, _) = chain.steps(bit).next().expect("a continuation");
            assert_ne!(start, next);
            assert!(chain.steps(bit | next_bit).next().is_none());
        }
    }
}

#[test]
fn a_direct_match_keeps_other_senses_of_its_span_available_for_later_hops() {
    let domain = &DOMAINS[0];
    let mut graph = space(domain, false, false);
    let homograph = PredicateId::from(12);
    let third = PredicateId::from(13);
    graph
        .relations
        .extend([(domain.pending, homograph), ("dispenses", third)]);
    graph
        .claims
        .push((entity(1), homograph, Far::Entity(entity(3))));
    let cue = format!("{} dispenses", domain.cue.trim_end_matches('?'));
    let slots = bind(&graph, &cue);
    let chain = slots.chain().expect("the cue has a three-relation chain");
    assert_eq!(chain.depth(), 3);
    let (first_bit, _, _) = chain
        .steps(0)
        .find(|(_, senses, _)| senses == &[PredicateId::from(10)])
        .expect("the original hop still starts the chain");
    assert!(chain.steps(0).any(|(_, senses, _)| senses == [homograph]));
    let later: Vec<_> = chain
        .steps(first_bit)
        .map(|(_, senses, _)| senses)
        .collect();
    assert_eq!(
        later,
        [&[PredicateId::from(11), homograph][..], &[third][..]]
    );
}

#[test]
fn a_relation_joined_by_a_stated_literal_can_still_continue_a_chain() {
    let domain = &DOMAINS[0];
    let mut graph = space(domain, false, false);
    let sense = PredicateId::from(11);
    graph.stated_literal = Some(("apixaban", sense));
    let cue = format!("{} apixaban", domain.cue.trim_end_matches('?'));
    let slots = bind(&graph, &cue);
    assert!(slots.relation().unwrap().contains(sense));
    assert!(!slots.has_unbound_chain_step());
    let chain = slots
        .chain()
        .expect("a stated literal does not replace the continuation");
    let (first, _, _) = chain.steps(0).next().unwrap();
    assert!(chain.steps(first).any(|(_, senses, _)| senses == [sense]));
}

#[test]
fn a_single_relation_cue_plans_no_chain() {
    for domain in &DOMAINS {
        let cue = domain.cue.replace(domain.pending, "");
        let slots = bind(&space(domain, false, false), &cue);
        assert!(
            slots.relation().is_some(),
            "{}: the joined relation still binds",
            domain.name
        );
        assert!(
            slots.chain().is_none(),
            "{}: one relation is the structured lanes' read, never a walk",
            domain.name
        );
    }
}

fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars).collect()
    })
}
