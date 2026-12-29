//! A relation span joins a cue exactly when a stored claim under one of its
//! senses holds an end the cue states — a bound entity, or a literal whose
//! every word the cue writes outside its subjects and the span — with or
//! without a bound operand, and the stated read runs at most once per sense.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use brain_core::{EntityId, PredicateId, SpaceId};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use proptest::prelude::*;
use uuid::Uuid;

use super::{
    AnswerTypeCandidate, CueStatement, InventoryBudget, InventoryLookupError, InventoryMatch,
    LinkEnd, ReadInstant, RecallSlotInput, RelationLink, SlotInventory,
};
use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};

const NAMES: [&str; 3] = ["ana", "ben", "cyd"];
const LABELS: [&str; 3] = ["bumped", "entered", "shipped"];
const WORDS: [&str; 4] = ["deadline", "ledger", "migration", "premises"];

#[derive(Clone, Debug)]
enum Object {
    Entity(usize),
    Literal(Vec<usize>),
}

/// A stored claim: subject entity, sense, object, and whether it is live
/// (current, affirmed and actual), the claims an operand join walks.
#[derive(Clone, Debug)]
struct Claim {
    subject: usize,
    sense: usize,
    object: Object,
    live: bool,
}

fn entity(n: usize) -> EntityId {
    EntityId::from_bytes([n as u8 + 1; 16])
}

fn sense(n: usize) -> PredicateId {
    PredicateId::from(n as u32 + 1)
}

struct Space {
    claims: Vec<Claim>,
    stated_reads: RefCell<Vec<PredicateId>>,
}

impl SlotInventory for Space {
    fn standing(
        &self,
        _entity: EntityId,
        _budget: &mut InventoryBudget,
    ) -> Result<brain_metadata::EntityStanding, InventoryLookupError> {
        Ok(brain_metadata::EntityStanding::Confirmed)
    }

    fn subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        budget.probe()?;
        Ok(NAMES
            .iter()
            .position(|name| *name == span)
            .map_or(InventoryMatch::Unknown, |n| {
                InventoryMatch::Unique(entity(n))
            }))
    }

    fn relations(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        budget.probe()?;
        Ok(LABELS
            .iter()
            .position(|label| *label == span)
            .map_or(InventoryMatch::Unknown, |n| {
                InventoryMatch::Unique(sense(n))
            }))
    }

    fn relation_links(
        &self,
        senses: &[PredicateId],
        operand: EntityId,
        _at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        budget.probe()?;
        let mut links = Vec::new();
        for claim in self.claims.iter().filter(|claim| claim.live) {
            if !senses.contains(&sense(claim.sense)) {
                continue;
            }
            if entity(claim.subject) == operand {
                links.push(RelationLink::new(
                    sense(claim.sense),
                    LinkEnd::Subject,
                    Vec::new(),
                ));
            }
            if matches!(claim.object, Object::Entity(n) if entity(n) == operand) {
                links.push(RelationLink::new(
                    sense(claim.sense),
                    LinkEnd::Object,
                    Vec::new(),
                ));
            }
        }
        Ok(links)
    }

    fn stated_links(
        &self,
        senses: &[PredicateId],
        cue: CueStatement<'_>,
        _at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        let mut links = Vec::new();
        for wanted in senses {
            budget.probe()?;
            self.stated_reads.borrow_mut().push(*wanted);
            for claim in &self.claims {
                if sense(claim.sense) != *wanted {
                    continue;
                }
                let end = if cue.holds(entity(claim.subject)) {
                    Some(LinkEnd::Subject)
                } else {
                    match &claim.object {
                        Object::Entity(n) => cue.holds(entity(*n)).then_some(LinkEnd::Object),
                        Object::Literal(words) => words
                            .iter()
                            .all(|word| cue.writes(WORDS[*word]))
                            .then_some(LinkEnd::Object),
                    }
                };
                if let Some(end) = end {
                    links.push(RelationLink::new(*wanted, end, Vec::new()));
                }
            }
        }
        Ok(links)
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

fn claim() -> impl Strategy<Value = Claim> {
    let object = prop_oneof![
        (0..NAMES.len()).prop_map(Object::Entity),
        proptest::collection::vec(0..WORDS.len(), 1..3).prop_map(Object::Literal),
    ];
    (0..NAMES.len(), 0..LABELS.len(), object, any::<bool>()).prop_map(
        |(subject, sense, object, live)| Claim {
            subject,
            sense,
            object,
            live,
        },
    )
}

/// One cue word: a name, the relation's label, or another word.
#[derive(Clone, Debug)]
enum CueWord {
    Name(usize),
    Word(usize),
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

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn a_relation_span_joins_exactly_when_a_stored_claim_holds_an_end_the_cue_states(
        claims in proptest::collection::vec(claim(), 0..10),
        label in 0..LABELS.len(),
        before in proptest::collection::vec(
            prop_oneof![(0..NAMES.len()).prop_map(CueWord::Name), (0..WORDS.len()).prop_map(CueWord::Word)],
            0..3,
        ),
        after in proptest::collection::vec(
            prop_oneof![(0..NAMES.len()).prop_map(CueWord::Name), (0..WORDS.len()).prop_map(CueWord::Word)],
            0..3,
        ),
    ) {
        let word = |cue_word: &CueWord| match cue_word {
            CueWord::Name(n) => NAMES[*n],
            CueWord::Word(n) => WORDS[*n],
        };
        let cue: Vec<&str> = before
            .iter()
            .map(word)
            .chain([LABELS[label]])
            .chain(after.iter().map(word))
            .collect();
        let cue = format!("who {}?", cue.join(" "));
        let operands: BTreeSet<usize> = before
            .iter()
            .chain(&after)
            .filter_map(|cue_word| match cue_word {
                CueWord::Name(n) => Some(*n),
                CueWord::Word(_) => None,
            })
            .collect();
        let mut written: BTreeSet<&str> = before
            .iter()
            .chain(&after)
            .filter_map(|cue_word| match cue_word {
                CueWord::Word(n) => Some(WORDS[*n]),
                CueWord::Name(_) => None,
            })
            .collect();
        written.insert("who");
        let joins = claims.iter().any(|claim| {
            claim.sense == label
                && (operands.contains(&claim.subject)
                    || match &claim.object {
                        Object::Entity(n) => operands.contains(n),
                        Object::Literal(words) => words.iter().all(|w| written.contains(WORDS[*w])),
                    })
        });
        let live_join = claims.iter().any(|claim| {
            claim.live
                && claim.sense == label
                && (operands.contains(&claim.subject)
                    || matches!(claim.object, Object::Entity(n) if operands.contains(&n)))
        });
        let space = Space { claims, stated_reads: RefCell::new(Vec::new()) };
        let bound = BoundQuery::new(
            scope(),
            Some(&cue),
            None,
            RowPredicateSummary::Unfiltered,
            10,
            Instant::now() + Duration::from_secs(60),
        )
        .expect("valid bound query");
        let slots = RecallSlotInput::new(scope(), &space, &cue, ReadInstant::at_unix_nanos(1))
            .resolve(&bound)
            .expect("binding reads no storage");

        let bound_senses: Vec<PredicateId> = slots
            .relation()
            .map(|relation| relation.senses().to_vec())
            .unwrap_or_default();
        prop_assert_eq!(bound_senses.clone(), if joins { vec![sense(label)] } else { Vec::new() }, "{}", cue);
        let reads = space.stated_reads.borrow();
        prop_assert!(reads.len() <= 1, "one stated read per sense: {:?}", reads);
        prop_assert_eq!(reads.is_empty(), live_join, "the stated read runs only when no live claim joins an operand");
    }
}
