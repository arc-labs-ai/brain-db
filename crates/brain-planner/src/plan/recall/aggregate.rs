//! The aggregate operator: facets planned beside a ranked recall.
//!
//! An aggregate is planned from the bound slots alone, whatever words the cue
//! asks with. It exists when the cue binds at least one **holder** (a subject
//! operand resolved to one entity, a possessor included) and at least one
//! **key**:
//!
//! - the relation slot, as the group of senses its spans bound (a coined stem
//!   bound to several predicates reads them all), or
//! - the answer-type slot, when it bound an entity class.
//!
//! A relation key is read for a holder only when the holder is the relation's
//! subject or its role is unknown; a holder the cue places as the relation's
//! object is read under class keys alone. Every bound is fixed here: at most
//! [`MAX_AGGREGATE_HOLDERS`] holders and [`MAX_AGGREGATE_KEYS`] keys, so at
//! most six facet reads. A cue that binds more holders, or more classes than
//! keys remain, plans no aggregate or no class key rather than picking among
//! them; a cue that binds neither a holder nor a key plans none, and its
//! recall is the ranked page alone. Whether the answer is a set is the
//! data's to say: the executor returns a facet only when the holder has
//! several members under its key, with their total as the count.

use brain_core::{EntityId, EntityTypeId};
use brain_metadata::facet::RelationSenses;

use super::{AnswerTypeCandidate, RecallSlots, RelationSlot, SlotResolution, TraversalDirection};
use crate::query::RowPredicateSummary;

/// Most holders one aggregate reads.
pub const MAX_AGGREGATE_HOLDERS: usize = 2;
/// Most keys one aggregate reads.
pub const MAX_AGGREGATE_KEYS: usize = 3;

/// What an aggregate groups a holder's claims by.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AggregateKey {
    /// The senses the cue's relation slot bound.
    Relation(RelationSenses),
    /// An entity class the cue's answer-type slot bound.
    Class(EntityTypeId),
}

/// One facet read: one holder under one key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FacetRead {
    holder: EntityId,
    key: AggregateKey,
}

impl FacetRead {
    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.holder
    }

    #[must_use]
    pub const fn key(&self) -> &AggregateKey {
        &self.key
    }
}

/// The facet reads a recall plans beside its ranked page, holder by holder in
/// cue order, each holder's keys relation first.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AggregateOperator {
    reads: Vec<FacetRead>,
}

impl AggregateOperator {
    /// The aggregate the bound `slots` plan, or `None` when they bind no
    /// holder, no key, more than [`MAX_AGGREGATE_HOLDERS`] holders, or a
    /// contradictory filter.
    #[must_use]
    pub fn plan(slots: &RecallSlots) -> Option<Self> {
        if slots.filter() == RowPredicateSummary::Contradictory {
            return None;
        }
        let mut holders: Vec<(EntityId, Option<TraversalDirection>)> = Vec::new();
        for operand in slots.subjects() {
            let Some(entity) = operand.entity().resolved().copied() else {
                continue;
            };
            match holders.iter_mut().find(|(held, _)| *held == entity) {
                // One entity named twice is one holder; it is the relation's
                // subject when any of its spans places it there.
                Some((_, direction)) => {
                    if operand.direction() != Some(TraversalDirection::Incoming) {
                        *direction = operand.direction();
                    }
                }
                None => holders.push((entity, operand.direction())),
            }
        }
        if holders.is_empty() || holders.len() > MAX_AGGREGATE_HOLDERS {
            return None;
        }

        let relation = relation_senses(slots.relation());
        let room = MAX_AGGREGATE_KEYS - usize::from(relation.is_some());
        let classes = entity_classes(slots.answer_type(), room);

        let mut reads = Vec::new();
        for (holder, direction) in holders {
            if let Some(senses) = &relation {
                if direction != Some(TraversalDirection::Incoming) {
                    reads.push(FacetRead {
                        holder,
                        key: AggregateKey::Relation(senses.clone()),
                    });
                }
            }
            reads.extend(classes.iter().map(|class| FacetRead {
                holder,
                key: AggregateKey::Class(*class),
            }));
        }
        (!reads.is_empty()).then_some(Self { reads })
    }

    /// The reads in plan order: at most
    /// [`MAX_AGGREGATE_HOLDERS`] × [`MAX_AGGREGATE_KEYS`].
    #[must_use]
    pub fn reads(&self) -> &[FacetRead] {
        &self.reads
    }
}

/// The relation slot's senses, or `None` when it bound none or more than one
/// relation facet groups.
fn relation_senses(relation: Option<&RelationSlot>) -> Option<RelationSenses> {
    RelationSenses::new(relation?.senses()).ok()
}

/// The entity classes the answer-type slot bound, or none when they exceed
/// `room`. A hierarchy relation is not a class.
fn entity_classes(
    answer_type: &SlotResolution<AnswerTypeCandidate>,
    room: usize,
) -> Vec<EntityTypeId> {
    let candidates: &[AnswerTypeCandidate] = match answer_type {
        SlotResolution::Unknown => &[],
        SlotResolution::Resolved(candidate) => std::slice::from_ref(candidate),
        SlotResolution::Ambiguous(candidates) => candidates,
    };
    let mut classes: Vec<EntityTypeId> = Vec::new();
    for candidate in candidates {
        if let AnswerTypeCandidate::EntityType(class) = candidate {
            if !classes.contains(class) {
                classes.push(*class);
            }
        }
    }
    if classes.len() > room {
        classes.clear();
    }
    classes
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use brain_core::{EntityId, EntityTypeId, PredicateId, SpaceId};
    use brain_metadata::facet::RelationSenses;
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use uuid::Uuid;

    use super::{AggregateKey, AggregateOperator, FacetRead};
    use crate::plan::recall::{
        AnswerTypeCandidate, RankedRecallWork, RecallSlotInput, RecallSlots, SlotInventory,
        StatementKindBudgets,
    };
    use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};
    use brain_metadata::tables::entity_mention::{
        InventoryBudget, InventoryLookupError, InventoryMatch,
    };

    const NATE: EntityId = EntityId::from_bytes([2; 16]);
    const JOANNA: EntityId = EntityId::from_bytes([3; 16]);
    const CAROLINE: EntityId = EntityId::from_bytes([4; 16]);
    const WIN: u32 = 11;
    const WIN_AT: u32 = 12;
    const PLAY: u32 = 13;
    const TOURNAMENT: u32 = 40;
    const GAME: u32 = 41;
    const HOBBY_TREE: u32 = 42;

    /// Three people, a coined relation stem bound to two senses, one bound to
    /// one, and class and hierarchy labels spelled in the singular. Caroline
    /// is the object of every stored claim; the others are subjects.
    struct Inventory;

    impl SlotInventory for Inventory {
        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "nate" => InventoryMatch::Unique(NATE),
                "joanna" => InventoryMatch::Unique(JOANNA),
                "caroline" => InventoryMatch::Unique(CAROLINE),
                _ => InventoryMatch::Unknown,
            })
        }

        fn relations(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "won" => InventoryMatch::Ambiguous(vec![
                    PredicateId::from(WIN),
                    PredicateId::from(WIN_AT),
                ]),
                "play" => InventoryMatch::Unique(PredicateId::from(PLAY)),
                _ => InventoryMatch::Unknown,
            })
        }

        fn relation_links(
            &self,
            senses: &[PredicateId],
            entity: EntityId,
            _at: brain_metadata::ReadInstant,
            budget: &mut InventoryBudget,
        ) -> Result<Vec<crate::plan::recall::RelationLink>, InventoryLookupError> {
            budget.probe()?;
            let end = if entity == CAROLINE {
                crate::plan::recall::LinkEnd::Object
            } else {
                crate::plan::recall::LinkEnd::Subject
            };
            Ok(senses
                .iter()
                .map(|sense| crate::plan::recall::RelationLink::new(*sense, end, Vec::new()))
                .collect())
        }

        fn answer_types(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "tournament" => InventoryMatch::Unique(AnswerTypeCandidate::EntityType(
                    EntityTypeId::from(TOURNAMENT),
                )),
                "game" => InventoryMatch::Unique(AnswerTypeCandidate::EntityType(
                    EntityTypeId::from(GAME),
                )),
                "hobby" => InventoryMatch::Unique(AnswerTypeCandidate::Hierarchy(
                    brain_core::RelationTypeId::from(HOBBY_TREE),
                )),
                _ => InventoryMatch::Unknown,
            })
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

    fn bind(cue: &str) -> RecallSlots {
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
            &Inventory,
            cue,
            brain_metadata::ReadInstant::at_unix_nanos(1),
        )
        .resolve(&bound)
        .expect("binding reads no storage")
    }

    fn plan(cue: &str) -> Option<AggregateOperator> {
        AggregateOperator::plan(&bind(cue))
    }

    fn won() -> AggregateKey {
        AggregateKey::Relation(
            RelationSenses::new(&[PredicateId::from(WIN), PredicateId::from(WIN_AT)])
                .expect("two senses"),
        )
    }

    fn class(id: u32) -> AggregateKey {
        AggregateKey::Class(EntityTypeId::from(id))
    }

    fn reads(aggregate: &AggregateOperator) -> Vec<(EntityId, AggregateKey)> {
        aggregate
            .reads()
            .iter()
            .map(|read: &FacetRead| (read.holder(), read.key().clone()))
            .collect()
    }

    #[test]
    fn a_bound_holder_and_a_plural_class_plan_the_holders_relation_and_class_facets() {
        let aggregate = plan("Which tournaments has Nate won?").expect("holder and keys bound");
        assert_eq!(
            reads(&aggregate),
            [(NATE, won()), (NATE, class(TOURNAMENT))],
            "the stem's two senses are one key, and the plural binds the singular class"
        );
    }

    #[test]
    fn the_same_binding_plans_the_same_facets_whatever_words_ask_for_it() {
        // No question word is read: a count, a list and a bare statement that
        // bind the same holder and keys plan the same reads.
        let expected = plan("How many tournaments has Nate won?").expect("bound");
        for cue in [
            "List the tournaments Nate won",
            "Nate won tournaments",
            "tournaments Nate won",
        ] {
            assert_eq!(plan(cue).as_ref(), Some(&expected), "{cue}");
        }
    }

    #[test]
    fn a_possessor_is_a_holder_of_the_class_its_cue_names() {
        let aggregate = plan("What are Joanna's games?").expect("possessor and class bound");
        assert_eq!(reads(&aggregate), [(JOANNA, class(GAME))]);
    }

    #[test]
    fn two_holders_each_read_every_key() {
        let aggregate = plan("Which games do Nate and Joanna play?").expect("two holders bound");
        let play = AggregateKey::Relation(
            RelationSenses::new(&[PredicateId::from(PLAY)]).expect("one sense"),
        );
        assert_eq!(
            reads(&aggregate),
            [
                (NATE, play.clone()),
                (NATE, class(GAME)),
                (JOANNA, play),
                (JOANNA, class(GAME)),
            ]
        );
    }

    #[test]
    fn a_holder_its_stored_claims_hold_as_the_relations_object_reads_only_its_class_keys() {
        for cue in [
            "Which games play with Caroline?",
            "Which games does Caroline play?",
        ] {
            let aggregate = plan(cue).expect("an object holder still has a class");
            assert_eq!(reads(&aggregate), [(CAROLINE, class(GAME))], "{cue}");
        }
    }

    #[test]
    fn a_cue_without_a_bound_holder_plans_no_aggregate() {
        assert_eq!(plan("Which tournaments were won?"), None);
        assert_eq!(plan("How many games are there?"), None);
    }

    #[test]
    fn a_holder_without_a_bound_key_plans_no_aggregate() {
        assert_eq!(plan("What did Nate say yesterday?"), None);
        // A hierarchy answer type is not a class.
        assert_eq!(plan("What hobby does Nate have?"), None);
    }

    #[test]
    fn more_holders_than_an_aggregate_reads_plan_none_rather_than_a_pick() {
        assert_eq!(plan("Which games do Nate, Joanna and Caroline play?"), None);
    }

    #[test]
    fn an_unbound_recall_plans_no_aggregate() {
        assert_eq!(
            AggregateOperator::plan(&RecallSlots::unbound(RowPredicateSummary::Unfiltered)),
            None
        );
        let work = RankedRecallWork::new(
            RecallSlots::unbound(RowPredicateSummary::Unfiltered),
            StatementKindBudgets::new(0),
        );
        assert_eq!(work.aggregate(), None);
    }

    #[test]
    fn ranked_work_carries_the_aggregate_its_slots_plan() {
        let slots = bind("Which tournaments has Nate won?");
        let expected = AggregateOperator::plan(&slots);
        let work = RankedRecallWork::new(slots, StatementKindBudgets::new(0));
        assert!(expected.is_some());
        assert_eq!(work.aggregate(), expected.as_ref());
    }
}
