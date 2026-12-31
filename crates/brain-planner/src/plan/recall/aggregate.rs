//! The aggregate operator: set reads planned beside a ranked recall.
//!
//! An aggregate is planned from the bound slots alone, whatever words the cue
//! asks with. It exists when the cue binds at least one **holder** (a subject
//! operand resolved to one entity, a possessor included) and at least one
//! **span** that names stored sets:
//!
//! - each relation span, as the senses it bound, read in the role the stored
//!   claims give the holder under the cue's relation — its subject, its
//!   object, or either end when the claims hold it at both or at neither;
//! - each class span, as the entity classes its words name; a hierarchy is
//!   not a class.
//!
//! Every holder gets one read: its members must satisfy every span (AND
//! across spans, OR within one span's readings), relaxed as little as the
//! data requires ([`brain_metadata::sets`]). No count of holders or spans is
//! capped here: the cue's bound slots bound them, the request deadline bounds
//! the reads, and the response's byte budget bounds what is sent. A cue that
//! binds neither a holder nor a span plans none, and its recall is the
//! ranked page alone. Whether the answer is a set is the data's to say: the
//! executor returns a set only when the holder has several members under its
//! spans, with their total as the count.

use brain_core::EntityId;
use brain_metadata::sets::{RelationSenses, SetQuery, SetReading, SetSpan};

use super::{
    AnswerCardinality, AnswerDeclaration, AnswerTypeCandidate, IntentError, RecallSlots,
    RequiredIntent, RequiredProjection, SlotResolution, TraversalDirection, WitnessMultiplicity,
};
use crate::query::{
    AggregateExpr, EvidenceProjection, Projection, RowOperator, RowPlan, RowPlanError,
    RowPredicateSummary, SortKey, Var,
};

/// Exact set projection. A count over a presence field skips members with a
/// null in that field. A count over the key counts every distinct tuple.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetProjection {
    List,
    Count { output: Var, present: Option<Var> },
    Min { output: Var, value: Var },
    Max { output: Var, value: Var },
}

/// Group and member keys use typed equality. Nulls of the same declared type
/// form one key. Versions and occurrences stay in proof, outside that key.
#[derive(Debug, Eq, PartialEq)]
pub struct SetIntent {
    plan: RowPlan,
}

impl SetIntent {
    /// Each reading is a checked conjunction, with typed filters and joins.
    /// All readings must have the same row shape and generation.
    pub fn new(
        mut readings: Vec<RowPlan>,
        group: Vec<Var>,
        member: Vec<Var>,
        projection: SetProjection,
    ) -> Result<Self, RowPlanError> {
        let scope = readings
            .first()
            .ok_or(RowPlanError::Arity)?
            .contract()
            .scope();
        if member.is_empty() {
            return Err(RowPlanError::EmptyKey);
        }
        let mut plan = if readings.len() == 1 {
            readings.pop().expect("one reading")
        } else {
            RowPlan::new(scope, RowOperator::UnionAll, readings)?
        };
        let keys: Box<_> = group.iter().chain(&member).copied().collect();
        if !matches!(plan.operator(), RowOperator::Distinct(existing) if **existing == *keys) {
            plan = RowPlan::new(scope, RowOperator::Distinct(keys), vec![plan])?;
        }
        let expression = match projection {
            SetProjection::List => None,
            SetProjection::Count { output, present } => {
                Some((output, AggregateExpr::Count { value: present }))
            }
            SetProjection::Min { output, value } => Some((output, AggregateExpr::Min(value))),
            SetProjection::Max { output, value } => Some((output, AggregateExpr::Max(value))),
        };
        if let Some(expression) = expression {
            plan = RowPlan::new(
                scope,
                RowOperator::Aggregate {
                    group: group.into_boxed_slice(),
                    values: Box::new([expression]),
                },
                vec![plan],
            )?;
        }
        Ok(Self { plan })
    }

    /// The order is applied after semantic reduction. Display consumes this plan.
    pub fn into_plan(self, order: Vec<SortKey>) -> Result<RowPlan, RowPlanError> {
        let scope = self.plan.contract().scope();
        let values = self
            .plan
            .contract()
            .shape()
            .fields()
            .iter()
            .map(|field| field.var())
            .collect();
        Self::project(self.plan, scope, values, order)
    }

    /// Declared readings remain OR arms under a single exact set reduction.
    pub fn into_required(self, order: Vec<SortKey>) -> Result<RequiredIntent, IntentError> {
        let scope = self.plan.contract().scope();
        let (projection, cardinality, values) = match self.plan.operator() {
            RowOperator::Aggregate { .. } => (
                RequiredProjection::Aggregate,
                AnswerCardinality::Aggregate,
                self.plan
                    .contract()
                    .shape()
                    .fields()
                    .iter()
                    .map(|field| field.var())
                    .collect(),
            ),
            RowOperator::Distinct(keys) => (
                RequiredProjection::Set,
                AnswerCardinality::Set,
                keys.clone(),
            ),
            _ => unreachable!("a checked set has a reduction"),
        };
        let declaration = AnswerDeclaration::rows(values.iter().copied(), WitnessMultiplicity::All);
        let plan = Self::project(self.plan, scope, values, order)?;
        RequiredIntent::reduced(projection, cardinality, plan, declaration)
    }

    fn project(
        plan: RowPlan,
        scope: crate::query::QueryScope,
        values: Box<[Var]>,
        order: Vec<SortKey>,
    ) -> Result<RowPlan, RowPlanError> {
        let rows = if order.is_empty() {
            plan
        } else {
            RowPlan::new(
                scope,
                RowOperator::Order(order.into_boxed_slice()),
                vec![plan],
            )?
        };
        RowPlan::new(
            scope,
            RowOperator::Project(Projection {
                values,
                premise: Box::new([]),
                evidence: EvidenceProjection::All,
            }),
            vec![rows],
        )
    }
}

/// The set reads a recall plans beside its ranked page, one per holder in
/// cue order, each with the cue's relation spans first and its class spans
/// after, in cue order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AggregateOperator {
    reads: Vec<SetQuery>,
}

impl AggregateOperator {
    /// The aggregate the bound `slots` plan, or `None` when they bind no
    /// holder, no span, or a contradictory filter.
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
                // One entity named twice is one holder, holding every end any
                // of its occurrences holds.
                Some((_, direction)) => *direction = either(*direction, operand.direction()),
                None => holders.push((entity, operand.direction())),
            }
        }
        let classes = class_spans(slots.answer().class_spans());
        let reads: Vec<SetQuery> = holders
            .into_iter()
            .filter_map(|(holder, direction)| {
                let mut spans: Vec<SetSpan> = slots
                    .relation()
                    .map(|relation| relation.spans())
                    .unwrap_or_default()
                    .iter()
                    .filter_map(|span| {
                        relation_span(span.senses(), direction)
                            .map(|set| set.with_breadth(span.named()))
                    })
                    .collect();
                spans.extend(classes.iter().cloned());
                SetQuery::new(holder, spans).ok()
            })
            .collect();
        (!reads.is_empty()).then_some(Self { reads })
    }

    /// One read per holder, in cue order.
    #[must_use]
    pub fn reads(&self) -> &[SetQuery] {
        &self.reads
    }
}

/// The ends two occurrences of one holder hold together.
fn either(
    a: Option<TraversalDirection>,
    b: Option<TraversalDirection>,
) -> Option<TraversalDirection> {
    match (a, b) {
        (None, known) | (known, None) => known,
        (Some(a), Some(b)) if a == b => Some(a),
        _ => Some(TraversalDirection::Both),
    }
}

/// A relation span's readings for a holder holding `direction` of the
/// joining claims: the subject end reads the holder's own set, the object
/// end its converse set, and both or neither read either end.
fn relation_span(
    senses: &[brain_core::PredicateId],
    direction: Option<TraversalDirection>,
) -> Option<SetSpan> {
    let senses = RelationSenses::new(senses).ok()?;
    let readings = match direction {
        Some(TraversalDirection::Outgoing) => vec![SetReading::Relation(senses)],
        Some(TraversalDirection::Incoming) => vec![SetReading::RelationOf(senses)],
        Some(TraversalDirection::Both) | None => vec![
            SetReading::Relation(senses.clone()),
            SetReading::RelationOf(senses),
        ],
    };
    SetSpan::new(readings).ok()
}

/// One span per class span that names an entity class, its classes as
/// alternative readings.
fn class_spans(spans: &[SlotResolution<AnswerTypeCandidate>]) -> Vec<SetSpan> {
    spans
        .iter()
        .filter_map(|span| {
            let candidates: &[AnswerTypeCandidate] = match span {
                SlotResolution::Unknown => &[],
                SlotResolution::Resolved(candidate) => std::slice::from_ref(candidate),
                SlotResolution::Ambiguous(candidates) => candidates,
            };
            let readings: Vec<SetReading> = candidates
                .iter()
                .filter_map(|candidate| match candidate {
                    AnswerTypeCandidate::EntityType(class) => Some(SetReading::Class(*class)),
                    _ => None,
                })
                .collect();
            SetSpan::new(readings).ok()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use brain_core::{EntityId, EntityTypeId, PredicateId, SpaceId};
    use brain_metadata::sets::{RelationSenses, SetQuery, SetReading, SetSpan};
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use uuid::Uuid;

    use super::AggregateOperator;
    use crate::plan::recall::{
        AnswerTypeCandidate, RankedRecallPlan, RecallSlotInput, RecallSlots, ReverseReserve,
        SlotBindingPlan, SlotInventory, StatementKindBudgets,
    };
    use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};
    use brain_metadata::tables::entity_mention::{
        InventoryBudget, InventoryLookupError, InventoryMatch,
    };

    const NERIA: EntityId = EntityId::from_bytes([2; 16]);
    const LEE: EntityId = EntityId::from_bytes([3; 16]);
    const KIM: EntityId = EntityId::from_bytes([4; 16]);
    const PRESCRIBE: u32 = 11;
    const PRESCRIBE_FOR: u32 = 12;
    const TAKE: u32 = 13;
    const DRUG: u32 = 40;
    const PUMP: u32 = 41;
    const THERAPY_TREE: u32 = 42;

    /// Three people, a coined relation stem bound to two senses, one bound to
    /// one, and class and hierarchy labels spelled in the singular. Kim is
    /// the object of every stored claim; the others are subjects.
    struct Inventory;

    impl SlotInventory for Inventory {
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
            Ok(match span {
                "neria" => InventoryMatch::Unique(NERIA),
                "lee" => InventoryMatch::Unique(LEE),
                "kim" => InventoryMatch::Unique(KIM),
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
                "prescribed" => InventoryMatch::Ambiguous(vec![
                    PredicateId::from(PRESCRIBE),
                    PredicateId::from(PRESCRIBE_FOR),
                ]),
                "take" => InventoryMatch::Unique(PredicateId::from(TAKE)),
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
            let end = if entity == KIM {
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
                "drug" => InventoryMatch::Unique(AnswerTypeCandidate::EntityType(
                    EntityTypeId::from(DRUG),
                )),
                "pump" => InventoryMatch::Unique(AnswerTypeCandidate::EntityType(
                    EntityTypeId::from(PUMP),
                )),
                "therapy" => InventoryMatch::Unique(AnswerTypeCandidate::Hierarchy(
                    brain_core::RelationTypeId::from(THERAPY_TREE),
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

    fn senses(ids: &[u32]) -> RelationSenses {
        let ids: Vec<PredicateId> = ids.iter().copied().map(PredicateId::from).collect();
        RelationSenses::new(&ids).expect("senses")
    }

    /// A relation span whose words name exactly the relations `ids`, so its
    /// breadth is their count.
    fn subject_of(ids: &[u32]) -> SetSpan {
        SetSpan::new(vec![SetReading::Relation(senses(ids))])
            .expect("span")
            .with_breadth(ids.len())
    }

    /// The converse span of [`subject_of`], with the same breadth.
    fn object_of(ids: &[u32]) -> SetSpan {
        SetSpan::new(vec![SetReading::RelationOf(senses(ids))])
            .expect("span")
            .with_breadth(ids.len())
    }

    fn class(id: u32) -> SetSpan {
        SetSpan::new(vec![SetReading::Class(EntityTypeId::from(id))]).expect("span")
    }

    fn read(holder: EntityId, spans: Vec<SetSpan>) -> SetQuery {
        SetQuery::new(holder, spans).expect("query")
    }

    #[test]
    fn a_bound_holder_reads_the_conjunction_of_its_relation_and_class_spans() {
        let aggregate = plan("Which drugs has Neria prescribed?").expect("holder and spans bound");
        assert_eq!(
            aggregate.reads(),
            [read(
                NERIA,
                vec![subject_of(&[PRESCRIBE, PRESCRIBE_FOR]), class(DRUG)]
            )],
            "the stem's two senses are one span's readings, and the plural binds the class"
        );
    }

    #[test]
    fn the_same_binding_plans_the_same_reads_whatever_words_ask_for_it() {
        // No question word is read: a count, a list and a bare statement that
        // bind the same holder and spans plan the same reads.
        let expected = plan("How many drugs has Neria prescribed?").expect("bound");
        for cue in [
            "List the drugs Neria prescribed",
            "Neria prescribed drugs",
            "drugs Neria prescribed",
        ] {
            assert_eq!(plan(cue).as_ref(), Some(&expected), "{cue}");
        }
    }

    #[test]
    fn a_possessor_is_a_holder_of_the_class_its_cue_names() {
        let aggregate = plan("What are Neria's pumps?").expect("possessor and class bound");
        assert_eq!(aggregate.reads(), [read(NERIA, vec![class(PUMP)])]);
    }

    #[test]
    fn every_bound_holder_gets_its_own_read_however_many_the_cue_names() {
        let aggregate =
            plan("Which drugs do Neria, Lee and Kim take?").expect("three holders bound");
        assert_eq!(
            aggregate.reads(),
            [
                read(NERIA, vec![subject_of(&[TAKE]), class(DRUG)]),
                read(LEE, vec![subject_of(&[TAKE]), class(DRUG)]),
                read(KIM, vec![object_of(&[TAKE]), class(DRUG)]),
            ]
        );
    }

    #[test]
    fn a_holder_its_stored_claims_hold_as_the_object_reads_the_relation_in_that_role() {
        for cue in ["Which drugs take Kim?", "Which drugs does Kim take?"] {
            let aggregate = plan(cue).expect("an object holder reads its converse set");
            assert_eq!(
                aggregate.reads(),
                [read(KIM, vec![object_of(&[TAKE]), class(DRUG)])],
                "{cue}"
            );
        }
    }

    #[test]
    fn a_cue_without_a_bound_holder_plans_no_aggregate() {
        assert_eq!(plan("Which drugs were prescribed?"), None);
        assert_eq!(plan("How many pumps are there?"), None);
    }

    #[test]
    fn a_holder_without_a_bound_span_plans_no_aggregate() {
        assert_eq!(plan("What did Neria say yesterday?"), None);
        // A hierarchy answer type is not a class.
        assert_eq!(plan("What therapy does Neria have?"), None);
    }

    #[test]
    fn an_unbound_recall_plans_no_aggregate() {
        assert_eq!(
            AggregateOperator::plan(&RecallSlots::unbound(RowPredicateSummary::Unfiltered)),
            None
        );
        let work = RankedRecallPlan::new(
            StatementKindBudgets::new(0),
            ReverseReserve::None,
            SlotBindingPlan::NoCue,
        )
        .bind(RecallSlots::unbound(RowPredicateSummary::Unfiltered));
        assert_eq!(work.aggregate(), None);
    }

    #[test]
    fn ranked_work_carries_the_aggregate_its_slots_plan() {
        let slots = bind("Which drugs has Neria prescribed?");
        let expected = AggregateOperator::plan(&slots);
        let work = RankedRecallPlan::new(
            StatementKindBudgets::new(0),
            ReverseReserve::None,
            SlotBindingPlan::NoCue,
        )
        .bind(slots);
        assert!(expected.is_some());
        assert_eq!(work.aggregate(), expected.as_ref());
    }
}
