//! `RecallPlan` and its step structs.
//!
//! Single-shard for now: `shards: Vec<_>` is always length 1. The
//! structure is preserved so cross-shard fan-out lands later without
//! re-spelling the plan.

use std::time::Instant;

use brain_core::{EntityId, MemoryId};

use crate::query::{BoundQuery, RowPlanError};

use super::common::{FilterRule, FilterStage, ShardId, SortKey};

mod aggregate;
mod bind;
mod evidence_need;
mod modality;
mod said_at_window;
mod slots;
mod subject_standing;
pub use aggregate::{AggregateOperator, SetIntent, SetProjection};
pub use bind::{
    bind_cell, bind_cell_intent, bind_members, event_fields, member_field, AnswerBranch,
    AnswerCardinality, AnswerDeclaration, AnswerNulls, AnswerRequirements, AnswerRole, AnswerType,
    AnswerValue, AnswerValueSource, BindingOutcome, BoundRecall, CheckedProjection, CueProjection,
    DeclaredHop, DeclaredOccurrence, DeclaredPath, DerivationRequirement, EventDistinctProjection,
    EventOperand, EventOperation, EventOperator, IntentError, OccurrenceRequirement,
    PremiseModality, PremiseOperand, PremiseRequirement, ReductionRequirement, RequiredIntent,
    RequiredProjection, RoleBinding, SourceRequirement, WitnessMultiplicity, ASSERTION_RELATIONS,
    EVENT_COUNT, MEMBER_TOTAL, PATH_LITERAL_CLAIMS,
};
pub use evidence_need::EvidenceNeed;
pub use modality::{bindable_label, claim_modality_label, ModalitySlot, CLAIM_MODALITIES};
pub use said_at_window::{SaidAtSpan, SaidAtWindow, MAX_SAID_AT_SPANS};
pub use slots::{
    text_subjects, AnswerSlot, AnswerTypeCandidate, BindingCandidates, BindingStop,
    BindingUnavailable, EndpointBindings, EntityStanding, GroundedCell, LinkEnd, ReadInstant,
    RecallInventory, RecallSlotInput, RecallSlotStatus, RecallSlots, RecallTimeConstraint,
    RelationLink, RelationSlot, RelationSpan, ScopedRecallInventory, SlotBindingPlan, SlotIntent,
    SlotInventory, SlotRequest, SlotResolution, SlotStage, SlotStop, SpelledRelation, StepEnds,
    StoredEntityClass, StoredValue, SubjectOperand, TraversalDirection, MAX_RELATION_SENSES,
};
pub use subject_standing::{NamedEntity, Reach};

pub use crate::recall_limits::{
    ReverseWorkBudget, StatementBucket, StatementKindBudgets, StatementWork,
};

/// The reverse lane reserves capacity for a cue when the space holds claims or its claim count
/// is unknown. The lexical lane leaves that capacity reserved even when binding finds no match.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReverseReserve {
    None,
    Reserved(ReverseWorkBudget),
}

impl ReverseReserve {
    #[must_use]
    pub fn plan(has_cue: bool, claims: Option<u64>) -> Self {
        if has_cue && claims != Some(0) {
            Self::Reserved(ReverseWorkBudget::reserve())
        } else {
            Self::None
        }
    }

    #[must_use]
    pub fn budget(self) -> ReverseWorkBudget {
        match self {
            Self::None => ReverseWorkBudget::default(),
            Self::Reserved(budget) => budget,
        }
    }
}

/// A ranked exact recall's statement budgets, reverse reserve, and slot binding. The executor
/// binds slots first, supplying the slots and any aggregate they plan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RankedRecallPlan {
    statements: StatementKindBudgets,
    reverse: ReverseReserve,
    binding: SlotBindingPlan,
}

impl RankedRecallPlan {
    #[must_use]
    pub fn new(
        statements: StatementKindBudgets,
        reverse: ReverseReserve,
        binding: SlotBindingPlan,
    ) -> Self {
        Self {
            statements,
            reverse,
            binding,
        }
    }

    #[must_use]
    pub fn statements(&self) -> StatementKindBudgets {
        self.statements
    }

    #[must_use]
    pub fn reverse(&self) -> ReverseReserve {
        self.reverse
    }

    #[must_use]
    pub fn binding(&self) -> &SlotBindingPlan {
        &self.binding
    }

    /// The work with `slots` bound, keeping the planned budgets and adding any aggregate the
    /// bound slots plan.
    #[must_use]
    pub fn bind(&self, slots: RecallSlots) -> RankedRecallWork {
        RankedRecallWork {
            aggregate: AggregateOperator::plan(&slots),
            slots,
            statements: self.statements,
            reverse: self.reverse.budget(),
            rows: BoundRecall::ranked(),
        }
    }
}

/// Scoped slots and independent lane reserves for a ranked exact recall, and
/// the aggregate its slots plan beside the ranked page.
#[derive(Debug, Eq, PartialEq)]
pub struct RankedRecallWork {
    slots: RecallSlots,
    statements: StatementKindBudgets,
    reverse: ReverseWorkBudget,
    aggregate: Option<AggregateOperator>,
    rows: BoundRecall,
}

impl RankedRecallWork {
    pub fn bind_rows(
        self,
        bound: &BoundQuery,
        window: Option<&SaidAtWindow>,
        record_as_of: Option<u64>,
        paths: bool,
        work: usize,
        until: Instant,
    ) -> Result<Self, RowPlanError> {
        self.bind_checked_rows(
            bound,
            window,
            record_as_of,
            paths,
            work,
            until,
            CheckedProjection::Value,
        )
    }

    /// Bind the result of a grounded interpretation before evidence is paged.
    #[allow(clippy::too_many_arguments)]
    pub fn bind_checked_rows(
        mut self,
        bound: &BoundQuery,
        window: Option<&SaidAtWindow>,
        record_as_of: Option<u64>,
        paths: bool,
        work: usize,
        until: Instant,
        projection: CheckedProjection,
    ) -> Result<Self, RowPlanError> {
        self.rows = bind::RecallInputs {
            slots: &self.slots,
            said_at: window,
            record_as_of,
            paths,
            work,
            until: until.min(bound.deadline()),
        }
        .bind(bound.scope(), projection)?;
        Ok(self)
    }

    pub fn rows(&self) -> &BoundRecall {
        &self.rows
    }

    pub fn into_rows(self) -> BoundRecall {
        self.rows
    }

    /// How much evidence the cue's answer needs: from the bound intent, the
    /// entities the cue's own words bind, and whether the cue bounds event
    /// time.
    #[must_use]
    pub fn evidence_need(&self) -> EvidenceNeed {
        let intent = match self.rows.outcome() {
            BindingOutcome::Bound(intent) => Some(&**intent),
            _ => None,
        };
        let operands: Vec<EntityId> = self
            .slots
            .subjects()
            .iter()
            .filter(|operand| operand.tokens().is_some())
            .filter_map(|operand| operand.entity().resolved().copied())
            .collect();
        let timed = self
            .slots
            .time()
            .resolved()
            .is_some_and(|time| time.event_from_unix_nanos.is_some());
        EvidenceNeed::of(intent, &operands, timed)
    }

    pub fn slots(&self) -> &RecallSlots {
        &self.slots
    }

    #[must_use]
    pub fn statements(&self) -> StatementKindBudgets {
        self.statements
    }

    #[must_use]
    pub fn reverse(&self) -> ReverseWorkBudget {
        self.reverse
    }

    /// The sets planned beside the ranked page; `None` when the slots bind
    /// no holder and span.
    #[must_use]
    pub fn aggregate(&self) -> Option<&AggregateOperator> {
        self.aggregate.as_ref()
    }
}

#[derive(Debug, Clone)]
pub struct RecallPlan {
    pub embedding: EmbeddingStep,
    pub shards: Vec<ShardSearchStep>,
    pub merge: MergeStep,
    pub text_fetch: Option<TextFetchStep>,
    pub response: ResponseStep,
    /// Filled by the cost model when the plan is built.
    pub estimated_cost_ms: f32,
}

/// The embedding step is shared across shards (we embed the cue once,
/// then reuse the vector).
#[derive(Debug, Clone)]
pub struct EmbeddingStep {
    pub text: String,
    /// Whether to consult the cue cache. The planner
    /// sets this `true` by default; specialised paths (e.g. an admin
    /// `ADMIN_REINDEX`) may force-miss.
    pub cache_lookup: bool,
}

#[derive(Debug, Clone)]
pub struct ShardSearchStep {
    pub shard_id: ShardId,
    pub ann_search: AnnSearchStep,
    pub metadata_lookup: MetadataLookupStep,
    pub filter_apply: FilterStep,
}

#[derive(Debug, Clone)]
pub struct AnnSearchStep {
    /// Picked by the cost model's `pick_ef`.
    pub ef: usize,
    /// `k * over_factor`, capped at `PlannerConfig::max_candidates_per_search`.
    pub candidates_to_request: usize,
    /// Cheap rules applied during HNSW's post-processing or before
    /// candidate gathering (PreFilter category).
    pub pre_filter: Vec<FilterRule>,
}

#[derive(Debug, Clone, Copy)]
pub struct MetadataLookupStep {
    pub include_extra: bool,
}

#[derive(Debug, Clone)]
pub struct FilterStep {
    pub stage: FilterStage,
    pub rules: Vec<FilterRule>,
}

#[derive(Debug, Clone, Copy)]
pub struct MergeStep {
    pub sort_by: SortKey,
    pub final_top: usize,
    pub confidence_min: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct TextFetchStep {
    pub memory_ids: Vec<MemoryId>,
    pub parallel: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ResponseStep {
    pub include_text: bool,
    pub include_metadata: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::{QueryScope, RowPredicateSummary};
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use uuid::Uuid;

    #[test]
    fn a_reverse_reserve_is_planned_from_the_cue_and_the_claims() {
        let reserved = ReverseReserve::Reserved(ReverseWorkBudget::reserve());
        assert_eq!(ReverseReserve::plan(false, Some(5)), ReverseReserve::None);
        assert_eq!(ReverseReserve::plan(true, Some(0)), ReverseReserve::None);
        assert_eq!(ReverseReserve::plan(true, Some(5)), reserved);
        assert_eq!(ReverseReserve::plan(true, None), reserved);
        assert_eq!(ReverseReserve::None.budget(), ReverseWorkBudget::default());
    }

    #[test]
    fn binding_keeps_the_planned_reverse_reserve_without_a_structured_match() {
        let identity = SpaceIdentity::new(
            NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap(),
            brain_core::SpaceId::from([1; 16]),
            Uuid::from_u128(1),
        )
        .unwrap();
        let request = SlotRequest::new(
            QueryScope::from_authorized(identity),
            "cue",
            ReadInstant::at_unix_nanos(1),
        );
        let binding = SlotBindingPlan::unbound(request, None);
        let statements = StatementKindBudgets::new(20);
        let reverse = ReverseReserve::Reserved(ReverseWorkBudget::reserve());
        let plan = RankedRecallPlan::new(statements, reverse, binding.clone());
        assert_eq!(plan.statements(), statements);
        assert_eq!(plan.reverse(), reverse);
        assert_eq!(plan.binding(), &binding);

        let slots = RecallSlots::unbound(RowPredicateSummary::Unfiltered);
        let work = plan.bind(slots.clone());
        assert_eq!(work.slots(), &slots);
        assert_eq!(work.reverse(), ReverseWorkBudget::reserve());
        assert_eq!(work.aggregate(), None);
        assert_eq!(work.statements(), statements);

        let plan = RankedRecallPlan::new(statements, ReverseReserve::None, binding);
        assert_eq!(plan.bind(slots).reverse(), ReverseWorkBudget::default());
    }
}
