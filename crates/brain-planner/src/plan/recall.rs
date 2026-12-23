//! `RecallPlan` and its step structs.
//!
//! Single-shard for now: `shards: Vec<_>` is always length 1. The
//! structure is preserved so cross-shard fan-out lands later without
//! re-spelling the plan.

use brain_core::MemoryId;
use brain_metadata::tables::entity_mention::InventoryLookupError;

use super::common::{FilterRule, FilterStage, ShardId, SortKey};
use crate::query::ExactRecallLoweringError;

mod aggregate;
mod chain;
mod said_at_window;
mod slots;
pub use aggregate::{
    AggregateKey, AggregateOperator, FacetRead, MAX_AGGREGATE_HOLDERS, MAX_AGGREGATE_KEYS,
};
pub use chain::{ChainAnchor, ChainAnswer, ChainStep, JoinedStep, RelationChain, StepEnds};
pub use said_at_window::{SaidAtSpan, SaidAtWindow, MAX_SAID_AT_SPANS};
pub use slots::{
    text_subjects, AnswerSlot, AnswerTypeCandidate, LinkEnd, ReadInstant, RecallSlotInput,
    RecallSlotStatus, RecallSlots, RecallTimeConstraint, RelationLink, RelationSlot, RelationSpan,
    ScopedRecallInventory, SlotInventory, SlotResolution, SlotStage, SlotStop, SpelledRelation,
    StoredEntityClass, StoredValue, SubjectOperand, TraversalDirection, MAX_RELATION_SENSES,
};

pub use crate::recall_limits::{
    ReverseWorkBudget, StatementBucket, StatementKindBudgets, StatementWork,
};

#[derive(Debug, thiserror::Error)]
pub enum ScopedRecallLoweringError {
    #[error(transparent)]
    Plan(#[from] ExactRecallLoweringError),
    #[error(transparent)]
    Inventory(#[from] InventoryLookupError),
}

/// Scoped slots and independent lane reserves for a ranked exact recall, and
/// the aggregate its slots plan beside the ranked page.
#[derive(Debug, Eq, PartialEq)]
pub struct RankedRecallWork {
    slots: RecallSlots,
    statements: StatementKindBudgets,
    reverse: ReverseWorkBudget,
    aggregate: Option<AggregateOperator>,
}

impl RankedRecallWork {
    #[must_use]
    pub fn new(slots: RecallSlots, statements: StatementKindBudgets) -> Self {
        let reverse = if slots.has_structured_match() {
            ReverseWorkBudget::reserve()
        } else {
            ReverseWorkBudget::default()
        };
        let aggregate = AggregateOperator::plan(&slots);
        Self {
            slots,
            statements,
            reverse,
            aggregate,
        }
    }

    #[must_use]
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

    /// The facets planned beside the ranked page; `None` when the slots bind
    /// no holder and key.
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
