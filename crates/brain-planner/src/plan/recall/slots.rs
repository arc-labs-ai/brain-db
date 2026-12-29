use std::{
    collections::BTreeSet,
    ops::Range,
    time::{Duration, Instant},
};

use brain_core::{word_ranges, EntityId, EntityTypeId, PredicateId};
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_metadata::entity::ops::{entity_identity_get, fold_name};
use brain_metadata::schema::predicate::ObjectConstraint;
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryLookupError, InventoryMatch, LabelFold,
};
use brain_metadata::tables::predicate::PredicateDefinition;
use redb::ReadTransaction;

use super::bind::{bind_slot_intent, BoundSpan, EndpointRole};
use super::modality::ModalitySlot;
use super::subject_standing::{NamedEntity, SubjectBinding};
use super::BoundRecall;
use crate::query::{BoundQuery, QueryScope, RowPlanError, RowPredicateSummary};

pub use brain_metadata::relation::traversal::TraversalDirection;
pub use brain_metadata::tables::entity_mention::{
    AnswerTypeCandidate, CueStatement, LinkEnd, RelationLink, ScopedRecallInventory, StatedText,
    StoredEntityClass, StoredValue,
};
pub use brain_metadata::{EntityStanding, ReadInstant};

const MAX_CUE_BYTES: usize = 4096;
/// Most words a cue binds over: every word owns a bit of the `u64` word mask.
const MAX_CUE_TOKENS: usize = u64::BITS as usize;
/// Most words one span holds. A word of an unspaced script is one character
/// under Unicode word segmentation, so a span spells up to this many of them.
const MAX_SPAN_TOKENS: usize = 8;
/// Most separations one span crosses: a span of spaced words holds at most
/// four of them.
const MAX_SPAN_GAPS: usize = 3;
const MAX_SPAN_BYTES: usize = 256;
const MAX_OPERANDS: usize = 8;
const INVENTORY_PROBES: usize = 16_384;
const INVENTORY_CANDIDATES: usize = 128;
/// Most senses one relation slot keeps; a verb bound to more names no
/// relation a lane can key on.
pub const MAX_RELATION_SENSES: usize = 32;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum SlotResolution<T> {
    #[default]
    Unknown,
    Ambiguous(Vec<T>),
    Resolved(T),
}

impl<T> SlotResolution<T> {
    #[must_use]
    pub const fn resolved(&self) -> Option<&T> {
        match self {
            Self::Resolved(value) => Some(value),
            Self::Unknown | Self::Ambiguous(_) => None,
        }
    }
}

/// Each occurrence has its own position and the role the space's stored
/// claims give it under the cue's relation. Its entity is the entities that
/// decide the span ([`SubjectBinding`]); the unresolved entities it names are
/// kept apart and decide nothing.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SubjectOperand {
    binding: SubjectBinding,
    tokens: Option<Range<usize>>,
    direction: Option<TraversalDirection>,
    holds: Vec<EntityId>,
}

#[derive(Clone, Copy)]
enum OperandSlotState {
    Resolved {
        subject: EntityId,
        direction: TraversalDirection,
    },
    RelevanceOnly {
        unresolved: UnresolvedSlots,
    },
}

#[derive(Clone, Copy, Default)]
pub struct UnresolvedSlots(u8);

impl UnresolvedSlots {
    const SUBJECT: u8 = 1;
    const RELATION: u8 = 2;
    const DIRECTION: u8 = 4;

    #[must_use]
    pub fn subject(self) -> bool {
        self.0 & Self::SUBJECT != 0
    }

    #[must_use]
    pub fn relation(self) -> bool {
        self.0 & Self::RELATION != 0
    }

    #[must_use]
    pub fn direction(self) -> bool {
        self.0 & Self::DIRECTION != 0
    }
}

impl SubjectOperand {
    fn state(&self, relation: Option<&RelationSlot>) -> OperandSlotState {
        match (self.entity().resolved(), relation, self.direction) {
            (Some(&subject), Some(_), Some(direction)) => {
                OperandSlotState::Resolved { subject, direction }
            }
            (subject, relation, direction) => {
                let mut unresolved = UnresolvedSlots::default();
                if subject.is_none() {
                    unresolved.0 |= UnresolvedSlots::SUBJECT;
                }
                if relation.is_none() {
                    unresolved.0 |= UnresolvedSlots::RELATION;
                }
                if direction.is_none() {
                    unresolved.0 |= UnresolvedSlots::DIRECTION;
                }
                OperandSlotState::RelevanceOnly { unresolved }
            }
        }
    }

    /// The entities deciding the operand: the only entities an answer's
    /// shape, a set, a premise or a grounded cell is decided from.
    #[must_use]
    pub fn entity(&self) -> &SlotResolution<EntityId> {
        self.binding.deciding()
    }

    /// The unresolved entities the operand's span names: found, so their
    /// facts and memories may evidence an answer, but not known, so nothing
    /// is decided from them.
    #[must_use]
    pub fn unresolved(&self) -> &[EntityId] {
        self.binding.unresolved()
    }

    /// Whether the operand names only unresolved entities.
    #[must_use]
    pub fn only_unresolved(&self) -> bool {
        self.binding.only_unresolved()
    }

    /// Zero-based cue tokens. A separate subject hint has no cue position.
    #[must_use]
    pub fn tokens(&self) -> Option<&Range<usize>> {
        self.tokens.as_ref()
    }

    #[must_use]
    /// The end the operand's entity holds in the stored claims that join the
    /// cue's relation: `Outgoing` as their subject, `Incoming` as their
    /// object, `Both` when it holds either end, so both are read. `None`
    /// when no joining claim holds it.
    pub fn direction(&self) -> Option<TraversalDirection> {
        self.direction
    }

    /// The other bound operands the space's stored claims say this
    /// operand's entity holds under `brain:holds` at the read instant, in cue
    /// order. Possession is the data's to say, whatever words the cue asks
    /// with: "Jivara's ferrets", "las mascotas de Jivara" and "ジヴァーラの鼬"
    /// each make Jivara a possessor only when the space stores her holding
    /// the ferrets.
    #[must_use]
    pub fn holds(&self) -> &[EntityId] {
        &self.holds
    }

    /// Whether this operand holds another bound operand ([`Self::holds`]).
    #[must_use]
    pub fn is_possessor(&self) -> bool {
        !self.holds.is_empty()
    }

    /// The cue words this operand spans, folded as the cue was read; `None`
    /// for a subject hint or a cue past the cue bounds.
    #[must_use]
    pub fn spelling(&self, cue: &str) -> Option<String> {
        CueSpans::new(cue)?
            .span(self.tokens.as_ref()?)
            .map(str::to_owned)
    }
}

/// The existing event-time lower bound and record-time as-of constraint.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RecallTimeConstraint {
    pub event_from_unix_nanos: Option<u64>,
    pub record_as_of_unix_nanos: Option<u64>,
}

/// Where the walking entity sits in a step's claims.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepEnds {
    /// The walking entity is each claim's subject; the step reaches objects.
    Subject,
    /// The walking entity is each claim's object; the step reaches subjects.
    Object,
    /// Either end; the step is read both ways.
    Either,
}

impl StepEnds {
    /// The ends that hold an entity under both `self` and `other`'s claims.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self::Either
        }
    }
}

/// One cue span that names a relation the space links to what the cue
/// states: the span's words and the senses it names for which the space
/// stores a claim holding a bound operand, or a literal the cue writes, at
/// either end. A span is its own key; the senses of two spans are never
/// merged into one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RelationSpan {
    tokens: Range<usize>,
    senses: Vec<PredicateId>,
    named: usize,
    ends: StepEnds,
}

impl RelationSpan {
    /// Zero-based cue tokens of the span.
    #[must_use]
    pub fn tokens(&self) -> &Range<usize> {
        &self.tokens
    }

    /// The joined senses, sorted, each once.
    #[must_use]
    pub fn senses(&self) -> &[PredicateId] {
        &self.senses
    }

    /// How many relations of the space the span's words name before any is
    /// joined to an operand: the span's breadth as a key.
    #[must_use]
    pub const fn named(&self) -> usize {
        self.named
    }

    /// The end of the joining claims a bound operand or the cue's own words
    /// hold: the subject, the object, or the subject of some and the object
    /// of others.
    #[must_use]
    pub const fn ends(&self) -> StepEnds {
        self.ends
    }
}

/// The relation a cue asks about: each span that names a predicate — as
/// spelled, as the space's lexical analyzer folds it, or as a source wrote
/// it — and whose sense the space links to a bound operand by a stored
/// claim. A span no stored claim joins is no key. Structured lanes read each
/// joined sense; at least one, at most [`MAX_RELATION_SENSES`] in all.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RelationSlot {
    senses: Vec<PredicateId>,
    spans: Vec<RelationSpan>,
    tokens: Vec<Range<usize>>,
}

impl RelationSlot {
    /// The slot of the joined `spans`, in cue order; `None` for none or for
    /// more than [`MAX_RELATION_SENSES`] senses in all.
    fn new(spans: Vec<RelationSpan>) -> Option<Self> {
        let mut senses: Vec<PredicateId> = spans
            .iter()
            .flat_map(|span| span.senses.iter().copied())
            .collect();
        senses.sort_unstable();
        senses.dedup();
        (!senses.is_empty() && senses.len() <= MAX_RELATION_SENSES).then(|| Self {
            senses,
            tokens: spans.iter().map(|span| span.tokens.clone()).collect(),
            spans,
        })
    }

    /// Every joined sense of every span, sorted, each once: what the
    /// structured lanes read.
    #[must_use]
    pub fn senses(&self) -> &[PredicateId] {
        &self.senses
    }

    /// Each joined span with its own senses, in cue order.
    #[must_use]
    pub fn spans(&self) -> &[RelationSpan] {
        &self.spans
    }

    /// Whether `predicate` is one of the slot's senses.
    #[must_use]
    pub fn contains(&self, predicate: PredicateId) -> bool {
        self.senses.binary_search(&predicate).is_ok()
    }

    /// Zero-based cue tokens of each span that named a sense, in cue order.
    #[must_use]
    pub fn tokens(&self) -> &[Range<usize>] {
        &self.tokens
    }
}

/// What a cue's answer is. Its stored values are the kinds of value the
/// space's claims hold, under the joined relation, at the end opposite a
/// bound operand: an entity of a class, a time, an amount or other words.
/// Its class is the first cue span, outside the subjects and the relation,
/// that names one of the space's entity classes or hierarchies, and every
/// class such spans name.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AnswerSlot {
    values: Vec<StoredValue>,
    head: Option<Range<usize>>,
    head_terms: Vec<String>,
    class: SlotResolution<AnswerTypeCandidate>,
    class_spans: Vec<SlotResolution<AnswerTypeCandidate>>,
}

impl AnswerSlot {
    /// The kinds of value the joined relation's claims hold opposite the
    /// bound operands, sorted, each once; empty when no relation joined.
    #[must_use]
    pub fn stored_values(&self) -> &[StoredValue] {
        &self.values
    }

    /// Zero-based cue tokens of the first span that named a class; `None`
    /// when no span did.
    #[must_use]
    pub fn head(&self) -> Option<&Range<usize>> {
        self.head.as_ref()
    }

    /// The head's words as the space's lexical analyzer folds them
    /// (`["recip"]` for "recipes"), the form a class or relation key is
    /// looked up under; empty without a head.
    #[must_use]
    pub fn head_terms(&self) -> &[String] {
        &self.head_terms
    }

    /// The entity classes or hierarchies the cue's class spans name.
    #[must_use]
    pub fn class(&self) -> &SlotResolution<AnswerTypeCandidate> {
        &self.class
    }

    /// What each class span names, in cue order: the candidates of one span
    /// are alternative readings of its words, two spans are two constraints.
    #[must_use]
    pub fn class_spans(&self) -> &[SlotResolution<AnswerTypeCandidate>] {
        &self.class_spans
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecallSlotStatus {
    Unbound,
    Complete,
    /// Binding stopped at `stage`. Every slot bound before it is kept; the
    /// stage's own slot and every later one stay unknown.
    Partial {
        stage: SlotStage,
        stop: SlotStop,
    },
    InputLimit,
}

impl RecallSlotStatus {
    /// Whether the subjects and the relation were each bound to the end.
    #[must_use]
    pub fn binds_operands(self) -> bool {
        matches!(
            self,
            Self::Complete
                | Self::Partial {
                    stage: SlotStage::AnswerType,
                    ..
                }
        )
    }
}

impl RecallSlotStatus {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Unbound => "unbound",
            Self::Complete => "complete",
            Self::Partial { .. } => "partial",
            Self::InputLimit => "input_limit",
        }
    }
}

/// The slots a cue is bound in, in binding order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlotStage {
    Subjects,
    Relation,
    AnswerType,
    Holdings,
}

impl SlotStage {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Subjects => "subjects",
            Self::Relation => "relation",
            Self::AnswerType => "answer_type",
            Self::Holdings => "holdings",
        }
    }
}

/// What stopped a binding stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SlotStop {
    /// The shared inventory allowance ran out.
    WorkLimit,
    /// The query deadline passed.
    Deadline,
}

impl SlotStop {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::WorkLimit => "work_limit",
            Self::Deadline => "deadline",
        }
    }
}

/// Candidate values remain attached to the unresolved slot, with no Cartesian product.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BindingCandidates {
    Entity(Vec<EntityId>),
    Class(Vec<AnswerTypeCandidate>),
    Predicate(Vec<PredicateId>),
    Endpoints(Vec<EndpointBindings>),
    Chain,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EndpointBindings {
    subject: Option<EntityId>,
    object: Option<EntityId>,
}

impl EndpointBindings {
    pub fn subject(self) -> Option<EntityId> {
        self.subject
    }

    pub fn object(self) -> Option<EntityId> {
        self.object
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GroundedCell {
    scope: QueryScope,
    occurrence: usize,
    endpoints: EndpointBindings,
    sense: PredicateId,
    class: Option<EntityTypeId>,
}

impl GroundedCell {
    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    pub fn occurrence(&self) -> usize {
        self.occurrence
    }

    pub fn endpoints(&self) -> EndpointBindings {
        self.endpoints
    }

    pub fn sense(&self) -> PredicateId {
        self.sense
    }

    pub fn class(&self) -> Option<EntityTypeId> {
        self.class
    }
}

/// An ordered path grounded before any claim access.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GroundedChain {
    scope: QueryScope,
    anchor: EntityId,
    hops: Vec<GroundedHop>,
    terminal_class: Option<EntityTypeId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GroundedHop {
    pub occurrence: usize,
    pub sense: PredicateId,
    pub entry: LinkEnd,
    pub entity_exit: bool,
    pub inverse: Option<PredicateId>,
}

impl GroundedChain {
    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    pub fn anchor(&self) -> EntityId {
        self.anchor
    }

    pub fn hops(&self) -> &[GroundedHop] {
        &self.hops
    }

    pub fn terminal_class(&self) -> Option<EntityTypeId> {
        self.terminal_class
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeclaredEnd {
    Entity(u32),
    Value,
    Unknown,
}

impl DeclaredEnd {
    fn joins(self, other: Self) -> bool {
        matches!((self, other), (Self::Entity(left), Self::Entity(right))
            if left == right || left == 0 || right == 0)
    }
}

struct DeclaredRelation {
    occurrence: usize,
    sense: PredicateId,
    subject: DeclaredEnd,
    object: DeclaredEnd,
    inverse: Option<PredicateId>,
}

impl DeclaredRelation {
    fn new(
        occurrence: usize,
        sense: PredicateId,
        definition: PredicateDefinition,
        inventory: &dyn SlotInventory,
        budget: &mut InventoryBudget,
    ) -> Result<Self, InventoryLookupError> {
        let object = match definition.object_type_constraint_byte {
            variant if variant == ObjectConstraint::entity(0).object_type_byte => {
                DeclaredEnd::Entity(definition.object_entity_type_id)
            }
            variant if variant == ObjectConstraint::ANY.object_type_byte => DeclaredEnd::Unknown,
            _ => DeclaredEnd::Value,
        };
        let inverse = if matches!(object, DeclaredEnd::Entity(_)) {
            inventory.declared_inverse(sense, budget)?
        } else {
            None
        };
        Ok(Self {
            occurrence,
            sense,
            subject: DeclaredEnd::Entity(definition.subject_entity_type_id),
            object,
            inverse,
        })
    }

    fn ends(&self, entry: LinkEnd) -> (DeclaredEnd, DeclaredEnd) {
        match entry {
            LinkEnd::Subject => (self.subject, self.object),
            LinkEnd::Object => (self.object, self.subject),
        }
    }
    fn hop(&self, entry: LinkEnd) -> GroundedHop {
        GroundedHop {
            occurrence: self.occurrence,
            sense: self.sense,
            entry,
            entity_exit: matches!(self.ends(entry).1, DeclaredEnd::Entity(_)),
            inverse: self.inverse,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BindingStop {
    Slot { stage: SlotStage, reason: SlotStop },
    Plan(SlotStop),
    InputLimit,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BindingUnavailable {
    Inventory,
    HistoricalVocabulary,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum SlotIntent {
    #[default]
    Discovery,
    Grounded(GroundedCell),
    Chain(GroundedChain),
    Ambiguous(BindingCandidates),
    Stopped(BindingStop),
    Unavailable(BindingUnavailable),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecallSlots {
    subjects: Vec<SubjectOperand>,
    relation: Option<RelationSlot>,
    modality: ModalitySlot,
    answer: AnswerSlot,
    time: SlotResolution<RecallTimeConstraint>,
    filter: RowPredicateSummary,
    status: RecallSlotStatus,
    probes: usize,
    value_terms: Vec<String>,
    binding_spans: Vec<BoundSpan>,
    binding_scope: Option<QueryScope>,
    intent: SlotIntent,
}

impl RecallSlots {
    #[must_use]
    pub const fn unbound(filter: RowPredicateSummary) -> Self {
        Self {
            subjects: Vec::new(),
            relation: None,
            modality: ModalitySlot::none(),
            answer: AnswerSlot {
                values: Vec::new(),
                head: None,
                head_terms: Vec::new(),
                class: SlotResolution::Unknown,
                class_spans: Vec::new(),
            },
            time: SlotResolution::Unknown,
            filter,
            status: RecallSlotStatus::Unbound,
            probes: 0,
            value_terms: Vec::new(),
            binding_spans: Vec::new(),
            binding_scope: None,
            intent: SlotIntent::Discovery,
        }
    }

    pub fn intent(&self, scope: QueryScope) -> Result<&SlotIntent, RowPlanError> {
        self.binding_spans(scope)?;
        Ok(&self.intent)
    }

    /// A path can ground relations absent from the directly joined cue spans.
    pub fn needs_path_evidence(&self) -> bool {
        self.relation
            .as_ref()
            .is_some_and(|relation| self.binding_spans.len() > relation.spans.len())
    }

    pub fn binding_spans(&self, scope: QueryScope) -> Result<&[BoundSpan], RowPlanError> {
        if self.binding_scope.is_some_and(|owner| owner != scope) {
            return Err(RowPlanError::ScopeMismatch);
        }
        Ok(&self.binding_spans)
    }

    #[must_use]
    pub fn subjects(&self) -> &[SubjectOperand] {
        &self.subjects
    }

    /// The relation spans the space joins to a bound operand; `None` when no
    /// span of the cue names such a relation.
    #[must_use]
    pub fn relation(&self) -> Option<&RelationSlot> {
        self.relation.as_ref()
    }

    /// The stored claim modalities the cue names; unbound when it names
    /// none.
    #[must_use]
    pub fn modality(&self) -> &ModalitySlot {
        &self.modality
    }

    #[must_use]
    pub fn answer(&self) -> &AnswerSlot {
        &self.answer
    }

    /// The classes the cue's class spans bind.
    #[must_use]
    pub fn answer_type(&self) -> &SlotResolution<AnswerTypeCandidate> {
        self.answer.class()
    }

    /// The cue's words no slot bound — outside the subjects, the relation
    /// and the class — as the space's lexical analyzer folds them, once
    /// each, in cue order: the values a premise presupposes ("chocolate
    /// cake" in "Did Jivara bake a chocolate cake?").
    #[must_use]
    pub fn value_terms(&self) -> &[String] {
        &self.value_terms
    }

    #[must_use]
    pub fn time(&self) -> &SlotResolution<RecallTimeConstraint> {
        &self.time
    }

    #[must_use]
    pub fn filter(&self) -> RowPredicateSummary {
        self.filter
    }

    #[must_use]
    pub fn status(&self) -> RecallSlotStatus {
        self.status
    }

    /// Inventory probes the binding charged, of [`INVENTORY_PROBES`].
    #[must_use]
    pub fn probes_used(&self) -> usize {
        self.probes
    }

    #[must_use]
    pub fn has_structured_match(&self) -> bool {
        self.status.binds_operands()
            && self.filter != RowPredicateSummary::Contradictory
            && self.unresolved_slots().is_none()
    }

    #[must_use]
    pub fn unresolved_slots(&self) -> Option<UnresolvedSlots> {
        let mut unresolved = UnresolvedSlots::default();
        if self.subjects.is_empty() {
            unresolved.0 |= UnresolvedSlots::SUBJECT;
        }
        if self.relation.is_none() {
            unresolved.0 |= UnresolvedSlots::RELATION;
        }
        for subject in &self.subjects {
            if let OperandSlotState::RelevanceOnly {
                unresolved: missing,
            } = subject.state(self.relation.as_ref())
            {
                unresolved.0 |= missing.0;
            }
        }
        (unresolved.0 != 0).then_some(unresolved)
    }

    /// The entity and role of the operand at `position` when it, the
    /// relation and its direction are all bound.
    #[must_use]
    pub fn structured_operand(&self, position: usize) -> Option<(EntityId, TraversalDirection)> {
        match self.subjects.get(position)?.state(self.relation.as_ref()) {
            OperandSlotState::Resolved { subject, direction } => Some((subject, direction)),
            OperandSlotState::RelevanceOnly { .. } => None,
        }
    }
}

/// The lookups a cue's slots are bound against, each charged to the one
/// allowance the whole binding shares.
pub trait SlotInventory {
    fn subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError>;

    /// Whether `entity`'s identity is known: `Confirmed`, or `Open` when it
    /// was created from a name or description nothing matched and has not
    /// been resolved into the entity it refers to. An entity whose row the
    /// inventory cannot read is not known. One lookup.
    fn standing(
        &self,
        entity: EntityId,
        budget: &mut InventoryBudget,
    ) -> Result<EntityStanding, InventoryLookupError>;

    /// The predicates `span` names as a relation in any form: a label it
    /// spells, a label the space's lexical analyzer folds as it folds the
    /// span (an inflected verb, "visited", names the relation it inflects,
    /// "visit"), and a predicate whose sources wrote the span's words for it
    /// (an irregular form, "won", names `win`). One lookup.
    fn relations(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError>;

    /// Endpoint roles permitted by admitted schema, independent of current claim membership.
    fn declared_ends(
        &self,
        _predicate: PredicateId,
        _entity: EntityId,
        _budget: &mut InventoryBudget,
    ) -> Result<Vec<LinkEnd>, InventoryLookupError> {
        Ok(Vec::new())
    }

    fn declared_predicate(
        &self,
        _predicate: PredicateId,
        _budget: &mut InventoryBudget,
    ) -> Result<Option<PredicateDefinition>, InventoryLookupError> {
        Ok(None)
    }

    fn declared_inverse(
        &self,
        _predicate: PredicateId,
        _budget: &mut InventoryBudget,
    ) -> Result<Option<PredicateId>, InventoryLookupError> {
        Ok(None)
    }

    /// The senses of `senses` the space links to `entity` by a claim live at
    /// `at` holding it at either end, each with the kinds of value its
    /// claims hold at the other end.
    fn relation_links(
        &self,
        senses: &[PredicateId],
        entity: EntityId,
        at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError>;

    /// The senses of `senses` a current claim names with an end `cue`
    /// states — a bound operand, or a literal whose every word the cue writes
    /// outside its subjects and the relation span — whatever the claim
    /// affirms or how it holds, each with that end and the kinds of value
    /// its claims hold at the other end. At most one index read per sense.
    /// An inventory that stores no claims names none.
    fn stated_links(
        &self,
        _senses: &[PredicateId],
        _cue: CueStatement<'_>,
        _at: ReadInstant,
        _budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        Ok(Vec::new())
    }

    fn answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError>;

    /// The classes whose label the space's lexical analyzer folds as it folds
    /// `span`, so an inflected answer type ("parties") names the class it
    /// inflects ("party"). An inventory that holds its labels already folded
    /// looks the folded span up as a label.
    fn folded_answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        match folded_label(span) {
            Some(folded) => self.answer_types(&folded, budget),
            None => Ok(InventoryMatch::Unknown),
        }
    }

    /// The entities `holder` holds under `brain:holds` by a claim live at
    /// `at`. An inventory storing no holdings holds none.
    fn holdings(
        &self,
        _holder: EntityId,
        _at: ReadInstant,
        _budget: &mut InventoryBudget,
    ) -> Result<Vec<EntityId>, InventoryLookupError> {
        Ok(Vec::new())
    }
}

/// The space's lexical analyzer as a label fold: a label folds to its
/// analyzed terms, the form a cue's words take in the lexical index.
struct LexicalFold;

impl LabelFold for LexicalFold {
    fn analyzer(&self) -> &str {
        "lexical"
    }

    fn fold(&self, label: &str) -> String {
        lexical_terms(label).join(" ")
    }
}

/// The space's recall inventory with the standing of every entity it binds,
/// read from the entity row in the same snapshot.
pub struct RecallInventory<'r, 'a> {
    records: &'r ScopedRecallInventory<'a>,
    txn: &'r ReadTransaction,
}

impl<'r, 'a> RecallInventory<'r, 'a> {
    /// `records` read with entity rows from `txn`, the snapshot `records`
    /// borrows.
    #[must_use]
    pub fn new(records: &'r ScopedRecallInventory<'a>, txn: &'r ReadTransaction) -> Self {
        Self { records, txn }
    }
}

impl SlotInventory for RecallInventory<'_, '_> {
    fn subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        self.records.lookup_subjects(span, budget)
    }

    fn standing(
        &self,
        entity: EntityId,
        budget: &mut InventoryBudget,
    ) -> Result<EntityStanding, InventoryLookupError> {
        budget.probe()?;
        Ok(EntityStanding::of_row(
            entity_identity_get(self.txn, entity)?.as_ref(),
        ))
    }

    fn relations(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        self.records.lookup_relations(span, &LexicalFold, budget)
    }

    fn declared_ends(
        &self,
        predicate: PredicateId,
        entity: EntityId,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<LinkEnd>, InventoryLookupError> {
        self.records.lookup_declared_ends(predicate, entity, budget)
    }

    fn declared_predicate(
        &self,
        predicate: PredicateId,
        budget: &mut InventoryBudget,
    ) -> Result<Option<PredicateDefinition>, InventoryLookupError> {
        self.records.lookup_declared_predicate(predicate, budget)
    }

    fn declared_inverse(
        &self,
        predicate: PredicateId,
        budget: &mut InventoryBudget,
    ) -> Result<Option<PredicateId>, InventoryLookupError> {
        self.records.lookup_declared_inverse(predicate, budget)
    }

    fn relation_links(
        &self,
        senses: &[PredicateId],
        entity: EntityId,
        at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        self.records
            .lookup_relation_links(senses, entity, at, budget)
    }

    fn stated_links(
        &self,
        senses: &[PredicateId],
        cue: CueStatement<'_>,
        at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<RelationLink>, InventoryLookupError> {
        self.records.lookup_stated_links(senses, cue, at, budget)
    }

    fn answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        self.records.lookup_answer_types(span, budget)
    }

    fn folded_answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        self.records
            .lookup_folded_answer_types(span, &LexicalFold, budget)
    }

    fn holdings(
        &self,
        holder: EntityId,
        at: ReadInstant,
        budget: &mut InventoryBudget,
    ) -> Result<Vec<EntityId>, InventoryLookupError> {
        self.records.lookup_holdings(holder, at, budget)
    }
}

/// The plan's authorized scope, cue, subject hint, time constraint, and relation read instant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SlotRequest {
    scope: QueryScope,
    cue: String,
    subject_hint: String,
    time: RecallTimeConstraint,
    at: ReadInstant,
}

impl SlotRequest {
    #[must_use]
    pub fn new(scope: QueryScope, cue: impl Into<String>, at: ReadInstant) -> Self {
        Self {
            scope,
            cue: cue.into(),
            subject_hint: String::new(),
            time: RecallTimeConstraint::default(),
            at,
        }
    }

    #[must_use]
    pub fn with_subject_hint(mut self, hint: impl Into<String>) -> Self {
        self.subject_hint = hint.into();
        self
    }

    #[must_use]
    pub fn with_time(mut self, time: RecallTimeConstraint) -> Self {
        self.time = time;
        self
    }

    #[must_use]
    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    #[must_use]
    pub fn cue(&self) -> &str {
        &self.cue
    }

    #[must_use]
    pub fn subject_hint(&self) -> &str {
        &self.subject_hint
    }

    #[must_use]
    pub fn time(&self) -> RecallTimeConstraint {
        self.time
    }

    #[must_use]
    pub fn at(&self) -> ReadInstant {
        self.at
    }
}

/// A ranked recall binds its request under the inventory allowance at execution.
/// A query with no cue skips binding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SlotBindingPlan {
    Unbound {
        request: SlotRequest,
        estimate: Option<Duration>,
    },
    NoCue,
}

impl SlotBindingPlan {
    #[must_use]
    pub fn unbound(request: SlotRequest, estimate: Option<Duration>) -> Self {
        Self::Unbound { request, estimate }
    }

    #[must_use]
    pub fn request(&self) -> Option<&SlotRequest> {
        match self {
            Self::Unbound { request, .. } => Some(request),
            Self::NoCue => None,
        }
    }

    /// The shard's measured binding estimate, unknown before the first bind or without a cue.
    #[must_use]
    pub fn estimate(&self) -> Option<Duration> {
        match self {
            Self::Unbound { estimate, .. } => *estimate,
            Self::NoCue => None,
        }
    }

    /// The inventory probes binding may charge. A query without a cue charges zero.
    #[must_use]
    pub fn probes(&self) -> usize {
        match self {
            Self::Unbound { .. } => INVENTORY_PROBES,
            Self::NoCue => 0,
        }
    }

    /// The inventory candidates binding may charge. A query without a cue charges zero.
    #[must_use]
    pub fn candidates(&self) -> usize {
        match self {
            Self::Unbound { .. } => INVENTORY_CANDIDATES,
            Self::NoCue => 0,
        }
    }
}

/// The cue and hints from the request, with the inventory of its admitted view.
pub struct RecallSlotInput<'a> {
    scope: QueryScope,
    inventory: &'a dyn SlotInventory,
    cue: &'a str,
    at: ReadInstant,
    subject_hint: &'a str,
    time: RecallTimeConstraint,
}

impl<'a> RecallSlotInput<'a> {
    /// The input that binds `request` against `inventory`.
    #[must_use]
    pub fn from_request(request: &'a SlotRequest, inventory: &'a dyn SlotInventory) -> Self {
        Self::new(request.scope(), inventory, request.cue(), request.at())
            .with_subject_hint(request.subject_hint())
            .with_time(request.time())
    }

    /// The input of a cue read at `at`: a relation binds only through claims
    /// live at that instant.
    #[must_use]
    pub fn new(
        scope: QueryScope,
        inventory: &'a dyn SlotInventory,
        cue: &'a str,
        at: ReadInstant,
    ) -> Self {
        Self {
            scope,
            inventory,
            cue,
            at,
            subject_hint: "",
            time: RecallTimeConstraint::default(),
        }
    }

    #[must_use]
    pub fn with_subject_hint(mut self, subject_hint: &'a str) -> Self {
        self.subject_hint = subject_hint;
        self
    }

    #[must_use]
    pub fn with_time(mut self, time: RecallTimeConstraint) -> Self {
        self.time = time;
        self
    }

    #[must_use]
    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    pub fn resolve(&self, bound: &BoundQuery) -> Result<RecallSlots, InventoryLookupError> {
        self.resolve_until(bound, bound.deadline())
    }

    /// Plan required cue reads with their own binding deadline and no discovery reads.
    pub fn bind_required(
        &self,
        bound: &BoundQuery,
        work: usize,
        until: Instant,
    ) -> Result<BoundRecall, RowPlanError> {
        if self.scope != bound.scope() {
            return Err(RowPlanError::ScopeMismatch);
        }
        let until = until.min(bound.deadline());
        let intent = self.resolve_intent(bound, until);
        bind_slot_intent(self.scope, self.time, &intent, work, until)
    }

    /// Bind independently grounded intent without probing for matching claims.
    pub fn resolve_intent(&self, bound: &BoundQuery, until: Instant) -> SlotIntent {
        if self.scope != bound.scope()
            || !bound.has_cue()
            || bound.row_predicate() == RowPredicateSummary::Contradictory
        {
            return SlotIntent::Discovery;
        }
        if self.time.record_as_of_unix_nanos.is_some() {
            return SlotIntent::Unavailable(BindingUnavailable::HistoricalVocabulary);
        }
        let Some(cue) = CueSpans::new(self.cue) else {
            return SlotIntent::Stopped(BindingStop::InputLimit);
        };
        let mut budget =
            InventoryBudget::new(MAX_SPAN_BYTES, INVENTORY_PROBES, INVENTORY_CANDIDATES);
        let binding = Binding {
            input: self,
            cue: &cue,
            deadline: until.min(bound.deadline()),
        };
        binding
            .ground(&mut budget)
            .unwrap_or_else(|error| match error {
                InventoryLookupError::Exhausted => SlotIntent::Stopped(BindingStop::Slot {
                    stage: SlotStage::Relation,
                    reason: SlotStop::WorkLimit,
                }),
                _ => SlotIntent::Unavailable(BindingUnavailable::Inventory),
            })
    }

    /// [`Self::resolve`] that stops binding at `until` or the query deadline, whichever is first.
    /// A stop leaves the stage it reached partial, with the spans bound before it.
    pub fn resolve_until(
        &self,
        bound: &BoundQuery,
        until: Instant,
    ) -> Result<RecallSlots, InventoryLookupError> {
        let mut slots = RecallSlots::unbound(bound.row_predicate());
        if self.scope != bound.scope() || !bound.has_cue() {
            return Ok(slots);
        }
        if self.time != RecallTimeConstraint::default() {
            slots.time = SlotResolution::Resolved(self.time);
        }

        slots.binding_scope = Some(self.scope);
        slots.intent = self.resolve_intent(bound, until);
        let hint = self.subject_hint.trim();
        let Some(cue) = CueSpans::new(self.cue) else {
            slots.status = RecallSlotStatus::InputLimit;
            return Ok(slots);
        };
        if hint.len() > MAX_SPAN_BYTES {
            slots.status = RecallSlotStatus::InputLimit;
            return Ok(slots);
        }
        if cue.tokens.is_empty() {
            return Ok(slots);
        }
        slots.modality = ModalitySlot::of_cue(self.cue);

        let mut budget =
            InventoryBudget::new(MAX_SPAN_BYTES, INVENTORY_PROBES, INVENTORY_CANDIDATES);
        let bound_spans = Binding {
            input: self,
            cue: &cue,
            deadline: until.min(bound.deadline()),
        }
        .resolve(hint, &mut budget);
        slots.probes = INVENTORY_PROBES - budget.probes_left();
        let Some(resolved) = bound_spans? else {
            slots.status = RecallSlotStatus::InputLimit;
            return Ok(slots);
        };
        slots.value_terms = cue.terms_outside(resolved.bound);
        slots.binding_spans = resolved.binding_spans;
        slots.binding_scope = Some(self.scope);
        slots.subjects = resolved.subjects;
        slots.relation = resolved.relation;
        slots.answer = AnswerSlot {
            values: resolved.values,
            head_terms: resolved
                .head
                .as_ref()
                .and_then(|head| cue.span(head))
                .map(lexical_terms)
                .unwrap_or_default(),
            head: resolved.head,
            class: resolved.class,
            class_spans: resolved.class_spans,
        };
        slots.status = match resolved.stopped {
            Some((stage, stop)) => RecallSlotStatus::Partial { stage, stop },
            None => RecallSlotStatus::Complete,
        };
        let (stage, stop) = match slots.status {
            RecallSlotStatus::Partial { stage, stop } => (Some(stage.label()), Some(stop.label())),
            _ => (None, None),
        };
        tracing::debug!(
            status = slots.status.label(),
            stage,
            stop,
            probes = slots.probes as u64,
            probe_allowance = INVENTORY_PROBES as u64,
            cue_words = cue.tokens.len() as u64,
            subjects = slots.subjects.len() as u64,
            relation_spans = slots
                .relation
                .as_ref()
                .map_or(0, |relation| relation.spans.len()) as u64,
            relation_senses = slots
                .relation
                .as_ref()
                .map_or(0, |relation| relation.senses.len()) as u64,
            answer_values = slots.answer.values.len() as u64,
            "recall slots bound"
        );
        Ok(slots)
    }
}

/// One cue's binding against the inventory, stage by stage.
struct Binding<'b, 'a> {
    input: &'b RecallSlotInput<'a>,
    cue: &'b CueSpans,
    deadline: Instant,
}

impl Binding<'_, '_> {
    /// The entities `span` names, each with whether its identity is known.
    /// One standing lookup per entity named.
    fn named(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<NamedEntity>, InventoryLookupError> {
        let inventory = self.input.inventory;
        let name = |entity: EntityId, budget: &mut InventoryBudget| {
            inventory
                .standing(entity, budget)
                .map(|standing| NamedEntity::new(entity, standing))
        };
        Ok(match inventory.subjects(span, budget)? {
            InventoryMatch::Unknown => InventoryMatch::Unknown,
            InventoryMatch::Exhausted => InventoryMatch::Exhausted,
            InventoryMatch::Unique(entity) => InventoryMatch::Unique(name(entity, budget)?),
            InventoryMatch::Ambiguous(entities) => InventoryMatch::Ambiguous(
                entities
                    .into_iter()
                    .map(|entity| name(entity, budget))
                    .collect::<Result<_, _>>()?,
            ),
        })
    }

    /// The cue's subject spans, longest first over free words, each bound to
    /// the entities that decide it with its unresolved entities kept apart
    /// ([`SubjectBinding`]). A span naming only unresolved entities still
    /// occupies its words: it names something, whose identity is not known.
    fn subject_spans(
        &self,
        occupied: &mut u64,
        budget: &mut InventoryBudget,
    ) -> Result<SubjectSpans, InventoryLookupError> {
        let found = self.cue.find(occupied, self.deadline, |span| {
            match self.named(span, budget)? {
                InventoryMatch::Unknown => {
                    for spelling in joined_spellings(span) {
                        match self.named(spelling, budget)? {
                            InventoryMatch::Unknown => {}
                            found => return Ok(found),
                        }
                    }
                    Ok(InventoryMatch::Unknown)
                }
                found => Ok(found),
            }
        })?;
        Ok(SubjectSpans {
            matches: found
                .matches
                .into_iter()
                .map(|(tokens, named)| (tokens, SubjectBinding::of(named)))
                .collect(),
            stop: found.stop,
        })
    }

    fn ground(&self, budget: &mut InventoryBudget) -> Result<SlotIntent, InventoryLookupError> {
        let mut occupied = 0;
        let names = self.subject_spans(&mut occupied, budget)?;
        if let Some(reason) = names.stop {
            return Ok(SlotIntent::Stopped(BindingStop::Slot {
                stage: SlotStage::Subjects,
                reason,
            }));
        }
        let inventory = self.input.inventory;
        let relations = self.cue.find(&mut occupied, self.deadline, |span| {
            inventory.relations(span, budget)
        })?;
        if let Some(reason) = relations.stop {
            return Ok(SlotIntent::Stopped(BindingStop::Slot {
                stage: SlotStage::Relation,
                reason,
            }));
        }
        if relations.matches.is_empty() {
            return Ok(SlotIntent::Discovery);
        }
        // A cue naming something whose identity is not known grounds no
        // cell: a cell read without that operand would answer another
        // question.
        if names
            .matches
            .iter()
            .any(|(_, named)| named.only_unresolved())
        {
            return Ok(SlotIntent::Discovery);
        }
        let names_range = names.matches.first().map(|(tokens, _)| tokens.clone());
        let mut entities = Vec::new();
        for (_, named) in names.matches {
            match named.deciding().clone() {
                SlotResolution::Ambiguous(ids) => {
                    return Ok(SlotIntent::Ambiguous(BindingCandidates::Entity(ids)))
                }
                SlotResolution::Resolved(id) if !entities.contains(&id) => entities.push(id),
                SlotResolution::Resolved(_) => {}
                SlotResolution::Unknown => {}
            }
        }
        if !(1..=2).contains(&entities.len()) {
            return Ok(SlotIntent::Discovery);
        }
        let classes = self.cue.find(&mut occupied, self.deadline, |span| {
            match inventory.answer_types(span, budget)? {
                InventoryMatch::Unknown => inventory.folded_answer_types(span, budget),
                found => Ok(found),
            }
        })?;
        if let Some(reason) = classes.stop {
            return Ok(SlotIntent::Stopped(BindingStop::Slot {
                stage: SlotStage::AnswerType,
                reason,
            }));
        }
        let class = match merge_slots(&classes.matches) {
            SlotResolution::Unknown => None,
            SlotResolution::Resolved(AnswerTypeCandidate::EntityType(class))
                if entities.len() == 1 =>
            {
                Some(class)
            }
            SlotResolution::Ambiguous(classes) => {
                return Ok(SlotIntent::Ambiguous(BindingCandidates::Class(classes)))
            }
            SlotResolution::Resolved(_) => return Ok(SlotIntent::Discovery),
        };
        // An exact text cell accounts for every token as a declared name, relation, or class.
        if occupied.count_ones() as usize != self.cue.tokens.len() {
            return Ok(SlotIntent::Discovery);
        }

        let [(tokens, sense_slot)] = relations.matches.as_slice() else {
            if let ([anchor], Some(anchor_range)) = (entities.as_slice(), names_range) {
                return self.ground_chain(*anchor, anchor_range, relations.matches, class, budget);
            }
            return Ok(SlotIntent::Discovery);
        };
        let senses = match sense_slot {
            SlotResolution::Resolved(sense) => std::slice::from_ref(sense),
            SlotResolution::Ambiguous(senses) if senses.len() <= MAX_RELATION_SENSES => senses,
            _ => return Ok(SlotIntent::Discovery),
        };

        let mut interpretations = BTreeSet::new();
        for &sense in senses {
            let candidates = match self.ground_endpoints(sense, &entities, budget) {
                Ok(candidates) => candidates,
                Err(InventoryLookupError::Exhausted) => {
                    return Ok(SlotIntent::Stopped(BindingStop::Slot {
                        stage: SlotStage::Relation,
                        reason: SlotStop::WorkLimit,
                    }));
                }
                Err(error) => return Err(error),
            };
            if candidates.is_empty() {
                return Ok(SlotIntent::Discovery);
            }
            interpretations.extend(candidates);
        }
        if past(self.deadline) {
            return Ok(SlotIntent::Stopped(BindingStop::Slot {
                stage: SlotStage::Relation,
                reason: SlotStop::Deadline,
            }));
        }
        if interpretations.len() != 1 {
            return Ok(SlotIntent::Ambiguous(BindingCandidates::Endpoints(
                interpretations.into_iter().collect(),
            )));
        }
        let &[sense] = senses else {
            return Ok(SlotIntent::Ambiguous(BindingCandidates::Predicate(
                senses.to_vec(),
            )));
        };
        Ok(SlotIntent::Grounded(GroundedCell {
            scope: self.input.scope,
            occurrence: tokens.start,
            endpoints: interpretations.pop_first().expect("one interpretation"),
            sense,
            class,
        }))
    }

    fn ground_chain(
        &self,
        anchor: EntityId,
        anchor_range: Range<usize>,
        mut spans: Vec<(Range<usize>, SlotResolution<PredicateId>)>,
        class: Option<EntityTypeId>,
        budget: &mut InventoryBudget,
    ) -> Result<SlotIntent, InventoryLookupError> {
        spans.sort_unstable_by_key(|(tokens, _)| tokens.start);
        let first = &spans.first().expect("chain has spans").0;
        let last = &spans.last().expect("chain has spans").0;
        if last.end == anchor_range.start {
            spans.reverse();
        } else if anchor_range.end != first.start {
            return Ok(SlotIntent::Discovery);
        }
        let contiguous = spans
            .windows(2)
            .all(|pair| pair[0].0.end == pair[1].0.start || pair[1].0.end == pair[0].0.start);
        if !contiguous {
            return Ok(SlotIntent::Discovery);
        }
        let mut relations = Vec::with_capacity(spans.len());
        for (tokens, sense) in spans {
            let sense = match sense {
                SlotResolution::Resolved(sense) => sense,
                SlotResolution::Ambiguous(senses) => {
                    return Ok(SlotIntent::Ambiguous(BindingCandidates::Predicate(senses)));
                }
                SlotResolution::Unknown => return Ok(SlotIntent::Discovery),
            };
            let Some(predicate) = self.input.inventory.declared_predicate(sense, budget)? else {
                return Ok(SlotIntent::Discovery);
            };
            relations.push(DeclaredRelation::new(
                tokens.start,
                sense,
                predicate,
                self.input.inventory,
                budget,
            )?);
        }
        let anchor_ends = self
            .input
            .inventory
            .declared_ends(relations[0].sense, anchor, budget)?;
        // For each possible entry, count up to two interpretations of the suffix.
        // Two suffices to distinguish a unique binding from an ambiguous one.
        let ends = [LinkEnd::Subject, LinkEnd::Object];
        let mut suffix = vec![[0_u8; 2]; relations.len()];
        for (at, relation) in relations.iter().enumerate().rev() {
            if past(self.deadline) {
                return Ok(SlotIntent::Stopped(BindingStop::Slot {
                    stage: SlotStage::Relation,
                    reason: SlotStop::Deadline,
                }));
            }
            for (entry, end) in ends.into_iter().enumerate() {
                let (input, output) = relation.ends(end);
                if !matches!(input, DeclaredEnd::Entity(_)) {
                    continue;
                }
                suffix[at][entry] = match relations.get(at + 1) {
                    Some(next) => ends
                        .into_iter()
                        .enumerate()
                        .filter(|&(_, end)| output.joins(next.ends(end).0))
                        .map(|(next_entry, _)| suffix[at + 1][next_entry])
                        .sum::<u8>()
                        .min(2),
                    None => u8::from(match class {
                        Some(class) => output == DeclaredEnd::Entity(class.raw()),
                        None => output != DeclaredEnd::Unknown,
                    }),
                };
            }
        }
        let mut legal = ends
            .into_iter()
            .enumerate()
            .filter(|&(at, end)| anchor_ends.contains(&end) && suffix[0][at] != 0);
        let Some((entry, mut end)) = legal.next() else {
            return Ok(SlotIntent::Discovery);
        };
        if suffix[0][entry] != 1 || legal.next().is_some() {
            return Ok(SlotIntent::Ambiguous(BindingCandidates::Chain));
        }
        let mut hops = Vec::with_capacity(relations.len());
        for (at, relation) in relations.iter().enumerate() {
            hops.push(relation.hop(end));
            if let Some(next) = relations.get(at + 1) {
                let exit = relation.ends(end).1;
                end = ends
                    .into_iter()
                    .enumerate()
                    .find(|&(index, entry)| {
                        suffix[at + 1][index] != 0 && exit.joins(next.ends(entry).0)
                    })
                    .expect("one grounded suffix")
                    .1;
            }
        }
        Ok(SlotIntent::Chain(GroundedChain {
            scope: self.input.scope,
            anchor,
            hops,
            terminal_class: class,
        }))
    }

    fn ground_endpoints(
        &self,
        sense: PredicateId,
        entities: &[EntityId],
        budget: &mut InventoryBudget,
    ) -> Result<Vec<EndpointBindings>, InventoryLookupError> {
        let first = entities[0];
        let first_ends = self.input.inventory.declared_ends(sense, first, budget)?;
        let Some(&second) = entities.get(1) else {
            return Ok(first_ends
                .into_iter()
                .map(|end| match end {
                    LinkEnd::Subject => EndpointBindings {
                        subject: Some(first),
                        object: None,
                    },
                    LinkEnd::Object => EndpointBindings {
                        subject: None,
                        object: Some(first),
                    },
                })
                .collect());
        };
        let second_ends = self.input.inventory.declared_ends(sense, second, budget)?;
        Ok([
            (first, &first_ends, second, &second_ends),
            (second, &second_ends, first, &first_ends),
        ]
        .into_iter()
        .filter_map(|(subject, subject_ends, object, object_ends)| {
            (subject_ends.contains(&LinkEnd::Subject) && object_ends.contains(&LinkEnd::Object))
                .then_some(EndpointBindings {
                    subject: Some(subject),
                    object: Some(object),
                })
        })
        .collect())
    }

    /// Bind subjects, then the relation, then the answer's class, each over
    /// the cue words the earlier stages left free. The relation holds every
    /// sense its spans name. A stage the allowance or the deadline stops
    /// leaves its slot unknown and ends binding; the stages before it keep
    /// what they bound. `None` when the cue names more than [`MAX_OPERANDS`]
    /// subjects.
    fn resolve(
        &self,
        hint: &str,
        budget: &mut InventoryBudget,
    ) -> Result<Option<ResolvedSpans>, InventoryLookupError> {
        let inventory = self.input.inventory;
        let deadline = self.deadline;
        let cue = self.cue;
        let mut occupied = 0;
        let subject_spans = self.subject_spans(&mut occupied, budget)?;
        let mut stopped = subject_spans.stop.map(|stop| (SlotStage::Subjects, stop));
        let hint = if hint.is_empty() || stopped.is_some() {
            None
        } else if past(deadline) {
            stopped = Some((SlotStage::Subjects, SlotStop::Deadline));
            None
        } else {
            match self.named(hint, budget) {
                Ok(InventoryMatch::Exhausted) | Err(InventoryLookupError::Exhausted) => {
                    stopped = Some((SlotStage::Subjects, SlotStop::WorkLimit));
                    None
                }
                Ok(found) => {
                    let binding = SubjectBinding::of(into_slot(found));
                    (!subject_spans
                        .matches
                        .iter()
                        .any(|(_, found)| *found == binding))
                    .then_some(binding)
                }
                Err(error) => return Err(error),
            }
        };
        if subject_spans.matches.len() + hint.as_slice().len() > MAX_OPERANDS {
            return Ok(None);
        }

        let operands: Vec<EntityId> = subject_spans
            .matches
            .iter()
            .map(|(_, binding)| binding)
            .chain(hint.as_ref())
            .filter_map(|binding| binding.deciding().resolved())
            .fold(Vec::new(), |mut operands, entity| {
                if !operands.contains(entity) {
                    operands.push(*entity);
                }
                operands
            });
        let subject_words = occupied;
        let mut values = BTreeSet::new();
        let mut unjoined = 0;
        let mut roles = Join::default();
        let mut binding_spans = Vec::new();
        let relation = match stopped {
            None => {
                let found = cue.find(&mut occupied, deadline, |span| {
                    inventory.relations(span, budget)
                })?;
                match found.stop {
                    Some(stop) => {
                        stopped = Some((SlotStage::Relation, stop));
                        None
                    }
                    None => match self.join(found.matches, &operands, subject_words, budget)? {
                        Joined::Spans(mut join) => {
                            unjoined = join.unjoined;
                            binding_spans = std::mem::take(&mut join.binding_spans);
                            let relation = RelationSlot::new(std::mem::take(&mut join.spans));
                            if relation.is_some() {
                                values = std::mem::take(&mut join.values);
                                roles = join;
                            }
                            relation
                        }
                        Joined::Stopped(stop) => {
                            stopped = Some((SlotStage::Relation, stop));
                            None
                        }
                    },
                }
            }
            Some(_) => None,
        };
        let (head, class, class_spans) = match stopped {
            None => {
                let found = cue.find(&mut occupied, deadline, |span| {
                    match inventory.answer_types(span, budget)? {
                        InventoryMatch::Unknown => inventory.folded_answer_types(span, budget),
                        found => Ok(found),
                    }
                })?;
                match found.stop {
                    Some(stop) => {
                        stopped = Some((SlotStage::AnswerType, stop));
                        (None, SlotResolution::Unknown, Vec::new())
                    }
                    None => (
                        found
                            .matches
                            .iter()
                            .map(|(tokens, _)| tokens.clone())
                            .min_by_key(|tokens| tokens.start),
                        merge_slots(&found.matches),
                        found.matches.into_iter().map(|(_, slot)| slot).collect(),
                    ),
                }
            }
            Some(_) => (None, SlotResolution::Unknown, Vec::new()),
        };
        let holdings = match stopped {
            None => match self.holdings(&operands, budget)? {
                Held::Read(holdings) => holdings,
                Held::Stopped(stop) => {
                    stopped = Some((SlotStage::Holdings, stop));
                    Vec::new()
                }
            },
            Some(_) => Vec::new(),
        };
        let role = |entity: &SlotResolution<EntityId>| {
            entity
                .resolved()
                .and_then(|entity| roles.direction(*entity))
        };
        let held = |entity: &SlotResolution<EntityId>| {
            entity
                .resolved()
                .and_then(|entity| {
                    holdings
                        .iter()
                        .find(|(holder, _)| holder == entity)
                        .map(|(_, held)| held.clone())
                })
                .unwrap_or_default()
        };
        let subjects: Vec<_> = subject_spans
            .matches
            .into_iter()
            .map(|(tokens, binding)| SubjectOperand {
                direction: role(binding.deciding()),
                holds: held(binding.deciding()),
                tokens: Some(tokens),
                binding,
            })
            .chain(hint.map(|binding| SubjectOperand {
                direction: role(binding.deciding()),
                holds: held(binding.deciding()),
                binding,
                tokens: None,
            }))
            .collect();
        Ok(Some(ResolvedSpans {
            subjects,
            relation,
            binding_spans,
            values: values.into_iter().collect(),
            head,
            class,
            class_spans,
            bound: occupied & !unjoined,
            stopped,
        }))
    }

    /// Each of `operands` that holds others of them under `brain:holds` by a
    /// claim live at the read instant, with the operands it holds in cue
    /// order. One holdings read per operand, and none for a cue binding
    /// fewer than two; or what stopped the reads.
    fn holdings(
        &self,
        operands: &[EntityId],
        budget: &mut InventoryBudget,
    ) -> Result<Held, InventoryLookupError> {
        let mut holdings = Vec::new();
        if operands.len() < 2 {
            return Ok(Held::Read(holdings));
        }
        for &holder in operands {
            if past(self.deadline) {
                return Ok(Held::Stopped(SlotStop::Deadline));
            }
            let stored = match self.input.inventory.holdings(holder, self.input.at, budget) {
                Err(InventoryLookupError::Exhausted) => {
                    return Ok(Held::Stopped(SlotStop::WorkLimit))
                }
                found => found?,
            };
            let held: Vec<EntityId> = operands
                .iter()
                .filter(|operand| **operand != holder && stored.contains(operand))
                .copied()
                .collect();
            if !held.is_empty() {
                holdings.push((holder, held));
            }
        }
        Ok(Held::Read(holdings))
    }

    /// Keep each relation span whose senses the space links to one of
    /// `operands` by a live claim, with only the senses that join, the end
    /// the operand holds, and the kinds of value those claims hold opposite
    /// the operand. One link lookup per span and operand. A span no live
    /// claim joins to an operand still joins the senses under which a current
    /// claim holds an end the cue states: a bound operand, or a literal whose
    /// every word the cue writes outside `subject_words` and the span itself;
    /// one index read per sense. A span that no claim joins is no key: its
    /// words, as a word mask, are values the cue presupposes, never a class;
    /// a span that names senses may continue a chain. A span joined to an
    /// operand may also start it, using the senses found at the anchor.
    fn join(
        &self,
        matches: Vec<CueMatch<PredicateId>>,
        operands: &[EntityId],
        subject_words: u64,
        budget: &mut InventoryBudget,
    ) -> Result<Joined, InventoryLookupError> {
        let inventory = self.input.inventory;
        let mut join = Join::default();
        for (tokens, found) in matches {
            let senses = match found {
                SlotResolution::Unknown => Vec::new(),
                SlotResolution::Resolved(sense) => vec![sense],
                SlotResolution::Ambiguous(senses) => senses,
            };
            let mut joined = BTreeSet::new();
            let mut endpoint_roles = Vec::new();
            let mut stated_texts = Vec::new();
            let mut unresolved_text = false;
            let mut ends: Option<StepEnds> = None;
            for &operand in operands {
                if senses.is_empty() {
                    break;
                }
                if past(self.deadline) {
                    return Ok(Joined::Stopped(SlotStop::Deadline));
                }
                let links = match inventory.relation_links(&senses, operand, self.input.at, budget)
                {
                    Err(InventoryLookupError::Exhausted) => {
                        return Ok(Joined::Stopped(SlotStop::WorkLimit))
                    }
                    found => found?,
                };
                for link in links {
                    if senses.contains(&link.predicate()) {
                        joined.insert(link.predicate());
                        let end = match link.end() {
                            LinkEnd::Subject => StepEnds::Subject,
                            LinkEnd::Object => StepEnds::Object,
                        };
                        ends = Some(ends.map_or(end, |ends| ends.union(end)));
                        join.hold(operand, end);
                        let entity_endpoint = link
                            .values()
                            .iter()
                            .any(|value| matches!(value, StoredValue::Entity(_)));
                        endpoint_roles.push(EndpointRole::new(
                            operand,
                            link.predicate(),
                            link.end(),
                            entity_endpoint,
                        ));
                        join.values.extend(link.values().iter().cloned());
                    }
                }
            }
            let anchored = !joined.is_empty();
            if !anchored && !senses.is_empty() {
                if past(self.deadline) {
                    return Ok(Joined::Stopped(SlotStop::Deadline));
                }
                let span_words = mask(&tokens);
                let words: BTreeSet<String> = (0..self.cue.tokens.len())
                    .filter(|&position| (subject_words | span_words) & bit(position) == 0)
                    .filter_map(|position| self.cue.word(position))
                    .filter(|word| !word.is_empty())
                    .map(str::to_owned)
                    .collect();
                let cue = CueStatement::new(operands, &words);
                let links = match inventory.stated_links(&senses, cue, self.input.at, budget) {
                    Err(InventoryLookupError::Exhausted) => {
                        return Ok(Joined::Stopped(SlotStop::WorkLimit))
                    }
                    found => found?,
                };
                for link in links {
                    if senses.contains(&link.predicate()) {
                        joined.insert(link.predicate());
                        match link.stated_text() {
                            StatedText::Exact(text) => {
                                stated_texts.push((link.predicate(), text.clone()))
                            }
                            StatedText::Unresolved => unresolved_text = true,
                            StatedText::Absent => {}
                        }
                        let end = match link.end() {
                            LinkEnd::Subject => StepEnds::Subject,
                            LinkEnd::Object => StepEnds::Object,
                        };
                        ends = Some(ends.map_or(end, |ends| ends.union(end)));
                        join.values.extend(link.values().iter().cloned());
                    }
                }
            }
            if !senses.is_empty() {
                join.binding_spans.push(BoundSpan::new(
                    tokens.start,
                    senses.clone(),
                    endpoint_roles,
                    stated_texts,
                    unresolved_text,
                ));
            }
            match ends {
                Some(ends) if !joined.is_empty() => {
                    let joined: Vec<_> = joined.into_iter().collect();
                    join.spans.push(RelationSpan {
                        tokens,
                        senses: joined,
                        named: senses.len(),
                        ends,
                    });
                }
                _ => {
                    join.unjoined |= mask(&tokens);
                }
            }
        }
        Ok(Joined::Spans(join))
    }
}

/// The live in-space entities `text` names, resolved as a cue's subjects are:
/// the longest spans of at most four words, without overlap, that name
/// exactly one entity. A span keeps the punctuation inside it and drops the
/// punctuation around it, so `A. Johnson?` names `A. Johnson`. `local` names
/// entities the inventory does not hold yet; a local name answers first. At
/// most [`MAX_OPERANDS`] entities, in text order. A text past the cue bounds
/// names none.
pub fn text_subjects(
    inventory: &ScopedRecallInventory<'_>,
    text: &str,
    local: &[(&str, EntityId)],
    deadline: Instant,
) -> Result<Vec<EntityId>, InventoryLookupError> {
    let Some(spans) = CueSpans::new(text) else {
        return Ok(Vec::new());
    };
    let local: Vec<(String, EntityId)> = local
        .iter()
        .map(|(name, entity)| (fold_name(trim_outer(name)), *entity))
        .collect();
    let mut budget = InventoryBudget::new(MAX_SPAN_BYTES, INVENTORY_PROBES, INVENTORY_CANDIDATES);
    let mut occupied = 0;
    let found = spans.find(&mut occupied, deadline, |span| {
        let span = trim_outer(span);
        let named: BTreeSet<EntityId> = local
            .iter()
            .filter(|(name, _)| name == span)
            .map(|(_, entity)| *entity)
            .collect();
        match named.len() {
            0 => inventory.lookup_subjects(span, &mut budget),
            1 => Ok(InventoryMatch::Unique(
                named.into_iter().next().expect("one local entity"),
            )),
            _ => Ok(InventoryMatch::Ambiguous(named.into_iter().collect())),
        }
    })?;
    if found.stop.is_some() {
        return Err(InventoryLookupError::Exhausted);
    }
    let mut entities = Vec::new();
    for (_, slot) in found.matches {
        if let SlotResolution::Resolved(entity) = slot {
            if !entities.contains(&entity) {
                entities.push(entity);
            }
        }
        if entities.len() == MAX_OPERANDS {
            break;
        }
    }
    Ok(entities)
}

/// Where a cue spells a relation label: the first run of at most
/// [`MAX_SPAN_TOKENS`] of its words that reads as the label — a schema name,
/// an open predicate's without its sense digest — each word folded and
/// without the punctuation around it, underscores and hyphens reading as
/// spaces on both sides, as a cue's relation is looked up. "What class did
/// Coravine sign up for?" spells `sign_up_for` over its words 4..7.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpelledRelation {
    tokens: Range<usize>,
}

impl SpelledRelation {
    /// The run of `label` in `cue`; `None` when the cue does not spell it or
    /// is past the cue bounds.
    #[must_use]
    pub fn find(cue: &str, label: &str) -> Option<Self> {
        let label = fold_name(&label.replace(['_', '-'], " "));
        let wanted: Vec<&str> = word_ranges(&label).map(|word| &label[word]).collect();
        if wanted.is_empty() || wanted.len() > MAX_SPAN_TOKENS {
            return None;
        }
        let cue = CueSpans::new(cue)?;
        let parts: Vec<(&str, usize)> = (0..cue.tokens.len())
            .filter_map(|position| cue.word(position).map(|word| (word, position)))
            .flat_map(|(word, position)| {
                word.split(['_', '-'])
                    .map(trim_outer)
                    .filter(|part| !part.is_empty())
                    .map(move |part| (part, position))
            })
            .collect();
        let tokens = parts.windows(wanted.len()).find_map(|run| {
            run.iter()
                .zip(&wanted)
                .all(|((part, _), wanted)| part == wanted)
                .then(|| run[0].1..run[run.len() - 1].1 + 1)
        })?;
        Some(Self { tokens })
    }

    /// Zero-based cue words of the run.
    #[must_use]
    pub fn tokens(&self) -> &Range<usize> {
        &self.tokens
    }
}

/// `span` as the space's lexical analyzer folds its words, so an inflected
/// answer type ("tournaments") is looked up as the label it inflects
/// ("tournament"). `None` when the analyzer leaves the span as it is.
fn folded_label(span: &str) -> Option<String> {
    let folded = LexicalFold.fold(span);
    (!folded.is_empty() && folded != span).then_some(folded)
}

fn trim_outer(span: &str) -> &str {
    span.trim_matches(|ch: char| !ch.is_alphanumeric())
}

/// The spellings `span` holds when cut where a run of letters or digits
/// meets a character that is neither one nor a space, dropping text that
/// holds no space and overlaps at most one of its segmentation words
/// (UAX #29): "jivara's" → "jivara", "s"; "l'adn" → "adn", "l". A name the
/// cue joins to other characters names the entity it spells, in any script,
/// and a span never binds by dropping a word the cue writes apart from it.
/// Longest first; among equals, the earlier cut.
fn joined_spellings(span: &str) -> Vec<&str> {
    let words: Vec<Range<usize>> = word_ranges(span).collect();
    let joined = |word: char, other: char| {
        word.is_alphanumeric() && !other.is_alphanumeric() && !other.is_whitespace()
    };
    let droppable = |dropped: Range<usize>| {
        !span[dropped.clone()].contains(char::is_whitespace)
            && words
                .iter()
                .filter(|word| word.start < dropped.end && dropped.start < word.end)
                .count()
                <= 1
    };
    let mut spellings = Vec::new();
    let mut before: Option<char> = None;
    for (at, character) in span.char_indices() {
        if let Some(before) = before {
            if joined(before, character) && droppable(at..span.len()) {
                spellings.push(&span[..at]);
            }
            if joined(character, before) && droppable(0..at) {
                spellings.push(&span[at..]);
            }
        }
        before = Some(character);
    }
    spellings.sort_by_key(|spelling| std::cmp::Reverse(spelling.len()));
    spellings
}

/// Each bound operand holding others of them, with the operands it holds;
/// or what stopped the holdings reads.
enum Held {
    Read(Vec<(EntityId, Vec<EntityId>)>),
    Stopped(SlotStop),
}

/// The relation spans a stored claim joins, the kinds of value those claims
/// hold and the word mask of the spans none joins; or what stopped the join.
enum Joined {
    Spans(Join),
    Stopped(SlotStop),
}

/// The relation spans of one cue sorted by whether a stored claim joins them
/// to a bound operand.
#[derive(Default)]
struct Join {
    /// The joined spans, in cue order.
    spans: Vec<RelationSpan>,
    binding_spans: Vec<BoundSpan>,
    /// The kinds of value the joining claims hold opposite the operands.
    values: BTreeSet<StoredValue>,
    /// The unjoined spans' words, as a word mask.
    unjoined: u64,
    /// Per bound operand, the ends it holds in the joining claims.
    operand_ends: Vec<(EntityId, StepEnds)>,
}

impl Join {
    /// The traversal the stored claims give `entity`: the end it holds in
    /// every joining claim, both ends when it holds each in some; `None`
    /// when no joining claim holds it.
    fn direction(&self, entity: EntityId) -> Option<TraversalDirection> {
        self.operand_ends
            .iter()
            .find(|(operand, _)| *operand == entity)
            .map(|(_, ends)| match ends {
                StepEnds::Subject => TraversalDirection::Outgoing,
                StepEnds::Object => TraversalDirection::Incoming,
                StepEnds::Either => TraversalDirection::Both,
            })
    }

    fn hold(&mut self, entity: EntityId, end: StepEnds) {
        match self
            .operand_ends
            .iter_mut()
            .find(|(operand, _)| *operand == entity)
        {
            Some((_, ends)) => *ends = ends.union(end),
            None => self.operand_ends.push((entity, end)),
        }
    }
}

struct ResolvedSpans {
    subjects: Vec<SubjectOperand>,
    relation: Option<RelationSlot>,
    binding_spans: Vec<BoundSpan>,
    values: Vec<StoredValue>,
    head: Option<Range<usize>>,
    class: SlotResolution<AnswerTypeCandidate>,
    class_spans: Vec<SlotResolution<AnswerTypeCandidate>>,
    /// The words a slot bound, as a word mask.
    bound: u64,
    stopped: Option<(SlotStage, SlotStop)>,
}

/// The spans one binding stage matched, and what stopped it early.
struct StageMatches<T> {
    matches: Vec<CueMatch<T>>,
    stop: Option<SlotStop>,
}

/// The subject spans the subject stage matched, each with its binding, and
/// what stopped it early.
struct SubjectSpans {
    matches: Vec<(Range<usize>, SubjectBinding)>,
    stop: Option<SlotStop>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CueSpans {
    text: String,
    tokens: Vec<Range<usize>>,
}

type CueMatch<T> = (Range<usize>, SlotResolution<T>);

impl CueSpans {
    /// Spans over the words of `cue` folded, at most [`MAX_CUE_TOKENS`]
    /// words, cut by Unicode word segmentation (UAX #29) so a cue written
    /// without spaces has the same words as its spaced form. A span keeps the
    /// punctuation inside it and is looked up without the punctuation around
    /// it, so `K. Priya?` names `K. Priya`.
    fn new(cue: &str) -> Option<Self> {
        if cue.len() > MAX_CUE_BYTES {
            return None;
        }
        let text = fold_name(cue);
        let tokens: Vec<Range<usize>> = word_ranges(&text).collect();
        (tokens.len() <= MAX_CUE_TOKENS).then_some(Self { text, tokens })
    }

    /// Whether the span over words `start..end` crosses more than
    /// [`MAX_SPAN_GAPS`] separations between adjacent words.
    fn too_spread(&self, start: usize, end: usize) -> bool {
        self.tokens[start..end]
            .windows(2)
            .filter(|pair| pair[0].end != pair[1].start)
            .count()
            > MAX_SPAN_GAPS
    }

    /// The longest free spans that name something, longest first, at most
    /// [`MAX_SPAN_TOKENS`] words and [`MAX_SPAN_GAPS`] separations each. A
    /// span longer than [`MAX_SPAN_BYTES`] names nothing. Stops at the first lookup the allowance refuses or once
    /// the deadline passes, keeping the spans matched before it.
    fn find<T>(
        &self,
        occupied: &mut u64,
        deadline: Instant,
        mut lookup: impl FnMut(&str) -> Result<InventoryMatch<T>, InventoryLookupError>,
    ) -> Result<StageMatches<T>, InventoryLookupError> {
        let mut matches = Vec::new();
        let mut stop = None;
        'spans: for len in (1..=self.tokens.len().min(MAX_SPAN_TOKENS)).rev() {
            for start in 0..=self.tokens.len() - len {
                let end = start + len;
                let words = mask(&(start..end));
                if *occupied & words != 0 || self.too_spread(start, end) {
                    continue;
                }
                if past(deadline) {
                    stop = Some(SlotStop::Deadline);
                    break 'spans;
                }
                let span =
                    trim_outer(&self.text[self.tokens[start].start..self.tokens[end - 1].end]);
                if span.len() > MAX_SPAN_BYTES {
                    continue;
                }
                let slot = match lookup(span) {
                    Ok(InventoryMatch::Exhausted) | Err(InventoryLookupError::Exhausted) => {
                        stop = Some(SlotStop::WorkLimit);
                        break 'spans;
                    }
                    Ok(found) => into_slot(found),
                    Err(error) => return Err(error),
                };
                if !matches!(slot, SlotResolution::Unknown) {
                    *occupied |= words;
                    matches.push((start..end, slot));
                }
            }
        }
        matches.sort_unstable_by_key(|(tokens, _)| tokens.start);
        Ok(StageMatches { matches, stop })
    }

    /// The words over `tokens` without the punctuation around them, as
    /// [`Self::find`] looks a span up.
    fn span(&self, tokens: &Range<usize>) -> Option<&str> {
        let first = self.tokens.get(tokens.start)?;
        let last = self.tokens.get(tokens.end.checked_sub(1)?)?;
        self.text.get(first.start..last.end).map(trim_outer)
    }

    /// The words outside the `bound` word mask as the space's lexical
    /// analyzer folds them, once each, in cue order. Each run of adjacent
    /// unbound words is analyzed as one text, so an unspaced run is cut the
    /// way the lexical index cut the stored text.
    fn terms_outside(&self, bound: u64) -> Vec<String> {
        let mut terms: Vec<String> = Vec::new();
        let mut position = 0;
        while position < self.tokens.len() {
            if bound & bit(position) != 0 {
                position += 1;
                continue;
            }
            let start = position;
            while position < self.tokens.len() && bound & bit(position) == 0 {
                position += 1;
            }
            for term in lexical_terms(self.span(&(start..position)).unwrap_or_default()) {
                if !terms.contains(&term) {
                    terms.push(term);
                }
            }
        }
        terms
    }

    fn word(&self, position: usize) -> Option<&str> {
        self.tokens
            .get(position)
            .map(|span| trim_outer(&self.text[span.clone()]))
    }
}

fn past(deadline: Instant) -> bool {
    Instant::now() >= deadline
}

/// An exhausted lookup supplies no candidate, so it reads as unknown.
/// The bit of the word at `position`; none past the mask's width.
fn bit(position: usize) -> u64 {
    1_u64.checked_shl(position as u32).unwrap_or(0)
}

/// The mask of the words over `tokens`.
fn mask(tokens: &Range<usize>) -> u64 {
    tokens
        .clone()
        .fold(0, |mask, position| mask | bit(position))
}

fn merge_slots<T: Copy + Ord>(matches: &[CueMatch<T>]) -> SlotResolution<T> {
    let mut values = BTreeSet::new();
    for (_, slot) in matches {
        match slot {
            SlotResolution::Resolved(value) => {
                values.insert(*value);
            }
            SlotResolution::Ambiguous(candidates) => values.extend(candidates.iter().copied()),
            SlotResolution::Unknown => {}
        }
    }
    match values.len() {
        0 => SlotResolution::Unknown,
        1 => SlotResolution::Resolved(values.into_iter().next().expect("one exact slot value")),
        _ => SlotResolution::Ambiguous(values.into_iter().collect()),
    }
}

fn into_slot<T>(found: InventoryMatch<T>) -> SlotResolution<T> {
    match found {
        InventoryMatch::Unknown | InventoryMatch::Exhausted => SlotResolution::Unknown,
        InventoryMatch::Unique(value) => SlotResolution::Resolved(value),
        InventoryMatch::Ambiguous(values) => SlotResolution::Ambiguous(values),
    }
}

#[cfg(test)]
#[path = "slots_stated_tests.rs"]
mod stated_tests;

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use std::time::{Duration, Instant};

    use super::{
        folded_label, joined_spellings, AnswerTypeCandidate, EntityStanding, InventoryBudget,
        InventoryLookupError, InventoryMatch, LabelFold, LexicalFold, NamedEntity, ReadInstant,
        RecallSlotInput, RecallSlotStatus, RecallTimeConstraint, SlotBindingPlan, SlotInventory,
        SlotRequest, SlotResolution, SlotStage, SlotStop, SpelledRelation, SubjectBinding,
        SubjectOperand, TraversalDirection, INVENTORY_CANDIDATES, INVENTORY_PROBES,
    };
    use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};
    use brain_core::{EntityId, PredicateId, SpaceId};
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use uuid::Uuid;

    const VELK: EntityId = EntityId::from_bytes([2; 16]);
    const JIVARA: EntityId = EntityId::from_bytes([3; 16]);
    const SIGN_UP_FOR: u32 = 9;
    const LONG_CUE: &str = "Considering everything Velk told Jivara over those months, what kind \
                            of class did he finally sign up for last spring?";

    /// An inventory of two people and one relation label, whose relation
    /// lookup charges `probes_per_relation_span` probes for every span.
    struct Inventory {
        probes_per_relation_span: usize,
    }

    impl SlotInventory for Inventory {
        fn standing(
            &self,
            _entity: EntityId,
            _budget: &mut InventoryBudget,
        ) -> Result<EntityStanding, InventoryLookupError> {
            Ok(EntityStanding::Confirmed)
        }

        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "velk" => InventoryMatch::Unique(VELK),
                "jivara" => InventoryMatch::Unique(JIVARA),
                _ => InventoryMatch::Unknown,
            })
        }

        fn relations(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
            for _ in 0..self.probes_per_relation_span {
                budget.probe()?;
            }
            Ok(match span {
                "sign up for" => InventoryMatch::Unique(PredicateId::from(SIGN_UP_FOR)),
                _ => InventoryMatch::Unknown,
            })
        }

        fn relation_links(
            &self,
            senses: &[PredicateId],
            _entity: EntityId,
            _at: brain_metadata::ReadInstant,
            budget: &mut InventoryBudget,
        ) -> Result<Vec<super::RelationLink>, InventoryLookupError> {
            budget.probe()?;
            Ok(senses
                .iter()
                .map(|sense| super::RelationLink::new(*sense, super::LinkEnd::Subject, Vec::new()))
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

    fn bound_cue(cue: &str) -> BoundQuery {
        BoundQuery::new(
            scope(),
            Some(cue),
            None,
            RowPredicateSummary::Unfiltered,
            10,
            Instant::now() + Duration::from_secs(60),
        )
        .expect("valid bound query")
    }

    fn bind(inventory: &dyn SlotInventory, cue: &str) -> super::RecallSlots {
        let bound = bound_cue(cue);
        RecallSlotInput::new(
            scope(),
            inventory,
            cue,
            brain_metadata::ReadInstant::at_unix_nanos(1),
        )
        .resolve(&bound)
        .expect("binding reads no storage")
    }

    fn subjects(slots: &super::RecallSlots) -> Vec<Option<EntityId>> {
        slots
            .subjects()
            .iter()
            .map(|operand| operand.entity().resolved().copied())
            .collect()
    }

    #[test]
    fn a_cue_naming_a_modality_label_binds_the_modality_slot_beside_its_subjects() {
        let inventory = Inventory {
            probes_per_relation_span: 1,
        };
        // Retail: an endorsement cue.
        let recommended = bind(&inventory, "What was recommended to Velk?");
        assert_eq!(
            recommended.modality().modalities(),
            &[brain_core::ClaimModality::Recommended]
        );
        assert_eq!(subjects(&recommended), vec![Some(VELK)]);
        // Clinical: an intent cue.
        let intended = bind(&inventory, "What does Jivara intend to start next week?");
        assert_eq!(
            intended.modality().modalities(),
            &[brain_core::ClaimModality::Intended]
        );
        assert_eq!(subjects(&intended), vec![Some(JIVARA)]);
        // A cue without a modality word binds none and keeps its subjects.
        let plain = bind(&inventory, LONG_CUE);
        assert!(!plain.modality().is_bound());
        assert_eq!(subjects(&plain), vec![Some(VELK), Some(JIVARA)]);
        assert!(
            !super::RecallSlots::unbound(RowPredicateSummary::Unfiltered)
                .modality()
                .is_bound()
        );
    }

    #[test]
    fn binding_until_a_passed_instant_stops_before_any_probe() {
        let inventory = Inventory {
            probes_per_relation_span: 1,
        };
        let cue = "Velk";
        let bound = bound_cue(cue);
        let input = RecallSlotInput::new(
            bound.scope(),
            &inventory,
            cue,
            ReadInstant::at_unix_nanos(1),
        );

        let complete = input.resolve(&bound).unwrap();
        assert_eq!(complete.status(), RecallSlotStatus::Complete);
        assert_eq!(subjects(&complete), vec![Some(VELK)]);

        let partial = input.resolve_until(&bound, Instant::now()).unwrap();
        assert_eq!(
            partial.status(),
            RecallSlotStatus::Partial {
                stage: SlotStage::Subjects,
                stop: SlotStop::Deadline,
            }
        );
        assert_eq!(partial.probes_used(), 0);
        assert!(partial.subjects().is_empty());
    }

    #[test]
    fn a_slot_request_binds_exactly_as_the_input_it_describes() {
        let scope = scope();
        let cue = "What class did he sign up for?";
        let hint = "velk";
        let at = ReadInstant::at_unix_nanos(1);
        let bound = BoundQuery::new(
            scope,
            Some(cue),
            None,
            RowPredicateSummary::Unfiltered,
            10,
            Instant::now() + Duration::from_secs(60),
        )
        .expect("valid bound query");
        let inventory = Inventory {
            probes_per_relation_span: 2,
        };
        let request = SlotRequest::new(scope, cue, at);
        assert_eq!(request.subject_hint(), "");
        assert_eq!(request.time(), RecallTimeConstraint::default());
        let request = request.with_subject_hint(hint);
        let time = RecallTimeConstraint {
            event_from_unix_nanos: Some(2),
            record_as_of_unix_nanos: Some(3),
        };
        let input = RecallSlotInput::new(scope, &inventory, cue, at).with_subject_hint(hint);

        let slots = RecallSlotInput::from_request(&request, &inventory)
            .resolve(&bound)
            .unwrap();
        assert_eq!(slots, input.resolve(&bound).unwrap());
        assert_eq!(slots.status(), RecallSlotStatus::Complete);
        assert_eq!(subjects(&slots), [Some(VELK)]);
        assert_eq!(
            slots.relation().map(super::RelationSlot::senses),
            Some(&[PredicateId::from(SIGN_UP_FOR)][..])
        );

        let request = request.with_time(time);
        let slots = RecallSlotInput::from_request(&request, &inventory)
            .resolve(&bound)
            .unwrap();
        assert_eq!(slots, input.with_time(time).resolve(&bound).unwrap());
        assert_eq!(slots.time(), &SlotResolution::Resolved(time));
    }

    #[test]
    fn a_binding_plan_without_a_cue_charges_no_inventory() {
        let no_cue = SlotBindingPlan::NoCue;
        assert_eq!(no_cue.probes(), 0);
        assert_eq!(no_cue.candidates(), 0);
        assert_eq!(no_cue.request(), None);
        assert_eq!(no_cue.estimate(), None);

        let request = SlotRequest::new(scope(), LONG_CUE, ReadInstant::at_unix_nanos(1));
        let estimate = Duration::from_micros(800);
        let unbound = SlotBindingPlan::unbound(request.clone(), Some(estimate));
        assert_eq!(unbound.probes(), INVENTORY_PROBES);
        assert_eq!(unbound.candidates(), INVENTORY_CANDIDATES);
        assert_eq!(unbound.request(), Some(&request));
        assert_eq!(unbound.estimate(), Some(estimate));
    }

    #[test]
    fn a_long_question_binds_its_subjects_and_relation_when_each_span_costs_a_few_probes() {
        let slots = bind(
            &Inventory {
                probes_per_relation_span: 2,
            },
            LONG_CUE,
        );
        assert_eq!(slots.status(), RecallSlotStatus::Complete);
        assert_eq!(subjects(&slots), [Some(VELK), Some(JIVARA)]);
        assert_eq!(
            slots.relation().map(super::RelationSlot::senses),
            Some(&[PredicateId::from(SIGN_UP_FOR)][..])
        );
        assert!(slots.probes_used() < 400, "{} probes", slots.probes_used());
    }

    #[test]
    fn a_relation_lookup_that_exhausts_the_allowance_keeps_the_subjects_already_bound() {
        // One probe per coined label per span, as a scan of 400 labels charges.
        let slots = bind(
            &Inventory {
                probes_per_relation_span: 400,
            },
            LONG_CUE,
        );
        assert_eq!(
            slots.status(),
            RecallSlotStatus::Partial {
                stage: SlotStage::Relation,
                stop: SlotStop::WorkLimit,
            }
        );
        assert_eq!(subjects(&slots), [Some(VELK), Some(JIVARA)]);
        assert_eq!(slots.relation(), None);
        assert_eq!(slots.answer_type(), &SlotResolution::Unknown);
        assert_eq!(slots.probes_used(), INVENTORY_PROBES);
        assert!(!slots.has_structured_match());
        assert!(slots
            .unresolved_slots()
            .is_some_and(|missing| missing.relation() && !missing.subject()));
    }

    #[test]
    fn an_inflected_answer_type_is_looked_up_as_the_label_it_inflects() {
        assert_eq!(folded_label("tournaments").as_deref(), Some("tournament"));
        assert_eq!(folded_label("board games").as_deref(), Some("board game"));
        assert_eq!(folded_label("tournament"), None);
        assert_eq!(folded_label("dog"), None);
    }

    #[test]
    fn the_lexical_class_fold_meets_a_plural_with_the_class_it_inflects_and_no_other() {
        let fold = |label: &str| LexicalFold.fold(label);
        for (plural, class) in [
            ("parties", "party"),
            ("paintings", "painting"),
            ("tournaments", "tournament"),
            ("board games", "board game"),
        ] {
            assert_eq!(fold(plural), fold(class), "{plural} / {class}");
        }
        assert_ne!(
            fold("party"),
            "party",
            "the class's stem differs from its spelling"
        );
        assert_ne!(fold("parties"), fold("part"));
        assert_ne!(fold("parts"), fold("party"));
    }

    /// One person and the classes `classes`, looked up as spelled and, folded
    /// by the lexical analyzer on both sides, as the store's inventory does.
    struct ClassInventory {
        classes: &'static [(&'static str, u32)],
    }

    impl ClassInventory {
        fn found(ids: Vec<u32>) -> InventoryMatch<AnswerTypeCandidate> {
            let mut ids: Vec<_> = ids
                .into_iter()
                .map(|id| AnswerTypeCandidate::EntityType(brain_core::EntityTypeId::from(id)))
                .collect();
            match ids.len() {
                0 => InventoryMatch::Unknown,
                1 => InventoryMatch::Unique(ids.remove(0)),
                _ => InventoryMatch::Ambiguous(ids),
            }
        }
    }

    impl SlotInventory for ClassInventory {
        fn standing(
            &self,
            _entity: EntityId,
            _budget: &mut InventoryBudget,
        ) -> Result<EntityStanding, InventoryLookupError> {
            Ok(EntityStanding::Confirmed)
        }

        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "velk" => InventoryMatch::Unique(VELK),
                _ => InventoryMatch::Unknown,
            })
        }

        fn relations(
            &self,
            _span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
            budget.probe()?;
            Ok(InventoryMatch::Unknown)
        }

        fn relation_links(
            &self,
            senses: &[PredicateId],
            _entity: EntityId,
            _at: brain_metadata::ReadInstant,
            budget: &mut InventoryBudget,
        ) -> Result<Vec<super::RelationLink>, InventoryLookupError> {
            budget.probe()?;
            Ok(senses
                .iter()
                .map(|sense| super::RelationLink::new(*sense, super::LinkEnd::Subject, Vec::new()))
                .collect())
        }

        fn answer_types(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
            budget.probe()?;
            Ok(Self::found(
                self.classes
                    .iter()
                    .filter(|(label, _)| *label == span)
                    .map(|(_, id)| *id)
                    .collect(),
            ))
        }

        fn folded_answer_types(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
            budget.probe()?;
            let folded = LexicalFold.fold(span);
            Ok(Self::found(
                self.classes
                    .iter()
                    .filter(|(label, _)| LexicalFold.fold(label) == folded)
                    .map(|(_, id)| *id)
                    .collect(),
            ))
        }
    }

    fn class(id: u32) -> SlotResolution<AnswerTypeCandidate> {
        SlotResolution::Resolved(AnswerTypeCandidate::EntityType(
            brain_core::EntityTypeId::from(id),
        ))
    }

    #[test]
    fn a_plural_answer_type_binds_the_class_whose_stem_differs_from_its_spelling() {
        let inventory = ClassInventory {
            classes: &[
                ("party", 1),
                ("painting", 2),
                ("tournament", 3),
                ("part", 4),
            ],
        };
        for (cue, id) in [
            ("Which parties did Velk go to?", 1),
            ("Which paintings did Velk sell?", 2),
            ("Which tournaments did Velk enter?", 3),
            ("Which parts did Velk order?", 4),
        ] {
            assert_eq!(bind(&inventory, cue).answer_type(), &class(id), "{cue}");
        }
    }

    #[test]
    fn a_spelled_class_keeps_its_own_binding_beside_a_class_that_folds_alike() {
        let inventory = ClassInventory {
            classes: &[("painting", 2), ("paint", 5)],
        };
        assert_eq!(
            bind(&inventory, "Which painting did Velk sell?").answer_type(),
            &class(2)
        );
        assert_eq!(
            bind(&inventory, "Which paint did Velk buy?").answer_type(),
            &class(5)
        );
        assert!(matches!(
            bind(&inventory, "Which paintings did Velk sell?").answer_type(),
            SlotResolution::Ambiguous(_)
        ));
    }

    #[test]
    fn a_name_joined_to_other_characters_in_one_word_is_looked_up_by_its_letters() {
        assert_eq!(joined_spellings("jivara's"), ["jivara", "s"]);
        assert_eq!(joined_spellings("jivara’s"), ["jivara", "s"]);
        assert_eq!(joined_spellings("l'adn"), ["adn", "l"]);
        assert_eq!(joined_spellings("route 66's"), ["route 66"]);
        assert_eq!(
            joined_spellings("o'brien's"),
            ["brien's", "o'brien", "o", "s"]
        );
        // A cut never drops a whole word.
        assert_eq!(joined_spellings("velk's dog"), ["s dog"]);
        assert!(joined_spellings("velk, jivara").is_empty());
        assert!(joined_spellings("jivara").is_empty());
        assert!(joined_spellings("the smiths house").is_empty());
    }

    const FERRETS: EntityId = EntityId::from_bytes([9; 16]);
    const POSSESSIVE_CUES: [&str; 3] = [
        "What do Jivara's ferrets eat?",
        "¿Qué comen las mascotas de Jivara?",
        "ジヴァーラの鼬は何を食べますか？",
    ];

    /// Jivara, Velk and the ferrets, spelled in three languages, with the
    /// `brain:holds` claims `held` stores, or an exhausted allowance at the
    /// holdings read when `exhausted`.
    struct Holdings {
        held: &'static [(EntityId, EntityId)],
        exhausted: bool,
    }

    impl SlotInventory for Holdings {
        fn standing(
            &self,
            _entity: EntityId,
            _budget: &mut InventoryBudget,
        ) -> Result<EntityStanding, InventoryLookupError> {
            Ok(EntityStanding::Confirmed)
        }

        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "jivara" | "ジヴァーラ" => InventoryMatch::Unique(JIVARA),
                "velk" => InventoryMatch::Unique(VELK),
                "ferrets" | "mascotas" | "鼬" => InventoryMatch::Unique(FERRETS),
                _ => InventoryMatch::Unknown,
            })
        }

        fn relations(
            &self,
            _span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
            budget.probe()?;
            Ok(InventoryMatch::Unknown)
        }

        fn relation_links(
            &self,
            _senses: &[PredicateId],
            _entity: EntityId,
            _at: brain_metadata::ReadInstant,
            _budget: &mut InventoryBudget,
        ) -> Result<Vec<super::RelationLink>, InventoryLookupError> {
            Ok(Vec::new())
        }

        fn answer_types(
            &self,
            _span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
            budget.probe()?;
            Ok(InventoryMatch::Unknown)
        }

        fn holdings(
            &self,
            holder: EntityId,
            _at: brain_metadata::ReadInstant,
            budget: &mut InventoryBudget,
        ) -> Result<Vec<EntityId>, InventoryLookupError> {
            if self.exhausted {
                return Err(InventoryLookupError::Exhausted);
            }
            budget.probe()?;
            Ok(self
                .held
                .iter()
                .filter(|(owner, _)| *owner == holder)
                .map(|(_, held)| *held)
                .collect())
        }
    }

    /// Each bound operand with the operands it holds.
    fn possessions(slots: &super::RecallSlots) -> Vec<(Option<EntityId>, Vec<EntityId>)> {
        slots
            .subjects()
            .iter()
            .map(|operand| {
                (
                    operand.entity().resolved().copied(),
                    operand.holds().to_vec(),
                )
            })
            .collect()
    }

    #[test]
    fn a_possessor_is_the_operand_the_space_stores_holding_another_in_each_language() {
        let inventory = Holdings {
            held: &[(JIVARA, FERRETS)],
            exhausted: false,
        };
        for cue in POSSESSIVE_CUES {
            let slots = bind(&inventory, cue);
            let mut bound = possessions(&slots);
            bound.sort();
            let mut expected = vec![(Some(JIVARA), vec![FERRETS]), (Some(FERRETS), Vec::new())];
            expected.sort();
            assert_eq!(bound, expected, "{cue}");
            let possessors: Vec<_> = slots
                .subjects()
                .iter()
                .filter(|operand| operand.is_possessor())
                .map(|operand| operand.entity().resolved().copied())
                .collect();
            assert_eq!(possessors, [Some(JIVARA)], "{cue}");
        }
    }

    #[test]
    fn without_a_stored_holding_between_bound_operands_no_operand_is_a_possessor() {
        // No holding at all, and a holding by someone the cue never binds.
        for held in [&[][..], &[(VELK, FERRETS)][..]] {
            let inventory = Holdings {
                held,
                exhausted: false,
            };
            for cue in POSSESSIVE_CUES {
                let slots = bind(&inventory, cue);
                assert_eq!(slots.subjects().len(), 2, "{cue}");
                assert!(
                    slots
                        .subjects()
                        .iter()
                        .all(|operand| !operand.is_possessor()),
                    "{cue}"
                );
                assert_eq!(slots.status(), RecallSlotStatus::Complete, "{cue}");
            }
        }
        // A cue binding one operand reads no holdings, so a holdings read
        // that would stop never runs.
        let inventory = Holdings {
            held: &[(JIVARA, FERRETS)],
            exhausted: true,
        };
        let slots = bind(&inventory, "What does Jivara eat?");
        assert_eq!(slots.status(), RecallSlotStatus::Complete);
        assert!(!slots.subjects()[0].is_possessor());
    }

    /// Generated names and the `brain:holds` claims stored between them.
    struct NamedSpace {
        names: Vec<(String, EntityId)>,
        held: Vec<(EntityId, EntityId)>,
    }

    impl SlotInventory for NamedSpace {
        fn standing(
            &self,
            _entity: EntityId,
            _budget: &mut InventoryBudget,
        ) -> Result<EntityStanding, InventoryLookupError> {
            Ok(EntityStanding::Confirmed)
        }

        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(self
                .names
                .iter()
                .find(|(name, _)| name == span)
                .map_or(InventoryMatch::Unknown, |(_, id)| {
                    InventoryMatch::Unique(*id)
                }))
        }

        fn relations(
            &self,
            _span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
            budget.probe()?;
            Ok(InventoryMatch::Unknown)
        }

        fn relation_links(
            &self,
            _senses: &[PredicateId],
            _entity: EntityId,
            _at: brain_metadata::ReadInstant,
            _budget: &mut InventoryBudget,
        ) -> Result<Vec<super::RelationLink>, InventoryLookupError> {
            Ok(Vec::new())
        }

        fn answer_types(
            &self,
            _span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
            budget.probe()?;
            Ok(InventoryMatch::Unknown)
        }

        fn holdings(
            &self,
            holder: EntityId,
            _at: brain_metadata::ReadInstant,
            budget: &mut InventoryBudget,
        ) -> Result<Vec<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(self
                .held
                .iter()
                .filter(|(owner, _)| *owner == holder)
                .map(|(_, held)| *held)
                .collect())
        }
    }

    /// Distinct words of one script and how a cue joins them: spaced Latin
    /// letters, or katakana joined by a particle.
    fn cue_words() -> impl proptest::strategy::Strategy<Value = (Vec<String>, &'static str)> {
        use proptest::prelude::*;
        prop_oneof![
            (
                proptest::collection::hash_set("[a-zàâçéèêëîïôûùüÿñ]{3,8}", 4..8),
                Just(" ")
            ),
            (
                proptest::collection::hash_set("[ァ-ヶ]{2,5}", 4..8),
                Just("の")
            ),
        ]
        .prop_map(|(words, joiner)| (words.into_iter().collect(), joiner))
    }

    proptest::proptest! {
        /// An operand is bound as a possessor of another iff the space
        /// stores it holding that operand: the cue's word order, its script,
        /// a clitic joined to the name and the words between never change
        /// the binding.
        #[test]
        fn a_possessor_is_bound_iff_a_stored_holding_links_two_bound_operands(
            (words, joiner) in cue_words(),
            stored in 0_u8..4,
            clitic in proptest::prelude::any::<bool>(),
            order in proptest::prelude::any::<u64>(),
        ) {
            let (owner, thing, other) = (
                EntityId::from_bytes([31; 16]),
                EntityId::from_bytes([32; 16]),
                EntityId::from_bytes([33; 16]),
            );
            let held = match stored {
                0 => Vec::new(),
                1 => vec![(owner, thing)],
                2 => vec![(thing, owner)],
                _ => vec![(other, thing)],
            };
            let space = NamedSpace {
                names: vec![(words[0].clone(), owner), (words[1].clone(), thing)],
                held: held.clone(),
            };
            // Every order of the words, the owner's name optionally carrying a
            // joined clitic.
            let mut cue: Vec<String> = words.clone();
            if clitic {
                cue[0].push_str("'s");
            }
            let mut seed = order;
            for index in (1..cue.len()).rev() {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                cue.swap(index, (seed >> 33) as usize % (index + 1));
            }
            let slots = bind(&space, &format!("{}?", cue.join(joiner)));
            let holds = |entity: EntityId| -> Vec<EntityId> {
                slots
                    .subjects()
                    .iter()
                    .find(|operand| operand.entity().resolved() == Some(&entity))
                    .map(|operand| operand.holds().to_vec())
                    .unwrap_or_else(|| panic!("{entity:?} is bound in {cue:?}"))
            };
            let expected = |from: EntityId, to: EntityId| -> Vec<EntityId> {
                if held.contains(&(from, to)) { vec![to] } else { Vec::new() }
            };
            proptest::prop_assert_eq!(holds(owner), expected(owner, thing));
            proptest::prop_assert_eq!(holds(thing), expected(thing, owner));
        }
    }

    #[test]
    fn a_holdings_read_the_allowance_stops_keeps_every_other_slot_and_names_no_possessor() {
        let inventory = Holdings {
            held: &[(JIVARA, FERRETS)],
            exhausted: true,
        };
        let slots = bind(&inventory, POSSESSIVE_CUES[0]);
        assert_eq!(
            slots.status(),
            RecallSlotStatus::Partial {
                stage: SlotStage::Holdings,
                stop: SlotStop::WorkLimit,
            }
        );
        assert_eq!(slots.subjects().len(), 2);
        assert!(slots
            .subjects()
            .iter()
            .all(|operand| !operand.is_possessor()));
    }

    #[test]
    fn an_operand_spells_the_cue_words_it_spans() {
        let cue = "What genre is Jivara's first booklet?";
        assert_eq!(operand(3..4).spelling(cue).as_deref(), Some("jivara's"));
        assert_eq!(
            operand(4..6).spelling(cue).as_deref(),
            Some("first booklet")
        );
        assert_eq!(operand(6..7).spelling(cue), None);
    }

    fn operand(tokens: Range<usize>) -> SubjectOperand {
        SubjectOperand {
            binding: SubjectBinding::of(SlotResolution::Resolved(NamedEntity::new(
                EntityId::from_bytes([1; 16]),
                EntityStanding::Confirmed,
            ))),
            tokens: Some(tokens),
            direction: None,
            holds: Vec::new(),
        }
    }

    #[test]
    fn a_cue_spells_a_schema_name_as_a_run_of_its_words() {
        let spelled = |cue, label| SpelledRelation::find(cue, label).is_some();
        assert!(spelled(
            "What class did Coravine sign up for?",
            "sign_up_for"
        ));
        assert!(spelled("Who is Ana's co-founder?", "co-founder"));
        assert!(spelled("Who is Ana's co founder?", "co-founder"));
        assert!(!spelled(
            "What class did Coravine sign up for?",
            "start_date"
        ));
        assert!(!spelled("Did Coravine sign for it up?", "sign_up_for"));
        assert!(!spelled("What did Coravine bake?", ""));
    }

    #[test]
    fn a_spelled_relation_is_the_run_of_cue_words_it_spans() {
        // did(0) coravine(1) sign(2) up(3) for(4) a(5) weaving(6) class(7)
        let relation =
            SpelledRelation::find("Did Coravine sign up for a weaving class?", "sign_up_for")
                .expect("the cue spells the relation");
        assert_eq!(relation.tokens(), &(2..5));
    }

    const PRIYA: EntityId = EntityId::from_bytes([6; 16]);
    const WEBER: EntityId = EntityId::from_bytes([7; 16]);
    const RECIPE_CLASS: u32 = 44;
    const SERVICE_CLASS: u32 = 43;
    const DRUG_CLASS: u32 = 45;

    const NERIA: EntityId = EntityId::from_bytes([8; 16]);
    const CHESS_OPEN: EntityId = EntityId::from_bytes([9; 16]);
    const BILLING: EntityId = EntityId::from_bytes([10; 16]);
    const METFORMIN: EntityId = EntityId::from_bytes([11; 16]);
    const IBUPROFEN: EntityId = EntityId::from_bytes([12; 16]);
    const BOARD: EntityId = EntityId::from_bytes([13; 16]);
    const TOURNAMENT_CLASS: u32 = 46;
    const PERSON_CLASS: u32 = 1;

    /// What one stored claim holds at its object end.
    #[derive(Clone, Copy)]
    enum Object {
        Entity(EntityId),
        Words,
        Time,
    }

    /// A space whose relations are stored under their base labels, some with
    /// several senses, and whose claims join some senses to the people asked
    /// about: a chat about games, a deploy log, a clinical note, and a German
    /// note about prescriptions. Relations are found as spelled, folded by the
    /// lexical analyzer, or by the words a source wrote for them ("won").
    struct Vocabulary;

    impl Vocabulary {
        const CLASSES: [(&'static str, u32); 4] = [
            ("recipe", RECIPE_CLASS),
            ("service", SERVICE_CLASS),
            ("medikament", DRUG_CLASS),
            ("drug", DRUG_CLASS),
        ];

        const LABELS: [(&'static str, &'static [u32]); 12] = [
            ("win", &[11, 12]),
            ("make", &[21, 22, 23]),
            ("deploy", &[51]),
            ("cook", &[61]),
            ("play", &[81]),
            ("have", &[91, 92]),
            ("with", &[93]),
            ("prescribe", &[71]),
            ("verschrieben", &[101]),
            ("処方された", &[71]),
            // The words a source wrote for `win`.
            ("won", &[11]),
            ("merge", &[52]),
        ];

        /// (subject, sense, object) of every stored claim.
        const CLAIMS: [(EntityId, u32, Object); 13] = [
            (VELK, 11, Object::Entity(CHESS_OPEN)),
            (VELK, 11, Object::Time),
            (VELK, 81, Object::Entity(BOARD)),
            (VELK, 21, Object::Words),
            (VELK, 23, Object::Words),
            (JIVARA, 61, Object::Words),
            (PRIYA, 51, Object::Entity(BILLING)),
            (NERIA, 71, Object::Entity(METFORMIN)),
            (NERIA, 71, Object::Entity(IBUPROFEN)),
            (WEBER, 101, Object::Entity(METFORMIN)),
            // `have` and `with` are stored, never with anyone asked about.
            (BOARD, 91, Object::Words),
            (CHESS_OPEN, 93, Object::Entity(BOARD)),
            (BILLING, 52, Object::Entity(PRIYA)),
        ];

        fn class_of(entity: EntityId) -> super::StoredEntityClass {
            let (class, kind) = match entity {
                CHESS_OPEN => (TOURNAMENT_CLASS, "tournament"),
                BILLING => (SERVICE_CLASS, "service"),
                METFORMIN | IBUPROFEN => (DRUG_CLASS, "drug"),
                VELK | JIVARA | PRIYA | NERIA | WEBER => (PERSON_CLASS, "person"),
                _ => (0, "thing"),
            };
            super::StoredEntityClass::new(brain_core::EntityTypeId::from(class), Some(kind))
        }

        fn found(senses: &[u32]) -> InventoryMatch<PredicateId> {
            let mut ids: Vec<PredicateId> =
                senses.iter().map(|id| PredicateId::from(*id)).collect();
            ids.sort_unstable();
            ids.dedup();
            match ids.len() {
                0 => InventoryMatch::Unknown,
                1 => InventoryMatch::Unique(ids.remove(0)),
                _ => InventoryMatch::Ambiguous(ids),
            }
        }
    }

    impl SlotInventory for Vocabulary {
        fn standing(
            &self,
            _entity: EntityId,
            _budget: &mut InventoryBudget,
        ) -> Result<EntityStanding, InventoryLookupError> {
            Ok(EntityStanding::Confirmed)
        }

        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "velk" => InventoryMatch::Unique(VELK),
                "jivara" => InventoryMatch::Unique(JIVARA),
                "priya" => InventoryMatch::Unique(PRIYA),
                "frau weber" => InventoryMatch::Unique(WEBER),
                "neria" | "ネリア" => InventoryMatch::Unique(NERIA),
                _ => InventoryMatch::Unknown,
            })
        }

        fn relations(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
            budget.probe()?;
            let folded = LexicalFold.fold(span);
            let senses: Vec<u32> = Self::LABELS
                .iter()
                .filter(|(label, _)| *label == span || LexicalFold.fold(label) == folded)
                .flat_map(|(_, senses)| senses.iter().copied())
                .collect();
            Ok(Self::found(&senses))
        }

        fn relation_links(
            &self,
            senses: &[PredicateId],
            entity: EntityId,
            _at: brain_metadata::ReadInstant,
            budget: &mut InventoryBudget,
        ) -> Result<Vec<super::RelationLink>, InventoryLookupError> {
            budget.probe()?;
            let mut links = Vec::new();
            for sense in senses {
                let mut subject_values = Vec::new();
                let mut object_values = Vec::new();
                let (mut as_subject, mut as_object) = (false, false);
                for (subject, claimed, object) in Self::CLAIMS {
                    if PredicateId::from(claimed) != *sense {
                        continue;
                    }
                    if subject == entity {
                        as_subject = true;
                        subject_values.push(match object {
                            Object::Entity(object) => {
                                super::StoredValue::Entity(Self::class_of(object))
                            }
                            Object::Words => super::StoredValue::Literal,
                            Object::Time => super::StoredValue::Time,
                        });
                    }
                    if matches!(object, Object::Entity(object) if object == entity) {
                        as_object = true;
                        object_values.push(super::StoredValue::Entity(Self::class_of(subject)));
                    }
                }
                if as_subject {
                    links.push(super::RelationLink::new(
                        *sense,
                        super::LinkEnd::Subject,
                        subject_values,
                    ));
                }
                if as_object {
                    links.push(super::RelationLink::new(
                        *sense,
                        super::LinkEnd::Object,
                        object_values,
                    ));
                }
            }
            Ok(links)
        }

        fn answer_types(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
            budget.probe()?;
            Ok(
                match Self::CLASSES.iter().find(|(label, _)| *label == span) {
                    Some((_, id)) => InventoryMatch::Unique(AnswerTypeCandidate::EntityType(
                        brain_core::EntityTypeId::from(*id),
                    )),
                    None => InventoryMatch::Unknown,
                },
            )
        }

        fn folded_answer_types(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
            let folded = LexicalFold.fold(span);
            for (label, _) in Self::CLASSES {
                if LexicalFold.fold(label) == folded {
                    return self.answer_types(label, budget);
                }
            }
            budget.probe()?;
            Ok(InventoryMatch::Unknown)
        }
    }

    fn relation(cue: &str) -> Vec<u32> {
        bind(&Vocabulary, cue)
            .relation()
            .map(|relation| relation.senses().iter().map(|id| id.raw()).collect())
            .unwrap_or_default()
    }

    #[test]
    fn an_inflected_verb_binds_the_relation_its_stored_label_folds_with() {
        for (cue, senses) in [
            ("Which services has Priya deployed?", &[51][..]),
            ("Priya deploys the billing service", &[51]),
            ("Jivara cooked dinner for Velk", &[61]),
        ] {
            assert_eq!(relation(cue), senses, "{cue}");
        }
    }

    #[test]
    fn a_verb_no_stored_relation_folds_with_binds_no_relation() {
        for cue in ["Where did Priya travel last spring?", "Velk went hiking"] {
            assert!(relation(cue).is_empty(), "{cue}");
        }
    }

    #[test]
    fn a_relation_span_keeps_only_the_senses_a_stored_claim_joins_to_a_bound_operand() {
        // `make` has three senses; the space stores claims of Velk under two.
        assert_eq!(relation("Did Velk make it?"), [21, 23]);
        let slots = bind(&Vocabulary, "Did Velk play and win the final?");
        let relation = slots.relation().expect("two spans name joined relations");
        let spans: Vec<(Range<usize>, Vec<u32>)> = relation
            .spans()
            .iter()
            .map(|span| {
                (
                    span.tokens().clone(),
                    span.senses().iter().map(|id| id.raw()).collect(),
                )
            })
            .collect();
        assert_eq!(
            spans,
            [(2..3, vec![81]), (4..5, vec![11])],
            "each span keeps its own joined senses; `win`'s unstored sense drops"
        );
        assert_eq!(relation.senses(), [11, 81].map(PredicateId::from));
        assert_eq!(relation.tokens(), [2..3, 4..5]);
        assert_eq!(
            slots.subjects()[0].direction(),
            Some(TraversalDirection::Outgoing)
        );
    }

    #[test]
    fn a_filler_verb_no_claim_joins_to_the_asked_operand_binds_no_relation() {
        for cue in [
            "What does Velk have with him?",
            "Which games does Velk have?",
            "Does Priya have a deploy key?",
        ] {
            let slots = bind(&Vocabulary, cue);
            let senses: Vec<u32> = slots
                .relation()
                .map(|relation| relation.senses().iter().map(|id| id.raw()).collect())
                .unwrap_or_default();
            assert!(
                !senses.iter().any(|sense| [91, 92, 93].contains(sense)),
                "{cue}: {senses:?}"
            );
            assert!(
                slots.value_terms().iter().any(|term| term == "have"),
                "an unjoined span's words stay value terms: {cue}"
            );
        }
        assert!(relation("What does Velk have with him?").is_empty());
    }

    #[test]
    fn a_relation_span_with_no_bound_operand_is_no_key() {
        assert!(relation("Who won the chess open?").is_empty());
        assert!(relation("Which drugs were prescribed?").is_empty());
    }

    #[test]
    fn an_irregular_verb_binds_through_the_words_a_source_wrote_for_it() {
        let slots = bind(&Vocabulary, "What has Velk won?");
        assert_eq!(relation("What has Velk won?"), [11]);
        assert_eq!(
            slots.answer().stored_values(),
            [
                super::StoredValue::Entity(Vocabulary::class_of(CHESS_OPEN)),
                super::StoredValue::Time,
            ]
        );
    }

    #[test]
    fn the_answer_kind_is_what_the_joined_relation_stores_opposite_the_operand() {
        // Clinical note.
        let slots = bind(&Vocabulary, "Which drugs was Neria prescribed?");
        assert_eq!(subjects(&slots), [Some(NERIA)]);
        assert_eq!(relation("Which drugs was Neria prescribed?"), [71]);
        let drug = Vocabulary::class_of(METFORMIN);
        assert_eq!(drug.kind(), Some("drug"));
        assert_eq!(
            slots.answer().stored_values(),
            [super::StoredValue::Entity(drug)]
        );
        // Deploy log: the service is the answer whichever word asks for it.
        for cue in [
            "Which services has Priya deployed?",
            "What did Priya deploy last week?",
        ] {
            let slots = bind(&Vocabulary, cue);
            assert_eq!(
                slots.answer().stored_values(),
                [super::StoredValue::Entity(Vocabulary::class_of(BILLING))],
                "{cue}"
            );
        }
        // The operand stands at the claim's object end: the answer is its subject.
        let slots = bind(&Vocabulary, "Who merged Priya?");
        assert_eq!(relation("Who merged Priya?"), [52]);
        assert_eq!(
            slots.answer().stored_values(),
            [super::StoredValue::Entity(Vocabulary::class_of(BILLING))]
        );
        // Words stored as a literal.
        let slots = bind(&Vocabulary, "What did Jivara cook?");
        assert_eq!(
            slots.answer().stored_values(),
            [super::StoredValue::Literal]
        );
        // Nothing joined: the answer kind stays open.
        let slots = bind(&Vocabulary, "What does Velk have?");
        assert!(slots.answer().stored_values().is_empty());
    }

    #[test]
    fn the_answer_class_is_the_first_span_naming_a_class_and_its_terms_fold() {
        let slots = bind(&Vocabulary, "Which recipes did Jivara cook?");
        assert_eq!(
            slots.answer_type(),
            &SlotResolution::Resolved(AnswerTypeCandidate::EntityType(
                brain_core::EntityTypeId::from(RECIPE_CLASS)
            ))
        );
        assert_eq!(slots.answer().head(), Some(&(1..2)));
        assert_eq!(slots.answer().head_terms(), ["recip"]);
        let slots = bind(&Vocabulary, "What did Jivara cook?");
        assert_eq!(slots.answer().head(), None);
        assert!(slots.answer().head_terms().is_empty());
    }

    #[test]
    fn value_terms_are_the_cue_words_no_slot_bound_folded_once_each() {
        let slots = bind(
            &Vocabulary,
            "Jivara cooked a chocolate cake, a chocolate tart",
        );
        let terms = slots.value_terms();
        for term in ["chocol", "cake", "tart"] {
            assert!(
                terms.iter().any(|found| found == term),
                "{term} in {terms:?}"
            );
        }
        assert!(!terms
            .iter()
            .any(|found| found == "jivara" || found == "cook"));
        assert_eq!(
            terms.iter().filter(|found| *found == "chocol").count(),
            1,
            "{terms:?}"
        );
    }

    const CLINICIAN: EntityId = EntityId::from_bytes([20; 16]);
    const HOSPITAL: EntityId = EntityId::from_bytes([21; 16]);
    const ANA: EntityId = EntityId::from_bytes([22; 16]);
    const WORKS_AT: u32 = 201;
    const KNOWS: u32 = 202;

    /// A space whose stored claims alone place each entity: the clinician is
    /// the subject of a claim holding the hospital, and Ana knows the
    /// clinician and is known by them. Names and labels are written in
    /// several languages; no word of a cue places an operand.
    struct Roles;

    impl Roles {
        const NAMES: [(&'static str, EntityId); 6] = [
            ("clinician", CLINICIAN),
            ("臨床医", CLINICIAN),
            ("doctora ruiz", CLINICIAN),
            ("st mary", HOSPITAL),
            ("聖ネリア", HOSPITAL),
            ("ana", ANA),
        ];
        const LABELS: [(&'static str, u32); 3] =
            [("hospital", WORKS_AT), ("病院", WORKS_AT), ("knows", KNOWS)];
        const CLAIMS: [(EntityId, u32, EntityId); 3] = [
            (CLINICIAN, WORKS_AT, HOSPITAL),
            (ANA, KNOWS, CLINICIAN),
            (CLINICIAN, KNOWS, ANA),
        ];
    }

    impl SlotInventory for Roles {
        fn standing(
            &self,
            _entity: EntityId,
            _budget: &mut InventoryBudget,
        ) -> Result<EntityStanding, InventoryLookupError> {
            Ok(EntityStanding::Confirmed)
        }

        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(Self::NAMES
                .iter()
                .find(|(name, _)| *name == span)
                .map_or(InventoryMatch::Unknown, |(_, entity)| {
                    InventoryMatch::Unique(*entity)
                }))
        }

        fn relations(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
            budget.probe()?;
            Ok(Self::LABELS
                .iter()
                .find(|(label, _)| *label == span)
                .map_or(InventoryMatch::Unknown, |(_, sense)| {
                    InventoryMatch::Unique(PredicateId::from(*sense))
                }))
        }

        fn relation_links(
            &self,
            senses: &[PredicateId],
            entity: EntityId,
            _at: brain_metadata::ReadInstant,
            budget: &mut InventoryBudget,
        ) -> Result<Vec<super::RelationLink>, InventoryLookupError> {
            budget.probe()?;
            let mut links = Vec::new();
            for (subject, sense, object) in Self::CLAIMS {
                let sense = PredicateId::from(sense);
                if !senses.contains(&sense) {
                    continue;
                }
                if subject == entity {
                    links.push(super::RelationLink::new(
                        sense,
                        super::LinkEnd::Subject,
                        Vec::new(),
                    ));
                }
                if object == entity {
                    links.push(super::RelationLink::new(
                        sense,
                        super::LinkEnd::Object,
                        Vec::new(),
                    ));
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

    fn roles(cue: &str) -> Vec<(Option<EntityId>, Option<TraversalDirection>)> {
        bind(&Roles, cue)
            .subjects()
            .iter()
            .map(|operand| (operand.entity().resolved().copied(), operand.direction()))
            .collect()
    }

    #[test]
    fn an_operand_takes_the_end_its_stored_claims_hold_whatever_the_word_order() {
        for cue in [
            "What is the hospital of the clinician?",
            "What is the clinician's hospital?",
            "臨床医の病院は",
            "¿Cuál es el hospital de la doctora Ruiz?",
        ] {
            assert_eq!(
                roles(cue),
                [(Some(CLINICIAN), Some(TraversalDirection::Outgoing))],
                "{cue}"
            );
            assert_eq!(relation_of(cue), [WORKS_AT], "{cue}");
        }
        for cue in ["Whose hospital is St Mary?", "聖ネリアを病院とする人は"] {
            assert_eq!(
                roles(cue),
                [(Some(HOSPITAL), Some(TraversalDirection::Incoming))],
                "{cue}"
            );
        }
    }

    #[test]
    fn an_operand_its_stored_claims_hold_at_either_end_is_read_both_ways() {
        for cue in ["Who knows Ana?", "Ana knows whom?"] {
            let found = roles(cue);
            assert_eq!(
                found[0],
                (Some(ANA), Some(TraversalDirection::Both)),
                "{cue}"
            );
        }
    }

    #[test]
    fn an_operand_no_joining_claim_holds_has_no_direction() {
        // St Mary holds no `knows` claim; the relation joins Ana alone.
        let found = roles("Ana knows St Mary?");
        assert!(found.contains(&(Some(HOSPITAL), None)), "{found:?}");
    }

    fn relation_of(cue: &str) -> Vec<u32> {
        bind(&Roles, cue)
            .relation()
            .map(|relation| relation.senses().iter().map(|id| id.raw()).collect())
            .unwrap_or_default()
    }

    #[test]
    fn a_cue_written_without_spaces_binds_the_subject_and_relation_of_its_spaced_form() {
        let read = |cue: &str| {
            let slots = bind(&Vocabulary, cue);
            let spans: Vec<(Range<usize>, Vec<u32>)> = slots
                .relation()
                .map(|relation| {
                    relation
                        .spans()
                        .iter()
                        .map(|span| {
                            (
                                span.tokens().clone(),
                                span.senses().iter().map(|id| id.raw()).collect(),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            let spellings: Vec<Option<String>> = slots
                .subjects()
                .iter()
                .map(|operand| operand.spelling(cue))
                .collect();
            (subjects(&slots), spellings, spans)
        };
        let spaced = read("ネリア に 処方された 薬 は 何");
        let unspaced = read("ネリアに処方された薬は何");
        assert_eq!(spaced.0, [Some(NERIA)]);
        assert_eq!(spaced.1, [Some("ネリア".to_owned())]);
        assert_eq!(
            spaced.2,
            [(2..7, vec![71])],
            "処方された spans its five words"
        );
        assert_eq!(unspaced, spaced);
    }

    #[test]
    fn a_cue_in_any_language_binds_holder_relation_and_class_from_the_spaces_vocabulary() {
        let slots = bind(
            &Vocabulary,
            "Welche Medikament wurden Frau Weber verschrieben?",
        );
        assert_eq!(subjects(&slots), [Some(WEBER)]);
        assert_eq!(
            relation("Welche Medikament wurden Frau Weber verschrieben?"),
            [101]
        );
        assert_eq!(
            slots.answer().stored_values(),
            [super::StoredValue::Entity(Vocabulary::class_of(METFORMIN))]
        );
        assert_eq!(
            slots.answer_type(),
            &SlotResolution::Resolved(AnswerTypeCandidate::EntityType(
                brain_core::EntityTypeId::from(DRUG_CLASS)
            ))
        );
        assert!(
            crate::plan::recall::AggregateOperator::plan(&slots).is_some(),
            "a bound holder and spans plan the set reads, whatever the language"
        );
    }
}
