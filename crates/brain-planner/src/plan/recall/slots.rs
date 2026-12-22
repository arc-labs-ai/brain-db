use std::{collections::BTreeSet, ops::Range, time::Instant};

use brain_core::{EntityId, PredicateId};
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_metadata::entity::ops::fold_name;
use brain_metadata::tables::entity_mention::{
    ClassLabelFold, InventoryBudget, InventoryLookupError, InventoryMatch,
};

use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};

pub use brain_metadata::relation::traversal::TraversalDirection;
pub use brain_metadata::tables::entity_mention::{AnswerTypeCandidate, ScopedRecallInventory};

const MAX_CUE_BYTES: usize = 4096;
const MAX_CUE_TOKENS: usize = 32;
const MAX_SPAN_TOKENS: usize = 4;
const MAX_SPAN_BYTES: usize = 256;
const MAX_OPERANDS: usize = 8;
const INVENTORY_PROBES: usize = 16_384;
const INVENTORY_CANDIDATES: usize = 128;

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

/// Each occurrence has its own position and traversal direction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SubjectOperand {
    entity: SlotResolution<EntityId>,
    tokens: Option<Range<usize>>,
    direction: Option<TraversalDirection>,
    possessor: bool,
}

#[derive(Clone, Copy)]
enum OperandSlotState {
    Resolved {
        subject: EntityId,
        relation: PredicateId,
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
    fn state(&self, relation: &SlotResolution<PredicateId>) -> OperandSlotState {
        match (self.entity.resolved(), relation.resolved(), self.direction) {
            (Some(&subject), Some(&relation), Some(direction)) => OperandSlotState::Resolved {
                subject,
                relation,
                direction,
            },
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

    #[must_use]
    pub fn entity(&self) -> &SlotResolution<EntityId> {
        &self.entity
    }

    /// Zero-based cue tokens. A separate subject hint has no cue position.
    #[must_use]
    pub fn tokens(&self) -> Option<&Range<usize>> {
        self.tokens.as_ref()
    }

    #[must_use]
    pub fn direction(&self) -> Option<TraversalDirection> {
        self.direction
    }

    /// Whether the cue spells this operand's name with a clitic attached
    /// (`Joanna's`): the operand owns or does what the cue asks about.
    #[must_use]
    pub fn is_possessor(&self) -> bool {
        self.possessor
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

/// Shape clues guide evidence retrieval.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RecallShape {
    #[default]
    Unknown,
    List,
    Count,
    Intersection,
    Temporal,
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
}

impl SlotStage {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Subjects => "subjects",
            Self::Relation => "relation",
            Self::AnswerType => "answer_type",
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecallSlots {
    subjects: Vec<SubjectOperand>,
    relation: SlotResolution<PredicateId>,
    answer_type: SlotResolution<AnswerTypeCandidate>,
    time: SlotResolution<RecallTimeConstraint>,
    filter: RowPredicateSummary,
    shape: RecallShape,
    status: RecallSlotStatus,
    probes: usize,
}

impl RecallSlots {
    #[must_use]
    pub const fn unbound(filter: RowPredicateSummary) -> Self {
        Self {
            subjects: Vec::new(),
            relation: SlotResolution::Unknown,
            answer_type: SlotResolution::Unknown,
            time: SlotResolution::Unknown,
            filter,
            shape: RecallShape::Unknown,
            status: RecallSlotStatus::Unbound,
            probes: 0,
        }
    }

    #[must_use]
    pub fn subjects(&self) -> &[SubjectOperand] {
        &self.subjects
    }

    #[must_use]
    pub fn relation(&self) -> &SlotResolution<PredicateId> {
        &self.relation
    }

    #[must_use]
    pub fn answer_type(&self) -> &SlotResolution<AnswerTypeCandidate> {
        &self.answer_type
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
    pub fn shape(&self) -> RecallShape {
        self.shape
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
        if self.relation.resolved().is_none() {
            unresolved.0 |= UnresolvedSlots::RELATION;
        }
        for subject in &self.subjects {
            if let OperandSlotState::RelevanceOnly {
                unresolved: missing,
            } = subject.state(&self.relation)
            {
                unresolved.0 |= missing.0;
            }
        }
        (unresolved.0 != 0).then_some(unresolved)
    }

    #[must_use]
    pub fn resolved_operand(
        &self,
        position: usize,
    ) -> Option<(EntityId, PredicateId, TraversalDirection)> {
        match self.subjects.get(position)?.state(&self.relation) {
            OperandSlotState::Resolved {
                subject,
                relation,
                direction,
            } => Some((subject, relation, direction)),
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

    fn relations(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError>;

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
}

/// The space's lexical analyzer as a class-label fold: a label folds to its
/// analyzed terms, the form a cue's words take in the lexical index.
struct LexicalClassFold;

impl ClassLabelFold for LexicalClassFold {
    fn analyzer(&self) -> &str {
        "lexical"
    }

    fn fold(&self, label: &str) -> String {
        lexical_terms(label).join(" ")
    }
}

impl SlotInventory for ScopedRecallInventory<'_> {
    fn subjects(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
        self.lookup_subjects(span, budget)
    }

    fn relations(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<PredicateId>, InventoryLookupError> {
        self.lookup_predicates(span, budget)
    }

    fn answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        self.lookup_answer_types(span, budget)
    }

    fn folded_answer_types(
        &self,
        span: &str,
        budget: &mut InventoryBudget,
    ) -> Result<InventoryMatch<AnswerTypeCandidate>, InventoryLookupError> {
        self.lookup_folded_answer_types(span, &LexicalClassFold, budget)
    }
}

/// The cue and hints from the request, with the inventory of its admitted view.
pub struct RecallSlotInput<'a> {
    scope: QueryScope,
    inventory: &'a dyn SlotInventory,
    cue: &'a str,
    subject_hint: &'a str,
    time: RecallTimeConstraint,
}

impl<'a> RecallSlotInput<'a> {
    #[must_use]
    pub fn new(scope: QueryScope, inventory: &'a dyn SlotInventory, cue: &'a str) -> Self {
        Self {
            scope,
            inventory,
            cue,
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
        let mut slots = RecallSlots::unbound(bound.row_predicate());
        if self.scope != bound.scope() || !bound.has_cue() {
            return Ok(slots);
        }
        if self.time != RecallTimeConstraint::default() {
            slots.time = SlotResolution::Resolved(self.time);
        }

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

        let mut budget =
            InventoryBudget::new(MAX_SPAN_BYTES, INVENTORY_PROBES, INVENTORY_CANDIDATES);
        let bound_spans = self.resolve_spans(&cue, hint, &mut budget, bound.deadline());
        slots.probes = INVENTORY_PROBES - budget.probes_left();
        let Some(resolved) = bound_spans? else {
            slots.status = RecallSlotStatus::InputLimit;
            return Ok(slots);
        };
        slots.shape = cue.shape(resolved.subjects.len());
        slots.subjects = resolved.subjects;
        slots.relation = resolved.relation;
        slots.answer_type = resolved.answer_type;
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
            relation = slots.relation.resolved().is_some(),
            "recall slots bound"
        );
        Ok(slots)
    }

    /// Bind subjects, then the relation, then the answer type, each over the
    /// cue words the earlier stages left free. A stage the allowance or the
    /// deadline stops leaves its slot unknown and ends binding; the stages
    /// before it keep what they bound. `None` when the cue names more than
    /// [`MAX_OPERANDS`] subjects.
    fn resolve_spans(
        &self,
        cue: &CueSpans,
        hint: &str,
        budget: &mut InventoryBudget,
        deadline: Instant,
    ) -> Result<Option<ResolvedSpans>, InventoryLookupError> {
        let mut occupied = 0;
        let mut possessors: Vec<String> = Vec::new();
        let subject_spans = cue.find(&mut occupied, deadline, |span| {
            match self.inventory.subjects(span, budget)? {
                InventoryMatch::Unknown => match without_clitic(span) {
                    Some(host) => {
                        let found = self.inventory.subjects(host, budget)?;
                        if !matches!(found, InventoryMatch::Unknown) {
                            possessors.push(span.to_owned());
                        }
                        Ok(found)
                    }
                    None => Ok(InventoryMatch::Unknown),
                },
                found => Ok(found),
            }
        })?;
        let mut stopped = subject_spans.stop.map(|stop| (SlotStage::Subjects, stop));
        let hint = if hint.is_empty() || stopped.is_some() {
            None
        } else if past(deadline) {
            stopped = Some((SlotStage::Subjects, SlotStop::Deadline));
            None
        } else {
            match self.inventory.subjects(hint, budget) {
                Ok(InventoryMatch::Exhausted) | Err(InventoryLookupError::Exhausted) => {
                    stopped = Some((SlotStage::Subjects, SlotStop::WorkLimit));
                    None
                }
                Ok(found) => {
                    let entity = into_slot(found);
                    (!subject_spans
                        .matches
                        .iter()
                        .any(|(_, found)| *found == entity))
                    .then_some(entity)
                }
                Err(error) => return Err(error),
            }
        };
        if subject_spans.matches.len() + hint.as_slice().len() > MAX_OPERANDS {
            return Ok(None);
        }

        let relation_spans = match stopped {
            None => {
                let found = cue.find(&mut occupied, deadline, |span| {
                    self.inventory.relations(span, budget)
                })?;
                match found.stop {
                    Some(stop) => {
                        stopped = Some((SlotStage::Relation, stop));
                        Vec::new()
                    }
                    None => found.matches,
                }
            }
            Some(_) => Vec::new(),
        };
        let relation = merge_slots(&relation_spans);
        let mut subjects: Vec<_> = subject_spans
            .matches
            .into_iter()
            .map(|(tokens, entity)| SubjectOperand {
                direction: relation
                    .resolved()
                    .and_then(|_| cue.direction(&tokens, &relation_spans)),
                possessor: possessors
                    .iter()
                    .any(|span| Some(span.as_str()) == cue.span(&tokens)),
                tokens: Some(tokens),
                entity,
            })
            .collect();
        subjects.extend(hint.map(|entity| SubjectOperand {
            entity,
            tokens: None,
            direction: relation.resolved().map(|_| TraversalDirection::Outgoing),
            possessor: false,
        }));
        let answer_type = match stopped {
            None => {
                let found = cue.find(&mut occupied, deadline, |span| {
                    match self.inventory.answer_types(span, budget)? {
                        InventoryMatch::Unknown => self.inventory.folded_answer_types(span, budget),
                        found => Ok(found),
                    }
                })?;
                match found.stop {
                    Some(stop) => {
                        stopped = Some((SlotStage::AnswerType, stop));
                        SlotResolution::Unknown
                    }
                    None => merge_slots(&found.matches),
                }
            }
            Some(_) => SlotResolution::Unknown,
        };
        Ok(Some(ResolvedSpans {
            subjects,
            relation,
            answer_type,
            stopped,
        }))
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
    let Some(spans) = CueSpans::verbatim(text) else {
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

/// Where a cue spells a relation label: the first run of at most four of its
/// words that reads as the label — a schema name, an open predicate's without
/// its sense digest — each word folded and without the punctuation around it,
/// underscores and hyphens reading as spaces on both sides, as a cue's
/// relation is looked up. "What class did Caroline sign up for?" spells
/// `sign_up_for` over its words 4..7.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpelledRelation {
    cue: CueSpans,
    tokens: Range<usize>,
}

impl SpelledRelation {
    /// The run of `label` in `cue`; `None` when the cue does not spell it or
    /// is past the cue bounds.
    #[must_use]
    pub fn find(cue: &str, label: &str) -> Option<Self> {
        let label = fold_name(&label.replace(['_', '-'], " "));
        let wanted: Vec<&str> = label.split_whitespace().collect();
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
        Some(Self { cue, tokens })
    }

    /// The role `operand` takes in the spelled relation, by the rule a
    /// resolved relation's operands are read with: the operand before the
    /// relation is its subject (outgoing), the one after it its object
    /// (incoming), unless the label is followed by "of". `None` for an
    /// operand with no cue position or one inside the run.
    #[must_use]
    pub fn direction(&self, operand: &SubjectOperand) -> Option<TraversalDirection> {
        let tokens = operand.tokens()?;
        if tokens.start < self.tokens.end && self.tokens.start < tokens.end {
            return None;
        }
        self.cue.direction(
            tokens,
            &[(self.tokens.clone(), SlotResolution::<PredicateId>::Unknown)],
        )
    }
}

/// `span` as the space's lexical analyzer folds its words, so an inflected
/// answer type ("tournaments") is looked up as the label it inflects
/// ("tournament"). `None` when the analyzer leaves the span as it is.
fn folded_label(span: &str) -> Option<String> {
    let folded = LexicalClassFold.fold(span);
    (!folded.is_empty() && folded != span).then_some(folded)
}

fn trim_outer(span: &str) -> &str {
    span.trim_matches(|ch: char| !ch.is_alphanumeric())
}

/// The span without the clitic its last word ends in: the letters after the
/// word's last apostrophe. A subject the cue spells with a clitic attached
/// (`Joanna's`, `Joanna’s`) names the entity its host spells. `None` when
/// the last word carries no such clitic.
fn without_clitic(span: &str) -> Option<&str> {
    let at = span.rfind(['\'', '’'])?;
    let (host, clitic) = (&span[..at], &span[at..]);
    let clitic = clitic.trim_start_matches(['\'', '’']);
    let attached = host.chars().next_back().is_some_and(char::is_alphanumeric);
    (attached && !clitic.is_empty() && clitic.chars().all(char::is_alphabetic)).then_some(host)
}

struct ResolvedSpans {
    subjects: Vec<SubjectOperand>,
    relation: SlotResolution<PredicateId>,
    answer_type: SlotResolution<AnswerTypeCandidate>,
    stopped: Option<(SlotStage, SlotStop)>,
}

/// The spans one binding stage matched, and what stopped it early.
struct StageMatches<T> {
    matches: Vec<CueMatch<T>>,
    stop: Option<SlotStop>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct CueSpans {
    text: String,
    tokens: Vec<Range<usize>>,
}

type CueMatch<T> = (Range<usize>, SlotResolution<T>);

impl CueSpans {
    /// Spans over the folded words of `cue`, at most [`MAX_CUE_TOKENS`] words
    /// that hold a letter or digit. A span keeps the punctuation inside it and
    /// is looked up without the punctuation around it, so `K. Priya?` names
    /// `K. Priya`.
    fn new(cue: &str) -> Option<Self> {
        if cue.len() > MAX_CUE_BYTES {
            return None;
        }
        let mut text = String::with_capacity(cue.len());
        let mut words = cue
            .split_whitespace()
            .filter(|token| !trim_outer(token).is_empty());
        for (index, word) in words.by_ref().take(MAX_CUE_TOKENS).enumerate() {
            if index != 0 {
                text.push(' ');
            }
            text.push_str(word);
        }
        if words.next().is_some() {
            return None;
        }
        let text = fold_name(&text);
        let mut start = 0;
        let tokens = text
            .split_terminator(' ')
            .map(|token| {
                let end = start + token.len();
                let span = start..end;
                start = end + 1;
                span
            })
            .collect();
        Some(Self { text, tokens })
    }

    /// Spans over the folded words of `text` with their punctuation kept.
    fn verbatim(text: &str) -> Option<Self> {
        if text.len() > MAX_CUE_BYTES {
            return None;
        }
        let text = fold_name(text);
        if text.split(' ').count() > MAX_CUE_TOKENS {
            return None;
        }
        let mut start = 0;
        let tokens = text
            .split_terminator(' ')
            .map(|token| {
                let end = start + token.len();
                let span = start..end;
                start = end + 1;
                span
            })
            .collect();
        Some(Self { text, tokens })
    }

    /// The longest free spans that name something, longest first, at most
    /// [`MAX_SPAN_TOKENS`] words each. A span longer than [`MAX_SPAN_BYTES`]
    /// names nothing. Stops at the first lookup the allowance refuses or once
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
                let mask = ((1_u64 << len) - 1) << start;
                if *occupied & mask != 0 {
                    continue;
                }
                if past(deadline) {
                    stop = Some(SlotStop::Deadline);
                    break 'spans;
                }
                let end = start + len;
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
                    *occupied |= mask;
                    matches.push((start..end, slot));
                }
            }
        }
        matches.sort_unstable_by_key(|(tokens, _)| tokens.start);
        Ok(StageMatches { matches, stop })
    }

    fn direction(
        &self,
        subject: &Range<usize>,
        relations: &[CueMatch<PredicateId>],
    ) -> Option<TraversalDirection> {
        let mut nearest: Option<(usize, Option<TraversalDirection>)> = None;
        for (relation, _) in relations {
            // In infix cues the left operand is outgoing and the right operand is incoming.
            // A label followed by "of" identifies its outgoing operand.
            let (distance, direction) = if subject.end <= relation.start {
                (relation.start - subject.end, TraversalDirection::Outgoing)
            } else {
                let of = self.word(relation.end) == Some("of");
                let direction = if of {
                    TraversalDirection::Outgoing
                } else {
                    TraversalDirection::Incoming
                };
                (subject.start - relation.end, direction)
            };
            match nearest {
                Some((best, _)) if best < distance => {}
                Some((best, existing)) if best == distance => {
                    nearest = Some((best, existing.filter(|existing| *existing == direction)));
                }
                _ => nearest = Some((distance, Some(direction))),
            }
        }
        nearest.and_then(|(_, direction)| direction)
    }

    /// The words over `tokens` without the punctuation around them, as
    /// [`Self::find`] looks a span up.
    fn span(&self, tokens: &Range<usize>) -> Option<&str> {
        let first = self.tokens.get(tokens.start)?;
        let last = self.tokens.get(tokens.end.checked_sub(1)?)?;
        self.text.get(first.start..last.end).map(trim_outer)
    }

    fn word(&self, position: usize) -> Option<&str> {
        self.tokens
            .get(position)
            .map(|span| trim_outer(&self.text[span.clone()]))
    }

    fn words(&self) -> impl Iterator<Item = &str> {
        (0..self.tokens.len()).filter_map(|position| self.word(position))
    }

    fn shape(&self, operands: usize) -> RecallShape {
        if (self.word(0) == Some("how") && self.word(1) == Some("many") && self.tokens.len() > 2)
            || (self.word(0) == Some("count") && self.tokens.len() > 1)
        {
            RecallShape::Count
        } else if operands > 1 && self.words().any(|word| word == "both") {
            RecallShape::Intersection
        } else if matches!(self.word(0), Some("list" | "enumerate")) {
            RecallShape::List
        } else if self
            .words()
            .any(|word| matches!(word, "before" | "after" | "during" | "when"))
        {
            RecallShape::Temporal
        } else {
            RecallShape::Unknown
        }
    }
}

fn past(deadline: Instant) -> bool {
    Instant::now() >= deadline
}

/// An exhausted lookup supplies no candidate, so it reads as unknown.
fn into_slot<T>(found: InventoryMatch<T>) -> SlotResolution<T> {
    match found {
        InventoryMatch::Unknown | InventoryMatch::Exhausted => SlotResolution::Unknown,
        InventoryMatch::Unique(value) => SlotResolution::Resolved(value),
        InventoryMatch::Ambiguous(values) => SlotResolution::Ambiguous(values),
    }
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

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use std::time::{Duration, Instant};

    use super::{
        folded_label, without_clitic, AnswerTypeCandidate, ClassLabelFold, InventoryBudget,
        InventoryLookupError, InventoryMatch, LexicalClassFold, RecallSlotInput, RecallSlotStatus,
        SlotInventory, SlotResolution, SlotStage, SlotStop, SpelledRelation, SubjectOperand,
        TraversalDirection, INVENTORY_PROBES,
    };
    use crate::query::{BoundQuery, QueryScope, RowPredicateSummary};
    use brain_core::{EntityId, PredicateId, SpaceId};
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use uuid::Uuid;

    const NATE: EntityId = EntityId::from_bytes([2; 16]);
    const JOANNA: EntityId = EntityId::from_bytes([3; 16]);
    const SIGN_UP_FOR: u32 = 9;
    const LONG_CUE: &str = "Considering everything Nate told Joanna over those months, what kind \
                            of class did he finally sign up for last spring?";

    /// An inventory of two people and one relation label, whose relation
    /// lookup charges `probes_per_relation_span` probes for every span.
    struct Inventory {
        probes_per_relation_span: usize,
    }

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

    fn bind(inventory: &dyn SlotInventory, cue: &str) -> super::RecallSlots {
        let bound = BoundQuery::new(
            scope(),
            Some(cue),
            None,
            RowPredicateSummary::Unfiltered,
            10,
            Instant::now() + Duration::from_secs(60),
        )
        .expect("valid bound query");
        RecallSlotInput::new(scope(), inventory, cue)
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
    fn a_long_question_binds_its_subjects_and_relation_when_each_span_costs_a_few_probes() {
        let slots = bind(
            &Inventory {
                probes_per_relation_span: 2,
            },
            LONG_CUE,
        );
        assert_eq!(slots.status(), RecallSlotStatus::Complete);
        assert_eq!(subjects(&slots), [Some(NATE), Some(JOANNA)]);
        assert_eq!(
            slots.relation(),
            &SlotResolution::Resolved(PredicateId::from(SIGN_UP_FOR))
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
        assert_eq!(subjects(&slots), [Some(NATE), Some(JOANNA)]);
        assert_eq!(slots.relation(), &SlotResolution::Unknown);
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
        let fold = |label: &str| LexicalClassFold.fold(label);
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
        fn subjects(
            &self,
            span: &str,
            budget: &mut InventoryBudget,
        ) -> Result<InventoryMatch<EntityId>, InventoryLookupError> {
            budget.probe()?;
            Ok(match span {
                "nate" => InventoryMatch::Unique(NATE),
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
            let folded = LexicalClassFold.fold(span);
            Ok(Self::found(
                self.classes
                    .iter()
                    .filter(|(label, _)| LexicalClassFold.fold(label) == folded)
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
            ("Which parties did Nate go to?", 1),
            ("Which paintings did Nate sell?", 2),
            ("Which tournaments did Nate enter?", 3),
            ("Which parts did Nate order?", 4),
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
            bind(&inventory, "Which painting did Nate sell?").answer_type(),
            &class(2)
        );
        assert_eq!(
            bind(&inventory, "Which paint did Nate buy?").answer_type(),
            &class(5)
        );
        assert!(matches!(
            bind(&inventory, "Which paintings did Nate sell?").answer_type(),
            SlotResolution::Ambiguous(_)
        ));
    }

    #[test]
    fn a_name_with_a_clitic_attached_is_looked_up_by_its_host() {
        assert_eq!(without_clitic("joanna's"), Some("joanna"));
        assert_eq!(without_clitic("joanna’s"), Some("joanna"));
        assert_eq!(without_clitic("the smiths' house"), None);
        assert_eq!(without_clitic("joanna"), None);
        assert_eq!(without_clitic("'s"), None);
        assert_eq!(without_clitic("route 66's"), Some("route 66"));
        assert_eq!(without_clitic("o'brien's"), Some("o'brien"));
    }

    #[test]
    fn an_operand_spells_the_cue_words_it_spans() {
        let cue = "What genre is Joanna's first novella?";
        assert_eq!(operand(3..4).spelling(cue).as_deref(), Some("joanna's"));
        assert_eq!(
            operand(4..6).spelling(cue).as_deref(),
            Some("first novella")
        );
        assert_eq!(operand(6..7).spelling(cue), None);
    }

    fn operand(tokens: Range<usize>) -> SubjectOperand {
        SubjectOperand {
            entity: SlotResolution::Resolved(EntityId::from_bytes([1; 16])),
            tokens: Some(tokens),
            direction: None,
            possessor: false,
        }
    }

    #[test]
    fn a_cue_spells_a_schema_name_as_a_run_of_its_words() {
        let spelled = |cue, label| SpelledRelation::find(cue, label).is_some();
        assert!(spelled(
            "What class did Caroline sign up for?",
            "sign_up_for"
        ));
        assert!(spelled("Who is Ana's co-founder?", "co-founder"));
        assert!(spelled("Who is Ana's co founder?", "co-founder"));
        assert!(!spelled(
            "What class did Caroline sign up for?",
            "start_date"
        ));
        assert!(!spelled("Did Caroline sign for it up?", "sign_up_for"));
        assert!(!spelled("What did Caroline bake?", ""));
    }

    #[test]
    fn the_operand_before_a_spelled_relation_holds_it_and_the_one_after_it_is_its_object() {
        // did(0) caroline(1) sign(2) up(3) for(4) a(5) pottery(6) class(7)
        let relation =
            SpelledRelation::find("Did Caroline sign up for a pottery class?", "sign_up_for")
                .expect("the cue spells the relation");
        assert_eq!(
            relation.direction(&operand(1..2)),
            Some(TraversalDirection::Outgoing)
        );
        assert_eq!(
            relation.direction(&operand(6..8)),
            Some(TraversalDirection::Incoming)
        );
        assert_eq!(relation.direction(&operand(3..4)), None);
        let hint = SubjectOperand {
            entity: SlotResolution::Resolved(EntityId::from_bytes([1; 16])),
            tokens: None,
            direction: None,
            possessor: false,
        };
        assert_eq!(relation.direction(&hint), None);
    }
}
