use std::{collections::BTreeSet, ops::Range, time::Instant};

use brain_core::{EntityId, PredicateId};
use brain_metadata::entity::ops::fold_name;
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryLookupError, InventoryMatch,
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
    InputLimit,
    WorkLimit,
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

    #[must_use]
    pub fn has_structured_match(&self) -> bool {
        self.status == RecallSlotStatus::Complete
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

/// The cue and hints from the request, with the inventory of its admitted view.
pub struct RecallSlotInput<'a> {
    scope: QueryScope,
    inventory: &'a ScopedRecallInventory<'a>,
    cue: &'a str,
    subject_hint: &'a str,
    time: RecallTimeConstraint,
}

impl<'a> RecallSlotInput<'a> {
    #[must_use]
    pub fn new(scope: QueryScope, inventory: &'a ScopedRecallInventory<'a>, cue: &'a str) -> Self {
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
        let found = self.resolve_spans(&cue, hint, &mut budget, bound.deadline());
        match found {
            Ok(Some(resolved)) => {
                slots.shape = cue.shape(resolved.subjects.len());
                slots.subjects = resolved.subjects;
                slots.relation = resolved.relation;
                slots.answer_type = resolved.answer_type;
                slots.status = RecallSlotStatus::Complete;
            }
            Ok(None) => slots.status = RecallSlotStatus::InputLimit,
            Err(InventoryLookupError::Exhausted) => slots.status = RecallSlotStatus::WorkLimit,
            Err(error) => return Err(error),
        }
        Ok(slots)
    }

    fn resolve_spans(
        &self,
        cue: &CueSpans,
        hint: &str,
        budget: &mut InventoryBudget,
        deadline: Instant,
    ) -> Result<Option<ResolvedSpans>, InventoryLookupError> {
        let mut occupied = 0;
        let subject_spans = cue.find(&mut occupied, deadline, |span| {
            self.inventory.lookup_subjects(span, budget)
        })?;
        let hint = if hint.is_empty() {
            None
        } else {
            check_deadline(deadline)?;
            let entity = into_slot(self.inventory.lookup_subjects(hint, budget)?)?;
            (!subject_spans.iter().any(|(_, found)| *found == entity)).then_some(entity)
        };
        if subject_spans.len() + hint.as_slice().len() > MAX_OPERANDS {
            return Ok(None);
        }

        let relation_spans = cue.find(&mut occupied, deadline, |span| {
            self.inventory.lookup_predicates(span, budget)
        })?;
        let relation = merge_slots(&relation_spans);
        let mut subjects: Vec<_> = subject_spans
            .into_iter()
            .map(|(tokens, entity)| SubjectOperand {
                direction: relation
                    .resolved()
                    .and_then(|_| cue.direction(&tokens, &relation_spans)),
                tokens: Some(tokens),
                entity,
            })
            .collect();
        subjects.extend(hint.map(|entity| SubjectOperand {
            entity,
            tokens: None,
            direction: relation.resolved().map(|_| TraversalDirection::Outgoing),
        }));
        let answer_type = merge_slots(&cue.find(&mut occupied, deadline, |span| {
            self.inventory.lookup_answer_types(span, budget)
        })?);
        check_deadline(deadline)?;
        Ok(Some(ResolvedSpans {
            subjects,
            relation,
            answer_type,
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
    let mut entities = Vec::new();
    for (_, slot) in found {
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

/// Whether `cue` spells `label` — a schema name, an open predicate's without
/// its sense digest — as one run of at most four of its words, each
/// folded and without the punctuation around it, underscores and hyphens
/// reading as spaces on both sides, as a cue's relation is looked up: "What class did Caroline sign up for?" spells `sign_up_for`.
#[must_use]
pub fn cue_spells(cue: &str, label: &str) -> bool {
    if cue.len() > MAX_CUE_BYTES {
        return false;
    }
    let label = fold_name(&label.replace(['_', '-'], " "));
    let wanted: Vec<&str> = label.split_whitespace().collect();
    if wanted.is_empty() || wanted.len() > MAX_SPAN_TOKENS {
        return false;
    }
    let words: Vec<String> = cue
        .replace(['_', '-'], " ")
        .split_whitespace()
        .map(|word| fold_name(trim_outer(word)))
        .filter(|word| !word.is_empty())
        .take(MAX_CUE_TOKENS)
        .collect();
    words
        .windows(wanted.len())
        .any(|run| run.iter().zip(&wanted).all(|(word, wanted)| word == wanted))
}

fn trim_outer(span: &str) -> &str {
    span.trim_matches(|ch: char| !ch.is_alphanumeric())
}

struct ResolvedSpans {
    subjects: Vec<SubjectOperand>,
    relation: SlotResolution<PredicateId>,
    answer_type: SlotResolution<AnswerTypeCandidate>,
}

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

    fn find<T>(
        &self,
        occupied: &mut u64,
        deadline: Instant,
        mut lookup: impl FnMut(&str) -> Result<InventoryMatch<T>, InventoryLookupError>,
    ) -> Result<Vec<CueMatch<T>>, InventoryLookupError> {
        let mut matches = Vec::new();
        for len in (1..=self.tokens.len().min(MAX_SPAN_TOKENS)).rev() {
            for start in 0..=self.tokens.len() - len {
                let mask = ((1_u64 << len) - 1) << start;
                if *occupied & mask != 0 {
                    continue;
                }
                check_deadline(deadline)?;
                let end = start + len;
                let span =
                    trim_outer(&self.text[self.tokens[start].start..self.tokens[end - 1].end]);
                let slot = into_slot(lookup(span)?)?;
                if !matches!(slot, SlotResolution::Unknown) {
                    *occupied |= mask;
                    matches.push((start..end, slot));
                }
            }
        }
        matches.sort_unstable_by_key(|(tokens, _)| tokens.start);
        Ok(matches)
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

fn check_deadline(deadline: Instant) -> Result<(), InventoryLookupError> {
    if Instant::now() >= deadline {
        return Err(InventoryLookupError::Exhausted);
    }
    Ok(())
}

fn into_slot<T>(found: InventoryMatch<T>) -> Result<SlotResolution<T>, InventoryLookupError> {
    match found {
        InventoryMatch::Unknown => Ok(SlotResolution::Unknown),
        InventoryMatch::Unique(value) => Ok(SlotResolution::Resolved(value)),
        InventoryMatch::Ambiguous(values) => Ok(SlotResolution::Ambiguous(values)),
        InventoryMatch::Exhausted => Err(InventoryLookupError::Exhausted),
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
    use super::cue_spells;

    #[test]
    fn a_cue_spells_a_schema_name_as_a_run_of_its_words() {
        assert!(cue_spells(
            "What class did Caroline sign up for?",
            "sign_up_for"
        ));
        assert!(cue_spells("Who is Ana's co-founder?", "co-founder"));
        assert!(!cue_spells(
            "What class did Caroline sign up for?",
            "start_date"
        ));
        assert!(!cue_spells("Did Caroline sign for it up?", "sign_up_for"));
        assert!(!cue_spells("What did Caroline bake?", ""));
    }
}
