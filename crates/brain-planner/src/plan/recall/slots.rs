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
        let mut possessors: Vec<String> = Vec::new();
        let subject_spans = cue.find(&mut occupied, deadline, |span| {
            match self.inventory.lookup_subjects(span, budget)? {
                InventoryMatch::Unknown => match without_clitic(span) {
                    Some(host) => {
                        let found = self.inventory.lookup_subjects(host, budget)?;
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
    use std::ops::Range;

    use super::{
        without_clitic, SlotResolution, SpelledRelation, SubjectOperand, TraversalDirection,
    };
    use brain_core::EntityId;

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
