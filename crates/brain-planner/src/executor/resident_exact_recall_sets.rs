//! Recall sets — the aggregate a recall planned, executed past the ranked
//! page.
//!
//! A recall whose slots bind a holder and a span carries an
//! [`AggregateOperator`]; every other recall carries none and gets no sets.
//! Each planned read is one [`read_set`] of one holder under its spans, and
//! every read of one request spends one [`SetReadBudget`] bounded by the
//! request deadline. A read the deadline stopped is returned marked, and no
//! read starts after the deadline.
//!
//! Sets never touch the ranked page: they are read beside it from the set
//! index and returned as their own output, and no member memory is admitted
//! as a hit. Each member carries one quote of at most
//! [`MAX_OCCURRENCE_QUOTE_BYTES`] from the first memory telling it that the
//! reader is admitted to; how many members and occurrences a response carries
//! is the response's byte budget, applied where it is encoded.
//!
//! An occurrence of a member with no event time is dated by when its memory
//! was said: the said-at instant its row carries, from the source's
//! `created_at` (a calendar time shifted by its written UTC offset, read as UTC
//! without one). A memory whose source names no time leaves its occurrence
//! undated; when it was ingested is never used.
//!
//! An occurrence is listed only when the reader is admitted to its memory; a
//! member none of whose occurrences the reader is admitted to is neither
//! listed nor counted. A set is returned when, after that, it lists a member
//! and has at least [`SET_SHAPE_MEMBERS`] members or occurrences: what one
//! claim told once is already the claim lane's answer, not a collection.

use std::collections::HashMap;
use std::time::Instant;

use brain_core::{EntityId, MemoryId, StatementObject, StatementValue};
use brain_metadata::sets::{
    mark_shared, read_set, HoldsPredicate, ListedMember, MemoryOccurredTimes, OccurredTimeError,
    OccurrenceCounts, SetQuery, SetReadBudget, SetReading, SetSpan, SetView, SetsReadError,
    SET_SHAPE_MEMBERS,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{PredicateOpError, RowScope, TextReader};
use brain_protocol::ops::memory::{OccurrenceQuote, MAX_OCCURRENCE_QUOTE_BYTES};
use redb::{ReadTransaction, ReadableTable};

use crate::executor::{ResidentRecallRead, ResidentSpaceRecordsError};
use crate::plan::recall::{AggregateOperator, RankedRecallWork};

/// The sets of one recall, in plan order, with the quote of each member.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecallSets {
    sets: Vec<RecalledSet>,
    quotes: HashMap<MemoryId, OccurrenceQuote>,
}

impl RecallSets {
    #[must_use]
    pub fn sets(&self) -> &[RecalledSet] {
        &self.sets
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }

    /// The quote of a memory telling a member; present for each member's
    /// first listed occurrence.
    #[must_use]
    pub fn quote(&self, memory: MemoryId) -> Option<&OccurrenceQuote> {
        self.quotes.get(&memory)
    }
}

/// What one holder has under its spans, as the reader may see it.
#[derive(Clone, Debug, PartialEq)]
pub struct RecalledSet {
    query: SetQuery,
    relaxed: Vec<usize>,
    occurrences: Vec<Option<OccurrenceCounts>>,
    members: Vec<ListedMember>,
    total: u32,
    stopped: bool,
}

impl RecalledSet {
    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.query.holder()
    }

    /// Every span the cue bound for the holder, kept or relaxed.
    #[must_use]
    pub fn spans(&self) -> &[SetSpan] {
        self.query.spans()
    }

    /// The indexes of the spans the read dropped, ascending.
    #[must_use]
    pub fn relaxed(&self) -> &[usize] {
        &self.relaxed
    }

    /// The holder's occurrences under each span, in span order, each counted
    /// once however often it was told; `None` for holdings and facts, and
    /// for every span when the reader is refused, or could not be checked
    /// for, a memory the set cites.
    #[must_use]
    pub fn occurrence_counts(&self) -> &[Option<OccurrenceCounts>] {
        &self.occurrences
    }

    /// Every member the reader may see, each with at least one occurrence.
    #[must_use]
    pub fn members(&self) -> &[ListedMember] {
        &self.members
    }

    /// Members found less those the reader is refused: exact unless
    /// [`Self::stopped`], then a lower bound; never below the listed count.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    /// Whether the deadline stopped the read or the check of what the reader
    /// may see.
    #[must_use]
    pub const fn stopped(&self) -> bool {
        self.stopped
    }

    fn occurrences(&self) -> usize {
        self.members
            .iter()
            .map(|member| member.occurrences.len())
            .sum()
    }
}

/// A set read failed on storage.
#[derive(Debug, thiserror::Error)]
pub enum RecallSetsError {
    #[error(transparent)]
    Set(#[from] SetsReadError),
    #[error("set holds predicate: {0}")]
    Holds(#[from] PredicateOpError),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
}

/// Execute the aggregate `work` planned, within the recall's deadline. A
/// recall that planned none gets no sets and reads nothing.
pub fn recall_sets(
    read: &ResidentRecallRead<'_>,
    work: &RankedRecallWork,
) -> Result<RecallSets, RecallSetsError> {
    let Some(aggregate) = work.aggregate() else {
        return Ok(RecallSets::default());
    };
    let deadline = read.deadline().expires_at();
    let mut sources = AdmittedSources::open(read)?;
    read_sets(
        SetScope {
            rtxn: read.transaction(),
            scope: read.scope(),
            now_unix_nanos: read.read_at(),
        },
        aggregate,
        Some(deadline),
        &mut sources,
    )
}

/// The quote of each of `memories` the reader is admitted to, each read once,
/// cut as a member's quote is around the spelling it is paired with; none
/// for a memory the reader may not read, and none read once `deadline` has
/// passed.
pub fn admitted_quotes<'s>(
    read: &ResidentRecallRead<'_>,
    memories: impl IntoIterator<Item = (MemoryId, Option<&'s str>)>,
    deadline: Instant,
) -> Result<HashMap<MemoryId, OccurrenceQuote>, RecallSetsError> {
    let mut sources = AdmittedSources::open(read)?;
    let mut quotes = HashMap::new();
    for (memory, anchor) in memories {
        if quotes.contains_key(&memory) {
            continue;
        }
        if Instant::now() >= deadline {
            break;
        }
        if let Some(text) = sources.admitted_text(memory)? {
            quotes.insert(memory, quote_of(&text, anchor));
        }
    }
    Ok(quotes)
}

/// The snapshot one request's sets are read from.
#[derive(Clone, Copy)]
struct SetScope<'a> {
    rtxn: &'a ReadTransaction,
    scope: RowScope,
    now_unix_nanos: u64,
}

/// The memories occurrences cite, as the recall's reader may read them.
trait OccurrenceSources: MemoryOccurredTimes {
    /// Whether the reader is admitted to `memory`.
    fn admits(&mut self, memory: MemoryId) -> Result<bool, RecallSetsError>;

    /// The text of `memory`, or `None` when the reader is not admitted to it
    /// or it is gone. An admitted memory without text reads as empty.
    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallSetsError>;
}

struct AdmittedSources<'r, 'a> {
    read: &'r ResidentRecallRead<'a>,
    memories: redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
    text: TextReader<'a>,
}

impl<'r, 'a> AdmittedSources<'r, 'a> {
    fn open(read: &'r ResidentRecallRead<'a>) -> Result<Self, ResidentSpaceRecordsError> {
        Ok(Self {
            read,
            memories: read.transaction().open_table(MEMORIES_TABLE)?,
            text: read.source_text_reader()?,
        })
    }
}

impl AdmittedSources<'_, '_> {
    /// The row of `memory`, when the reader is admitted to it.
    fn admitted_row(&self, memory: MemoryId) -> Result<Option<MemoryMetadata>, redb::StorageError> {
        let key = memory.to_be_bytes();
        Ok(self
            .memories
            .get(key)?
            .map(|row| row.value())
            .filter(|row| row.memory_id_bytes == key && self.read.admits_source(row)))
    }
}

impl OccurrenceSources for AdmittedSources<'_, '_> {
    fn admits(&mut self, memory: MemoryId) -> Result<bool, RecallSetsError> {
        Ok(self
            .admitted_row(memory)
            .map_err(ResidentSpaceRecordsError::from)?
            .is_some())
    }

    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallSetsError> {
        let Some(row) = self
            .admitted_row(memory)
            .map_err(ResidentSpaceRecordsError::from)?
        else {
            return Ok(None);
        };
        let text = self
            .text
            .get_string_of_row(&row)
            .map_err(ResidentSpaceRecordsError::from)?;
        Ok(Some(text.unwrap_or_default()))
    }
}

impl MemoryOccurredTimes for AdmittedSources<'_, '_> {
    /// The memory's said-at instant as its row carries it; `None` when its
    /// source names no time or one before the Unix epoch.
    fn occurred_at(&mut self, memory: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
        let Some(row) = self.admitted_row(memory).map_err(OccurredTimeError::new)? else {
            return Ok(None);
        };
        Ok(row
            .said_at_unix_nanos()
            .and_then(|nanos| u64::try_from(nanos).ok()))
    }
}

/// Read every planned set from `at` until `deadline`, then keep what the
/// reader may see and quote each member's first occurrence.
fn read_sets(
    at: SetScope<'_>,
    aggregate: &AggregateOperator,
    deadline: Option<Instant>,
    sources: &mut dyn OccurrenceSources,
) -> Result<RecallSets, RecallSetsError> {
    let holds = HoldsPredicate::resolve(at.rtxn)?;
    let mut budget = SetReadBudget::new(deadline);
    let mut views: Vec<SetView> = Vec::with_capacity(aggregate.reads().len());
    for planned in aggregate.reads() {
        if budget.stopped() {
            break;
        }
        views.push(read_set(
            at.rtxn,
            at.scope,
            &with_holds(planned, holds),
            at.now_unix_nanos,
            &mut budget,
            &mut *sources,
        )?);
    }
    mark_shared_pairs(&mut views);

    let mut admitted = Admitted {
        sources,
        deadline,
        seen: HashMap::new(),
        stopped: false,
    };
    let mut sets = Vec::with_capacity(views.len());
    for view in views {
        let set = admitted.set(view)?;
        let shaped =
            set.total >= SET_SHAPE_MEMBERS || set.occurrences() >= SET_SHAPE_MEMBERS as usize;
        if set.members.is_empty() || !shaped {
            continue;
        }
        sets.push(set);
    }

    let mut quotes = HashMap::new();
    for set in &sets {
        for member in &set.members {
            let Some(first) = member.occurrences.first() else {
                continue;
            };
            if quotes.contains_key(&first.memory) || admitted.past_deadline() {
                continue;
            }
            if let Some(text) = admitted.sources.admitted_text(first.memory)? {
                quotes.insert(first.memory, quote_of(&text, value_anchor(&member.value)));
            }
        }
    }
    tracing::debug!(
        planned = aggregate.reads().len() as u64,
        returned = sets.len() as u64,
        rows_read = budget.rows_read(),
        stopped = budget.stopped(),
        "recall sets read"
    );
    Ok(RecallSets { sets, quotes })
}

/// `planned` with every relation reading bound to the holds predicate alone
/// read as the holder's holdings.
fn with_holds(planned: &SetQuery, holds: Option<HoldsPredicate>) -> SetQuery {
    let Some(holds) = holds else {
        return planned.clone();
    };
    let spans = planned
        .spans()
        .iter()
        .map(|span| {
            let readings = span
                .readings()
                .iter()
                .map(|reading| match reading {
                    SetReading::Relation(senses) if senses.senses() == [holds.id()] => {
                        SetReading::Holds(holds)
                    }
                    other => other.clone(),
                })
                .collect();
            SetSpan::new(readings).unwrap_or_else(|_| span.clone())
        })
        .collect();
    SetQuery::new(planned.holder(), spans).unwrap_or_else(|_| planned.clone())
}

/// Mark the members two holders' sets under the same spans share.
fn mark_shared_pairs(views: &mut [SetView]) {
    for split in 1..views.len() {
        let (earlier, later) = views.split_at_mut(split);
        let current = &mut later[0];
        for other in earlier {
            mark_shared(other, current);
        }
    }
}

/// The occurrence memories one request has checked, and whether the deadline
/// stopped it from checking more.
struct Admitted<'s> {
    sources: &'s mut dyn OccurrenceSources,
    deadline: Option<Instant>,
    seen: HashMap<MemoryId, bool>,
    stopped: bool,
}

impl Admitted<'_> {
    fn past_deadline(&mut self) -> bool {
        if !self.stopped && self.deadline.is_some_and(|at| Instant::now() >= at) {
            self.stopped = true;
        }
        self.stopped
    }

    /// `view` without the occurrences the reader is refused, or could not be
    /// checked before the deadline, and without the members left with none.
    fn set(&mut self, view: SetView) -> Result<RecalledSet, RecallSetsError> {
        let mut members = Vec::with_capacity(view.members().len());
        let mut refused = 0u32;
        let mut unverified = false;
        let mut any_refused = false;
        for member in view.members() {
            let mut kept = member.clone();
            kept.occurrences.clear();
            let mut refused_here = 0usize;
            for occurrence in &member.occurrences {
                match self.admits(occurrence.memory)? {
                    Some(true) => kept.occurrences.push(*occurrence),
                    Some(false) => refused_here += 1,
                    None => unverified = true,
                }
            }
            any_refused |= refused_here > 0;
            if kept.occurrences.is_empty() {
                if refused_here > 0 && refused_here == member.occurrences.len() {
                    refused += 1;
                } else {
                    unverified = true;
                }
                continue;
            }
            members.push(kept);
        }
        let total = view
            .total()
            .saturating_sub(refused)
            .max(u32::try_from(members.len()).unwrap_or(u32::MAX));
        let withheld = any_refused || unverified;
        Ok(RecalledSet {
            stopped: view.stopped() || unverified,
            relaxed: view.relaxed().to_vec(),
            occurrences: view
                .occurrences()
                .iter()
                .map(|counts| counts.filter(|_| !withheld))
                .collect(),
            query: view.query().clone(),
            members,
            total,
        })
    }

    /// Whether the reader is admitted to `memory`; `None` once the deadline
    /// stopped further checks.
    fn admits(&mut self, memory: MemoryId) -> Result<Option<bool>, RecallSetsError> {
        if let Some(admitted) = self.seen.get(&memory) {
            return Ok(Some(*admitted));
        }
        if self.past_deadline() {
            return Ok(None);
        }
        let admitted = self.sources.admits(memory)?;
        self.seen.insert(memory, admitted);
        Ok(Some(admitted))
    }
}

/// The text a member's value is spelled with in its memory, when it is a
/// literal.
fn value_anchor(value: &StatementObject) -> Option<&str> {
    match value {
        StatementObject::Value(StatementValue::Text(text)) => {
            Some(text.trim()).filter(|text| !text.is_empty())
        }
        _ => None,
    }
}

/// At most [`MAX_OCCURRENCE_QUOTE_BYTES`] of `text`, cut on character
/// boundaries: from the start of the sentence that spells `anchor` when the
/// anchor ends within the quote from there, else ending just past the anchor,
/// else from the start of the text.
fn quote_of(text: &str, anchor: Option<&str>) -> OccurrenceQuote {
    let start = anchor
        .and_then(|anchor| {
            let at = text
                .to_ascii_lowercase()
                .find(&anchor.to_ascii_lowercase())?;
            Some((at, at + anchor.len()))
        })
        .map_or(0, |(at, end)| {
            let sentence = text[..at]
                .rfind(['.', '!', '?', '\n'])
                .map_or(0, |stop| stop + 1);
            if end - sentence <= MAX_OCCURRENCE_QUOTE_BYTES {
                sentence
            } else {
                text.ceil_char_boundary(
                    end.saturating_sub(MAX_OCCURRENCE_QUOTE_BYTES).max(sentence),
                )
                .min(at)
            }
        });
    OccurrenceQuote::clipped(text[start..].trim_start())
}

#[cfg(test)]
#[path = "resident_exact_recall_sets_tests.rs"]
mod tests;
