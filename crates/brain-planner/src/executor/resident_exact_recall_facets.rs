//! Recall facets — the aggregate a recall planned, executed past the ranked
//! page.
//!
//! A recall whose slots bind a holder and a key carries an
//! [`AggregateOperator`]; every other recall carries none and gets no facets.
//! Each planned read is one [`read_facet`] of one holder under one key, and
//! every read of one request spends from one [`FacetBudget`]: its row and
//! occurrence bounds and the request deadline. A read the budget or the
//! deadline stopped is returned marked truncated, and no read starts after the
//! budget is spent.
//!
//! Facets never touch the ranked page: they are read beside it from the
//! statement indexes and returned as their own output, and no member memory is
//! admitted as a hit. Each listed occurrence instead carries a quote of at most
//! [`MAX_OCCURRENCE_QUOTE_BYTES`] from the memory that tells it.
//!
//! An occurrence of a member with no event time is dated by when its memory
//! was said: the said-at instant its row carries, from the source's
//! `created_at` (a calendar time shifted by its written UTC offset, read as UTC
//! without one). A memory whose source names no time leaves its occurrence
//! undated; when it was ingested is never used.
//!
//! An occurrence is listed only when the reader is admitted to its memory; a
//! member none of whose listed occurrences the reader is admitted to is not
//! returned. A facet is returned when, after that, it lists a member and has at
//! least two members or two occurrences: what one claim told once is already
//! the claim lane's answer, not a collection.

use std::collections::HashMap;
use std::time::Instant;

use brain_core::{EntityId, MemoryId, StatementObject, StatementValue};
use brain_metadata::facet::{
    mark_shared, read_facet, FacetBudget, FacetKey, FacetMember, FacetReadError, FacetView,
    HoldsPredicate, MemoryOccurredTimes, OccurredTimeError, OccurrenceCounts, Truncation,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{PredicateOpError, RowScope, TextReader};
use brain_protocol::ops::memory::{OccurrenceQuote, MAX_OCCURRENCE_QUOTE_BYTES};
use redb::{ReadTransaction, ReadableTable};

use crate::executor::{ResidentRecallRead, ResidentSpaceRecordsError};
use crate::plan::recall::{AggregateKey, AggregateOperator, RankedRecallWork};

/// The facets of one recall, in plan order, with the quote of every memory an
/// occurrence cites.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RecallFacets {
    facets: Vec<RecalledFacet>,
    quotes: HashMap<MemoryId, OccurrenceQuote>,
}

impl RecallFacets {
    #[must_use]
    pub fn facets(&self) -> &[RecalledFacet] {
        &self.facets
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.facets.is_empty()
    }

    /// The quote of an occurrence's memory; present for every listed
    /// occurrence.
    #[must_use]
    pub fn quote(&self, memory: MemoryId) -> Option<&OccurrenceQuote> {
        self.quotes.get(&memory)
    }
}

/// What one holder has under one key, as the reader may see it.
#[derive(Clone, Debug, PartialEq)]
pub struct RecalledFacet {
    holder: EntityId,
    key: FacetKey,
    members: Vec<FacetMember>,
    total: u32,
    truncation: Option<Truncation>,
    occurrences: Option<OccurrenceCounts>,
}

impl RecalledFacet {
    #[must_use]
    pub const fn holder(&self) -> EntityId {
        self.holder
    }

    #[must_use]
    pub const fn key(&self) -> &FacetKey {
        &self.key
    }

    /// Listed members, each with at least one listed occurrence.
    #[must_use]
    pub fn members(&self) -> &[FacetMember] {
        &self.members
    }

    /// Members scanned, less those the reader is refused; never below the
    /// listed count.
    #[must_use]
    pub const fn total(&self) -> u32 {
        self.total
    }

    #[must_use]
    pub const fn truncation(&self) -> Option<Truncation> {
        self.truncation
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncation.is_some()
    }

    /// The holder's occurrences under the key, each counted once however
    /// often it was told; absent for holdings and facts, and when the reader
    /// is refused a memory the facet cites.
    #[must_use]
    pub const fn occurrence_counts(&self) -> Option<OccurrenceCounts> {
        self.occurrences
    }

    fn occurrences(&self) -> u32 {
        self.members
            .iter()
            .map(|member| member.occurrence_total)
            .sum()
    }
}

/// A facet read failed on storage.
#[derive(Debug, thiserror::Error)]
pub enum RecallFacetsError {
    #[error(transparent)]
    Facet(#[from] FacetReadError),
    #[error("facet holds predicate: {0}")]
    Holds(#[from] PredicateOpError),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
}

/// Execute the aggregate `work` planned, within the recall's deadline. A
/// recall that planned none gets no facets and reads nothing.
pub fn recall_facets(
    read: &ResidentRecallRead<'_>,
    work: &RankedRecallWork,
) -> Result<RecallFacets, RecallFacetsError> {
    let Some(aggregate) = work.aggregate() else {
        return Ok(RecallFacets::default());
    };
    let deadline = read.deadline().expires_at();
    let mut sources = AdmittedSources::open(read)?;
    read_facets(
        FacetScope {
            rtxn: read.transaction(),
            scope: read.scope(),
            now_unix_nanos: read.read_at(),
        },
        aggregate,
        (FacetBudget::for_request(Some(deadline)), Some(deadline)),
        &mut sources,
    )
}

/// The quote of each of `memories` the reader is admitted to, each read once,
/// cut as an occurrence's quote is around the spelling it is paired with;
/// none for a memory the reader may not read, and none read once `deadline`
/// has passed.
pub fn admitted_quotes<'s>(
    read: &ResidentRecallRead<'_>,
    memories: impl IntoIterator<Item = (MemoryId, Option<&'s str>)>,
    deadline: Instant,
) -> Result<HashMap<MemoryId, OccurrenceQuote>, RecallFacetsError> {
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

/// The snapshot one request's facets are read from.
#[derive(Clone, Copy)]
struct FacetScope<'a> {
    rtxn: &'a ReadTransaction,
    scope: RowScope,
    now_unix_nanos: u64,
}

/// The memories occurrences cite, as the recall's reader may read them.
trait OccurrenceSources: MemoryOccurredTimes {
    /// The text of `memory`, or `None` when the reader is not admitted to it
    /// or it is gone. An admitted memory without text reads as empty.
    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallFacetsError>;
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
    fn admitted_text(&mut self, memory: MemoryId) -> Result<Option<String>, RecallFacetsError> {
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

/// Read every planned facet from `at`, spending `budget` until `deadline`,
/// then keep what the reader may see and render each listed occurrence's
/// quote.
fn read_facets(
    at: FacetScope<'_>,
    aggregate: &AggregateOperator,
    (mut budget, deadline): (FacetBudget, Option<Instant>),
    sources: &mut dyn OccurrenceSources,
) -> Result<RecallFacets, RecallFacetsError> {
    let holds = HoldsPredicate::resolve(at.rtxn)?;
    let mut views: Vec<FacetView> = Vec::with_capacity(aggregate.reads().len());
    for planned in aggregate.reads() {
        if budget.exhausted().is_some() {
            break;
        }
        let key = facet_key(planned.key(), holds);
        views.push(read_facet(
            at.rtxn,
            at.scope,
            planned.holder(),
            &key,
            at.now_unix_nanos,
            &mut budget,
            &mut *sources,
        )?);
    }
    mark_shared_pairs(&mut views);

    let mut admitted = Admitted {
        sources,
        deadline,
        texts: HashMap::new(),
        stopped: false,
    };
    let mut facets = Vec::with_capacity(views.len());
    for view in &views {
        let facet = admitted.facet(view)?;
        if facet.members.is_empty() || (facet.total < 2 && facet.occurrences() < 2) {
            continue;
        }
        facets.push(facet);
    }

    let mut quotes = HashMap::new();
    for facet in &facets {
        for member in &facet.members {
            let anchor = value_anchor(&member.value);
            for occurrence in &member.occurrences {
                if let Some(text) = admitted
                    .texts
                    .get(&occurrence.memory)
                    .and_then(Option::as_ref)
                {
                    quotes
                        .entry(occurrence.memory)
                        .or_insert_with(|| quote_of(text, anchor));
                }
            }
        }
    }
    tracing::debug!(
        planned = aggregate.reads().len() as u64,
        read = views.len() as u64,
        returned = facets.len() as u64,
        rows_left = u64::from(budget.rows_left()),
        stop = budget.exhausted().map(truncation_label),
        "recall facets read"
    );
    Ok(RecallFacets { facets, quotes })
}

/// The store's key for a planned key: a relation bound to the holds predicate
/// alone is the holder's holdings.
fn facet_key(key: &AggregateKey, holds: Option<HoldsPredicate>) -> FacetKey {
    match key {
        AggregateKey::Relation(senses) => match holds {
            Some(holds) if senses.senses() == [holds.id()] => FacetKey::Holds(holds),
            _ => FacetKey::Relation(senses.clone()),
        },
        AggregateKey::Class(class) => FacetKey::Class(*class),
    }
}

/// Mark the members two holders' facets under one key share.
fn mark_shared_pairs(views: &mut [FacetView]) {
    for split in 1..views.len() {
        let (earlier, later) = views.split_at_mut(split);
        let current = &mut later[0];
        for other in earlier {
            mark_shared(other, current);
        }
    }
}

/// The occurrence memories one request has opened, and whether the deadline
/// stopped it from opening more.
struct Admitted<'s> {
    sources: &'s mut dyn OccurrenceSources,
    deadline: Option<Instant>,
    /// `None` for a memory the reader is refused.
    texts: HashMap<MemoryId, Option<String>>,
    stopped: bool,
}

impl Admitted<'_> {
    /// `view` without the occurrences the reader is refused, or could not be
    /// shown before the deadline, and without the members left with none.
    fn facet(&mut self, view: &FacetView) -> Result<RecalledFacet, RecallFacetsError> {
        let mut members = Vec::with_capacity(view.members().len());
        let mut refused = 0u32;
        let mut unverified = false;
        let mut any_refused = false;
        for member in view.members() {
            let mut kept = member.clone();
            kept.occurrences.clear();
            let mut refused_here = 0u32;
            for occurrence in &member.occurrences {
                match self.admits(occurrence.memory)? {
                    Some(true) => kept.occurrences.push(*occurrence),
                    Some(false) => refused_here += 1,
                    None => unverified = true,
                }
            }
            kept.occurrence_total = kept.occurrence_total.saturating_sub(refused_here);
            any_refused |= refused_here > 0;
            if kept.occurrences.is_empty() {
                if refused_here > 0 && refused_here as usize == member.occurrences.len() {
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
        let truncation = view.truncation().or_else(|| {
            unverified.then_some(if self.stopped {
                Truncation::Deadline
            } else {
                Truncation::Budget
            })
        });
        Ok(RecalledFacet {
            holder: view.holder(),
            key: view.key().clone(),
            members,
            total,
            truncation,
            occurrences: view.occurrences().filter(|_| !any_refused),
        })
    }

    /// Whether the reader is admitted to `memory`; `None` once the deadline
    /// stopped further reads.
    fn admits(&mut self, memory: MemoryId) -> Result<Option<bool>, RecallFacetsError> {
        if let Some(text) = self.texts.get(&memory) {
            return Ok(Some(text.is_some()));
        }
        if self.stopped || self.deadline.is_some_and(|at| Instant::now() >= at) {
            self.stopped = true;
            return Ok(None);
        }
        let text = self.sources.admitted_text(memory)?;
        let admitted = text.is_some();
        self.texts.insert(memory, text);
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

fn truncation_label(truncation: Truncation) -> &'static str {
    match truncation {
        Truncation::Members => "members",
        Truncation::Budget => "budget",
        Truncation::Deadline => "deadline",
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_facets_tests.rs"]
mod tests;
