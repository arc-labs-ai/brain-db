use std::collections::HashSet;

use brain_index::tantivy_shard::LexicalFrontier;
use brain_index::LexicalGenerationIdentity;
use brain_metadata::query_access::{ReadBudget, ScopedRead};
use brain_metadata::VersionId;
use brain_protocol::ops::memory::{
    RecallTraceClause, RecallTraceClauseKind, RecallTraceClauseOccurrence, RecallTraceLane,
    RecallTraceLaneBudget, RecallTraceStop, RecallTraceWork, TracePostingField, TraceReadBackend,
};
use brain_storage::wal::Lsn;

use crate::executor::{
    QueryExecutionError, RecallTraceSink, RecordsPhaseSnapshot, RequiredResidentReadError,
    ResidentReadFamily, ResidentRecallRead, TraceRow,
};
use crate::plan::recall::RecallSlots;
use crate::retrieval::{fusion::FusedItem, router::Retriever};

use super::super::postings::{LexicalOverlay, LOOKUP_STEPS};
use super::coverage::COVERAGE_POOL;
use super::cue_terms::WeightedCue;
use super::{
    keep_best, order_lane, GenerationKeyError, LexicalCounters, LexicalTraversal, MemoryId,
    MemoryKind, MemoryMetadata, RankedItem, RecallRead, RecallResult, RecallTxnOverlay,
    ResidentSpaceUse, SpeakerCue, SubjectDataKeys, SubjectId,
};

/// A covered lexical reader can nominate candidates for primary recheck.
pub struct CoveredLexicalRead<'a, 'pin> {
    pin: &'a ScopedRead<'pin>,
    through: u64,
}

impl CoveredLexicalRead<'_, '_> {
    pub fn recheck(
        &self,
        id: MemoryId,
        budget: &mut impl ReadBudget,
    ) -> Result<Option<VersionId>, RequiredResidentReadError> {
        let Some((version, row)) = self.pin.required_source(id, budget)? else {
            return Ok(None);
        };
        if row.encoded_at_lsn == 0 || row.encoded_at_lsn > self.through {
            return Err(RequiredResidentReadError::Publication);
        }
        Ok(Some(version))
    }
}

impl<'pin> ResidentRecallRead<'pin> {
    pub fn covered_lexical_reader(
        &self,
        phase: &RecordsPhaseSnapshot<'_>,
        frontier: LexicalFrontier,
    ) -> Result<CoveredLexicalRead<'_, 'pin>, RequiredResidentReadError> {
        let owner = phase.identity();
        let identity = LexicalGenerationIdentity::new(
            *owner.namespace().as_bytes(),
            *owner.space().0.as_bytes(),
            *owner.generation().as_bytes(),
        )
        .map_err(|_| RequiredResidentReadError::WrongGeneration)?;
        if frontier.identity() != identity {
            return Err(RequiredResidentReadError::WrongGeneration);
        }
        let through = frontier.through_lsn();
        self.current_accelerator(phase, owner, Lsn(through))?;
        Ok(CoveredLexicalRead {
            pin: self.required_pin(ResidentReadFamily::Sources)?,
            through,
        })
    }
}

/// The deepest lexical rank the lane hands fusion: its best candidates by its
/// own score, never more than coverage selection reads. Before weighing, a
/// candidate only the lexical lane offers at lexical rank `r` follows the
/// `r − 1` lexical candidates above it in fused order, so past this depth
/// selection would read it only after reading a full pool ahead of it; a
/// candidate another lane also ranks keeps that lane's vote and loses at most
/// `1 / (rrf_k + LEXICAL_DEPTH + 1)` of its fused score.
pub const LEXICAL_DEPTH: usize = COVERAGE_POOL;

/// The committed memories a pending encode of `overlay` rewrites: their
/// committed text no longer counts in the transaction's view.
pub fn pending_replacements(
    resident: &ResidentSpaceUse,
    read: &RecallRead<'_>,
    overlay: Option<&RecallTxnOverlay>,
) -> RecallResult<HashSet<MemoryId>> {
    let mut replacements = HashSet::new();
    if let Some(overlay) = overlay {
        for &id in overlay.encodes.keys() {
            read.context.check()?;
            if resident.read_memory_from(read.table, id)?.is_some() {
                replacements.insert(id);
            }
        }
    }
    Ok(replacements)
}
pub fn selects_assertion_posting(item: &FusedItem, slots: &RecallSlots) -> bool {
    slots
        .time()
        .resolved()
        .is_some_and(|time| time.event_from_unix_nanos.is_some())
        || item
            .contributing
            .iter()
            .any(|vote| vote.retriever == Retriever::Lexical)
}

/// Which memories the memory lexical lane may rank.
pub struct MemoryLexicalScope<'a> {
    sessions: &'a [u64],
    kind: Option<MemoryKind>,
}

impl<'a> MemoryLexicalScope<'a> {
    pub fn new(sessions: &'a [u64]) -> Self {
        Self {
            sessions,
            kind: None,
        }
    }

    pub fn with_kind(mut self, kind: Option<MemoryKind>) -> Self {
        self.kind = kind;
        self
    }
}

pub struct MemoryLexicalWork<'a, A, F> {
    terms: &'a WeightedCue,
    speakers: Option<&'a SpeakerCue>,
    overlay: Option<&'a RecallTxnOverlay>,
    candidate_ceiling: usize,
    accepts: &'a A,
    keys: &'a mut F,
    counters: Option<&'a mut LexicalCounters>,
}

impl<'a, A, F> MemoryLexicalWork<'a, A, F> {
    pub fn new(
        terms: &'a WeightedCue,
        candidate_ceiling: usize,
        accepts: &'a A,
        keys: &'a mut F,
    ) -> Self {
        Self {
            terms,
            speakers: None,
            overlay: None,
            candidate_ceiling,
            accepts,
            keys,
            counters: None,
        }
    }

    pub fn with_speakers(mut self, speakers: Option<&'a SpeakerCue>) -> Self {
        self.speakers = speakers;
        self
    }

    pub fn with_overlay(mut self, overlay: Option<&'a RecallTxnOverlay>) -> Self {
        self.overlay = overlay;
        self
    }

    pub fn with_counters(mut self, counters: Option<&'a mut LexicalCounters>) -> Self {
        self.counters = counters;
        self
    }
}

/// The memory lexical lane's ranking: the memories of the recall's snapshot
/// (with the transaction's pending writes applied) whose text postings hold
/// a weighted cue term or whose speaker the cue names, scored by the
/// snapshot's postings alone and ordered by that score, best `depth` first.
/// The ranking is a function of the snapshot: no search index is read, so
/// whether a background index has caught up never changes which memories
/// are ranked or their order. The postings walk is bounded by
/// [`LOOKUP_STEPS`] and the lane's candidate ceiling.
pub fn rank_memory_lexical<K, A, F>(
    (resident, read): (&ResidentSpaceUse, RecallRead<'_>),
    scope: MemoryLexicalScope<'_>,
    work: MemoryLexicalWork<'_, A, F>,
    trace: Option<&mut RecallTraceSink>,
) -> RecallResult<Vec<RankedItem>>
where
    K: SubjectDataKeys,
    A: Fn(&MemoryMetadata) -> bool,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let MemoryLexicalWork {
        terms,
        speakers,
        overlay,
        candidate_ceiling,
        accepts: accepts_source,
        keys,
        counters,
    } = work;
    read.context.check()?;
    if resident.identity() != read.context.scope().identity() {
        return Err(QueryExecutionError::ScopeMismatch);
    }
    let accepts = |row: &MemoryMetadata| {
        (scope.sessions.is_empty() || scope.sessions.contains(&row.session_id))
            && scope
                .kind
                .is_none_or(|kind| row.kind().is_ok_and(|actual| actual == kind))
            && accepts_source(row)
    };
    let replacements = pending_replacements(resident, &read, overlay)?;
    let overlay = overlay.map(|pending| LexicalOverlay::new(pending, &replacements));
    let mut trace_counters = LexicalCounters::default();
    let mut counters = match counters {
        Some(counters) => Some(counters),
        None => trace.is_some().then_some(&mut trace_counters),
    };
    let depth = candidate_ceiling.min(LEXICAL_DEPTH);
    let traversal = LexicalTraversal::new(candidate_ceiling, || {
        Ok::<_, QueryExecutionError>(read.context.check()?)
    })
    .with_speakers(speakers)
    .with_lexical_overlay(overlay);
    let traversal = match counters.as_deref_mut() {
        Some(counters) => traversal.with_counters(counters),
        None => traversal,
    };
    let mut items = resident.lexical_candidates_checked(
        read.snapshot.txn,
        (read.table, |id| Ok(read.ranked_memory(id)?)),
        terms.index_terms(),
        &accepts,
        keys,
        traversal,
    )?;
    let dropped = keep_best(&mut items, depth);
    order_lane(&mut items);
    if let Some(counters) = counters.as_deref_mut() {
        counters.drop_candidates(dropped);
    }
    read.context.check()?;
    if let Some(trace) = trace {
        record_lexical_trace(
            trace,
            &items,
            terms.index_terms(),
            speakers,
            depth,
            counters.as_deref(),
        );
    }
    Ok(items)
}

fn record_lexical_trace(
    trace: &mut RecallTraceSink,
    items: &[RankedItem],
    terms: &HashSet<String>,
    speakers: Option<&SpeakerCue>,
    ceiling: usize,
    counters: Option<&LexicalCounters>,
) {
    // The lane's candidate row carries the stop when it left matches out.
    let candidate_stop = counters
        .is_some_and(|counters| counters.candidates_dropped() > 0)
        .then_some(RecallTraceStop::CandidateLimit);
    record_backend(
        trace,
        TraceReadBackend::NativePostings,
        ceiling,
        items.len(),
        candidate_stop,
    );
    if let Some(counters) = counters {
        trace.record(TraceRow::Lane(RecallTraceLaneBudget {
            lexical_fallback: None,
            lane: RecallTraceLane::MemoryLexical,
            statement_bucket: None,
            backend: Some(TraceReadBackend::NativePostings),
            work: RecallTraceWork::PostingVisits,
            ceiling: LOOKUP_STEPS,
            consumed: counters.posting_entries(),
            first_stop: counters
                .stopped_at_work_limit()
                .then_some(RecallTraceStop::WorkLimit),
        }));
    }
    let mut terms: Vec<_> = terms.iter().collect();
    terms.sort_unstable();
    for term in terms {
        record_clause(
            trace,
            TracePostingField::Body,
            RecallTraceClauseKind::Term,
            Some(term),
        );
    }
    if speakers.is_some_and(|cue| !cue.is_empty()) {
        record_clause(
            trace,
            TracePostingField::Speaker,
            RecallTraceClauseKind::Term,
            None,
        );
    }
}

fn record_backend(
    trace: &mut RecallTraceSink,
    backend: TraceReadBackend,
    ceiling: usize,
    count: usize,
    first_stop: Option<RecallTraceStop>,
) {
    trace.record(TraceRow::Lane(RecallTraceLaneBudget {
        lexical_fallback: None,
        lane: RecallTraceLane::MemoryLexical,
        statement_bucket: None,
        backend: Some(backend),
        work: RecallTraceWork::Candidates,
        ceiling: ceiling as u64,
        consumed: count as u64,
        first_stop,
    }));
}

fn record_clause(
    trace: &mut RecallTraceSink,
    field: TracePostingField,
    kind: RecallTraceClauseKind,
    label: Option<&str>,
) {
    trace.record(TraceRow::Clause(RecallTraceClause {
        lane: RecallTraceLane::MemoryLexical,
        field,
        occurrence: if kind == RecallTraceClauseKind::Filter {
            RecallTraceClauseOccurrence::Required
        } else {
            RecallTraceClauseOccurrence::Optional
        },
        kind,
        label: label.map(str::to_owned),
    }));
}
