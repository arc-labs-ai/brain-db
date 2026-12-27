use std::collections::HashSet;

use brain_index::tantivy_shard::LexicalFrontier;
use brain_index::{
    LexicalError, LexicalFilters, LexicalGenerationIdentity, LexicalQuery, LexicalRetrieverConfig,
    SpaceAddress,
};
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

use super::super::postings::{
    CheckedLexicalFrontier, LexicalCoverage, LexicalCoverageRefusal, LexicalOverlay, LOOKUP_STEPS,
};
use super::coverage::COVERAGE_POOL;
use super::cue_terms::WeightedCue;
use super::{
    keep_best, lexical_terms, order_lane, GenerationKeyError, LexicalCounters, LexicalRetriever,
    LexicalTraversal, MemoryId, MemoryKind, MemoryMetadata, RankedItem, RankedItemId, RecallRead,
    RecallResult, RecallTxnOverlay, ResidentSpaceUse, SpeakerCue, SubjectDataKeys, SubjectId,
};

use brain_index::tantivy_shard::{MAX_CONTENT_TERMS, MAX_CONTENT_TERM_BYTES};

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

/// The committed memories a pending encode of `overlay` rewrites: their
/// committed text no longer counts in the transaction's view.
/// The deepest lexical rank the lane hands fusion: its best candidates by its
/// own score, never more than coverage selection reads. Before weighing, a
/// candidate only the lexical lane offers at lexical rank `r` follows the
/// `r − 1` lexical candidates above it in fused order, so past this depth
/// selection would read it only after reading a full pool ahead of it; a
/// candidate another lane also ranks keeps that lane's vote and loses at most
/// `1 / (rrf_k + LEXICAL_DEPTH + 1)` of its fused score. The search behind
/// the lane reads every match only while some rows are not yet covered by the
/// text index; once it covers the snapshot, the search itself stops at the
/// depth.
pub const LEXICAL_DEPTH: usize = COVERAGE_POOL;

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

pub struct MemoryLexicalSearch<'a> {
    retriever: Option<&'a dyn LexicalRetriever>,
    previous: Option<LexicalFrontier>,
    sessions: &'a [u64],
    kind: Option<MemoryKind>,
}

impl<'a> MemoryLexicalSearch<'a> {
    pub fn new(retriever: Option<&'a dyn LexicalRetriever>, sessions: &'a [u64]) -> Self {
        Self {
            retriever,
            previous: None,
            sessions,
            kind: None,
        }
    }

    /// The highest frontier already admitted by the reader owner for this generation.
    pub fn with_previous(mut self, previous: LexicalFrontier) -> Self {
        self.previous = Some(previous);
        self
    }

    pub fn with_kind(mut self, kind: Option<MemoryKind>) -> Self {
        self.kind = kind;
        self
    }
}

pub struct MemoryLexicalWork<'a, A, F> {
    cue: &'a str,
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
        cue: &'a str,
        terms: &'a WeightedCue,
        candidate_ceiling: usize,
        accepts: &'a A,
        keys: &'a mut F,
    ) -> Self {
        Self {
            cue,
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryLexicalFallback {
    NoReader,
    SearchFailed,
    QueryRejected,
    SearchTimedOut,
    UnprovenFrontier,
    RecordsFrontierUnavailable,
    Frontier(LexicalCoverageRefusal),
    MalformedHits,
    InconsistentCoveredHit,
    ShortlistLimit,
    MissingCoveredMatch,
}

impl From<MemoryLexicalFallback> for brain_protocol::ops::memory::RecallTraceLexicalFallback {
    fn from(reason: MemoryLexicalFallback) -> Self {
        use MemoryLexicalFallback as Fallback;
        match reason {
            Fallback::NoReader => Self::NoReader,
            Fallback::SearchFailed => Self::SearchFailed,
            Fallback::QueryRejected => Self::QueryRejected,
            Fallback::SearchTimedOut => Self::SearchTimedOut,
            Fallback::UnprovenFrontier => Self::UnprovenFrontier,
            Fallback::RecordsFrontierUnavailable => Self::RecordsFrontierUnavailable,
            Fallback::Frontier(LexicalCoverageRefusal::WrongGeneration) => Self::WrongGeneration,
            Fallback::Frontier(LexicalCoverageRefusal::AheadOfRecords) => Self::AheadOfRecords,
            Fallback::Frontier(LexicalCoverageRefusal::Regressed) => Self::Regressed,
            Fallback::MalformedHits => Self::MalformedHits,
            Fallback::InconsistentCoveredHit => Self::InconsistentCoveredHit,
            Fallback::ShortlistLimit => Self::ShortlistLimit,
            Fallback::MissingCoveredMatch => Self::MissingCoveredMatch,
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum MemoryLexicalProvenance {
    Native(MemoryLexicalFallback),
    Partitioned {
        frontier: LexicalFrontier,
        /// Positions in the merged ranking whose raw score came from Tantivy.
        tantivy_ranks: Vec<u32>,
    },
}

pub struct MemoryLexicalRanking {
    items: Vec<RankedItem>,
    provenance: MemoryLexicalProvenance,
}

impl MemoryLexicalRanking {
    pub fn into_parts(self) -> (Vec<RankedItem>, MemoryLexicalProvenance) {
        (self.items, self.provenance)
    }
}

struct CoveredHits {
    frontier: CheckedLexicalFrontier,
    /// The frontier covers every row of the snapshot: no row was written past
    /// it, so there is no uncovered partition and no postings traversal.
    whole: bool,
    /// The hits whose rows the frontier covers in the recall's snapshot.
    covered: HashSet<MemoryId>,
    eligible: Vec<RankedItem>,
}

pub fn merge_memory_lexical<K, A, F>(
    (resident, read): (&ResidentSpaceUse, RecallRead<'_>),
    searcher_frontier: MemoryLexicalSearch<'_>,
    slots: &RecallSlots,
    work: MemoryLexicalWork<'_, A, F>,
    trace: Option<&mut RecallTraceSink>,
) -> RecallResult<MemoryLexicalRanking>
where
    K: SubjectDataKeys,
    A: Fn(&MemoryMetadata) -> bool,
    F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
{
    let MemoryLexicalWork {
        cue,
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
        (searcher_frontier.sessions.is_empty()
            || searcher_frontier.sessions.contains(&row.session_id))
            && searcher_frontier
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

    let query = searcher_frontier
        .retriever
        .map(|_| memory_query((cue, terms), speakers, &searcher_frontier, slots));
    let depth = candidate_ceiling.min(LEXICAL_DEPTH);
    let covered = match query.as_ref() {
        Some(query) => covered_memory_hits(
            (resident, read),
            &searcher_frontier,
            query,
            (candidate_ceiling, depth),
            overlay,
            &accepts,
        )?,
        None => Err(MemoryLexicalFallback::NoReader),
    };
    let mut native = |coverage: Option<&LexicalCoverage<'_>>| {
        let traversal = LexicalTraversal::new(candidate_ceiling, || {
            Ok::<_, QueryExecutionError>(read.context.check()?)
        })
        .with_speakers(speakers)
        .with_lexical_overlay(overlay)
        .with_coverage(coverage);
        let traversal = match counters.as_deref_mut() {
            Some(counters) => traversal.with_counters(counters),
            None => traversal,
        };
        resident.lexical_candidates_checked(
            read.snapshot.txn,
            (read.table, |id| Ok(read.ranked_memory(id)?)),
            terms.index_terms(),
            &accepts,
            keys,
            traversal,
        )
    };

    let mut merge_dropped = 0;
    let ranking = match covered {
        Ok(mut covered) if covered.whole => {
            merge_dropped = keep_best(&mut covered.eligible, depth);
            order_lane(&mut covered.eligible);
            let (ranking, dropped) = merge_ranked(Vec::new(), covered, depth);
            merge_dropped += dropped;
            Ok(ranking)
        }
        Ok(mut covered) => {
            let coverage = LexicalCoverage::new(covered.frontier, &covered.covered);
            let mut uncovered = native(Some(&coverage))?;
            if coverage.missed_match() {
                Err(MemoryLexicalFallback::MissingCoveredMatch)
            } else {
                // Each partition's ranks past the depth can never be merged in.
                merge_dropped =
                    keep_best(&mut uncovered, depth) + keep_best(&mut covered.eligible, depth);
                order_lane(&mut uncovered);
                order_lane(&mut covered.eligible);
                let (ranking, dropped) = merge_ranked(uncovered, covered, depth);
                merge_dropped += dropped;
                Ok(ranking)
            }
        }
        Err(reason) => Err(reason),
    };
    let ranking = match ranking {
        Ok(ranking) => ranking,
        Err(reason) => {
            let mut items = native(None)?;
            merge_dropped = keep_best(&mut items, depth);
            order_lane(&mut items);
            MemoryLexicalRanking {
                items,
                provenance: MemoryLexicalProvenance::Native(reason),
            }
        }
    };

    if let Some(counters) = counters.as_deref_mut() {
        counters.drop_candidates(merge_dropped);
    }
    read.context.check()?;
    if let Some(trace) = trace {
        record_lexical_trace(
            trace,
            &ranking,
            terms.index_terms(),
            speakers,
            query.as_ref(),
            depth,
            counters.as_deref(),
        );
    }
    Ok(ranking)
}

/// The text index's hits for `query` whose rows its frontier covers in the
/// recall's snapshot. When the frontier reaches the snapshot's tip and no
/// pending write shadows the index, every row is covered: the search asks
/// for the `depth` best hits, and asks again for twice as many while too few
/// of them are eligible and more remain, never past `ceiling`. Otherwise it
/// asks for every hit up to `ceiling`, so the postings traversal can check
/// the uncovered rows against a complete shortlist.
fn covered_memory_hits(
    (resident, read): (&ResidentSpaceUse, RecallRead<'_>),
    source: &MemoryLexicalSearch<'_>,
    query: &LexicalQuery,
    (ceiling, depth): (usize, usize),
    overlay: Option<LexicalOverlay<'_>>,
    accepts: &impl Fn(&MemoryMetadata) -> bool,
) -> RecallResult<Result<CoveredHits, MemoryLexicalFallback>> {
    use MemoryLexicalFallback as Fallback;

    let Some(retriever) = source.retriever else {
        return Ok(Err(Fallback::NoReader));
    };
    let owner = read.context.scope().identity();
    let Ok(identity) = LexicalGenerationIdentity::new(
        *owner.namespace().as_bytes(),
        *owner.space().0.as_bytes(),
        *owner.generation().as_bytes(),
    ) else {
        return Ok(Err(Fallback::Frontier(
            LexicalCoverageRefusal::WrongGeneration,
        )));
    };
    let pinned = read.snapshot.frontier()?;
    if pinned.next_lsn() == 0 && pinned.memory_rows() != 0 {
        return Ok(Err(Fallback::RecordsFrontierUnavailable));
    }
    let pinned_lsn = pinned.applied_lsn();
    let complete = ceiling.saturating_add(1);
    let mut top_k = if overlay.is_none() {
        depth.max(1).min(complete)
    } else {
        complete
    };
    loop {
        let config = LexicalRetrieverConfig {
            top_k,
            min_score: Some(f32::MIN_POSITIVE),
            ..LexicalRetrieverConfig::default()
        };
        read.context.check()?;
        let result = retriever.retrieve_memory(
            SpaceAddress::new(resident.records.namespace, owner.space()),
            identity,
            query,
            &config,
        );
        read.context.check()?;
        let (hits, frontier) = match result {
            Ok(result) => result.into_parts(),
            Err(LexicalError::QueryParseFailed(_)) => return Ok(Err(Fallback::QueryRejected)),
            Err(LexicalError::Timeout(_)) => return Ok(Err(Fallback::SearchTimedOut)),
            Err(LexicalError::Internal(_)) => return Ok(Err(Fallback::SearchFailed)),
            Err(LexicalError::Withdrawn { .. }) => return Ok(Err(Fallback::NoReader)),
        };
        let Some(frontier) = frontier else {
            return Ok(Err(Fallback::UnprovenFrontier));
        };
        let frontier =
            match CheckedLexicalFrontier::check(frontier, identity, pinned_lsn, source.previous) {
                Ok(frontier) => frontier,
                Err(reason) => return Ok(Err(Fallback::Frontier(reason))),
            };
        let at_pinned_tip = frontier.frontier().through_lsn() == pinned_lsn;
        let whole = at_pinned_tip && overlay.is_none();
        if !whole && top_k < complete {
            top_k = complete;
            continue;
        }
        if hits.len() > ceiling {
            return Ok(Err(Fallback::ShortlistLimit));
        }
        let more = hits.len() == top_k;
        let mut ids = HashSet::with_capacity(hits.len());
        let mut eligible = Vec::with_capacity(hits.len());
        let mut covered = HashSet::with_capacity(hits.len());
        for hit in hits {
            read.context.check()?;
            let RankedItemId::Memory(id) = hit.id else {
                return Ok(Err(Fallback::MalformedHits));
            };
            if id.namespace() != resident.records.namespace
                || !hit.score.is_finite()
                || hit.score <= 0.0
                || !ids.insert(id)
            {
                return Ok(Err(Fallback::MalformedHits));
            }
            if overlay.is_some_and(|overlay| overlay.shadows(id)) {
                continue;
            }
            let Some(row) = read.ranked_memory(id)? else {
                if at_pinned_tip {
                    return Ok(Err(Fallback::InconsistentCoveredHit));
                }
                continue;
            };
            if frontier.covers(&row) {
                covered.insert(id);
                if accepts(&row) {
                    eligible.push(hit);
                }
            }
        }
        if whole && more && eligible.len() < depth && top_k < complete {
            top_k = top_k.saturating_mul(2).min(complete);
            continue;
        }
        return Ok(Ok(CoveredHits {
            frontier,
            whole,
            covered,
            eligible,
        }));
    }
}
fn memory_query(
    (cue, terms): (&str, &WeightedCue),
    speakers: Option<&SpeakerCue>,
    source: &MemoryLexicalSearch<'_>,
    slots: &RecallSlots,
) -> LexicalQuery {
    let content_terms = if slots.has_structured_match() {
        cue.split_whitespace()
            .filter(|surface| terms.carries_weight(surface))
            .take(MAX_CONTENT_TERMS)
            .map(str::to_owned)
            .collect()
    } else {
        Vec::new()
    };
    LexicalQuery {
        terms: terms.query_terms().to_vec(),
        speaker_cue: speakers
            .filter(|cue| !cue.is_empty())
            .map(|_| cue.to_owned()),
        content_terms,
        filters: LexicalFilters {
            memory_kind: source.kind,
            session_ids: source.sessions.to_vec(),
            record_time_ns: slots
                .time()
                .resolved()
                .and_then(|time| time.record_as_of_unix_nanos)
                .map(|at| 0..=at),
            ..LexicalFilters::default()
        },
        ..LexicalQuery::default()
    }
}

/// Interleaves the two ranked partitions by rank and keeps the first
/// `ceiling`; returns the ranking and how many candidates it dropped.
fn merge_ranked(
    native: Vec<RankedItem>,
    covered: CoveredHits,
    ceiling: usize,
) -> (MemoryLexicalRanking, u64) {
    let count = native.len() + covered.eligible.len();
    let kept = count.min(ceiling);
    let mut items = Vec::with_capacity(kept);
    let mut tantivy_ranks = Vec::with_capacity(covered.eligible.len());
    let frontier = covered.frontier.frontier();
    let mut native = native.into_iter().peekable();
    let mut tantivy = covered.eligible.into_iter().peekable();
    while let Some((item, from_tantivy)) = match (native.peek(), tantivy.peek()) {
        (Some(left), Some(right))
            if left.rank < right.rank
                || (left.rank == right.rank
                    && super::ranked_id_order(left.id, right.id).is_lt()) =>
        {
            native.next().map(|item| (item, false))
        }
        (_, Some(_)) => tantivy.next().map(|item| (item, true)),
        _ => native.next().map(|item| (item, false)),
    } {
        if items.len() == kept {
            break;
        }
        let mut item = item;
        item.rank = items.len() as u32 + 1;
        if from_tantivy {
            tantivy_ranks.push(item.rank);
        }
        items.push(item);
    }
    let ranking = MemoryLexicalRanking {
        items,
        provenance: MemoryLexicalProvenance::Partitioned {
            frontier,
            tantivy_ranks,
        },
    };
    (ranking, (count - kept) as u64)
}

fn record_lexical_trace(
    trace: &mut RecallTraceSink,
    ranking: &MemoryLexicalRanking,
    terms: &HashSet<String>,
    speakers: Option<&SpeakerCue>,
    query: Option<&LexicalQuery>,
    ceiling: usize,
    counters: Option<&LexicalCounters>,
) {
    let tantivy_count = match &ranking.provenance {
        MemoryLexicalProvenance::Partitioned { tantivy_ranks, .. } => {
            record_backend(
                trace,
                TraceReadBackend::Tantivy,
                ceiling,
                tantivy_ranks.len(),
                None,
            );
            if let Some(query) = query {
                record_tantivy_clauses(trace, query);
            }
            tantivy_ranks.len()
        }
        MemoryLexicalProvenance::Native(_) => 0,
    };
    // The lane's candidate row carries the stop when it left matches out.
    let candidate_stop = counters
        .is_some_and(|counters| counters.candidates_dropped() > 0)
        .then_some(RecallTraceStop::CandidateLimit);
    record_backend(
        trace,
        TraceReadBackend::NativePostings,
        ceiling,
        ranking.items.len() - tantivy_count,
        candidate_stop,
    );
    if let Some(counters) = counters {
        trace.record(TraceRow::Lane(RecallTraceLaneBudget {
            lexical_fallback: None,
            lane: RecallTraceLane::MemoryLexical,
            statement_bucket: None,
            backend: Some(TraceReadBackend::NativePostings),
            work: RecallTraceWork::PostingVisits,
            ceiling: match ranking.provenance {
                MemoryLexicalProvenance::Native(MemoryLexicalFallback::MissingCoveredMatch) => {
                    2 * LOOKUP_STEPS
                }
                _ => LOOKUP_STEPS,
            },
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

fn record_tantivy_clauses(trace: &mut RecallTraceSink, query: &LexicalQuery) {
    if !query.filters.session_ids.is_empty() {
        record_clause(
            trace,
            TracePostingField::Session,
            RecallTraceClauseKind::Filter,
            None,
        );
    }
    if query.filters.record_time_ns.is_some() {
        record_clause(
            trace,
            TracePostingField::RecordTime,
            RecallTraceClauseKind::Filter,
            None,
        );
    }
    if query.filters.memory_kind.is_some() {
        record_clause(
            trace,
            TracePostingField::MemoryKind,
            RecallTraceClauseKind::Filter,
            None,
        );
    }
    if !query.filters.entity_ids.is_empty() {
        record_clause(
            trace,
            TracePostingField::Entity,
            RecallTraceClauseKind::Filter,
            None,
        );
    }
    let mut seen_terms = HashSet::new();
    let mut seen_pairs = HashSet::new();
    let mut previous = None;
    for surface in &query.content_terms {
        if surface.len() > MAX_CONTENT_TERM_BYTES {
            previous = None;
            continue;
        }
        for term in lexical_terms(surface) {
            if seen_terms.len() == MAX_CONTENT_TERMS {
                return;
            }
            if seen_terms.insert(term.clone()) {
                record_clause(
                    trace,
                    TracePostingField::Body,
                    RecallTraceClauseKind::Term,
                    Some(&term),
                );
            }
            if let Some(left) = previous.replace(term.clone()) {
                if seen_pairs.insert((left.clone(), term.clone())) {
                    let label = format!("{left} {term}");
                    record_clause(
                        trace,
                        TracePostingField::Body,
                        RecallTraceClauseKind::Phrase { slop: 2 },
                        Some(&label),
                    );
                }
            }
        }
    }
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
