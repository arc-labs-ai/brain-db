//! Lexical candidates read from the RECALL's own snapshot of the generation's
//! postings tables.

use std::cell::Cell;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_index::{
    tantivy_shard::{tokenizer::lexical_terms, LexicalFrontier, SpeakerCue},
    LexicalGenerationIdentity, RankedItem,
};
use brain_metadata::tables::lexical_postings::{
    has_speaker_postings, require_lexical_key, CorpusReader, CorpusStats, DerivedPostingsReader,
    LEXICAL_FORWARD_TABLE,
};
use brain_metadata::{
    lexical_key, LexicalAnalyzer, LexicalPostingsError, LexicalTermKey, PostingsReader, TermDigest,
};

use super::exact_recall::{ranked, RecallTxnOverlay};
use brain_core::{Bm25Config, MemoryId, RetrievalTuning, SpaceId};
use redb::{ReadableMultimapTable, ReadableTableMetadata};

use super::{
    GenerationKeyError, MemoryMetadata, ResidentSpaceRecordsError, ResidentSpaceUse,
    SubjectDataKeys, SubjectId,
};

pub const LOOKUP_STEPS: u64 = 262_144;

/// The weight of a memory's derived terms against its text in BM25F: a
/// derived occurrence counts as this fraction of a text occurrence, and the
/// derived field has no length normalisation of its own.
pub const DERIVED_TERM_WEIGHT: f64 = 0.4;

/// The term analyzer for indexing and recall.
#[derive(Clone, Copy, Default)]
pub struct ProcessLexicalAnalyzer;

impl LexicalAnalyzer for ProcessLexicalAnalyzer {
    fn terms(&self, text: &str, out: &mut Vec<String>) {
        out.extend(lexical_terms(text));
    }
}

#[derive(Default)]
pub struct LexicalCounters {
    source_rows: u64,
    posting_entries: u64,
    predicate: PredicateWork,
    pending_dead: u64,
    pending_scored: u64,
    overlay_elapsed: Duration,
    candidates_dropped: u64,
    stopped_at_work_limit: bool,
}

impl LexicalCounters {
    pub const fn source_rows(&self) -> u64 {
        self.source_rows
    }

    pub const fn posting_entries(&self) -> u64 {
        self.posting_entries
    }

    pub fn visit_pending(&mut self, dead: bool) {
        self.source_rows = self.source_rows.saturating_add(1);
        self.pending_dead = self.pending_dead.saturating_add(u64::from(dead));
    }

    pub fn accepts_pending(&mut self, predicate: impl FnOnce() -> bool) -> bool {
        self.predicate.evaluate(predicate)
    }

    pub fn score_pending(&mut self) {
        self.pending_scored = self.pending_scored.saturating_add(1);
    }

    pub const fn pending_dead(&self) -> u64 {
        self.pending_dead
    }

    pub const fn pending_scored(&self) -> u64 {
        self.pending_scored
    }

    pub const fn overlay_elapsed(&self) -> Duration {
        self.overlay_elapsed
    }

    pub fn into_predicate(self) -> PredicateWork {
        self.predicate
    }

    /// Candidates the lane dropped to stay within its budget, keeping its
    /// best-scored.
    pub const fn candidates_dropped(&self) -> u64 {
        self.candidates_dropped
    }

    pub fn drop_candidates(&mut self, dropped: u64) {
        self.candidates_dropped = self.candidates_dropped.saturating_add(dropped);
    }

    /// Whether the lane stopped reading postings at its lookup-step budget.
    pub const fn stopped_at_work_limit(&self) -> bool {
        self.stopped_at_work_limit
    }
}

#[derive(Default)]
pub struct PredicateWork {
    evaluations: u64,
    rejections: u64,
    accepted: u64,
    elapsed: Duration,
}

impl PredicateWork {
    pub fn evaluate(&mut self, predicate: impl FnOnce() -> bool) -> bool {
        let started = Instant::now();
        let accepted = predicate();
        self.elapsed = self.elapsed.saturating_add(started.elapsed());
        self.evaluations = self.evaluations.saturating_add(1);
        self.rejections = self.rejections.saturating_add(u64::from(!accepted));
        self.accepted = self.accepted.saturating_add(u64::from(accepted));
        accepted
    }

    pub const fn evaluations(&self) -> u64 {
        self.evaluations
    }

    pub const fn rejections(&self) -> u64 {
        self.rejections
    }

    pub const fn accepted(&self) -> u64 {
        self.accepted
    }

    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LexicalCoverageRefusal {
    WrongGeneration,
    AheadOfRecords,
    Regressed,
}

#[derive(Clone, Copy)]
pub struct CheckedLexicalFrontier(LexicalFrontier);

impl CheckedLexicalFrontier {
    pub fn check(
        frontier: LexicalFrontier,
        identity: LexicalGenerationIdentity,
        pinned_lsn: u64,
        previous: Option<LexicalFrontier>,
    ) -> Result<Self, LexicalCoverageRefusal> {
        if frontier.identity() != identity {
            return Err(LexicalCoverageRefusal::WrongGeneration);
        }
        let through = frontier
            .through_for(identity, pinned_lsn)
            .ok_or(LexicalCoverageRefusal::AheadOfRecords)?;
        if previous
            .filter(|previous| previous.identity() == identity)
            .is_some_and(|previous| through < previous.through_lsn())
        {
            return Err(LexicalCoverageRefusal::Regressed);
        }
        Ok(Self(frontier))
    }

    pub const fn frontier(self) -> LexicalFrontier {
        self.0
    }

    pub fn covers(self, row: &MemoryMetadata) -> bool {
        (1..=self.0.through_lsn()).contains(&row.encoded_at_lsn)
    }
}

pub struct LexicalCoverage<'a> {
    frontier: CheckedLexicalFrontier,
    search_hits: &'a HashSet<MemoryId>,
    missing_match: Cell<bool>,
}

impl<'a> LexicalCoverage<'a> {
    pub fn new(frontier: CheckedLexicalFrontier, search_hits: &'a HashSet<MemoryId>) -> Self {
        Self {
            frontier,
            search_hits,
            missing_match: Cell::new(false),
        }
    }

    pub fn missed_match(&self) -> bool {
        self.missing_match.get()
    }

    /// Whether the covering index answers for `row`, so the native postings
    /// leave it out.
    fn covers(&self, row: &MemoryMetadata) -> bool {
        self.frontier.covers(row)
    }

    fn excludes(&self, row: &MemoryMetadata) -> bool {
        if self.frontier.covers(row) {
            // A covered current match must be present in the complete shortlist.
            if !self.search_hits.contains(&row.memory_id()) {
                self.missing_match.set(true);
            }
            return true;
        }
        false
    }
}

#[derive(Clone, Copy)]
pub struct LexicalOverlay<'a> {
    pending: &'a RecallTxnOverlay,
    replacements: Option<&'a HashSet<MemoryId>>,
}

impl<'a> LexicalOverlay<'a> {
    pub fn new(pending: &'a RecallTxnOverlay, replacements: &'a HashSet<MemoryId>) -> Self {
        Self {
            pending,
            replacements: Some(replacements),
        }
    }

    pub fn shadows(self, id: MemoryId) -> bool {
        self.pending.is_tombstoned(id) || self.replacements.is_some_and(|ids| ids.contains(&id))
    }

    fn shadowed(self) -> impl Iterator<Item = MemoryId> + 'a {
        self.pending.forgotten_memories().iter().copied().chain(
            self.replacements
                .into_iter()
                .flat_map(HashSet::iter)
                .copied()
                .filter(move |&id| !self.pending.is_tombstoned(id)),
        )
    }
}

pub struct LexicalTraversal<'a, C> {
    candidate_ceiling: usize,
    checkpoint: C,
    counters: Option<&'a mut LexicalCounters>,
    overlay: Option<LexicalOverlay<'a>>,
    speakers: Option<&'a SpeakerCue>,
    coverage: Option<&'a LexicalCoverage<'a>>,
}

impl<'a, C> LexicalTraversal<'a, C> {
    pub fn new(candidate_ceiling: usize, checkpoint: C) -> Self {
        Self {
            candidate_ceiling,
            checkpoint,
            counters: None,
            overlay: None,
            speakers: None,
            coverage: None,
        }
    }

    pub fn with_speakers(self, speakers: Option<&'a SpeakerCue>) -> Self {
        Self { speakers, ..self }
    }

    pub fn with_overlay(self, overlay: &'a RecallTxnOverlay) -> Self {
        self.with_lexical_overlay(Some(LexicalOverlay {
            pending: overlay,
            replacements: None,
        }))
    }

    pub fn with_lexical_overlay(self, overlay: Option<LexicalOverlay<'a>>) -> Self {
        Self { overlay, ..self }
    }

    pub fn with_coverage(self, coverage: Option<&'a LexicalCoverage<'a>>) -> Self {
        Self { coverage, ..self }
    }

    pub fn with_counters(self, counters: &'a mut LexicalCounters) -> Self {
        Self {
            counters: Some(counters),
            ..self
        }
    }
}

impl ResidentSpaceUse {
    pub fn lexical_candidates_checked<K: SubjectDataKeys, E: From<ResidentSpaceRecordsError>>(
        &self,
        source: &redb::ReadTransaction,
        memories: &redb::ReadOnlyTable<[u8; 16], MemoryMetadata>,
        terms: &HashSet<String>,
        accepts: &impl Fn(&MemoryMetadata) -> bool,
        keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
        traversal: LexicalTraversal<'_, impl FnMut() -> Result<(), E>>,
    ) -> Result<Vec<RankedItem>, E> {
        let LexicalTraversal {
            candidate_ceiling,
            mut checkpoint,
            mut counters,
            overlay,
            speakers,
            coverage,
        } = traversal;
        checkpoint()?;
        if terms.is_empty() {
            let Some(speaker_cue) = speakers.filter(|cue| !cue.is_empty()) else {
                return Ok(Vec::new());
            };
            if !has_speaker_postings(source).map_err(ResidentSpaceRecordsError::from)? {
                let Some(overlay) = overlay else {
                    return Ok(Vec::new());
                };
                // Pending speaker matches have a fixed score independent of the body corpus.
                let scorer = Bm25Scorer::new(RetrievalTuning::active().bm25, 1.0);
                let started = counters.as_ref().map(|_| Instant::now());
                let mut matches = Vec::new();
                overlay.pending.lexical_candidates(
                    &mut checkpoint,
                    (&scorer, &HashMap::new(), Some(speaker_cue)),
                    accepts,
                    candidate_ceiling as u64,
                    &mut matches,
                    counters.as_deref_mut(),
                )?;
                if let (Some(started), Some(work)) = (started, counters) {
                    work.overlay_elapsed = work.overlay_elapsed.saturating_add(started.elapsed());
                }
                checkpoint()?;
                return Ok(matches);
            }
        }
        let rows = memories.len().map_err(ResidentSpaceRecordsError::from)?;
        let (key, postings) = match open_lexical_lane(
            source,
            rows,
            keys,
            self.records.namespace.raw(),
            self.identity().space(),
        )? {
            LexicalLane::Empty if overlay.is_none() => return Ok(Vec::new()),
            LexicalLane::Empty => (
                None,
                Box::new(PostingsReader::open(source).map_err(ResidentSpaceRecordsError::from)?),
            ),
            LexicalLane::Ready { key, postings } => (Some(key), postings),
        };
        let corpus = postings
            .corpus(source)
            .map_err(ResidentSpaceRecordsError::from)?;
        let derived_postings = key
            .is_some()
            .then(|| DerivedPostingsReader::open(source))
            .transpose()
            .map_err(ResidentSpaceRecordsError::from)?;
        let overlay_start = overlay.and(counters.as_ref()).map(|_| Instant::now());
        let overlay_corpus = overlay
            .map(|overlay| {
                OverlayCorpus::read(
                    source,
                    &corpus,
                    overlay,
                    key.as_ref(),
                    terms,
                    &mut checkpoint,
                )
            })
            .transpose()?;
        if let (Some(start), Some(work)) = (overlay_start, counters.as_deref_mut()) {
            work.overlay_elapsed = work.overlay_elapsed.saturating_add(start.elapsed());
        }
        let mut matches = HashMap::new();
        let mut terms: Vec<_> = terms.iter().map(String::as_str).collect();
        terms.sort_unstable();
        // A lane out of lookup steps stops reading and ranks what it has read.
        let mut lookup_steps_left = LOOKUP_STEPS;
        let mut lookup = || -> Result<bool, E> {
            checkpoint()?;
            let Some(left) = lookup_steps_left.checked_sub(1) else {
                return Ok(false);
            };
            lookup_steps_left = left;
            Ok(true)
        };
        let mut stopped_at_work_limit = false;
        let mut dropped = 0_u64;
        let stats = overlay_corpus
            .as_ref()
            .map_or_else(|| corpus.stats(), |view| view.stats);
        let scorer = Bm25Scorer::new(RetrievalTuning::active().bm25, stats.average_length());
        let mut overlay_terms = HashMap::new();
        let probes = terms.into_iter().map(|term| (term, false)).chain(
            speakers
                .into_iter()
                .flat_map(SpeakerCue::aliases)
                .map(|name| (name, true)),
        );
        let mut probed = Vec::new();
        for (term, speaker) in probes {
            if !lookup()? {
                stopped_at_work_limit = true;
                break;
            }
            let digest = key.as_ref().map(|key| {
                if speaker {
                    key.speaker_digest(term)
                } else {
                    key.digest(term)
                }
            });
            let term_postings = digest
                .as_ref()
                .map(|digest| postings.term_postings(digest))
                .transpose()
                .map_err(ResidentSpaceRecordsError::from)?;
            let derived = match (&derived_postings, &digest) {
                (Some(reader), Some(digest)) if !speaker => Some(
                    reader
                        .term_postings(digest)
                        .map_err(ResidentSpaceRecordsError::from)?,
                ),
                _ => None,
            };
            let df = if speaker {
                None
            } else {
                let df = term_postings
                    .as_ref()
                    .map_or(0, |postings| postings.document_frequency());
                Some(match &overlay_corpus {
                    Some(view) => view
                        .document_frequency(term, digest.as_ref(), df)
                        .map_err(ResidentSpaceRecordsError::from)?,
                    None => df,
                })
            };
            probed.push((term, df, term_postings, derived));
        }
        // A lane that may fill reads the rarest terms first, so the partial
        // scores it keeps its best by carry the cue's most selective terms;
        // speaker aliases stay last.
        let admissible: u64 = probed.iter().filter_map(|(_, df, _, _)| *df).sum();
        if admissible > candidate_ceiling as u64 {
            probed.sort_by_key(|(_, df, _, _)| (df.is_none(), *df));
        }
        'terms: for (term, df, term_postings, derived) in probed {
            let idf = match df {
                None => 0.0,
                Some(df) => {
                    let idf = stats
                        .inverse_document_frequency(df)
                        .map_err(ResidentSpaceRecordsError::from)?;
                    if overlay.is_some() {
                        overlay_terms.insert(term, idf);
                    }
                    idf
                }
            };
            let speaker = df.is_none();
            // A memory's derived terms never repeat its text's terms, so a
            // derived posting is the term's only field in that memory.
            let fields = term_postings
                .into_iter()
                .flatten()
                .map(|posting| (posting, false))
                .chain(derived.into_iter().flatten().map(|posting| (posting, true)));
            for (posting, derived) in fields {
                if !lookup()? {
                    stopped_at_work_limit = true;
                    break 'terms;
                }
                let (id, frequency) = posting.map_err(ResidentSpaceRecordsError::from)?;
                if let Some(work) = counters.as_deref_mut() {
                    work.posting_entries = work.posting_entries.saturating_add(1);
                }
                if overlay.is_some_and(|overlay| overlay.shadows(id)) {
                    continue;
                }
                let Some(row) = self.read_memory_from(memories, id)? else {
                    continue;
                };
                let accepted = match counters.as_deref_mut() {
                    Some(work) => work.predicate.evaluate(|| accepts(&row)),
                    None => accepts(&row),
                };
                // The covering index answers for a covered memory; its derived
                // terms are not a match that index missed.
                if derived && coverage.is_some_and(|coverage| coverage.covers(&row)) {
                    continue;
                }
                if accepted && !coverage.is_some_and(|coverage| coverage.excludes(&row)) {
                    // A lane holding twice its budget keeps only its best
                    // before it admits another memory.
                    if matches.len() >= candidate_ceiling.saturating_mul(2).max(1)
                        && !matches.contains_key(&id)
                    {
                        dropped = dropped
                            .saturating_add(keep_best_matches(&mut matches, candidate_ceiling));
                    }
                    let candidate = matches.entry(id);
                    let (length_norm, score) = match candidate {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(entry) => {
                            let length =
                                corpus.length(id).map_err(ResidentSpaceRecordsError::from)?;
                            entry.insert((scorer.length_norm(length), 0.0))
                        }
                    };
                    if speaker {
                        if *score == 0.0 {
                            *score = 1.0;
                        }
                    } else if derived {
                        *score += scorer.derived_term_score(idf, frequency);
                    } else {
                        *score += scorer.term_score(idf, frequency, *length_norm);
                    }
                }
            }
        }
        dropped = dropped.saturating_add(keep_best_matches(&mut matches, candidate_ceiling));
        if let Some(work) = counters.as_deref_mut() {
            work.drop_candidates(dropped);
            work.stopped_at_work_limit |= stopped_at_work_limit;
        }
        let mut ranked_matches: Vec<_> = matches
            .into_iter()
            .map(|(id, (_, score))| ranked(id, score as f32))
            .collect();
        if let Some(overlay) = overlay {
            let started = counters.as_ref().map(|_| Instant::now());
            overlay.pending.lexical_candidates(
                &mut checkpoint,
                (&scorer, &overlay_terms, speakers),
                accepts,
                candidate_ceiling as u64,
                &mut ranked_matches,
                counters.as_deref_mut(),
            )?;
            if let (Some(started), Some(work)) = (started, counters) {
                work.overlay_elapsed = work.overlay_elapsed.saturating_add(started.elapsed());
            }
        }
        checkpoint()?;
        Ok(ranked_matches)
    }
}

/// Keeps the `ceiling` best-scored accumulators (equal scores in id order)
/// and returns how many it dropped. Linear in the accumulators held.
fn keep_best_matches(matches: &mut HashMap<MemoryId, (f64, f64)>, ceiling: usize) -> u64 {
    if matches.len() <= ceiling {
        return 0;
    }
    let dropped = (matches.len() - ceiling) as u64;
    let Some(last) = ceiling.checked_sub(1) else {
        matches.clear();
        return dropped;
    };
    let order = |left: &(f64, MemoryId), right: &(f64, MemoryId)| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
    };
    let mut scored: Vec<_> = matches
        .iter()
        .map(|(id, (_, score))| (*score, *id))
        .collect();
    let (_, cutoff, _) = scored.select_nth_unstable_by(last, order);
    let cutoff = *cutoff;
    matches.retain(|id, (_, score)| order(&(*score, *id), &cutoff).is_le());
    dropped
}

struct OverlayCorpus<'a> {
    stats: CorpusStats,
    added: HashMap<&'a str, u64>,
    removed: HashMap<[u8; 32], u64>,
}

impl<'a> OverlayCorpus<'a> {
    fn read<E: From<ResidentSpaceRecordsError>>(
        source: &redb::ReadTransaction,
        corpus: &CorpusReader,
        overlay: LexicalOverlay<'_>,
        key: Option<&LexicalTermKey>,
        terms: &'a HashSet<String>,
        mut checkpoint: impl FnMut() -> Result<(), E>,
    ) -> Result<Self, E> {
        let mut stats = corpus.stats();
        let mut shadowed = overlay.shadowed().peekable();
        let mut removed: HashMap<_, u64> = key
            .filter(|_| shadowed.peek().is_some())
            .into_iter()
            .flat_map(|key| terms.iter().map(|term| (*key.digest(term).as_bytes(), 0)))
            .collect();
        let mut forward = None;
        for id in shadowed {
            checkpoint()?;
            let old = corpus
                .indexed_length(id)
                .map_err(ResidentSpaceRecordsError::from)?;
            stats = stats
                .replace_document(old, None)
                .map_err(ResidentSpaceRecordsError::from)?;
            if old.is_none_or(|length| length == 0) {
                continue;
            }
            if forward.is_none() {
                forward = Some(
                    source
                        .open_multimap_table(LEXICAL_FORWARD_TABLE)
                        .map_err(ResidentSpaceRecordsError::from)?,
                );
            }
            let rows = forward
                .as_ref()
                .expect("forward index is open")
                .get(id.to_be_bytes())
                .map_err(ResidentSpaceRecordsError::from)?;
            for row in rows {
                checkpoint()?;
                let (digest, _) = row.map_err(ResidentSpaceRecordsError::from)?.value();
                if let Some(count) = removed.get_mut(&digest) {
                    *count += 1;
                }
            }
        }
        let mut added = HashMap::new();
        for pending in overlay.pending.indexed_encodes() {
            checkpoint()?;
            stats = stats
                .replace_document(None, Some(pending.lexical_length()))
                .map_err(ResidentSpaceRecordsError::from)?;
            for (term, _) in pending.lexical_terms() {
                checkpoint()?;
                if let Some(query_term) = terms.get(term) {
                    *added.entry(query_term.as_str()).or_insert(0) += 1;
                }
            }
        }
        Ok(Self {
            stats,
            added,
            removed,
        })
    }

    fn document_frequency(
        &self,
        term: &str,
        digest: Option<&TermDigest>,
        committed: u64,
    ) -> Result<u64, LexicalPostingsError> {
        let removed = digest
            .and_then(|digest| self.removed.get(digest.as_bytes()))
            .copied()
            .unwrap_or(0);
        let added = self.added.get(term).copied().unwrap_or(0);
        committed
            .checked_sub(removed)
            .and_then(|count| count.checked_add(added))
            .ok_or(LexicalPostingsError::CorpusStats)
    }
}

pub struct Bm25Scorer {
    tuning: Bm25Config,
    average_length: f64,
}

impl Bm25Scorer {
    fn new(tuning: Bm25Config, average_length: f64) -> Self {
        Self {
            tuning,
            average_length,
        }
    }

    pub fn length_norm(&self, length: u32) -> f64 {
        1.0 - self.tuning.b() + self.tuning.b() * f64::from(length) / self.average_length
    }

    // Lucene BM25 uses tf / (tf + k1 * length_norm).
    // https://lucene.apache.org/core/10_3_1/core/org/apache/lucene/search/similarities/BM25Similarity.html
    pub fn term_score(&self, idf: f64, frequency: u32, length_norm: f64) -> f64 {
        let frequency = f64::from(frequency);
        idf * (frequency / (frequency + self.tuning.k1() * length_norm))
    }

    /// BM25F of a term a memory holds only among its derived terms:
    /// `frequency` weighed by [`DERIVED_TERM_WEIGHT`], without length
    /// normalisation, under the text's inverse document frequency.
    pub fn derived_term_score(&self, idf: f64, frequency: u32) -> f64 {
        let frequency = DERIVED_TERM_WEIGHT * f64::from(frequency);
        idf * (frequency / (frequency + self.tuning.k1()))
    }
}

/// What the lexical lane reads in one snapshot.
enum LexicalLane {
    /// The generation has no memories and no term key: there is nothing to match.
    Empty,
    Ready {
        key: LexicalTermKey,
        postings: Box<PostingsReader>,
    },
}

/// Open the generation's authenticated term key and postings from one snapshot.
/// A generation with neither a key nor memory rows has no lexical candidates.
fn open_lexical_lane<K: SubjectDataKeys>(
    source: &redb::ReadTransaction,
    memory_rows: u64,
    keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    namespace_id: u32,
    space: SpaceId,
) -> Result<LexicalLane, ResidentSpaceRecordsError> {
    match require_lexical_key(source) {
        Ok(()) => {}
        Err(LexicalPostingsError::KeyAbsent) if memory_rows == 0 => return Ok(LexicalLane::Empty),
        Err(error) => return Err(error.into()),
    }
    let space_keys = keys(None).map_err(ResidentSpaceRecordsError::from)?;
    let key = lexical_key(source, Some(&space_keys), namespace_id, space)?;
    Ok(LexicalLane::Ready {
        key,
        postings: Box::new(PostingsReader::open(source)?),
    })
}

/// The sum of the document frequencies of `cue`'s distinct terms in `source`'s
/// postings, read under the generation's term key: an upper bound on the memories
/// the lexical lane matches. One key lookup per term; no posting is read. A cue
/// with no terms sums to zero. `None` when the space key or the term key does not
/// open, a refusal the lexical lane reports itself when it runs.
pub fn cue_document_frequency<K: SubjectDataKeys>(
    source: &redb::ReadTransaction,
    cue: &str,
    keys: impl FnOnce(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    namespace_id: u32,
    space: SpaceId,
) -> Result<Option<u64>, ResidentSpaceRecordsError> {
    let analyzer = ProcessLexicalAnalyzer;
    let mut analyzed = Vec::new();
    analyzer.terms(cue, &mut analyzed);
    let terms: HashSet<String> = analyzed.into_iter().collect();
    if terms.is_empty() {
        return Ok(Some(0));
    }
    let Ok(space_keys) = keys(None) else {
        return Ok(None);
    };
    let key = match lexical_key(source, Some(&space_keys), namespace_id, space) {
        Ok(key) => key,
        Err(LexicalPostingsError::Storage(cause)) => {
            return Err(LexicalPostingsError::Storage(cause).into())
        }
        Err(_) => return Ok(None),
    };
    let postings = PostingsReader::open(source)?;
    let mut sum = 0_u64;
    for term in &terms {
        sum = sum.saturating_add(postings.document_frequency(&key.digest(term))?);
    }
    Ok(Some(sum))
}

/// The number of memories the generation's postings index, and for each of
/// `terms` (analyzed) the number of those memories whose text holds it, read
/// under the generation's term key. `None` when the space key or the term key
/// does not open, a refusal the lexical lane reports itself when it runs.
/// The memory count and, per term of `terms`, how many memories hold it in
/// their text postings, as the recall's transaction sees them: `overlay`'s
/// pending encodes are counted and the memories it forgets or rewrites are
/// not. `None` when the space's term key does not open.
pub fn cue_term_postings<K: SubjectDataKeys, E: From<ResidentSpaceRecordsError>>(
    source: &redb::ReadTransaction,
    terms: &[String],
    keys: impl FnOnce(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    (namespace_id, space): (u32, SpaceId),
    overlay: Option<LexicalOverlay<'_>>,
    checkpoint: impl FnMut() -> Result<(), E>,
) -> Result<Option<(u64, Vec<u64>)>, E> {
    let Ok(space_keys) = keys(None) else {
        return Ok(None);
    };
    let key = match lexical_key(source, Some(&space_keys), namespace_id, space) {
        Ok(key) => key,
        Err(LexicalPostingsError::Storage(cause)) => {
            return Err(
                ResidentSpaceRecordsError::from(LexicalPostingsError::Storage(cause)).into(),
            )
        }
        Err(_) => return Ok(None),
    };
    let postings = PostingsReader::open(source).map_err(ResidentSpaceRecordsError::from)?;
    let corpus = postings
        .corpus(source)
        .map_err(ResidentSpaceRecordsError::from)?;
    let committed = terms
        .iter()
        .map(|term| postings.document_frequency(&key.digest(term)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(ResidentSpaceRecordsError::from)?;
    let Some(overlay) = overlay else {
        return Ok(Some((corpus.stats().documents(), committed)));
    };
    let wanted: HashSet<String> = terms.iter().cloned().collect();
    let view = OverlayCorpus::read(source, &corpus, overlay, Some(&key), &wanted, checkpoint)?;
    let held = terms
        .iter()
        .zip(committed)
        .map(|(term, df)| view.document_frequency(term, Some(&key.digest(term)), df))
        .collect::<Result<Vec<_>, _>>()
        .map_err(ResidentSpaceRecordsError::from)?;
    Ok(Some((view.stats.documents(), held)))
}

#[cfg(test)]
mod lexical_lane_tests {
    use brain_core::{MemoryId, ShardId};
    use brain_metadata::{
        ensure_lexical_key, insert_terms, InMemoryEntityKeys, LexicalPostingsError,
    };
    use redb::ReadableDatabase;
    use uuid::Uuid;

    use super::*;

    const NS: u32 = 7;

    fn space() -> SpaceId {
        SpaceId(Uuid::from_bytes([1; 16]))
    }

    fn db() -> (tempfile::TempDir, redb::Database) {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = redb::Database::create(dir.path().join("records.redb")).expect("open");
        (dir, db)
    }

    fn open(
        db: &redb::Database,
        rows: u64,
        seed: u8,
    ) -> Result<LexicalLane, ResidentSpaceRecordsError> {
        let read = db.begin_read().expect("read");
        let mut keys = |_: Option<SubjectId>| Ok(InMemoryEntityKeys::new([seed; 32]));
        open_lexical_lane(&read, rows, &mut keys, NS, space())
    }

    fn refusal(result: Result<LexicalLane, ResidentSpaceRecordsError>) -> LexicalPostingsError {
        match result {
            Err(ResidentSpaceRecordsError::LexicalPostings(error)) => error,
            Err(other) => panic!("untyped refusal: {other}"),
            Ok(_) => panic!("lane opened"),
        }
    }

    #[test]
    fn lexical_lane_refuses_without_key() {
        let (_dir, db) = db();
        assert_eq!(refusal(open(&db, 1, 0x11)), LexicalPostingsError::KeyAbsent);
    }

    #[test]
    fn lexical_lane_refuses_rows_without_key() {
        let (_dir, db) = db();
        assert_eq!(refusal(open(&db, 3, 0x11)), LexicalPostingsError::KeyAbsent);
    }

    #[test]
    fn lexical_lane_empty_generation_returns_no_hits() {
        let (_dir, db) = db();
        assert!(matches!(open(&db, 0, 0x11), Ok(LexicalLane::Empty)));
    }

    #[test]
    fn lexical_lane_refuses_when_the_term_key_does_not_open() {
        let (_dir, db) = db();
        let writer = InMemoryEntityKeys::new([0x11; 32]);
        let write = db.begin_write().expect("write");
        ensure_lexical_key(&write, Some(&writer), NS, space()).expect("mint");
        write.commit().expect("commit");
        assert_eq!(
            refusal(open(&db, 1, 0x22)),
            LexicalPostingsError::KeyUnreadable
        );
    }

    #[test]
    fn lexical_lane_reads_postings_filed_under_the_generation_key() {
        let (_dir, db) = db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let write = db.begin_write().expect("write");
        let key = ensure_lexical_key(&write, Some(&keys), NS, space()).expect("mint");
        let id = MemoryId::pack(ShardId::from(1u16).into(), 1, 1);
        insert_terms(&write, id, &[key.digest("cat")]).expect("file");
        write.commit().expect("commit");

        let Ok(LexicalLane::Ready {
            key: lane_key,
            postings,
        }) = open(&db, 1, 0x11)
        else {
            panic!("lane not ready")
        };
        let found: Vec<_> = postings
            .memories(&lane_key.digest("cat"))
            .expect("lookup")
            .collect::<Result<_, _>>()
            .expect("ids");
        assert_eq!(found, vec![id]);
    }
}

#[cfg(test)]
mod resident_space_postings_tests {

    use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, TrustTier};
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
    use brain_metadata::{ensure_lexical_key, insert_terms, InMemoryEntityKeys, MetadataDb};

    use super::super::{tests::commit_grouped_forget, RecordsPhaseSnapshot};
    use super::*;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const SEED: u8 = 0x11;

    fn space() -> SpaceId {
        SpaceId::from([8; 16])
    }

    fn fixture_identity() -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([7; 16]),
            space(),
            uuid::Uuid::from_bytes([9; 16]),
        )
        .unwrap()
    }

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(NAMESPACE.raw(), slot, 1)
    }

    /// `rows` memories; every one holds "common", only the first holds "alpha".
    fn generation(rows: u64) -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let keys = InMemoryEntityKeys::new([SEED; 32]);
        let digests = |key: &LexicalTermKey, text: &str| {
            let mut terms = Vec::new();
            ProcessLexicalAnalyzer.terms(text, &mut terms);
            terms
                .iter()
                .map(|term| key.digest(term))
                .collect::<Vec<_>>()
        };
        let txn = db.write_txn().unwrap();
        let key = ensure_lexical_key(&txn, Some(&keys), NAMESPACE.raw(), space()).unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for slot in 1..=rows {
                let id = memory(slot);
                let row = MemoryMetadata::new_active(
                    id,
                    NAMESPACE,
                    space(),
                    SessionId(1),
                    slot,
                    1,
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    1,
                );
                memories.insert(id.to_be_bytes(), &row).unwrap();
            }
        }
        for slot in 1..=rows {
            let text = if slot == 1 { "alpha common" } else { "common" };
            insert_terms(&txn, memory(slot), &digests(&key, text)).unwrap();
        }
        txn.open_table(NEXT_LSN_TABLE)
            .unwrap()
            .insert((), 2)
            .unwrap();
        txn.commit().unwrap();
        (dir, db)
    }

    fn estimate(db: &MetadataDb, cue: &str, seed: u8) -> Option<u64> {
        RecordsPhaseSnapshot::read_fixture(db, fixture_identity(), |snapshot| {
            snapshot.stats_with(|txn| {
                cue_document_frequency(
                    txn,
                    cue,
                    |_| Ok(InMemoryEntityKeys::new([seed; 32])),
                    NAMESPACE.raw(),
                    space(),
                )
            })
        })
        .unwrap()
        .lexical_postings()
    }

    fn without_cue(db: &MetadataDb) -> Option<u64> {
        RecordsPhaseSnapshot::read_fixture(db, fixture_identity(), |snapshot| snapshot.stats())
            .unwrap()
            .lexical_postings()
    }

    #[test]
    fn bm25_rare_term_outranks_common_term() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        let write = db.write_txn().unwrap();
        let key = ensure_lexical_key(
            &write,
            Some(&InMemoryEntityKeys::new([SEED; 32])),
            NAMESPACE.raw(),
            space(),
        )
        .unwrap();
        let cue = [key.digest("alpha"), key.digest("common")];
        for slot in 1..=5 {
            insert_terms(&write, memory(slot), &[cue[usize::from(slot != 1)]]).unwrap();
        }
        write.commit().unwrap();

        let snapshot = db.read_txn().unwrap();
        let postings = PostingsReader::open(&snapshot).unwrap();
        let corpus = postings.corpus(&snapshot).unwrap();
        let stats = corpus.stats();
        let scorer = Bm25Scorer::new(Bm25Config::default(), stats.average_length());
        let mut scores = HashMap::new();
        for digest in cue {
            let list = postings.term_postings(&digest).unwrap();
            let idf = stats
                .inverse_document_frequency(list.document_frequency())
                .unwrap();
            for (id, frequency) in list.map(Result::unwrap) {
                let norm = scorer.length_norm(corpus.length(id).unwrap());
                *scores.entry(id).or_insert(0.0) += scorer.term_score(idf, frequency, norm);
            }
        }
        assert!(scores[&memory(1)] > scores[&memory(2)]);
    }

    #[test]
    fn bm25_length_normalization_prefers_shorter_memory() {
        let short = 2;
        let long = 12;
        let avg = 7.0;
        let tuned = Bm25Scorer::new(Bm25Config::default(), avg);
        assert!(
            tuned.term_score(1.0, 1, tuned.length_norm(short))
                > tuned.term_score(1.0, 1, tuned.length_norm(long))
        );
        let disabled = Bm25Scorer::new(Bm25Config::new(1.2, 0.0).unwrap(), avg);
        assert_eq!(
            disabled.term_score(1.0, 1, disabled.length_norm(short)),
            disabled.term_score(1.0, 1, disabled.length_norm(long))
        );
    }

    #[test]
    fn a_derived_term_scores_below_the_same_term_in_an_average_length_text() {
        let scorer = Bm25Scorer::new(Bm25Config::default(), 7.0);
        let idf = 2.0;
        let derived = scorer.derived_term_score(idf, 1);
        assert!(derived > 0.0);
        assert!(derived < scorer.term_score(idf, 1, scorer.length_norm(7)));
        assert!(
            scorer.derived_term_score(idf, 2) > derived,
            "a term derived twice scores above one derived once"
        );
        assert!(scorer.derived_term_score(idf, u32::MAX) < idf);
    }

    #[test]
    fn lexical_estimate_is_the_cue_document_frequency() {
        for rows in [3, 10] {
            let (_dir, db) = generation(rows);
            assert_eq!(without_cue(&db), Some(rows));
            assert_eq!(estimate(&db, "alpha", SEED), Some(1));
            assert_eq!(estimate(&db, "common", SEED), Some(rows));
            assert_eq!(estimate(&db, "alpha common", SEED), Some(rows));
            assert_eq!(estimate(&db, "zebra", SEED), Some(0));
            assert_eq!(estimate(&db, "", SEED), Some(0));
        }
    }

    #[test]
    fn lexical_estimate_drops_after_forget() {
        let (dir, db) = generation(3);
        assert_eq!(estimate(&db, "alpha", SEED), Some(1));
        let lsn = RecordsPhaseSnapshot::read_fixture(&db, fixture_identity(), |snapshot| {
            snapshot.frontier()
        })
        .unwrap()
        .next_lsn();
        commit_grouped_forget(&db, memory(1), lsn);
        drop(db);
        let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
        assert_eq!(estimate(&db, "alpha", SEED), Some(0));
        assert_eq!(estimate(&db, "common", SEED), Some(2));
    }

    #[test]
    fn lexical_estimate_without_the_term_key_charges_every_row() {
        let (_dir, db) = generation(3);
        assert_eq!(estimate(&db, "alpha", 0x22), Some(3));
    }
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn exact_recall_observation_counters_saturate_predicate() {
        let mut work = PredicateWork {
            evaluations: u64::MAX - 1,
            rejections: u64::MAX - 1,
            accepted: u64::MAX - 1,
            elapsed: Duration::MAX,
        };
        assert!(!work.evaluate(|| false));
        assert!(!work.evaluate(|| false));
        assert!(work.evaluate(|| true));
        assert!(work.evaluate(|| true));
        assert_eq!(work.accepted(), u64::MAX);
        assert_eq!(work.evaluations(), u64::MAX);
        assert_eq!(work.rejections(), u64::MAX);
        assert_eq!(work.elapsed(), Duration::MAX);
    }
}
