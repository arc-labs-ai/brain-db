//! Lexical candidates read from the RECALL's own snapshot of the generation's
//! postings tables.

use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::time::{Duration, Instant};

use brain_index::{
    tantivy_shard::tokenizer::{active_lexical_language, lexical_terms},
    RankedItem,
};
use brain_metadata::{
    lexical_key, verify_lexical_stamp, LexicalAnalyzer, LexicalAnalyzerStamp, LexicalPostingsError,
    LexicalTermKey, PostingsReader,
};

use super::exact_recall::ranked;
use brain_core::{Bm25Config, RetrievalTuning, SpaceId};
use redb::ReadableTableMetadata;

use super::{
    GenerationKeyError, MemoryMetadata, ResidentSpaceRecordsError, ResidentSpaceUse,
    SubjectDataKeys, SubjectId,
};

const LOOKUP_STEPS: u64 = 262_144;

/// Version of the term analysis the postings are built under. A change to
/// how `lexical_terms` splits or normalises text bumps it, and generations
/// built under the old value refuse the lexical lane.
pub const LEXICAL_TOKENIZER_VERSION: u32 = 1;

/// The process's term analyzer, stamped with its language and tokenizer
/// version.
#[derive(Clone, Copy, Default)]
pub struct ProcessLexicalAnalyzer;

impl LexicalAnalyzer for ProcessLexicalAnalyzer {
    fn stamp(&self) -> LexicalAnalyzerStamp {
        LexicalAnalyzerStamp::new(active_lexical_language(), LEXICAL_TOKENIZER_VERSION)
    }

    fn terms(&self, text: &str, out: &mut Vec<String>) {
        out.extend(lexical_terms(text));
    }
}

#[derive(Default)]
pub struct LexicalCounters {
    source_rows: u64,
    posting_entries: u64,
    predicate: PredicateWork,
}

impl LexicalCounters {
    pub const fn source_rows(&self) -> u64 {
        self.source_rows
    }

    pub const fn posting_entries(&self) -> u64 {
        self.posting_entries
    }

    pub fn into_predicate(self) -> PredicateWork {
        self.predicate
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

pub struct LexicalTraversal<'a, C> {
    candidate_ceiling: usize,
    checkpoint: C,
    counters: Option<&'a mut LexicalCounters>,
}

impl<'a, C> LexicalTraversal<'a, C> {
    pub fn new(candidate_ceiling: usize, checkpoint: C) -> Self {
        Self {
            candidate_ceiling,
            checkpoint,
            counters: None,
        }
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
        } = traversal;
        checkpoint()?;
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let rows = memories.len().map_err(ResidentSpaceRecordsError::from)?;
        let (key, postings) = match open_lexical_lane(
            source,
            rows,
            keys,
            self.records.namespace.raw(),
            self.identity().space(),
            &ProcessLexicalAnalyzer,
        )? {
            LexicalLane::Empty => return Ok(Vec::new()),
            LexicalLane::Ready { key, postings } => (key, postings),
        };
        let corpus = postings
            .corpus(source)
            .map_err(ResidentSpaceRecordsError::from)?;
        let stats = corpus.stats();
        let scorer = Bm25Scorer::new(RetrievalTuning::active().bm25, stats.average_length());
        let mut matches = HashMap::new();
        let mut terms: Vec<_> = terms.iter().collect();
        terms.sort_unstable();
        let mut lookup_steps_left = LOOKUP_STEPS;
        for term in terms {
            checkpoint()?;
            charge(
                &mut lookup_steps_left,
                1,
                LOOKUP_STEPS,
                "postings lookup step",
            )?;
            let term_postings = postings
                .term_postings(&key.digest(term))
                .map_err(ResidentSpaceRecordsError::from)?;
            let idf = stats
                .inverse_document_frequency(term_postings.document_frequency())
                .map_err(ResidentSpaceRecordsError::from)?;
            for posting in term_postings {
                checkpoint()?;
                charge(
                    &mut lookup_steps_left,
                    1,
                    LOOKUP_STEPS,
                    "postings lookup step",
                )?;
                let (id, frequency) = posting.map_err(ResidentSpaceRecordsError::from)?;
                if let Some(work) = counters.as_deref_mut() {
                    work.posting_entries = work.posting_entries.saturating_add(1);
                }
                let Some(row) = self.read_memory_from(memories, id)? else {
                    continue;
                };
                let accepted = match counters.as_deref_mut() {
                    Some(work) => work.predicate.evaluate(|| accepts(&row)),
                    None => accepts(&row),
                };
                if accepted {
                    let at_capacity = matches.len() >= candidate_ceiling;
                    let candidate = matches.entry(id);
                    let (length_norm, score) = match candidate {
                        Entry::Occupied(entry) => entry.into_mut(),
                        Entry::Vacant(_) if at_capacity => {
                            return Err(ResidentSpaceRecordsError::SearchBudget {
                                resource: "lexical candidate",
                                limit: candidate_ceiling as u64,
                            }
                            .into());
                        }
                        Entry::Vacant(entry) => {
                            let length =
                                corpus.length(id).map_err(ResidentSpaceRecordsError::from)?;
                            entry.insert((scorer.length_norm(length), 0.0))
                        }
                    };
                    *score += scorer.term_score(idf, frequency, *length_norm);
                }
            }
        }
        let ranked_matches = matches
            .into_iter()
            .map(|(id, (_, score))| ranked(id, score as f32))
            .collect();
        checkpoint()?;
        Ok(ranked_matches)
    }
}

struct Bm25Scorer {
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

    fn length_norm(&self, length: u32) -> f64 {
        1.0 - self.tuning.b() + self.tuning.b() * f64::from(length) / self.average_length
    }

    // Lucene BM25 uses tf / (tf + k1 * length_norm).
    // https://lucene.apache.org/core/10_3_1/core/org/apache/lucene/search/similarities/BM25Similarity.html
    fn term_score(&self, idf: f64, frequency: u32, length_norm: f64) -> f64 {
        let frequency = f64::from(frequency);
        idf * (frequency / (frequency + self.tuning.k1() * length_norm))
    }
}

/// What the lexical lane reads in one snapshot.
enum LexicalLane {
    /// The generation has no memories and no postings stamp: there is nothing to match.
    Empty,
    Ready {
        key: LexicalTermKey,
        postings: Box<PostingsReader>,
    },
}

/// The generation's term key and postings in `source`. A generation with no
/// postings stamp and no memory rows is [`LexicalLane::Empty`]. Refuses, with
/// the lexical lane alone failing, when rows exist without a stamp, the stamp
/// differs from `analyzer`, or the sealed term key does not open.
fn open_lexical_lane<K: SubjectDataKeys>(
    source: &redb::ReadTransaction,
    memory_rows: u64,
    keys: &mut impl FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    namespace_id: u32,
    space: SpaceId,
    analyzer: &dyn LexicalAnalyzer,
) -> Result<LexicalLane, ResidentSpaceRecordsError> {
    let stamp = analyzer.stamp();
    match verify_lexical_stamp(source, &stamp) {
        Ok(()) => {}
        Err(LexicalPostingsError::StampAbsent) if memory_rows == 0 => {
            return Ok(LexicalLane::Empty)
        }
        Err(error) => return Err(error.into()),
    }
    let space_keys = keys(None).map_err(ResidentSpaceRecordsError::from)?;
    let key = lexical_key(source, Some(&space_keys), namespace_id, space, &stamp)?;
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
    let key = match lexical_key(
        source,
        Some(&space_keys),
        namespace_id,
        space,
        &analyzer.stamp(),
    ) {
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

fn charge(
    remaining: &mut u64,
    amount: u64,
    limit: u64,
    resource: &'static str,
) -> Result<(), ResidentSpaceRecordsError> {
    *remaining = remaining
        .checked_sub(amount)
        .ok_or(ResidentSpaceRecordsError::SearchBudget { resource, limit })?;
    Ok(())
}

#[cfg(test)]
mod lexical_lane_tests {
    use brain_core::{MemoryId, ShardId};
    use brain_metadata::{
        ensure_lexical_key, insert_terms, InMemoryEntityKeys, LexicalAnalyzerStamp,
        LexicalPostingsError,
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
        open_lexical_lane(&read, rows, &mut keys, NS, space(), &ProcessLexicalAnalyzer)
    }

    fn refusal(result: Result<LexicalLane, ResidentSpaceRecordsError>) -> LexicalPostingsError {
        match result {
            Err(ResidentSpaceRecordsError::LexicalPostings(error)) => error,
            Err(other) => panic!("untyped refusal: {other}"),
            Ok(_) => panic!("lane opened"),
        }
    }

    #[test]
    fn lexical_lane_refuses_without_stamp() {
        let (_dir, db) = db();
        assert_eq!(
            refusal(open(&db, 1, 0x11)),
            LexicalPostingsError::StampAbsent
        );
    }

    #[test]
    fn lexical_lane_refuses_rows_without_stamp() {
        let (_dir, db) = db();
        assert_eq!(
            refusal(open(&db, 3, 0x11)),
            LexicalPostingsError::StampAbsent
        );
    }

    #[test]
    fn lexical_lane_empty_generation_returns_no_hits() {
        let (_dir, db) = db();
        assert!(matches!(open(&db, 0, 0x11), Ok(LexicalLane::Empty)));
    }

    #[test]
    fn lexical_lane_refuses_a_different_analyzer() {
        let (_dir, db) = db();
        let keys = InMemoryEntityKeys::new([0x11; 32]);
        let write = db.begin_write().expect("write");
        let other = LexicalAnalyzerStamp::new("other", LEXICAL_TOKENIZER_VERSION + 1);
        ensure_lexical_key(&write, Some(&keys), NS, space(), &other).expect("mint");
        write.commit().expect("commit");
        assert!(matches!(
            refusal(open(&db, 1, 0x11)),
            LexicalPostingsError::StampMismatch { .. }
        ));
    }

    #[test]
    fn lexical_lane_refuses_when_the_term_key_does_not_open() {
        let (_dir, db) = db();
        let writer = InMemoryEntityKeys::new([0x11; 32]);
        let write = db.begin_write().expect("write");
        ensure_lexical_key(
            &write,
            Some(&writer),
            NS,
            space(),
            &ProcessLexicalAnalyzer.stamp(),
        )
        .expect("mint");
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
        let key = ensure_lexical_key(
            &write,
            Some(&keys),
            NS,
            space(),
            &ProcessLexicalAnalyzer.stamp(),
        )
        .expect("mint");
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
mod document_frequency_tests {
    use std::convert::identity;

    use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, SessionId, TrustTier};
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
    use brain_metadata::{ensure_lexical_key, insert_terms, InMemoryEntityKeys, MetadataDb};
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason, WalPayload};

    use super::super::RecordsPhaseSnapshot;
    use super::*;

    const NAMESPACE: NamespaceId = NamespaceId(7);
    const SEED: u8 = 0x11;

    fn space() -> SpaceId {
        SpaceId::from([8; 16])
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
        let key = ensure_lexical_key(
            &txn,
            Some(&keys),
            NAMESPACE.raw(),
            space(),
            &ProcessLexicalAnalyzer.stamp(),
        )
        .unwrap();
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
        RecordsPhaseSnapshot::read(db, identity, |snapshot| {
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
        RecordsPhaseSnapshot::read(db, identity, |snapshot| snapshot.stats())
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
            &ProcessLexicalAnalyzer.stamp(),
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
    fn lexical_estimate_is_the_cue_document_frequency() {
        for rows in [3, 1_000] {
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
        let (_dir, db) = generation(3);
        assert_eq!(estimate(&db, "alpha", SEED), Some(1));
        let lsn = RecordsPhaseSnapshot::read(&db, identity, |snapshot| snapshot.frontier())
            .unwrap()
            .next_lsn();
        let forget = WalPayload::Forget(ForgetPayload {
            memory_id: memory(1),
            request_id: RequestId::from([3; 16]),
            space_id: space(),
            namespace_id: NAMESPACE,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        });
        db.apply(lsn, lsn, &forget).unwrap();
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
