#![cfg(target_os = "linux")]

use super::*;
use crate::tables::lexical_postings::{restore_memory, soft_forget_memory};
use crate::{
    ensure_lexical_key, insert_terms, lexical_key, remove_lexical_postings, InMemoryEntityKeys,
    LexicalAnalyzer, LexicalIndexing, PostingsReader,
};
use brain_core::{MemoryId, ShardId, SpaceId};
use proptest::prelude::*;
use redb::{Database, ReadableDatabase, WriteTransaction};
use tempfile::TempDir;
use uuid::Uuid;

// The fixture uses a single namespace and first shard, with one generation.
const NS: u32 = 1;
const SHARD: u16 = 1;
const GENERATION: u32 = 1;
const SPACE: SpaceId = SpaceId(Uuid::nil());
// Single-key steps exercise cursor resumption at every key.
const ONE_KEY: NonZeroUsize = NonZeroUsize::MIN;

struct Words;

impl LexicalAnalyzer for Words {
    fn fingerprint(&self) -> crate::AnalyzerFingerprint {
        crate::AnalyzerFingerprint::new([0x14; 32])
    }

    fn terms(&self, text: &str, out: &mut Vec<String>) {
        out.extend(text.split_whitespace().map(str::to_owned));
    }
}

struct Fixture {
    db: Database,
    keys: InMemoryEntityKeys,
    dir: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let dir = TempDir::new().unwrap();
        let db = Database::create(dir.path().join("records.redb")).unwrap();
        // A fixed fixture ring seals the separately minted generation key.
        let keys = InMemoryEntityKeys::new([0; brain_crypto::DATA_KEY_LEN]);
        let write = db.begin_write().unwrap();
        ensure_lexical_key(&write, Some(&keys), NS, SPACE).unwrap();
        write.commit().unwrap();
        Self { db, keys, dir }
    }

    fn indexing(&self) -> LexicalIndexing<'_> {
        LexicalIndexing::new(&Words, &self.keys)
    }

    fn start(&self, capacity: usize) -> TermSummaryBuild {
        let read = self.db.begin_read().unwrap();
        let key = lexical_key(&read, Some(&self.keys), NS, SPACE).unwrap();
        TermSummaryBuild::start(read, key, budget_for(capacity)).unwrap()
    }

    fn build(&self, capacity: usize) -> TermSummary {
        complete(self.start(capacity))
    }

    fn totals(&self) -> PostingsTotals {
        postings_totals(&self.db.begin_read().unwrap()).unwrap()
    }

    fn file(&self, write: &WriteTransaction, lexical: &LexicalIndexing<'_>, slot: u64, text: &str) {
        lexical
            .file(write, NS, SPACE, memory(slot), text, None)
            .unwrap();
    }

    fn commit_file(&self, lexical: &LexicalIndexing<'_>, slot: u64, text: &str) {
        let write = self.db.begin_write().unwrap();
        self.file(&write, lexical, slot, text);
        write.commit().unwrap();
    }

    fn complete_df(&self, digest: &TermDigest) -> u64 {
        let read = self.db.begin_read().unwrap();
        PostingsReader::open(&read)
            .unwrap()
            .document_frequency(digest)
            .unwrap()
    }
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(ShardId::from(SHARD).into(), slot, GENERATION)
}

fn term(number: usize) -> String {
    format!("term{number}")
}

fn budget_for(capacity: usize) -> usize {
    // Counter layout uses 16 bytes. There is one heap id per counter and
    // one spare probe slot per seven counters, rounded up.
    size_of::<TermSummary>()
        + capacity * 16
        + (capacity + capacity + capacity.div_ceil(7)) * size_of::<u32>()
}

fn complete(mut build: TermSummaryBuild) -> TermSummary {
    while build.step(ONE_KEY).unwrap() == BuildStep::More {}
    build.finish().unwrap()
}

fn seed_ranked(fixture: &Fixture, terms: usize) {
    let write = fixture.db.begin_write().unwrap();
    let lexical = fixture.indexing();
    for slot in 0..terms {
        // Each next term appears in one fewer memory, giving a strict ranking.
        let text = (0..terms - slot).map(term).collect::<Vec<_>>().join(" ");
        fixture.file(&write, &lexical, slot as u64, &text);
    }
    write.commit().unwrap();
}

#[test]
fn a_term_tracked_since_the_build_is_counted_exactly() {
    // Keep two prefixes and drop one to exercise a strict top-K boundary.
    const K: usize = 2;
    let fixture = Fixture::new();
    seed_ranked(&fixture, K + 1);
    let summary = fixture.build(K);
    let lexical = fixture.indexing().with_term_summary(&summary);
    for number in 0..K {
        let term = term(number);
        let digest = summary.digest(&term);
        assert_eq!(summary.estimate(&digest), fixture.complete_df(&digest));
        // Each kept term gains a posting in a fresh memory beyond the seed set.
        fixture.commit_file(&lexical, (K + 1 + number) as u64, &term);
        assert_eq!(summary.estimate(&digest), fixture.complete_df(&digest));
    }
    assert_eq!(summary.filings(), K as u64);
}

#[test]
fn a_vocabulary_within_budget_is_counted_exactly() {
    // Build with two terms and reserve one counter for a newly filed prefix.
    const BUILT_TERMS: usize = 2;
    let fixture = Fixture::new();
    seed_ranked(&fixture, BUILT_TERMS);
    let summary = fixture.build(BUILT_TERMS + 1);
    // With space to grow, an untracked prefix reads as zero.
    assert_eq!(summary.min_count(), 0);
    let new_term = term(BUILT_TERMS);
    let digest = summary.digest(&new_term);
    assert_eq!(summary.estimate(&digest), 0);
    let lexical = fixture.indexing().with_term_summary(&summary);
    fixture.commit_file(&lexical, BUILT_TERMS as u64, &new_term);
    for number in 0..=BUILT_TERMS {
        let digest = summary.digest(&term(number));
        assert_eq!(summary.estimate(&digest), fixture.complete_df(&digest));
    }
    assert_eq!(summary.tracked(), summary.capacity());
}

#[test]
fn a_term_outside_the_summary_is_bounded_by_the_smallest_kept_count() {
    // The third-ranked term falls below the two kept counts.
    const K: usize = 2;
    let fixture = Fixture::new();
    seed_ranked(&fixture, K + 1);
    let summary = fixture.build(K);
    let dropped = summary.digest(&term(K));
    let smallest_kept = summary.digest(&term(K - 1));
    assert_eq!(summary.estimate(&dropped), summary.min_count());
    assert_eq!(
        summary.estimate(&dropped),
        fixture.complete_df(&smallest_kept)
    );
    assert!(summary.estimate(&dropped) > fixture.complete_df(&dropped));
}

#[test]
fn the_term_summary_never_holds_more_than_its_budget() {
    let fixture = Fixture::new();
    // Test exact fits and the last nonfitting byte around the first load boundary.
    const LOAD_NUMERATOR: usize = 7;
    for capacity in 1..=LOAD_NUMERATOR + 1 {
        let exact = budget_for(capacity);
        for budget in [exact, budget_for(capacity + 1) - 1] {
            let read = fixture.db.begin_read().unwrap();
            let key = lexical_key(&read, Some(&fixture.keys), NS, SPACE).unwrap();
            let summary = complete(TermSummaryBuild::start(read, key, budget).unwrap());
            assert_eq!(summary.capacity(), capacity);
            assert_eq!(summary.bytes(), exact);
            assert!(summary.bytes() <= budget);
            // Fill past capacity and confirm the vectors keep the reserved layout.
            let digests: Vec<_> = (0..=capacity).map(|i| summary.digest(&term(i))).collect();
            summary.file(&digests);
            assert_eq!(summary.tracked(), capacity);
            assert_eq!(summary.bytes(), exact);
        }
    }
    // One byte below the minimum cannot hold one counter.
    let bytes = budget_for(1) - 1;
    let read = fixture.db.begin_read().unwrap();
    let key = lexical_key(&read, Some(&fixture.keys), NS, SPACE).unwrap();
    assert!(matches!(
        TermSummaryBuild::start(read, key, bytes),
        Err(TermSummaryError::BudgetTooSmall { bytes: refused }) if refused == bytes
    ));
}

#[test]
fn a_filing_that_bypasses_the_summary_is_detected() {
    let fixture = Fixture::new();
    // One counter suffices for the one term used in both filings.
    let summary = fixture.build(1);
    let attached = fixture.indexing().with_term_summary(&summary);
    fixture.commit_file(&attached, 0, &term(0));
    assert_eq!(
        summary
            .basis()
            .missed_postings(fixture.totals(), attached.filed()),
        None
    );
    fixture.commit_file(&fixture.indexing(), 1, &term(0));
    let gap = summary
        .basis()
        .missed_postings(fixture.totals(), attached.filed())
        .unwrap();
    // Only the second filing bypassed the summary. Neither filing was a restore.
    assert_eq!(gap.filed_gap(), 1);
    assert_eq!(gap.restored_gap(), 0);
}

#[test]
fn inserting_terms_returns_only_the_sorted_distinct_new_postings() {
    let fixture = Fixture::new();
    let read = fixture.db.begin_read().unwrap();
    let key = lexical_key(&read, Some(&fixture.keys), NS, SPACE).unwrap();
    // Three fixture terms share one memory. The first term is already filed.
    let [existing, a, b] = [0, 1, 2].map(|number| key.digest(&term(number)));
    let id = memory(0);
    let write = fixture.db.begin_write().unwrap();
    assert_eq!(
        insert_terms(&write, id, &[existing]).unwrap(),
        vec![existing]
    );
    let mut expected = vec![a, b];
    expected.sort_unstable();
    assert_eq!(
        insert_terms(
            &write,
            id,
            &[expected[1], a, b, expected[0], existing, existing]
        )
        .unwrap(),
        expected
    );
    write.commit().unwrap();
    // Each call filed at least one new posting. Each of the three terms has two tokens.
    assert_eq!(fixture.totals().filed(), 2);
    assert_eq!(fixture.totals().tokens(), 6);
}

#[test]
fn a_filing_counter_below_the_build_basis_is_always_a_gap() {
    let fixture = Fixture::new();
    // One committed filing separates the old counters and the build's counters.
    let old = fixture.totals();
    fixture.commit_file(&fixture.indexing(), 0, &term(0));
    let summary = fixture.build(1);
    let gap = summary.basis().missed_postings(old, 0).unwrap();
    assert_eq!(gap.filed_gap(), 1);
}

#[test]
fn a_restore_is_detected() {
    // The first archive revision belongs to the fixture's sole document.
    const REVISION: u64 = 1;
    const SLOT: u64 = 0;
    let fixture = Fixture::new();
    fixture.commit_file(&fixture.indexing(), SLOT, &term(0));
    let write = fixture.db.begin_write().unwrap();
    soft_forget_memory(&write, memory(SLOT), REVISION).unwrap();
    write.commit().unwrap();
    // The build sees no term postings while the document is archived.
    let summary = fixture.build(1);
    let write = fixture.db.begin_write().unwrap();
    restore_memory(&write, memory(SLOT), REVISION).unwrap();
    write.abort().unwrap();
    assert_eq!(summary.basis().missed_postings(fixture.totals(), 0), None);
    let write = fixture.db.begin_write().unwrap();
    restore_memory(&write, memory(SLOT), REVISION).unwrap();
    restore_memory(&write, memory(SLOT), REVISION).unwrap();
    write.commit().unwrap();
    let gap = summary
        .basis()
        .missed_postings(fixture.totals(), 0)
        .unwrap();
    // One archive was restored and the second restore found no row.
    assert_eq!(gap.filed_gap(), 0);
    assert_eq!(gap.restored_gap(), 1);
    assert_eq!(fixture.totals().tokens(), 1);
}

#[test]
fn an_aborted_filing_never_reads_as_a_bypass() {
    let fixture = Fixture::new();
    // A single term is attempted on the first slot and then rolled back.
    let summary = fixture.build(1);
    let lexical = fixture.indexing().with_term_summary(&summary);
    let text = term(0);
    let write = fixture.db.begin_write().unwrap();
    fixture.file(&write, &lexical, 0, &text);
    write.abort().unwrap();
    assert_eq!(lexical.filed(), 1);
    assert_eq!(summary.estimate(&summary.digest(&text)), 1);
    assert_eq!(fixture.totals(), PostingsTotals::default());
    // No transaction committed. Summary counters still bound the empty store.
    assert_eq!(summary.basis().missed_postings(fixture.totals(), 0), None);
}

#[test]
fn a_refiling_that_adds_no_posting_counts_on_neither_side() {
    let fixture = Fixture::new();
    // One term is already indexed in the first slot before the build.
    let text = term(0);
    fixture.commit_file(&fixture.indexing(), 0, &text);
    let summary = fixture.build(1);
    let lexical = fixture.indexing().with_term_summary(&summary);
    fixture.commit_file(&lexical, 0, &format!("{text} {text}"));
    // The refile raises the token count to two and leaves DF and filings unchanged.
    assert_eq!(fixture.totals().tokens(), 2);
    assert_eq!(fixture.totals().filed(), summary.basis().filed());
    assert_eq!(lexical.filed(), 0);
    assert_eq!(summary.filings(), 0);
    assert_eq!(summary.estimate(&summary.digest(&text)), 1);
    assert_eq!(
        summary
            .basis()
            .missed_postings(fixture.totals(), lexical.filed()),
        None
    );
}

#[test]
fn drift_requests_a_rebuild_once_it_reaches_the_built_documents() {
    let fixture = Fixture::new();
    // A two-document build stays below the threshold after one removal.
    const DOCUMENTS: u64 = 2;
    for slot in 0..DOCUMENTS {
        fixture.commit_file(&fixture.indexing(), slot, &term(0));
    }
    let summary = fixture.build(1);
    assert_eq!(summary.basis().documents(), DOCUMENTS);
    assert!(!summary.wants_rebuild(DOCUMENTS));
    assert!(!summary.wants_rebuild(DOCUMENTS - 1));
    // With all built documents removed, drift equals the build size.
    assert!(summary.wants_rebuild(0));
    assert_eq!(summary.drift(0), DOCUMENTS);
    // Growth covered by a filing creates no removal drift.
    summary.file(&[summary.digest(&term(0))]);
    assert_eq!(summary.drift(DOCUMENTS + 1), 0);
}

#[test]
fn the_build_combines_a_prefix_split_across_steps() {
    let fixture = Fixture::new();
    let write = fixture.db.begin_write().unwrap();
    let mut postings = write.open_multimap_table(LEXICAL_POSTINGS_TABLE).unwrap();
    // Two 32-byte digest rows share the leading u64 and differ in the last byte.
    let first = [0; 32];
    let mut second = first;
    *second.last_mut().unwrap() = 1;
    // One posting in each row, for different documents.
    postings
        .insert(first, (memory(0).to_be_bytes(), 1))
        .unwrap();
    postings
        .insert(second, (memory(1).to_be_bytes(), 1))
        .unwrap();
    drop(postings);
    write.commit().unwrap();

    // Their merged prefix fits in one counter and holds both postings.
    let mut build = fixture.start(1);
    assert_eq!(build.step(ONE_KEY).unwrap(), BuildStep::More);
    assert_eq!(build.step(ONE_KEY).unwrap(), BuildStep::More);
    assert_eq!(build.step(ONE_KEY).unwrap(), BuildStep::Done);
    let summary = build.finish().unwrap();
    assert_eq!(summary.tracked(), 1);
    assert_eq!(summary.state.read().estimate(prefix(&first)), 2);
}

#[test]
fn a_build_refuses_to_finish_before_its_scan_reaches_done() {
    let fixture = Fixture::new();
    // Minimum capacity suffices for the empty corpus.
    assert!(matches!(
        fixture.start(1).finish(),
        Err(TermSummaryError::NotFinished)
    ));
}

#[test]
fn a_summary_cannot_build_or_file_under_a_different_generation_key() {
    let first = Fixture::new();
    let second = Fixture::new();
    let read = second.db.begin_read().unwrap();
    let key = lexical_key(&read, Some(&second.keys), NS, SPACE).unwrap();
    let read = first.db.begin_read().unwrap();
    // Both corpora are empty. One counter suffices; their identities still differ.
    assert!(matches!(
        TermSummaryBuild::start(read, key, budget_for(1)),
        Err(TermSummaryError::Postings(
            LexicalPostingsError::KeyIdentityMismatch
        ))
    ));
    let summary = first.build(1);
    let lexical = second.indexing().with_term_summary(&summary);
    let write = second.db.begin_write().unwrap();
    assert_eq!(
        lexical.file(&write, NS, SPACE, memory(0), &term(0), None),
        Err(LexicalPostingsError::KeyIdentityMismatch)
    );
    write.abort().unwrap();
    // A refused filing moves neither side.
    assert_eq!(summary.filings(), 0);
    assert_eq!(lexical.filed(), 0);
}

#[test]
fn only_an_empty_postings_snapshot_can_build_without_a_key_identity() {
    let fixture = Fixture::new();
    let read = fixture.db.begin_read().unwrap();
    let key = lexical_key(&read, Some(&fixture.keys), NS, SPACE).unwrap();
    let empty = Database::create(fixture.dir.path().join("empty.redb")).unwrap();
    let read = empty.begin_read().unwrap();
    // The empty snapshot fits the minimum allocation and has no historical filings.
    let summary = complete(TermSummaryBuild::start(read, key, budget_for(1)).unwrap());
    assert_eq!(summary.basis().documents(), 0);
    assert_eq!(summary.basis().restored(), 0);
    assert_eq!(summary.basis().filed(), 0);
    assert_eq!(summary.tracked(), 0);

    // Postings without an identity no longer qualify as an empty snapshot.
    let write = empty.begin_write().unwrap();
    insert_terms(&write, memory(0), &[summary.digest(&term(0))]).unwrap();
    write.commit().unwrap();
    let key = lexical_key(
        &fixture.db.begin_read().unwrap(),
        Some(&fixture.keys),
        NS,
        SPACE,
    )
    .unwrap();
    assert!(matches!(
        TermSummaryBuild::start(empty.begin_read().unwrap(), key, budget_for(1)),
        Err(TermSummaryError::Postings(
            LexicalPostingsError::KeyIdentityMismatch
        ))
    ));
}

#[test]
fn a_saturated_counter_has_no_finite_bound_below_the_maximum() {
    // Start one below saturation and insert one observation of the same key.
    let mut state = SpaceSaving::new(1);
    state.add_counter(0, u32::MAX - 1);
    state.increment(0);
    assert_eq!(state.estimate(0), u64::MAX);
    // The saturated root is also the bound for an untracked key.
    assert_eq!(state.estimate(1), u64::MAX);
    state.increment(1);
    assert_eq!(state.estimate(1), u64::MAX);
}

#[test]
fn a_build_stays_on_its_snapshot_and_slack_covers_later_filings() {
    let fixture = Fixture::new();
    // Start with one document, then file a second one while the snapshot is pinned.
    let text = term(0);
    fixture.commit_file(&fixture.indexing(), 0, &text);
    let build = fixture.start(1);
    fixture.commit_file(&fixture.indexing(), 1, &text);
    let summary = complete(build);
    let digest = summary.digest(&text);
    assert_eq!(summary.basis().documents(), 1);
    assert_eq!(summary.estimate(&digest), 1);
    // One post-snapshot filing is covered by one unit of slack.
    let summary = summary.with_slack(1);
    assert_eq!(summary.slack(), 1);
    assert_eq!(summary.estimate(&digest), fixture.complete_df(&digest));
}

// The finite vocabulary exceeds the summary while a smaller memory range
// and repeated draws exercise existing postings and repeated terms.
const VOCABULARY: usize = 8;
const MEMORY_SLOTS: u64 = 4;
const STORE_CAPACITY: usize = 3;

#[derive(Clone, Debug)]
enum Operation {
    File {
        slot: u64,
        terms: Vec<usize>,
        commit: bool,
    },
    Remove {
        slot: u64,
    },
}

fn operation() -> impl Strategy<Value = Operation> {
    prop_oneof![
        (
            0..MEMORY_SLOTS,
            prop::collection::vec(0..VOCABULARY, 0..=VOCABULARY),
            any::<bool>()
        )
            .prop_map(|(slot, terms, commit)| Operation::File {
                slot,
                terms,
                commit
            }),
        (0..MEMORY_SLOTS).prop_map(|slot| Operation::Remove { slot }),
    ]
}

proptest! {
    // Exercise generated orders in seconds on a real, durable redb store.
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn a_term_estimate_is_never_below_its_document_frequency(
        // Include an empty prefix and the point after every operation.
        (ops, build_at) in prop::collection::vec(operation(), 0..=VOCABULARY * MEMORY_SLOTS as usize)
            .prop_flat_map(|ops| {
                let len = ops.len();
                (Just(ops), 0..=len)
            }),
    ) {
        let fixture = Fixture::new();
        // Seed one more prefix than fits, using the same slots as later operations.
        seed_ranked(&fixture, STORE_CAPACITY + 1);
        let mut summary = None;
        let mut committed_files = 0;
        for (step, op) in ops.into_iter().map(Some).chain(std::iter::once(None)).enumerate() {
            if step == build_at {
                summary = Some(fixture.build(STORE_CAPACITY));
            }
            if let Some(op) = op {
                let write = fixture.db.begin_write().unwrap();
                match op {
                    Operation::File { slot, terms, commit } => {
                        let mut lexical = fixture.indexing();
                        if let Some(summary) = &summary {
                            lexical = lexical.with_term_summary(summary);
                        }
                        let text = terms.into_iter().map(term).collect::<Vec<_>>().join(" ");
                        fixture.file(&write, &lexical, slot, &text);
                        if commit {
                            write.commit().unwrap();
                            if summary.is_some() {
                                committed_files += lexical.filed();
                            }
                        } else {
                            write.abort().unwrap();
                        }
                    }
                    Operation::Remove { slot } => {
                        remove_lexical_postings(&write, memory(slot)).unwrap();
                        write.commit().unwrap();
                    }
                }
            }
            if let Some(summary) = &summary {
                let read = fixture.db.begin_read().unwrap();
                let reader = PostingsReader::open(&read).unwrap();
                for number in 0..VOCABULARY {
                    let digest = summary.digest(&term(number));
                    prop_assert!(summary.estimate(&digest) >= reader.document_frequency(&digest).unwrap());
                }
                prop_assert_eq!(summary.basis().missed_postings(postings_totals(&read).unwrap(), committed_files), None);
            }
        }
    }

    #[test]
    fn probe_collisions_and_evictions_never_lower_a_bound_below_the_true_count(
        // Every capacity can fill. More observations than keys exercise sifts
        // after admissions as well as replacements.
        capacity in 1..VOCABULARY,
        observations in prop::collection::vec(0..VOCABULARY, VOCABULARY..=VOCABULARY * VOCABULARY),
    ) {
        let mut state = SpaceSaving::new(capacity);
        // Near-maximum keys share the last home slot and wrap to slot zero.
        let key = |index: usize| u64::MAX - index as u64;
        let mut truth = [0; VOCABULARY];
        for index in observations {
            // Each observation contributes exactly one to its true count.
            truth[index] += 1;
            state.increment(key(index));
            for (index, count) in truth.iter().copied().enumerate() {
                prop_assert!(state.estimate(key(index)) >= count);
            }
            for counter in &state.counters {
                let index = (u64::MAX - counter.key) as usize;
                prop_assert!(u64::from(counter.count) >= truth[index]);
                // The heap position must point back to this counter's probe entry.
                prop_assert_eq!(state.probe(counter.key).1, Some(state.heap[counter.heap as usize] as usize));
            }
        }
    }
}
