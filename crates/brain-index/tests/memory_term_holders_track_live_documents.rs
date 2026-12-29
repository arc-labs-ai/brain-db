//! A term's holders are the live memories whose memory document holds it.
//!
//! The memory index files one document per memory and rewrites a memory as a
//! delete followed by an add, so after any sequence of rewrites, forgets,
//! commits and segment merges the number of memories holding a term is the
//! number of live documents holding it. `memory_term_holders` reads that
//! count from each segment's document frequency, and from the term's
//! postings filtered by the live set in a segment that still holds deleted
//! documents; a merge drops the deleted documents and the counts it gives
//! must not move.
//!
//! The oracle is a model of the committed memories: each memory's current
//! text, analyzed by the index's own analyzer (`lexical_terms`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use ::brain_index;
use brain_core::{MemoryId, NamespaceId, SpaceId};
use brain_index::tantivy_shard::LexicalCoverage;
use brain_index::{
    lexical_terms, LexicalGenerationIdentity, LexicalIndexes, LexicalRetriever, SpaceAddress,
    SpaceLexical, TantivyLexicalRetriever, WriterPermits, DEFAULT_RESIDENT_SPACES,
};
use proptest::prelude::*;
use tantivy::merge_policy::NoMergePolicy;
use tantivy::{IndexWriter, TantivyDocument, Term};
use tempfile::TempDir;

#[path = "support/lexical.rs"]
mod support;

use support::TestDirs;

const NS: NamespaceId = NamespaceId::SYSTEM;

/// Words whose analyzed forms collide (inflections) and stay apart.
const WORDS: &[&str] = &[
    "sensor", "sensors", "dock", "docking", "parcel", "ledger", "running", "runs", "lantern",
];

fn space() -> SpaceAddress {
    SpaceAddress::new(NS, SpaceId::from([9; 16]))
}

fn registry(root: &Path) -> Arc<LexicalIndexes> {
    Arc::new(LexicalIndexes::new(
        Arc::new(TestDirs::at(root)),
        DEFAULT_RESIDENT_SPACES,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    ))
}

/// A memory index writer that merges only when a test asks it to.
struct MemoryWriter<'a> {
    lexical: &'a SpaceLexical,
    writer: IndexWriter,
    committed: u64,
}

impl<'a> MemoryWriter<'a> {
    fn open(lexical: &'a SpaceLexical) -> Self {
        let heap = usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).expect("heap");
        let writer: IndexWriter = lexical
            .memory_text
            .index
            .writer_with_num_threads(1, heap)
            .expect("writer");
        writer.set_merge_policy(Box::new(NoMergePolicy));
        Self {
            lexical,
            writer,
            committed: 0,
        }
    }

    fn id_term(&self, slot: u64) -> Term {
        let schema = self.lexical.memory_text.index.schema();
        Term::from_field_bytes(
            schema.get_field("memory_id").expect("memory_id"),
            &MemoryId::pack(0, slot, 0).raw().to_be_bytes(),
        )
    }

    /// Files `text` as the memory's document the way the memory indexer
    /// rewrites one: delete its document, then add the new one.
    fn upsert(&mut self, slot: u64, text: &str) {
        let schema = self.lexical.memory_text.index.schema();
        self.writer.delete_term(self.id_term(slot));
        let mut doc = TantivyDocument::default();
        doc.add_bytes(
            schema.get_field("memory_id").expect("memory_id"),
            &MemoryId::pack(0, slot, 0).raw().to_be_bytes(),
        );
        doc.add_text(schema.get_field("text").expect("text"), text);
        doc.add_u64(schema.get_field("session").expect("session"), 0);
        self.writer.add_document(doc).expect("add");
    }

    fn forget(&mut self, slot: u64) {
        self.writer.delete_term(self.id_term(slot));
    }

    fn commit(&mut self) {
        self.committed += 1;
        self.lexical
            .memory_text
            .commit_memory(&mut self.writer, LexicalCoverage::Complete(self.committed))
            .expect("commit");
    }

    /// Merges every committed segment into one; the merge drops the
    /// documents deleted in them.
    fn merge_all(&mut self) {
        let segments = self
            .lexical
            .memory_text
            .index
            .searchable_segment_ids()
            .expect("segments");
        if segments.len() < 2 {
            return;
        }
        self.writer.merge(&segments).wait().expect("merge");
        self.lexical.memory_text.bump_commit_generation();
    }

    /// The committed segments' (documents, deleted documents).
    fn segments(&self) -> Vec<(u32, u32)> {
        let reader = self.lexical.memory_text.index.reader().expect("reader");
        reader
            .searcher()
            .segment_readers()
            .iter()
            .map(|segment| (segment.max_doc(), segment.num_deleted_docs()))
            .collect()
    }
}

/// Every analyzed term of the vocabulary, and one no memory can hold.
fn asked_terms() -> Vec<String> {
    let mut terms: BTreeSet<String> = WORDS.iter().flat_map(|word| lexical_terms(word)).collect();
    terms.insert("unheld".to_owned());
    terms.into_iter().collect()
}

/// Each word's one analyzed term.
fn analyzed(words: &[&str]) -> Vec<String> {
    words
        .iter()
        .map(|word| {
            let [term] = lexical_terms(word).try_into().expect("one analyzed term");
            term
        })
        .collect()
}

/// The number of `memories` whose analyzed text holds each of `terms`.
fn expected_holders(memories: &BTreeMap<u64, String>, terms: &[String]) -> Vec<u64> {
    let analyzed: Vec<BTreeSet<String>> = memories
        .values()
        .map(|text| lexical_terms(text).into_iter().collect())
        .collect();
    terms
        .iter()
        .map(|term| analyzed.iter().filter(|held| held.contains(term)).count() as u64)
        .collect()
}

fn holders(
    retriever: &TantivyLexicalRetriever,
    lexical: &SpaceLexical,
    terms: &[String],
) -> Vec<u64> {
    retriever
        .memory_term_holders(space(), lexical.identity(), terms)
        .expect("memory term holders")
}

fn text(words: &[usize]) -> String {
    words
        .iter()
        .map(|&w| WORDS[w % WORDS.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

#[derive(Clone, Debug)]
enum Op {
    Upsert(u64, Vec<usize>),
    Forget(u64),
    Commit,
    Merge,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (1..7u64, prop::collection::vec(0..WORDS.len(), 1..5))
            .prop_map(|(slot, words)| Op::Upsert(slot, words)),
        2 => (1..7u64).prop_map(Op::Forget),
        2 => Just(Op::Commit),
        1 => Just(Op::Merge),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 32, ..ProptestConfig::default() })]

    /// After every commit and every merge, each term's holders are exactly
    /// the committed live memories whose text holds it: a rewritten memory
    /// holds only its new text's terms, a forgotten one holds none, a memory
    /// rewritten several times before one commit is counted once, and a
    /// merge changes no count.
    #[test]
    fn a_terms_holders_are_the_live_memories_holding_it_across_rewrites_forgets_and_merges(
        ops in prop::collection::vec(op(), 1..32),
    ) {
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let lexical = indexes.get(space()).expect("open");
        let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
        let terms = asked_terms();
        let mut writer = MemoryWriter::open(&lexical);
        let mut pending = BTreeMap::new();
        let mut committed = BTreeMap::new();
        for op in ops.into_iter().chain([Op::Commit]) {
            match op {
                Op::Upsert(slot, words) => {
                    let body = text(&words);
                    writer.upsert(slot, &body);
                    pending.insert(slot, Some(body));
                }
                Op::Forget(slot) => {
                    writer.forget(slot);
                    pending.insert(slot, None);
                }
                Op::Commit | Op::Merge => {
                    if matches!(op, Op::Commit) {
                        writer.commit();
                        for (slot, body) in std::mem::take(&mut pending) {
                            match body {
                                Some(body) => committed.insert(slot, body),
                                None => committed.remove(&slot),
                            };
                        }
                    } else {
                        writer.merge_all();
                    }
                    prop_assert_eq!(
                        holders(&retriever, &lexical, &terms),
                        expected_holders(&committed, &terms),
                        "after {:?}: terms {:?}, memories {:?}, segments {:?}",
                        op, terms, committed, writer.segments()
                    );
                }
            }
        }
    }
}

/// Freight notes over three commits: a forgotten memory, a rewritten one and
/// a term left only in deleted documents leave the counts at the live
/// memories; merging every segment drops the deleted documents into one
/// segment with none deleted, read from its document frequency alone, and
/// every count stays where it was.
#[test]
fn a_merge_that_drops_deleted_documents_leaves_every_terms_holders_unchanged() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let lexical = indexes.get(space()).expect("open");
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
    let mut writer = MemoryWriter::open(&lexical);
    for slot in 1..=4 {
        writer.upsert(slot, "sensor dock");
    }
    writer.commit();
    for slot in 5..=8 {
        writer.upsert(slot, "sensor parcel");
    }
    writer.commit();
    writer.forget(1);
    writer.upsert(5, "ledger dock");
    writer.forget(6);
    writer.upsert(9, "lantern");
    writer.forget(9);
    writer.commit();

    let terms = analyzed(&["sensor", "dock", "parcel", "ledger", "lantern"]);
    // sensor: 2, 3, 4, 7, 8; dock: 2, 3, 4, 5; parcel: 7, 8; ledger: 5.
    let live = vec![5, 4, 2, 1, 0];
    assert!(
        writer.segments().iter().any(|&(_, deleted)| deleted > 0),
        "{:?}",
        writer.segments()
    );
    assert_eq!(holders(&retriever, &lexical, &terms), live);

    writer.merge_all();
    assert_eq!(writer.segments(), vec![(6, 0)]);
    assert_eq!(holders(&retriever, &lexical, &terms), live);
}

/// A clinical note rewritten twice before one commit leaves one live
/// document in the segment that holds all three versions, so it holds only
/// its last text's terms, once.
#[test]
fn a_memory_rewritten_twice_before_one_commit_holds_only_its_last_texts_terms_once() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let lexical = indexes.get(space()).expect("open");
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
    let mut writer = MemoryWriter::open(&lexical);
    writer.upsert(1, "sensor ledger");
    writer.upsert(1, "sensor dock");
    writer.upsert(1, "sensor parcel");
    writer.upsert(2, "dock");
    writer.commit();

    assert_eq!(writer.segments(), vec![(4, 2)]);
    let terms = analyzed(&["sensor", "ledger", "dock", "parcel"]);
    assert_eq!(holders(&retriever, &lexical, &terms), vec![1, 0, 1, 1]);
}

/// Holders asked of a generation other than the space's open one are zero
/// for every term: a superseded generation's memory documents are not the
/// space's memories.
#[test]
fn holders_asked_of_another_generation_are_zero_for_every_term() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let lexical = indexes.get(space()).expect("open");
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
    let mut writer = MemoryWriter::open(&lexical);
    writer.upsert(1, "sensor dock");
    writer.commit();
    let terms = analyzed(&["sensor", "dock"]);
    assert_eq!(holders(&retriever, &lexical, &terms), vec![1, 1]);

    let open = lexical.identity();
    let other = LexicalGenerationIdentity::new(*open.namespace(), *open.space(), [3; 16])
        .expect("identity");
    assert_ne!(other, open);
    assert_eq!(
        retriever
            .memory_term_holders(space(), other, &terms)
            .expect("memory term holders"),
        vec![0, 0]
    );
}
