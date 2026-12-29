//! A memory-text search over a text index that covers every document returns
//! exactly the documents the native postings match: a document matches a cue
//! when one of the cue's analyzed terms (`lexical_terms`) is one of the
//! document's analyzed terms. The search is built the way the recall lane
//! builds it, from the cue's surface terms (`lexical_query_terms`), each a
//! quoted query term analyzed by the index's own tokenizer.
//!
//! Recall's lexical lane trusts this: over a fully covered snapshot it takes
//! the search's best hits and skips the postings traversal, so a document the
//! postings match but the search misses would be lost to recall.
//!
//! The oracle is the data: generated documents and cues over words of every
//! token class the analyzer treats specially (inflected words, dotted and
//! underscore identifiers, ticket ids, URLs, apostrophes, hyphens, digits,
//! case, CJK runs).

use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::sync::Arc;

use ::brain_index;
use brain_core::{MemoryId, NamespaceId, SpaceId};
use brain_index::tantivy_shard::tokenizer::{lexical_query_terms, lexical_terms};
use brain_index::tantivy_shard::LexicalCoverage;
use brain_index::{
    LexicalIndexes, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
    RankedItemId, SpaceAddress, SpaceLexical, TantivyLexicalRetriever, WriterPermits,
    DEFAULT_RESIDENT_SPACES,
};
use proptest::prelude::*;
use tantivy::{IndexWriter, TantivyDocument};
use tempfile::TempDir;

#[path = "support/lexical.rs"]
mod support;

use support::TestDirs;

const NS: NamespaceId = NamespaceId::SYSTEM;

/// Words of every token class the analyzer handles on its own path. A
/// generated document or cue joins some of them with spaces.
const WORDS: &[&str] = &[
    "lantern",
    "lanterns",
    "running",
    "runs",
    "ran",
    "Harbor",
    "harbour",
    "ÉCOLE",
    "école",
    "o'brien",
    "don't",
    "well-known",
    "known",
    "config.yaml",
    "config",
    "yaml",
    "brain_db",
    "brain",
    "JIRA-1234",
    "jira",
    "1234",
    "v2.3.1",
    "https://example.com/a/b?q=1",
    "example",
    "東京タワー",
    "東京",
    "タワー",
    "naïve",
    "naive",
    "C++",
    "e-mail",
    "mail",
    "42",
    "x86_64",
];

fn space_id() -> SpaceId {
    SpaceId::from([7; 16])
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

fn commit(lexical: &SpaceLexical, docs: &[String]) {
    let handle = &lexical.memory_text;
    let heap = usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).expect("heap");
    let mut writer: IndexWriter = handle
        .index
        .writer_with_num_threads(1, heap)
        .expect("writer");
    let schema = handle.index.schema();
    for (slot, text) in docs.iter().enumerate() {
        let mut doc = TantivyDocument::default();
        doc.add_bytes(
            schema.get_field("memory_id").expect("memory_id"),
            &MemoryId::pack(0, slot as u64 + 1, 0).raw().to_be_bytes(),
        );
        doc.add_text(schema.get_field("text").expect("text"), text);
        writer.add_document(doc).expect("add");
    }
    handle
        .commit_memory(&mut writer, LexicalCoverage::Complete(docs.len() as u64))
        .expect("commit");
    writer.wait_merging_threads().expect("merges finish");
}

/// The documents the native postings match for `cue`.
fn postings_matches(docs: &[String], cue: &str) -> BTreeSet<u64> {
    let cue_terms: HashSet<String> = lexical_terms(cue).into_iter().collect();
    docs.iter()
        .enumerate()
        .filter(|(_, text)| lexical_terms(text).iter().any(|t| cue_terms.contains(t)))
        .map(|(slot, _)| slot as u64 + 1)
        .collect()
}

/// The documents the memory-text search returns for `cue`.
fn search_matches(retriever: &TantivyLexicalRetriever, docs: usize, cue: &str) -> BTreeSet<u64> {
    let query = LexicalQuery {
        terms: lexical_query_terms(cue),
        ..LexicalQuery::default()
    };
    let config = LexicalRetrieverConfig {
        top_k: docs + 1,
        min_score: Some(f32::MIN_POSITIVE),
        ..LexicalRetrieverConfig::default()
    };
    retriever
        .retrieve(NS, &[space_id()], &query, LexicalScope::MemoryText, &config)
        .expect("search")
        .into_iter()
        .map(|item| match item.id {
            RankedItemId::Memory(id) => id.slot(),
            other => panic!("memory scope returned {other:?}"),
        })
        .collect()
}

fn text(words: &[usize]) -> String {
    words
        .iter()
        .map(|&w| WORDS[w % WORDS.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 24, ..ProptestConfig::default() })]

    #[test]
    fn a_covered_search_returns_exactly_the_documents_the_postings_match(
        docs in prop::collection::vec(prop::collection::vec(0..WORDS.len(), 1..6), 1..16),
        cues in prop::collection::vec(prop::collection::vec(0..WORDS.len(), 1..4), 1..6),
    ) {
        let docs: Vec<String> = docs.iter().map(|words| text(words)).collect();
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let lexical = indexes
            .get(SpaceAddress::new(NS, space_id()))
            .expect("open");
        commit(&lexical, &docs);
        let retriever = TantivyLexicalRetriever::new(indexes);
        for cue in cues.iter().map(|words| text(words)) {
            prop_assert_eq!(
                search_matches(&retriever, docs.len(), &cue),
                postings_matches(&docs, &cue),
                "cue {:?} over {:?}",
                cue,
                docs
            );
        }
    }
}

/// Each word alone, as a one-word document and a one-word cue, against every
/// other word: the exhaustive pairwise case of the property above.
#[test]
fn every_word_pair_matches_in_the_search_exactly_when_the_postings_match() {
    let docs: Vec<String> = WORDS.iter().map(|w| (*w).to_owned()).collect();
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let lexical = indexes
        .get(SpaceAddress::new(NS, space_id()))
        .expect("open");
    commit(&lexical, &docs);
    let retriever = TantivyLexicalRetriever::new(indexes);
    let mut differ = Vec::new();
    for cue in WORDS {
        let search = search_matches(&retriever, docs.len(), cue);
        let postings = postings_matches(&docs, cue);
        if search != postings {
            differ.push(format!("{cue:?}: search {search:?}, postings {postings:?}"));
        }
    }
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}
