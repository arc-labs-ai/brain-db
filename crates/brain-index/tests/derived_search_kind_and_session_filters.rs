//! A derived statement search admits exactly the documents that hold the cue,
//! are of one of the asked kinds and, when sessions are named, belong to one
//! of them. No asked kind admits nothing, every kind admits every document,
//! no named session admits every session, and a named session holding no
//! document admits nothing. The filters only narrow: each admitted document
//! keeps the score the unfiltered search gives it.
//!
//! The oracle is the fixture: each document's kind, session and text are
//! known, so the expected set for every combination of kinds and sessions is
//! computed directly.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use ::brain_index;
use brain_core::{MemoryId, NamespaceId, SpaceId, StatementId};
use brain_index::tantivy_shard::retriever::LexicalDocumentKind;
use brain_index::{
    statements_schema, LexicalFilters, LexicalIndexes, LexicalQuery, LexicalRetriever,
    LexicalRetrieverConfig, SpaceAddress, SpaceLexical, StatementTail, TantivyLexicalRetriever,
    WriterPermits, DEFAULT_RESIDENT_SPACES,
};
use tantivy::merge_policy::NoMergePolicy;
use tantivy::TantivyDocument;
use tempfile::TempDir;

#[path = "support/lexical.rs"]
mod support;

use support::TestDirs;

const NS: NamespaceId = NamespaceId::SYSTEM;

/// The sessions the fixture's documents belong to; 0 is the session of a
/// document filed with none.
const SESSIONS: [u64; 3] = [7, 9, 0];

fn space() -> SpaceAddress {
    SpaceAddress::new(NS, SpaceId::from([5; 16]))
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

/// One fixture document: its kind, its session and whether it holds the cue.
#[derive(Clone, Copy, Debug)]
struct Filed {
    kind: LexicalDocumentKind,
    session: u64,
    holds_cue: bool,
}

/// Incident notes: every kind in every session, each with documents that
/// hold the cue with different term frequencies and one that does not.
fn fixture() -> BTreeMap<u8, Filed> {
    (1..=36u8)
        .map(|id| {
            let at = usize::from(id);
            (
                id,
                Filed {
                    kind: LexicalDocumentKind::ALL[at % 3],
                    session: SESSIONS[(at / 3) % 3],
                    holds_cue: at % 4 != 3,
                },
            )
        })
        .collect()
}

fn derived_document(id: u8, filed: Filed) -> TantivyDocument {
    let schema = statements_schema();
    let field = |name| schema.get_field(name).expect(name);
    let source = MemoryId::pack(0, u64::from(id), 0);
    let mut key = [id; 33];
    key[0] = filed.kind as u8;
    key[1..17].copy_from_slice(&source.to_be_bytes());
    let text = match (filed.holds_cue, id % 4) {
        (false, _) => "the rollback was paged",
        (true, 0) => "the outage outage outage was paged",
        (true, 1) => "the outage outage was paged",
        (true, _) => "the outage was paged",
    };
    let mut doc = TantivyDocument::default();
    doc.add_u64(field("document_kind"), filed.kind as u64);
    doc.add_bytes(field("derived_document_id"), &key);
    doc.add_bytes(field("derived_source"), &source.to_be_bytes());
    doc.add_text(field("derived_text"), text);
    doc.add_u64(field("derived_session"), filed.session);
    doc.add_u64(field("derived_recorded_at_unix_nanos"), 0);
    doc
}

fn publish(lexical: &SpaceLexical, documents: &BTreeMap<u8, Filed>) {
    let mut writer = lexical
        .statements
        .index
        .writer_with_options(
            tantivy::indexer::IndexWriterOptions::builder()
                .num_merge_threads(1)
                .build(),
        )
        .expect("writer");
    writer.set_merge_policy(Box::new(NoMergePolicy));
    for (&id, &filed) in documents {
        writer
            .add_document(derived_document(id, filed))
            .expect("add");
    }
    writer.commit().expect("commit");
    lexical.statements.bump_commit_generation();
}

/// The search's hits as statement id → (kind, score).
fn search(
    retriever: &TantivyLexicalRetriever,
    lexical: &SpaceLexical,
    kinds: &[LexicalDocumentKind],
    sessions: &[u64],
) -> BTreeMap<StatementId, (LexicalDocumentKind, f32)> {
    let query = LexicalQuery {
        terms: vec!["outage".into()],
        filters: LexicalFilters {
            session_ids: sessions.to_vec(),
            ..Default::default()
        },
        ..Default::default()
    };
    let config = LexicalRetrieverConfig {
        top_k: 64,
        ..Default::default()
    };
    let identity = lexical.statements.identity();
    let published = retriever
        .published_statements(space(), identity, &mut || {})
        .expect("pin the published statements");
    let tail = StatementTail::default()
        .with_published(published)
        .expect("an empty tail pins beside any generation");
    retriever
        .retrieve_derived_statements(space(), identity, &query, kinds, &tail, &config)
        .expect("derived search")
        .into_iter()
        .map(|hit| {
            let (_, id, kind, _, score) = hit.into_parts();
            (id, (kind, score))
        })
        .collect()
}

/// Every subset of the derived kinds, the empty one included.
fn kind_sets() -> Vec<Vec<LexicalDocumentKind>> {
    (0..8usize)
        .map(|mask| {
            LexicalDocumentKind::ALL
                .into_iter()
                .enumerate()
                .filter(|(at, _)| mask & (1 << at) != 0)
                .map(|(_, kind)| kind)
                .collect()
        })
        .collect()
}

#[test]
fn a_derived_search_admits_exactly_the_asked_kinds_in_the_named_sessions_with_unfiltered_scores() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let lexical = indexes.get(space()).expect("open");
    let documents = fixture();
    publish(&lexical, &documents);
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));

    let unfiltered = search(&retriever, &lexical, &LexicalDocumentKind::ALL, &[]);
    assert_eq!(
        unfiltered.len(),
        documents.values().filter(|filed| filed.holds_cue).count(),
        "{unfiltered:?}"
    );
    let session_sets: [&[u64]; 8] = [
        &[],
        &[7],
        &[9],
        &[0],
        &[7, 9],
        &[7, 9, 0],
        &[999],
        &[7, 999],
    ];
    for kinds in kind_sets() {
        for sessions in session_sets {
            let expected: BTreeMap<_, _> = documents
                .iter()
                .filter(|(_, filed)| {
                    filed.holds_cue
                        && kinds.contains(&filed.kind)
                        && (sessions.is_empty() || sessions.contains(&filed.session))
                })
                .map(|(&id, _)| {
                    let id = StatementId::from([id; 16]);
                    (id, unfiltered[&id])
                })
                .collect();
            assert_eq!(
                search(&retriever, &lexical, &kinds, sessions),
                expected,
                "kinds {kinds:?}, sessions {sessions:?}"
            );
        }
    }
}
