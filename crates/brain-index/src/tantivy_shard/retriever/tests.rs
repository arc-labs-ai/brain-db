//! Unit tests for the LexicalRetriever.

use std::sync::Arc;

use brain_core::StatementKind;
use brain_core::{MemoryId, MemoryKind, SpaceId, StatementId};
use tantivy::{TantivyDocument, Term};
use tempfile::TempDir;

use super::{
    LexicalError, LexicalFilters, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
    RankedItemId, TantivyLexicalRetriever,
};
use crate::tantivy_shard::{
    LexicalDirs, LexicalIndexes, LexicalScope, SpaceAddress, SpaceLexical, TestDirs,
};
use crate::tantivy_shard::{PinnedStatementTail, StatementTail};
use crate::LexicalGenerationIdentity;

/// The namespace these tests read and write.
const NS: brain_core::NamespaceId = brain_core::NamespaceId::SYSTEM;

fn ns(raw: u32) -> brain_core::NamespaceId {
    brain_core::NamespaceId::from(raw)
}

/// The space most tests read and write.
fn home() -> SpaceId {
    SpaceId::from([1u8; 16])
}

fn registry(root: &std::path::Path) -> Arc<LexicalIndexes> {
    Arc::new(LexicalIndexes::new(
        Arc::new(TestDirs::at(root)),
        crate::tantivy_shard::DEFAULT_RESIDENT_SPACES,
        crate::tantivy_shard::WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    ))
}

/// Build the home space's open indexes plus a retriever over the registry that
/// holds them. The retriever resolves `(NS, home())` through the same
/// registry, so a document written through the returned handles is the
/// document the retriever reads.
fn fresh() -> (TempDir, Arc<SpaceLexical>, TantivyLexicalRetriever) {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let lexical = indexes
        .get(SpaceAddress::new(NS, home()))
        .expect("open space indexes");
    let retriever = TantivyLexicalRetriever::new(indexes);
    (dir, lexical, retriever)
}

/// A registry and a retriever over it, for tests that write several spaces.
fn fresh_registry() -> (TempDir, Arc<LexicalIndexes>, TantivyLexicalRetriever) {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let retriever = TantivyLexicalRetriever::new(indexes.clone());
    (dir, indexes, retriever)
}

/// One space of `NS`, opened through `indexes`.
fn space_of(indexes: &LexicalIndexes, space: SpaceId) -> Arc<SpaceLexical> {
    indexes
        .get(SpaceAddress::new(NS, space))
        .expect("open space indexes")
}

/// Index a memory carrying no session — session `0`, which is what the write
/// path stamps when the caller named none.
fn write_memory(
    shard: &SpaceLexical,
    id: MemoryId,
    text: &str,
    kind: MemoryKind,
    ingested_at: u64,
) {
    write_memory_in_session(shard, id, text, kind, ingested_at, 0);
}

/// Index a memory into one session. The production indexer stamps `session` on
/// every memory document, so the filter's term lookup finds the default
/// session's documents under session `0` and not under "field absent".
#[allow(clippy::too_many_arguments)]
fn write_memory_in_session(
    shard: &SpaceLexical,
    id: MemoryId,
    text: &str,
    kind: MemoryKind,
    ingested_at: u64,
    session: u64,
) {
    let schema = shard.memory_text.index.schema();
    let id_field = schema.get_field("memory_id").unwrap();
    let text_field = schema.get_field("text").unwrap();
    let kind_field = schema.get_field("kind").unwrap();
    let ingested_at_field = schema.get_field("ingested_at").unwrap();
    let session_field = schema.get_field("session").unwrap();

    let mut writer = shard
        .memory_text
        .index
        .writer_with_num_threads(1, 50_000_000)
        .expect("writer");
    let mut doc = TantivyDocument::default();
    doc.add_bytes(id_field, &id.raw().to_be_bytes());
    doc.add_text(text_field, text);
    doc.add_u64(
        kind_field,
        match kind {
            MemoryKind::Episodic => 0,
            MemoryKind::Semantic => 1,
            MemoryKind::Consolidated => 2,
        },
    );
    doc.add_u64(ingested_at_field, ingested_at);
    doc.add_u64(session_field, session);
    writer.add_document(doc).expect("add doc");
    writer.commit().expect("commit");
    // Mirror the production indexer: a commit advances the handle's commit
    // generation so the retriever knows to reload. Without this the
    // reload-gated retriever would not observe writes made across queries.
    shard.memory_text.bump_commit_generation();
}

// Test helper that mirrors the underlying schema's field set; introducing a
// builder struct would just shadow the same nine fields without improving
// the test sites.
#[allow(clippy::too_many_arguments)]
fn write_statement(
    shard: &SpaceLexical,
    id: StatementId,
    subject_name: &str,
    predicate_name: &str,
    predicate_id: u32,
    object_text: &str,
    kind: StatementKind,
    confidence: f32,
    extracted_at_ms: u64,
) {
    write_statement_in_session(
        shard,
        id,
        subject_name,
        predicate_name,
        predicate_id,
        object_text,
        kind,
        confidence,
        extracted_at_ms,
        0,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_statement_in_session(
    shard: &SpaceLexical,
    id: StatementId,
    subject_name: &str,
    predicate_name: &str,
    predicate_id: u32,
    object_text: &str,
    kind: StatementKind,
    confidence: f32,
    extracted_at_ms: u64,
    session: u64,
) {
    let schema = shard.statements.index.schema();
    let id_field = schema.get_field("statement_id").unwrap();
    let subj_field = schema.get_field("subject_name").unwrap();
    let pred_name_field = schema.get_field("predicate_name").unwrap();
    let pred_id_field = schema.get_field("predicate_id").unwrap();
    let obj_field = schema.get_field("object_text").unwrap();
    let kind_field = schema.get_field("kind").unwrap();
    let bucket_field = schema.get_field("confidence_bucket").unwrap();
    let extracted_field = schema.get_field("extracted_at").unwrap();
    let session_field = schema.get_field("session").unwrap();

    // Mirrors the canonical bucket formula (floor(c*10).clamp(0,10),
    // 0..=10) used by brain-metadata + the brain-ops tantivy writer.
    let bucket = ((confidence.clamp(0.0, 1.0) * 10.0).floor() as u64).min(10);

    let mut writer = shard
        .statements
        .index
        .writer_with_num_threads(1, 50_000_000)
        .expect("writer");
    let mut doc = TantivyDocument::default();
    doc.add_bytes(id_field, &id.to_bytes());
    doc.add_text(subj_field, subject_name);
    doc.add_text(pred_name_field, predicate_name);
    doc.add_u64(schema.get_field("document_kind").unwrap(), 0);
    doc.add_u64(pred_id_field, u64::from(predicate_id));
    doc.add_text(obj_field, object_text);
    doc.add_u64(kind_field, u64::from(kind.as_u8()));
    doc.add_u64(bucket_field, bucket);
    doc.add_u64(extracted_field, extracted_at_ms);
    doc.add_u64(session_field, session);
    writer.add_document(doc).expect("add doc");
    writer.commit().expect("commit");
    // Mirror the production indexer: advance the commit generation so the
    // reload-gated retriever reloads and observes this write.
    shard.statements.bump_commit_generation();
}

fn term_query(term: &str) -> LexicalQuery {
    LexicalQuery {
        terms: vec![term.into()],
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Memory scope.
// ---------------------------------------------------------------------------

#[test]
fn terms_query_returns_hits_in_memory_scope() {
    let (_dir, shard, retriever) = fresh();
    write_memory(
        &shard,
        MemoryId::pack(0, 1, 0),
        "the quick brown fox",
        MemoryKind::Episodic,
        0,
    );

    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("quick"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1);
    assert_eq!(result[0].rank, 1);
    assert!(result[0].score > 0.0);
    assert!(matches!(result[0].id, RankedItemId::Memory(_)));
    assert!(result[0].snippet.is_none());
}

#[test]
fn empty_result_is_ok_not_error() {
    let (_dir, _shard, retriever) = fresh();
    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("nonexistent"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");
    assert!(result.is_empty());
}

/// Both scopes of a space that was never written answer empty, and the read
/// leaves no directory behind for the space.
#[test]
fn a_read_of_a_never_written_space_answers_empty_and_creates_nothing() {
    let (dir, indexes, retriever) = fresh_registry();
    let unwritten = SpaceId::from([0xC3; 16]);
    for scope in [LexicalScope::MemoryText, LexicalScope::StatementText] {
        let result = retriever
            .retrieve(
                NS,
                &[unwritten],
                &term_query("anything"),
                scope,
                &LexicalRetrieverConfig::default(),
            )
            .expect("a space with no index answers empty");
        assert!(result.is_empty());
    }
    assert!(!indexes.is_resident(SpaceAddress::new(NS, unwritten)));
    assert!(
        !dir.path()
            .join(NS.raw().to_string())
            .join(unwritten.0.to_string())
            .exists(),
        "a read must not create the space's index directories",
    );
}

/// A read of a space whose index directories were erased answers empty and
/// does not recreate them.
#[test]
fn a_read_of_an_erased_space_answers_empty_and_creates_nothing() {
    let (dir, indexes, retriever) = fresh_registry();
    let erased = SpaceId::from([0xD4; 16]);
    write_memory(
        &space_of(&indexes, erased),
        MemoryId::pack(0, 1, 0),
        "erased space text",
        MemoryKind::Episodic,
        0,
    );
    let read = |retriever: &TantivyLexicalRetriever| {
        retriever
            .retrieve(
                NS,
                &[erased],
                &term_query("erased"),
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve")
    };
    assert_eq!(read(&retriever).len(), 1);

    let space_dir = dir
        .path()
        .join(NS.raw().to_string())
        .join(erased.0.to_string());
    indexes.release(SpaceAddress::new(NS, erased));
    std::fs::remove_dir_all(&space_dir).expect("erase the space's index directories");

    assert!(read(&retriever).is_empty());
    assert!(!indexes.is_resident(SpaceAddress::new(NS, erased)));
    assert!(
        !space_dir.exists(),
        "a read of an erased space must not recreate its index directories",
    );
}

#[test]
fn ranks_are_dense_and_one_based() {
    let (_dir, shard, retriever) = fresh();
    for (slot, text) in [
        (1u64, "alpha alpha alpha alpha"),
        (2u64, "alpha beta gamma"),
        (3u64, "alpha"),
    ] {
        write_memory(
            &shard,
            MemoryId::pack(0, slot, 0),
            text,
            MemoryKind::Episodic,
            slot * 1000,
        );
    }

    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("alpha"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig {
                top_k: 10,
                ..Default::default()
            },
        )
        .expect("retrieve");

    assert_eq!(result.len(), 3);
    assert_eq!(result[0].rank, 1);
    assert_eq!(result[1].rank, 2);
    assert_eq!(result[2].rank, 3);
    // BM25 ranks by repetition (TF) — doc 1 should outrank doc 3.
    assert!(result[0].score >= result[1].score);
    assert!(result[1].score >= result[2].score);
}

/// A read names its spaces, and only those spaces' indexes are probed: a
/// sibling space's document is not filtered out of the result, it was never on
/// the read's path.
#[test]
fn a_read_reaches_only_the_spaces_it_names() {
    let (_dir, indexes, retriever) = fresh_registry();
    let a = SpaceId::from([0xA1; 16]);
    let b = SpaceId::from([0xB2; 16]);
    write_memory(
        &space_of(&indexes, a),
        MemoryId::pack(0, 1, 0),
        "common term in a",
        MemoryKind::Episodic,
        0,
    );
    write_memory(
        &space_of(&indexes, b),
        MemoryId::pack(0, 2, 0),
        "common term in b",
        MemoryKind::Episodic,
        0,
    );

    let result = retriever
        .retrieve(
            NS,
            &[a],
            &term_query("common"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1);
    assert!(matches!(result[0].id, RankedItemId::Memory(id) if id.slot() == 1));
    assert_eq!(
        num_docs(&space_of(&indexes, a).memory_text.index),
        1,
        "space a's index holds only space a's document",
    );
}

/// A read across several spaces merges their hits into one ranked list, and a
/// space it does not name contributes nothing.
#[test]
fn a_read_across_several_spaces_merges_their_hits() {
    let (_dir, indexes, retriever) = fresh_registry();
    let spaces = [
        SpaceId::from([0xA1; 16]),
        SpaceId::from([0xA2; 16]),
        SpaceId::from([0xA3; 16]),
    ];
    for (slot, space) in (1u64..).zip(spaces) {
        write_memory(
            &space_of(&indexes, space),
            MemoryId::pack(0, slot, 0),
            "common term",
            MemoryKind::Episodic,
            0,
        );
    }

    let result = retriever
        .retrieve(
            NS,
            &spaces[..2],
            &term_query("common"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig {
                top_k: 10,
                ..Default::default()
            },
        )
        .expect("retrieve");

    let slots: std::collections::HashSet<u64> = result
        .iter()
        .map(|item| match item.id {
            RankedItemId::Memory(id) => id.slot(),
            _ => panic!("expected Memory id"),
        })
        .collect();
    assert_eq!(slots, std::collections::HashSet::from([1, 2]));
    let ranks: Vec<u32> = result.iter().map(|item| item.rank).collect();
    assert_eq!(
        ranks,
        vec![1, 2],
        "the merged list is ranked densely from one"
    );
}

/// The merged list is cut to `top_k` across every space, not per space, and an
/// empty space list reads nothing.
#[test]
fn a_merged_read_keeps_the_best_top_k_overall() {
    let (_dir, indexes, retriever) = fresh_registry();
    let strong = SpaceId::from([0xC1; 16]);
    let weak = SpaceId::from([0xC2; 16]);
    write_memory(
        &space_of(&indexes, strong),
        MemoryId::pack(0, 1, 0),
        "ledger ledger ledger",
        MemoryKind::Episodic,
        0,
    );
    write_memory(
        &space_of(&indexes, weak),
        MemoryId::pack(0, 2, 0),
        "ledger and a great deal of unrelated padding text",
        MemoryKind::Episodic,
        0,
    );
    let config = LexicalRetrieverConfig {
        top_k: 1,
        ..Default::default()
    };
    let result = retriever
        .retrieve(
            NS,
            &[weak, strong],
            &term_query("ledger"),
            LexicalScope::MemoryText,
            &config,
        )
        .expect("retrieve");
    assert_eq!(result.len(), 1);
    assert!(matches!(result[0].id, RankedItemId::Memory(id) if id.slot() == 1));

    let nothing = retriever
        .retrieve(
            NS,
            &[],
            &term_query("ledger"),
            LexicalScope::MemoryText,
            &config,
        )
        .expect("retrieve");
    assert!(nothing.is_empty());
}

fn num_docs(index: &tantivy::Index) -> u64 {
    index.reader().expect("reader").searcher().num_docs()
}

#[test]
fn created_at_range_filter_narrows() {
    let (_dir, shard, retriever) = fresh();
    write_memory(
        &shard,
        MemoryId::pack(0, 1, 0),
        "hello",
        MemoryKind::Episodic,
        199_999_999,
    );
    write_memory(
        &shard,
        MemoryId::pack(0, 2, 0),
        "hello",
        MemoryKind::Episodic,
        800_999_999,
    );
    write_memory(
        &shard,
        MemoryId::pack(0, 3, 0),
        "hello",
        MemoryKind::Episodic,
        801_000_000,
    );

    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &LexicalQuery {
                terms: vec!["hello".into()],
                filters: LexicalFilters {
                    created_at_ms: Some(200..=800),
                    ..Default::default()
                },
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1, "exactly the middle doc should match");
    assert!(matches!(result[0].id, RankedItemId::Memory(id) if id.slot() == 2));
}

// ---------------------------------------------------------------------------
// Memory session scope.
//
// `session_ids` names the conversations a read may draw from, inside one
// `(namespace, space)` tenant. The contract these pin is enforcement, not
// forwarding: a named session narrows the result set, session `0` is the
// ordinary selectable value "the memory carries no session" rather than a
// wildcard, and a session holding no documents yields nothing instead of
// everything.
// ---------------------------------------------------------------------------

/// Three memories with identical text in one space, in sessions 7, 9 and the
/// default (0). Slot number identifies each: slot 7 → session 7, slot 9 →
/// session 9, slot 1 → session 0.
fn three_sessions() -> (TempDir, Arc<SpaceLexical>, TantivyLexicalRetriever) {
    let (dir, shard, retriever) = fresh();
    for (slot, session) in [(7u64, 7u64), (9, 9), (1, 0)] {
        write_memory_in_session(
            &shard,
            MemoryId::pack(0, slot, 0),
            "standup notes",
            MemoryKind::Episodic,
            0,
            session,
        );
    }
    (dir, shard, retriever)
}

fn session_hit_slots(retriever: &TantivyLexicalRetriever, session_ids: Vec<u64>) -> Vec<u64> {
    let mut slots: Vec<u64> = retriever
        .retrieve(
            NS,
            &[home()],
            &LexicalQuery {
                terms: vec!["standup".into()],
                filters: LexicalFilters {
                    session_ids,
                    ..Default::default()
                },
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig {
                top_k: 10,
                ..Default::default()
            },
        )
        .expect("retrieve")
        .into_iter()
        .map(|r| match r.id {
            RankedItemId::Memory(id) => id.slot(),
            other => panic!("memory scope returned {other:?}"),
        })
        .collect();
    slots.sort_unstable();
    slots
}

#[test]
fn session_filter_narrows_to_the_named_session() {
    let (_dir, _shard, retriever) = three_sessions();
    assert_eq!(
        session_hit_slots(&retriever, vec![7]),
        vec![7],
        "only the named session's memory is returned"
    );
    assert_eq!(session_hit_slots(&retriever, vec![9]), vec![9]);
    assert_eq!(
        session_hit_slots(&retriever, vec![7, 9]),
        vec![7, 9],
        "two sessions named admits both and nothing else"
    );
    assert_eq!(
        session_hit_slots(&retriever, Vec::new()),
        vec![1, 7, 9],
        "an empty session filter admits every session"
    );
}

#[test]
fn session_filter_default_session_is_selectable_not_a_wildcard() {
    let (_dir, _shard, retriever) = three_sessions();
    assert_eq!(
        session_hit_slots(&retriever, vec![0]),
        vec![1],
        "naming session 0 selects only the memory carrying no session"
    );
    assert_eq!(
        session_hit_slots(&retriever, vec![0, 7]),
        vec![1, 7],
        "session 0 unions with a named session like any other value"
    );
}

#[test]
fn session_filter_with_no_documents_returns_nothing() {
    let (_dir, _shard, retriever) = three_sessions();
    assert!(
        session_hit_slots(&retriever, vec![999]).is_empty(),
        "a session holding no documents narrows to nothing, it does not widen"
    );
}

#[test]
fn session_filter_never_widens_the_space_set() {
    // Session narrows WITHIN the named spaces. Naming a session present in
    // another space never reaches that space's index.
    let (_dir, indexes, retriever) = fresh_registry();
    let mine = SpaceId::from([0xD1; 16]);
    let theirs = SpaceId::from([0xD2; 16]);
    for (slot, space) in [(1u64, mine), (2, theirs)] {
        write_memory_in_session(
            &space_of(&indexes, space),
            MemoryId::pack(0, slot, 0),
            "standup notes",
            MemoryKind::Episodic,
            0,
            7,
        );
    }

    let result = retriever
        .retrieve(
            NS,
            &[mine],
            &LexicalQuery {
                terms: vec!["standup".into()],
                filters: LexicalFilters {
                    session_ids: vec![7],
                    ..Default::default()
                },
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig {
                top_k: 10,
                ..Default::default()
            },
        )
        .expect("retrieve");
    assert_eq!(result.len(), 1);
    assert!(matches!(result[0].id, RankedItemId::Memory(id) if id.slot() == 1));
}

#[test]
fn predicate_id_filter_on_memory_scope_errors() {
    let (_dir, _shard, retriever) = fresh();
    let err = retriever
        .retrieve(
            NS,
            &[home()],
            &LexicalQuery {
                terms: vec!["x".into()],
                filters: LexicalFilters {
                    predicate_id: Some(1),
                    ..Default::default()
                },
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect_err("must reject wrong-scope filter");
    assert!(matches!(err, LexicalError::QueryParseFailed(_)));
}

#[test]
fn min_score_filter_drops_low_hits() {
    let (_dir, shard, retriever) = fresh();
    write_memory(
        &shard,
        MemoryId::pack(0, 1, 0),
        "rare match here",
        MemoryKind::Episodic,
        0,
    );
    write_memory(
        &shard,
        MemoryId::pack(0, 2, 0),
        "rare rare rare rare",
        MemoryKind::Episodic,
        0,
    );

    let unfiltered = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("rare"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");
    assert_eq!(unfiltered.len(), 2);
    let max_score = unfiltered[0].score;

    let filtered = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("rare"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig {
                min_score: Some(max_score),
                ..Default::default()
            },
        )
        .expect("retrieve");
    assert!(filtered.len() <= unfiltered.len());
    for r in &filtered {
        assert!(r.score >= max_score);
    }
}

// ---------------------------------------------------------------------------
// Statement scope.
// ---------------------------------------------------------------------------

#[test]
fn statement_terms_query_returns_hits() {
    let (_dir, shard, retriever) = fresh();
    write_statement(
        &shard,
        StatementId::from([1u8; 16]),
        "Alice Wong",
        "lives_in",
        7,
        "Paris",
        StatementKind::Fact,
        0.8,
        0,
    );

    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("paris"),
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1);
    assert!(matches!(result[0].id, RankedItemId::Statement(_)));
}

#[test]
fn statement_session_filter_excludes_other_and_unscoped_sessions() {
    let (_dir, shard, retriever) = fresh();
    for (id, session) in [([7u8; 16], 7), ([9u8; 16], 9), ([0u8; 16], 0)] {
        write_statement_in_session(
            &shard,
            StatementId::from(id),
            "Alice",
            "notes",
            1,
            "standup notes",
            StatementKind::Fact,
            0.8,
            0,
            session,
        );
    }

    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &LexicalQuery {
                terms: vec!["standup".into()],
                filters: LexicalFilters {
                    session_ids: vec![7],
                    ..Default::default()
                },
                ..Default::default()
            },
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1);
    assert_eq!(
        result[0].id,
        RankedItemId::Statement(StatementId::from([7u8; 16]))
    );
}

#[test]
fn confidence_bucket_range_filter() {
    let (_dir, shard, retriever) = fresh();
    write_statement(
        &shard,
        StatementId::from([1u8; 16]),
        "Bob",
        "owns",
        1,
        "Bike",
        StatementKind::Fact,
        0.2,
        0,
    );
    write_statement(
        &shard,
        StatementId::from([2u8; 16]),
        "Bob",
        "owns",
        1,
        "Bike",
        StatementKind::Fact,
        0.5,
        0,
    );
    write_statement(
        &shard,
        StatementId::from([3u8; 16]),
        "Bob",
        "owns",
        1,
        "Bike",
        StatementKind::Fact,
        0.85,
        0,
    );

    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &LexicalQuery {
                terms: vec!["bike".into()],
                filters: LexicalFilters {
                    confidence_bucket: Some(4..=6),
                    ..Default::default()
                },
                ..Default::default()
            },
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1, "only the bucket-5 statement should match");
}

#[test]
fn a_statement_read_reaches_only_the_spaces_it_names() {
    let (_dir, indexes, retriever) = fresh_registry();
    let mine = SpaceId::from([0xE1; 16]);
    let theirs = SpaceId::from([0xE2; 16]);
    for (space, id) in [(mine, 1u8), (theirs, 2u8)] {
        write_statement(
            &space_of(&indexes, space),
            StatementId::from([id; 16]),
            "Diego",
            "joined",
            1,
            "billing team",
            StatementKind::Fact,
            0.9,
            0,
        );
    }
    let result = retriever
        .retrieve(
            NS,
            &[mine],
            &term_query("billing"),
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");
    assert_eq!(
        result.len(),
        1,
        "the other space's statement is not on the path"
    );
    assert_eq!(
        result[0].id,
        RankedItemId::Statement(StatementId::from([1u8; 16]))
    );
}

#[test]
fn predicate_id_filter_narrows_statement_hits() {
    let (_dir, shard, retriever) = fresh();
    write_statement(
        &shard,
        StatementId::from([1u8; 16]),
        "Dora",
        "loves",
        1,
        "trees",
        StatementKind::Preference,
        0.7,
        0,
    );
    write_statement(
        &shard,
        StatementId::from([2u8; 16]),
        "Dora",
        "hates",
        2,
        "trees",
        StatementKind::Preference,
        0.7,
        0,
    );

    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &LexicalQuery {
                terms: vec!["trees".into()],
                filters: LexicalFilters {
                    predicate_id: Some(2),
                    ..Default::default()
                },
                ..Default::default()
            },
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1);
}

#[test]
fn empty_query_returns_empty_result() {
    let (_dir, shard, retriever) = fresh();
    write_memory(
        &shard,
        MemoryId::pack(0, 1, 0),
        "anything",
        MemoryKind::Episodic,
        0,
    );
    let result = retriever
        .retrieve(
            NS,
            &[home()],
            &LexicalQuery::default(),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");
    assert!(result.is_empty());
}

// ---------------------------------------------------------------------------
// Space republication — the read side of the live tantivy rebuild.
// ---------------------------------------------------------------------------

/// A space republished into the registry is what the retriever serves
/// next, with no stale-mixed view in between (invariant #7).
///
/// There is no second directory and no second shard: the republished index is
/// the SAME space reopened, which is what a rebuild produces. A reader
/// bound to the pre-rebuild `Index` would keep serving its unlinked segments,
/// so the retriever must notice the replacement rather than reload.
#[test]
fn a_republished_space_is_what_the_retriever_serves_next() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs {
        root: dir.path().to_path_buf(),
    };
    let indexes = registry(dir.path());
    let shard_a = indexes
        .get(SpaceAddress::new(NS, home()))
        .expect("open space indexes");
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
    let alpha = MemoryId::pack(0, 1, 0);
    write_memory(&shard_a, alpha, "alpha", MemoryKind::Episodic, 0);
    let hits = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("alpha"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve alpha");
    assert_eq!(hits.len(), 1, "old index serves alpha before swap");
    assert_eq!(hits[0].id, RankedItemId::Memory(alpha));

    let memory_dir = dirs
        .dir(SpaceAddress::new(NS, home()), LexicalScope::MemoryText)
        .expect("a lexical directory");
    std::fs::remove_dir_all(memory_dir).expect("remove old memory index");
    indexes.release(SpaceAddress::new(NS, home()));
    let shard_b = indexes
        .get(SpaceAddress::new(NS, home()))
        .expect("reopen space indexes");
    let beta = MemoryId::pack(1, 2, 0);
    write_memory(&shard_b, beta, "beta", MemoryKind::Episodic, 0);

    let after_beta = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("beta"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve beta");
    assert_eq!(after_beta.len(), 1, "new index serves beta after swap");
    assert_eq!(after_beta[0].id, RankedItemId::Memory(beta));

    let after_alpha = retriever
        .retrieve(
            NS,
            &[home()],
            &term_query("alpha"),
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve alpha after swap");
    assert!(
        after_alpha.is_empty(),
        "old index content is gone after swap",
    );
}

/// A space can be republished repeatedly, and reads always reflect the
/// most recently published index.
#[test]
fn repeated_republication_always_serves_the_latest_index() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs {
        root: dir.path().to_path_buf(),
    };
    let indexes = registry(dir.path());
    let shard_a = indexes
        .get(SpaceAddress::new(NS, home()))
        .expect("open space indexes");
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
    write_memory(
        &shard_a,
        MemoryId::pack(0, 1, 0),
        "first",
        MemoryKind::Episodic,
        0,
    );

    for (i, term) in ["second", "third"].iter().enumerate() {
        let memory_dir = dirs
            .dir(SpaceAddress::new(NS, home()), LexicalScope::MemoryText)
            .expect("a lexical directory");
        std::fs::remove_dir_all(memory_dir).expect("remove old memory index");
        indexes.release(SpaceAddress::new(NS, home()));
        let shard = indexes
            .get(SpaceAddress::new(NS, home()))
            .expect("reopen space indexes");
        write_memory(
            &shard,
            MemoryId::pack(0, i as u64 + 2, 0),
            term,
            MemoryKind::Episodic,
            0,
        );
        let hits = retriever
            .retrieve(
                NS,
                &[home()],
                &term_query(term),
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve");
        assert_eq!(hits.len(), 1, "reads reflect the latest swap for {term}");
    }
}

/// A read in one namespace never sees another namespace's documents, and the
/// query carries no filter that could be removing them.
#[test]
fn a_read_in_one_namespace_cannot_reach_another_namespaces_documents() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = registry(dir.path());
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
    let neighbour = indexes
        .get(SpaceAddress::new(ns(2), home()))
        .expect("open neighbour namespace");
    let victim = indexes
        .get(SpaceAddress::new(ns(1), home()))
        .expect("open victim namespace");
    write_memory(
        &neighbour,
        MemoryId::pack(0, 2, 0),
        "neighbour",
        MemoryKind::Episodic,
        0,
    );
    write_memory(
        &victim,
        MemoryId::pack(0, 1, 0),
        "victim",
        MemoryKind::Episodic,
        0,
    );

    let victim_hits = retriever
        .retrieve(
            ns(1),
            &[home()],
            &LexicalQuery {
                terms: vec!["victim".into()],
                filters: LexicalFilters::default(),
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve victim");
    assert_eq!(victim_hits.len(), 1);
    let victim_neighbour_hits = retriever
        .retrieve(
            ns(1),
            &[home()],
            &LexicalQuery {
                terms: vec!["neighbour".into()],
                filters: LexicalFilters::default(),
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve neighbour from victim namespace");
    assert!(victim_neighbour_hits.is_empty());
    let neighbour_hits = retriever
        .retrieve(
            ns(2),
            &[home()],
            &LexicalQuery {
                terms: vec!["neighbour".into()],
                filters: LexicalFilters::default(),
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve neighbour");
    assert_eq!(neighbour_hits.len(), 1);
    let neighbour_victim_hits = retriever
        .retrieve(
            ns(2),
            &[home()],
            &LexicalQuery {
                terms: vec!["victim".into()],
                filters: LexicalFilters::default(),
                ..Default::default()
            },
            LexicalScope::MemoryText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve victim from neighbour namespace");
    assert!(neighbour_victim_hits.is_empty());
}

// ---------------------------------------------------------------------------
// Commit-generation reload gating — the retriever reloads only when the
// indexer's commit generation has advanced, but must still observe every
// committed write (read-your-commits, invariant #7). This guards the specific
// failure the optimization could introduce: a stale read that skips a reload
// after a real commit.
// ---------------------------------------------------------------------------

#[test]
fn retrieve_observes_each_commit_as_the_generation_advances() {
    let (_dir, shard, retriever) = fresh();

    // Each `write_memory` commits and bumps the generation (mirroring the
    // production indexer). The first query reloads off the sentinel; every
    // later query must reload again because the generation advanced — a gate
    // that reloaded only once would miss beta and gamma.
    let alpha = MemoryId::pack(0, 1, 0);
    write_memory(&shard, alpha, "alpha", MemoryKind::Episodic, 0);
    assert_eq!(
        retriever
            .retrieve(
                NS,
                &[home()],
                &term_query("alpha"),
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve alpha")
            .len(),
        1,
        "first commit is visible",
    );

    let beta = MemoryId::pack(0, 2, 0);
    write_memory(&shard, beta, "beta", MemoryKind::Episodic, 0);
    assert_eq!(
        retriever
            .retrieve(
                NS,
                &[home()],
                &term_query("beta"),
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve beta")
            .len(),
        1,
        "second commit is visible after the generation advanced",
    );

    let gamma = MemoryId::pack(0, 3, 0);
    write_memory(&shard, gamma, "gamma", MemoryKind::Episodic, 0);
    assert_eq!(
        retriever
            .retrieve(
                NS,
                &[home()],
                &term_query("gamma"),
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve gamma")
            .len(),
        1,
        "third commit is visible",
    );

    // The earlier commits are still present — reloading forward never drops
    // prior segments.
    assert_eq!(
        retriever
            .retrieve(
                NS,
                &[home()],
                &term_query("alpha"),
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve alpha again")
            .len(),
        1,
        "prior commits remain visible",
    );
}

#[test]
fn retrieve_is_stable_across_repeated_queries_without_new_commits() {
    // No new commit between queries ⇒ the generation does not advance ⇒ the
    // gate skips the reload, and results stay identical (the idempotency
    // contract the reload used to guarantee by reloading unconditionally).
    let (_dir, shard, retriever) = fresh();
    let id = MemoryId::pack(0, 1, 0);
    write_memory(&shard, id, "stable", MemoryKind::Episodic, 0);

    for _ in 0..3 {
        let hits = retriever
            .retrieve(
                NS,
                &[home()],
                &term_query("stable"),
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("retrieve");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, RankedItemId::Memory(id));
    }
}

// ---------------------------------------------------------------------------
// Reads racing a withdrawal of their own generation.
// ---------------------------------------------------------------------------

/// A registry whose opens of the home space can be made to race a withdrawal
/// of the home generation, holding one indexed statement about Paris.
fn home_with_withdrawals() -> (
    TempDir,
    Arc<LexicalIndexes>,
    Arc<crate::tantivy_shard::tests::WithdrawDuringOpen>,
    TantivyLexicalRetriever,
    crate::LexicalGenerationIdentity,
) {
    let dir = TempDir::new().expect("tempdir");
    let address = SpaceAddress::new(NS, home());
    let (indexes, dirs) =
        crate::tantivy_shard::tests::WithdrawDuringOpen::registry(dir.path(), address, address, 0);
    let shard = indexes.get(address).expect("open home");
    write_statement(
        &shard,
        StatementId::from([1u8; 16]),
        "Alice Wong",
        "lives_in",
        7,
        "Paris",
        StatementKind::Fact,
        0.8,
        0,
    );
    drop(shard);
    let identity = dirs
        .generation(address)
        .expect("generation")
        .expect("home generation");
    assert!(indexes.release(address), "the next read opens cold");
    let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
    (dir, indexes, dirs, retriever, identity)
}

/// A read whose cold open loses a race with its own generation's withdrawal
/// reopens and answers from the index.
#[test]
fn a_read_racing_its_own_generations_withdrawal_reopens_and_answers() {
    let (_dir, indexes, dirs, retriever, identity) = home_with_withdrawals();
    dirs.arm(1);
    let tail = latest(&retriever, identity);
    assert_eq!(dirs.remaining(), 0, "the withdrawal fired during the read");
    let hits = retriever
        .retrieve_facts(
            SpaceAddress::new(NS, home()),
            identity,
            &term_query("paris"),
            &tail,
            &LexicalRetrieverConfig::default(),
        )
        .expect("the read reopens after the withdrawal");
    assert_eq!(hits.len(), 1);
    assert!(indexes.is_resident(SpaceAddress::new(NS, home())));
}

/// A read whose generation is withdrawn on every open answers the typed
/// withdrawal after a bounded number of opens, not an internal error.
#[test]
fn a_read_withdrawn_on_every_open_answers_withdrawn_after_bounded_opens() {
    let (_dir, indexes, dirs, retriever, identity) = home_with_withdrawals();
    dirs.arm(10);
    let refused = retriever
        .published_statements(SpaceAddress::new(NS, home()), identity, &mut || {})
        .map(|_| ());
    assert!(
        matches!(
            refused,
            Err(LexicalError::Withdrawn { space, attempts: 3 }) if space == SpaceAddress::new(NS, home())
        ),
        "{refused:?}"
    );
    assert_eq!(dirs.remaining(), 7, "exactly three opens were attempted");
    assert!(!indexes.is_resident(SpaceAddress::new(NS, home())));
}

// ---------------------------------------------------------------------------
// Possessives: the query reaches the analyzer's whole word.
// ---------------------------------------------------------------------------

#[test]
fn a_possessive_cue_reaches_its_owner_without_a_stray_term() {
    let (_dir, shard, retriever) = fresh();
    let jivara = MemoryId::pack(0, 1, 0);
    write_memory(
        &shard,
        jivara,
        "Jivara's favorite movie is Midnight Lantern",
        MemoryKind::Episodic,
        0,
    );
    write_memory(
        &shard,
        MemoryId::pack(0, 2, 0),
        "Velk keeps a ferret named s",
        MemoryKind::Episodic,
        0,
    );
    let hits = |query: LexicalQuery| {
        retriever
            .retrieve(
                NS,
                &[home()],
                &query,
                LexicalScope::MemoryText,
                &LexicalRetrieverConfig::default(),
            )
            .expect("a possessive cue parses")
            .into_iter()
            .map(|hit| hit.id)
            .collect::<Vec<_>>()
    };
    for cue in ["Jivara's", "Jivara\u{2019}s", "Jivara", "jivara's"] {
        assert_eq!(
            hits(term_query(cue)),
            [RankedItemId::Memory(jivara)],
            "{cue} reaches Jivara's memory and no memory holding a bare `s`"
        );
    }
    let phrase = LexicalQuery {
        phrase_clauses: vec![vec!["Jivara's".into(), "favorite".into()]],
        ..Default::default()
    };
    assert_eq!(hits(phrase), [RankedItemId::Memory(jivara)]);
}

fn overlay_fact(
    id: u8,
    source: MemoryId,
    text: &str,
    kind: StatementKind,
    session: u64,
) -> TantivyDocument {
    let schema = crate::statements_schema();
    let field = |name| schema.get_field(name).unwrap();
    let mut doc = TantivyDocument::default();
    doc.add_u64(field("document_kind"), 0);
    doc.add_bytes(field("statement_id"), &[id; 16]);
    doc.add_bytes(field("fact_source"), &source.to_be_bytes());
    doc.add_text(field("subject_name"), text);
    doc.add_text(field("predicate_name"), text);
    doc.add_text(field("predicate_label"), text);
    doc.add_text(field("object_text"), text);
    doc.add_u64(field("kind"), u64::from(kind.as_u8()));
    doc.add_u64(field("session"), session);
    doc.add_u64(field("predicate_id"), 1);
    doc.add_u64(field("confidence_bucket"), 10);
    doc.add_u64(field("extracted_at"), 0);
    doc
}

fn overlay_derived(
    id: u8,
    source: MemoryId,
    text: &str,
    kind: super::LexicalDocumentKind,
    session: u64,
) -> TantivyDocument {
    let schema = crate::statements_schema();
    let field = |name| schema.get_field(name).unwrap();
    let mut key = [id; 33];
    key[0] = kind as u8;
    key[1..17].copy_from_slice(&source.to_be_bytes());
    let mut doc = TantivyDocument::default();
    doc.add_u64(field("document_kind"), kind as u64);
    doc.add_bytes(field("derived_document_id"), &key);
    doc.add_bytes(field("derived_source"), &source.to_be_bytes());
    doc.add_text(field("derived_text"), text);
    doc.add_u64(field("derived_session"), session);
    doc.add_u64(field("derived_recorded_at_unix_nanos"), 0);
    doc
}

fn publish_statements(shard: &SpaceLexical, documents: Vec<TantivyDocument>) {
    if documents.is_empty() {
        return;
    }
    commit_statements(shard, [], documents);
}

fn commit_statements(
    shard: &SpaceLexical,
    deletes: impl IntoIterator<Item = Term>,
    documents: Vec<TantivyDocument>,
) {
    let mut writer = shard
        .statements
        .index
        .writer_with_options(
            tantivy::indexer::IndexWriterOptions::builder()
                .num_merge_threads(1)
                .build(),
        )
        .unwrap();
    writer.set_merge_policy(Box::new(tantivy::merge_policy::NoMergePolicy));
    for term in deletes {
        writer.delete_term(term);
    }
    for document in documents {
        writer.add_document(document).unwrap();
    }
    writer.commit().unwrap();
    shard.statements.bump_commit_generation();
}

const DERIVED_KINDS: [super::LexicalDocumentKind; 3] = super::LexicalDocumentKind::ALL;

type StatementHits = Vec<(StatementId, u32, f32)>;

fn search_overlay(
    retriever: &TantivyLexicalRetriever,
    identity: LexicalGenerationIdentity,
    query: &LexicalQuery,
    kinds: &[super::LexicalDocumentKind],
    tail: &PinnedStatementTail,
    config: &LexicalRetrieverConfig,
) -> (StatementHits, StatementHits) {
    let space = SpaceAddress::new(NS, home());
    let facts = retriever
        .retrieve_facts(space, identity, query, tail, config)
        .unwrap();
    let derived = retriever
        .retrieve_derived_statements(space, identity, query, kinds, tail, config)
        .unwrap();
    (
        facts
            .into_iter()
            .map(|hit| {
                let RankedItemId::Statement(id) = hit.id else {
                    panic!("fact search returned a different kind of id");
                };
                (id, hit.rank, hit.score)
            })
            .collect(),
        derived
            .into_iter()
            .map(|hit| {
                let (_, id, _, rank, score) = hit.into_parts();
                (id, rank, score)
            })
            .collect(),
    )
}

/// `tail` pinned beside the statement documents published in the home
/// space when a records snapshot opens now.
fn pin(
    retriever: &TantivyLexicalRetriever,
    identity: LexicalGenerationIdentity,
    tail: StatementTail,
) -> PinnedStatementTail {
    let published = retriever
        .published_statements(SpaceAddress::new(NS, home()), identity, &mut || {})
        .unwrap();
    tail.with_published(published).unwrap()
}

/// The empty tail of a records snapshot opened now.
fn latest(
    retriever: &TantivyLexicalRetriever,
    identity: LexicalGenerationIdentity,
) -> PinnedStatementTail {
    pin(retriever, identity, StatementTail::default())
}

#[test]
fn a_tail_is_searched_when_the_generation_has_no_published_index() {
    let (_dir, indexes, retriever) = fresh_registry();
    let space = SpaceAddress::new(NS, home());
    let identity = indexes.dirs().generation(space).unwrap().unwrap();
    let path = indexes
        .dirs()
        .dir(space, LexicalScope::StatementText)
        .unwrap();
    assert!(!path.exists());

    let id = StatementId::from([1; 16]);
    let source = MemoryId::pack(0, 1, 0);
    let text = "canopies";
    let documents = vec![
        overlay_fact(1, source, text, StatementKind::Fact, 1),
        overlay_fact(2, source, text, StatementKind::Event, 1),
        overlay_fact(3, source, text, StatementKind::Fact, 2),
        overlay_derived(1, source, text, DERIVED_KINDS[0], 1),
        overlay_derived(2, source, text, DERIVED_KINDS[1], 1),
        overlay_derived(3, source, text, DERIVED_KINDS[0], 2),
    ];
    let tail = StatementTail::new(
        identity,
        documents.clone(),
        [source].into(),
        [id, StatementId::from([2; 16]), StatementId::from([3; 16])].into(),
    )
    .unwrap();
    let query = LexicalQuery {
        filters: LexicalFilters {
            statement_kind: Some(StatementKind::Fact),
            session_ids: vec![1],
            ..Default::default()
        },
        ..term_query("canopy")
    };
    let kinds = &DERIVED_KINDS[..1];
    let config = LexicalRetrieverConfig::default();
    let tail = pin(&retriever, identity, tail);
    let actual = search_overlay(&retriever, identity, &query, kinds, &tail, &config);
    assert!(!path.exists());
    for hits in [&actual.0, &actual.1] {
        assert!(matches!(hits.as_slice(), [(hit, 1, score)] if *hit == id && *score > 0.0));
    }

    let live = indexes.get(space).unwrap();
    publish_statements(&live, documents);
    let published = search_overlay(
        &retriever,
        identity,
        &query,
        kinds,
        &latest(&retriever, identity),
        &config,
    );
    assert_eq!(actual, published);
}

#[test]
fn a_tail_for_another_generation_is_refused() {
    let (_dir, live, retriever) = fresh();
    let space = SpaceAddress::new(NS, home());
    let identity = live.statements.identity();
    let other =
        LexicalGenerationIdentity::new(*identity.namespace(), *identity.space(), [9; 16]).unwrap();
    let source = MemoryId::pack(0, 1, 0);
    let tail_source = MemoryId::pack(0, 2, 0);
    let text = "canopy";
    publish_statements(
        &live,
        vec![
            overlay_fact(1, source, text, StatementKind::Fact, 1),
            overlay_derived(1, source, text, DERIVED_KINDS[0], 1),
        ],
    );
    let tail_id = StatementId::from([2; 16]);
    let query = term_query(text);
    let config = LexicalRetrieverConfig::default();
    let (facts, derived) = search_overlay(
        &retriever,
        identity,
        &query,
        &DERIVED_KINDS,
        &latest(&retriever, identity),
        &config,
    );
    for hits in [facts, derived] {
        assert!(matches!(hits.as_slice(), [(id, 1, _)] if *id == StatementId::from([1; 16])));
    }

    let current = retriever
        .published_statements(space, identity, &mut || {})
        .unwrap();
    let other_tail = || {
        StatementTail::new(
            other,
            vec![
                overlay_fact(2, tail_source, text, StatementKind::Fact, 1),
                overlay_derived(2, tail_source, text, DERIVED_KINDS[0], 1),
            ],
            [tail_source].into(),
            [tail_id].into(),
        )
        .unwrap()
    };
    assert!(matches!(
        other_tail().with_published(current),
        Err(crate::StatementTailError::OtherGeneration)
    ));
    let tail = pin(&retriever, other, other_tail());
    let is_mismatch = |error| {
        matches!(error, LexicalError::Internal(message)
            if message == "statement tail belongs to a different generation")
    };
    assert!(retriever
        .retrieve_facts(space, identity, &query, &tail, &config)
        .is_err_and(is_mismatch));
    assert!(retriever
        .retrieve_derived_statements(space, identity, &query, &DERIVED_KINDS, &tail, &config)
        .is_err_and(is_mismatch));

    let (facts, derived) =
        search_overlay(&retriever, other, &query, &DERIVED_KINDS, &tail, &config);
    for hits in [facts, derived] {
        assert!(matches!(hits.as_slice(), [(id, 1, _)] if *id == tail_id));
    }
}

#[test]
fn a_tail_document_is_found_before_it_is_published() {
    let (_dir, shard, retriever) = fresh();
    let id = StatementId::from([1; 16]);
    let source = MemoryId::pack(0, 1, 0);
    let text = "canopies";
    let tail = StatementTail::new(
        shard.statements.identity(),
        vec![
            overlay_fact(1, source, text, StatementKind::Fact, 1),
            overlay_derived(1, source, text, DERIVED_KINDS[0], 1),
        ],
        [source].into(),
        [id].into(),
    )
    .unwrap();
    let tail = pin(&retriever, shard.statements.identity(), tail);
    let (facts, derived) = search_overlay(
        &retriever,
        shard.statements.identity(),
        &term_query("canopy"),
        &DERIVED_KINDS,
        &tail,
        &LexicalRetrieverConfig::default(),
    );
    for hits in [facts, derived] {
        assert_eq!(
            hits.iter()
                .map(|&(id, rank, _)| (id, rank))
                .collect::<Vec<_>>(),
            [(id, 1)]
        );
    }
}

#[test]
fn a_shadowed_published_document_is_never_returned_beside_its_tail_rewrite() {
    let (_dir, shard, retriever) = fresh();
    let id = StatementId::from([1; 16]);
    let source = MemoryId::pack(0, 1, 0);
    publish_statements(
        &shard,
        vec![
            overlay_fact(1, source, "resilient cobalt", StatementKind::Fact, 1),
            overlay_derived(1, source, "resilient cobalt", DERIVED_KINDS[0], 1),
            overlay_derived(2, source, "resilient cobalt", DERIVED_KINDS[1], 1),
        ],
    );
    let tail = StatementTail::new(
        shard.statements.identity(),
        vec![
            overlay_fact(1, source, "resilient indigo", StatementKind::Fact, 1),
            overlay_derived(1, source, "resilient indigo", DERIVED_KINDS[0], 1),
        ],
        [source].into(),
        [id].into(),
    )
    .unwrap();
    let tail = pin(&retriever, shard.statements.identity(), tail);
    let config = LexicalRetrieverConfig::default();
    for term in ["resilient", "indigo"] {
        let (facts, derived) = search_overlay(
            &retriever,
            shard.statements.identity(),
            &term_query(term),
            &DERIVED_KINDS,
            &tail,
            &config,
        );
        for hits in [facts, derived] {
            assert_eq!(
                hits.iter()
                    .map(|&(id, rank, _)| (id, rank))
                    .collect::<Vec<_>>(),
                [(id, 1)]
            );
        }
    }
    let stale = search_overlay(
        &retriever,
        shard.statements.identity(),
        &term_query("cobalt"),
        &DERIVED_KINDS,
        &tail,
        &config,
    );
    assert_eq!(stale, (vec![], vec![]));
}

#[test]
fn an_empty_tail_ranks_equal_statement_scores_by_document_id() {
    let (_dir, shard, retriever) = fresh();
    let source = MemoryId::pack(0, 1, 0);
    let text = "orchard";
    publish_statements(
        &shard,
        vec![
            overlay_fact(2, source, text, StatementKind::Fact, 1),
            overlay_fact(1, source, text, StatementKind::Fact, 1),
            overlay_derived(2, source, text, DERIVED_KINDS[0], 1),
            overlay_derived(1, source, text, DERIVED_KINDS[0], 1),
        ],
    );
    let query = term_query(text);
    let config = LexicalRetrieverConfig {
        top_k: 1,
        ..Default::default()
    };
    let (facts, derived) = search_overlay(
        &retriever,
        shard.statements.identity(),
        &query,
        &DERIVED_KINDS,
        &latest(&retriever, shard.statements.identity()),
        &config,
    );
    assert_eq!(facts.len(), 1);
    assert_eq!((facts[0].0, facts[0].1), (StatementId::from([1; 16]), 1));
    assert!(facts[0].2 > 0.0);
    assert_eq!(derived.len(), 1);
    assert_eq!(
        (derived[0].0, derived[0].1),
        (StatementId::from([1; 16]), 1)
    );
}

#[test]
fn a_tail_replacement_must_shadow_its_published_subject() {
    let identity = LexicalGenerationIdentity::new([1; 16], [2; 16], [3; 16]).unwrap();
    let source = MemoryId::pack(0, 1, 0);
    for doc in [
        overlay_fact(1, source, "prairie", StatementKind::Fact, 0),
        overlay_derived(1, source, "prairie", DERIVED_KINDS[0], 0),
    ] {
        assert!(matches!(
            StatementTail::new(identity, vec![doc], Default::default(), Default::default()),
            Err(crate::StatementTailError::MissingShadow(0)),
        ));
    }
}

mod statement_overlay_properties {
    use proptest::prelude::*;

    use super::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn searching_with_a_tail_equals_searching_the_index_after_publication(
            alphabet in prop::collection::vec(b'a'..=b'z', 4..9),
            source_pending in any::<[bool; 3]>(),
            rows in prop::collection::vec(
                (any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>(),
                    0usize..3, 0u64..4, 0u64..4, (0usize..8, 0usize..8).prop_map(|(a, b)| [a, b]), (0usize..8, 0usize..8).prop_map(|(a, b)| [a, b]), 1usize..48, 1usize..8),
                3..16,
            ),
            query_words in (0usize..8, 0usize..8).prop_map(|(a, b)| [a, b]),
            sessions in prop::collection::vec(1u64..4, 0..3),
            kind_mask in 1u8..8,
            filter_facts in any::<bool>(),
            top_k in 1usize..9,
            minimum in prop::option::of(0.0f32..5.0),
        ) {
            let (_dir, live, retriever) = fresh();
            let mut published = Vec::new();
            let mut documents = Vec::new();
            let mut removed_sources = std::collections::HashSet::new();
            let mut shadowed_facts = std::collections::HashSet::new();
            let word = |seed: usize| {
                let a = alphabet[seed % alphabet.len()];
                let b = alphabet[(seed / alphabet.len()) % alphabet.len()];
                [a, b, a, a, b, b].into_iter().map(char::from).collect::<String>()
            };
            let text = |words: [usize; 2], len: usize| {
                let words = words.map(word);
                (0..len).map(|i| words[i % words.len()].as_str()).collect::<Vec<_>>().join(" ")
            };
            for (i, (fact, present, pending, removed, source, old_session, new_session,
                old_words, new_words, old_len, new_len)) in rows.into_iter().enumerate()
            {
                let ordinal = (i + 1) as u8;
                let source_id = MemoryId::pack(0, source as u64 + 1, 0);
                let pending = if fact { pending } else { source_pending[source] };
                let kind = DERIVED_KINDS[i % DERIVED_KINDS.len()];
                let fact_kind = if i % 2 == 0 { StatementKind::Fact } else { StatementKind::Event };
                let document = |text: &str, session| {
                    if fact {
                        overlay_fact(ordinal, source_id, text, fact_kind, session)
                    } else {
                        overlay_derived(ordinal, source_id, text, kind, session)
                    }
                };
                if present {
                    published.push(document(&text(old_words, old_len), old_session));
                }
                if pending {
                    if fact {
                        shadowed_facts.insert(StatementId::from([ordinal; 16]));
                    } else {
                        removed_sources.insert(source_id);
                    }
                    if !removed {
                        documents.push(document(&text(new_words, new_len), new_session));
                    }
                }
            }

            let schema = live.statements.index.schema();
            let fact_id = schema.get_field("statement_id").unwrap();
            let derived_source = schema.get_field("derived_source").unwrap();
            let prior_id = u8::MAX;
            published.push(overlay_fact(
                prior_id, MemoryId::pack(0, 1, 0), &text(query_words, 1), StatementKind::Fact, 1,
            ));
            published.reverse();
            let reference_limit = published.len() + documents.len();
            publish_statements(&live, published);
            commit_statements(&live, [Term::from_field_bytes(fact_id, &[prior_id; 16])], vec![]);
            let deletes: Vec<_> = shadowed_facts.iter()
                .map(|id| Term::from_field_bytes(fact_id, &id.to_bytes()))
                .chain(removed_sources.iter().map(|id| {
                    Term::from_field_bytes(derived_source, &id.to_be_bytes())
                }))
                .collect();
            let identity = live.statements.identity();
            let tail = StatementTail::new(identity, documents.clone(), removed_sources, shadowed_facts).unwrap();
            let pending = !tail.is_empty();
            let tail = pin(&retriever, identity, tail);
            let query = LexicalQuery {
                terms: query_words.map(word).into(),
                filters: LexicalFilters {
                    statement_kind: filter_facts.then_some(StatementKind::Fact),
                    session_ids: sessions,
                    ..Default::default()
                },
                ..Default::default()
            };
            let kinds: Vec<_> = DERIVED_KINDS.into_iter().enumerate()
                .filter_map(|(i, kind)| (kind_mask & (1 << i) != 0).then_some(kind)).collect();
            let config = LexicalRetrieverConfig { top_k, min_score: minimum, ..Default::default() };
            let (facts, derived) = search_overlay(&retriever, identity, &query, &kinds, &tail, &config);
            commit_statements(&live, deletes, documents);
            let reference_config = LexicalRetrieverConfig { top_k: reference_limit, ..config };
            let (expected_facts, expected_derived) = search_overlay(
                &retriever, identity, &query, &kinds, &latest(&retriever, identity), &reference_config,
            );
            for (actual, mut expected) in [(facts, expected_facts), (derived, expected_derived)] {
                if pending {
                    expected.sort_unstable_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                }
                expected.truncate(top_k);
                for (hit, rank) in expected.iter_mut().zip(1u32..) {
                    hit.1 = rank;
                }
                let keys = |hits: &StatementHits| hits.iter().map(|&(id, rank, _)| (id, rank)).collect::<Vec<_>>();
                prop_assert_eq!(keys(&actual), keys(&expected));
                let mut seen = std::collections::HashSet::new();
                for ((id, _, score), (_, _, expected)) in actual.into_iter().zip(expected) {
                    prop_assert!(seen.insert(id));
                    prop_assert!((score - expected).abs() <= expected.abs() * 1e-4,
                        "score {score} differs from published score {expected} for {id:?}");
                }
            }
        }
    }
}

#[test]
fn a_tied_shortlist_prefers_lower_ids_across_both_searchers() {
    let (_dir, shard, retriever) = fresh();
    let source = MemoryId::pack(0, 1, 0);
    let text = "lichen";
    let fact = |id| overlay_fact(id, source, text, StatementKind::Fact, 1);
    publish_statements(&shard, vec![fact(4), fact(2), fact(3)]);
    let tail = StatementTail::new(
        shard.statements.identity(),
        vec![fact(1)],
        Default::default(),
        [StatementId::from([1; 16])].into(),
    )
    .unwrap();
    let tail = pin(&retriever, shard.statements.identity(), tail);
    let config = LexicalRetrieverConfig {
        top_k: 2,
        ..Default::default()
    };
    let (facts, _) = search_overlay(
        &retriever,
        shard.statements.identity(),
        &term_query(text),
        &DERIVED_KINDS,
        &tail,
        &config,
    );
    assert_eq!(
        facts
            .iter()
            .map(|&(id, rank, _)| (id, rank))
            .collect::<Vec<_>>(),
        [
            (StatementId::from([1; 16]), 1),
            (StatementId::from([2; 16]), 2)
        ]
    );
    assert_eq!(facts[0].2, facts[1].2);
}

/// Incident notes in three kinds of derived documents: a derived search asked
/// for any set of kinds returns exactly the documents of those kinds that
/// hold the cue, in the order and with the scores the search over every kind
/// gives them. Its kind clause names at most one kind (the asked one, or the
/// one excluded), so the clause reads that kind's postings only as the text
/// clause advances, however many documents of the other kinds the index
/// holds.
#[test]
fn a_derived_search_returns_exactly_the_asked_kinds_and_its_filter_names_at_most_one_kind() {
    let (_dir, shard, retriever) = fresh();
    let source = MemoryId::pack(0, 1, 0);
    let documents = (1..=12u8)
        .map(|id| {
            let kind = DERIVED_KINDS[usize::from(id) % 3];
            let text = match id % 4 {
                0 => "the outage outage outage was paged".to_owned(),
                1 => "the outage outage was paged".to_owned(),
                2 => "the outage was paged".to_owned(),
                _ => "the rollback was paged".to_owned(),
            };
            overlay_derived(id, source, &text, kind, 0)
        })
        .collect();
    publish_statements(&shard, documents);
    let search = |kinds: &[super::LexicalDocumentKind]| {
        retriever
            .retrieve_derived_statements(
                SpaceAddress::new(NS, home()),
                shard.statements.identity(),
                &term_query("outage"),
                kinds,
                &latest(&retriever, shard.statements.identity()),
                &LexicalRetrieverConfig::default(),
            )
            .unwrap()
            .into_iter()
            .map(|hit| {
                let (_, id, kind, _, score) = hit.into_parts();
                (id, kind, score)
            })
            .collect::<Vec<_>>()
    };
    let every = search(&DERIVED_KINDS);
    assert_eq!(every.len(), 9, "{every:?}");
    let fields = super::DerivedSearchFields::resolve(&crate::statements_schema()).unwrap();
    for mask in 1..8usize {
        let asked: Vec<_> = DERIVED_KINDS
            .into_iter()
            .enumerate()
            .filter(|(at, _)| mask & (1 << at) != 0)
            .map(|(_, kind)| kind)
            .collect();
        let expected: Vec<_> = every
            .iter()
            .copied()
            .filter(|(_, kind, _)| asked.contains(kind))
            .collect();
        assert_eq!(search(&asked), expected, "{asked:?}");

        let clause = fields.kind_clause(&asked);
        let mut named = 0;
        if let Some((occur, query)) = &clause {
            query.query_terms(&mut |_, _| named += 1);
            let expected_occur = if asked.len() == 1 {
                tantivy::query::Occur::Must
            } else {
                tantivy::query::Occur::MustNot
            };
            assert_eq!(*occur, expected_occur, "{asked:?}");
        }
        assert_eq!(
            named,
            usize::from(asked.len() < DERIVED_KINDS.len()),
            "{asked:?}"
        );
    }
}

/// The derived document key `overlay_derived` writes for `id`.
fn derived_key(id: u8, source: MemoryId, kind: super::LexicalDocumentKind) -> [u8; 33] {
    let mut key = [id; 33];
    key[0] = kind as u8;
    key[1..17].copy_from_slice(&source.to_be_bytes());
    key
}

/// The empty tail of a records snapshot opened now, carrying the statement
/// documents published when it opened.
fn snapshot_tail(retriever: &TantivyLexicalRetriever, shard: &SpaceLexical) -> PinnedStatementTail {
    let mut opened = 0;
    let published = retriever
        .published_statements(
            SpaceAddress::new(NS, home()),
            shard.statements.identity(),
            &mut || opened += 1,
        )
        .unwrap();
    assert_eq!(opened, 1, "the snapshot opens exactly once");
    StatementTail::default().with_published(published).unwrap()
}

/// A recall's statement lanes rank exactly the statement documents its
/// snapshot holds. A publication after the snapshot opened — facts added that
/// lower a shared term's weight enough to push a snapshot fact out of the
/// candidates, or a fact of the snapshot removed — changes neither lane's ids,
/// ranks nor scores, though the same search over the latest publication does.
#[test]
fn a_publication_after_the_snapshot_opened_never_changes_its_statement_ranking() {
    let (_dir, shard, retriever) = fresh();
    let identity = shard.statements.identity();
    let source = MemoryId::pack(0, 1, 0);
    let kind = DERIVED_KINDS[0];
    publish_statements(
        &shard,
        vec![
            overlay_fact(1, source, "harbor ferry", StatementKind::Fact, 1),
            overlay_fact(2, source, "harbor", StatementKind::Fact, 1),
            overlay_fact(3, source, "ferry", StatementKind::Fact, 1),
            overlay_fact(4, source, "orchard", StatementKind::Fact, 1),
            overlay_derived(1, source, "harbor ferry", kind, 1),
            overlay_derived(2, source, "harbor", kind, 1),
            overlay_derived(3, source, "ferry", kind, 1),
            overlay_derived(4, source, "orchard", kind, 1),
        ],
    );
    let query = LexicalQuery {
        terms: vec!["harbor".into(), "ferry".into()],
        ..Default::default()
    };
    let config = LexicalRetrieverConfig {
        top_k: 2,
        ..Default::default()
    };
    let search = |tail: &PinnedStatementTail| {
        search_overlay(&retriever, identity, &query, &DERIVED_KINDS, tail, &config)
    };
    let at_latest = || search(&latest(&retriever, identity));
    let ids = |hits: &StatementHits| hits.iter().map(|hit| hit.0).collect::<Vec<_>>();

    let before_addition = snapshot_tail(&retriever, &shard);
    let expected = search(&before_addition);
    let both = [StatementId::from([1; 16]), StatementId::from([2; 16])];
    assert_eq!(
        (ids(&expected.0), ids(&expected.1)),
        (both.to_vec(), both.to_vec())
    );

    let later = MemoryId::pack(0, 2, 0);
    publish_statements(
        &shard,
        (5..9)
            .flat_map(|id| {
                [
                    overlay_fact(id, later, "harbor", StatementKind::Fact, 1),
                    overlay_derived(id, later, "harbor", kind, 1),
                ]
            })
            .collect(),
    );
    let pushed_out = [StatementId::from([1; 16]), StatementId::from([3; 16])];
    let added = at_latest();
    assert_eq!(
        (ids(&added.0), ids(&added.1)),
        (pushed_out.to_vec(), pushed_out.to_vec())
    );
    assert_eq!(search(&before_addition), expected);

    let before_removal = snapshot_tail(&retriever, &shard);
    let expected = search(&before_removal);
    assert_eq!(expected, added);
    let schema = shard.statements.index.schema();
    commit_statements(
        &shard,
        [
            Term::from_field_bytes(schema.get_field("statement_id").unwrap(), &[3; 16]),
            Term::from_field_bytes(
                schema.get_field("derived_document_id").unwrap(),
                &derived_key(3, source, kind),
            ),
        ],
        Vec::new(),
    );
    let removed = at_latest();
    assert!(!ids(&removed.0).contains(&StatementId::from([3; 16])));
    assert!(!ids(&removed.1).contains(&StatementId::from([3; 16])));
    assert_eq!(search(&before_removal), expected);
}

/// A statement publication is acknowledged only after a records snapshot
/// opening against its index has opened, and a commit that lands while the
/// snapshot opens is not among the documents pinned beside it.
#[test]
fn a_publication_waits_for_an_opening_snapshot_and_is_not_pinned_beside_it() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let (_dir, shard, retriever) = fresh();
    let identity = shard.statements.identity();
    let source = MemoryId::pack(0, 1, 0);
    publish_statements(
        &shard,
        vec![overlay_fact(1, source, "harbor", StatementKind::Fact, 1)],
    );
    let opened = AtomicBool::new(false);
    let published = std::thread::scope(|scope| {
        let mut acknowledgement = None;
        let published = retriever
            .published_statements(SpaceAddress::new(NS, home()), identity, &mut || {
                publish_statements(
                    &shard,
                    vec![overlay_fact(2, source, "harbor", StatementKind::Fact, 1)],
                );
                acknowledgement = Some(scope.spawn(|| {
                    shard.statements.await_held_publications();
                    opened.load(Ordering::SeqCst)
                }));
                // The publication is blocked on the gate this open holds.
                while shard.statements.awaiting_publications() == 0 {
                    std::thread::yield_now();
                }
                opened.store(true, Ordering::SeqCst);
            })
            .unwrap();
        assert!(
            acknowledgement.unwrap().join().unwrap(),
            "the publication was acknowledged before the snapshot opened"
        );
        published
    });
    let tail = StatementTail::default().with_published(published).unwrap();
    let config = LexicalRetrieverConfig::default();
    let (pinned, _) = search_overlay(
        &retriever,
        identity,
        &term_query("harbor"),
        &DERIVED_KINDS,
        &tail,
        &config,
    );
    assert_eq!(
        pinned.iter().map(|hit| hit.0).collect::<Vec<_>>(),
        [StatementId::from([1; 16])]
    );
    let (current, _) = search_overlay(
        &retriever,
        identity,
        &term_query("harbor"),
        &DERIVED_KINDS,
        &latest(&retriever, identity),
        &config,
    );
    assert_eq!(current.len(), 2);
}

/// A statement's score counts each query term it holds once: repeating a
/// term in a fact or a derived document never raises its score above a
/// document holding the term once, and equal scores rank by id.
#[test]
fn a_term_repeated_in_a_statement_does_not_raise_its_score() {
    let (_dir, shard, retriever) = fresh();
    let source = MemoryId::pack(0, 1, 0);
    let kind = DERIVED_KINDS[0];
    publish_statements(
        &shard,
        vec![
            overlay_fact(
                2,
                source,
                "harbor harbor harbor harbor",
                StatementKind::Fact,
                1,
            ),
            overlay_fact(1, source, "harbor", StatementKind::Fact, 1),
            overlay_fact(3, source, "orchard", StatementKind::Fact, 1),
            overlay_derived(2, source, "harbor harbor harbor harbor", kind, 1),
            overlay_derived(1, source, "harbor", kind, 1),
            overlay_derived(3, source, "orchard", kind, 1),
        ],
    );
    let (facts, derived) = search_overlay(
        &retriever,
        shard.statements.identity(),
        &term_query("harbor"),
        &DERIVED_KINDS,
        &latest(&retriever, shard.statements.identity()),
        &LexicalRetrieverConfig::default(),
    );
    for hits in [facts, derived] {
        assert_eq!(
            hits.iter()
                .map(|&(id, rank, _)| (id, rank))
                .collect::<Vec<_>>(),
            [
                (StatementId::from([1; 16]), 1),
                (StatementId::from([2; 16]), 2)
            ]
        );
        assert!(hits[0].2 > 0.0);
        assert_eq!(hits[0].2.to_bits(), hits[1].2.to_bits());
    }
}
