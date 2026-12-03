//! Unit tests for tantivy recovery.

use brain_metadata::DeclScope;
use std::fs;

use brain_core::{EntityId, EntityTypeId, MemoryId, Polarity, TrustTier, WriterChannel};
use brain_core::{
    EvidenceRef, Statement, StatementKind, StatementObject, StatementValue, SubjectRef,
};
use brain_core::{ExtractorId, PredicateId, StatementId};
use brain_index::IndexStatus;
use brain_metadata::entity::ops::{entity_put, MentionWrite};
use brain_metadata::entity::types::entity_type_intern;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::statement_create;
use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use brain_metadata::{InMemorySpaceKeys, MetadataDb};
use std::sync::Arc;
use tempfile::TempDir;

use super::{reason_text, recover_tantivy_on_open};

/// Open a fresh shard dir plus one namespace's metadata store with fixture
/// key sources, and the lexical path resolver over the same root.
///
/// An entity's name lives on a mention sealed under the writing subject's data
/// key, so a store with no key source writes no entity at all — and this test
/// rebuilds the statement index from a row that names one.
fn fresh() -> (
    TempDir,
    MetadataDb,
    brain_ops::index::text_indexer::ShardLexicalDirs,
) {
    let dir = TempDir::new().expect("tempdir");
    let metadata = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open metadata")
        .with_entity_keys(Arc::new(fixture_entity_keys()))
        .with_space_keys(Arc::new(InMemorySpaceKeys::new()));
    let catalog =
        brain_storage::NamespaceCatalog::reconcile(dir.path(), &[(NS.raw(), "brain".into())])
            .unwrap();
    let dirs = brain_ops::index::text_indexer::ShardLexicalDirs::from_catalog(catalog);
    (dir, metadata, dirs)
}

/// The namespace these tests recover.
const NS: brain_core::NamespaceId = brain_core::NamespaceId::SYSTEM;

#[test]
/// An empty lexical directory means the namespace's rows have not been
/// indexed, and recovery is what settles it — for a namespace holding no rows
/// that costs an empty, stamped index.
fn recover_makes_a_fresh_namespace_ready() {
    let (_dir, metadata, dirs) = fresh();
    let startup = brain_index::NamespaceLexical::open(&dirs, NS).expect("first open");
    assert!(matches!(
        startup.memory_status,
        IndexStatus::NeedsRebuild {
            reason: brain_index::TantivyRebuildReason::FreshDirectory
        }
    ));
    assert!(matches!(
        startup.statements_status,
        IndexStatus::NeedsRebuild {
            reason: brain_index::TantivyRebuildReason::FreshDirectory
        }
    ));
    drop(startup);

    let indexes = brain_ops::index::text_indexer::lexical_indexes(dirs.clone());
    let summary = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &metadata)]).expect("recovery");
    assert_eq!(summary.namespaces, 1);
    assert_eq!(summary.ready, 0);
    assert_eq!(summary.initialised, 2);
    assert!(summary.rebuilt.is_empty());

    let after = brain_index::NamespaceLexical::open(&dirs, NS).expect("after recovery");
    assert!(matches!(after.memory_status, IndexStatus::Ready));
    assert!(matches!(after.statements_status, IndexStatus::Ready));
    drop(after);

    let summary = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &metadata)]).expect("reopen");
    assert_eq!(summary.namespaces, 1);
    assert_eq!(summary.ready, 2);
    assert_eq!(summary.initialised, 0);
    assert!(summary.rebuilt.is_empty());

    for scope in [
        brain_index::LexicalScope::MemoryText,
        brain_index::LexicalScope::StatementText,
    ] {
        let index_dir =
            brain_index::LexicalDirs::dir(&dirs, NS, scope).expect("a lexical directory");
        let name = index_dir.file_name().expect("index directory name");
        assert!(!index_dir
            .with_file_name(format!("{}.rebuild", name.to_string_lossy()))
            .exists());
        assert!(!index_dir
            .with_file_name(format!("{}.old", name.to_string_lossy()))
            .exists());
    }
}

#[test]
fn recover_with_corrupt_memory_index_rebuilds() {
    let (_dir, metadata, dirs) = fresh();
    let startup = brain_index::NamespaceLexical::open(&dirs, NS).expect("first open");
    drop(startup);

    // Corrupt memory_text/meta.json.
    let meta = brain_index::LexicalDirs::dir(&dirs, NS, brain_index::LexicalScope::MemoryText)
        .expect("a lexical directory")
        .join("meta.json");
    fs::write(&meta, b"not-json").expect("corrupt meta");

    let startup = brain_index::NamespaceLexical::open(&dirs, NS).expect("re-open");
    assert!(matches!(
        startup.memory_status,
        IndexStatus::NeedsRebuild { .. }
    ));
    assert!(
        matches!(
            startup.statements_status,
            IndexStatus::NeedsRebuild {
                reason: brain_index::TantivyRebuildReason::FreshDirectory
            }
        ),
        "statement index was never committed to"
    );
    drop(startup);

    let indexes = brain_ops::index::text_indexer::lexical_indexes(dirs.clone());
    let summary = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &metadata)]).expect("recovery");
    assert_eq!(summary.ready, 0);
    assert_eq!(summary.initialised, 1);
    let [rebuilt] = summary.rebuilt.as_slice() else {
        panic!("expected one rebuilt index");
    };
    assert_eq!(rebuilt.report.scope, brain_index::LexicalScope::MemoryText);
    let brain_index::TantivyRebuildReason::OpenFailed(error) = &rebuilt.reason else {
        panic!("expected OpenFailed, got {:?}", rebuilt.reason);
    };
    assert_eq!(
        reason_text(&rebuilt.reason).as_ref(),
        format!("index could not be opened: {error}")
    );

    // Re-open again — both scopes Ready.
    let after = brain_index::NamespaceLexical::open(&dirs, NS).expect("after open");
    assert!(matches!(after.memory_status, IndexStatus::Ready));
    assert!(matches!(after.statements_status, IndexStatus::Ready));
}

#[test]
fn recover_with_indexed_form_mismatch_rebuilds() {
    let (_dir, metadata, dirs) = fresh();
    let startup = brain_index::NamespaceLexical::open(&dirs, NS).expect("first open");
    drop(startup);

    // A foreign indexed form requires recovery to rebuild the namespace's index.
    let meta_path = brain_index::LexicalDirs::dir(&dirs, NS, brain_index::LexicalScope::MemoryText)
        .expect("a lexical directory")
        .join("meta.json");
    let raw = fs::read_to_string(&meta_path).expect("read meta");
    let mut json: serde_json::Value = serde_json::from_str(&raw).expect("parse");
    json["payload"] = serde_json::Value::String(
        serde_json::to_string(&brain_index::BrainSchemaPayload {
            indexed_form: "different-indexed-form".to_string(),
            lexical_language: brain_index::active_lexical_language().to_string(),
        })
        .expect("ser"),
    );
    fs::write(&meta_path, serde_json::to_vec_pretty(&json).expect("ser")).expect("write");

    let startup = brain_index::NamespaceLexical::open(&dirs, NS).expect("re-open");
    assert!(matches!(
        startup.memory_status,
        IndexStatus::NeedsRebuild {
            reason: brain_index::TantivyRebuildReason::IndexedFormMismatch { .. }
        }
    ));

    assert!(
        matches!(
            startup.statements_status,
            IndexStatus::NeedsRebuild {
                reason: brain_index::TantivyRebuildReason::FreshDirectory
            }
        ),
        "statement index was never committed to"
    );
    drop(startup);
    let indexes = brain_ops::index::text_indexer::lexical_indexes(dirs.clone());
    let summary = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &metadata)]).expect("recovery");
    assert_eq!(summary.ready, 0);
    assert_eq!(summary.initialised, 1);
    let [rebuilt] = summary.rebuilt.as_slice() else {
        panic!("expected one rebuilt index");
    };
    assert_eq!(rebuilt.report.scope, brain_index::LexicalScope::MemoryText);
    assert!(matches!(
        rebuilt.reason,
        brain_index::TantivyRebuildReason::IndexedFormMismatch { .. }
    ));
    assert_eq!(reason_text(&rebuilt.reason), "indexed form changed");

    let after = brain_index::NamespaceLexical::open(&dirs, NS).expect("after open");
    assert!(matches!(after.memory_status, IndexStatus::Ready));
}

#[test]
fn recover_rebuilds_statements_with_join() {
    let (_dir, metadata, dirs) = fresh();

    // Set up entity + predicate + statement.
    let type_id: EntityTypeId = {
        let wtxn = metadata.write_txn().expect("wtxn");
        let id = entity_type_intern(
            &wtxn,
            brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
            "brain:Person",
            Vec::new(),
            0,
        )
        .expect("type intern");
        wtxn.commit().expect("commit");
        id
    };

    let alice = EntityId::new();
    {
        let wtxn = metadata.write_txn().expect("wtxn");
        entity_put(
            &wtxn,
            metadata.entity_keys().expect("fixture key source"),
            __ts(),
            alice,
            type_id,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                brain_core::SessionId::DEFAULT,
                MemoryId::from_raw(1),
                0,
                "Alice",
            ),
        )
        .expect("entity_put");
        wtxn.commit().expect("commit");
    }
    let pred: PredicateId = {
        let wtxn = metadata.write_txn().expect("wtxn");
        let id = predicate_intern_or_get(&wtxn, DeclScope::base("brain"), "knows", 0, 0)
            .expect("predicate");
        wtxn.commit().expect("commit");
        id
    };
    let _stmt: StatementId = {
        let stmt = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(alice),
            pred,
            StatementObject::Value(StatementValue::Text("Bob".into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.7,
            EvidenceRef::default(),
            ExtractorId::from(0),
            0,
            1,
        );
        let wtxn = metadata.write_txn().expect("wtxn");
        let id = statement_create(&wtxn, __ts(), brain_core::SessionId::DEFAULT, &stmt, 0)
            .expect("create");
        wtxn.commit().expect("commit");
        id
    };

    let indexes = brain_ops::index::text_indexer::lexical_indexes(dirs.clone());
    let summary = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &metadata)]).expect("recovery");
    assert_eq!(summary.namespaces, 1);
    assert_eq!(summary.ready, 0);
    assert_eq!(summary.initialised, 1);
    let [rebuilt] = summary.rebuilt.as_slice() else {
        panic!("expected one rebuilt index");
    };
    assert_eq!(rebuilt.namespace, NS);
    assert_eq!(
        rebuilt.report.scope,
        brain_index::LexicalScope::StatementText
    );
    assert_eq!(rebuilt.report.rows_processed, 1);
    assert!(matches!(
        rebuilt.reason,
        brain_index::TantivyRebuildReason::FreshDirectory
    ));
    assert_eq!(reason_text(&rebuilt.reason), "index directory was missing");

    // Verify the rebuilt statements index has the row via the
    // public LexicalRetriever surface.
    use brain_index::{
        LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
        TantivyLexicalRetriever,
    };
    let retriever = TantivyLexicalRetriever::new(indexes);
    let result = retriever
        .retrieve(
            NS,
            &LexicalQuery {
                terms: vec!["bob".into()],
                ..Default::default()
            },
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )
        .expect("retrieve");
    assert_eq!(
        result.len(),
        1,
        "post-recovery statements must contain the row"
    );
}

fn __ts() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
}
