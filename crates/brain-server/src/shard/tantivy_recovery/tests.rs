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

use super::{reason_text, recover_tantivy_on_open, RecoveryError};

/// Open a fresh shard dir plus one namespace's metadata store with fixture
/// key sources and the home space registered, and the lexical path resolver
/// over the same root.
///
/// An entity's name lives on a mention sealed under the writing subject's data
/// key, so a store with no key source writes no entity at all — and this test
/// rebuilds the statement index from a row that names one.
fn fresh() -> (
    TempDir,
    MetadataDb,
    brain_ops::index::text_indexer::ShardLexicalDirs,
) {
    let shard = Shard::open();
    (shard.dir, shard.metadata, shard.dirs)
}

/// A shard root holding one namespace whose control store sits in the
/// namespace's own directory, with the home space registered.
struct Shard {
    dir: TempDir,
    metadata: MetadataDb,
    dirs: brain_ops::index::text_indexer::ShardLexicalDirs,
    namespace: brain_storage::NamespacePaths,
}

impl Shard {
    fn open() -> Self {
        let dir = TempDir::new().expect("tempdir");
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(dir.path(), &[(NS.raw(), "brain".into())])
                .unwrap();
        let namespace = catalog.lookup(NS).expect("namespace address");
        fs::create_dir_all(namespace.root()).expect("namespace dir");
        let metadata = MetadataDb::open(namespace.metadata_db())
            .expect("open metadata")
            .with_entity_keys(Arc::new(fixture_entity_keys()))
            .with_space_keys(Arc::new(InMemorySpaceKeys::new()));
        {
            let wtxn = metadata.write_txn().expect("wtxn");
            brain_metadata::space_create(
                &wtxn,
                metadata.space_keys(),
                NS.raw(),
                HOME,
                "home".into(),
                0,
                None,
            )
            .expect("register the home space");
            wtxn.commit().expect("commit");
        }
        let dirs = brain_ops::index::text_indexer::ShardLexicalDirs::from_catalog(catalog);
        Self {
            dir,
            metadata,
            dirs,
            namespace,
        }
    }

    fn recover(&self) -> super::RecoverySummary {
        let indexes = brain_ops::index::text_indexer::lexical_indexes(self.dirs.clone());
        recover_tantivy_on_open(&indexes, &self.dirs, &[(NS, &self.metadata)]).expect("recovery")
    }

    fn space_root(&self, space: [u8; 16]) -> std::path::PathBuf {
        self.namespace
            .space(brain_core::SpaceId::from(space))
            .root()
            .to_path_buf()
    }

    /// A space directory holding both lexical indexes with content, as a
    /// space's live indexes would.
    fn plant_derived(&self, space: [u8; 16]) -> std::path::PathBuf {
        let paths = self.namespace.space(brain_core::SpaceId::from(space));
        for index in [paths.memory_text_tantivy(), paths.statements_tantivy()] {
            fs::create_dir_all(&index).expect("index dir");
            fs::write(index.join("meta.json"), b"{}").expect("index file");
        }
        paths.derived()
    }

    /// Records a placement for `space`: pending (Reserved) or Active.
    fn place(&self, space: [u8; 16], active: bool) {
        let placements = brain_metadata::SpacePlacements::new(
            self.metadata.db(),
            self.namespace.uuid(),
            std::num::NonZeroU64::new(8).unwrap(),
        )
        .expect("placements");
        placements.initialize().expect("placement tables");
        let identity = brain_storage::SpaceIdentity::new(
            self.namespace.uuid(),
            brain_core::SpaceId::from(space),
            uuid::Uuid::from_bytes([7; 16]),
        )
        .expect("identity");
        let intent = brain_metadata::CreatePlacement::new(identity, space, [3; 32], 1);
        placements.reserve(intent).expect("reserve");
        if active {
            let evidence = brain_metadata::RecordsEvidence::new([9; 16], 1, 42).expect("evidence");
            placements
                .attest_initializing(intent, evidence)
                .expect("initializing");
            let prepared = placements.prepare(intent, evidence).expect("prepare");
            placements.activate(prepared).expect("activate");
        }
    }
}

/// The namespace these tests recover.
const NS: brain_core::NamespaceId = brain_core::NamespaceId::SYSTEM;

/// The registered space the fixtures write into.
const HOME: [u8; 16] = [0xA1; 16];

fn home() -> brain_index::SpaceAddress {
    brain_index::SpaceAddress::new(NS, brain_core::SpaceId::from(HOME))
}

/// Indexes recovery settles in the namespace's knowledge space, which holds
/// no rows in these fixtures and so is initialised empty on a fresh shard.
const KNOWLEDGE_INDEXES: usize = 2;

#[test]
/// An empty lexical directory means the space's rows have not been indexed,
/// and recovery is what settles it — for a space holding no rows that costs an
/// empty, stamped index.
fn recover_makes_a_fresh_space_ready() {
    let (_dir, metadata, dirs) = fresh();
    let startup = brain_index::SpaceLexical::open(&dirs, home()).expect("first open");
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
    assert_eq!(summary.spaces, 2, "the home space and the knowledge space");
    assert_eq!(summary.ready, 0);
    assert_eq!(summary.initialised, 2 + KNOWLEDGE_INDEXES);
    assert!(summary.rebuilt.is_empty());
    assert!(
        !indexes.is_resident(home()),
        "recovery leaves a space's indexes to be opened on first use",
    );

    let after = brain_index::SpaceLexical::open(&dirs, home()).expect("after recovery");
    assert!(matches!(after.memory_status, IndexStatus::Ready));
    assert!(matches!(after.statements_status, IndexStatus::Ready));
    drop(after);

    let summary = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &metadata)]).expect("reopen");
    assert_eq!(summary.namespaces, 1);
    assert_eq!(summary.ready, 2 + KNOWLEDGE_INDEXES);
    assert_eq!(summary.initialised, 0);
    assert!(summary.rebuilt.is_empty());

    for scope in [
        brain_index::LexicalScope::MemoryText,
        brain_index::LexicalScope::StatementText,
    ] {
        let index_dir =
            brain_index::LexicalDirs::dir(&dirs, home(), scope).expect("a lexical directory");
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
    let startup = brain_index::SpaceLexical::open(&dirs, home()).expect("first open");
    drop(startup);

    // Corrupt memory_text/meta.json.
    let meta = brain_index::LexicalDirs::dir(&dirs, home(), brain_index::LexicalScope::MemoryText)
        .expect("a lexical directory")
        .join("meta.json");
    fs::write(&meta, b"not-json").expect("corrupt meta");

    let startup = brain_index::SpaceLexical::open(&dirs, home()).expect("re-open");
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
    assert_eq!(summary.initialised, 1 + KNOWLEDGE_INDEXES);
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
    let after = brain_index::SpaceLexical::open(&dirs, home()).expect("after open");
    assert!(matches!(after.memory_status, IndexStatus::Ready));
    assert!(matches!(after.statements_status, IndexStatus::Ready));
}

#[test]
fn recover_with_indexed_form_mismatch_rebuilds() {
    let (_dir, metadata, dirs) = fresh();
    let startup = brain_index::SpaceLexical::open(&dirs, home()).expect("first open");
    drop(startup);

    // A foreign indexed form requires recovery to rebuild the space's index.
    let meta_path =
        brain_index::LexicalDirs::dir(&dirs, home(), brain_index::LexicalScope::MemoryText)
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

    let startup = brain_index::SpaceLexical::open(&dirs, home()).expect("re-open");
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
    assert_eq!(summary.initialised, 1 + KNOWLEDGE_INDEXES);
    let [rebuilt] = summary.rebuilt.as_slice() else {
        panic!("expected one rebuilt index");
    };
    assert_eq!(rebuilt.report.scope, brain_index::LexicalScope::MemoryText);
    assert!(matches!(
        rebuilt.reason,
        brain_index::TantivyRebuildReason::IndexedFormMismatch { .. }
    ));
    assert_eq!(reason_text(&rebuilt.reason), "indexed form changed");

    let after = brain_index::SpaceLexical::open(&dirs, home()).expect("after open");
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
        let wtxn = metadata.statement_write_txn().expect("wtxn");
        let id = statement_create(&wtxn, __ts(), brain_core::SessionId::DEFAULT, &stmt, 0)
            .expect("create");
        wtxn.commit().expect("commit");
        id
    };

    let indexes = brain_ops::index::text_indexer::lexical_indexes(dirs.clone());
    let summary = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &metadata)]).expect("recovery");
    assert_eq!(summary.namespaces, 1);
    assert_eq!(summary.ready, 0);
    assert_eq!(summary.initialised, 1 + KNOWLEDGE_INDEXES);
    let [rebuilt] = summary.rebuilt.as_slice() else {
        panic!("expected one rebuilt index");
    };
    assert_eq!(rebuilt.space, home());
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
            &[home().space()],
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
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), HOME)
}

/// A space with no placement whose directory holds only derived indexes.
const ORPHAN: [u8; 16] = [0xB2; 16];

/// A space whose creation is still pending.
const PENDING: [u8; 16] = [0xC3; 16];

/// A space with an Active placement, outside the namespace registry.
const LIVE: [u8; 16] = [0xD4; 16];

#[test]
/// A crash in the middle of a space delete leaves the space's derived indexes
/// behind; boot removes them and the space directory they leave empty.
fn sweep_removes_an_orphaned_derived_dir_and_its_empty_space_dir() {
    let shard = Shard::open();
    shard.plant_derived(ORPHAN);

    let summary = shard.recover();

    assert!(!shard.space_root(ORPHAN).exists());
    assert_eq!(summary.sweep.orphans_removed(), 1);
    assert_eq!(summary.sweep.spaces_checked(), 1);
}

#[test]
fn sweep_leaves_an_active_space_index_untouched() {
    let shard = Shard::open();
    let derived = shard.plant_derived(LIVE);
    shard.place(LIVE, true);

    let summary = shard.recover();

    assert_eq!(summary.sweep.orphans_removed(), 0);
    for index in ["memory_text.tantivy", "statements.tantivy"] {
        assert_eq!(
            fs::read(derived.join(index).join("meta.json")).expect("index kept"),
            b"{}"
        );
    }
}

#[test]
/// A pending placement's creation may resume, so none of its directories is an
/// orphan's.
fn sweep_keeps_a_pending_placement_space() {
    let shard = Shard::open();
    let derived = shard.plant_derived(PENDING);
    let staging = shard.space_root(PENDING).join(".staging").join("gen");
    fs::create_dir_all(&staging).expect("staging dir");
    shard.place(PENDING, false);

    let summary = shard.recover();

    assert_eq!(summary.sweep.orphans_removed(), 0);
    assert!(derived
        .join("memory_text.tantivy")
        .join("meta.json")
        .is_file());
    assert!(derived
        .join("statements.tantivy")
        .join("meta.json")
        .is_file());
    assert!(staging.is_dir());
}

#[test]
/// Generations are authoritative: an orphan loses only its derived content.
fn sweep_removes_only_derived_content_beside_generations() {
    let shard = Shard::open();
    let derived = shard.plant_derived(ORPHAN);
    let generation = shard.space_root(ORPHAN).join("generations").join("gen");
    fs::create_dir_all(&generation).expect("generation dir");
    fs::write(generation.join("records.redb"), b"rows").expect("records");

    let summary = shard.recover();

    assert_eq!(summary.sweep.orphans_removed(), 1);
    assert!(!derived.exists());
    assert_eq!(
        fs::read(generation.join("records.redb")).expect("records kept"),
        b"rows"
    );
}

#[test]
/// A second sweep finds nothing to do and leaves the same tree, and a sweep
/// interrupted after its rename is finished by the next one.
fn sweep_is_idempotent_and_finishes_an_interrupted_removal() {
    let shard = Shard::open();
    shard.plant_derived(ORPHAN);
    let generation = shard.space_root(ORPHAN).join("generations").join("gen");
    fs::create_dir_all(&generation).expect("generation dir");
    let interrupted = [0xE5; 16];
    let tombstone = shard
        .space_root(interrupted)
        .join(crate::shard::derived_sweep::DERIVED_TOMBSTONE);
    fs::create_dir_all(tombstone.join("memory_text.tantivy")).expect("tombstone");

    let first = shard.recover();
    assert_eq!(first.sweep.orphans_removed(), 2);
    assert!(!shard.space_root(interrupted).exists());
    let spaces_root = shard.namespace.spaces_root();
    let after_first = tree(&spaces_root);

    let second = shard.recover();
    assert_eq!(second.sweep.orphans_removed(), 0);
    assert_eq!(
        second.sweep.spaces_checked(),
        3,
        "the orphan's generations, the home space and the knowledge space",
    );
    assert_eq!(tree(&spaces_root), after_first);
    assert!(generation.is_dir());
}

#[test]
/// Placements are judged only against the namespace's own control store.
fn sweep_refuses_a_store_outside_its_namespace_directory() {
    let (dir, _, dirs) = fresh();
    let stray = MetadataDb::open(dir.path().join("metadata.redb")).expect("open stray store");
    let indexes = brain_ops::index::text_indexer::lexical_indexes(dirs.clone());

    let refused = recover_tantivy_on_open(&indexes, &dirs, &[(NS, &stray)]);

    assert!(matches!(refused, Err(RecoveryError::Sweep(_))));
}

/// Every path under `root`, sorted.
fn tree(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut paths = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                pending.push(path.clone());
            }
            paths.push(path);
        }
    }
    paths.sort();
    paths
}
