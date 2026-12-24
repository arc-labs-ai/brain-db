//! Unit tests for the tantivy rebuild worker.

use brain_metadata::DeclScope;
use std::fs;
use std::path::Path;

use brain_core::{
    Entity, EntityId, EntityTypeId, ExtractorId, MemoryId, MemoryKind, PredicateId, SessionId,
    SpaceId, StatementId,
};
use brain_core::{
    EvidenceRef, Statement, StatementKind, StatementObject, StatementValue, SubjectRef,
};
use brain_index::{build_analyzer, IndexStatus, LexicalScope, BRAIN_TOKENIZER_NAME};
use brain_metadata::entity::types::entity_type_intern;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::statement_tombstone;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_protocol::envelope::response::EncodeStageArtifact;
use tantivy::collector::TopDocs;
use tantivy::query::QueryParser;
use tantivy::{Directory, Index};
use tempfile::TempDir;

use super::{RebuildError, RebuildReport, RebuildSnapshot};
use brain_metadata::GenerationReadKeys;
use std::sync::Arc;

mod writer_wait;

const PERSON_TYPE: &str = "fixture:Person";

/// The namespace these fixtures write into. A memory id packs its namespace,
/// so the fixture ids and this constant must agree or the indexer routes the
/// op to a different namespace's index than the test reads.
const NS: brain_core::NamespaceId = brain_core::NamespaceId::SYSTEM;

/// The space every fixture row is written to, unless a test names another.
const SPACE: [u8; 16] = [0xA1; 16];

/// A second space of the same namespace.
const OTHER_SPACE: [u8; 16] = [0xB2; 16];

fn home() -> brain_index::SpaceAddress {
    brain_index::SpaceAddress::new(NS, SpaceId::from(SPACE))
}

fn other() -> brain_index::SpaceAddress {
    brain_index::SpaceAddress::new(NS, SpaceId::from(OTHER_SPACE))
}

struct RebuildFixture {
    dirs: Arc<crate::index::text_indexer::ShardLexicalDirs>,
    keys: [Arc<GenerationReadKeys>; 2],
}

impl std::ops::Deref for RebuildFixture {
    type Target = crate::index::text_indexer::ShardLexicalDirs;

    fn deref(&self) -> &Self::Target {
        &self.dirs
    }
}

fn lexical_dirs(dir: &TempDir) -> RebuildFixture {
    let catalog =
        brain_storage::NamespaceCatalog::reconcile(dir.path(), &[(NS.raw(), "brain".into())])
            .expect("reconcile fresh shard catalog");
    let keys = [home(), other()]
        .map(|address| crate::test_support::lexical_generation_for_tests(&catalog, address));
    let dirs = crate::test_support::lexical_dirs_for_tests(
        catalog,
        keys.iter().map(|keys| (NS, keys.clone())),
    );
    RebuildFixture { dirs, keys }
}

impl RebuildFixture {
    fn keys(&self, space: SpaceId) -> &Arc<GenerationReadKeys> {
        self.keys
            .iter()
            .find(|keys| keys.identity().space() == space)
            .expect("fixture scope")
    }

    fn snapshot<T>(
        &self,
        address: brain_index::SpaceAddress,
        metadata: &MetadataDb,
        run: impl FnOnce(&RebuildSnapshot<'_>) -> Result<T, RebuildError>,
    ) -> Result<T, RebuildError> {
        let keys = self.keys(address.space());
        let identity = keys.identity();
        let txn = metadata.write_txn().unwrap();
        let stamp = [
            identity.namespace().as_bytes().as_slice(),
            identity.space().0.as_bytes().as_slice(),
            identity.generation().as_bytes().as_slice(),
            keys.binding().as_bytes().as_slice(),
        ]
        .concat();
        txn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", stamp.as_slice())
            .unwrap();
        {
            use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
            use redb::ReadableTable;

            let mut spaces = txn.open_table(SPACES_TABLE).unwrap();
            let key = space_key(address.namespace().raw(), *address.space().0.as_bytes());
            if spaces.get(key).unwrap().is_none() {
                spaces
                    .insert(key, SpaceMetadata::new(1, "org:fixture".into(), None))
                    .unwrap();
            }
        }
        txn.commit().unwrap();
        let txn = metadata.read_txn().unwrap();
        let snapshot = RebuildSnapshot::new(
            identity,
            brain_metadata::RowScope::new(address.namespace(), address.space()),
            &txn,
            keys,
        )?;
        run(&snapshot)
    }
}

fn rebuild_memory_text(
    dirs: &RebuildFixture,
    address: brain_index::SpaceAddress,
    metadata: &MetadataDb,
) -> Result<RebuildReport, RebuildError> {
    let writers = brain_index::WriterPermits::new(
        1,
        std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
    );
    dirs.snapshot(address, metadata, |snapshot| {
        super::rebuild_memory_text(&**dirs, &writers, snapshot)
    })
}

fn rebuild_statements(
    dirs: &RebuildFixture,
    address: brain_index::SpaceAddress,
    metadata: &MetadataDb,
) -> Result<RebuildReport, RebuildError> {
    let writers = brain_index::WriterPermits::new(
        1,
        std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
    );
    dirs.snapshot(address, metadata, |snapshot| {
        super::rebuild_statements(&**dirs, &writers, snapshot)
    })
}

fn path_with_suffix(path: &Path, suffix: &str) -> std::path::PathBuf {
    let mut value = path.as_os_str().to_owned();
    value.push(suffix);
    value.into()
}

/// Open a fresh `MetadataDb` under `dir/metadata.redb`, keyed.
///
/// A keyless store refuses every entity write and mints no space key, so an
/// entity whose name a rebuild has to read cannot be stored at all. The
/// in-process fixture sources are what a store normally receives from the
/// resolver that opens it.
fn fresh_metadata(dir: &Path) -> MetadataDb {
    let mut db = MetadataDb::open(dir.join("metadata.redb")).expect("open metadata");
    db.set_entity_keys(std::sync::Arc::new(
        brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ));
    db.set_space_keys(std::sync::Arc::new(
        brain_metadata::registry::keys::InMemorySpaceKeys::new(),
    ));
    db
}

/// Intern a Person entity type if absent; return its id.
fn ensure_person_type(metadata: &mut MetadataDb) -> EntityTypeId {
    let wtxn = metadata.write_txn().expect("wtxn");
    let id = entity_type_intern(
        &wtxn,
        brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
        PERSON_TYPE,
        Vec::new(),
        0,
    )
    .expect("type intern");
    wtxn.commit().expect("commit");
    id
}

fn put_entity(metadata: &mut MetadataDb, name: &str, type_id: EntityTypeId) -> EntityId {
    let id = EntityId::new();
    let entity = Entity::new_active(id, type_id, name.into(), name.to_lowercase(), 0);
    let wtxn = metadata.write_txn().expect("wtxn");
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        metadata.entity_keys().unwrap(),
        __ts(),
        &entity,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::NONE,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .expect("entity_put");
    wtxn.commit().expect("commit");
    id
}

/// Seed an active memory row in `MEMORIES_TABLE` + its text in
/// `TEXTS_TABLE`, mirroring what the apply layer writes at ENCODE.
fn put_memory(
    metadata: &mut MetadataDb,
    dirs: &RebuildFixture,
    slot: u64,
    text: &str,
    kind: MemoryKind,
) -> MemoryId {
    put_memory_in(metadata, dirs, SPACE, slot, text, kind)
}

fn put_memory_in(
    metadata: &mut MetadataDb,
    dirs: &RebuildFixture,
    space: [u8; 16],
    slot: u64,
    text: &str,
    kind: MemoryKind,
) -> MemoryId {
    let id = MemoryId::pack(0, slot, 1);
    let meta = MemoryMetadata::new_active(
        id,
        brain_core::NamespaceId::SYSTEM,
        SpaceId::from(space),
        SessionId::from(42),
        slot,
        1,
        None,
        brain_core::TrustTier::Observed,
        kind,
        [0u8; 16],
        0.5,
        text.len() as u32,
        1_700_000_000_000_000_000,
    );
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut m = wtxn.open_table(MEMORIES_TABLE).expect("open MEMORIES");
        m.insert(&id.to_be_bytes(), &meta).expect("insert mem");
        drop(m);
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            Some(dirs.keys(SpaceId::from(space)).as_ref()),
            id,
            text.as_bytes(),
        )
        .expect("insert text");
    }
    wtxn.commit().expect("commit");
    id
}

fn intern_predicate(metadata: &mut MetadataDb, namespace: &str, name: &str) -> PredicateId {
    // Tolerate predicates already seeded by the default system schema —
    // the rebuild tests reuse declared predicates like `brain:speaks`
    // and `brain:current_role` which already exist post-seed.
    let wtxn = metadata.write_txn().expect("wtxn");
    let id =
        predicate_intern_or_get(&wtxn, DeclScope::base(namespace), name, 0, 0).expect("predicate");
    wtxn.commit().expect("commit");
    id
}

fn create_statement(
    metadata: &mut MetadataDb,
    subject: EntityId,
    predicate: PredicateId,
    object: StatementObject,
    kind: StatementKind,
    confidence: f32,
) -> StatementId {
    let id = StatementId::new();
    let source = MemoryId::pack(NS.raw(), 500, 1);
    let mut memory = MemoryMetadata::new_active(
        source,
        NS,
        home().space(),
        SessionId::NONE,
        500,
        1,
        None,
        brain_core::TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        8,
        1,
    );
    let txn = metadata.write_txn().unwrap();
    memory.text_size = 8;
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(source.to_be_bytes(), &memory)
        .unwrap();
    brain_metadata::tables::memory_payload::put_text_self_scoped(
        &txn,
        Some(metadata.entity_keys().unwrap()),
        source,
        b"evidence",
    )
    .unwrap();
    txn.commit().unwrap();
    let stmt = Statement::new_root(
        id,
        kind,
        SubjectRef::Entity(subject),
        predicate,
        object,
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        confidence,
        EvidenceRef::inline_from_slice(&[brain_core::nodes::statement::EvidenceEntry::from_parts(
            source,
            brain_core::SourceGroup::from_group_id(1),
            confidence,
            1,
            ExtractorId::default(),
        )]),
        ExtractorId::from(0),
        0,
        1,
    );
    let wtxn = metadata.statement_write_txn().expect("wtxn");
    let created = wtxn
        .create_authored_fact(
            __ts(),
            brain_core::SessionId::NONE,
            &stmt,
            metadata.entity_keys().unwrap(),
            0,
        )
        .expect("create")
        .stored_id(id);
    wtxn.commit().expect("commit");
    created
}

fn count_text_hits(index: &Index, field_name: &str, query_text: &str) -> usize {
    let schema = index.schema();
    let field = schema.get_field(field_name).expect("field");
    let reader = index.reader().expect("reader");
    reader.reload().expect("reload");
    let searcher = reader.searcher();
    let qp = QueryParser::for_index(index, vec![field]);
    let q = qp.parse_query(query_text).expect("parse");
    let top = searcher
        .search(&q, &TopDocs::with_limit(100).order_by_score())
        .expect("search");
    top.len()
}

// ---------------------------------------------------------------------------
// Memory text rebuild — content-complete from MEMORIES_TABLE + TEXTS_TABLE.
// ---------------------------------------------------------------------------

#[test]
fn rebuild_holds_its_permit_while_populating_the_writer() {
    let dir = TempDir::new().unwrap();
    let metadata = fresh_metadata(dir.path());
    let dirs = lexical_dirs(&dir);
    let writers = brain_index::WriterPermits::new(
        1,
        std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
    );
    dirs.snapshot(home(), &metadata, |source| {
        super::rebuild_with(
            &*dirs,
            &writers,
            source,
            brain_index::memory_text_schema(),
            LexicalScope::MemoryText,
            |_, _| {
                assert_eq!(writers.available(), 0);
                Ok((
                    0,
                    source
                        .coverage(0)?
                        .payload(source.identity, LexicalScope::MemoryText),
                ))
            },
        )
    })
    .unwrap();
    assert_eq!(writers.available(), 1);
}

#[test]
fn rebuild_memory_text_empty_db_yields_empty_index() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = fresh_metadata(dir.path());

    // No memories seeded → zero rows, but a valid index + Ready status.
    let dirs = lexical_dirs(&dir);
    let report = rebuild_memory_text(&dirs, home(), &metadata).expect("rebuild");
    assert_eq!(report.scope, LexicalScope::MemoryText);
    assert_eq!(report.rows_processed, 0);

    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open after rebuild");
    assert!(matches!(startup.memory_status, IndexStatus::Ready));
    assert!(
        matches!(
            startup.statements_status,
            IndexStatus::NeedsRebuild {
                reason: brain_index::TantivyRebuildReason::FreshDirectory
            }
        ),
        "an empty lexical directory means the space's rows have not been indexed, which a rebuild is what settles",
    );
}

#[test]
fn rebuild_memory_text_round_trip() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());

    put_memory(
        &mut metadata,
        &dirs,
        1,
        "Sarah leads the payments platform team at Aurora",
        MemoryKind::Semantic,
    );
    put_memory(
        &mut metadata,
        &dirs,
        2,
        "Cello practice happens every morning before work",
        MemoryKind::Episodic,
    );

    let report = rebuild_memory_text(&dirs, home(), &metadata).expect("rebuild");
    assert_eq!(report.scope, LexicalScope::MemoryText);
    assert_eq!(report.rows_processed, 2, "both active memories indexed");

    // Re-open the rebuilt index and confirm each is lexically findable.
    let index = brain_index::SpaceLexical::open(&*dirs, home())
        .expect("open index")
        .lexical
        .memory_text
        .index
        .clone();
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    assert_eq!(count_text_hits(&index, "text", "payments"), 1);
    assert_eq!(count_text_hits(&index, "text", "cello"), 1);
    assert_eq!(count_text_hits(&index, "text", "Aurora"), 1);
}

#[test]
fn rebuild_memory_text_indexes_the_memory_text_alone() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());
    let with_bundle = put_memory(
        &mut metadata,
        &dirs,
        3,
        "ordinary memory prose",
        MemoryKind::Semantic,
    );
    let _without_bundle = put_memory(
        &mut metadata,
        &dirs,
        4,
        "distinctive original wording",
        MemoryKind::Episodic,
    );

    let artifact = EncodeStageArtifact {
        keyword_fields: vec![
            brain_protocol::envelope::response::EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: vec!["quasar-only-bundle-term".into()],
            },
        ],
        ..EncodeStageArtifact::default()
    };
    let wtxn = metadata.write_txn().expect("wtxn");
    brain_metadata::tables::memory_payload::put_artifacts_self_scoped(
        &wtxn,
        Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
        with_bundle,
        &serde_json::to_vec(&artifact).expect("serialize artifact"),
    )
    .expect("insert artifact");
    wtxn.commit().expect("commit");

    rebuild_memory_text(&dirs, home(), &metadata).expect("rebuild");
    let index = brain_index::SpaceLexical::open(&*dirs, home())
        .expect("open index")
        .lexical
        .memory_text
        .index
        .clone();
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    assert_eq!(
        count_text_hits(&index, "text", "quasar-only-bundle-term"),
        0
    );
    assert_eq!(count_text_hits(&index, "text", "prose"), 1);
    assert_eq!(count_text_hits(&index, "text", "distinctive"), 1);
}

// ---------------------------------------------------------------------------
// Statement rebuild — full content round-trip.
// ---------------------------------------------------------------------------

#[test]
fn rebuild_statements_indexes_an_event_fact_with_a_source_citation() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());
    let memory = put_memory(
        &mut metadata,
        &dirs,
        1,
        "The meeting was on March 1.",
        MemoryKind::Episodic,
    );
    let predicate = intern_predicate(&mut metadata, "brain", "occurred_at");
    let at = 1_709_251_200_000_000_000_u64;
    let entity_type = ensure_person_type(&mut metadata);
    let actor = put_entity(&mut metadata, "Speaker", entity_type);
    let mut event = Statement::new_root(
        StatementId::new(),
        StatementKind::Event,
        SubjectRef::Entity(actor),
        predicate,
        StatementObject::Value(StatementValue::Text(at.to_string())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[brain_core::nodes::statement::EvidenceEntry::from_parts(
            memory,
            brain_core::SourceGroup::from_group_id(1),
            0.9,
            at,
            ExtractorId::default(),
        )]),
        ExtractorId::from(0),
        at,
        1,
    );
    event.event_at_unix_nanos = Some(at);
    let wtxn = metadata
        .statement_write_txn()
        .expect("statement transaction");
    wtxn.create_authored_fact(
        __ts(),
        SessionId::NONE,
        &event,
        metadata.entity_keys().unwrap(),
        at,
    )
    .expect("create event");
    wtxn.commit().expect("commit event");

    let report = rebuild_statements(&dirs, home(), &metadata).expect("rebuild statements");
    assert_eq!(report.rows_processed, 1);
    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open rebuilt index");
    assert!(matches!(startup.statements_status, IndexStatus::Ready));
    assert_eq!(
        count_text_hits(
            &startup.lexical.statements.index,
            "object_text",
            &at.to_string()
        ),
        1
    );
}

#[test]
fn rebuild_statements_full_round_trip() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());

    let type_id = ensure_person_type(&mut metadata);
    let alice = put_entity(&mut metadata, "Alice Wong", type_id);
    // Use `current_role` (declared as Value<text>) so the text-indexer
    // test's Text object satisfies the predicate's object constraint.
    let predicate = intern_predicate(&mut metadata, "brain", "current_role");
    let _stmt_id = create_statement(
        &mut metadata,
        alice,
        predicate,
        StatementObject::Value(StatementValue::Text("Paris team lead".into())),
        StatementKind::Fact,
        0.85,
    );

    let report = rebuild_statements(&dirs, home(), &metadata).expect("rebuild");
    assert_eq!(report.scope, LexicalScope::StatementText);
    assert_eq!(report.rows_processed, 1);

    // Read the rebuilt space indexes back through the lexical resolver.
    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open");
    assert!(matches!(startup.statements_status, IndexStatus::Ready));
    let index = &startup.lexical.statements.index;
    assert_eq!(count_text_hits(index, "subject_name", "alice"), 1);
    assert_eq!(count_text_hits(index, "object_text", "paris"), 1);
}

// ---------------------------------------------------------------------------
// Tombstone skipping.
// ---------------------------------------------------------------------------

#[test]
fn rebuild_statements_skips_tombstoned() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());

    let type_id = ensure_person_type(&mut metadata);
    let bob = put_entity(&mut metadata, "Bob", type_id);
    // `speaks` is declared as Value<text>; matches the Text object.
    let predicate = intern_predicate(&mut metadata, "brain", "speaks");
    let live = create_statement(
        &mut metadata,
        bob,
        predicate,
        StatementObject::Value(StatementValue::Text("English".into())),
        StatementKind::Fact,
        0.6,
    );
    let dead = create_statement(
        &mut metadata,
        bob,
        predicate,
        StatementObject::Value(StatementValue::Text("Skateboard".into())),
        StatementKind::Fact,
        0.6,
    );

    // Seed a tombstone without a record-time interval.
    {
        let wtxn = metadata.statement_write_txn().expect("wtxn");
        statement_tombstone(&wtxn, dead, brain_core::TombstoneReason::UserRequest, 0)
            .expect("tombstone");
        {
            let mut rows = wtxn.open_statement_rows_mut().expect("open statement rows");
            let mut row = rows
                .get(dead.to_bytes())
                .expect("read row")
                .expect("row")
                .value();
            row.record_invalidated_at_unix_nanos = None;
            rows.put_graph_row(&dead.to_bytes(), &row)
                .expect("write row");
        }
        wtxn.commit().expect("commit");
    }
    let _ = live;

    let report = rebuild_statements(&dirs, home(), &metadata).expect("rebuild");
    assert_eq!(report.rows_processed, 1);

    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open");
    let index = &startup.lexical.statements.index;
    assert_eq!(count_text_hits(index, "object_text", "english"), 1);
    assert_eq!(count_text_hits(index, "object_text", "skateboard"), 0);
}

#[test]
fn rebuild_statements_preserves_record_time_history() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());
    let type_id = ensure_person_type(&mut metadata);
    let bob = put_entity(&mut metadata, "Bob", type_id);
    let predicate = intern_predicate(&mut metadata, "brain", "speaks");
    let historical = create_statement(
        &mut metadata,
        bob,
        predicate,
        StatementObject::Value(StatementValue::Text("English".into())),
        StatementKind::Fact,
        0.6,
    );
    let removed = create_statement(
        &mut metadata,
        bob,
        predicate,
        StatementObject::Value(StatementValue::Text("Spanish".into())),
        StatementKind::Fact,
        0.6,
    );

    rebuild_statements(&dirs, home(), &metadata).expect("initial rebuild");
    {
        let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open initial index");
        assert_eq!(
            count_text_hits(&startup.lexical.statements.index, "object_text", "spanish"),
            1
        );
    }

    // An evidence-state tombstone keeps the claim's citations, so the
    // record-invalidated row is history a rebuild carries; a withdrawal
    // strips its citations and leaves nothing to index.
    let wtxn = metadata.statement_write_txn().expect("wtxn");
    statement_tombstone(
        &wtxn,
        historical,
        brain_core::TombstoneReason::SourceMemoryForgotten,
        10,
    )
    .expect("invalidate historical statement");
    wtxn.open_statement_rows_mut()
        .expect("open statement rows")
        .remove_graph_row(&removed.to_bytes())
        .expect("remove statement row");
    wtxn.commit().expect("commit");

    rebuild_statements(&dirs, home(), &metadata).expect("rebuild after invalidation and removal");
    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open rebuilt index");
    let index = &startup.lexical.statements.index;
    assert_eq!(count_text_hits(index, "object_text", "english"), 1);
    assert_eq!(count_text_hits(index, "object_text", "spanish"), 0);
}

// ---------------------------------------------------------------------------
// Idempotency + atomic swap hygiene.
// ---------------------------------------------------------------------------

#[test]
fn repeated_text_rebuild_succeeds_without_error() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = fresh_metadata(dir.path());

    let dirs = lexical_dirs(&dir);
    rebuild_memory_text(&dirs, home(), &metadata).expect("first");
    rebuild_memory_text(&dirs, home(), &metadata).expect("second");
}

#[test]
fn atomic_swap_leaves_no_stale_dirs() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = fresh_metadata(dir.path());

    let dirs = lexical_dirs(&dir);
    rebuild_memory_text(&dirs, home(), &metadata).expect("rebuild");
    let live = brain_index::LexicalDirs::dir(&*dirs, home(), LexicalScope::MemoryText)
        .expect("a lexical directory");
    assert!(live.is_dir());
    assert!(!path_with_suffix(&live, ".backup").exists());
    assert!(!path_with_suffix(&live, ".rebuild").exists());
}

#[test]
fn rebuild_after_corrupt_live_replaces_it() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = fresh_metadata(dir.path());

    // First-time rebuild creates a valid live dir.
    let dirs = lexical_dirs(&dir);
    rebuild_memory_text(&dirs, home(), &metadata).expect("first");
    let meta_path = brain_index::LexicalDirs::dir(&*dirs, home(), LexicalScope::MemoryText)
        .expect("a lexical directory")
        .join("meta.json");
    assert!(meta_path.exists());

    let committed = fs::read(&meta_path).expect("sealed metadata");
    fs::write(&meta_path, b"not-json").expect("unsealed corruption");
    assert!(rebuild_memory_text(&dirs, home(), &metadata).is_err());
    assert_eq!(fs::read(&meta_path).unwrap(), b"not-json");

    fs::write(&meta_path, committed).expect("restore sealed metadata");
    let identity = brain_index::LexicalDirs::generation(&*dirs, home())
        .unwrap()
        .unwrap();
    let admission =
        brain_index::LexicalDirs::admit(&*dirs, home(), identity, LexicalScope::MemoryText)
            .unwrap();
    let directory = brain_index::tantivy_shard::EncryptedDirectory::open(admission).unwrap();
    directory
        .atomic_write(Path::new("meta.json"), b"not-json")
        .expect("seal invalid Tantivy metadata under the current owner");
    rebuild_memory_text(&dirs, home(), &metadata).expect("second");

    // Re-open via space lexical open; status must be Ready.
    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open");
    assert!(matches!(startup.memory_status, IndexStatus::Ready));
}

#[test]
fn rebuild_creates_payload_for_reopen() {
    let dir = TempDir::new().expect("tempdir");
    let metadata = fresh_metadata(dir.path());
    let dirs = lexical_dirs(&dir);
    rebuild_memory_text(&dirs, home(), &metadata).expect("rebuild");
    rebuild_statements(&dirs, home(), &metadata).expect("rebuild stmts");

    // The whole point: space lexical open sees Ready after a rebuild.
    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open");
    assert!(matches!(startup.memory_status, IndexStatus::Ready));
    assert!(matches!(startup.statements_status, IndexStatus::Ready));
}

fn __ts() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), SPACE)
}

// ---------------------------------------------------------------------------
// Space ownership — a rebuild recreates one space's index from that space's
// rows only.
// ---------------------------------------------------------------------------

/// A space's index directory that was removed is recreated by a rebuild from
/// that space's rows, and none of another space's rows enter it.
#[test]
fn rebuild_recreates_a_space_index_from_that_space_rows_only() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());
    put_memory_in(
        &mut metadata,
        &dirs,
        SPACE,
        1,
        "the harbour lighthouse keeper",
        MemoryKind::Semantic,
    );
    put_memory_in(
        &mut metadata,
        &dirs,
        OTHER_SPACE,
        2,
        "the mountain observatory keeper",
        MemoryKind::Semantic,
    );

    let live = brain_index::LexicalDirs::dir(&*dirs, home(), LexicalScope::MemoryText)
        .expect("a lexical directory");
    rebuild_memory_text(&dirs, home(), &metadata).expect("first rebuild");
    fs::remove_dir_all(&live).expect("drop the space's index");
    assert!(!live.exists());

    let report = rebuild_memory_text(&dirs, home(), &metadata).expect("rebuild");
    assert_eq!(report.rows_processed, 1, "only the space's own memory");
    assert!(live.join("meta.json").is_file(), "the index is recreated");

    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open");
    assert!(matches!(startup.memory_status, IndexStatus::Ready));
    let index = &startup.lexical.memory_text.index;
    assert_eq!(count_text_hits(index, "text", "lighthouse"), 1);
    assert_eq!(count_text_hits(index, "text", "observatory"), 0);
    assert_eq!(count_text_hits(index, "text", "keeper"), 1);

    let other_report = rebuild_memory_text(&dirs, other(), &metadata).expect("rebuild other");
    assert_eq!(other_report.rows_processed, 1);
    let other_dir = brain_index::LexicalDirs::dir(&*dirs, other(), LexicalScope::MemoryText)
        .expect("a lexical directory");
    assert_ne!(other_dir, live);
}

/// A space's statement index holds that space's statements only.
#[test]
fn rebuild_statements_reads_only_the_space_rows() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());
    let type_id = ensure_person_type(&mut metadata);
    let dana = put_entity(&mut metadata, "Dana", type_id);
    let predicate = intern_predicate(&mut metadata, "brain", "speaks");
    create_statement(
        &mut metadata,
        dana,
        predicate,
        StatementObject::Value(StatementValue::Text("Portuguese".into())),
        StatementKind::Fact,
        0.9,
    );

    let report = rebuild_statements(&dirs, other(), &metadata).expect("rebuild");
    assert_eq!(
        report.rows_processed, 0,
        "the statement belongs to another space"
    );
    let report = rebuild_statements(&dirs, home(), &metadata).expect("rebuild");
    assert_eq!(report.rows_processed, 1);
}

// ---------------------------------------------------------------------------
// Confidence bucketing parity: the rebuild must bucket identically to the
// live indexer (both delegate to the canonical
// `brain_metadata::tables::statement::confidence_bucket`, 0..=10). A
// confidence-1.0 statement must land in bucket 10 in the rebuilt index, so
// a `confidence_bucket: 10` lexical filter matches it — not bucket 9 as the
// backup divergent `.min(9)` produced.
fn count_bucket_hits(index: &Index, bucket: u64) -> usize {
    use tantivy::query::TermQuery;
    use tantivy::schema::IndexRecordOption;
    use tantivy::Term;

    let field = index
        .schema()
        .get_field("confidence_bucket")
        .expect("confidence_bucket field");
    let reader = index.reader().expect("reader");
    reader.reload().expect("reload");
    let searcher = reader.searcher();
    let term = Term::from_field_u64(field, bucket);
    let query = TermQuery::new(term, IndexRecordOption::Basic);
    searcher
        .search(&query, &tantivy::collector::Count)
        .expect("search")
}

#[test]
fn rebuild_confidence_one_lands_in_bucket_ten_matching_live() {
    // Canonical + live indexer bucketing agree at the 1.0 boundary.
    assert_eq!(
        brain_metadata::tables::statement::confidence_bucket(1.0),
        10,
        "canonical bucketing puts confidence 1.0 in bucket 10",
    );
    assert_eq!(
        crate::index::text_indexer::statement::confidence_bucket(1.0),
        10,
        "live indexer must bucket confidence 1.0 as 10",
    );

    let dir = TempDir::new().expect("tempdir");
    let dirs = lexical_dirs(&dir);
    let mut metadata =
        fresh_metadata(dir.path()).with_entity_keys(dirs.keys(home().space()).clone());

    let type_id = ensure_person_type(&mut metadata);
    let carol = put_entity(&mut metadata, "Carol", type_id);
    let predicate = intern_predicate(&mut metadata, "brain", "speaks");
    let _ = create_statement(
        &mut metadata,
        carol,
        predicate,
        StatementObject::Value(StatementValue::Text("Certain".into())),
        StatementKind::Fact,
        1.0,
    );

    let report = rebuild_statements(&dirs, home(), &metadata).expect("rebuild");
    assert_eq!(report.rows_processed, 1);

    let startup = brain_index::SpaceLexical::open(&*dirs, home()).expect("open");
    let index = &startup.lexical.statements.index;
    assert_eq!(
        count_bucket_hits(index, 10),
        1,
        "rebuild must place confidence 1.0 in bucket 10, matching the live indexer",
    );
    assert_eq!(
        count_bucket_hits(index, 9),
        0,
        "confidence 1.0 must NOT land in bucket 9 (the backup divergent behaviour)",
    );
}
