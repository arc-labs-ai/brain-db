//! Unit tests for the per-shard tantivy handle.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tantivy::schema::FieldType;
use tantivy::{Index, TantivyDocument};
use tempfile::TempDir;

use super::{
    active_lexical_language, build_analyzer, lexical_test_admission, memory_text_schema,
    schema_payload_json, statements_schema, BrainSchemaPayload, IndexHandle, IndexStatus,
    LexicalCoverage, LexicalDirs, LexicalIndexes, LexicalScope, RebuildReason, SpaceAddress,
    SpaceLexical, TestDirs, WriterPermits, BACKUP_SUFFIX, BRAIN_TOKENIZER_NAME, REBUILD_SUFFIX,
};

/// The space most tests open.
fn home() -> SpaceAddress {
    SpaceAddress::new(
        brain_core::NamespaceId::SYSTEM,
        brain_core::SpaceId::from([1u8; 16]),
    )
}

/// Space `raw` of one namespace: siblings that share every wall but the space.
fn space(raw: u8) -> SpaceAddress {
    SpaceAddress::new(
        brain_core::NamespaceId::from(1),
        brain_core::SpaceId::from([raw; 16]),
    )
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let name = path.file_name().expect("path leaf").to_string_lossy();
    path.with_file_name(format!("{name}{suffix}"))
}

// ---------------------------------------------------------------------------
// Schema round-trips. These field sets are pinned verbatim.
// ---------------------------------------------------------------------------

#[test]
fn memory_text_schema_matches_spec() {
    let schema = memory_text_schema();

    let expected = &[
        ("memory_id", "bytes"),
        ("text", "text"),
        ("speaker", "text"),
        ("kind", "u64"),
        ("ingested_at", "u64"),
        ("session", "u64"),
        ("record_time_ns", "u64"),
        ("event_time_ns", "u64"),
        ("entity_id", "bytes"),
    ];

    let actual: Vec<(String, &'static str)> = schema
        .fields()
        .map(|(_, entry)| {
            let kind = match entry.field_type() {
                FieldType::Str(_) => "text",
                FieldType::U64(_) => "u64",
                FieldType::Bytes(_) => "bytes",
                other => panic!("unexpected field type: {other:?}"),
            };
            (entry.name().to_string(), kind)
        })
        .collect();

    assert_eq!(
        actual,
        expected
            .iter()
            .map(|(n, k)| ((*n).to_string(), *k))
            .collect::<Vec<_>>()
    );
}

#[test]
fn statements_schema_matches_spec() {
    let schema = statements_schema();

    let expected = &[
        ("statement_id", "bytes"),
        ("subject_name", "text"),
        ("predicate_name", "text"),
        ("predicate_label", "text"),
        ("predicate_id", "u64"),
        ("object_text", "text"),
        ("kind", "u64"),
        ("confidence_bucket", "u64"),
        ("extracted_at", "u64"),
        ("session", "u64"),
        ("document_kind", "u64"),
        ("fact_source", "bytes"),
        ("derived_document_id", "bytes"),
        ("derived_source", "bytes"),
        ("derived_text", "text"),
        ("derived_session", "u64"),
        ("derived_recorded_at_unix_nanos", "u64"),
    ];

    let actual: Vec<(String, &'static str)> = schema
        .fields()
        .map(|(_, entry)| {
            let kind = match entry.field_type() {
                FieldType::Str(_) => "text",
                FieldType::U64(_) => "u64",
                FieldType::Bytes(_) => "bytes",
                other => panic!("unexpected field type: {other:?}"),
            };
            (entry.name().to_string(), kind)
        })
        .collect();

    assert_eq!(
        actual,
        expected
            .iter()
            .map(|(n, k)| ((*n).to_string(), *k))
            .collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// open(): fresh, reopen, schema mismatch, corrupt payload.
// ---------------------------------------------------------------------------

/// An empty lexical directory means the space's rows have not been indexed,
/// which is not the same as the space holding no rows, and only a rebuild
/// can tell them apart.
#[test]
fn a_fresh_directory_asks_to_be_rebuilt_rather_than_reporting_ready() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let startup = SpaceLexical::open(&dirs, home()).expect("open");

    assert!(matches!(
        startup.memory_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory
        }
    ));
    assert!(matches!(
        startup.statements_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory
        }
    ));
    assert!(dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("a lexical directory")
        .is_dir());
    assert!(dirs
        .dir(home(), LexicalScope::StatementText)
        .expect("a lexical directory")
        .is_dir());
    assert_eq!(startup.lexical.memory_text.scope, LexicalScope::MemoryText);
    assert_eq!(
        startup.lexical.statements.scope,
        LexicalScope::StatementText
    );
    assert_eq!(startup.lexical.memory_text.space, home());
    assert_eq!(startup.lexical.statements.space, home());
    assert_eq!(startup.lexical.space, home());
}

#[test]
fn reopening_a_never_committed_directory_still_asks_to_be_rebuilt() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let _ = SpaceLexical::open(&dirs, home()).expect("first open");
    let again = SpaceLexical::open(&dirs, home()).expect("re-open");
    assert!(matches!(
        again.memory_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory
        }
    ));
    assert!(matches!(
        again.statements_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory
        }
    ));
}

#[test]
fn a_committed_index_reopens_ready() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    build_completed_memory_index(
        &dirs
            .dir(home(), LexicalScope::MemoryText)
            .expect("a lexical directory"),
        "committed",
    );
    let again = SpaceLexical::open(&dirs, home()).expect("re-open");
    assert!(matches!(again.memory_status, IndexStatus::Ready));
}

#[test]
fn open_requires_rebuild_for_a_foreign_schema() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let memory_dir = dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("index directory");
    fs::create_dir_all(&memory_dir).expect("create directory");
    let index = super::create_fresh(memory_admission(&memory_dir), statements_schema())
        .expect("create index");
    let mut writer = index
        .writer_with_num_threads::<TantivyDocument>(
            1,
            usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).unwrap(),
        )
        .expect("writer");
    let mut commit = writer.prepare_commit().expect("prepare");
    commit.set_payload(&schema_payload_json());
    commit.commit().expect("commit");
    drop(writer);
    drop(index);

    let startup = SpaceLexical::open(&dirs, home()).expect("open");
    assert!(matches!(
        startup.memory_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::SchemaMismatch
        }
    ));
    assert_eq!(
        startup.lexical.memory_text.index.schema(),
        memory_text_schema()
    );
}

#[test]
fn open_returns_needs_rebuild_on_corrupt_meta() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let _ = SpaceLexical::open(&dirs, home()).expect("first open");

    // Corrupt meta.json. tantivy's directory layout puts it at the
    // top of the index dir.
    let meta = dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("a lexical directory")
        .join("meta.json");
    use tantivy::Directory;
    let directory =
        super::EncryptedDirectory::open(memory_admission(meta.parent().unwrap())).unwrap();
    directory
        .atomic_write(Path::new("meta.json"), b"not-json")
        .expect("corrupt authenticated metadata");

    let again = SpaceLexical::open(&dirs, home()).expect("re-open");
    assert!(matches!(
        again.memory_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::OpenFailed(_)
        }
    ));
    // The other scope must still report its own fresh state — failures don't cascade.
    assert!(matches!(
        again.statements_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory
        }
    ));
}

// ---------------------------------------------------------------------------
// schema_payload_json round-trips. Writers consume this.
// ---------------------------------------------------------------------------

#[test]
fn schema_payload_json_round_trips() {
    let s = schema_payload_json();
    let parsed: BrainSchemaPayload = serde_json::from_str(&s).expect("parse");
    assert_eq!(parsed.lexical_language, active_lexical_language());
}

#[test]
fn commit_payload_refuses_truncation_and_foreign_fields() {
    let payload = schema_payload_json();
    let truncated = &payload[..payload.len() - 1];
    assert!(serde_json::from_str::<BrainSchemaPayload>(truncated).is_err());

    let mut foreign: serde_json::Value = serde_json::from_str(&payload).expect("parse");
    foreign["foreign"] = serde_json::Value::Bool(true);
    assert!(serde_json::from_value::<BrainSchemaPayload>(foreign).is_err());
}

#[test]
fn analyzer_fingerprint_controls_open_status() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    for changed in [false, true] {
        let startup = SpaceLexical::open(&dirs, home()).expect("open for commit");
        let mut writer = startup
            .lexical
            .memory_text
            .index
            .writer_with_num_threads::<TantivyDocument>(
                1,
                brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES as usize,
            )
            .expect("writer");
        let mut payload: BrainSchemaPayload =
            serde_json::from_str(&schema_payload_json()).expect("parse commit stamp");
        if changed {
            payload.analyzer_fingerprint[0] ^= 1;
        }
        let mut commit = writer.prepare_commit().expect("prepare commit");
        commit.set_payload(&serde_json::to_string(&payload).expect("serialize commit stamp"));
        commit.commit().expect("commit stamp");
        drop(writer);
        drop(startup);

        let reopened = SpaceLexical::open(&dirs, home()).expect("reopen committed index");
        if changed {
            assert!(matches!(
                reopened.memory_status,
                IndexStatus::NeedsRebuild {
                    reason: RebuildReason::AnalyzerChanged
                }
            ));
        } else {
            assert!(matches!(reopened.memory_status, IndexStatus::Ready));
        }
    }
}

#[test]
fn replay_coverage_requires_the_active_analyzer_fingerprint() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let startup = SpaceLexical::open(&dirs, home()).expect("open for commit");
    let handle = &startup.lexical.memory_text;
    let identity = handle.identity();
    let scope = LexicalScope::MemoryText;
    let mut writer = handle
        .index
        .writer_with_num_threads::<TantivyDocument>(
            1,
            brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES as usize,
        )
        .expect("writer");
    let coverage = LexicalCoverage::Complete(7);
    let payload = coverage.payload(identity, scope);
    let mut commit = writer.prepare_commit().expect("prepare matching commit");
    commit.set_payload(&payload);
    commit.commit().expect("commit matching stamp");
    assert_eq!(
        LexicalCoverage::load(&handle.index, identity, scope).expect("load matching coverage"),
        coverage
    );

    let mut payload: serde_json::Value =
        serde_json::from_str(&payload).expect("parse commit stamp");
    let byte = &mut payload["analyzer_fingerprint"][0];
    *byte = serde_json::Value::from(byte.as_u64().expect("fingerprint byte") ^ 1);
    let mut commit = writer.prepare_commit().expect("prepare mismatched commit");
    commit.set_payload(&payload.to_string());
    commit.commit().expect("commit mismatched stamp");
    assert_eq!(
        LexicalCoverage::load(&handle.index, identity, scope).expect("load mismatched coverage"),
        LexicalCoverage::Unavailable
    );
}

#[test]
fn committed_coverage_distinguishes_a_never_committed_index() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let startup = SpaceLexical::open(&dirs, home()).expect("open for commit");
    let handle = &startup.lexical.memory_text;
    let identity = handle.identity();
    let scope = LexicalScope::MemoryText;
    assert_eq!(
        LexicalCoverage::committed(&handle.index, identity, scope).expect("read fresh coverage"),
        None
    );
    assert_eq!(
        LexicalCoverage::load(&handle.index, identity, scope).expect("load fresh coverage"),
        LexicalCoverage::Unavailable
    );

    let mut writer = handle
        .index
        .writer_with_num_threads::<TantivyDocument>(
            1,
            brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES as usize,
        )
        .expect("writer");
    let coverage = LexicalCoverage::Complete(7);
    let payload = coverage.payload(identity, scope);
    let mut commit = writer.prepare_commit().expect("prepare matching commit");
    commit.set_payload(&payload);
    commit.commit().expect("commit matching stamp");
    assert_eq!(
        LexicalCoverage::committed(&handle.index, identity, scope).expect("read matching coverage"),
        Some(coverage)
    );

    let mut payload: serde_json::Value =
        serde_json::from_str(&payload).expect("parse commit stamp");
    let byte = &mut payload["analyzer_fingerprint"][0];
    *byte = serde_json::Value::from(byte.as_u64().expect("fingerprint byte") ^ 1);
    let mut commit = writer.prepare_commit().expect("prepare mismatched commit");
    commit.set_payload(&payload.to_string());
    commit.commit().expect("commit mismatched stamp");
    assert_eq!(
        LexicalCoverage::committed(&handle.index, identity, scope)
            .expect("read mismatched coverage"),
        Some(LexicalCoverage::Unavailable)
    );
}

#[test]
fn lexical_language_mismatch_requires_rebuild() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let _ = SpaceLexical::open(&dirs, home()).expect("first open");

    let foreign_language = if active_lexical_language() == "turkish" {
        "english"
    } else {
        "turkish"
    };
    let meta_path = dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("a lexical directory")
        .join("meta.json");
    use tantivy::Directory;
    let directory =
        super::EncryptedDirectory::open(memory_admission(meta_path.parent().unwrap())).unwrap();
    let raw = directory
        .atomic_read(Path::new("meta.json"))
        .expect("read metadata");
    let mut meta: serde_json::Value = serde_json::from_slice(&raw).expect("parse metadata");
    let foreign_payload = serde_json::to_string(&BrainSchemaPayload {
        lexical_language: foreign_language.to_string(),
        analyzer_fingerprint: super::tokenizer::active_analyzer_fingerprint(),
    })
    .expect("serialize payload");
    meta["payload"] = serde_json::Value::String(foreign_payload);
    directory
        .atomic_write(
            Path::new("meta.json"),
            &serde_json::to_vec_pretty(&meta).expect("serialize metadata"),
        )
        .expect("seal metadata");

    let again = SpaceLexical::open(&dirs, home()).expect("re-open");
    match again.memory_status {
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::LexicalLanguageMismatch { found, expected },
        } => {
            assert_eq!(found, foreign_language);
            assert_eq!(expected, active_lexical_language());
        }
        other => panic!("expected LexicalLanguageMismatch, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Crash-safe rebuild swap. The rebuild worker replaces the live index with
// two non-atomic renames (live→`.backup`, then `.rebuild`→live). A crash in
// that window leaves the live dir absent with the completed replacement in
// `.rebuild`. `open()` must finish the swap, not create a fresh empty index.
// ---------------------------------------------------------------------------

/// Build a fully-committed memory-text index at `dir` holding one doc whose
/// `text` field contains `marker`. Records the stemming language in the commit payload.
fn memory_admission(path: &Path) -> super::KeyedLexicalDirectory {
    let dirs = TestDirs::at(path);
    let owner = dirs.generation(home()).unwrap().unwrap();
    lexical_test_admission(
        path.to_owned(),
        home(),
        LexicalScope::MemoryText,
        owner,
        owner,
    )
    .unwrap()
}

fn build_completed_memory_index(dir: &Path, marker: &str) {
    fs::create_dir_all(dir).expect("mkdir index dir");
    let index =
        super::create_fresh(memory_admission(dir), memory_text_schema()).expect("create index");
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    let mut writer = index
        .writer_with_num_threads(
            1,
            usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).unwrap(),
        )
        .expect("writer");
    let text_field = index.schema().get_field("text").expect("text field");
    let mut doc = TantivyDocument::default();
    doc.add_text(text_field, marker);
    writer.add_document(doc).expect("add doc");
    let mut prepared = writer.prepare_commit().expect("prepare");
    prepared.set_payload(&schema_payload_json());
    prepared.commit().expect("commit");
    drop(writer);
    drop(index);
}

fn num_docs(index: &Index) -> u64 {
    let reader = index.reader().expect("reader");
    reader.searcher().num_docs()
}

fn commit_memory_docs(handle: &IndexHandle, marker: &str, count: usize) {
    let mut writer = handle
        .index
        .writer_with_num_threads(
            1,
            usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).unwrap(),
        )
        .expect("writer");
    let schema = handle.index.schema();
    let memory_id = schema.get_field("memory_id").expect("memory_id");
    let text = schema.get_field("text").expect("text");
    for i in 0..count {
        let mut doc = TantivyDocument::default();
        let mut id = [0u8; 16];
        id[..8].copy_from_slice(&(i as u64).to_be_bytes());
        id[8..].copy_from_slice(&(count as u64).to_be_bytes());
        doc.add_bytes(memory_id, &id);
        doc.add_text(text, marker);
        writer.add_document(doc).expect("add doc");
    }
    let mut prepared = writer.prepare_commit().expect("prepare");
    prepared.set_payload(&schema_payload_json());
    prepared.commit().expect("commit");
}

/// The most documents [`marker_hits`] will count. Above the largest corpus any
/// test in this module commits, so a saturated count is a test bug rather than
/// an expected reading.
const MARKER_HIT_LIMIT: usize = 100;

/// How many documents in `index` match `marker` in the `text` field, up to
/// [`MARKER_HIT_LIMIT`].
///
/// `marker` must be a single analyzer token: the query parser ORs the terms it
/// produces, so a marker that analyzes to several tokens matches a document
/// sharing any one of them.
///
/// The count saturates at the limit, so a caller asserting an exact count must
/// commit fewer documents than that — otherwise a truncated result reads as a
/// right answer.
fn marker_hits(index: &Index, marker: &str) -> usize {
    let text = index.schema().get_field("text").expect("text");
    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let query = tantivy::query::QueryParser::for_index(index, vec![text])
        .parse_query(marker)
        .expect("parse query");
    searcher
        .search(
            &query,
            &tantivy::collector::TopDocs::with_limit(MARKER_HIT_LIMIT).order_by_score(),
        )
        .expect("search")
        .len()
}

/// A sibling's documents are not in this space's index — not filtered
/// out of it.
///
/// The query carries NO space or namespace filter, so nothing in the read path
/// could be removing the sibling's rows: if they were in this index they
/// would be returned. A test that filtered and then counted would pass over
/// one shared index too.
#[test]
fn a_siblings_documents_are_absent_from_this_spaces_index() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let one = SpaceLexical::open(&dirs, space(1)).expect("open one");
    let two = SpaceLexical::open(&dirs, space(2)).expect("open two");
    // Single tokens that share no stem: the analyzer splits on separators and
    // the query parser ORs the terms it produces, so a shared token would
    // report a hit that is not a leak.
    commit_memory_docs(&one.lexical.memory_text, "quillfeather", 1);
    commit_memory_docs(&two.lexical.memory_text, "zarbletop", 40);

    assert_eq!(
        num_docs(&one.lexical.memory_text.index),
        1,
        "this space's index holds its own document and none of the sibling's",
    );
    assert_eq!(
        marker_hits(&one.lexical.memory_text.index, "zarbletop"),
        0,
        "the sibling's term is not in this space's index at all",
    );
    assert_eq!(
        marker_hits(&one.lexical.memory_text.index, "quillfeather"),
        1,
        "this space's own term is reachable, so the query itself works",
    );
    assert_eq!(num_docs(&two.lexical.memory_text.index), 40);
    assert_eq!(
        marker_hits(&two.lexical.memory_text.index, "quillfeather"),
        0,
        "and the isolation holds in the other direction",
    );
    assert_ne!(
        dirs.dir(space(1), LexicalScope::MemoryText)
            .expect("a lexical directory"),
        dirs.dir(space(2), LexicalScope::MemoryText)
            .expect("a lexical directory")
    );
}

/// A sibling's commit does not change this space's commit generation,
/// so it cannot force this space's reader to reload.
#[test]
fn a_siblings_commit_leaves_this_spaces_commit_generation_untouched() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let one = SpaceLexical::open(&dirs, space(1)).expect("open one");
    let two = SpaceLexical::open(&dirs, space(2)).expect("open two");
    let memory_generation = one.lexical.memory_text.commit_generation();
    let statement_generation = one.lexical.statements.commit_generation();
    commit_memory_docs(&two.lexical.memory_text, "zarbletop", 1);
    two.lexical.memory_text.bump_commit_generation();
    assert_eq!(
        one.lexical.memory_text.commit_generation(),
        memory_generation
    );
    assert_eq!(
        one.lexical.statements.commit_generation(),
        statement_generation
    );
    assert_eq!(two.lexical.memory_text.commit_generation(), 1);
    assert_eq!(
        one.lexical.memory_text.clone().commit_generation(),
        memory_generation
    );
}

/// Within one space, a memory commit does not advance the statement
/// index's generation.
#[test]
fn the_two_scopes_of_one_space_keep_separate_commit_generations() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let startup = SpaceLexical::open(&dirs, home()).expect("open");
    commit_memory_docs(&startup.lexical.memory_text, "quillfeather", 1);
    startup.lexical.memory_text.bump_commit_generation();
    assert_eq!(startup.lexical.memory_text.commit_generation(), 1);
    assert_eq!(startup.lexical.statements.commit_generation(), 0);
}

/// Opening a space's indexes takes no writer permit: a space that is
/// read but never written to costs no writer heap.
#[test]
fn opening_a_space_takes_no_writer_permit() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = LexicalIndexes::new(
        Arc::new(TestDirs::at(dir.path())),
        8,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    );
    indexes.get(space(1)).expect("open one");
    indexes.get(space(2)).expect("open two");
    indexes.get(space(3)).expect("open three");
    assert_eq!(indexes.writers().available(), indexes.writers().total());
}

/// A space nothing has touched is not resident, and opening one costs one
/// entry until it is explicitly released.
#[test]
fn a_space_is_resident_only_once_something_has_opened_it() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = LexicalIndexes::new(
        Arc::new(TestDirs::at(dir.path())),
        8,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    );
    assert_eq!(indexes.resident(), 0);
    assert!(!indexes.is_resident(space(7)));
    indexes.get(space(7)).expect("open");
    assert_eq!(indexes.resident(), 1);
    assert!(indexes.is_resident(space(7)));
    assert!(indexes.release(space(7)));
    assert_eq!(indexes.resident(), 0);
}

/// The resident set never exceeds its cap, however many spaces are
/// touched; the least recently used space is closed and can reopen later.
#[test]
fn the_resident_set_never_exceeds_its_cap() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = LexicalIndexes::new(
        Arc::new(TestDirs::at(dir.path())),
        2,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    );
    for raw in 1..=6 {
        indexes.get(space(raw)).expect("open");
        assert!(indexes.resident() <= 2);
    }
    assert_eq!(indexes.resident(), 2);
    assert!(indexes.is_resident(space(6)));
    assert!(!indexes.is_resident(space(1)));
}

/// The least recently used space is the one closed, not the least
/// recently opened.
#[test]
fn the_cap_closes_the_least_recently_used_space() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = LexicalIndexes::new(
        Arc::new(TestDirs::at(dir.path())),
        2,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    );
    indexes.get(space(1)).expect("open one");
    indexes.get(space(2)).expect("open two");
    indexes.get(space(1)).expect("touch one");
    indexes.get(space(3)).expect("open three");
    assert!(!indexes.is_resident(space(2)));
    assert!(indexes.is_resident(space(1)));
    assert!(indexes.is_resident(space(3)));
}

/// The writer pool refuses rather than allocating past its total, and a
/// permit returns to the pool when it is dropped.
#[test]
fn the_writer_pool_refuses_rather_than_allocating_past_its_total() {
    let permits = WriterPermits::new(
        2,
        std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
    );
    let first = permits.try_acquire().expect("first permit");
    let second = permits.try_acquire().expect("second permit");
    assert_eq!(permits.available(), 0);
    assert!(permits.try_acquire().is_none());
    drop(first);
    assert_eq!(permits.available(), 1);
    let clone = permits.clone();
    let third = clone.try_acquire().expect("reused permit");
    assert_eq!(permits.available(), 0);
    drop(second);
    drop(third);
}

/// Two spaces resolve to two different sets of open indexes, and each
/// handle knows which space it serves; repeated access uses the cache.
#[test]
fn each_space_gets_its_own_open_indexes() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = LexicalIndexes::new(
        Arc::new(TestDirs::at(dir.path())),
        8,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    );
    let one = indexes.get(space(1)).expect("open one");
    let two = indexes.get(space(2)).expect("open two");
    assert!(!Arc::ptr_eq(&one, &two));
    assert_eq!(one.space, space(1));
    assert_eq!(two.space, space(2));
    assert_eq!(one.memory_text.space, space(1));
    assert_eq!(two.memory_text.space, space(2));
    assert_eq!(one.statements.space, space(1));
    assert_eq!(two.statements.space, space(2));
    assert!(Arc::ptr_eq(
        &one,
        &indexes.get(space(1)).expect("cached one")
    ));
}

/// A rebuilt space replaces only its own entry, leaving another
/// space's cached lexical bundle untouched.
#[test]
fn replacing_one_space_leaves_another_spaces_entry_alone() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = LexicalIndexes::new(
        Arc::new(TestDirs::at(dir.path())),
        8,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    );
    let one = indexes.get(space(1)).expect("open one");
    let two = indexes.get(space(2)).expect("open two");
    indexes.open_with_status(space(1)).expect("republish one");
    let one_again = indexes.get(space(1)).expect("get one");
    let two_again = indexes.get(space(2)).expect("get two");
    assert!(!Arc::ptr_eq(&one, &one_again));
    assert!(Arc::ptr_eq(&two, &two_again));
}

#[test]
fn open_completes_interrupted_swap_from_rebuild_dir() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let live = dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("a lexical directory");
    let rebuild = with_suffix(&live, REBUILD_SUFFIX);

    // Simulate a crash after live→`.backup` succeeded but before
    // `.rebuild`→live: live is absent, the completed replacement index sits in
    // `.rebuild`. (No `.backup` here — the backup data is irrelevant once the
    // newer complete rebuild exists.)
    build_completed_memory_index(&rebuild, "recovered payments doc");
    assert!(
        !live.exists(),
        "live must be absent to model the crash window"
    );

    let startup = SpaceLexical::open(&dirs, home()).expect("open");

    // The promoted index must be Ready AND carry the rebuilt doc — never a
    // fresh-empty one (invariant #7).
    assert!(matches!(startup.memory_status, IndexStatus::Ready));
    assert_eq!(
        num_docs(&startup.lexical.memory_text.index),
        1,
        "the completed rebuild must be promoted, not replaced by an empty index",
    );
    assert!(live.exists(), "live dir must exist after promotion");
    assert!(
        !rebuild.exists(),
        "the .rebuild scratch dir must be cleaned up"
    );
}

#[test]
fn open_restores_from_backup_dir_when_rebuild_absent() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let live = dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("a lexical directory");
    let backup = with_suffix(&live, BACKUP_SUFFIX);

    // Simulate a crash after live→`.backup` but before a complete `.rebuild`
    // existed (the replacement index never finished committing). The only complete
    // index is the backup data in `.backup`; open must restore it.
    build_completed_memory_index(&backup, "backup data doc");
    assert!(!live.exists());

    let startup = SpaceLexical::open(&dirs, home()).expect("open");

    assert!(matches!(startup.memory_status, IndexStatus::Ready));
    assert_eq!(
        num_docs(&startup.lexical.memory_text.index),
        1,
        "the backup index must be restored, not dropped for an empty one",
    );
    assert!(live.exists());
    assert!(
        !backup.exists(),
        "the .backup dir must be cleaned up after restore"
    );
}

#[test]
fn open_prefers_rebuild_over_backup_and_cleans_both() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let live = dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("a lexical directory");
    let rebuild = with_suffix(&live, REBUILD_SUFFIX);
    let backup = with_suffix(&live, BACKUP_SUFFIX);

    // Both siblings complete: the crash landed after live→`.backup` and after
    // `.rebuild` finished committing but before `.rebuild`→live. The newest
    // complete index (`.rebuild`) wins; both scratch dirs are cleaned up.
    build_completed_memory_index(&backup, "stale doc one two three");
    build_completed_memory_index(&rebuild, "fresh doc alpha beta gamma");
    assert!(!live.exists());

    let startup = SpaceLexical::open(&dirs, home()).expect("open");
    assert!(matches!(startup.memory_status, IndexStatus::Ready));
    assert_eq!(num_docs(&startup.lexical.memory_text.index), 1);
    assert!(live.exists());
    assert!(!rebuild.exists());
    assert!(!backup.exists());

    // Confirm it's the rebuild's content, not the backup.
    let index = &startup.lexical.memory_text.index;
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    let text = index.schema().get_field("text").expect("text");
    let reader = index.reader().expect("reader");
    let searcher = reader.searcher();
    let qp = tantivy::query::QueryParser::for_index(index, vec![text]);
    let q = qp.parse_query("alpha").expect("parse");
    let hits = searcher
        .search(
            &q,
            &tantivy::collector::TopDocs::with_limit(10).order_by_score(),
        )
        .expect("search");
    assert_eq!(hits.len(), 1, "promoted index must be the .rebuild content");
}

#[test]
fn open_preserves_incomplete_rebuild_and_creates_fresh() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let live = dirs
        .dir(home(), LexicalScope::MemoryText)
        .expect("a lexical directory");
    let rebuild = with_suffix(&live, REBUILD_SUFFIX);

    // A `.rebuild` created but never finally committed: tantivy wrote a
    // meta.json at creation but no brain payload. This is an in-progress
    // rebuild, not a completed one — it must NOT be promoted.
    fs::create_dir_all(&rebuild).expect("mkdir rebuild");
    let index =
        super::create_fresh(memory_admission(&rebuild), memory_text_schema()).expect("create");
    drop(index);
    let rebuild_meta = rebuild.join("meta.json");
    let staged_meta = fs::read(&rebuild_meta).expect("staged metadata");
    assert!(!live.exists());

    let startup = SpaceLexical::open(&dirs, home()).expect("open");
    // The space asks to be rebuilt from rows and preserves the incomplete sibling.
    assert!(matches!(
        startup.memory_status,
        IndexStatus::NeedsRebuild {
            reason: RebuildReason::FreshDirectory
        }
    ));
    assert_eq!(num_docs(&startup.lexical.memory_text.index), 0);
    assert!(live.exists());
    assert_eq!(
        fs::read(rebuild_meta).expect("staged metadata"),
        staged_meta
    );
}

// ---------------------------------------------------------------------------
// Commit-generation counter — the signal the retriever uses to skip redundant
// reloads. The indexer bumps it after each commit; a clone (the indexer holds
// one, the retriever reads the shard's) must share the same value.
// ---------------------------------------------------------------------------

#[test]
fn commit_generation_starts_at_zero_and_is_shared_across_clones() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let shard = SpaceLexical::open(&dirs, home()).expect("open").lexical;

    assert_eq!(shard.memory_text.commit_generation(), 0, "starts at 0");
    assert_eq!(shard.statements.commit_generation(), 0, "starts at 0");

    // The indexer works through a clone of the handle; the retriever reads the
    // shard's own handle. A bump on the clone must be visible on the original.
    let indexer_handle = shard.memory_text.clone();
    indexer_handle.bump_commit_generation();
    assert_eq!(indexer_handle.commit_generation(), 1);
    assert_eq!(
        shard.memory_text.commit_generation(),
        1,
        "clones share one counter",
    );

    // Each index scope carries its own counter — a memory commit must not
    // make the statements reader think it needs to reload.
    assert_eq!(
        shard.statements.commit_generation(),
        0,
        "per-scope counters are independent",
    );

    // The bare counter handle the drain loop keeps bumps the same value.
    let counter = indexer_handle.commit_generation_counter();
    counter.fetch_add(1, std::sync::atomic::Ordering::Release);
    assert_eq!(shard.memory_text.commit_generation(), 2);
}

// ---------------------------------------------------------------------------
// Generation withdrawal during an open.
// ---------------------------------------------------------------------------

/// Lexical placement that withdraws one generation from the registry while an
/// open of `trigger` is admitting its scopes, the window between an open's
/// start and its insert.
#[derive(Debug)]
pub struct WithdrawDuringOpen {
    inner: TestDirs,
    trigger: SpaceAddress,
    withdrawn: SpaceAddress,
    remaining: std::sync::atomic::AtomicUsize,
    registry: std::sync::OnceLock<std::sync::Weak<LexicalIndexes>>,
}

impl WithdrawDuringOpen {
    /// A registry over `root` whose next `times` opens of `trigger` each see
    /// `withdrawn`'s generation withdrawn mid-open.
    pub fn registry(
        root: &Path,
        trigger: SpaceAddress,
        withdrawn: SpaceAddress,
        times: usize,
    ) -> (Arc<LexicalIndexes>, Arc<Self>) {
        let dirs = Arc::new(Self {
            inner: TestDirs::at(root),
            trigger,
            withdrawn,
            remaining: std::sync::atomic::AtomicUsize::new(0),
            registry: std::sync::OnceLock::new(),
        });
        let indexes = Arc::new(LexicalIndexes::new(
            Arc::clone(&dirs) as Arc<dyn LexicalDirs>,
            8,
            WriterPermits::new(
                4,
                std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
            ),
        ));
        dirs.registry
            .set(Arc::downgrade(&indexes))
            .expect("registry is set once");
        dirs.arm(times);
        (indexes, dirs)
    }

    /// Withdraw on each of the next `times` opens of the trigger space.
    pub fn arm(&self, times: usize) {
        self.remaining
            .store(times, std::sync::atomic::Ordering::SeqCst);
    }

    fn take_one(&self) -> bool {
        let mut left = self.remaining.load(std::sync::atomic::Ordering::SeqCst);
        while left > 0 {
            match self.remaining.compare_exchange(
                left,
                left - 1,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(now) => left = now,
            }
        }
        false
    }

    /// How many armed withdrawals have not fired.
    pub fn remaining(&self) -> usize {
        self.remaining.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl LexicalDirs for WithdrawDuringOpen {
    fn dir(
        &self,
        space: SpaceAddress,
        scope: LexicalScope,
    ) -> Result<PathBuf, super::LexicalOpenError> {
        self.inner.dir(space, scope)
    }

    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<crate::LexicalGenerationIdentity>, super::LexicalOpenError> {
        self.inner.generation(space)
    }

    fn admit(
        &self,
        space: SpaceAddress,
        identity: crate::LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<super::KeyedLexicalDirectory, super::LexicalOpenError> {
        let fire = space == self.trigger && scope == LexicalScope::MemoryText && self.take_one();
        if fire {
            let withdrawn = self
                .inner
                .generation(self.withdrawn)?
                .expect("fixture generation");
            if let Some(indexes) = self.registry.get().and_then(std::sync::Weak::upgrade) {
                indexes.withdraw_generation(self.withdrawn, withdrawn);
            }
        }
        self.inner.admit(space, identity, scope)
    }
}

/// A cold space opens on the first try while another space's generation is
/// withdrawn during that open: a withdrawal refuses only opens of the
/// generation it names.
#[test]
fn a_cold_open_succeeds_while_another_spaces_generation_is_withdrawn() {
    let dir = TempDir::new().expect("tempdir");
    let (indexes, dirs) = WithdrawDuringOpen::registry(dir.path(), space(1), space(2), 1);
    let resident_two = indexes.get(space(2));
    assert_eq!(dirs.remaining(), 1, "opening the other space fires nothing");
    resident_two.expect("open two");

    let one = indexes.get(space(1)).expect("cold open of one");
    assert_eq!(dirs.remaining(), 0, "the withdrawal fired during the open");
    assert_eq!(one.space, space(1));
    assert!(indexes.is_resident(space(1)));
    assert!(
        !indexes.is_resident(space(2)),
        "the withdrawn generation left the resident set"
    );
}

/// An open whose own generation is withdrawn before it is inserted is
/// refused as withdrawn, caches nothing, and the next open succeeds.
#[test]
fn an_open_racing_its_own_generations_withdrawal_is_refused_then_reopens() {
    let dir = TempDir::new().expect("tempdir");
    let (indexes, dirs) = WithdrawDuringOpen::registry(dir.path(), space(1), space(1), 1);
    let refused = indexes.get(space(1));
    assert!(
        matches!(refused, Err(super::LexicalOpenError::Withdrawn { space: refused }) if refused == space(1)),
        "{refused:?}"
    );
    assert!(!indexes.is_resident(space(1)));
    assert_eq!(dirs.remaining(), 0);
    let reopened = indexes.get(space(1)).expect("reopen after the withdrawal");
    assert!(indexes.is_resident(space(1)));
    assert!(indexes.owns(&reopened));
}

/// Concurrent opens of distinct cold spaces all succeed while generations of
/// other spaces are withdrawn throughout.
#[test]
fn concurrent_cold_opens_survive_unrelated_withdrawals() {
    let dir = TempDir::new().expect("tempdir");
    let indexes = Arc::new(LexicalIndexes::new(
        Arc::new(TestDirs::at(dir.path())),
        64,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    ));
    let dirs = TestDirs::at(dir.path());
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let withdrawer = {
        let indexes = Arc::clone(&indexes);
        let stop = Arc::clone(&stop);
        let others: Vec<_> = (100..110)
            .map(|raw| (space(raw), dirs.generation(space(raw)).unwrap().unwrap()))
            .collect();
        std::thread::spawn(move || {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                for (other, identity) in &others {
                    indexes.withdraw_generation(*other, *identity);
                }
            }
        })
    };
    let openers: Vec<_> = (1..=16)
        .map(|raw| {
            let indexes = Arc::clone(&indexes);
            std::thread::spawn(move || indexes.get(space(raw)).map(|lexical| lexical.space))
        })
        .collect();
    for (raw, opener) in (1..=16).zip(openers) {
        let opened = opener.join().expect("opener thread");
        assert_eq!(opened.expect("first-try cold open"), space(raw));
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    withdrawer.join().expect("withdrawer thread");
}
