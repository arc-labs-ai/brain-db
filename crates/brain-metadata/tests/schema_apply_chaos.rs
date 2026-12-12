//! Atomicity / chaos coverage for the `SCHEMA_UPLOAD` write path.
//!
//! `schema_upload` performs three storage actions inside one redb
//! `WriteTransaction`:
//!
//! 1. Insert the version row into `SCHEMA_VERSIONS_TABLE`.
//! 2. Update the `(namespace → version)` pointer in
//!    `SCHEMA_ACTIVE_VERSIONS_TABLE`.
//! 3. Fan-out via `apply_schema_definitions` — predicate / relation
//!    type / entity type / extractor interns.
//!
//! If the caller's process were killed before commit, redb's WAL
//! semantics guarantee none of the three are observable. These tests
//! simulate that crash by dropping the `WriteTransaction` without
//! calling `commit()` after each phase. The DB is a raw `redb::Database`
//! (no `MetadataDb::open` seeding) so id allocation observations stay
//! deterministic.

use brain_core::{
    Entity, EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, SessionId,
    Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::schema::store::{schema_active, schema_get, schema_upload};
use brain_metadata::statement::{statement_create, statement_get};
use brain_metadata::tables::materialize_all_tables;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::predicate::{PredicateDefinition, PREDICATES_TABLE};
use brain_metadata::tables::schema_version::{SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE};
use brain_metadata::DeclScope;
use brain_metadata::{PredicateQnames, RowScope};
use brain_protocol::schema::{parse_schema, validate, ValidatedSchema};
use redb::{Database, ReadableDatabase, ReadableTable};

const T0: u64 = 1_700_000_000_000_000_000;

/// A resident source memory and its membership in the statement's scope.
fn seed_memory(wtxn: &redb::WriteTransaction, scope: RowScope) -> MemoryId {
    let memory = MemoryId::pack(1, SessionId::DEFAULT.into(), 0);
    let row = MemoryMetadata::new_active(
        memory,
        scope.namespace(),
        scope.space(),
        SessionId::DEFAULT,
        memory.slot(),
        memory.version(),
        None,
        brain_core::TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        T0,
    );
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        memories.insert(&memory.to_be_bytes(), &row).unwrap();
    }
    memory_scope_index_put(
        wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    )
    .unwrap();
    memory
}

/// A raw `redb::Database` with every table materialized but **no**
/// `MetadataDb::open` seeding — so schema/predicate id allocation stays
/// deterministic while the read paths see the same "tables always exist"
/// contract production guarantees (`MetadataDb::open`
/// → `materialize_all_tables`). Without materialization, a read after a
/// dropped (never-committed) upload would hit `TableDoesNotExist`, which
/// the read helpers deliberately don't paper over.
fn fresh_db(dir: &tempfile::TempDir) -> Database {
    let db = Database::create(dir.path().join("test.redb")).expect("create redb");
    let wtxn = db.begin_write().expect("begin_write");
    materialize_all_tables(&wtxn).expect("materialize tables");
    wtxn.commit().expect("commit materialize");
    db
}

fn validated_schema(src: &str) -> ValidatedSchema {
    let s = parse_schema(src).expect("parse");
    validate(&s).expect("validate")
}

fn initial_acme_schema() -> ValidatedSchema {
    validated_schema(
        "
        namespace acme
        define entity_type Person { attributes {} }
        define predicate prefers { kind: Preference object: Value<text> }
        ",
    )
}

fn extended_acme_schema() -> ValidatedSchema {
    // the extension keeps every the initial schema definition unchanged and adds a new one.
    // Matching constraints preserve each declaration's id while its
    // schema version advances, so statements written against it remain
    // valid. This schema is additive-only and mirrors
    // `schema_store::tests::extended_acme_schema`.
    validated_schema(
        "
        namespace acme
        define entity_type Person { attributes {} }
        define predicate prefers { kind: Preference object: Value<text> }
        define predicate dislikes { kind: Preference object: Value<text> }
        ",
    )
}

// ---------------------------------------------------------------------------
// All-or-nothing: dropping the txn before commit leaves the DB clean.
// ---------------------------------------------------------------------------

#[test]
fn dropped_txn_leaves_no_version_row_and_no_active_pointer() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);

    // An open-vocabulary `acme:prefers` row exists before the upload. The
    // upload would adopt that predicate; the abort must leave the row naming
    // it exactly as written.
    let sid = seed_open_vocab_statement(&db, "prefers");
    // Step 1: run schema_upload inside a wtxn, then drop without commit.
    {
        let wtxn = db.begin_write().unwrap();
        let v = schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0,
        )
        .expect("upload runs");
        assert_eq!(v, 1, "first upload allocates the initial schema in-txn");
        // Intentional: no commit. `wtxn` drops here.
    }

    // Step 2: a fresh read transaction sees no version row and no
    // active pointer.
    let rtxn = db.begin_read().unwrap();
    assert_eq!(
        schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
        None,
        "active pointer must not be observable post-drop",
    );
    assert!(
        schema_get(&rtxn, DeclScope::base("acme"), 1)
            .unwrap()
            .is_none(),
        "version row must not be observable post-drop",
    );

    // The underlying tables are either empty or never opened. Open
    // them read-only and confirm zero entries.
    if let Ok(t) = rtxn.open_table(SCHEMA_VERSIONS_TABLE) {
        assert_eq!(t.iter().unwrap().count(), 0, "no schema versions persisted");
    }
    if let Ok(t) = rtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE) {
        assert_eq!(t.iter().unwrap().count(), 0, "no active pointer persisted");
    }
    assert_statement_survives(&db, sid, "acme:prefers");
}

#[test]
fn dropped_txn_leaves_no_interned_predicates() {
    // `apply_schema_definitions` is the third of the three phases
    // inside schema_upload's write transaction — it interns each
    // predicate / relation-type the schema declares. If we abort
    // post-fan-out (before commit), the interns must vanish too.
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);

    {
        let wtxn = db.begin_write().unwrap();
        let v = schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0,
        )
        .unwrap();
        assert_eq!(v, 1);
        // Drop without commit.
    }

    // After drop, the predicate registry must NOT contain the
    // schema-declared `prefers` row. Round-trip-intern with an
    // open-vocabulary call on a fresh raw DB: id allocation starts
    // at 1.
    let wtxn = db.begin_write().unwrap();
    let id = predicate_intern_or_get(&wtxn, DeclScope::base("acme"), "prefers", 0, 0).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(
        id.raw(),
        1,
        "post-drop registry must be empty — first intern must allocate id=1",
    );

    // And the freshly interned row must have ImplicitFromWrite origin
    // (not SchemaDeclared) — proof the aborted upload didn't leak.
    let rtxn = db.begin_read().unwrap();
    let t = rtxn.open_table(PREDICATES_TABLE).unwrap();
    let row: PredicateDefinition = t.get(&id.raw()).unwrap().unwrap().value();
    assert!(
        !row.origin().is_schema_declared(),
        "aborted upload must not have left a SchemaDeclared row",
    );
}

// ---------------------------------------------------------------------------
// Replay safety: abort, retry — versions don't ghost-increment.
// ---------------------------------------------------------------------------

#[test]
fn replay_after_abort_applies_committed_schema() {
    // Simulates: operator runs SCHEMA_UPLOAD, server crashes pre-commit,
    // operator retries. Expected: the retry is the *first* committed
    // upload, lands as the initial schema, not the extension (no ghost increment from the aborted
    // attempt).
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);

    // An open-vocabulary `acme:prefers` row exists before any upload attempt.
    let sid = seed_open_vocab_statement(&db, "prefers");
    // Aborted attempt 1.
    {
        let wtxn = db.begin_write().unwrap();
        let _ = schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0,
        )
        .unwrap();
        // Drop.
    }
    // Aborted attempt 2.
    {
        let wtxn = db.begin_write().unwrap();
        let _ = schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0 + 1,
        )
        .unwrap();
        // Drop.
    }

    // Successful third attempt.
    {
        let wtxn = db.begin_write().unwrap();
        let v = schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0 + 2,
        )
        .unwrap();
        assert_eq!(v, 1, "first *committed* upload must be the initial schema");
        wtxn.commit().unwrap();
    }

    let rtxn = db.begin_read().unwrap();
    assert_eq!(
        schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
        Some(1)
    );
    assert!(schema_get(&rtxn, DeclScope::base("acme"), 1)
        .unwrap()
        .is_some());
    assert!(
        schema_get(&rtxn, DeclScope::base("acme"), 2)
            .unwrap()
            .is_none(),
        "no ghost the extension row from aborted attempts",
    );
    // Two aborted adoptions and one committed one: the pre-existing row still
    // names the predicate it was written with.
    assert_statement_survives(&db, sid, "acme:prefers");
}

#[test]
fn aborted_extension_preserves_active_schema() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);

    {
        let wtxn = db.begin_write().unwrap();
        schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    let sid = {
        let wtxn = brain_metadata::StatementWriteTransaction::begin(&db, None).unwrap();
        let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let subject = EntityId::new();
        entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &Entity::new_active(
                subject,
                EntityTypeId(1),
                "anchor".into(),
                "anchor".into(),
                T0,
            ),
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::from_raw(1),
            T0,
        )
        .unwrap();
        let pid =
            predicate_intern_or_get(&wtxn, DeclScope::base("acme"), "prefers", 0, T0).unwrap();
        let memory = seed_memory(&wtxn, scope);
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Preference,
            SubjectRef::Entity(subject),
            pid,
            StatementObject::Value(StatementValue::Text("hello".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                memory,
                brain_core::SourceGroup::from_group_id(1),
                1.0,
                0,
                ExtractorId::default(),
            )]),
            ExtractorId::default(),
            T0,
            0,
        );
        let sid = statement_create(&wtxn, scope, SessionId::DEFAULT, &statement, T0).unwrap();
        wtxn.commit().unwrap();
        sid
    };

    // Aborted the extension upload (additive: keeps the initial declarations, adds
    // `dislikes` — same shape as the existing `extended_acme_schema`
    // fixture in `schema_store::tests`). The in-txn call succeeds
    // (re-declaring `prefers` at a newer version with unchanged
    // constraints bumps the row in-place), but the txn is dropped
    // before commit — atomicity must ensure nothing persists.
    {
        let wtxn = db.begin_write().unwrap();
        let _ = schema_upload(
            &wtxn,
            &extended_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0 + 1,
        );
        // Drop without commit.
    }

    // Active pointer must still be the initial schema; the extension row must not exist.
    let rtxn = db.begin_read().unwrap();
    assert_eq!(
        schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
        Some(1)
    );
    assert!(schema_get(&rtxn, DeclScope::base("acme"), 2)
        .unwrap()
        .is_none());

    // The new predicate (`dislikes`) declared only in the aborted the extension
    // must not be visible in the predicate registry.
    let t = rtxn.open_table(PREDICATES_TABLE).unwrap();
    let mut seen_dislikes = false;
    for entry in t.iter().unwrap() {
        let (_, v) = entry.unwrap();
        let row = v.value();
        if row.namespace == "acme" && row.name == "dislikes" {
            seen_dislikes = true;
        }
    }
    assert!(
        !seen_dislikes,
        "aborted the extension upload must not have left a `dislikes` row",
    );

    // The the initial schema statement survives the aborted upload with its original predicate qname.
    let rtxn = db.begin_read().unwrap();
    let statement = statement_get(&rtxn, sid)
        .unwrap()
        .expect("the initial schema statement must survive the aborted the extension upload");
    let mut qnames = PredicateQnames::new();
    assert_eq!(
        qnames.resolve(&rtxn, statement.predicate),
        "acme:prefers",
        "the initial schema statement predicate must still resolve after the aborted the extension upload",
    );
}

// ---------------------------------------------------------------------------
// Multi-write inside one wtxn: all writes inside `schema_upload` plus
// caller's extra writes share one fate.
// ---------------------------------------------------------------------------

#[test]
fn caller_writes_share_atomicity_with_schema_upload() {
    // The atomicity guarantee extends to the caller's wtxn: any extra
    // writes the caller performs inside the same `WriteTransaction`
    // commit or roll back together with the schema upload.
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    // An open-vocabulary `acme:prefers` row exists before the upload.
    let sid = seed_open_vocab_statement(&db, "prefers");

    {
        let wtxn = db.begin_write().unwrap();
        schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0,
        )
        .unwrap();
        // Caller writes an unrelated predicate in the same txn.
        predicate_intern_or_get(&wtxn, DeclScope::base("other"), "noted", 0, T0).unwrap();
        // Drop without commit.
    }

    // Neither side-effect persists. The only surviving `acme` predicate is the
    // open-vocabulary row the seeded statement was written with, still
    // implicit — the upload's adoption of it rolled back with the rest.
    let rtxn = db.begin_read().unwrap();
    assert_eq!(schema_active(&rtxn, DeclScope::base("acme")).unwrap(), None);
    if let Ok(t) = rtxn.open_table(PREDICATES_TABLE) {
        for entry in t.iter().unwrap() {
            let (_, v) = entry.unwrap();
            let row = v.value();
            if row.namespace == "acme" {
                assert_eq!(
                    row.name, "prefers",
                    "only the pre-existing `acme` predicate may remain post-drop",
                );
                assert!(
                    !row.origin().is_schema_declared(),
                    "the aborted upload must not have adopted `acme:prefers`",
                );
                continue;
            }
            assert_ne!(
                row.namespace, "other",
                "no `other` predicates may remain post-drop",
            );
        }
    }
    assert_statement_survives(&db, sid, "acme:prefers");
}

// ---------------------------------------------------------------------------
// Committed upload IS observable — sanity bookend so a regression that
// drops every write (even committed ones) doesn't slip past the
// abort-only assertions above.
// ---------------------------------------------------------------------------

#[test]
fn committed_upload_is_fully_observable() {
    let dir = tempfile::tempdir().unwrap();
    let db = fresh_db(&dir);
    // An open-vocabulary `acme:prefers` row exists before the upload adopts
    // that predicate. Adoption keeps the predicate id stable.
    let sid = seed_open_vocab_statement(&db, "prefers");
    {
        let wtxn = db.begin_write().unwrap();
        let v = schema_upload(
            &wtxn,
            &initial_acme_schema(),
            brain_metadata::tables::scope::SPACE_BASE,
            T0,
        )
        .unwrap();
        assert_eq!(v, 1);
        wtxn.commit().unwrap();
    }
    let rtxn = db.begin_read().unwrap();
    assert_eq!(
        schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
        Some(1)
    );
    let row = schema_get(&rtxn, DeclScope::base("acme"), 1)
        .unwrap()
        .expect("row exists");
    assert_eq!(row.namespace, "acme");
    assert_eq!(row.version, 1);

    // The predicate registry now contains a SchemaDeclared `prefers`.
    let t = rtxn.open_table(PREDICATES_TABLE).unwrap();
    let mut found = false;
    for entry in t.iter().unwrap() {
        let (_, v) = entry.unwrap();
        let row = v.value();
        if row.namespace == "acme" && row.name == "prefers" {
            assert!(
                row.origin().is_schema_declared(),
                "committed upload must produce SchemaDeclared origin",
            );
            found = true;
        }
    }
    assert!(found, "committed `prefers` predicate must be observable");
    assert_statement_survives(&db, sid, "acme:prefers");
}
// ---------------------------------------------------------------------------
// Statement fixtures.
//
// These tests run on a raw redb database with no system schema seeded, so no
// entity type is registered and an entity subject cannot be written: an
// entity carries a declared type and the write is refused without one. The
// subject is the source memory instead — the shape the temporal-expressions
// extractor writes, and the one `statement_create` admits with no entity to
// check.
// ---------------------------------------------------------------------------
/// A committed statement under the open-vocabulary predicate `acme:<name>`,
/// interned at schema version 0 — the schemaless row an upload adopts, and
/// must leave readable and correctly named whether it commits or aborts.
fn seed_open_vocab_statement(db: &Database, name: &str) -> StatementId {
    let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
    let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
    let pid = predicate_intern_or_get(&wtxn, DeclScope::base("acme"), name, 0, T0).unwrap();
    let memory = seed_memory(&wtxn, scope);
    let statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Preference,
        SubjectRef::Memory(memory),
        pid,
        StatementObject::Value(StatementValue::Text("hello".into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Observed,
        brain_core::WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            memory,
            brain_core::SourceGroup::from_group_id(1),
            1.0,
            0,
            ExtractorId::default(),
        )]),
        ExtractorId::default(),
        T0,
        0,
    );
    let sid = statement_create(&wtxn, scope, SessionId::DEFAULT, &statement, T0).unwrap();
    wtxn.commit().unwrap();
    sid
}
/// A statement outlives a schema operation only if its row is still readable
/// AND its predicate still names the qname the row was written with. A row
/// left citing a predicate whose interning did not survive is corruption that
/// a presence check cannot see.
fn assert_statement_survives(db: &Database, sid: StatementId, qname: &str) {
    let rtxn = db.begin_read().unwrap();
    let row = statement_get(&rtxn, sid)
        .unwrap()
        .expect("statement survives the schema operation");
    let mut predicates = PredicateQnames::new();
    assert_eq!(
        predicates.resolve(&rtxn, row.predicate),
        qname,
        "statement predicate must still resolve to the qname it was written with",
    );
}
