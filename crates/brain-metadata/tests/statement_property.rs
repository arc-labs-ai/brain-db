//! Property test: `statement_create` round-trips a freshly-built
//! `Statement` through redb so `statement_get` returns the exact
//! same value-shape.
//!
//! The proptest fuzzes the dimensions that the storage row
//! actually encodes: kind, confidence, optional timestamps, and
//! object value flavors (Text / Integer / Float / Bool / UnixNanos
//! / Blob). The `subject` and `predicate` are fixed per case — we
//! only assert that what goes in comes out, not that arbitrary
//! references resolve.

use brain_core::{
    Entity, EvidenceEntry, EvidenceRef, Polarity, Statement, StatementObject, StatementValue,
    SubjectRef, TrustTier, WriterChannel,
};
use brain_core::{
    EntityId, EntityTypeId, ExtractorId, MemoryId, SessionId, StatementId, StatementKind,
};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::{statement_create, statement_get};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::DeclScope;
use brain_metadata::MetadataDb;
use brain_metadata::RowScope;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use redb::ReadableDatabase;

const T0: u64 = 1_700_000_000_000_000_000;

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let md = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, md)
}

/// Create the statement subject and a resident evidence memory with its scope membership.
fn put_subject(db: &redb::Database) -> (EntityId, MemoryId) {
    let id = EntityId::new();
    let memory_id = MemoryId::pack(1, SessionId::DEFAULT.into(), 0);
    let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
    let wtxn = db.begin_write().unwrap();
    let memory = MemoryMetadata::new_active(
        memory_id,
        scope.namespace_id.into(),
        scope.space_id_bytes.into(),
        SessionId::DEFAULT,
        memory_id.slot(),
        memory_id.version(),
        None,
        TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        T0,
    );
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        memories.insert(&memory_id.to_be_bytes(), &memory).unwrap();
    }
    memory_scope_index_put(
        &wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        memory_id.to_be_bytes(),
    )
    .unwrap();
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope,
        &Entity::new_active(id, EntityTypeId(1), "anchor".into(), "anchor".into(), T0),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        brain_core::SessionId::DEFAULT,
        memory_id,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    (id, memory_id)
}

// ---------------------------------------------------------------------------
// Generators.
// ---------------------------------------------------------------------------

fn arb_kind() -> impl Strategy<Value = StatementKind> {
    // Generate only Fact and Event — Preference would auto-supersede
    // the prior current row for the same (subject, predicate), which
    // is a separate code path tested in unit tests of statement_ops.
    prop_oneof![Just(StatementKind::Fact), Just(StatementKind::Event)]
}

fn arb_text() -> impl Strategy<Value = String> {
    "[ -~]{0,32}".prop_map(String::from)
}

fn arb_value() -> impl Strategy<Value = StatementValue> {
    prop_oneof![
        arb_text().prop_map(StatementValue::Text),
        any::<i64>().prop_map(StatementValue::Integer),
        any::<f64>()
            .prop_filter("no NaN — eq compare", |f| !f.is_nan())
            .prop_map(StatementValue::Float),
        any::<bool>().prop_map(StatementValue::Bool),
        any::<u64>().prop_map(StatementValue::UnixNanos),
        proptest::collection::vec(any::<u8>(), 0..=64).prop_map(StatementValue::Blob),
    ]
}

fn arb_confidence() -> impl Strategy<Value = f32> {
    // [0, 1] non-NaN — validate_statement_shape rejects anything else.
    (0.0f32..=1.0).prop_filter("non-NaN", |f| !f.is_nan())
}

fn arb_timestamp_pair() -> impl Strategy<Value = (Option<u64>, Option<u64>)> {
    // (valid_from, valid_to). When both are Some, valid_from < valid_to.
    prop_oneof![
        Just((None, None)),
        any::<u64>().prop_map(|t| (Some(t), None)),
        (1u64..1_000_000_000_000)
            .prop_flat_map(|from| (Just(from), (from + 1..=u64::MAX)))
            .prop_map(|(from, to)| (Some(from), Some(to))),
    ]
}

// ---------------------------------------------------------------------------
// Property: every legal Statement round-trips.
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 64,
        .. ProptestConfig::default()
    })]

    #[test]
    fn statement_create_roundtrips_through_get(
        kind in arb_kind(),
        value in arb_value(),
        confidence in arb_confidence(),
        (valid_from, valid_to) in arb_timestamp_pair(),
        event_at in any::<u64>(),
        extracted_at in 1u64..=u64::from(u32::MAX),
    ) {
        statement_round_trips(kind, value, confidence, (valid_from, valid_to), event_at, extracted_at)?;
    }
}

/// A statement written with these fields reads back with every persisted
/// field unchanged, confidence within one milli.
fn statement_round_trips(
    kind: StatementKind,
    value: StatementValue,
    confidence: f32,
    (valid_from, valid_to): (Option<u64>, Option<u64>),
    event_at: u64,
    extracted_at: u64,
) -> Result<(), TestCaseError> {
    let (_dir, md) = open_db();
    let db = md.db();
    let (subject, memory_id) = put_subject(db);

    // Intern a predicate for this case so the storage layer's
    // predicate_get check finds something.
    let pid = {
        let wtxn = db.begin_write().unwrap();
        let pid = predicate_intern_or_get(&wtxn, DeclScope::base("test"), "rel", 0, T0).unwrap();
        wtxn.commit().unwrap();
        pid
    };

    let sid = StatementId::new();
    // confidence_milli=0 marks "no per-evidence metadata",
    // suppressing the noisy-OR aggregation path so the
    // statement's explicit `confidence` survives the write.
    let evidence_entry = EvidenceEntry {
        memory_id,
        source_group: brain_core::SourceGroup::from_group_id(1),
        confidence_milli: 0,
        timestamp_unix_nanos: 0,
        extractor_id: ExtractorId::default(),
    };
    let mut stmt = Statement::new_root(
        sid,
        kind,
        SubjectRef::Entity(subject),
        pid,
        StatementObject::Value(value),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        confidence,
        EvidenceRef::inline_from_slice(&[evidence_entry]),
        ExtractorId::default(),
        extracted_at,
        1,
    );
    // Events are point-in-time and MUST NOT carry validity intervals;
    // only Facts do. `event_at` is Event-exclusive.
    if kind == StatementKind::Event {
        stmt.valid_from_unix_nanos = None;
        stmt.valid_to_unix_nanos = None;
        stmt.event_at_unix_nanos = Some(event_at.max(1));
    } else {
        stmt.valid_from_unix_nanos = valid_from;
        stmt.valid_to_unix_nanos = valid_to;
        stmt.event_at_unix_nanos = None;
    }

    // Write inside a wtxn and commit.
    {
        let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
        let written = statement_create(
            &wtxn,
            RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]),
            brain_core::SessionId::DEFAULT,
            &stmt,
            T0,
        )
        .expect("create");
        prop_assert_eq!(written, sid);
        wtxn.commit().unwrap();
    }

    // Read back and check every persisted field.
    let rtxn = db.begin_read().unwrap();
    let got = statement_get(&rtxn, sid).expect("get").expect("row exists");
    prop_assert_eq!(got.id, stmt.id);
    prop_assert_eq!(got.kind, stmt.kind);
    prop_assert_eq!(got.subject, stmt.subject);
    prop_assert_eq!(got.predicate, stmt.predicate);
    prop_assert_eq!(&got.object, &stmt.object);
    // Confidence is stored as `confidence_milli` (u16 * 1000); the
    // round-trip is lossy up to one milli, so allow that slack.
    prop_assert!(
        (got.confidence - stmt.confidence).abs() <= 1.0 / 1000.0 + f32::EPSILON,
        "confidence drift: stored={}, recovered={}",
        stmt.confidence,
        got.confidence,
    );
    prop_assert_eq!(got.extractor_id, stmt.extractor_id);
    prop_assert_eq!(got.extracted_at_unix_nanos, stmt.extracted_at_unix_nanos);
    prop_assert_eq!(got.schema_version, stmt.schema_version);
    prop_assert_eq!(got.valid_from_unix_nanos, stmt.valid_from_unix_nanos);
    prop_assert_eq!(got.valid_to_unix_nanos, stmt.valid_to_unix_nanos);
    prop_assert_eq!(got.event_at_unix_nanos, stmt.event_at_unix_nanos);
    prop_assert_eq!(got.version, stmt.version);
    prop_assert_eq!(got.superseded_by, stmt.superseded_by);
    prop_assert_eq!(got.supersedes, stmt.supersedes);
    prop_assert_eq!(got.chain_root, stmt.chain_root);
    prop_assert_eq!(got.tombstoned, stmt.tombstoned);
    Ok(())
}

/// The emptiest legal Fact: empty text, zero confidence, no validity
/// interval, and the earliest extraction time the store accepts.
#[test]
fn an_empty_text_fact_with_zero_confidence_round_trips() {
    statement_round_trips(
        StatementKind::Fact,
        StatementValue::Text(String::new()),
        0.0,
        (None, None),
        0,
        1,
    )
    .unwrap();
}

// ---------------------------------------------------------------------------
// Bookend: a single static case so a regression that breaks the
// generator doesn't silently turn the proptest into a no-op.
// ---------------------------------------------------------------------------

#[test]
fn known_text_value_roundtrips() {
    let (_dir, md) = open_db();
    let db = md.db();
    let (subject, memory_id) = put_subject(db);

    let pid = {
        let wtxn = db.begin_write().unwrap();
        let pid = predicate_intern_or_get(&wtxn, DeclScope::base("test"), "rel", 0, T0).unwrap();
        wtxn.commit().unwrap();
        pid
    };

    let sid = StatementId::new();
    let evidence_entry = EvidenceEntry::from_parts(
        memory_id,
        brain_core::SourceGroup::from_group_id(1),
        1.0,
        0,
        ExtractorId::default(),
    );
    let stmt = Statement::new_root(
        sid,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        pid,
        StatementObject::Value(StatementValue::Text("hello world".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.875,
        EvidenceRef::inline_from_slice(&[evidence_entry]),
        ExtractorId::default(),
        T0,
        1,
    );
    {
        let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
        statement_create(
            &wtxn,
            RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]),
            brain_core::SessionId::DEFAULT,
            &stmt,
            T0,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }
    let rtxn = db.begin_read().unwrap();
    let got = statement_get(&rtxn, sid).unwrap().unwrap();
    assert_eq!(got.object, stmt.object);
    assert_eq!(got.id, stmt.id);
}

// ---------------------------------------------------------------------------
// Entity fixtures.
//
// An entity is created BY a mention: the identity row carries only the
// name tag, and the spelling is sealed under the writing subject's data
// key. A fixture therefore needs a key source and a contributing
// subject, even when all it wants is for an entity to exist.
