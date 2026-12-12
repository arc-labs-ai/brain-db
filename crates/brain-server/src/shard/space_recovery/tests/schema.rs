//! Replay of `SpaceSchema` records: a synced change applies once at its LSN,
//! a conflicting repeat is corruption, and a pending repair only verifies.

use brain_metadata::space_schema::{
    commit_space_schema, read_space_schema, read_space_schema_receipt, PredicateCardinality,
    PredicateDecl, QualifiedName, SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin,
    SpaceSchemaOutcome, SpaceSchemaRequest,
};
use brain_storage::wal::payload::SpaceSchemaPayload;

use super::*;

const SCHEMA_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([0x81; 16]));
const SCHEMA_LSN: Lsn = Lsn(2);

fn request(
    fixture: &Fixture,
    encode: &SpaceEncodePayload,
    request_id: RequestId,
    digest: u8,
) -> SpaceSchemaRequest {
    let role = PredicateDecl::new(
        QualifiedName::new("acme:role").unwrap(),
        PredicateCardinality::Single,
        true,
        None,
    )
    .unwrap();
    SpaceSchemaRequest::new(
        SpaceSchemaOrigin {
            identity: encode.identity(),
            namespace: fixture.namespace,
            request_id,
            request_digest: [digest; 32],
            at_unix_nanos: 60,
        },
        SpaceSchemaMode::Merge(SpaceSchemaDecls::new(Vec::new(), vec![role], Vec::new()).unwrap()),
        1,
    )
    .unwrap()
}

fn record(fixture: &Fixture, encode: &SpaceEncodePayload) -> SpaceSchemaPayload {
    request(fixture, encode, SCHEMA_REQUEST, 0x82)
        .to_record()
        .unwrap()
}

fn replay(
    fixture: &Fixture,
    pending: Option<SpaceRepairIntent>,
    lsn: Lsn,
    record: &SpaceSchemaPayload,
) -> Result<(), MetadataSinkError> {
    let shared = Arc::new(MetadataDb::open(fixture.layout.metadata_db()).unwrap());
    let stores = NamespaceStores::try_new(shared, &fixture.root.path().join("0")).unwrap();
    let recovery = SpaceRecovery::new(
        fixture.custody.clone(),
        pending.into_iter().collect(),
        REPAIR_CAPACITY,
    )
    .unwrap();
    recovery.apply_schema(&stores, lsn, record)
}

/// The space's active schema version and the request's receipt LSN.
fn declared(fixture: &Fixture) -> (Option<u32>, Option<Lsn>) {
    let (pin, _, _) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    let identity = pin.identity();
    let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::from_bytes(fixture.namespace.raw(), <[u8; 16]>::from(identity.space()));
    let version = read_space_schema(&txn, scope)
        .unwrap()
        .map(|active| active.version());
    let receipt = read_space_schema_receipt(&txn, identity, fixture.namespace, SCHEMA_REQUEST)
        .unwrap()
        .map(|receipt| receipt.lsn());
    (version, receipt)
}

#[test]
fn schema_replay_applies_an_uncommitted_record_once_at_boot() {
    let fixture = Fixture::new();
    let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    let record = record(&fixture, &encode);
    fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);
    let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
        .unwrap_or_else(|error| panic!("schema replay refused the boot: {error}"));
    drop(handle);
    joiner.join().unwrap();

    assert_eq!(declared(&fixture), (Some(1), Some(SCHEMA_LSN)));
    replay(&fixture, None, SCHEMA_LSN, &record).unwrap();
    assert_eq!(
        declared(&fixture),
        (Some(1), Some(SCHEMA_LSN)),
        "a second replay creates no version"
    );

    let (pin, _, _) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
    let outcome = commit_space_schema(
        db.statement_write_txn().unwrap(),
        &SpaceSchemaRequest::from_record(&record).unwrap(),
        Lsn(5),
    )
    .unwrap();
    assert_eq!(outcome, SpaceSchemaOutcome::ExactRepeat { version: 1 });
}

#[test]
fn schema_replay_refuses_a_truncated_body_before_applying() {
    let fixture = Fixture::new();
    let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    drop(seed_fixture_target(&fixture, &encode));
    let complete = record(&fixture, &encode);
    let truncated = SpaceSchemaPayload::new(
        complete.identity(),
        complete.local_namespace(),
        complete.request_id(),
        complete.at_unix_nanos(),
        complete.body()[..complete.body().len() - 1].to_vec(),
    )
    .unwrap();
    let baseline = declared(&fixture);

    assert!(matches!(
        replay(&fixture, None, SCHEMA_LSN, &truncated),
        Err(MetadataSinkError::Corruption(_))
    ));
    assert_eq!(declared(&fixture), baseline);
}

#[test]
fn schema_replay_conflicting_repeat_is_corruption() {
    let fixture = Fixture::new();
    let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    drop(seed_fixture_target(&fixture, &encode));
    replay(&fixture, None, SCHEMA_LSN, &record(&fixture, &encode)).unwrap();
    let applied = declared(&fixture);

    let conflicting = request(&fixture, &encode, SCHEMA_REQUEST, 0x83)
        .to_record()
        .unwrap();
    let refused = replay(&fixture, None, Lsn(3), &conflicting).unwrap_err();
    assert!(
        matches!(&refused, MetadataSinkError::Corruption(_)),
        "{refused:?}"
    );
    assert_eq!(declared(&fixture), applied, "a refusal declares nothing");
}

#[test]
fn schema_replay_verifies_pending_repair() {
    let fixture = Fixture::new();
    let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    drop(seed_fixture_target(&fixture, &encode));
    let record = record(&fixture, &encode);
    replay(&fixture, None, SCHEMA_LSN, &record).unwrap();
    let committed = declared(&fixture);
    let intent = record_intent(&fixture, SCHEMA_LSN);

    replay(&fixture, Some(intent), SCHEMA_LSN, &record).unwrap();
    assert_eq!(declared(&fixture), committed, "verification writes nothing");

    let unproven = request(&fixture, &encode, RequestId::from([0x84; 16]), 0x82)
        .to_record()
        .unwrap();
    let refused = replay(&fixture, Some(intent), SCHEMA_LSN, &unproven).unwrap_err();
    assert!(
        matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
            if detail.starts_with("pending repair requires exact committed schema evidence")),
        "{refused:?}"
    );
}
