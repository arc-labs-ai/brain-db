//! Replay of `SpaceSchema` records: a synced change applies once at its LSN,
//! a conflicting repeat is corruption, and a pending repair only verifies.

use brain_metadata::space_schema::{
    apply_schema_activation, prepare_schema_activation, read_space_schema,
    read_space_schema_receipt, ActiveSpaceSchema, SchemaRebuildState, SchemaScan,
    SchemaSnapshotLimits, SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaOutcome,
    SpaceSchemaPreparation, SpaceSchemaReceipt, SpaceSchemaRequest,
};
use brain_metadata::system_schema::system_declarations;
use brain_protocol::schema::{parse_schema, validator::validate_composed};
use brain_storage::wal::payload::SpaceSchemaPayload;

use super::*;

const SCHEMA_REQUEST: RequestId = RequestId(uuid::Uuid::from_bytes([0x81; 16]));
const SCHEMA_LSN: Lsn = Lsn(2);

fn record(fixture: &Fixture, encode: &SpaceEncodePayload) -> SpaceSchemaPayload {
    let schema = parse_schema(
        r#"
namespace acme

define entity_type Person {}

define label_group terms {
    kind: Qualifier
    labels: [limit: "stated limit"]
}
define predicate role {
    kind: Attribute
    subject: Entity<acme:Person>
    object: Value<text>
    stateful: true
    volatile: true
}
"#,
    )
    .unwrap();
    let system = system_declarations().unwrap();
    let declarations = SpaceSchemaDecls::from_schema(
        validate_composed(&schema, system.schema().as_schema()).unwrap(),
    )
    .unwrap();
    let request = SpaceSchemaRequest::new(
        SpaceSchemaOrigin {
            identity: encode.identity(),
            namespace: fixture.namespace,
            request_id: SCHEMA_REQUEST,
            request_digest: [0x82; 32],
            at_unix_nanos: 60,
        },
        SpaceSchemaMode::Merge(declarations),
        1,
    )
    .unwrap();
    let (db, _pin) = seed_fixture_target(fixture, encode);
    let txn = db.statement_write_txn().unwrap();
    let SpaceSchemaPreparation::Ready(prepared) =
        prepare_schema_activation(&txn, &request, SchemaSnapshotLimits::EMBEDDED, Lsn(1)).unwrap()
    else {
        panic!("expected an uncommitted schema");
    };
    let record = prepared.into_record();
    let replayed = SpaceSchemaPayload::decode(&record.encode()).unwrap();
    let (digest, activation) = replayed.activation_record().unwrap();
    assert_eq!(digest, request.origin().request_digest);
    assert_eq!(activation.expected_version(), 1);
    assert_eq!(activation.effective_epoch(), 1);
    let scan = activation.rebuild().unwrap();
    assert_eq!(scan.upper(), fixture.memory());
    assert_eq!(scan.cutoff_lsn(), Lsn(1));
    replayed
}

fn with_request(
    record: &SpaceSchemaPayload,
    request_id: RequestId,
    digest: u8,
) -> SpaceSchemaPayload {
    let (_, activation) = record.activation_record().unwrap();
    SpaceSchemaPayload::new_activation(
        record.identity(),
        record.local_namespace(),
        request_id,
        record.at_unix_nanos(),
        [digest; 32],
        &activation,
    )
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

#[derive(Debug, PartialEq, Eq)]
struct SchemaState {
    overlay: Option<ActiveSpaceSchema>,
    receipt: Option<SpaceSchemaReceipt>,
    rebuild: Option<SchemaRebuildState>,
}

fn declared(fixture: &Fixture) -> SchemaState {
    let (pin, _, _) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    let identity = pin.identity();
    let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
    let txn = db.read_txn().unwrap();
    let scope = RowScope::from_bytes(fixture.namespace.raw(), <[u8; 16]>::from(identity.space()));
    SchemaState {
        overlay: read_space_schema(&txn, scope).unwrap(),
        receipt: read_space_schema_receipt(&txn, identity, fixture.namespace, SCHEMA_REQUEST)
            .unwrap(),
        rebuild: SchemaRebuildState::load_for_owner(&txn, identity, scope).unwrap(),
    }
}

#[test]
fn schema_replay_applies_an_uncommitted_record_once_at_boot() {
    let fixture = Fixture::new();
    let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    let record = record(&fixture, &encode);
    assert!(declared(&fixture).overlay.is_none());
    fixture.write_wal(vec![encode.wal_record(), record.wal_record()]);
    let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder)))
        .unwrap_or_else(|error| panic!("schema replay refused the boot: {error}"));
    drop(handle);
    joiner.join().unwrap();

    let committed = declared(&fixture);
    let (_, activation) = record.activation_record().unwrap();
    let overlay = committed.overlay.as_ref().unwrap();
    assert_eq!(overlay.version(), 1);
    let (name, group) = overlay.decls().label_groups().next().unwrap();
    assert_eq!(name.as_str(), "acme:terms");
    assert_eq!(group.labels[0].key, "limit");
    let receipt = committed.receipt.unwrap();
    assert_eq!(receipt.lsn(), SCHEMA_LSN);
    assert_eq!(
        receipt.schema_generation_id(),
        activation.schema_generation_id()
    );
    assert_eq!(receipt.effective_epoch(), activation.effective_epoch());
    assert_eq!(
        committed.rebuild.as_ref().unwrap().target(),
        activation.schema_generation_id()
    );
    replay(&fixture, None, SCHEMA_LSN, &record).unwrap();
    assert_eq!(declared(&fixture), committed);

    let (pin, _, _) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    let (db, _pin) = pin.open_clean_pinned(CACHE).unwrap();
    let outcome = apply_schema_activation(
        db.statement_write_txn().unwrap(),
        &record,
        SCHEMA_LSN,
        SchemaSnapshotLimits::EMBEDDED,
    )
    .unwrap();
    assert_eq!(outcome, SpaceSchemaOutcome::ExactRepeat { version: 1 });
}

#[test]
fn schema_replay_refuses_a_truncated_body_before_applying() {
    let fixture = Fixture::new();
    let encode = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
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
    let record = record(&fixture, &encode);
    replay(&fixture, None, SCHEMA_LSN, &record).unwrap();
    let applied = declared(&fixture);

    let conflicting = with_request(&record, SCHEMA_REQUEST, 0x83);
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
    let record = record(&fixture, &encode);
    replay(&fixture, None, SCHEMA_LSN, &record).unwrap();
    let committed = declared(&fixture);
    let (_, activation) = record.activation_record().unwrap();
    assert_eq!(
        committed.rebuild,
        Some(
            SchemaRebuildState::new(
                activation.schema_generation_id(),
                SchemaScan::Scanning {
                    upper: fixture.memory(),
                    cutoff_lsn: Lsn(1),
                    after: None,
                },
            )
            .unwrap(),
        )
    );
    let intent = record_intent(&fixture, SCHEMA_LSN);

    replay(&fixture, Some(intent), SCHEMA_LSN, &record).unwrap();
    assert_eq!(declared(&fixture), committed, "verification writes nothing");

    let unproven = with_request(&record, RequestId::from([0x84; 16]), 0x82);
    let refused = replay(&fixture, Some(intent), SCHEMA_LSN, &unproven).unwrap_err();
    assert!(
        matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
            if detail.starts_with("pending repair requires exact committed schema evidence")),
        "{refused:?}"
    );
}
