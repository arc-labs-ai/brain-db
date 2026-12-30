//! Open references: an open entity is found by exactly the identity keys it
//! was registered under, in its own space, at any later time, and a lookup
//! reads only the rows of the key it asks for.

use std::time::{Duration, Instant};

use brain_core::EntityId;
use brain_metadata::open_reference::{
    keys_of, matching, purge_scope, register, retire, LateMatches, OpenReferenceError,
    OpenReferenceKey, OpenReferences, ReferenceKeyKind, Registered, Retired,
    MAX_KEYS_PER_OPEN_ENTITY, MAX_LATE_RESOLUTIONS_PER_KEY,
};
use brain_metadata::tables::open_reference::{
    OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE, OPEN_REFERENCE_KEYS_TABLE,
};
use brain_metadata::{InMemoryEntityKeys, MetadataDb, RowScope, TagGeneration};
use redb::ReadableTable;

const CLINIC: RowScope = RowScope {
    namespace_id: 7,
    space_id_bytes: [0x11; 16],
};
const LETTINGS: RowScope = RowScope {
    namespace_id: 7,
    space_id_bytes: [0x22; 16],
};
const OTHER_TENANT_CLINIC: RowScope = RowScope {
    namespace_id: 8,
    space_id_bytes: [0x11; 16],
};

/// Lookups timed per data size when measuring the cost of one lookup.
const TIMED_LOOKUPS: usize = 2_000;

fn keys() -> InMemoryEntityKeys {
    InMemoryEntityKeys::new([0x5A; 32])
}

fn open_db(dir: &tempfile::TempDir) -> MetadataDb {
    MetadataDb::open(dir.path().join("metadata.redb")).expect("open metadata")
}

fn entity(n: u32) -> EntityId {
    let mut bytes = [0u8; 16];
    bytes[12..].copy_from_slice(&n.to_be_bytes());
    bytes[0] = 0x0E;
    EntityId::from_bytes(bytes)
}

fn name(keys: &InMemoryEntityKeys, text: &str) -> OpenReferenceKey {
    OpenReferenceKey::name(keys, TagGeneration::FIRST, text)
        .unwrap()
        .expect("name key")
}

fn description(keys: &InMemoryEntityKeys, text: &str) -> OpenReferenceKey {
    OpenReferenceKey::description(keys, TagGeneration::FIRST, text)
        .unwrap()
        .expect("description key")
}

fn register_committed(
    db: &MetadataDb,
    scope: RowScope,
    open: EntityId,
    held: &[OpenReferenceKey],
) -> Registered {
    let txn = db.write_txn().unwrap();
    let registered = register(&txn, scope, open, held).unwrap();
    txn.commit().unwrap();
    registered
}

fn found(db: &MetadataDb, scope: RowScope, key: OpenReferenceKey) -> LateMatches {
    let rtxn = db.read_txn().unwrap();
    OpenReferences::open(&rtxn)
        .unwrap()
        .matching(scope, key, MAX_LATE_RESOLUTIONS_PER_KEY)
        .unwrap()
}

fn ids(matches: &LateMatches) -> Vec<[u8; 16]> {
    matches.entities().iter().map(|id| id.to_bytes()).collect()
}

/// Rows of `scope` in the forward and reverse tables.
fn rows_in(db: &MetadataDb, scope: RowScope) -> (usize, usize) {
    let rtxn = db.read_txn().unwrap();
    let own = |ns: u32, space: [u8; 16]| (ns, space) == (scope.namespace_id, scope.space_id_bytes);
    let forward = rtxn
        .open_table(OPEN_REFERENCE_KEYS_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .filter(|entry| {
            let (ns, space, ..) = entry.as_ref().unwrap().0.value();
            own(ns, space)
        })
        .count();
    let reverse = rtxn
        .open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .filter(|entry| {
            let (ns, space, ..) = entry.as_ref().unwrap().0.value();
            own(ns, space)
        })
        .count();
    (forward, reverse)
}

#[test]
fn an_open_entity_is_found_by_its_name_and_by_its_description_independently() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let cardiologist = entity(1);
    let held = [
        name(&keys, "Dr. Okafor"),
        description(&keys, "my cardiologist"),
    ];
    let registered = register_committed(&db, CLINIC, cardiologist, &held);
    assert_eq!(
        registered,
        Registered {
            added: 2,
            already_held: 0,
            opened: true,
        }
    );

    let by_name = found(&db, CLINIC, name(&keys, "dr.  OKAFOR"));
    assert_eq!(ids(&by_name), vec![cardiologist.to_bytes()]);
    assert!(!by_name.more());
    let by_description = found(&db, CLINIC, description(&keys, "My Cardiologist"));
    assert_eq!(ids(&by_description), vec![cardiologist.to_bytes()]);

    let unrelated = found(&db, CLINIC, name(&keys, "Ridgeway Lettings"));
    assert!(unrelated.entities().is_empty());
    assert_eq!(unrelated.rows_read(), 0);
}

#[test]
fn a_name_key_never_matches_a_description_lookup_of_the_same_words() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let landlord = entity(2);
    let on_call = entity(3);
    register_committed(&db, LETTINGS, landlord, &[name(&keys, "the landlord")]);
    register_committed(
        &db,
        LETTINGS,
        on_call,
        &[description(&keys, "the on-call engineer")],
    );

    assert!(found(&db, LETTINGS, description(&keys, "the landlord"))
        .entities()
        .is_empty());
    assert!(found(&db, LETTINGS, name(&keys, "the on-call engineer"))
        .entities()
        .is_empty());
    assert_eq!(
        ids(&found(&db, LETTINGS, name(&keys, "the landlord"))),
        vec![landlord.to_bytes()]
    );
}

#[test]
fn keys_in_one_space_or_namespace_are_invisible_to_every_other() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let key = description(&keys, "the payments-api owner");
    register_committed(&db, CLINIC, entity(4), &[key]);
    register_committed(&db, LETTINGS, entity(5), &[key]);

    assert_eq!(ids(&found(&db, CLINIC, key)), vec![entity(4).to_bytes()]);
    assert_eq!(ids(&found(&db, LETTINGS, key)), vec![entity(5).to_bytes()]);
    assert!(found(&db, OTHER_TENANT_CLINIC, key).entities().is_empty());

    let rtxn = db.read_txn().unwrap();
    let reader = OpenReferences::open(&rtxn).unwrap();
    assert!(reader
        .keys_of(OTHER_TENANT_CLINIC, entity(4))
        .unwrap()
        .is_empty());
    assert!(reader.keys_of(LETTINGS, entity(4)).unwrap().is_empty());
    assert_eq!(reader.keys_of(CLINIC, entity(4)).unwrap(), vec![key]);
}

#[test]
fn a_lookup_returns_at_most_its_bound_and_reports_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let key = description(&keys, "the night-shift nurse");
    let holders = u32::try_from(MAX_LATE_RESOLUTIONS_PER_KEY).unwrap() + 1;
    let txn = db.write_txn().unwrap();
    for n in 0..holders {
        register(&txn, CLINIC, entity(100 + n), &[key]).unwrap();
    }

    let exact = matching(&txn, CLINIC, key, MAX_LATE_RESOLUTIONS_PER_KEY + 1).unwrap();
    assert_eq!(exact.entities().len(), MAX_LATE_RESOLUTIONS_PER_KEY);
    assert!(
        exact.more(),
        "a bound past the maximum is held to the maximum"
    );

    let two = matching(&txn, CLINIC, key, 2).unwrap();
    assert_eq!(
        ids(&two),
        vec![entity(100).to_bytes(), entity(101).to_bytes()]
    );
    assert!(two.more());
    assert_eq!(two.rows_read(), 3);

    let none = matching(&txn, CLINIC, key, 0).unwrap();
    assert!(none.entities().is_empty());
    assert!(none.more());
    txn.commit().unwrap();

    let txn = db.write_txn().unwrap();
    assert_eq!(
        retire(&txn, CLINIC, entity(100 + holders - 1)).unwrap(),
        Retired::Keys(1)
    );
    let all = matching(&txn, CLINIC, key, MAX_LATE_RESOLUTIONS_PER_KEY).unwrap();
    assert_eq!(all.entities().len(), MAX_LATE_RESOLUTIONS_PER_KEY);
    assert!(!all.more(), "exactly the bound held is not an overflow");
    assert_eq!(all.rows_read(), MAX_LATE_RESOLUTIONS_PER_KEY);
    txn.commit().unwrap();
}

#[test]
fn retiring_an_open_entity_removes_every_key_and_its_reverse_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let tenant = entity(6);
    let neighbour = entity(7);
    let shared = description(&keys, "the tenant in flat 4");
    let held = [name(&keys, "Priya Shah"), shared];
    register_committed(&db, LETTINGS, tenant, &held);
    register_committed(&db, LETTINGS, neighbour, &[shared]);
    assert_eq!(rows_in(&db, LETTINGS), (3, 3));

    let txn = db.write_txn().unwrap();
    assert_eq!(retire(&txn, LETTINGS, tenant).unwrap(), Retired::Keys(2));
    assert!(keys_of(&txn, LETTINGS, tenant).unwrap().is_empty());
    txn.commit().unwrap();

    assert_eq!(rows_in(&db, LETTINGS), (1, 1));
    assert!(found(&db, LETTINGS, name(&keys, "Priya Shah"))
        .entities()
        .is_empty());
    assert_eq!(
        ids(&found(&db, LETTINGS, shared)),
        vec![neighbour.to_bytes()]
    );

    let txn = db.write_txn().unwrap();
    assert_eq!(
        retire(&txn, LETTINGS, tenant).unwrap(),
        Retired::NotRegistered
    );
    assert_eq!(
        retire(&txn, LETTINGS, entity(999)).unwrap(),
        Retired::NotRegistered
    );
    txn.commit().unwrap();
    assert_eq!(rows_in(&db, LETTINGS), (1, 1));
}

#[test]
fn registering_the_same_keys_again_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let service = entity(8);
    let held = [
        name(&keys, "payments-api"),
        description(&keys, "the billing service"),
    ];
    register_committed(&db, CLINIC, service, &held);
    let again = register_committed(&db, CLINIC, service, &[held[1], held[0], held[1]]);
    assert_eq!(
        again,
        Registered {
            added: 0,
            already_held: 2,
            opened: false,
        }
    );
    assert_eq!(rows_in(&db, CLINIC), (2, 2));

    let extended = register_committed(
        &db,
        CLINIC,
        service,
        &[held[0], name(&keys, "the payments service")],
    );
    assert_eq!(
        extended,
        Registered {
            added: 1,
            already_held: 1,
            opened: false,
        }
    );
    let txn = db.write_txn().unwrap();
    let mut stored = keys_of(&txn, CLINIC, service).unwrap();
    stored.sort();
    let mut expected = vec![held[0], held[1], name(&keys, "the payments service")];
    expected.sort();
    assert_eq!(stored, expected);
    assert!(stored
        .iter()
        .any(|key| key.kind() == ReferenceKeyKind::Description));
    txn.abort().unwrap();
}

#[test]
fn a_registration_past_the_key_limit_is_refused_whole() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let ward = entity(9);
    let too_many: Vec<_> = (0..=MAX_KEYS_PER_OPEN_ENTITY)
        .map(|n| name(&keys, &format!("ward {n} sister")))
        .collect();
    let txn = db.write_txn().unwrap();
    let refused = register(&txn, CLINIC, ward, &too_many);
    assert!(matches!(
        refused,
        Err(OpenReferenceError::TooManyKeys { held }) if held == MAX_KEYS_PER_OPEN_ENTITY + 1
    ));
    assert!(keys_of(&txn, CLINIC, ward).unwrap().is_empty());
    let at_limit = register(&txn, CLINIC, ward, &too_many[..MAX_KEYS_PER_OPEN_ENTITY]).unwrap();
    assert_eq!(at_limit.added, MAX_KEYS_PER_OPEN_ENTITY);
    assert!(matches!(
        register(&txn, CLINIC, ward, &too_many[MAX_KEYS_PER_OPEN_ENTITY..]),
        Err(OpenReferenceError::TooManyKeys { .. })
    ));
    assert_eq!(
        keys_of(&txn, CLINIC, ward).unwrap().len(),
        MAX_KEYS_PER_OPEN_ENTITY
    );
    txn.abort().unwrap();
}

#[test]
fn open_references_survive_reopening_the_store() {
    let dir = tempfile::tempdir().unwrap();
    let keys = keys();
    let contractor = entity(10);
    let key = description(&keys, "the roofing contractor");
    {
        let db = open_db(&dir);
        register_committed(&db, LETTINGS, contractor, &[key]);
    }
    let db = open_db(&dir);
    assert_eq!(ids(&found(&db, LETTINGS, key)), vec![contractor.to_bytes()]);
    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        OpenReferences::open(&rtxn)
            .unwrap()
            .keys_of(LETTINGS, contractor)
            .unwrap(),
        vec![key]
    );
}

#[test]
fn a_space_purge_removes_only_that_spaces_open_references() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let key = name(&keys, "Ridgeway clinic");
    register_committed(
        &db,
        CLINIC,
        entity(11),
        &[key, description(&keys, "the clinic")],
    );
    register_committed(&db, OTHER_TENANT_CLINIC, entity(12), &[key]);

    let txn = db.write_txn().unwrap();
    assert_eq!(purge_scope(&txn, CLINIC).unwrap(), 4);
    txn.commit().unwrap();

    assert_eq!(rows_in(&db, CLINIC), (0, 0));
    assert_eq!(rows_in(&db, OTHER_TENANT_CLINIC), (1, 1));
}

/// Registers `unrelated` open entities with keys of their own, plus three
/// holders of one target key, and measures lookups of the target key.
fn measure_lookups(unrelated: u32) -> (usize, Duration, Duration) {
    let dir = tempfile::tempdir().unwrap();
    let db = open_db(&dir);
    let keys = keys();
    let txn = db.write_txn().unwrap();
    for n in 0..unrelated {
        let held = [
            name(&keys, &format!("patient {n}")),
            description(&keys, &format!("the tenant of unit {n}")),
            description(&keys, &format!("the owner of service {n}")),
        ];
        register(&txn, CLINIC, entity(10_000 + n), &held).unwrap();
    }
    let target = description(&keys, "the radiologist on duty");
    for n in 0..3 {
        register(&txn, CLINIC, entity(1_000 + n), &[target]).unwrap();
    }
    txn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let reader = OpenReferences::open(&rtxn).unwrap();
    let mut rows_read = 0;
    let mut timings = Vec::with_capacity(TIMED_LOOKUPS);
    for _ in 0..TIMED_LOOKUPS {
        let started = Instant::now();
        let matches = reader
            .matching(CLINIC, target, MAX_LATE_RESOLUTIONS_PER_KEY)
            .unwrap();
        timings.push(started.elapsed());
        assert_eq!(matches.entities().len(), 3);
        rows_read = matches.rows_read();
    }
    timings.sort();
    let p50 = timings[TIMED_LOOKUPS / 2];
    let p99 = timings[TIMED_LOOKUPS * 99 / 100];
    (rows_read, p50, p99)
}

#[test]
fn a_lookup_reads_only_the_rows_of_its_key_however_many_open_entities_exist() {
    let (small_rows, small_p50, small_p99) = measure_lookups(100);
    let (large_rows, large_p50, large_p99) = measure_lookups(10_000);
    println!(
        "open-reference lookup: 100 unrelated open entities -> rows_read={small_rows} \
         p50={small_p50:?} p99={small_p99:?}; 10000 unrelated -> rows_read={large_rows} \
         p50={large_p50:?} p99={large_p99:?}"
    );
    assert_eq!(small_rows, 3);
    assert_eq!(large_rows, 3);
}
