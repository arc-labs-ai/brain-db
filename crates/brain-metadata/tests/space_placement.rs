//! Control repository fixtures on the workspace-pinned redb engine.

use redb::ReadableTable;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Barrier;

use brain_core::SpaceId;
use brain_metadata::{
    CreatePlacement, PlacementCorruption, PlacementError, PlacementState, RecordsEvidence,
    ReservePlacement, SpacePlacements,
};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use redb::{Database, ReadableDatabase, TableDefinition};
use tempfile::TempDir;
use uuid::Uuid;

const PLACEMENTS: TableDefinition<&[u8; 32], &[u8]> = TableDefinition::new("space_placements_v1");
const PENDING: TableDefinition<&[u8; 32], &[u8; 16]> = TableDefinition::new("space_pending_v1");

fn fixture() -> (TempDir, Database) {
    let directory = tempfile::tempdir().unwrap();
    let db = Database::create(directory.path().join("control.redb")).unwrap();
    (directory, db)
}

fn owner(db: &Database, namespace: u8, cap: u64) -> SpacePlacements<'_> {
    SpacePlacements::new(
        db,
        NamespaceUuid::from_bytes([namespace; 16]),
        NonZeroU64::new(cap).unwrap(),
    )
    .unwrap()
}

fn intent(namespace: u8, space: u8, generation: u8, request: u8, digest: u8) -> CreatePlacement {
    let identity = SpaceIdentity::new(
        NamespaceUuid::from_bytes([namespace; 16]),
        SpaceId(Uuid::from_bytes([space; 16])),
        Uuid::from_bytes([generation; 16]),
    )
    .unwrap();
    CreatePlacement::new(identity, [request; 16], [digest; 32], u64::from(generation))
}

fn evidence(inode: u64) -> RecordsEvidence {
    RecordsEvidence::new([99; 16], 3, inode).unwrap()
}

fn row_key(namespace: u8, space: u8) -> [u8; 32] {
    let mut key = [namespace; 32];
    key[16..].fill(space);
    key
}

#[test]
fn same_request_returns_original_reservation_and_changed_digest_refuses() {
    let (_directory, db) = fixture();
    let repo = owner(&db, 1, 2);
    repo.initialize().unwrap();
    let first = intent(1, 2, 3, 4, 5);
    let competing_generation = intent(1, 2, 6, 4, 5);
    let ReservePlacement::Reserved(reserved) = repo.reserve(first).unwrap() else {
        panic!("first request did not reserve")
    };
    assert_eq!(reserved.intent(), first);
    assert_eq!(reserved.state(), PlacementState::Reserved);
    assert_eq!(
        repo.reserve(competing_generation).unwrap(),
        ReservePlacement::Retry(reserved)
    );
    assert!(matches!(
        repo.reserve(intent(1, 2, 6, 4, 7)),
        Err(PlacementError::RequestConflict)
    ));
    assert_eq!(
        repo.reserve(intent(1, 2, 6, 8, 5)).unwrap(),
        ReservePlacement::Pending(reserved)
    );
    assert_eq!(
        repo.lookup(first.identity().space()).unwrap(),
        Some(reserved)
    );
    assert!(matches!(
        repo.activate(reserved),
        Err(PlacementError::NotPrepared)
    ));
}

#[test]
fn two_writer_contenders_get_one_winning_generation() {
    let (_directory, db) = fixture();
    owner(&db, 1, 2).initialize().unwrap();
    let first = intent(1, 2, 3, 4, 5);
    let second = intent(1, 2, 6, 7, 8);
    let barrier = Barrier::new(2);
    let outcomes = std::thread::scope(|threads| {
        let first = threads.spawn(|| {
            barrier.wait();
            owner(&db, 1, 2).reserve(first).unwrap()
        });
        let second = threads.spawn(|| {
            barrier.wait();
            owner(&db, 1, 2).reserve(second).unwrap()
        });
        (first.join().unwrap(), second.join().unwrap())
    });
    let actual = match outcomes {
        (ReservePlacement::Reserved(winner), ReservePlacement::Pending(observed))
        | (ReservePlacement::Pending(observed), ReservePlacement::Reserved(winner)) => {
            assert_eq!(winner, observed);
            winner
        }
        other => panic!("incorrect outcomes: {other:?}"),
    };
    assert_eq!(
        owner(&db, 1, 2).lookup(first.identity().space()).unwrap(),
        Some(actual)
    );
}

#[test]
fn namespace_and_exact_generation_fence_preparation_and_publication() {
    let (_directory, db) = fixture();
    let repo = owner(&db, 1, 2);
    repo.initialize().unwrap();
    let first = intent(1, 2, 3, 4, 5);
    repo.reserve(first).unwrap();
    assert!(matches!(
        repo.reserve(intent(2, 2, 3, 4, 5)),
        Err(PlacementError::Scope)
    ));
    assert!(matches!(
        repo.prepare(intent(1, 2, 6, 4, 5), evidence(7)),
        Err(PlacementError::StalePlacement)
    ));

    assert!(matches!(
        repo.prepare(first, evidence(7)),
        Err(PlacementError::NotInitializing)
    ));
    repo.attest_initializing(first, evidence(7)).unwrap();
    let prepared = repo.prepare(first, evidence(7)).unwrap();
    assert_eq!(prepared.state(), PlacementState::Prepared(evidence(7)));
    assert_eq!(repo.prepare(first, evidence(7)).unwrap(), prepared);
    assert!(matches!(
        repo.prepare(first, evidence(8)),
        Err(PlacementError::EvidenceConflict)
    ));
    assert!(matches!(
        owner(&db, 2, 2).activate(prepared),
        Err(PlacementError::Scope)
    ));

    let txn = db.begin_write().unwrap();
    txn.open_table(PLACEMENTS)
        .unwrap()
        .remove(&row_key(1, 2))
        .unwrap();
    txn.open_table(PENDING)
        .unwrap()
        .remove(&row_key(1, 2))
        .unwrap();
    txn.commit().unwrap();
    let replacement = intent(1, 2, 7, 8, 9);
    repo.reserve(replacement).unwrap();
    assert!(matches!(
        repo.activate(prepared),
        Err(PlacementError::StalePlacement)
    ));
    assert_eq!(
        repo.lookup(replacement.identity().space())
            .unwrap()
            .unwrap()
            .intent(),
        replacement
    );
}

#[test]
fn reopen_retains_pending_index_and_active_row_without_creating_twice() {
    let (directory, db) = fixture();
    let creation = intent(1, 2, 3, 4, 5);
    let other_space = intent(1, 6, 7, 8, 9);
    let page_size = NonZeroUsize::new(2).unwrap();
    let prepared = {
        let repo = owner(&db, 1, 1);
        repo.initialize().unwrap();
        repo.reserve(creation).unwrap();
        repo.attest_initializing(creation, evidence(7)).unwrap();
        let prepared = repo.prepare(creation, evidence(7)).unwrap();
        assert!(matches!(
            repo.reserve(other_space),
            Err(PlacementError::PendingCapacity)
        ));
        prepared
    };
    drop(db);
    let path = directory.path().join("control.redb");
    let db = Database::open(&path).unwrap();
    let active = {
        let repo = owner(&db, 1, 1);
        assert_eq!(
            repo.pending_page(None, page_size).unwrap().into_parts(),
            (vec![prepared], None)
        );
        let active = repo.activate(prepared).unwrap();
        assert_eq!(repo.activate(prepared).unwrap(), active);
        assert_eq!(repo.prepare(creation, evidence(7)).unwrap(), active);
        assert_eq!(active.state(), PlacementState::Active(evidence(7)));
        assert_eq!(
            repo.pending_page(None, page_size).unwrap().into_parts(),
            (vec![], None)
        );
        assert!(matches!(
            repo.reserve(other_space).unwrap(),
            ReservePlacement::Reserved(_)
        ));
        active
    };
    drop(db);

    let db = Database::open(path).unwrap();
    let repo = owner(&db, 1, 1);
    assert_eq!(
        repo.lookup(creation.identity().space()).unwrap(),
        Some(active)
    );
    assert_eq!(
        repo.reserve(intent(1, 2, 6, 4, 5)).unwrap(),
        ReservePlacement::Retry(active)
    );
    assert_eq!(
        repo.reserve(intent(1, 2, 6, 8, 5)).unwrap(),
        ReservePlacement::ExistingActive(active)
    );
    let (pending, next) = repo.pending_page(None, page_size).unwrap().into_parts();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].intent(), other_space);
    assert_eq!(next, None);
}

#[test]
fn corrupt_rows_and_pending_index_are_not_treated_as_absence() {
    let (_directory, db) = fixture();
    let repo = owner(&db, 1, 2);
    repo.initialize().unwrap();
    let creation = intent(1, 2, 3, 4, 5);
    let reserved = repo.reserve(creation).unwrap();
    assert!(matches!(reserved, ReservePlacement::Reserved(_)));
    let key = row_key(1, 2);
    let original = {
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(PLACEMENTS).unwrap();
        let row = table.get(&key).unwrap().unwrap().value().to_vec();
        row
    };
    let mut legacy = original.clone();
    legacy[0] = 1;
    let mut newer = original.clone();
    newer[0] = 3;
    let mut unknown_state = original.clone();
    unknown_state[1] = 4;
    let mut nil_generation = original.clone();
    nil_generation[2..18].fill(0);
    for (malformed, expected) in [
        (vec![0; 1], PlacementCorruption::Length),
        (vec![2; 4096], PlacementCorruption::Length),
        (legacy, PlacementCorruption::Version(1)),
        (newer, PlacementCorruption::Version(3)),
        (unknown_state, PlacementCorruption::State(4)),
        (nil_generation, PlacementCorruption::Identity),
    ] {
        let txn = db.begin_write().unwrap();
        txn.open_table(PLACEMENTS)
            .unwrap()
            .insert(&key, malformed.as_slice())
            .unwrap();
        txn.commit().unwrap();
        assert!(
            matches!(repo.reserve(creation), Err(PlacementError::Corruption(err)) if err == expected)
        );
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(PLACEMENTS).unwrap();
        assert_eq!(
            table.get(&key).unwrap().unwrap().value(),
            malformed.as_slice()
        );
    }

    let txn = db.begin_write().unwrap();
    txn.open_table(PLACEMENTS)
        .unwrap()
        .insert(&key, original.as_slice())
        .unwrap();
    txn.open_table(PENDING)
        .unwrap()
        .insert(&key, &[8; 16])
        .unwrap();
    txn.commit().unwrap();
    assert!(matches!(
        repo.reserve(creation),
        Err(PlacementError::Corruption(
            PlacementCorruption::PendingIndex
        ))
    ));
    assert!(matches!(
        repo.pending_page(None, NonZeroUsize::new(1).unwrap()),
        Err(PlacementError::Corruption(
            PlacementCorruption::PendingIndex
        ))
    ));
}

#[test]
fn page_order_and_cursor_stay_inside_the_namespace_prefix() {
    let (_directory, db) = fixture();
    let repo = owner(&db, 1, 4);
    repo.initialize().unwrap();
    let first = intent(1, 2, 3, 4, 5);
    let last = intent(1, 255, 6, 7, 8);
    repo.reserve(last).unwrap();
    repo.reserve(first).unwrap();
    owner(&db, 2, 4).reserve(intent(2, 1, 9, 10, 11)).unwrap();
    let cap = NonZeroUsize::new(1).unwrap();
    let (rows, cursor) = repo.placement_page(None, cap).unwrap().into_parts();
    assert_eq!(rows[0].intent(), first);
    assert_eq!(cursor, Some(first.identity().space()));
    let (rows, cursor) = repo.placement_page(cursor, cap).unwrap().into_parts();
    assert_eq!(rows[0].intent(), last);
    assert_eq!(cursor, Some(last.identity().space()));
    assert_eq!(
        repo.placement_page(cursor, cap).unwrap().into_parts(),
        (vec![], None)
    );
    assert!(matches!(
        repo.pending_page(None, NonZeroUsize::new(257).unwrap()),
        Err(PlacementError::PageLimit(256))
    ));
}

#[test]
fn prepared_rows_require_exact_epoch_and_complete_evidence() {
    let (_directory, db) = fixture();
    let repo = owner(&db, 1, 2);
    repo.initialize().unwrap();
    let creation = intent(1, 2, 3, 4, 5);
    repo.reserve(creation).unwrap();
    repo.attest_initializing(creation, evidence(7)).unwrap();
    let prepared = repo.prepare(creation, evidence(7)).unwrap();
    let key = row_key(1, 2);
    let original = {
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(PLACEMENTS).unwrap();
        let row = table.get(&key).unwrap().unwrap().value().to_vec();
        row
    };
    let mut wrong_epoch = original.clone();
    wrong_epoch[74..78].copy_from_slice(&3u32.to_be_bytes());
    let mut nil_binding = original.clone();
    nil_binding[78..94].fill(0);
    for (corrupt, expected) in [
        (wrong_epoch, PlacementCorruption::RecordsEpoch(3)),
        (nil_binding, PlacementCorruption::Evidence),
        (original[..109].to_vec(), PlacementCorruption::Length),
    ] {
        let txn = db.begin_write().unwrap();
        txn.open_table(PLACEMENTS)
            .unwrap()
            .insert(&key, corrupt.as_slice())
            .unwrap();
        txn.commit().unwrap();
        assert!(
            matches!(repo.activate(prepared), Err(PlacementError::Corruption(err)) if err == expected)
        );
    }
    let txn = db.begin_read().unwrap();
    let pending = txn.open_table(PENDING).unwrap();
    assert_eq!(pending.get(&key).unwrap().unwrap().value(), &[3; 16]);
}

#[test]
fn missing_index_is_not_rebuilt_by_normal_writes_or_partial_initialization() {
    let (_directory, db) = fixture();
    let repo = owner(&db, 1, 2);
    let creation = intent(1, 2, 3, 4, 5);
    assert!(matches!(
        repo.reserve(creation),
        Err(PlacementError::Corruption(
            PlacementCorruption::MissingTables
        ))
    ));
    repo.initialize().unwrap();
    repo.reserve(creation).unwrap();
    let txn = db.begin_write().unwrap();
    assert!(txn.delete_table(PENDING).unwrap());
    txn.commit().unwrap();
    assert!(matches!(
        repo.initialize(),
        Err(PlacementError::Corruption(
            PlacementCorruption::MissingTables
        ))
    ));
    assert!(matches!(
        repo.prepare(creation, evidence(7)),
        Err(PlacementError::Corruption(
            PlacementCorruption::MissingTables
        ))
    ));
    assert!(matches!(
        db.begin_read().unwrap().open_table(PENDING),
        Err(redb::TableError::TableDoesNotExist(_))
    ));
}

#[test]
fn initializing_attestation_is_durable_exact_and_required_before_preparation() {
    let (directory, db) = fixture();
    let repo = owner(&db, 1, 2);
    repo.initialize().unwrap();
    let creation = intent(1, 2, 3, 4, 5);
    repo.reserve(creation).unwrap();
    assert!(matches!(
        repo.prepare(creation, evidence(7)),
        Err(PlacementError::NotInitializing)
    ));
    let initializing = repo.attest_initializing(creation, evidence(7)).unwrap();
    assert_eq!(
        initializing.state(),
        PlacementState::Initializing(evidence(7))
    );
    assert_eq!(
        repo.attest_initializing(creation, evidence(7)).unwrap(),
        initializing
    );
    let before = std::fs::read(directory.path().join("control.redb")).unwrap();
    assert!(matches!(
        repo.attest_initializing(creation, evidence(8)),
        Err(PlacementError::EvidenceConflict)
    ));
    assert!(matches!(
        repo.attest_initializing(intent(1, 2, 6, 4, 5), evidence(7)),
        Err(PlacementError::StalePlacement)
    ));
    assert!(matches!(
        repo.prepare(creation, evidence(8)),
        Err(PlacementError::EvidenceConflict)
    ));
    assert!(matches!(
        repo.activate(initializing),
        Err(PlacementError::NotPrepared)
    ));
    assert_eq!(
        std::fs::read(directory.path().join("control.redb")).unwrap(),
        before
    );
    assert_eq!(
        repo.pending_page(None, NonZeroUsize::new(2).unwrap())
            .unwrap()
            .into_parts(),
        (vec![initializing], None)
    );
    let txn = db.begin_read().unwrap();
    let table = txn.open_table(PLACEMENTS).unwrap();
    let bytes = table.get(&row_key(1, 2)).unwrap().unwrap().value().to_vec();
    assert_eq!(bytes.len(), 110);
    assert_eq!(&bytes[..2], &[2, 1]);
    drop(table);
    drop(txn);
    drop(db);
    let db = Database::open(directory.path().join("control.redb")).unwrap();
    let repo = owner(&db, 1, 2);
    assert_eq!(
        repo.lookup(creation.identity().space()).unwrap(),
        Some(initializing)
    );
    let prepared = repo.prepare(creation, evidence(7)).unwrap();
    let active = repo.activate(prepared).unwrap();
    assert_eq!(repo.prepare(creation, evidence(7)).unwrap(), active);
    assert_eq!(
        repo.attest_initializing(creation, evidence(7)).unwrap(),
        active
    );
}

#[test]
fn initializing_codec_refuses_legacy_and_malformed_evidence_without_rewriting() {
    let (directory, db) = fixture();
    let repo = owner(&db, 1, 2);
    repo.initialize().unwrap();
    let creation = intent(1, 2, 3, 4, 5);
    repo.reserve(creation).unwrap();
    repo.attest_initializing(creation, evidence(7)).unwrap();
    let original = db
        .begin_read()
        .unwrap()
        .open_table(PLACEMENTS)
        .unwrap()
        .get(&row_key(1, 2))
        .unwrap()
        .unwrap()
        .value()
        .to_vec();
    let mut legacy = original.clone();
    legacy[0] = 1;
    let mut nil = original.clone();
    nil[78..94].fill(0);
    let mut epoch = original.clone();
    epoch[74..78].copy_from_slice(&3u32.to_be_bytes());
    for (bytes, expected) in [
        (legacy, PlacementCorruption::Version(1)),
        (nil, PlacementCorruption::Evidence),
        (epoch, PlacementCorruption::RecordsEpoch(3)),
        (original[..109].to_vec(), PlacementCorruption::Length),
    ] {
        let txn = db.begin_write().unwrap();
        txn.open_table(PLACEMENTS)
            .unwrap()
            .insert(&row_key(1, 2), bytes.as_slice())
            .unwrap();
        txn.commit().unwrap();
        let before = std::fs::read(directory.path().join("control.redb")).unwrap();
        assert!(
            matches!(repo.lookup(creation.identity().space()),Err(PlacementError::Corruption(error)) if error==expected)
        );
        assert_eq!(
            std::fs::read(directory.path().join("control.redb")).unwrap(),
            before
        );
    }
}
