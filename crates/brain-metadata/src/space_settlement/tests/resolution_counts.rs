use super::*;

const COUNTS_AFTER_SETUP: [u64; 4] = [2, 2, 2, 2];

fn ledger() -> Database {
    let db = Database::builder()
        .create_with_backend(redb::backends::InMemoryBackend::new())
        .unwrap();
    let txn = db.begin_write().unwrap();
    initialize_settlement(&txn).unwrap();
    txn.commit().unwrap();
    db
}

/// `[open, ambiguous, unkeyed, refused]`.
fn counts(db: &Database) -> [u64; 4] {
    let resolution = read_status(&db.begin_read().unwrap()).unwrap().resolution();
    [
        resolution.open_references(),
        resolution.ambiguous_references(),
        resolution.unkeyed_references(),
        resolution.refused_facts(),
    ]
}

fn record(db: &Database, events: &[ResolutionEvent]) -> Result<ResolutionCounts, SettlementError> {
    let txn = db.begin_write().unwrap();
    let result = SpaceSettlement::record_resolution(&txn, events);
    txn.commit().unwrap();
    result
}

fn two_of_each(db: &Database) {
    record(
        db,
        &[
            ResolutionEvent::ReferenceOpened,
            ResolutionEvent::ReferenceOpened,
            ResolutionEvent::AmbiguityRaised,
            ResolutionEvent::AmbiguityRaised,
            ResolutionEvent::UnkeyedReferenceKept,
            ResolutionEvent::UnkeyedReferenceKept,
            ResolutionEvent::FactRefused,
            ResolutionEvent::FactRefused,
        ],
    )
    .unwrap();
    assert_eq!(counts(db), COUNTS_AFTER_SETUP);
}

fn summary_bytes(db: &Database) -> Vec<u8> {
    db.begin_read()
        .unwrap()
        .open_table(SUMMARY)
        .unwrap()
        .get(())
        .unwrap()
        .unwrap()
        .value()
        .to_vec()
}

#[test]
fn a_new_space_reports_no_open_or_ambiguous_references_or_refused_facts() {
    assert_eq!(counts(&ledger()), [0, 0, 0, 0]);

    let uninitialized = Database::builder()
        .create_with_backend(redb::backends::InMemoryBackend::new())
        .unwrap();
    assert_eq!(counts(&uninitialized), [0, 0, 0, 0]);
}

#[test]
fn each_resolution_event_moves_exactly_its_own_count() {
    for (event, expected) in [
        (ResolutionEvent::ReferenceOpened, [3, 2, 2, 2]),
        (ResolutionEvent::ReferenceResolved, [1, 2, 2, 2]),
        (ResolutionEvent::ReferenceDiscarded, [1, 2, 2, 2]),
        (ResolutionEvent::AmbiguityRaised, [2, 3, 2, 2]),
        (ResolutionEvent::AmbiguitySettled, [2, 1, 2, 2]),
        (ResolutionEvent::UnkeyedReferenceKept, [2, 2, 3, 2]),
        (ResolutionEvent::UnkeyedReferenceWithdrawn, [2, 2, 1, 2]),
        (ResolutionEvent::FactRefused, [2, 2, 2, 3]),
        (ResolutionEvent::RefusalWithdrawn, [2, 2, 2, 1]),
    ] {
        let db = ledger();
        two_of_each(&db);
        let returned = record(&db, &[event]).unwrap();
        assert_eq!(counts(&db), expected, "{event:?}");
        assert_eq!(
            [
                returned.open_references(),
                returned.ambiguous_references(),
                returned.unkeyed_references(),
                returned.refused_facts(),
            ],
            expected,
            "{event:?} returns the counts it leaves"
        );
    }
}

#[test]
fn resolving_or_settling_below_zero_is_refused_and_leaves_counts_unchanged() {
    for (event, counter) in [
        (
            ResolutionEvent::ReferenceResolved,
            ResolutionCounter::OpenReferences,
        ),
        (
            ResolutionEvent::ReferenceDiscarded,
            ResolutionCounter::OpenReferences,
        ),
        (
            ResolutionEvent::AmbiguitySettled,
            ResolutionCounter::AmbiguousReferences,
        ),
        (
            ResolutionEvent::UnkeyedReferenceWithdrawn,
            ResolutionCounter::UnkeyedReferences,
        ),
    ] {
        let db = ledger();
        record(&db, &[ResolutionEvent::FactRefused]).unwrap();
        let before = summary_bytes(&db);
        let error = record(&db, &[event]).unwrap_err();
        assert!(
            matches!(
                error,
                SettlementError::ResolutionCount(ResolutionCountError::Underflow(refused))
                    if refused == counter
            ),
            "{event:?}: {error}"
        );
        assert_eq!(summary_bytes(&db), before, "{event:?} writes nothing");
        assert_eq!(counts(&db), [0, 0, 0, 1]);
    }
}

#[test]
fn a_batch_with_one_event_below_zero_writes_none_of_its_events() {
    let db = ledger();
    two_of_each(&db);
    let before = summary_bytes(&db);
    let error = record(
        &db,
        &[
            ResolutionEvent::ReferenceOpened,
            ResolutionEvent::FactRefused,
            ResolutionEvent::AmbiguitySettled,
            ResolutionEvent::AmbiguitySettled,
            ResolutionEvent::AmbiguitySettled,
        ],
    )
    .unwrap_err();
    assert!(matches!(
        error,
        SettlementError::ResolutionCount(ResolutionCountError::Underflow(
            ResolutionCounter::AmbiguousReferences
        ))
    ));
    assert_eq!(summary_bytes(&db), before);
    assert_eq!(counts(&db), COUNTS_AFTER_SETUP);
}

#[test]
fn resolution_counts_survive_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("records.redb");
    {
        let db = Database::create(&path).unwrap();
        let txn = db.begin_write().unwrap();
        initialize_settlement(&txn).unwrap();
        txn.commit().unwrap();
        two_of_each(&db);
        record(
            &db,
            &[
                ResolutionEvent::ReferenceResolved,
                ResolutionEvent::FactRefused,
            ],
        )
        .unwrap();
    }
    let reopened = Database::open(&path).unwrap();
    assert_eq!(counts(&reopened), [1, 2, 2, 3]);
    let status = read_status(&reopened.begin_read().unwrap()).unwrap();
    assert_eq!(status.failed_writes(), 0);
}

#[test]
fn an_aborted_transaction_leaves_resolution_counts_unchanged() {
    let db = ledger();
    two_of_each(&db);
    let txn = db.begin_write().unwrap();
    SpaceSettlement::record_resolution(&txn, &[ResolutionEvent::ReferenceOpened]).unwrap();
    txn.abort().unwrap();
    assert_eq!(counts(&db), COUNTS_AFTER_SETUP);
}

#[test]
fn recording_a_resolution_initializes_a_missing_settlement_ledger() {
    let db = Database::builder()
        .create_with_backend(redb::backends::InMemoryBackend::new())
        .unwrap();
    record(&db, &[ResolutionEvent::ReferenceOpened]).unwrap();
    assert_eq!(counts(&db), [1, 0, 0, 0]);
    let status = read_status(&db.begin_read().unwrap()).unwrap();
    assert!(status.settled());
    assert_eq!(status.event_tail(), 0, "resolution counts journal nothing");
}

#[test]
fn open_and_ambiguous_references_hold_neither_settlement_nor_failed_writes() {
    let db = ledger();
    let write = WriteKey::new(1, 0);
    let extraction = Obligation::new(Stage::Extraction, [1; 16], 1);
    let transition = |operation: u64, change: ProgressChange| {
        let txn = db.begin_write().unwrap();
        apply_transition(
            &txn,
            Transition::new(
                OperationKey::wal_member(WriteKey::new(operation, 0)),
                write,
                change,
            ),
        )
        .unwrap();
        txn.commit().unwrap();
    };
    transition(
        1,
        ProgressChange::Accept {
            obligations: vec![extraction],
        },
    );
    transition(2, ProgressChange::Start(extraction));
    transition(
        3,
        ProgressChange::Complete {
            obligation: extraction,
            count: 1,
            extracted: None,
            successors: Vec::new(),
        },
    );
    let settled = read_status(&db.begin_read().unwrap()).unwrap();
    assert!(settled.settled());

    two_of_each(&db);
    let status = read_status(&db.begin_read().unwrap()).unwrap();
    assert!(status.settled(), "open references are a settled state");
    assert_eq!(status.settled_through_lsn(), 1);
    assert_eq!(status.accepted_write_lsn(), 1);
    assert_eq!(status.failed_writes(), 0, "resolution counts never fold in");
    for stage in [ReportedStage::Extraction, ReportedStage::EntityResolution] {
        assert_eq!(status.counts(stage).pending(), 0);
    }
}

#[test]
fn a_repeated_change_moves_each_count_by_its_whole_size_or_writes_nothing() {
    let db = ledger();
    two_of_each(&db);
    let txn = db.begin_write().unwrap();
    let returned = SpaceSettlement::record_resolution_repeated(
        &txn,
        &[
            (ResolutionEvent::UnkeyedReferenceKept, 4096),
            (ResolutionEvent::RefusalWithdrawn, 2),
        ],
    )
    .unwrap();
    txn.commit().unwrap();
    assert_eq!(counts(&db), [2, 2, 4098, 0]);
    assert_eq!(returned.unkeyed_references(), 4098);

    let before = summary_bytes(&db);
    let txn = db.begin_write().unwrap();
    let error = SpaceSettlement::record_resolution_repeated(
        &txn,
        &[
            (ResolutionEvent::UnkeyedReferenceWithdrawn, 4098),
            (ResolutionEvent::RefusalWithdrawn, 1),
        ],
    )
    .unwrap_err();
    txn.commit().unwrap();
    assert!(matches!(
        error,
        SettlementError::ResolutionCount(ResolutionCountError::Underflow(
            ResolutionCounter::RefusedFacts
        ))
    ));
    assert_eq!(
        summary_bytes(&db),
        before,
        "a refused change writes nothing"
    );
}
