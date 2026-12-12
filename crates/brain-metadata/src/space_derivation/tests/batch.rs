use super::*;

/// One extraction of `memory_id` naming `name` under entity id `[id; 16]`,
/// with one fact about it under statement id `[id | 0x80; 16]`.
fn named(memory_id: MemoryId, id: u8, name: &str) -> SpaceDerivation {
    let graph = DerivedGraph::new(
        vec![entity(id, "brain:Person", name)],
        vec![DerivedStatement::new(
            StatementId::from_bytes([id | 0x80; 16]),
            StatementKind::Fact,
            DerivedNode::Derived(0),
            qn("acme:role"),
            DerivedObject::Text("engineer".into()),
            0.8,
            ExtractorId::from(3),
            false,
            None,
        )
        .unwrap()],
        vec![],
    )
    .unwrap();
    extraction(memory_id, graph)
}

/// Three queued memories of the space and one derivation for each.
fn three() -> (tempfile::TempDir, crate::MetadataDb, Vec<SpaceDerivation>) {
    let (dir, db, first) = fixture();
    seed_memory(&db, memory(2), Some(SUBJECT));
    seed_memory(&db, memory(3), Some(SUBJECT));
    let batch = vec![
        named(first, 0x41, "Alice Johnson"),
        named(memory(2), 0x42, "Bob Stone"),
        named(memory(3), 0x43, "Carol Diaz"),
    ];
    (dir, db, batch)
}

fn next_lsn(db: &crate::MetadataDb) -> Option<u64> {
    let rtxn = db.read_txn().unwrap();
    let table = match rtxn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return None,
        Err(e) => panic!("{e}"),
    };
    let next = table.get(()).unwrap().map(|v| v.value());
    next
}

fn commit_batch(
    db: &crate::MetadataDb,
    batch: &[SpaceDerivation],
    lsn: u64,
) -> Result<Vec<SpaceDerivationApplied>, SpaceDerivationError> {
    commit_space_derivations(db.statement_write_txn().unwrap(), batch, &keys(), Lsn(lsn))
}

#[test]
fn a_batch_of_three_commits_atomically_under_one_lsn() {
    let (_dir, db, batch) = three();
    let applied = commit_batch(&db, &batch, 9).unwrap();
    assert_eq!(applied.len(), 3);
    for (member, derivation) in applied.iter().zip(&batch) {
        let SpaceDerivationOutcome::Applied(receipt) = *member.outcome() else {
            panic!("every member applies");
        };
        assert_eq!(receipt.lsn(), Lsn(9));
        assert_eq!(receipt.origin(), derivation.origin());
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            read_space_derivation_receipt(&rtxn, identity(), derivation.origin()).unwrap(),
            Some(receipt)
        );
    }
    assert_eq!(len(&db, ENTITIES_TABLE), 3);
    assert_eq!(statement_len(&db), 3);
    assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 0);
    assert_eq!(next_lsn(&db), Some(10), "the next LSN advances once");
}

#[test]
fn a_repeated_batch_is_an_exact_repeat_for_each_member() {
    let (_dir, db, batch) = three();
    let first = commit_batch(&db, &batch, 9).unwrap();
    let repeat = commit_batch(&db, &batch, 12).unwrap();
    assert_eq!(repeat.len(), 3);
    for (again, before) in repeat.iter().zip(&first) {
        assert_eq!(
            again.outcome(),
            &SpaceDerivationOutcome::ExactRepeat(*before.outcome().receipt())
        );
        assert_eq!(again.outcome().receipt().lsn(), Lsn(9));
        assert!(again.entities().is_empty());
    }
    assert_eq!(len(&db, ENTITIES_TABLE), 3);
    assert_eq!(statement_len(&db), 3);
}

#[test]
fn one_refused_member_leaves_nothing_written_by_commit() {
    let (_dir, db, mut batch) = three();
    // The third member reuses the first member's entity id under another name.
    batch[2] = named(memory(3), 0x41, "Carol Diaz");
    assert!(matches!(
        commit_batch(&db, &batch, 9),
        Err(SpaceDerivationError::Corruption(
            SpaceDerivationCorruption::IdTaken
        ))
    ));
    assert_eq!(len(&db, ENTITIES_TABLE), 0);
    assert_eq!(statement_len(&db), 0);
    assert_eq!(len(&db, RECEIPTS), 0);
    assert_eq!(len(&db, EXTRACTION_QUEUE_TABLE), 3);
    assert_eq!(next_lsn(&db), None, "the next LSN does not move");
}

#[test]
fn check_and_restart_drops_the_refused_member_and_commits_the_rest() {
    let (_dir, db, mut batch) = three();
    // The second member collides only with the rows the first member writes.
    batch[1] = named(memory(2), 0x41, "Bob Stone");

    let txn = db.statement_write_txn().unwrap();
    let results = check_space_derivations(&txn, &batch, &keys());
    drop(txn);
    assert_eq!(results.len(), 3);
    assert!(results[0].is_ok());
    assert!(matches!(
        results[1],
        Err(SpaceDerivationError::Corruption(
            SpaceDerivationCorruption::IdTaken
        ))
    ));
    assert_eq!(len(&db, ENTITIES_TABLE), 0, "a check writes nothing");
    assert_eq!(len(&db, RECEIPTS), 0);

    let mut begins = 0;
    let checked = check_space_derivations_restarting(
        || {
            begins += 1;
            Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap())
        },
        &batch,
        &keys(),
    )
    .unwrap();
    assert_eq!(begins, 2, "one restart after the one refusal");
    assert_eq!(checked.accepted(), &[0, 2]);
    assert_eq!(checked.refused().len(), 1);
    assert_eq!(checked.refused()[0].0, 1);

    let survivors: Vec<SpaceDerivation> = checked
        .accepted()
        .iter()
        .map(|&i| batch[i].clone())
        .collect();
    let applied = commit_batch(&db, &survivors, 9).unwrap();
    assert!(applied
        .iter()
        .all(|a| matches!(a.outcome(), SpaceDerivationOutcome::Applied(_))));
    assert_eq!(len(&db, ENTITIES_TABLE), 2);
    assert_eq!(
        len(&db, EXTRACTION_QUEUE_TABLE),
        1,
        "the refused member stays queued"
    );
}

#[test]
fn a_batch_of_seventeen_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let batch: Vec<SpaceDerivation> = (1..=MAX_DERIVATIONS_PER_RECORD as u64 + 1)
        .map(|slot| {
            seed_memory(&db, memory(slot), Some(SUBJECT));
            named(memory(slot), 0x40 + slot as u8, &format!("Person {slot}"))
        })
        .collect();
    assert_eq!(batch.len(), 17);
    let too_many = |e: &SpaceDerivationError| {
        matches!(
            e,
            SpaceDerivationError::Invalid(SpaceDerivationInvalid::TooMany {
                limit: MAX_DERIVATIONS_PER_RECORD,
                ..
            })
        )
    };
    assert!(too_many(&commit_batch(&db, &batch, 9).unwrap_err()));
    let txn = db.statement_write_txn().unwrap();
    let results = check_space_derivations(&txn, &batch, &keys());
    drop(txn);
    assert_eq!(results.len(), 17);
    assert!(results.iter().all(|r| r.as_ref().is_err_and(too_many)));
    assert_eq!(len(&db, ENTITIES_TABLE), 0);
    assert_eq!(next_lsn(&db), None);

    assert!(
        commit_batch(&db, &batch[..16], 9).is_ok(),
        "sixteen is the limit"
    );
    assert_eq!(len(&db, ENTITIES_TABLE), 16);
}
