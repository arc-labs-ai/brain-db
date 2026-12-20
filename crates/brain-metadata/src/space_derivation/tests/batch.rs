use super::*;
use crate::space_settlement::ReportedStage;

fn named(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory: MemoryId,
    name: &str,
) -> SpaceDerivation {
    let text = format!("{name} likes tea.");
    preference(vocabulary, &text, name, "tea").prepare(db, memory, AT)
}

/// Three distinct source memories, each queued with a prepared assertion set.
fn three() -> (tempfile::TempDir, crate::MetadataDb, Vec<SpaceDerivation>) {
    let (dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    seed_memory(&db, memory(2), Some(SUBJECT));
    seed_memory(&db, memory(3), Some(SUBJECT));
    let batch = vec![
        named(&db, &vocabulary, first, "Alice Johnson"),
        named(&db, &vocabulary, memory(2), "Bob Stone"),
        named(&db, &vocabulary, memory(3), "Carol Diaz"),
    ];
    (dir, db, batch)
}

pub fn next_lsn(db: &crate::MetadataDb) -> Option<u64> {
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

fn queued_memories(db: &crate::MetadataDb) -> Vec<MemoryId> {
    crate::extraction_queue_drain(&db.read_txn().unwrap(), MAX_DERIVATIONS_PER_RECORD)
        .unwrap()
        .into_iter()
        .map(|(id, _)| id)
        .collect()
}

fn assert_batch_rolled_back(db: &crate::MetadataDb) {
    assert_eq!(len(db, ENTITIES_TABLE), 0);
    assert_eq!(statement_len(db), 0);
    assert_eq!(len(db, RECEIPTS), 0);
    assert_eq!(queued_memories(db), [memory(1), memory(2), memory(3)]);
    assert_eq!(next_lsn(db), None);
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
    let (_dir, db, batch) = three();
    deactivate(&db, memory(3), false);
    assert!(matches!(
        commit_batch(&db, &batch, 9),
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::SourceNotActive
        ))
    ));
    assert_batch_rolled_back(&db);
}

#[test]
fn check_and_restart_drops_the_refused_member_and_commits_the_rest() {
    let (_dir, db, batch) = three();
    deactivate(&db, memory(2), false);

    let txn = db.statement_write_txn().unwrap();
    let results = check_space_derivations(&txn, &batch, &keys());
    drop(txn);
    assert_eq!(results.len(), 3);
    assert!(matches!(
        results[0].as_ref().unwrap().outcome(),
        SpaceDerivationOutcome::Applied(_)
    ));
    assert!(matches!(
        results[1],
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::SourceNotActive
        ))
    ));
    assert_batch_rolled_back(&db);

    let mut begins = 0;
    let checked = prepare_space_derivations_restarting(
        || {
            begins += 1;
            Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap())
        },
        batch.len(),
        |_, index| Ok(Ok(batch[index].clone())),
        &keys(),
    )
    .unwrap();
    assert_eq!(begins, 2, "one restart after the one refusal");
    assert_eq!(checked.accepted().collect::<Vec<_>>(), [0, 2]);
    assert!(matches!(
        checked.refused(),
        [(
            1,
            SpaceDerivationError::Assertion(OwnerRefusal::SourceNotActive)
        )]
    ));
    assert_batch_rolled_back(&db);

    let survivors: Vec<SpaceDerivation> = checked
        .into_parts()
        .0
        .into_iter()
        .map(|(_, member)| member)
        .collect();
    let applied = commit_batch(&db, &survivors, 9).unwrap();
    assert_eq!(applied.len(), 2);
    for (member, derivation) in applied.iter().zip(&survivors) {
        let SpaceDerivationOutcome::Applied(receipt) = member.outcome() else {
            panic!("every survivor applies");
        };
        assert_eq!(receipt.origin(), derivation.origin());
        assert_eq!(receipt.lsn(), Lsn(9));
    }
    assert_eq!(len(&db, ENTITIES_TABLE), 2);
    assert_eq!(statement_len(&db), 2);
    assert_eq!(len(&db, RECEIPTS), 2);
    assert_eq!(queued_memories(&db), [memory(2)]);
    assert_eq!(next_lsn(&db), Some(10));
}

#[test]
fn a_batch_of_seventeen_is_refused() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let batch: Vec<SpaceDerivation> = (1..=MAX_DERIVATIONS_PER_RECORD as u64 + 1)
        .map(|slot| {
            let id = memory(slot);
            if id != first {
                seed_memory(&db, id, Some(SUBJECT));
            }
            named(&db, &vocabulary, id, &format!("Person {slot}"))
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

#[cfg(target_os = "linux")]
#[test]
fn folded_derivation_round_trip_queues_one_vector_per_write() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let text = "Alice likes tea.";
    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));

    let batch = [first, second].map(|memory| {
        let mut input = preference(&vocabulary, text, "Alice", "tea");
        for _ in 0..3 {
            input.candidate(AssertionKind::State, "likes", &["Alice", "tea"]);
        }
        input.prepare(&db, memory, AT)
    });
    let DerivationBody::Assertions(set) = &batch[0].body else {
        panic!("prepared assertion set");
    };
    let stored = StatementId::from_bytes(projection_id(
        set.rows.rows().next().unwrap().id(),
        "brain:assertion-statement",
    ));
    let txn = db.write_txn().unwrap();
    crate::space_settlement::initialize_settlement(&txn).unwrap();
    admit_memory_write(&txn, first, Lsn(1), 0, AT, false).unwrap();
    admit_memory_write(&txn, second, Lsn(2), 0, AT, false).unwrap();
    crate::space_statement_vectors::statement_embed_enqueue(&txn, stored, AT).unwrap();
    txn.commit().unwrap();
    assert_eq!(statement_len(&db), 0);
    let keys = keys();
    let decoded = batch.each_ref().map(|entry| {
        let sealed = entry.seal_body(&keys).unwrap();
        SpaceDerivation::open(
            entry.identity(),
            entry.namespace(),
            entry.origin(),
            entry.subject(),
            AT,
            DerivationSeal {
                bytes: &sealed,
                source_text: Some(text),
            },
            &keys,
        )
        .unwrap()
    });
    assert_eq!(decoded, batch);

    let applied = commit_batch(&db, &decoded, 2565).unwrap();
    assert_eq!(applied.len(), 2);
    for member in applied {
        let documents = member.into_documents();
        assert_eq!(documents.len(), 4);
        assert!(documents.iter().all(|document| document.id == stored));
    }
    assert_eq!(statement_len(&db), 1);
    let read = db.read_txn().unwrap();
    let settlement = crate::space_settlement::read_status(&read).unwrap();
    assert_eq!(
        settlement.counts(ReportedStage::StatementVectors).queued(),
        2
    );
    assert_eq!(next_lsn(&db), Some(2566));
}

proptest::proptest! {
    #[test]
    fn derivation_body_round_trip_preserves_session_and_settlement(
        session in proptest::prelude::any::<u64>(),
        text in "[a-zA-Z0-9]{1,192}",
        with_subject in proptest::prelude::any::<bool>(),
        graph in proptest::prelude::any::<bool>(),
        confidence in 0.0f32..=1.0,
    ) {
        let (origin, settlement) = if graph {
            let entity = DerivedEntity::new(
                EntityId::from_bytes([0x52; 16]),
                qn("fixture:Person"),
                text,
                Vec::new(),
                confidence,
            ).unwrap();
            (
                DerivationOrigin::Request {
                    request_id: RequestId(uuid::Uuid::from_bytes([0x71; 16])),
                    request_digest: [1; 32],
                },
                DerivationSettlement::Graph(
                    DerivedGraph::new(vec![entity], Vec::new(), Vec::new()).unwrap()
                ),
            )
        } else {
            (
                DerivationOrigin::Extraction { memory_id: memory(1) },
                DerivationSettlement::Abandoned {
                    cause: FailureCause::InvalidData,
                    reason: text,
                },
            )
        };
        let entry = SpaceDerivation::new(
            identity(),
            NAMESPACE,
            origin,
            with_subject.then_some(SUBJECT),
            SessionId(session),
            AT,
            settlement,
        ).unwrap();
        let keys = keys();
        let sealed = entry.seal_body(&keys).unwrap();
        let opened = SpaceDerivation::open(
            entry.identity(),
            entry.namespace(),
            entry.origin(),
            entry.subject(),
            AT,
            DerivationSeal { bytes: &sealed, source_text: None },
            &keys,
        ).unwrap();
        proptest::prop_assert_eq!(opened, entry);
    }
}
