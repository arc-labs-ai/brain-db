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
    crate::extraction_queue_drain(&db.read_txn().unwrap(), 128)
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
fn a_settling_commit_applies_each_member_once_and_leaves_out_the_refused_one() {
    let (_dir, db, batch) = three();
    deactivate(&db, memory(2), false);

    let mut begins = 0;
    let outcomes = commit_space_derivations_settling(
        || {
            begins += 1;
            Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap())
        },
        &batch[..],
        &keys(),
        Lsn(9),
    )
    .unwrap();
    assert_eq!(begins, 2, "one restart after the one refusal");
    assert_eq!(outcomes.len(), 3);
    assert!(matches!(
        outcomes[1],
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::SourceNotActive
        ))
    ));
    for index in [0, 2] {
        let applied = outcomes[index].as_ref().expect("the other members apply");
        let SpaceDerivationOutcome::Applied(receipt) = applied.outcome() else {
            panic!("every other member applies");
        };
        assert_eq!(receipt.origin(), batch[index].origin());
        assert_eq!(receipt.lsn(), Lsn(9));
    }
    assert_eq!(len(&db, ENTITIES_TABLE), 2);
    assert_eq!(statement_len(&db), 2);
    assert_eq!(len(&db, RECEIPTS), 2);
    assert_eq!(queued_memories(&db), [memory(2)]);
    assert_eq!(next_lsn(&db), Some(10));
}

#[test]
fn a_settling_commit_whose_every_member_is_refused_writes_nothing() {
    let (_dir, db, batch) = three();
    for slot in 1..=3 {
        deactivate(&db, memory(slot), false);
    }
    let outcomes = commit_space_derivations_settling(
        || Ok::<_, SpaceDerivationError>(db.statement_write_txn().unwrap()),
        &batch[..],
        &keys(),
        Lsn(9),
    )
    .unwrap();
    assert!(outcomes.iter().all(Result::is_err));
    assert_batch_rolled_back(&db);
}

#[test]
fn a_group_of_more_than_sixty_four_members_commits_and_settles_each_member() {
    let (_dir, db, first) = fixture();
    let vocabulary = liveness::vocabulary(&db);
    let members = 70u32;
    let ids: Vec<MemoryId> = (1..=members).map(|slot| memory(u64::from(slot))).collect();
    for &id in &ids {
        if id != first {
            seed_memory(&db, id, Some(SUBJECT));
        }
    }
    let txn = db.write_txn().unwrap();
    crate::space_settlement::initialize_settlement(&txn).unwrap();
    for (member, &id) in (0u32..).zip(&ids) {
        admit_memory_write(&txn, id, Lsn(1), member, AT, false).unwrap();
    }
    txn.commit().unwrap();
    let batch: Vec<SpaceDerivation> = ids
        .iter()
        .map(|&id| named(&db, &vocabulary, id, &format!("Person {}", id.slot())))
        .collect();

    let applied = commit_batch(&db, &batch, 100).unwrap();

    assert_eq!(applied.len(), ids.len());
    assert_eq!(len(&db, ENTITIES_TABLE), ids.len() as u64);
    assert!(queued_memories(&db).is_empty());
    let read = db.read_txn().unwrap();
    for member in 0..members {
        let pipeline = crate::space_settlement::read_pipeline(&read, WriteKey::new(1, member))
            .unwrap()
            .expect("every admitted write keeps its pipeline");
        assert_eq!(
            pipeline.stage(Stage::Extraction).map(|stage| stage.state()),
            Some(crate::space_settlement::PipelineStageState::Completed),
            "member {member}",
        );
    }
    assert_eq!(next_lsn(&db), Some(101));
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
            entry.stamp(),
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
        let entry = SpaceDerivation::new(identity(), NAMESPACE, origin, with_subject.then_some(SUBJECT), SessionId(session), brain_core::derivation_order::DerivationStamp::new(brain_core::derivation_order::OriginKey::new(settlement.source_revision().unwrap_or(1)).unwrap(), AT).unwrap(), settlement).unwrap();
        let keys = keys();
        let sealed = entry.seal_body(&keys).unwrap();
        let opened = SpaceDerivation::open(
            entry.identity(),
            entry.namespace(),
            entry.origin(),
            entry.subject(),
            entry.stamp(),
            DerivationSeal { bytes: &sealed, source_text: None },
            &keys,
        ).unwrap();
        proptest::prop_assert_eq!(opened, entry);
    }
}

fn head_time(db: &crate::MetadataDb) -> u64 {
    crate::space_stats::published_head_time(&db.read_txn().unwrap(), scope()).unwrap()
}

#[test]
fn a_statement_derivation_moves_the_published_head_time_to_its_commit_time() {
    let (_dir, db, batch) = three();
    let earlier = db.write_txn().unwrap();
    crate::space_stats::publish_clock_frame(&earlier, scope(), Lsn(2), AT - 10).unwrap();
    earlier.commit().unwrap();
    assert_eq!(head_time(&db), AT - 10);

    commit_batch(&db, &batch, 9).unwrap();
    assert_eq!(head_time(&db), AT);
    // A repeat settles as a clock-only frame at its own commit time.
    commit_batch(&db, &batch, 12).unwrap();
    assert_eq!(head_time(&db), AT);
    // A later record stamped earlier never moves the head time back.
    let later = db.write_txn().unwrap();
    crate::space_stats::publish_clock_frame(&later, scope(), Lsn(13), AT - 100).unwrap();
    later.commit().unwrap();
    assert_eq!(head_time(&db), AT);
}
