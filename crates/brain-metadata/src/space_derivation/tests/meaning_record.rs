#![cfg(target_os = "linux")]

use super::*;
use crate::space_settlement::{read_pipeline, PipelineStageState};

/// Admits one write per memory, each its own WAL record, and returns the
/// prepared derivations.
fn admitted(
    db: &crate::MetadataDb,
    facts: &[(MemoryId, &str, &str, &str)],
) -> Vec<SpaceDerivation> {
    let vocabulary = liveness::vocabulary(db);
    let txn = db.write_txn().unwrap();
    crate::space_settlement::initialize_settlement(&txn).unwrap();
    for (lsn, (memory, ..)) in (1u64..).zip(facts) {
        admit_memory_write(&txn, *memory, Lsn(lsn), 0, AT, false).unwrap();
    }
    txn.commit().unwrap();
    facts
        .iter()
        .map(|(memory, text, person, object)| {
            preference(&vocabulary, text, person, object).prepare(db, *memory, AT)
        })
        .collect()
}

fn statement_vector_stage(db: &crate::MetadataDb, lsn: u64) -> Option<PipelineStageState> {
    read_pipeline(&db.read_txn().unwrap(), WriteKey::new(lsn, 0))
        .unwrap()
        .expect("an admitted write keeps its pipeline")
        .stage(Stage::StatementVectors)
        .map(|stage| stage.state())
}

#[test]
fn a_write_whose_statements_wait_for_no_vector_records_its_statement_vector_stage_skipped() {
    let (_dir, db, first) = fixture();
    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));
    let batch = admitted(
        &db,
        &[
            (
                first,
                "Dr. Okafor likes morning rounds.",
                "Dr. Okafor",
                "morning rounds",
            ),
            (
                second,
                "Priya likes blue-green deploys.",
                "Priya",
                "blue-green deploys",
            ),
        ],
    );

    commit_space_derivations(
        db.statement_write_txn().unwrap(),
        batch.as_slice(),
        &keys(),
        Lsn(100),
    )
    .unwrap();

    for lsn in [1, 2] {
        assert_eq!(
            statement_vector_stage(&db, lsn),
            Some(PipelineStageState::Skipped),
            "write {lsn}"
        );
        let pipeline = read_pipeline(&db.read_txn().unwrap(), WriteKey::new(lsn, 0))
            .unwrap()
            .unwrap();
        assert_eq!(
            pipeline.stage(Stage::StatementIndexing).map(|s| s.state()),
            Some(PipelineStageState::Completed)
        );
    }
    let status = crate::space_settlement::read_status(&db.read_txn().unwrap()).unwrap();
    assert_eq!(
        status
            .counts(crate::space_settlement::ReportedStage::StatementVectors)
            .queued(),
        0
    );
}

#[test]
fn a_write_whose_statement_waits_for_a_vector_records_the_stage_pending_not_skipped() {
    let (_dir, db, first) = fixture();
    let second = memory(2);
    seed_memory(&db, second, Some(SUBJECT));
    let batch = admitted(
        &db,
        &[
            (
                first,
                "Counsel likes the revised clause.",
                "Counsel",
                "the revised clause",
            ),
            (
                second,
                "Marta likes the linen jacket.",
                "Marta",
                "the linen jacket",
            ),
        ],
    );
    let txn = db.write_txn().unwrap();
    for derivation in &batch {
        let DerivationBody::Assertions(set) = &derivation.body else {
            panic!("prepared assertion set");
        };
        let stored = StatementId::from_bytes(projection_id(
            set.rows.rows().next().unwrap().id(),
            "brain:assertion-statement",
        ));
        crate::space_statement_vectors::statement_embed_enqueue(&txn, stored, AT).unwrap();
    }
    txn.commit().unwrap();

    commit_space_derivations(
        db.statement_write_txn().unwrap(),
        batch.as_slice(),
        &keys(),
        Lsn(100),
    )
    .unwrap();

    for lsn in [1, 2] {
        assert!(
            matches!(
                statement_vector_stage(&db, lsn),
                Some(PipelineStageState::Queued | PipelineStageState::Started)
            ),
            "write {lsn}"
        );
    }
}
