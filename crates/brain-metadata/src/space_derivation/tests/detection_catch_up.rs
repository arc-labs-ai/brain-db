//! A write awaiting detection catch-up settles once when its worker gives up
//! on it: a failed or abandoned settlement clears the catch-up obligation in
//! the transaction that removes the queue row, replays as an exact repeat,
//! and is still refused when it comes from an expired reservation.

use super::liveness::vocabulary;
use super::*;
use crate::extraction::queue::{detection_catch_up_pending, detection_catch_up_recorded};
use brain_core::nodes::assertion_derivation::{
    DerivationAttemptContext, DerivationGeneration, DerivationKey, DerivationReceipt,
    DetectFailure, DetectedSpans, StageState,
};

enum Body {
    CatchUp,
    Failed,
}

fn attempt_settlement(
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    generation: u64,
    body: Body,
) -> SpaceDerivation {
    let attempt = DerivationAttemptContext::new(
        DerivationKey::new(memory_id, DerivationGeneration::new(generation).unwrap()).unwrap(),
        1,
        None,
        brain_core::nodes::IngestedAt::from_commit_clock(AT),
        Arc::clone(vocabulary.schema()),
    )
    .unwrap();
    let settlement = match body {
        Body::CatchUp => DerivationSettlement::DetectionCatchUp {
            attempt,
            receipt: DerivationReceipt::new(
                StageState::Failed(DetectFailure::Deadline),
                StageState::NotRun,
                StageState::NotRun,
            )
            .unwrap(),
        },
        Body::Failed => DerivationSettlement::Failed {
            attempt,
            receipt: DerivationReceipt::new(
                StageState::Failed(DetectFailure::Unavailable),
                StageState::NotRun,
                StageState::NotRun,
            )
            .unwrap(),
        },
    };
    SpaceDerivation::new(
        identity(),
        NAMESPACE,
        DerivationOrigin::Extraction { memory_id },
        Some(SUBJECT),
        SessionId(4),
        brain_core::derivation_order::DerivationStamp::new(
            brain_core::derivation_order::OriginKey::new(1).unwrap(),
            AT,
        )
        .unwrap(),
        settlement,
    )
    .unwrap()
}

/// A seeded source whose write is queued and awaiting detection catch-up,
/// recorded at LSN 9.
fn pending_catch_up() -> (
    tempfile::TempDir,
    crate::MetadataDb,
    MemoryId,
    Arc<ActiveVocabulary>,
) {
    let (dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    employment(&vocabulary).prepare(&db, memory_id, AT);
    let catch_up = attempt_settlement(&vocabulary, memory_id, 1, Body::CatchUp);
    commit(&db, &catch_up, 9).unwrap();
    assert!(pending(&db, memory_id));
    (dir, db, memory_id, vocabulary)
}

fn pending(db: &crate::MetadataDb, memory_id: MemoryId) -> bool {
    detection_catch_up_pending(&db.read_txn().unwrap(), memory_id).unwrap()
}

fn queued(db: &crate::MetadataDb, memory_id: MemoryId) -> bool {
    db.read_txn()
        .unwrap()
        .open_table(EXTRACTION_QUEUE_TABLE)
        .unwrap()
        .get(&memory_id.to_be_bytes())
        .unwrap()
        .is_some()
}

#[test]
fn a_failed_settlement_clears_pending_detection_catch_up_exactly_once() {
    let (_dir, db, memory_id, vocabulary) = pending_catch_up();
    let failed = attempt_settlement(&vocabulary, memory_id, 1, Body::Failed);

    let applied = commit(&db, &failed, 10).unwrap();

    assert!(matches!(
        applied.outcome(),
        SpaceDerivationOutcome::Applied(_)
    ));
    assert!(
        !pending(&db, memory_id),
        "the catch-up obligation is cleared"
    );
    assert!(!queued(&db, memory_id), "the write leaves the queue");
    assert!(
        detection_catch_up_recorded(&db.read_txn().unwrap(), memory_id, Lsn(9)).unwrap(),
        "replay still recognises the catch-up record"
    );
    let receipt = applied.outcome().receipt();
    let replay = commit(&db, &failed, 10).unwrap();
    assert_eq!(
        replay.outcome(),
        &SpaceDerivationOutcome::ExactRepeat(*receipt)
    );
    assert!(matches!(
        commit(&db, &failed, 11),
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::ReservationExpired
        ))
    ));
}

#[test]
fn an_abandoned_settlement_clears_pending_detection_catch_up() {
    let (_dir, db, memory_id, _vocabulary) = pending_catch_up();
    let abandoned = abandoned(memory_id);

    let applied = commit(&db, &abandoned, 10).unwrap();

    assert!(matches!(
        applied.outcome(),
        SpaceDerivationOutcome::Applied(_)
    ));
    assert!(!pending(&db, memory_id));
    assert!(!queued(&db, memory_id));
    let replay = commit(&db, &abandoned, 10).unwrap();
    assert!(matches!(
        replay.outcome(),
        SpaceDerivationOutcome::ExactRepeat(_)
    ));
}

#[test]
fn an_expired_reservation_is_refused_while_detection_catch_up_is_pending() {
    let (_dir, db, memory_id, vocabulary) = pending_catch_up();
    let foreign = attempt_settlement(&vocabulary, memory_id, 2, Body::Failed);

    assert!(matches!(
        commit(&db, &foreign, 10),
        Err(SpaceDerivationError::Assertion(
            OwnerRefusal::ReservationExpired
        ))
    ));
    assert!(
        pending(&db, memory_id),
        "the obligation stays with its write"
    );
    assert!(queued(&db, memory_id));
}

/// Only a failure the extraction worker classifies terminal names its own
/// cause; a retryable failure reaches settlement only once the write's
/// attempt budget is spent, so it settles as retries exhausted.
#[test]
fn a_failed_settlement_names_retries_exhausted_unless_its_failure_is_terminal() {
    use brain_core::nodes::assertion_derivation::ComposeFailure;

    let (_dir, db, memory_id) = fixture();
    let vocabulary = vocabulary(&db);
    let key = DerivationKey::new(memory_id, DerivationGeneration::new(1).unwrap()).unwrap();
    let cause = |detect: StageState<_, DetectFailure>, compose| {
        FailedDerivation {
            key,
            source_revision: 1,
            schema_generation_id: vocabulary.schema().schema_generation_id(),
            receipt: DerivationReceipt::new(detect, compose, StageState::NotRun).unwrap(),
            disposition: FailureDisposition::Terminal,
        }
        .failure_cause()
    };
    let detected = || {
        let text = "Alice Johnson works_at Acme Corporation.";
        DetectedSpans::new(Vec::new(), vocabulary.schema().detection_labels(), text, 0)
            .unwrap()
            .into_receipt()
    };
    for (reason, expected) in [
        (DetectFailure::Unavailable, FailureCause::RetryExhausted),
        (DetectFailure::Deadline, FailureCause::RetryExhausted),
        (DetectFailure::InvalidOutput, FailureCause::RetryExhausted),
        (DetectFailure::LimitExceeded, FailureCause::InvalidData),
    ] {
        assert_eq!(
            cause(StageState::Failed(reason), StageState::NotRun),
            expected,
            "{reason:?}"
        );
    }
    for (reason, expected) in [
        (
            ComposeFailure::ProviderRefused,
            FailureCause::PermanentProviderFailure,
        ),
        (ComposeFailure::LimitExceeded, FailureCause::InvalidData),
        (ComposeFailure::Unavailable, FailureCause::RetryExhausted),
        (ComposeFailure::Deadline, FailureCause::RetryExhausted),
        (ComposeFailure::InvalidOutput, FailureCause::RetryExhausted),
    ] {
        assert_eq!(
            cause(detected(), StageState::Failed(reason)),
            expected,
            "{reason:?}"
        );
    }
}
