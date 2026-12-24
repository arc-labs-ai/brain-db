//! RESTORE: a soft-forgotten memory inside its window returns to the state
//! it was forgotten from and to the live count; a live memory answers
//! already-active; a hard-forgotten one is refused and stays gone.

use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::*;

use crate::fixture::{
    encode, hard, memory_count, restore, soft, supersede, survives_every_stop, Knobs, Outcome,
    Refusal, Run, SPACE, SUBJECT,
};

const TEXT: &str = "The bridge reopens after the inspection.";
const OTHER: &str = "The toll booth takes cards.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restore_returns_a_soft_forgotten_memory_to_current_and_to_the_count() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(TEXT), encode(OTHER), soft(0)]).await;
    assert_eq!(memory_count(run.client()).await, 1);
    assert_eq!(
        run.step(restore(0)).await,
        Outcome::Restored(RestoreOutcome::Restored)
    );
    run.assert_census().await;
    assert_eq!(memory_count(run.client()).await, 2);
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restoring_a_live_memory_answers_already_active_and_changes_nothing() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[
        encode(TEXT),
        encode(OTHER),
        supersede(1, "The toll booth takes coins."),
    ])
    .await;
    for of in [0, 1, 2] {
        assert_eq!(
            run.step(restore(of)).await,
            Outcome::Restored(RestoreOutcome::AlreadyActive)
        );
    }
    run.steps(&[soft(0), restore(0)]).await;
    assert_eq!(
        run.step(restore(0)).await,
        Outcome::Restored(RestoreOutcome::AlreadyActive)
    );
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restoring_a_hard_forgotten_memory_is_refused_and_changes_nothing() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(TEXT), encode(OTHER), hard(0), soft(1), hard(1)])
        .await;
    for of in [0, 1] {
        assert_eq!(
            run.step(restore(of)).await,
            Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::HardForgotten))
        );
    }
    run.assert_census().await;
    run.killed_after(&[restore(0)]).await;
    run.assert_census().await;
    assert_eq!(
        run.step(restore(1)).await,
        Outcome::Refused(Refusal::Lifecycle(MemoryLifecycleReason::HardForgotten))
    );
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restore_survives_every_stop() {
    survives_every_stop(
        Knobs::default(),
        &[encode(TEXT), encode(OTHER), soft(0)],
        &[restore(0)],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_forget_restore_cycle_repeated_lands_where_it_started() {
    let cycle: Vec<_> = (0..3).flat_map(|_| [soft(0), restore(0)]).collect();
    survives_every_stop(Knobs::default(), &[encode(TEXT), encode(OTHER)], &cycle).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restoring_a_forgotten_superseded_memory_returns_it_to_superseded() {
    survives_every_stop(
        Knobs::default(),
        &[encode(TEXT), supersede(0, "The bridge reopened on Sunday.")],
        &[soft(0), restore(0)],
    )
    .await;
}

/// The forgotten memory's text was written again as a new memory before the
/// restore. Whatever RESTORE answers, the listings, the counts and the reads
/// must still agree.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restore_after_its_text_was_written_again_keeps_the_census_consistent() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(TEXT), soft(0)]).await;
    assert_eq!(run.step(encode(TEXT)).await, Outcome::Stored(1));
    let id = run.id(0);
    let (_, response) = run
        .client()
        .call_admitted(RequestBody::Restore(RestoreRequest {
            memory_id: id,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    match response {
        ResponseBody::Restore(answer) => {
            assert_eq!(answer.outcome, RestoreOutcome::Restored);
            run.model.apply(&restore(0));
            run.tenant().deadlines.remove(&id);
        }
        refused => {
            crate::fixture::refusal_of(refused);
        }
    }
    run.assert_census().await;
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.finish().await;
}
