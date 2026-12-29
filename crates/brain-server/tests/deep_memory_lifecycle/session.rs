//! SESSION_DELETE: forgets exactly the session's live memories through the
//! same cascade as FORGET, removes the session row, and a restore into the
//! deleted session brings its row back with the restored memory counted.

use crate::fixture::{
    delete_session, encode, encode_in, restore, session_count, soft, survives_every_stop, Knobs,
    Outcome, Run,
};

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_session_delete_forgets_only_that_sessions_live_memories() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[
        encode_in(7, "The standup moved to ten."),
        encode_in(7, "The retro is on Friday."),
        encode_in(8, "The release train leaves Tuesday."),
        encode("The office closes for the holiday."),
    ])
    .await;
    assert_eq!(session_count(run.client(), 7).await, Some(2));
    assert_eq!(
        run.step(delete_session(7, false)).await,
        Outcome::SessionDeleted {
            existed: true,
            forgotten: 2
        }
    );
    assert_eq!(session_count(run.client(), 7).await, None);
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hard_session_delete_leaves_its_memories_unrestorable_and_skips_forgotten_ones() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[
        encode_in(7, "The badge printer is jammed."),
        encode_in(7, "The badge printer needs toner."),
        encode_in(8, "The lobby screen is on."),
        soft(1),
    ])
    .await;
    assert_eq!(
        run.step(delete_session(7, true)).await,
        Outcome::SessionDeleted {
            existed: true,
            forgotten: 1
        }
    );
    run.assert_census().await;
    assert_eq!(
        run.step(restore(0)).await,
        Outcome::Refused(crate::fixture::Refusal::Lifecycle(
            brain_protocol::error::MemoryLifecycleReason::HardForgotten
        ))
    );
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deleting_a_deleted_or_unknown_session_forgets_nothing() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[
        encode_in(7, "The wiki moved to a new host."),
        delete_session(7, false),
    ])
    .await;
    for session in [7, 9] {
        assert_eq!(
            run.step(delete_session(session, false)).await,
            Outcome::SessionDeleted {
                existed: false,
                forgotten: 0
            }
        );
    }
    run.assert_census().await;
    run.reopen_clean().await;
    assert_eq!(
        run.step(delete_session(7, true)).await,
        Outcome::SessionDeleted {
            existed: false,
            forgotten: 0
        }
    );
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_session_delete_survives_every_stop() {
    survives_every_stop(
        Knobs::default(),
        &[
            encode_in(7, "The pager rotation starts Monday."),
            encode_in(7, "The pager rotation is weekly."),
            encode_in(8, "The incident review is open."),
        ],
        &[delete_session(7, false)],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restore_into_a_deleted_session_recreates_it_with_the_memory_counted() {
    survives_every_stop(
        Knobs::default(),
        &[
            encode_in(7, "The canteen serves soup on Monday."),
            encode_in(7, "The canteen closes at three."),
            delete_session(7, false),
        ],
        &[restore(0)],
    )
    .await;
}
