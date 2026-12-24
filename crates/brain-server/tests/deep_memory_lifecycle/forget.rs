//! FORGET: a soft forget moves a memory to `forgotten` with a restore
//! deadline, a hard forget takes it out of every read, the live count drops
//! exactly once per memory, and a repeated forget changes nothing.

use brain_protocol::*;

use crate::fixture::{
    encode, get, hard, memory_count, soft, survives_every_stop, Knobs, Outcome, Refusal, Run,
    SPACE, SUBJECT,
};

const TEXT: &str = "The station clock needs repair.";
const OTHER: &str = "The waiting room has new benches.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_soft_forget_moves_one_memory_to_forgotten_and_out_of_the_count() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(TEXT), encode(OTHER)]).await;
    assert_eq!(
        run.step(soft(0)).await,
        Outcome::Forgotten { already: false }
    );
    run.assert_census().await;
    assert_eq!(memory_count(run.client()).await, 1);
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgetting_a_forgotten_memory_answers_already_forgotten_and_keeps_its_deadline() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(TEXT), soft(0)]).await;
    let id = run.id(0);
    let deadline = run.tenant().deadlines[&id];
    for _ in 0..2 {
        let (_, response) = run
            .client()
            .call_admitted(RequestBody::Forget(ForgetRequest {
                memory_id: id,
                mode: ForgetMode::Soft,
                txn_id: None,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        let ResponseBody::Forget(answer) = response else {
            panic!("repeated FORGET: {response:?}");
        };
        assert!(answer.was_already_forgotten);
        assert_eq!(answer.restore_until, Some(deadline));
        assert_eq!(answer.edges_removed, 0);
    }
    run.model.apply(&soft(0));
    run.assert_census().await;
    run.reopen_clean().await;
    assert_eq!(
        run.step(soft(0)).await,
        Outcome::Forgotten { already: true }
    );
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hard_forget_after_a_soft_one_upgrades_without_a_second_decrement() {
    survives_every_stop(
        Knobs::default(),
        &[encode(TEXT), encode(OTHER), soft(0)],
        &[hard(0)],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_hard_forget_answers_already_forgotten() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(TEXT), encode(OTHER)]).await;
    assert_eq!(
        run.step(hard(0)).await,
        Outcome::Forgotten { already: false }
    );
    for op in [hard(0), soft(0)] {
        assert_eq!(run.step(op).await, Outcome::Forgotten { already: true });
    }
    run.assert_census().await;
    assert_eq!(memory_count(run.client()).await, 1);
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hard_forgotten_memory_is_absent_from_every_read() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&[encode(TEXT), hard(0)]).await;
    let id = run.id(0);
    for state in [
        MemoryListStateWire::Current,
        MemoryListStateWire::Superseded,
        MemoryListStateWire::Forgotten,
    ] {
        let (items, total) =
            crate::fixture::list_all(run.client(), state, MemoryListDirWire::Asc, 100).await;
        assert!(items.is_empty(), "{state:?}: {items:?}");
        assert_eq!(total, MemoryListTotalWire::Exact { value: 0 });
    }
    assert_eq!(get(run.client(), id).await.err(), Some(Refusal::NotFound));
    assert_eq!(
        crate::fixture::inspect(run.client(), id).await.err(),
        Some(Refusal::NotFound)
    );
    assert_eq!(memory_count(run.client()).await, 0);
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgetting_a_memory_the_space_never_held_is_not_found_and_changes_nothing() {
    let mut run = Run::start(Knobs::default()).await;
    run.step(encode(TEXT)).await;
    let stored = brain_core::MemoryId::from_raw(run.id(0));
    let never = brain_core::MemoryId::pack(
        stored.namespace().raw(),
        stored.slot(),
        stored.version().checked_add(1).expect("unused version"),
    )
    .raw();
    for mode in [ForgetMode::Soft, ForgetMode::Hard] {
        let (_, response) = run
            .client()
            .call_admitted(RequestBody::Forget(ForgetRequest {
                memory_id: never,
                mode,
                txn_id: None,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        assert_eq!(crate::fixture::refusal_of(response), Refusal::NotFound);
    }
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_soft_forget_survives_every_stop_with_its_restore_deadline() {
    survives_every_stop(Knobs::default(), &[encode(TEXT), encode(OTHER)], &[soft(0)]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_hard_forget_survives_every_stop() {
    survives_every_stop(Knobs::default(), &[encode(TEXT), encode(OTHER)], &[hard(1)]).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn identical_text_after_a_forget_is_a_new_memory() {
    survives_every_stop(
        Knobs::default(),
        &[encode(TEXT)],
        &[soft(0), encode(TEXT), hard(1), encode(TEXT)],
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forgetting_every_memory_leaves_an_empty_but_listed_space() {
    survives_every_stop(
        Knobs::default(),
        &[
            encode(TEXT),
            encode(OTHER),
            encode("The platform is closed."),
        ],
        &[soft(0), hard(1), soft(2), hard(2)],
    )
    .await;
}
