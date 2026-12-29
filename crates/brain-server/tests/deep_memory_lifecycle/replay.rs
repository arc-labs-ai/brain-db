//! WAL replay: a server stopped after its writes are acknowledged recovers
//! each one exactly once. The lead this pins: replay re-filed an ENCODE under
//! a second timeline key (its creation time re-read from the record header),
//! so the memory listed twice and `memory_count` rose on every replay.

use brain_protocol::*;

use crate::fixture::{encode, hard, history, memory_count, soft, supersede, Knobs, Op, Run};

fn texts(n: usize) -> Vec<Op> {
    (0..n)
        .map(|at| encode(&format!("Ledger entry {at} was countersigned.")))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_encode_replays_into_exactly_one_listed_row() {
    let mut run = Run::start(Knobs::default()).await;
    run.killed_after(&[encode("The night shift signed the register.")])
        .await;
    run.assert_census().await;
    assert_eq!(memory_count(run.client()).await, 1);
    let id = run.id(0);
    let stored = history(run.client(), id)
        .await
        .into_iter()
        .filter(|entry| entry.change == MemoryHistoryKind::Stored)
        .count();
    assert_eq!(stored, 1, "replay journals the write once");
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn replaying_the_same_log_again_and_again_never_inflates_the_count() {
    let mut run = Run::start(Knobs::default()).await;
    run.killed_after(&texts(3)).await;
    run.assert_census().await;
    for _ in 0..3 {
        run.killed_after(&[]).await;
        run.assert_census().await;
        assert_eq!(memory_count(run.client()).await, 3);
    }
    run.reopen_clean().await;
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_checkpoint_between_writes_recovers_each_write_once() {
    let mut run = Run::start(Knobs::default()).await;
    let ops = texts(4);
    run.killed_after(&[
        ops[0].clone(),
        ops[1].clone(),
        Op::Checkpoint,
        ops[2].clone(),
        ops[3].clone(),
    ])
    .await;
    run.assert_census().await;
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.killed_after(&[Op::Checkpoint]).await;
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clean_restart_keeps_every_ingestion_time_and_timeline_slot() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&texts(5)).await;
    let before = crate::fixture::exact_listing(run.client()).await.current;
    for _ in 0..2 {
        run.reopen_clean().await;
        let after = crate::fixture::exact_listing(run.client()).await.current;
        assert_eq!(
            after
                .iter()
                .map(|item| (item.memory_id, item.ingested_at))
                .collect::<Vec<_>>(),
            before
                .iter()
                .map(|item| (item.memory_id, item.ingested_at))
                .collect::<Vec<_>>(),
            "a restart moves no memory on the timeline"
        );
        run.assert_census().await;
    }
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_list_reports_the_replayed_count_before_the_space_is_read() {
    let mut run = Run::start(Knobs::default()).await;
    run.steps(&texts(2)).await;
    run.reopen_clean().await;
    run.killed_after(&texts(5)[2..]).await;
    assert_eq!(
        memory_count(run.client()).await,
        5,
        "the first read after the replay is SPACE_LIST"
    );
    run.assert_census().await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_killed_mixed_lifecycle_replays_to_the_same_census() {
    let mut run = Run::start(Knobs::default()).await;
    let mut ops = texts(5);
    ops.extend([
        supersede(1, "Ledger entry 1 was struck and rewritten."),
        soft(2),
        hard(3),
        soft(5),
    ]);
    run.killed_after(&ops).await;
    run.assert_census().await;
    run.killed_after(&[]).await;
    run.assert_census().await;
    run.reopen_clean().await;
    run.assert_census().await;
    for (of, expected) in [(0, 1), (1, 2), (2, 2)] {
        let id = run.id(of);
        let changes: Vec<_> = history(run.client(), id)
            .await
            .into_iter()
            .map(|entry| entry.change)
            .filter(|change| {
                matches!(
                    change,
                    MemoryHistoryKind::Stored
                        | MemoryHistoryKind::Superseded
                        | MemoryHistoryKind::Forgotten
                )
            })
            .collect();
        assert_eq!(
            changes.len(),
            expected,
            "memory {of} journals each lifecycle change once: {changes:?}"
        );
    }
    run.finish().await;
}
