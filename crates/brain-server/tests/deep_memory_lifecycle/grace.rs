//! Forget grace: once a soft forget's restore deadline passes, the memory
//! leaves every read, RESTORE is refused, and no reopen brings it back.

use std::time::Duration;

use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::*;

use crate::fixture::{
    encode, exact_listing, get, ids_of, inspect, memory_count, restore, soft, Knobs, Outcome,
    Refusal, Run, SPACE, SUBJECT,
};

const GRACE_SECS: u64 = 1;

/// Wait until the restore deadline of every soft forget answered so far has
/// passed by the wall clock.
pub async fn wait_past_deadlines(run: &mut Run) {
    let latest = run
        .tenant()
        .deadlines
        .values()
        .copied()
        .max()
        .expect("a soft forget was answered");
    loop {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos() as u64;
        if now > latest {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
}

async fn assert_expired(run: &mut Run, expired: u128, kept: &[u128]) {
    let listing = exact_listing(run.client()).await;
    assert_eq!(ids_of(&listing.current), kept);
    assert!(listing.superseded.is_empty());
    assert!(
        listing.forgotten.is_empty(),
        "an expired tombstone is not restorable, so not listed: {:?}",
        ids_of(&listing.forgotten)
    );
    assert_eq!(
        get(run.client(), expired).await.err(),
        Some(Refusal::NotFound)
    );
    assert_eq!(
        inspect(run.client(), expired).await.err(),
        Some(Refusal::NotFound)
    );
    assert_eq!(memory_count(run.client()).await, kept.len() as u64);
    let (_, response) = run
        .client()
        .call_admitted(RequestBody::Restore(RestoreRequest {
            memory_id: expired,
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert_eq!(
        crate::fixture::refusal_of(response),
        Refusal::Lifecycle(MemoryLifecycleReason::RestoreWindowClosed)
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_past_its_grace_leaves_every_read_and_cannot_be_restored() {
    let mut run = Run::start(Knobs::grace(GRACE_SECS)).await;
    run.steps(&[
        encode("The permit expires at midnight."),
        encode("The office stamps permits."),
        soft(0),
    ])
    .await;
    let (expired, kept) = (run.id(0), run.id(1));
    let deadline = run.tenant().deadlines[&expired];
    let row = get(run.client(), expired).await.expect("inside the window");
    let MemoryLifecycleWire::Forgotten {
        forgotten_at,
        restore_until,
    } = row.memory.lifecycle
    else {
        panic!("soft-forgotten: {row:?}");
    };
    assert_eq!(restore_until, Some(deadline));
    assert_eq!(deadline, forgotten_at + GRACE_SECS * 1_000_000_000);
    wait_past_deadlines(&mut run).await;
    assert_expired(&mut run, expired, &[kept]).await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_expired_memory_stays_gone_after_every_reopen() {
    let mut run = Run::start(Knobs::grace(GRACE_SECS)).await;
    run.steps(&[
        encode("The lease ends in March."),
        encode("The keys are returned."),
    ])
    .await;
    run.killed_after(&[soft(0)]).await;
    let (expired, kept) = (run.id(0), run.id(1));
    wait_past_deadlines(&mut run).await;
    assert_expired(&mut run, expired, &[kept]).await;
    run.reopen_clean().await;
    assert_expired(&mut run, expired, &[kept]).await;
    run.killed_after(&[]).await;
    assert_expired(&mut run, expired, &[kept]).await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn identical_text_after_expiry_is_a_new_current_memory() {
    let text = "The ticket office moved upstairs.";
    let mut run = Run::start(Knobs::grace(GRACE_SECS)).await;
    run.steps(&[encode(text), soft(0)]).await;
    wait_past_deadlines(&mut run).await;
    assert_eq!(run.step(encode(text)).await, Outcome::Stored(1));
    let expired = run.id(0);
    let fresh = run.id(1);
    assert_ne!(expired, fresh);
    assert_expired(&mut run, expired, &[fresh]).await;
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restore_inside_the_window_succeeds_under_a_short_grace() {
    let mut run = Run::start(Knobs::grace(30)).await;
    run.steps(&[encode("The gate code changed today."), soft(0)])
        .await;
    assert_eq!(
        run.step(restore(0)).await,
        Outcome::Restored(RestoreOutcome::Restored)
    );
    run.assert_census().await;
    run.finish().await;
}
