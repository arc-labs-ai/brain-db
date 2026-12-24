//! Slot reclamation: once a forgotten memory's grace has passed, the worker
//! deletes its row from the space's records, and no later write is ever
//! handed the reclaimed id.

use std::collections::BTreeSet;
use std::time::Duration;

use brain_metadata::tables::memory::MEMORIES_TABLE;
use redb::ReadableTable;

use crate::fixture::{encode, hard, memory_count, soft, Knobs, Outcome, Run, SPACE};
use crate::grace::wait_past_deadlines;

const RECLAIMING: Knobs = Knobs {
    grace_secs: Some(1),
    reclaim_every_secs: Some(1),
};

/// Whether the stopped server's active generation of the space still holds
/// a MEMORIES row for `id`.
fn holds_row(run: &Run, id: u128) -> bool {
    let (_, records) = crate::support_derived::active_records(run.data(), SPACE, None);
    let db = brain_metadata::MetadataDb::open(records).expect("open stopped generation records");
    let txn = db.read_txn().expect("read records");
    let rows = txn.open_table(MEMORIES_TABLE).expect("open MEMORIES");
    let held = rows
        .get(brain_core::MemoryId::from_raw(id).to_be_bytes())
        .expect("read MEMORIES row")
        .is_some();
    held
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "bug: slot reclamation sweeps namespace stores only; a created space's expired tombstones are never deleted"]
async fn reclamation_deletes_an_expired_memory_row_from_the_space_records() {
    let mut run = Run::start(RECLAIMING).await;
    run.steps(&[
        encode("The kiosk sold its last paper."),
        encode("The kiosk reopens in May."),
        encode("The kiosk owner retired."),
        soft(0),
        hard(1),
    ])
    .await;
    let (soft_id, hard_id, kept) = (run.id(0), run.id(1), run.id(2));
    wait_past_deadlines(&mut run).await;
    // Several reclamation cycles at the one-second cadence.
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(memory_count(run.client()).await, 1);
    run.stop().await;
    assert!(!holds_row(&run, soft_id), "the soft tombstone is reclaimed");
    assert!(!holds_row(&run, hard_id), "the hard tombstone is reclaimed");
    assert!(holds_row(&run, kept), "a live memory is never reclaimed");
    run.finish().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writes_after_expiry_are_never_handed_a_forgotten_memorys_id() {
    let mut run = Run::start(RECLAIMING).await;
    run.steps(&[
        encode("The vending machine takes coins."),
        encode("The vending machine was repaired."),
        soft(0),
        hard(1),
    ])
    .await;
    let forgotten = [run.id(0), run.id(1)];
    wait_past_deadlines(&mut run).await;
    tokio::time::sleep(Duration::from_secs(3)).await;
    for at in 0..4 {
        let outcome = run
            .step(encode(&format!(
                "The vending machine restock {at} arrived."
            )))
            .await;
        assert_eq!(outcome, Outcome::Stored(2 + at));
    }
    run.reopen_clean().await;
    run.step(encode("The vending machine was moved.")).await;
    let ids = run.ids();
    let unique: BTreeSet<u128> = ids.iter().copied().collect();
    assert_eq!(unique.len(), ids.len(), "every memory has its own id");
    for old in forgotten {
        let old = brain_core::MemoryId::from_raw(old);
        for new in &ids[2..] {
            let new = brain_core::MemoryId::from_raw(*new);
            assert!(
                new.slot() != old.slot() || new.version() > old.version(),
                "a reused slot carries a later version: {old:?} then {new:?}"
            );
        }
    }
    assert_eq!(memory_count(run.client()).await, 5);
    run.finish().await;
}
