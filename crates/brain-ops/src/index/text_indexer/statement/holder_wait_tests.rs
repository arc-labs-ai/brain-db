//! While every pooled writer is checked out, the statement indexer wakes at
//! least once per the pool's release bound, the bound the pool promises a
//! waiter, whatever that bound and the indexer's own commit interval are.

use std::time::Duration;

use super::holder_wait;

fn exhausted(release_bound: Duration) -> (brain_index::WriterPermits, brain_index::WriterPermit) {
    let pool = brain_index::WriterPermits::new(1, release_bound);
    let held = pool.try_acquire().expect("one free writer");
    assert_eq!(pool.available(), 0);
    (pool, held)
}

#[test]
fn an_exhausted_pool_wakes_its_holder_within_the_release_bound() {
    for bound in [
        Duration::from_millis(10),
        Duration::from_millis(250),
        Duration::from_secs(5),
        Duration::from_secs(60),
    ] {
        let (pool, _held) = exhausted(bound);
        assert_eq!(
            holder_wait(Duration::from_secs(600), &pool),
            bound,
            "release bound {bound:?}"
        );
    }
}

#[test]
fn a_commit_deadline_sooner_than_the_release_bound_still_wakes_the_holder_at_it() {
    let (pool, _held) = exhausted(Duration::from_secs(5));
    let until_commit = Duration::from_millis(40);
    assert_eq!(holder_wait(until_commit, &pool), until_commit);
}

#[test]
fn a_pool_with_a_free_writer_leaves_the_holder_asleep_until_its_commit_deadline() {
    let pool = brain_index::WriterPermits::new(2, Duration::from_millis(10));
    let _held = pool.try_acquire().expect("a free writer");
    let until_commit = Duration::from_secs(600);
    assert_eq!(holder_wait(until_commit, &pool), until_commit);
}
