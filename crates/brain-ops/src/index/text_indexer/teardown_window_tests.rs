//! A stopping text indexer retries writer checkouts for one writer release
//! bound plus one retry delay cap, so a holder that gives an idle writer back
//! at the bound is still met by a retry, and shard teardown waits one more
//! release bound past that for the final commit, whatever the indexer's own
//! commit interval.

use std::time::Duration;

use super::{shutdown_retry_window, teardown_flush_wait, CHECKOUT_RETRY_CAP};

const BOUNDS: [Duration; 6] = [
    Duration::ZERO,
    Duration::from_millis(1),
    Duration::from_millis(250),
    Duration::from_secs(1),
    Duration::from_millis(4_500),
    Duration::from_secs(60),
];

#[test]
fn a_stopping_indexer_retries_for_one_release_bound_and_one_retry_delay() {
    for bound in BOUNDS {
        let writers = brain_index::WriterPermits::new(1, bound);
        assert_eq!(
            shutdown_retry_window(&writers),
            bound + CHECKOUT_RETRY_CAP,
            "release bound {bound:?}"
        );
    }
}

#[test]
fn teardown_waits_one_release_bound_past_the_retry_window_for_the_final_commit() {
    for bound in BOUNDS {
        let writers = brain_index::WriterPermits::new(1, bound);
        assert_eq!(
            teardown_flush_wait(&writers),
            shutdown_retry_window(&writers) + bound,
            "release bound {bound:?}"
        );
    }
}

#[test]
fn the_teardown_wait_saturates_instead_of_overflowing() {
    let writers = brain_index::WriterPermits::new(1, Duration::MAX);
    assert_eq!(shutdown_retry_window(&writers), Duration::MAX);
    assert_eq!(teardown_flush_wait(&writers), Duration::MAX);
}
