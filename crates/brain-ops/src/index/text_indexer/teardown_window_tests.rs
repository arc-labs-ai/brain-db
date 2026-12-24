//! A stopping text indexer stops retrying writer checkouts one writer release
//! bound before shard teardown stops waiting for it, whatever its own commit
//! interval, so a writer given back at the bound still leaves its last commit
//! and its report of what stayed uncommitted inside the teardown wait.

use std::time::Duration;

use super::{shutdown_retry_window, TEARDOWN_FLUSH_WAIT};

#[test]
fn the_shutdown_retry_window_and_one_writer_release_bound_fit_inside_the_teardown_wait() {
    for bound in [
        Duration::from_millis(1),
        Duration::from_millis(250),
        Duration::from_secs(1),
        Duration::from_millis(4_500),
    ] {
        let writers = brain_index::WriterPermits::new(1, bound);
        assert_eq!(
            shutdown_retry_window(&writers) + bound,
            TEARDOWN_FLUSH_WAIT,
            "release bound {bound:?}"
        );
    }
}

#[test]
fn a_writer_release_bound_at_or_past_the_teardown_wait_leaves_no_shutdown_retry() {
    for bound in [TEARDOWN_FLUSH_WAIT, TEARDOWN_FLUSH_WAIT * 3] {
        let writers = brain_index::WriterPermits::new(1, bound);
        assert_eq!(shutdown_retry_window(&writers), Duration::ZERO);
    }
}
