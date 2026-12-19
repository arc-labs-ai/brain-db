//! How many embedding passes one shard may have inside its model at once.
//!
//! A dispatcher that runs its model on the calling thread occupies a blocking
//! lane for the whole pass, so the number of passes a shard may run at once is
//! the width of the pool those lanes come from. Refusing a request the right to
//! open its own pass is what makes a batch form: a request that finds no room
//! waits and is collected by a pass already running, which is worth the
//! amortisation a shared forward pass gives back.
//!
//! This crate cannot see that pool. The pool belongs to the executor the
//! process builds per shard, and the figure arrives from outside through
//! [`configure`], exactly as the lexical writer heaps arrive at
//! `brain_ops::index::text_indexer::writer_heap` and the redb page caches at
//! `brain_metadata::page_cache`.
//!
//! What this module owns is the answer for a process nobody configured:
//! benchmarks, tooling, tests, and anything else that embeds without a startup
//! path. Those run on an executor built with glommio's own default pool, which
//! is one thread wide.
//!
//! A dispatcher that reaches its model over the network is not bound by this
//! at all — its request parks on a socket and occupies no lane — and reports
//! its own number through
//! [`Dispatcher::max_concurrent_passes`](crate::Dispatcher::max_concurrent_passes).

use std::sync::OnceLock;

/// Passes allowed when nothing configured a pool width.
///
/// Glommio builds an executor's blocking pool one thread wide unless the
/// builder says otherwise, and a second pass admitted against a one-thread
/// pool queues inside it: it amortises nothing and delays the pass in front of
/// it.
const DEFAULT_CONCURRENT_PASSES: usize = 1;

static PASSES: OnceLock<usize> = OnceLock::new();

/// Set the blocking-pool width every shard in this process runs. First call
/// wins.
///
/// Must run before any shard embeds. A later call is ignored rather than
/// panicking — a process already serving writes must not die over a tuning
/// value — and the returned flag lets the caller log that its number did not
/// take.
///
/// A width of zero is raised to one: a bound of zero admits no pass at all and
/// every write would wait for a collector that can never start.
pub fn configure(width: usize) -> bool {
    PASSES.set(bound(width)).is_ok()
}

/// The bound a pool of `width` lanes admits.
fn bound(width: usize) -> usize {
    width.max(1)
}

/// Passes a shard in this process may have inside the model at once.
///
/// Fixed on first read for the life of the process: every request on a shard
/// is admitted against the same bound, or the count of what is running stops
/// describing what the pool can hold.
#[must_use]
pub fn max_concurrent_passes() -> usize {
    *PASSES.get_or_init(|| DEFAULT_CONCURRENT_PASSES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_admits_one_pass() {
        // glommio's own pool is one thread wide, and a second pass admitted
        // against it queues rather than runs.
        const { assert!(DEFAULT_CONCURRENT_PASSES == 1) }
    }

    #[test]
    fn a_pool_of_no_lanes_still_admits_one_pass() {
        // A bound of zero admits no pass at all: every write on the shard
        // would wait to be collected by a collector that can never start.
        assert_eq!(bound(0), 1);
    }

    #[test]
    fn a_pool_is_bounded_by_its_own_lanes() {
        for width in 1..=16 {
            assert_eq!(bound(width), width);
        }
    }

    #[test]
    fn whatever_is_in_force_admits_at_least_one_pass() {
        // A bound of zero is not a degraded mode: no request could ever
        // collect a batch, so every write on the shard would wait forever.
        assert!(max_concurrent_passes() >= 1);
    }

    #[test]
    fn the_width_is_the_same_number_every_time_it_is_asked_for() {
        assert_eq!(max_concurrent_passes(), max_concurrent_passes());
    }

    #[test]
    fn the_first_caller_decides_and_a_later_one_is_told_it_lost() {
        // Whoever gets there first decides. A later caller is reported the
        // failure rather than silently ignored, because a process running a
        // width nobody chose is worth a log line.
        let settled = max_concurrent_passes();
        assert!(
            !configure(settled + 7),
            "a settled width cannot be replaced"
        );
        assert_eq!(max_concurrent_passes(), settled);
    }
}
