//! # brain-blocking
//!
//! The pool a shard moves blocking work off its reactor to: staging and
//! applying writes and derivation records, redb commits, embeds, lexical
//! commits, and every other offload.
//!
//! Each thread that offloads gets its own pool, so a shard's pool is its own:
//! no shard waits on another's queue. A pool runs between the lanes
//! [`brain_core::bounds::MachineBounds::blocking_lanes`] gives it:
//!
//! - it keeps its share of the cores however idle it is, and grants a lane
//!   below that share whenever a job finds every lane busy;
//! - above that share it adds a lane only when the oldest queued job has
//!   waited longer than a job takes to run, the process has a core to spare
//!   for the job's measured CPU share, and the lanes stay under the limit the
//!   jobs' measured waiting share allows. A lane held past a job's run time
//!   is not counted as doing work, and while fewer lanes than the share are
//!   doing work a lane is added without the CPU check. A watcher thread, started only while
//!   a queued job is short of that wait, looks again when it is reached, so a
//!   lone job behind held lanes is not left waiting for the next offload;
//! - a lane above the share retires once it has been idle for as long as the
//!   pool's whole ceiling of jobs would take to run on it.
//!
//! The queue holds at most one job per lane the pool can grow to. A job
//! offloaded to a full queue waits, unsent, until a lane takes one: a burst is
//! held back at the shard rather than growing the pool or the queue.
//!
//! A job that panics re-raises the panic where its result is awaited.

#![allow(clippy::module_name_repetitions, clippy::missing_panics_doc)]

mod clock;
mod meter;
mod pool;
mod task;

pub use pool::{Pool, PoolStats};
pub use task::Blocking;

use std::cell::OnceCell;

thread_local! {
    static POOL: OnceCell<Pool> = const { OnceCell::new() };
}

/// Run `job` on the calling thread's pool and resolve to what it returns.
///
/// The pool is built on the thread's first offload, from the bounds in force
/// ([`brain_core::bounds::active`]). The job starts even if the returned
/// future is never awaited, once it has reached the queue; a job still waiting
/// for room in a full queue is dropped with its future.
pub fn spawn<F, R>(job: F) -> Blocking<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    POOL.with(|pool| pool.get_or_init(Pool::for_current_thread).spawn(job))
}

/// Give the calling thread `pool` for every offload it makes. Refused, and
/// `pool` handed back, once the thread has a pool.
pub fn install(pool: Pool) -> Result<(), Pool> {
    POOL.with(|held| held.set(pool))
}

/// The calling thread's pool, if it has offloaded anything.
#[must_use]
pub fn stats() -> Option<PoolStats> {
    POOL.with(|pool| pool.get().map(Pool::stats))
}
