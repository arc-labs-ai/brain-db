//! What a shard's blocking pool guarantees when its futures are dropped, when
//! the pool itself is dropped, and when a thread's pool is chosen.
//!
//! - `cancellation`: a future dropped after its job reached the queue still
//!   runs the job and leaves the lane free; a future dropped while it waits
//!   for room passes a room it was granted to the next waiter, and its own job
//!   never runs; a result is handed out once.
//! - `shutdown`: dropping a pool runs every job already queued, and a future
//!   that outlives its pool still resolves.
//! - `install`: the first pool a thread uses stays its pool; a later install
//!   is refused and the refused pool handed back.
//!
//! Every wait is bounded, so a lost wakeup fails the test instead of hanging it.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use brain_blocking::{Blocking, Pool};
use brain_core::bounds::BlockingLanes;

const PATIENCE: Duration = Duration::from_secs(10);

/// Wakes the thread that polls, and counts how often it was woken.
struct Counting {
    thread: Thread,
    wakes: AtomicUsize,
}

impl Wake for Counting {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.wakes.fetch_add(1, Ordering::SeqCst);
        self.thread.unpark();
    }
}

fn counting_waker() -> (Arc<Counting>, Waker) {
    let counting = Arc::new(Counting {
        thread: thread::current(),
        wakes: AtomicUsize::new(0),
    });
    (Arc::clone(&counting), Waker::from(counting))
}

fn poll_once<R>(future: &mut Blocking<R>, waker: &Waker) -> Poll<R> {
    Pin::new(future).poll(&mut Context::from_waker(waker))
}

/// Drive every future to completion, or `None` once `patience` has passed
/// with any still pending.
fn finish_within<R>(mut pending: Vec<Blocking<R>>, patience: Duration) -> Option<Vec<R>> {
    let (_, waker) = counting_waker();
    let deadline = Instant::now() + patience;
    let mut done = Vec::with_capacity(pending.len());
    while !pending.is_empty() {
        let mut i = 0;
        while i < pending.len() {
            match poll_once(&mut pending[i], &waker) {
                Poll::Ready(value) => {
                    done.push(value);
                    drop(pending.swap_remove(i));
                }
                Poll::Pending => i += 1,
            }
        }
        if pending.is_empty() {
            break;
        }
        if Instant::now() >= deadline {
            return None;
        }
        thread::park_timeout(Duration::from_millis(20));
    }
    Some(done)
}

fn finish_all<R>(pending: Vec<Blocking<R>>) -> Vec<R> {
    finish_within(pending, PATIENCE).expect("every offloaded job resolves")
}

fn wait_until(what: &str, mut holds: impl FnMut() -> bool) {
    let deadline = Instant::now() + PATIENCE;
    while !holds() {
        assert!(Instant::now() < deadline, "timed out waiting until {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

/// A counting gate: each held job takes one permit before it returns.
#[derive(Default)]
struct Permits {
    count: Mutex<usize>,
    released: Condvar,
}

impl Permits {
    fn take(&self) {
        let mut count = self.count.lock().unwrap();
        while *count == 0 {
            count = self.released.wait(count).unwrap();
        }
        *count -= 1;
    }

    fn release(&self, permits: usize) {
        *self.count.lock().unwrap() += permits;
        self.released.notify_all();
    }
}

fn held_job(permits: &Arc<Permits>, value: u32) -> impl FnOnce() -> u32 + Send + 'static {
    let permits = Arc::clone(permits);
    move || {
        permits.take();
        value
    }
}

/// A pool of one core: one lane kept, at most two lanes and two queued jobs.
fn one_core_pool(name: &str) -> (Pool, BlockingLanes) {
    let lanes = BlockingLanes::for_machine(Some(1), 1);
    assert_eq!((lanes.min(), lanes.ceiling()), (1, 2));
    (Pool::new(lanes, name), lanes)
}

/// A pool whose two lanes each hold a job and whose queue holds two more, so
/// the next offload waits unsent. The pool has measured a job's run time
/// first, so a second lane is granted behind a held one.
struct Saturated {
    pool: Pool,
    permits: Arc<Permits>,
    holding: Vec<Blocking<u32>>,
}

fn saturated(name: &str) -> Saturated {
    let (pool, lanes) = one_core_pool(name);
    let measured = (0..4)
        .map(|i| {
            pool.spawn(move || {
                thread::sleep(Duration::from_millis(2));
                i
            })
        })
        .collect();
    finish_all(measured);
    let permits = Arc::new(Permits::default());
    let mut holding: Vec<_> = (0..2).map(|i| pool.spawn(held_job(&permits, i))).collect();
    wait_until("both lanes hold a job", || {
        let stats = pool.stats();
        stats.lanes == lanes.ceiling() && stats.idle == 0 && stats.queued == 0
    });
    holding.extend((2..4).map(|i| pool.spawn(held_job(&permits, i))));
    let stats = pool.stats();
    assert_eq!(
        stats.queued,
        lanes.ceiling(),
        "the queue is full: {stats:?}"
    );
    Saturated {
        pool,
        permits,
        holding,
    }
}

/// A job that records that it ran.
fn flagging_job(ran: &Arc<AtomicBool>, value: u32) -> impl FnOnce() -> u32 + Send + 'static {
    let ran = Arc::clone(ran);
    move || {
        ran.store(true, Ordering::SeqCst);
        value
    }
}

mod cancellation {
    use super::*;

    #[test]
    fn a_job_whose_future_is_dropped_after_it_was_queued_still_runs() {
        let (pool, _) = one_core_pool("blk-drop-queued");
        let ran = Arc::new(AtomicBool::new(false));
        drop(pool.spawn(flagging_job(&ran, 1)));
        wait_until("the dropped future's job ran", || {
            ran.load(Ordering::SeqCst)
        });
        assert_eq!(
            finish_all(vec![pool.spawn(|| 7u32)]),
            vec![7],
            "the lane that ran an unawaited job serves the next one"
        );
    }

    #[test]
    fn a_job_dropped_while_queued_behind_held_lanes_runs_once_a_lane_frees() {
        let Saturated {
            pool,
            permits,
            holding,
        } = saturated("blk-drop-behind");
        // The queue is full, so free one place first: one held job returns.
        permits.release(1);
        wait_until("a queued job took the freed lane", || {
            pool.stats().queued < 2
        });
        let ran = Arc::new(AtomicBool::new(false));
        // Never polled: the lane finishes the job into a slot no waker waits on.
        drop(pool.spawn(flagging_job(&ran, 9)));
        assert!(pool.stats().queued >= 1, "the dropped job is still queued");
        permits.release(usize::MAX / 2);
        wait_until("the dropped job ran", || ran.load(Ordering::SeqCst));
        let mut done = finish_all(holding);
        done.sort_unstable();
        assert_eq!(done, vec![0, 1, 2, 3]);
        assert_eq!(finish_all(vec![pool.spawn(|| 5u32)]), vec![5]);
    }

    #[test]
    fn a_waiter_dropped_after_it_was_granted_room_passes_the_room_on() {
        let Saturated {
            pool,
            permits,
            mut holding,
        } = saturated("blk-pass-room");
        let dropped_ran = Arc::new(AtomicBool::new(false));
        let (first_wakes, first_waker) = counting_waker();
        let (next_wakes, next_waker) = counting_waker();
        let mut first = pool.spawn(flagging_job(&dropped_ran, 100));
        let mut next = pool.spawn(held_job(&permits, 4));
        assert!(poll_once(&mut first, &first_waker).is_pending());
        assert!(poll_once(&mut next, &next_waker).is_pending());
        assert_eq!(pool.stats().queued, 2, "both waiters are still unsent");

        // One lane finishes and takes a queued job: the oldest waiter is
        // granted the room that leaves.
        permits.release(1);
        wait_until("the first waiter is granted room", || {
            first_wakes.wakes.load(Ordering::SeqCst) > 0
        });
        assert_eq!(next_wakes.wakes.load(Ordering::SeqCst), 0);

        drop(first);
        assert!(
            next_wakes.wakes.load(Ordering::SeqCst) > 0,
            "the dropped waiter's room went to the next one waiting"
        );
        assert!(
            poll_once(&mut next, &next_waker).is_pending(),
            "the next waiter's job is queued behind held lanes"
        );
        holding.push(next);
        permits.release(usize::MAX / 2);
        let mut done = finish_within(holding, PATIENCE)
            .expect("no waiter is left parked once the room is passed on");
        done.sort_unstable();
        assert_eq!(done, vec![0, 1, 2, 3, 4]);
        assert!(
            !dropped_ran.load(Ordering::SeqCst),
            "a job dropped before it reached the queue never runs"
        );
    }

    #[test]
    fn a_waiter_dropped_before_it_was_granted_room_wakes_no_one() {
        let Saturated {
            pool,
            permits,
            holding,
        } = saturated("blk-withdraw");
        let dropped_ran = Arc::new(AtomicBool::new(false));
        let (_, dropped_waker) = counting_waker();
        let (next_wakes, next_waker) = counting_waker();
        let mut dropped = pool.spawn(flagging_job(&dropped_ran, 100));
        let mut next = pool.spawn(|| 4u32);
        assert!(poll_once(&mut dropped, &dropped_waker).is_pending());
        assert!(poll_once(&mut next, &next_waker).is_pending());

        drop(dropped);
        assert_eq!(
            next_wakes.wakes.load(Ordering::SeqCst),
            0,
            "a waiter never granted room has none to pass on"
        );
        permits.release(usize::MAX / 2);
        wait_until("the remaining waiter is granted room", || {
            next_wakes.wakes.load(Ordering::SeqCst) > 0
        });
        let mut all = holding;
        all.push(next);
        let mut done = finish_all(all);
        done.sort_unstable();
        assert_eq!(done, vec![0, 1, 2, 3, 4]);
        assert!(!dropped_ran.load(Ordering::SeqCst));
    }

    #[test]
    fn a_result_polled_again_after_it_was_taken_panics_naming_why() {
        let (pool, _) = one_core_pool("blk-taken");
        let (_, waker) = counting_waker();
        let mut future = pool.spawn(|| 3u32);
        let deadline = Instant::now() + PATIENCE;
        loop {
            if let Poll::Ready(value) = poll_once(&mut future, &waker) {
                assert_eq!(value, 3);
                break;
            }
            assert!(Instant::now() < deadline, "the job never finished");
            thread::park_timeout(Duration::from_millis(5));
        }
        let again = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = poll_once(&mut future, &waker);
        }));
        let payload = again.expect_err("a second poll of a taken result panics");
        let message = payload
            .downcast_ref::<&str>()
            .map(|message| (*message).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        assert!(message.contains("taken"), "{message}");
    }
}

mod shutdown {
    use super::*;

    #[test]
    fn dropping_a_pool_runs_every_job_already_queued() {
        let Saturated {
            pool,
            permits,
            holding,
        } = saturated("blk-drain");
        drop(pool);
        permits.release(usize::MAX / 2);
        let mut done = finish_all(holding);
        done.sort_unstable();
        assert_eq!(
            done,
            vec![0, 1, 2, 3],
            "a dropped pool's lanes finish the queued jobs before they exit"
        );
    }

    #[test]
    fn a_future_whose_job_waited_unsent_still_resolves_after_its_pool_is_dropped() {
        let Saturated {
            pool,
            permits,
            mut holding,
        } = saturated("blk-late");
        let ran = Arc::new(AtomicBool::new(false));
        let (_, waker) = counting_waker();
        let mut late = pool.spawn(flagging_job(&ran, 4));
        assert!(
            poll_once(&mut late, &waker).is_pending(),
            "the queue is full"
        );
        drop(pool);
        permits.release(usize::MAX / 2);
        holding.push(late);
        let mut done = finish_within(holding, PATIENCE)
            .expect("a job submitted after its pool was dropped runs, never hangs");
        done.sort_unstable();
        assert_eq!(done, vec![0, 1, 2, 3, 4]);
        assert!(ran.load(Ordering::SeqCst));
    }

    #[test]
    fn a_future_that_outlives_its_idle_pool_still_resolves() {
        let (pool, _) = one_core_pool("blk-outlive");
        let future = pool.spawn(|| {
            thread::sleep(Duration::from_millis(20));
            11u32
        });
        drop(pool);
        assert_eq!(finish_all(vec![future]), vec![11]);
    }
}

mod install {
    use super::*;

    #[test]
    fn a_pool_installed_after_the_first_offload_is_refused_and_handed_back() {
        assert_eq!(finish_all(vec![brain_blocking::spawn(|| 1u32)]), vec![1]);
        let first = brain_blocking::stats().expect("the first offload built a pool");
        let other_cores = first.ceiling + 3;
        let other = Pool::new(
            BlockingLanes::for_machine(Some(other_cores), 1),
            "blk-late-install",
        );
        let refused = brain_blocking::install(other).expect_err("the thread already has a pool");
        assert_eq!(
            refused.stats().ceiling,
            2 * other_cores,
            "the refused pool comes back whole"
        );
        assert_eq!(finish_all(vec![brain_blocking::spawn(|| 2u32)]), vec![2]);
        let after = brain_blocking::stats().expect("the thread's pool");
        assert_eq!(
            (after.min, after.ceiling),
            (first.min, first.ceiling),
            "the first pool stays the thread's pool"
        );
    }

    #[test]
    fn a_pool_installed_before_the_first_offload_serves_every_offload() {
        assert!(
            brain_blocking::stats().is_none(),
            "a fresh thread has no pool"
        );
        let lanes = BlockingLanes::for_machine(Some(3), 3);
        let pool = Pool::new(lanes, "blk-installed");
        assert!(brain_blocking::install(pool).is_ok());
        let jobs = (0..4u32)
            .map(|i| brain_blocking::spawn(move || i))
            .collect();
        let mut done = finish_all(jobs);
        done.sort_unstable();
        assert_eq!(done, vec![0, 1, 2, 3]);
        let stats = brain_blocking::stats().expect("the installed pool");
        assert_eq!((stats.min, stats.ceiling), (lanes.min(), lanes.ceiling()));
        let second = Pool::new(BlockingLanes::for_machine(Some(1), 1), "blk-second");
        assert!(
            brain_blocking::install(second).is_err(),
            "an installed pool is never replaced"
        );
    }
}
