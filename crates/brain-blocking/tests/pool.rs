//! A shard's blocking pool grows under a sustained queue, shrinks when idle,
//! stays inside the range the machine gives it, and holds a burst back at its
//! queue.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use brain_blocking::{Blocking, Pool};
use brain_core::bounds::BlockingLanes;

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Drive every future to completion on this thread, in order of completion.
fn finish_all<R>(mut pending: Vec<Blocking<R>>) -> Vec<R> {
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut done = Vec::with_capacity(pending.len());
    while !pending.is_empty() {
        let mut i = 0;
        while i < pending.len() {
            match Pin::new(&mut pending[i]).poll(&mut cx) {
                Poll::Ready(value) => {
                    done.push(value);
                    drop(pending.swap_remove(i));
                }
                Poll::Pending => i += 1,
            }
        }
        if !pending.is_empty() {
            thread::park_timeout(Duration::from_millis(50));
        }
    }
    done
}

fn wait_until(what: &str, mut holds: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !holds() {
        assert!(Instant::now() < deadline, "timed out waiting until {what}");
        thread::sleep(Duration::from_millis(10));
    }
}

/// Jobs that wait on the device rather than run: the pool may grow to its
/// ceiling for them.
fn waiting_job(d: Duration) -> impl FnOnce() + Send + 'static {
    move || thread::sleep(d)
}

#[test]
fn a_sustained_queue_grows_the_pool_and_an_idle_pool_shrinks_to_its_minimum() {
    let lanes = BlockingLanes::for_machine(Some(4), 4);
    let pool = Pool::new(lanes, "blk-grow");
    let jobs = (0..60)
        .map(|_| pool.spawn(waiting_job(Duration::from_millis(20))))
        .collect();
    finish_all(jobs);
    let grown = pool.stats();
    assert!(
        grown.peak > lanes.min(),
        "a queue that outlasts a job's run grows the pool: {grown:?}"
    );
    assert!(grown.peak <= lanes.ceiling(), "{grown:?}");
    wait_until("the idle lanes above the minimum retire", || {
        pool.stats().lanes == lanes.min()
    });
}

#[test]
fn the_pool_never_runs_more_lanes_than_its_ceiling() {
    let lanes = BlockingLanes::for_machine(Some(2), 1);
    let pool = Pool::new(lanes, "blk-ceiling");
    let running = Arc::new(AtomicUsize::new(0));
    let most = Arc::new(AtomicUsize::new(0));
    let jobs = (0..200)
        .map(|_| {
            let running = Arc::clone(&running);
            let most = Arc::clone(&most);
            pool.spawn(move || {
                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                most.fetch_max(now, Ordering::SeqCst);
                thread::sleep(Duration::from_millis(5));
                running.fetch_sub(1, Ordering::SeqCst);
            })
        })
        .collect();
    finish_all(jobs);
    let stats = pool.stats();
    assert!(most.load(Ordering::SeqCst) <= lanes.ceiling(), "{stats:?}");
    assert!(stats.peak <= lanes.ceiling(), "{stats:?}");
    assert!(
        stats.peak > lanes.min(),
        "jobs that only wait take more lanes than the minimum: {stats:?}"
    );
}

#[test]
fn a_burst_is_held_back_at_the_queue_not_grown_into() {
    let lanes = BlockingLanes::for_machine(Some(2), 2);
    let pool = Pool::new(lanes, "blk-burst");
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let burst = 100;
    let jobs: Vec<_> = (0..burst)
        .map(|i| {
            let gate = Arc::clone(&gate);
            pool.spawn(move || {
                let (open, opened) = &*gate;
                let mut open = open.lock().unwrap();
                while !*open {
                    open = opened.wait(open).unwrap();
                }
                i
            })
        })
        .collect();
    let held = pool.stats();
    assert!(held.queued <= lanes.ceiling(), "{held:?}");
    assert!(held.lanes <= lanes.ceiling(), "{held:?}");
    assert!(
        held.queued + held.lanes < burst,
        "the rest of the burst waits unsent at the shard: {held:?}"
    );
    {
        let (open, opened) = &*gate;
        *open.lock().unwrap() = true;
        opened.notify_all();
    }
    let mut done = finish_all(jobs);
    done.sort_unstable();
    assert_eq!(done, (0..burst).collect::<Vec<_>>());
    assert!(pool.stats().peak <= lanes.ceiling());
}

#[test]
fn a_lone_job_behind_a_held_lane_gets_a_lane_of_its_own() {
    let lanes = BlockingLanes::for_machine(Some(2), 2);
    let pool = Pool::new(lanes, "blk-lone");
    let measured = (0..4)
        .map(|_| pool.spawn(waiting_job(Duration::from_millis(5))))
        .collect();
    finish_all(measured);
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let held = {
        let gate = Arc::clone(&gate);
        pool.spawn(move || {
            let (open, opened) = &*gate;
            let mut open = open.lock().unwrap();
            while !*open {
                open = opened.wait(open).unwrap();
            }
        })
    };
    wait_until("the held job has its lane", || {
        pool.stats().idle == pool.stats().lanes - 1
    });
    let started = Instant::now();
    assert_eq!(finish_all(vec![pool.spawn(|| 7u8)]), vec![7]);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "the lone job waited for the held lane: {:?}",
        started.elapsed()
    );
    {
        let (open, opened) = &*gate;
        *open.lock().unwrap() = true;
        opened.notify_all();
    }
    finish_all(vec![held]);
}

#[test]
fn a_pool_is_sized_from_the_machine() {
    let cores = thread::available_parallelism().unwrap().get();
    let bounds = brain_core::bounds::active();
    assert_eq!(bounds.cores, Some(cores));
    let stats = Pool::for_current_thread().stats();
    assert_eq!(stats.min, cores.div_ceil(bounds.shards));
    assert_eq!(stats.min, bounds.blocking_lanes_min);
    assert_eq!(stats.ceiling, 2 * cores);
    assert_eq!(stats.ceiling, bounds.blocking_lanes_ceiling);
    assert_eq!((stats.lanes, stats.queued), (0, 0), "no lane before demand");
}

#[test]
fn the_calling_threads_pool_serves_every_offload_from_it() {
    let jobs = (0..8)
        .map(|i| brain_blocking::spawn(move || i * 2))
        .collect();
    let mut done = finish_all(jobs);
    done.sort_unstable();
    assert_eq!(done, (0..8).map(|i| i * 2).collect::<Vec<_>>());
    let stats = brain_blocking::stats().expect("the thread offloaded");
    assert!(stats.lanes >= 1 && stats.peak <= stats.ceiling, "{stats:?}");
}

#[test]
fn a_job_that_panics_re_raises_where_it_is_awaited() {
    let pool = Pool::new(BlockingLanes::for_machine(Some(2), 2), "blk-panic");
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        finish_all(vec![pool.spawn(|| -> u8 { panic!("job failed") })])
    }));
    assert!(failed.is_err());
    assert_eq!(finish_all(vec![pool.spawn(|| 7u8)]), vec![7]);
}
