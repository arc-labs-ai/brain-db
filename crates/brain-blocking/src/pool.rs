//! A shard's blocking pool: its lanes, its bounded queue, and when it grows
//! and shrinks.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::Waker;
use std::time::{Duration, Instant};

use brain_core::bounds::BlockingLanes;

use crate::clock;
use crate::meter::{Meter, ProcessLoad};
use crate::task::Blocking;

/// A job as a lane runs it.
pub type Job = Box<dyn FnOnce() + Send + 'static>;

/// Whether a job reached the queue.
pub enum Submitted {
    Queued,
    /// The queue was full; the job comes back to its future.
    Full(Job),
}

/// What a pool is running, at one moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolStats {
    /// Lanes running or waiting for a job.
    pub lanes: usize,
    /// Lanes waiting for a job.
    pub idle: usize,
    /// The most lanes the pool has run at once.
    pub peak: usize,
    /// Jobs waiting for a lane.
    pub queued: usize,
    /// Lanes the pool keeps however idle it is.
    pub min: usize,
    /// The most lanes the pool can run.
    pub ceiling: usize,
}

/// A blocking pool, owned by the thread that offloads to it. Dropping it lets
/// its lanes finish the jobs already queued and exit.
pub struct Pool {
    shared: Arc<Shared>,
}

impl Pool {
    /// A pool running between `lanes`, its threads named `name`.
    #[must_use]
    pub fn new(lanes: BlockingLanes, name: impl Into<String>) -> Self {
        Self {
            shared: Arc::new(Shared {
                lanes,
                name: name.into(),
                state: Mutex::new(State {
                    queue: VecDeque::with_capacity(lanes.ceiling()),
                    waiting: VecDeque::new(),
                    next_waiter: 0,
                    lanes: 0,
                    idle: 0,
                    peak: 0,
                    running: Vec::with_capacity(lanes.ceiling()),
                    next_lane: 0,
                    watching: false,
                    meter: Meter::default(),
                    load: ProcessLoad::new(),
                    closed: false,
                }),
                work: Condvar::new(),
            }),
        }
    }

    /// The calling thread's pool, sized by the bounds in force.
    #[must_use]
    pub fn for_current_thread() -> Self {
        let lanes = brain_core::bounds::active().blocking_lanes();
        let owner = std::thread::current();
        let name = format!("blk-{}", owner.name().unwrap_or("pool"));
        tracing::debug!(
            min = lanes.min(),
            ceiling = lanes.ceiling(),
            "blocking pool started"
        );
        Self::new(lanes, name)
    }

    /// Offload `job` and resolve to what it returns.
    pub fn spawn<F, R>(&self, job: F) -> Blocking<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        Blocking::start(Arc::clone(&self.shared), job)
    }

    /// What the pool is running now.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        let state = self.shared.lock();
        PoolStats {
            lanes: state.lanes,
            idle: state.idle,
            peak: state.peak,
            queued: state.queue.len(),
            min: self.shared.lanes.min(),
            ceiling: self.shared.lanes.ceiling(),
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.work.notify_all();
    }
}

/// The part of a pool its lanes and its jobs' futures share.
pub struct Shared {
    lanes: BlockingLanes,
    name: String,
    state: Mutex<State>,
    work: Condvar,
}

struct State {
    queue: VecDeque<Queued>,
    /// Futures whose job found the queue full, oldest first.
    waiting: VecDeque<(u64, Waker)>,
    next_waiter: u64,
    lanes: usize,
    idle: usize,
    peak: usize,
    /// When each busy lane's job started, by lane.
    running: Vec<(u64, Instant)>,
    next_lane: u64,
    /// Whether a watcher is timing the oldest queued job's wait.
    watching: bool,
    meter: Meter,
    load: ProcessLoad,
    closed: bool,
}

struct Queued {
    job: Job,
    since: Instant,
}

/// Why a lane was added, for its log line.
struct Growth {
    lanes: usize,
    queued: usize,
    waited: Duration,
    service: Duration,
    busy: Duration,
}

/// What a queued job without a lane needs.
enum Need {
    /// A new lane, already counted.
    Lane(Growth),
    /// Another look once the oldest job has waited this much longer.
    Recheck(Duration),
    /// Nothing: a lane is free, or the pool is at a bound it can only leave
    /// when a lane finishes.
    Nothing,
}

impl Shared {
    /// Queue `job`, or hand it back when the queue holds a job for every lane
    /// the pool can grow to. A refused job with a `waker` is woken when a
    /// lane takes a job; `waiter` remembers its place.
    pub fn submit(
        self: &Arc<Self>,
        job: Job,
        waker: Option<&Waker>,
        waiter: &mut Option<u64>,
    ) -> Submitted {
        let now = Instant::now();
        let mut state = self.lock();
        if state.queue.len() >= self.lanes.ceiling() {
            if let Some(waker) = waker {
                state.wait_for_room(waker, waiter);
            }
            return Submitted::Full(job);
        }
        if let Some(id) = waiter.take() {
            state.withdraw(id);
        }
        state.queue.push_back(Queued { job, since: now });
        let need = self.need(&mut state, now);
        drop(state);
        self.work.notify_one();
        self.meet(need);
        Submitted::Queued
    }

    /// Forget a future whose job never reached the queue. A future already
    /// woken for room passes the room on to the next one waiting.
    pub fn abandon(&self, waiter: u64) {
        let passed = {
            let mut state = self.lock();
            if state.withdraw(waiter) || state.queue.len() >= self.lanes.ceiling() {
                None
            } else {
                state.waiting.pop_front().map(|(_, waker)| waker)
            }
        };
        if let Some(waker) = passed {
            waker.wake();
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What the oldest queued job needs when it has no free lane: always a
    /// lane below the pool's minimum. Above it, once the job has waited
    /// longer than a job runs, a lane while the lanes doing work stay under
    /// the minimum, or under the measured waiting share's limit with CPU left
    /// in the process for one more job. A lane whose job has outrun the
    /// measured service time is waiting on something the meter has not seen,
    /// so it is not counted as doing work; the ceiling still bounds it.
    fn need(&self, state: &mut State, now: Instant) -> Need {
        if state.queue.len() <= state.idle || state.lanes >= self.lanes.ceiling() {
            return Need::Nothing;
        }
        let waited = state.queue.front().map_or(Duration::ZERO, |queued| {
            now.saturating_duration_since(queued.since)
        });
        let service = state.meter.service();
        let busy = state.meter.busy();
        if state.lanes >= self.lanes.min() {
            if waited <= service {
                return Need::Recheck(service - waited);
            }
            let held = state
                .running
                .iter()
                .filter(|(_, started)| now.saturating_duration_since(*started) > service)
                .count();
            let working = state.lanes - held;
            if working >= self.lanes.min()
                && (working >= self.lanes.limit(busy, service)
                    || !state
                        .load
                        .has_room(now, service, self.lanes.cores(), busy, service))
            {
                return Need::Nothing;
            }
        }
        state.lanes += 1;
        state.idle += 1;
        state.peak = state.peak.max(state.lanes);
        Need::Lane(Growth {
            lanes: state.lanes,
            queued: state.queue.len(),
            waited,
            service,
            busy,
        })
    }

    /// Start the lane `need` counted, or a watcher that looks again when the
    /// oldest job's wait reaches a job's run time, unless one is watching.
    fn meet(self: &Arc<Self>, need: Need) {
        match need {
            Need::Lane(growth) => self.add_lane(&growth),
            Need::Recheck(after) => {
                if std::mem::replace(&mut self.lock().watching, true) {
                    return;
                }
                let shared = Arc::clone(self);
                let started = std::thread::Builder::new()
                    .name(self.name.clone())
                    .spawn(move || shared.watch(after));
                if let Err(error) = started {
                    self.lock().watching = false;
                    tracing::warn!(%error, "blocking pool watcher could not start");
                }
            }
            Need::Nothing => {}
        }
    }

    /// Look again after `after` and after each wait the pool asks for, until
    /// the oldest queued job has a lane or only a finishing lane can give it
    /// one.
    fn watch(self: Arc<Self>, mut after: Duration) {
        loop {
            std::thread::sleep(after);
            let need = {
                let mut state = self.lock();
                let need = if state.closed {
                    Need::Nothing
                } else {
                    self.need(&mut state, Instant::now())
                };
                if matches!(need, Need::Nothing) {
                    state.watching = false;
                }
                need
            };
            match need {
                Need::Lane(growth) => {
                    self.add_lane(&growth);
                    after = Duration::ZERO;
                }
                Need::Recheck(wait) => after = wait,
                Need::Nothing => return,
            }
        }
    }

    fn add_lane(self: &Arc<Self>, growth: &Growth) {
        let shared = Arc::clone(self);
        let started = std::thread::Builder::new()
            .name(self.name.clone())
            .spawn(move || shared.serve());
        match started {
            Ok(_) => tracing::debug!(
                lanes = growth.lanes,
                queued = growth.queued,
                waited_us = micros(growth.waited),
                service_us = micros(growth.service),
                busy_us = micros(growth.busy),
                "blocking lane added"
            ),
            Err(error) => {
                let lanes = {
                    let mut state = self.lock();
                    state.lanes -= 1;
                    state.idle -= 1;
                    state.lanes
                };
                tracing::warn!(%error, lanes, "blocking lane could not start");
            }
        }
    }

    /// A lane: run queued jobs until the pool closes, or until this lane is
    /// above the minimum and has idled for as long as a full ceiling of jobs
    /// would take to run on it.
    fn serve(self: Arc<Self>) {
        let mut state = self.lock();
        let lane = state.next_lane;
        state.next_lane = state.next_lane.wrapping_add(1);
        loop {
            let next = loop {
                if let Some(queued) = state.queue.pop_front() {
                    break Some(queued);
                }
                if state.closed {
                    break None;
                }
                if state.lanes > self.lanes.min() {
                    let horizon = state
                        .meter
                        .service()
                        .saturating_mul(u32::try_from(self.lanes.ceiling()).unwrap_or(u32::MAX));
                    let (guard, waited) = self
                        .work
                        .wait_timeout(state, horizon)
                        .unwrap_or_else(PoisonError::into_inner);
                    state = guard;
                    if waited.timed_out()
                        && state.queue.is_empty()
                        && state.lanes > self.lanes.min()
                    {
                        break None;
                    }
                } else {
                    state = self
                        .work
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            };
            let Some(queued) = next else {
                state.lanes -= 1;
                state.idle -= 1;
                let lanes = state.lanes;
                drop(state);
                tracing::debug!(lanes, "blocking lane retired");
                return;
            };
            state.idle -= 1;
            let started = Instant::now();
            state.running.push((lane, started));
            let room = state.waiting.pop_front().map(|(_, waker)| waker);
            let need = self.need(&mut state, started);
            drop(state);
            if let Some(waker) = room {
                waker.wake();
            }
            self.meet(need);
            let cpu = clock::thread_cpu();
            (queued.job)();
            let busy = clock::thread_cpu().saturating_sub(cpu);
            let service = started.elapsed();
            state = self.lock();
            state.running.retain(|(running, _)| *running != lane);
            state.meter.record(service, busy);
            state.idle += 1;
        }
    }
}

impl State {
    fn wait_for_room(&mut self, waker: &Waker, waiter: &mut Option<u64>) {
        if let Some(id) = *waiter {
            if let Some((_, held)) = self.waiting.iter_mut().find(|(held, _)| *held == id) {
                held.clone_from(waker);
                return;
            }
        }
        let id = self.next_waiter;
        self.next_waiter = self.next_waiter.wrapping_add(1);
        self.waiting.push_back((id, waker.clone()));
        *waiter = Some(id);
    }

    /// Whether `waiter` was still waiting.
    fn withdraw(&mut self, waiter: u64) -> bool {
        let before = self.waiting.len();
        self.waiting.retain(|(held, _)| *held != waiter);
        self.waiting.len() != before
    }
}

fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}
