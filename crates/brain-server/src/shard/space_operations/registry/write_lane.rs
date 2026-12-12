//! One space's write lane: the bounded FIFO that serialises every write to a
//! resident space.
//!
//! A lane admits at most `depth` foreground writes and one background job
//! (extractor, link or entity work) at a time. A background job beyond the
//! seat waits through the registry until its deadline. A foreground job
//! beyond `depth` is refused at once with [`BackpressureCause::QueueFull`]
//! and a retry estimate taken from the lane's measured service time. Jobs run strictly in
//! admission order, one at a time, on the lane's driver. A job whose deadline
//! passes before it starts is answered [`BackpressureCause::QueueDeadline`]
//! and never runs, even while the job ahead of it is still running: its
//! waiting caller [expires](WriteLane::expire) it at the deadline. A job that
//! started is never expired. A job, once admitted, runs even when the caller
//! that submitted it stops waiting, so a write that reaches the WAL is always
//! applied before it is acknowledged.

use std::future::Future;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_ops::{BackpressureCause, OpError};

use super::metrics::RegistryMetrics;
use super::residency::ResidencySignal;

/// The shortest retry hint a lane gives.
const RETRY_AFTER_FLOOR_MS: u32 = 5;
/// The longest retry hint a lane gives.
const RETRY_AFTER_CEILING_MS: u32 = 5_000;
/// Each new sample moves an average by 1/8 of its distance from it.
const EWMA_WEIGHT: u64 = 8;

/// Which seats a job occupies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobClass {
    /// A client write; counted against the lane's depth.
    Foreground,
    /// Derived work (extractor batches, links, entity vectors). It holds the
    /// lane's single background seat, never a foreground one, so a client
    /// write waits behind at most one background job.
    Background,
}

/// A refused admission: why, and how long the caller should wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Backpressure {
    cause: BackpressureCause,
    retry_after_ms: NonZeroU32,
}

impl Backpressure {
    pub fn cause(self) -> BackpressureCause {
        self.cause
    }

    pub fn retry_after_ms(self) -> NonZeroU32 {
        self.retry_after_ms
    }
}

impl From<Backpressure> for OpError {
    fn from(refusal: Backpressure) -> Self {
        OpError::SpaceWriteBackpressure {
            cause: refusal.cause,
            retry_after_ms: refusal.retry_after_ms,
        }
    }
}

/// A job a lane carries. It owns its caller's reply, so the lane can answer
/// it without running it.
pub trait LaneWork: Send + 'static {
    /// Answer the caller with `refusal`; the job's write never happens. A
    /// caller that stopped waiting is not an error.
    fn refuse(self, refusal: OpError);
}

/// Whether the submitter must start the lane's driver.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneAdmission {
    /// No driver is draining the lane; the submitter starts one with
    /// [`WriteLane::drive`].
    StartDriver,
    /// A running driver will reach the job.
    DriverRunning,
}

/// A point-in-time view of one lane, for the registry's census.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneLoad {
    pub queued: usize,
    pub service_ewma_us: u64,
    pub append_ewma_us: u64,
}

/// A job admitted to a lane, as its caller holds it while waiting: the
/// latest instant it may start, and its claim on starting.
#[derive(Debug)]
pub struct QueuedJob {
    turn: Arc<JobTurn>,
    deadline: Instant,
}

impl QueuedJob {
    /// The latest instant the job may start.
    pub fn deadline(&self) -> Instant {
        self.deadline
    }
}

/// Whether a queued job started or was answered for waiting past its
/// deadline. The driver and the waiting caller race for it; exactly one
/// wins, so a job is either run or refused, never both.
#[derive(Debug)]
struct JobTurn(AtomicU8);

impl JobTurn {
    const WAITING: u8 = 0;
    const STARTED: u8 = 1;
    const EXPIRED: u8 = 2;

    fn waiting() -> Self {
        Self(AtomicU8::new(Self::WAITING))
    }

    /// Claim the job for running; `false` once it expired.
    fn start(&self) -> bool {
        self.claim(Self::STARTED)
    }

    /// Claim the job for a deadline refusal; `false` once it started or
    /// expired.
    fn expire(&self) -> bool {
        self.claim(Self::EXPIRED)
    }

    fn claim(&self, outcome: u8) -> bool {
        self.0
            .compare_exchange(Self::WAITING, outcome, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}

struct LaneJob<J> {
    work: J,
    class: JobClass,
    admitted_at: Instant,
    deadline: Instant,
    turn: Arc<JobTurn>,
}

/// A space's bounded write queue and its single driver.
pub struct WriteLane<J> {
    tx: flume::Sender<LaneJob<J>>,
    rx: flume::Receiver<LaneJob<J>>,
    depth: NonZeroUsize,
    /// Foreground jobs admitted and not yet answered.
    foreground: AtomicUsize,
    /// The background seat is held.
    background: AtomicBool,
    background_freed: ResidencySignal,
    /// A driver is draining the lane.
    running: AtomicBool,
    /// Time from a job's start to its answer.
    service: Ewma,
    /// Time of the WAL append, fsync included.
    append: Ewma,
    metrics: Arc<RegistryMetrics>,
}

impl<J: LaneWork> WriteLane<J> {
    /// A lane admitting `depth` foreground jobs plus one background job.
    pub fn new(depth: NonZeroUsize, metrics: Arc<RegistryMetrics>) -> Self {
        let (tx, rx) = flume::bounded(depth.get().saturating_add(1));
        Self {
            tx,
            rx,
            depth,
            foreground: AtomicUsize::new(0),
            background: AtomicBool::new(false),
            background_freed: ResidencySignal::default(),
            running: AtomicBool::new(false),
            service: Ewma::default(),
            append: Ewma::default(),
            metrics,
        }
    }

    /// Admit `work` behind every job already admitted, or refuse it with
    /// [`BackpressureCause::QueueFull`] when its class has no free seat. A
    /// refused job is dropped unanswered; the caller answers with the
    /// refusal. An admitted job must start by `deadline`; its caller keeps
    /// the returned [`QueuedJob`] to expire it then.
    pub fn try_submit(
        &self,
        work: J,
        class: JobClass,
        deadline: Instant,
    ) -> Result<(LaneAdmission, QueuedJob), Backpressure> {
        let position = match class {
            JobClass::Foreground => self
                .foreground
                .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                    (held < self.depth.get()).then_some(held + 1)
                })
                .map_err(|_| self.depth.get().saturating_add(1)),
            JobClass::Background => self
                .background
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .map(|_| 0)
                .map_err(|_| self.queued().saturating_add(1)),
        };
        if let Err(position) = position {
            return Err(self.refusal(BackpressureCause::QueueFull, position));
        }
        let turn = Arc::new(JobTurn::waiting());
        let job = LaneJob {
            work,
            class,
            admitted_at: Instant::now(),
            deadline,
            turn: Arc::clone(&turn),
        };
        // The channel holds depth + 1 jobs and every queued job holds a seat,
        // so a send after a granted seat finds room.
        if self.tx.try_send(job).is_err() {
            self.release(class);
            return Err(self.refusal(BackpressureCause::QueueFull, self.queued() + 1));
        }
        let admission = if self.running.swap(true, Ordering::SeqCst) {
            LaneAdmission::DriverRunning
        } else {
            LaneAdmission::StartDriver
        };
        Ok((admission, QueuedJob { turn, deadline }))
    }

    /// Answer `job` [`BackpressureCause::QueueDeadline`] if it has not
    /// started: it then never runs, and its seat frees when the driver
    /// reaches it. `None` when the job started or was already refused; its
    /// answer then comes from the lane.
    pub fn expire(&self, job: &QueuedJob) -> Option<Backpressure> {
        job.turn
            .expire()
            .then(|| self.refusal(BackpressureCause::QueueDeadline, self.queued()))
    }

    /// Run admitted jobs in admission order, one at a time, until the lane is
    /// empty. `run` answers each job; the job's seat frees when `run`
    /// completes. Exactly one driver runs per lane: start it only on
    /// [`LaneAdmission::StartDriver`].
    pub async fn drive<F, Fut>(&self, mut run: F)
    where
        F: FnMut(J) -> Fut,
        Fut: Future<Output = ()>,
    {
        loop {
            let Ok(job) = self.rx.try_recv() else {
                self.running.store(false, Ordering::SeqCst);
                // A job sent after the empty receive but before `running` was
                // cleared found the driver still running; reclaim the lane for
                // it unless its submitter already started a new driver.
                if self.rx.is_empty() || self.running.swap(true, Ordering::SeqCst) {
                    return;
                }
                continue;
            };
            let started = Instant::now();
            if started > job.deadline {
                if job.turn.expire() {
                    let refusal = self.refusal(BackpressureCause::QueueDeadline, self.queued());
                    job.work.refuse(refusal.into());
                }
                self.release(job.class);
                continue;
            }
            if !job.turn.start() {
                // Its caller was already answered QueueDeadline.
                self.release(job.class);
                continue;
            }
            run(job.work).await;
            let finished = Instant::now();
            let service = finished.saturating_duration_since(started);
            self.service.record(service);
            self.metrics
                .write_served(started.saturating_duration_since(job.admitted_at), service);
            self.release(job.class);
        }
    }

    /// Record one WAL append's duration, fsync included. Called by the job
    /// runner on the lane's driver.
    pub fn record_append(&self, append: Duration) {
        self.append.record(append);
        self.metrics.write_appended(append);
    }

    /// The retry hint for a job at `position` in the queue: the measured
    /// service time of that many jobs, rounded up to whole milliseconds and
    /// held within 5 ms ..= 5 s.
    pub fn retry_after_ms(&self, position: usize) -> NonZeroU32 {
        let position = u64::try_from(position).unwrap_or(u64::MAX);
        let wait_ms = position
            .saturating_mul(self.service.micros())
            .div_ceil(1_000);
        let clamped = wait_ms.clamp(
            u64::from(RETRY_AFTER_FLOOR_MS),
            u64::from(RETRY_AFTER_CEILING_MS),
        );
        NonZeroU32::new(u32::try_from(clamped).unwrap_or(RETRY_AFTER_CEILING_MS))
            .unwrap_or(NonZeroU32::MIN)
    }

    /// Jobs admitted and not yet answered, both classes.
    pub fn queued(&self) -> usize {
        self.foreground.load(Ordering::Acquire)
            + usize::from(self.background.load(Ordering::Acquire))
    }

    /// No job is admitted and no driver runs.
    pub fn is_idle(&self) -> bool {
        self.queued() == 0 && !self.running.load(Ordering::SeqCst)
    }

    /// `None` when the background seat is free now; otherwise a receiver that
    /// resolves, disconnected, once the job holding it is answered.
    pub fn background_seat_wait(&self) -> Option<flume::Receiver<()>> {
        let seen = self.background_freed.epoch();
        if !self.background.load(Ordering::Acquire) {
            return None;
        }
        self.background_freed.listen(seen)
    }

    pub fn load(&self) -> LaneLoad {
        LaneLoad {
            queued: self.queued(),
            service_ewma_us: self.service.micros(),
            append_ewma_us: self.append.micros(),
        }
    }

    fn refusal(&self, cause: BackpressureCause, position: usize) -> Backpressure {
        self.metrics.backpressure(cause);
        Backpressure {
            cause,
            retry_after_ms: self.retry_after_ms(position),
        }
    }

    fn release(&self, class: JobClass) {
        match class {
            JobClass::Foreground => {
                self.foreground.fetch_sub(1, Ordering::AcqRel);
            }
            JobClass::Background => {
                self.background.store(false, Ordering::Release);
                self.background_freed.notify();
            }
        }
    }
}

/// An exponentially weighted moving average of durations in microseconds.
/// Zero means no sample yet. Only the lane's driver records into it.
#[derive(Default)]
struct Ewma(AtomicU64);

impl Ewma {
    fn record(&self, sample: Duration) {
        let sample = u64::try_from(sample.as_micros()).unwrap_or(u64::MAX).max(1);
        let current = self.0.load(Ordering::Relaxed);
        let next = if current == 0 {
            sample
        } else if sample >= current {
            current + (sample - current) / EWMA_WEIGHT
        } else {
            current - (current - sample) / EWMA_WEIGHT
        };
        self.0.store(next, Ordering::Relaxed);
    }

    fn micros(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use futures_lite::future::block_on;

    use super::*;

    struct FakeJob {
        id: u32,
        reply: flume::Sender<Result<u32, OpError>>,
    }

    impl LaneWork for FakeJob {
        fn refuse(self, refusal: OpError) {
            answer(&self.reply, Err(refusal));
        }
    }

    /// A caller that stopped waiting leaves the send without a receiver.
    fn answer(reply: &flume::Sender<Result<u32, OpError>>, outcome: Result<u32, OpError>) {
        match reply.send(outcome) {
            Ok(()) | Err(flume::SendError(_)) => {}
        }
    }

    fn lane(depth: usize) -> (WriteLane<FakeJob>, Arc<RegistryMetrics>) {
        let metrics = Arc::new(RegistryMetrics::default());
        let depth = NonZeroUsize::new(depth).unwrap();
        (WriteLane::new(depth, Arc::clone(&metrics)), metrics)
    }

    fn job(id: u32) -> (FakeJob, flume::Receiver<Result<u32, OpError>>) {
        let (reply, observer) = flume::bounded(1);
        (FakeJob { id, reply }, observer)
    }

    fn later() -> Instant {
        Instant::now() + Duration::from_secs(60)
    }

    fn submit(
        lane: &WriteLane<FakeJob>,
        id: u32,
        class: JobClass,
    ) -> flume::Receiver<Result<u32, OpError>> {
        let (work, observer) = job(id);
        let _admission = lane.try_submit(work, class, later()).unwrap();
        observer
    }

    /// Drives the lane, recording the order jobs ran in and answering each.
    fn drain(lane: &WriteLane<FakeJob>) -> Vec<u32> {
        let ran = RefCell::new(Vec::new());
        block_on(lane.drive(|work: FakeJob| {
            ran.borrow_mut().push(work.id);
            answer(&work.reply, Ok(work.id));
            async {}
        }));
        ran.into_inner()
    }

    fn queue_full(refused: Result<(LaneAdmission, QueuedJob), Backpressure>) -> Backpressure {
        let refusal = refused.unwrap_err();
        assert_eq!(refusal.cause(), BackpressureCause::QueueFull);
        refusal
    }

    #[test]
    fn jobs_run_in_admission_order() {
        let (lane, _) = lane(8);
        let observers: Vec<_> = (0..5)
            .map(|id| submit(&lane, id, JobClass::Foreground))
            .collect();

        assert_eq!(drain(&lane), vec![0, 1, 2, 3, 4]);
        for (id, observer) in (0..5).zip(observers) {
            assert_eq!(observer.recv().unwrap().unwrap(), id);
        }
    }

    #[test]
    fn full_lane_refuses_foreground_with_queue_full() {
        let (lane, metrics) = lane(2);
        let _first = submit(&lane, 1, JobClass::Foreground);
        let _second = submit(&lane, 2, JobClass::Foreground);

        let (third, _observer) = job(3);
        let refusal = queue_full(lane.try_submit(third, JobClass::Foreground, later()));
        assert_eq!(refusal.retry_after_ms(), lane.retry_after_ms(3));
        assert_eq!(lane.queued(), 2);
        assert_eq!(metrics.backpressure_count(BackpressureCause::QueueFull), 1);

        let error = OpError::from(refusal);
        assert_eq!(error.retry_after_ms(), Some(refusal.retry_after_ms().get()));
    }

    #[test]
    fn answered_jobs_free_their_seats() {
        let (lane, _) = lane(2);
        let _first = submit(&lane, 1, JobClass::Foreground);
        let _second = submit(&lane, 2, JobClass::Foreground);
        drain(&lane);

        assert_eq!(lane.queued(), 0);
        let _third = submit(&lane, 3, JobClass::Foreground);
        let _fourth = submit(&lane, 4, JobClass::Foreground);
        assert_eq!(lane.queued(), 2);
    }

    #[test]
    fn background_work_never_takes_a_foreground_seat() {
        let (lane, metrics) = lane(2);
        let _background = submit(&lane, 0, JobClass::Background);
        let _first = submit(&lane, 1, JobClass::Foreground);
        let _second = submit(&lane, 2, JobClass::Foreground);
        assert_eq!(lane.queued(), 3);

        let (foreground, _a) = job(3);
        queue_full(lane.try_submit(foreground, JobClass::Foreground, later()));
        let (background, _b) = job(4);
        let refusal = queue_full(lane.try_submit(background, JobClass::Background, later()));
        assert_eq!(refusal.retry_after_ms(), lane.retry_after_ms(4));
        assert_eq!(metrics.backpressure_count(BackpressureCause::QueueFull), 2);

        assert_eq!(drain(&lane), vec![0, 1, 2]);
        let _again = submit(&lane, 5, JobClass::Background);
    }

    #[test]
    fn full_foreground_still_admits_one_background_job() {
        let (lane, _) = lane(1);
        let _first = submit(&lane, 1, JobClass::Foreground);
        let _background = submit(&lane, 2, JobClass::Background);
        assert_eq!(drain(&lane), vec![1, 2]);
    }

    #[test]
    fn expired_job_is_answered_queue_deadline_without_running() {
        let (lane, metrics) = lane(4);
        let (expired, expired_observer) = job(1);
        let past = Instant::now()
            .checked_sub(Duration::from_millis(10))
            .unwrap();
        let _admission = lane
            .try_submit(expired, JobClass::Foreground, past)
            .unwrap();
        let live = submit(&lane, 2, JobClass::Foreground);

        assert_eq!(drain(&lane), vec![2]);
        match expired_observer.recv().unwrap() {
            Err(OpError::SpaceWriteBackpressure {
                cause,
                retry_after_ms,
            }) => {
                assert_eq!(cause, BackpressureCause::QueueDeadline);
                assert!(retry_after_ms.get() >= RETRY_AFTER_FLOOR_MS);
            }
            other => panic!("expected queue deadline, got {other:?}"),
        }
        assert_eq!(live.recv().unwrap().unwrap(), 2);
        assert_eq!(
            metrics.backpressure_count(BackpressureCause::QueueDeadline),
            1
        );
        assert_eq!(lane.queued(), 0);
    }

    #[test]
    fn a_waiting_job_expires_behind_a_running_job_and_never_runs() {
        let (lane, metrics) = lane(4);
        let (head, _head_observer) = job(1);
        let (_, head_turn) = lane
            .try_submit(head, JobClass::Foreground, later())
            .unwrap();
        let (waiting, waiting_observer) = job(2);
        let (_, waiting_turn) = lane
            .try_submit(waiting, JobClass::Foreground, later())
            .unwrap();
        let live = submit(&lane, 3, JobClass::Foreground);

        let mut ran = Vec::new();
        block_on(lane.drive(|work: FakeJob| {
            if work.id == 1 {
                let refusal = lane
                    .expire(&waiting_turn)
                    .expect("a job waiting behind a running one expires");
                assert_eq!(refusal.cause(), BackpressureCause::QueueDeadline);
                assert!(lane.expire(&waiting_turn).is_none(), "refused once");
                assert!(lane.expire(&head_turn).is_none(), "a started job runs");
            }
            ran.push(work.id);
            answer(&work.reply, Ok(work.id));
            async {}
        }));

        assert_eq!(ran, vec![1, 3], "the expired job never runs");
        assert!(
            waiting_observer.recv().is_err(),
            "its caller holds the refusal; the lane never answers it"
        );
        assert_eq!(live.recv().unwrap().unwrap(), 3);
        assert_eq!(
            metrics.backpressure_count(BackpressureCause::QueueDeadline),
            1
        );
        assert_eq!(lane.queued(), 0);
    }

    #[test]
    fn retry_after_scales_service_time_by_position_within_bounds() {
        let (lane, _) = lane(4);
        assert_eq!(lane.retry_after_ms(10).get(), RETRY_AFTER_FLOOR_MS);

        lane.service.record(Duration::from_micros(900));
        assert_eq!(lane.retry_after_ms(10).get(), 9);
        assert_eq!(lane.retry_after_ms(11).get(), 10, "rounds up");
        assert_eq!(lane.retry_after_ms(1).get(), RETRY_AFTER_FLOOR_MS);
        assert_eq!(lane.retry_after_ms(10_000).get(), RETRY_AFTER_CEILING_MS);
        assert_eq!(
            lane.retry_after_ms(usize::MAX).get(),
            RETRY_AFTER_CEILING_MS
        );
    }

    #[test]
    fn ewma_moves_an_eighth_of_the_way_to_each_sample() {
        let ewma = Ewma::default();
        assert_eq!(ewma.micros(), 0);
        ewma.record(Duration::from_micros(800));
        assert_eq!(ewma.micros(), 800);
        ewma.record(Duration::from_micros(1_600));
        assert_eq!(ewma.micros(), 900);
        ewma.record(Duration::from_micros(100));
        assert_eq!(ewma.micros(), 800);
        ewma.record(Duration::ZERO);
        assert_eq!(ewma.micros(), 701, "a sub-microsecond sample counts as 1");
    }

    #[test]
    fn driving_records_service_and_append_times() {
        let (lane, metrics) = lane(2);
        let _observer = submit(&lane, 1, JobClass::Foreground);
        block_on(lane.drive(|work: FakeJob| {
            std::thread::sleep(Duration::from_millis(2));
            lane.record_append(Duration::from_micros(1_500));
            answer(&work.reply, Ok(work.id));
            async {}
        }));

        let load = lane.load();
        assert!(load.service_ewma_us >= 2_000, "{load:?}");
        assert_eq!(load.append_ewma_us, 1_500);
        assert_eq!(metrics.write_jobs(), 1);
        assert_eq!(metrics.write_appends(), 1, "the append reaches the scrape");
    }

    #[test]
    fn dropped_observer_does_not_cancel_an_admitted_job() {
        let (lane, _) = lane(2);
        let observer = submit(&lane, 7, JobClass::Foreground);
        drop(observer);

        let applied = Cell::new(0);
        block_on(lane.drive(|work: FakeJob| {
            applied.set(applied.get() + 1);
            answer(&work.reply, Ok(work.id));
            async {}
        }));
        assert_eq!(applied.get(), 1);
        assert_eq!(lane.queued(), 0);
    }

    #[test]
    fn driver_exits_when_idle_and_the_next_job_starts_another() {
        let (lane, _) = lane(4);
        let (first, _a) = job(1);
        assert_eq!(
            lane.try_submit(first, JobClass::Foreground, later())
                .unwrap()
                .0,
            LaneAdmission::StartDriver
        );
        let (second, _b) = job(2);
        assert_eq!(
            lane.try_submit(second, JobClass::Foreground, later())
                .unwrap()
                .0,
            LaneAdmission::DriverRunning
        );
        assert!(!lane.is_idle());

        let mut ran = Vec::new();
        let mut late = Vec::new();
        block_on(lane.drive(|work: FakeJob| {
            ran.push(work.id);
            if work.id == 1 {
                let (third, observer) = job(3);
                late.push(observer);
                assert_eq!(
                    lane.try_submit(third, JobClass::Foreground, later())
                        .unwrap()
                        .0,
                    LaneAdmission::DriverRunning
                );
            }
            answer(&work.reply, Ok(work.id));
            async {}
        }));

        assert_eq!(
            ran,
            vec![1, 2, 3],
            "a job admitted while driving runs before exit"
        );
        assert!(lane.is_idle());
        let (fourth, _d) = job(4);
        assert_eq!(
            lane.try_submit(fourth, JobClass::Foreground, later())
                .unwrap()
                .0,
            LaneAdmission::StartDriver
        );
    }
}
