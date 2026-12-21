//! One space's write lane: the FIFO that orders every write to a resident
//! space.
//!
//! A lane admits any number of foreground writes, each holding a
//! reservation of its bytes against the shard's write budget, and one
//! background job (extractor, link or entity work) at a time. A background
//! job beyond the seat waits through the registry until its deadline; a
//! background job refused its seat is answered [`BackpressureCause::QueueFull`]
//! with a retry estimate taken from the lane's measured service time. Every
//! refusal a caller receives is counted under the refused job's class. Jobs
//! start strictly in admission order on the lane's driver. Consecutive jobs
//! that [join](LaneWork::joins) run as one group: the driver hands the
//! group's head every job that joins it, in admission order, so the group
//! shares one WAL append and one sync. A job whose deadline
//! passes before it starts is answered [`BackpressureCause::QueueDeadline`]
//! and never runs, even while the job ahead of it is still running: its
//! waiting caller [expires](WriteLane::expire) it at the deadline. A job that
//! started is never expired. A job, once admitted, runs even when the caller
//! that submitted it stops waiting, so a write that reaches the WAL is always
//! applied before it is acknowledged.

use std::future::Future;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_ops::{BackpressureCause, OpError};

use super::metrics::RegistryMetrics;
use super::residency::ResidencySignal;
use super::write_budget::WriteReservation;

/// The shortest retry hint a lane gives.
const RETRY_AFTER_FLOOR_MS: u32 = 5;
/// The longest retry hint a lane gives.
const RETRY_AFTER_CEILING_MS: u32 = 5_000;
/// Each new sample moves an average by 1/8 of its distance from it.
const EWMA_WEIGHT: u64 = 8;

/// Which seats a job occupies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobClass {
    /// A client write; it holds a reservation of its bytes against the
    /// shard's write budget until it is answered.
    Foreground,
    /// Derived work (extractor batches, links, entity vectors). It holds the
    /// lane's single background seat, never a foreground one, so a client
    /// write waits behind at most one background job.
    Background,
}

impl JobClass {
    /// Every class, in the order the scrape renders them.
    pub const ALL: [Self; 2] = [Self::Foreground, Self::Background];

    /// The class's `class` label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::Background => "background",
        }
    }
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

    /// Bytes the job keeps in memory from admission until it is answered.
    fn admission_bytes(&self) -> u64 {
        brain_core::bounds::WAL_RECORD_BUDGET_BYTES as u64
    }

    /// Whether `next`, admitted right behind this job, may run in this job's
    /// group. Only a job for which this holds is [joined](Self::join).
    fn joins(&self, _next: &Self) -> bool {
        false
    }

    /// Take `next` into this job's group, behind every job already in it.
    /// Called only when [`Self::joins`] held for `next`.
    fn join(&mut self, next: Self)
    where
        Self: Sized,
    {
        let _ = next;
    }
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

/// A job admitted to a lane, as its caller holds it while waiting: its
/// class, the latest instant it may start, and its claim on starting.
#[derive(Debug)]
pub struct QueuedJob {
    turn: Arc<JobTurn>,
    class: JobClass,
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
    reservation: Option<WriteReservation>,
}

/// What a started group holds for each of its jobs until the group is
/// answered.
struct Seat {
    class: JobClass,
    admitted_at: Instant,
    _reservation: Option<WriteReservation>,
}

/// The lane's seat counts, shared with the [`LaneSeats`] of every started
/// group.
struct SeatCounts {
    /// Foreground jobs admitted and not yet answered.
    foreground: AtomicUsize,
    /// The background seat is held.
    background: AtomicBool,
    background_freed: ResidencySignal,
    /// Time from a group's start to its answer.
    service: Ewma,
    metrics: Arc<RegistryMetrics>,
}

impl SeatCounts {
    fn free(&self, class: JobClass) {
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

/// The seats and reservations of one started group. Dropping it, once
/// every job in the group is answered, records the group's service time and
/// frees its seats.
pub struct LaneSeats {
    counts: Arc<SeatCounts>,
    started: Instant,
    seats: Vec<Seat>,
}

impl Drop for LaneSeats {
    fn drop(&mut self) {
        let service = self.started.elapsed();
        self.counts.service.record(service);
        for seat in self.seats.drain(..) {
            self.counts.metrics.write_served(
                self.started.saturating_duration_since(seat.admitted_at),
                service,
            );
            self.counts.free(seat.class);
        }
    }
}

/// What a lane's driver runs its groups through.
///
/// A runner may answer a group after [`Self::start`] returns: the lane then
/// keeps its driver, and the group's seats, until the runner has settled it.
pub trait LaneRunner<J> {
    /// Run `job`, a group, holding `seats` until every job in it is
    /// answered.
    fn start(&mut self, job: J, seats: LaneSeats) -> impl Future<Output = ()>;

    /// Whether a started group is still unanswered.
    fn unsettled(&self) -> bool;

    /// Whether some unanswered group can be settled now, without waiting.
    fn settleable(&mut self) -> bool;

    /// Resolves once some unanswered group can be settled. Dropping it
    /// before it resolves loses nothing.
    fn until_settleable(&mut self) -> impl Future<Output = ()>;

    /// Settle every group that can be settled now.
    fn settle(&mut self) -> impl Future<Output = ()>;
}

/// A runner that answers each group before it takes the next.
#[cfg(test)]
pub struct SerialRunner<F>(pub F);

#[cfg(test)]
impl<J, F, Fut> LaneRunner<J> for SerialRunner<F>
where
    F: FnMut(J) -> Fut,
    Fut: Future<Output = ()>,
{
    fn start(&mut self, job: J, seats: LaneSeats) -> impl Future<Output = ()> {
        let run = (self.0)(job);
        async move {
            run.await;
            drop(seats);
        }
    }

    fn unsettled(&self) -> bool {
        false
    }

    fn settleable(&mut self) -> bool {
        false
    }

    fn until_settleable(&mut self) -> impl Future<Output = ()> {
        std::future::pending()
    }

    fn settle(&mut self) -> impl Future<Output = ()> {
        std::future::ready(())
    }
}

/// A space's write queue, bounded by the bytes its jobs reserve, and its
/// single driver.
pub struct WriteLane<J> {
    tx: flume::Sender<LaneJob<J>>,
    rx: flume::Receiver<LaneJob<J>>,
    counts: Arc<SeatCounts>,
    /// A driver is draining the lane.
    running: AtomicBool,
    /// Time from a WAL submission to its sync.
    append: Ewma,
}

impl<J: LaneWork> WriteLane<J> {
    /// A lane admitting reserved foreground jobs plus one background job.
    pub fn new(metrics: Arc<RegistryMetrics>) -> Self {
        let (tx, rx) = flume::unbounded();
        Self {
            tx,
            rx,
            counts: Arc::new(SeatCounts {
                foreground: AtomicUsize::new(0),
                background: AtomicBool::new(false),
                background_freed: ResidencySignal::default(),
                service: Ewma::default(),
                metrics,
            }),
            running: AtomicBool::new(false),
            append: Ewma::default(),
        }
    }

    /// Admit `work` behind every job already admitted. A foreground job
    /// brings the `reservation` of its bytes, held until it is answered; a
    /// background job is refused with [`BackpressureCause::QueueFull`] when
    /// the background seat is held. A refused job is dropped unanswered; the
    /// caller answers with the refusal. An admitted job must start by
    /// `deadline`; its caller keeps the returned [`QueuedJob`] to expire it
    /// then.
    pub fn try_submit(
        &self,
        work: J,
        class: JobClass,
        deadline: Instant,
        reservation: Option<WriteReservation>,
    ) -> Result<(LaneAdmission, QueuedJob), Backpressure> {
        match class {
            JobClass::Foreground => {
                self.counts.foreground.fetch_add(1, Ordering::AcqRel);
            }
            JobClass::Background => {
                if self
                    .counts
                    .background
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    let position = self.queued().saturating_add(1);
                    return Err(self.refusal(class, BackpressureCause::QueueFull, position));
                }
            }
        }
        let turn = Arc::new(JobTurn::waiting());
        let job = LaneJob {
            work,
            class,
            admitted_at: Instant::now(),
            deadline,
            turn: Arc::clone(&turn),
            reservation,
        };
        // The receiver lives as long as the lane, so an unbounded send
        // always finds room; the jobs' reservations bound what it holds.
        if self.tx.send(job).is_err() {
            self.release(class);
            return Err(self.refusal(class, BackpressureCause::QueueFull, self.queued() + 1));
        }
        let admission = if self.running.swap(true, Ordering::SeqCst) {
            LaneAdmission::DriverRunning
        } else {
            LaneAdmission::StartDriver
        };
        Ok((
            admission,
            QueuedJob {
                turn,
                class,
                deadline,
            },
        ))
    }

    /// A refusal for a foreground job whose bytes did not fit the shard's
    /// write budget before its deadline, with the lane's retry estimate.
    pub fn budget_refusal(&self) -> Backpressure {
        self.refusal(
            JobClass::Foreground,
            BackpressureCause::QueueFull,
            self.queued().saturating_add(1),
        )
    }

    /// Answer `job` [`BackpressureCause::QueueDeadline`] if it has not
    /// started: it then never runs, and its seat frees when the driver
    /// reaches it. `None` when the job started or was already refused; its
    /// answer then comes from the lane.
    pub fn expire(&self, job: &QueuedJob) -> Option<Backpressure> {
        job.turn
            .expire()
            .then(|| self.refusal(job.class, BackpressureCause::QueueDeadline, self.queued()))
    }

    /// Run admitted jobs in admission order until the lane is empty, each
    /// group answered before the next starts. See [`Self::drive_with`].
    #[cfg(test)]
    pub async fn drive<F, Fut>(&self, run: F)
    where
        F: FnMut(J) -> Fut,
        Fut: Future<Output = ()>,
    {
        self.drive_with(SerialRunner(run)).await;
    }

    /// Start admitted jobs in admission order through `runner` until the
    /// lane is empty and the runner has settled every group. Each started
    /// job takes into its group every job queued right behind it that
    /// [joins](LaneWork::joins) it; the group's seats and reservations are
    /// freed once the runner has answered every job in it. Before it starts
    /// a group, and whenever the lane is empty, the driver settles whatever
    /// the runner can settle. Exactly one driver runs per lane: start it
    /// only on [`LaneAdmission::StartDriver`].
    pub async fn drive_with<R: LaneRunner<J>>(&self, mut runner: R) {
        let mut next: Option<LaneJob<J>> = None;
        loop {
            if runner.settleable() {
                runner.settle().await;
                continue;
            }
            let job = match next.take() {
                Some(job) => job,
                None => match self.rx.try_recv() {
                    Ok(job) => job,
                    Err(_) if runner.unsettled() => {
                        let arrived = futures_lite::future::or(
                            async {
                                runner.until_settleable().await;
                                None
                            },
                            async { self.rx.recv_async().await.ok() },
                        )
                        .await;
                        match arrived {
                            Some(job) => job,
                            None => continue,
                        }
                    }
                    Err(_) => {
                        self.running.store(false, Ordering::SeqCst);
                        // A job sent after the empty receive but before
                        // `running` was cleared found the driver still
                        // running; reclaim the lane for it unless its
                        // submitter already started a new driver.
                        if self.rx.is_empty() || self.running.swap(true, Ordering::SeqCst) {
                            return;
                        }
                        continue;
                    }
                },
            };
            let started = Instant::now();
            let Some(LaneJob {
                mut work,
                class,
                admitted_at,
                reservation,
                ..
            }) = self.start(job, started)
            else {
                continue;
            };
            let mut seats = vec![Seat {
                class,
                admitted_at,
                _reservation: reservation,
            }];
            while let Ok(queued) = self.rx.try_recv() {
                if !work.joins(&queued.work) {
                    next = Some(queued);
                    break;
                }
                if let Some(joined) = self.start(queued, started) {
                    work.join(joined.work);
                    seats.push(Seat {
                        class: joined.class,
                        admitted_at: joined.admitted_at,
                        _reservation: joined.reservation,
                    });
                }
            }
            let seats = LaneSeats {
                counts: Arc::clone(&self.counts),
                started,
                seats,
            };
            runner.start(work, seats).await;
        }
    }

    /// Claim `job` for running at `now`. A job past its deadline is answered
    /// [`BackpressureCause::QueueDeadline`] instead, and one its caller
    /// already expired is dropped; either frees its seat and `None` returns.
    fn start(&self, job: LaneJob<J>, now: Instant) -> Option<LaneJob<J>> {
        if now > job.deadline {
            if job.turn.expire() {
                let refusal =
                    self.refusal(job.class, BackpressureCause::QueueDeadline, self.queued());
                job.work.refuse(refusal.into());
            }
            self.release(job.class);
            return None;
        }
        if !job.turn.start() {
            // Its caller was already answered QueueDeadline.
            self.release(job.class);
            return None;
        }
        Some(job)
    }

    /// Record one WAL submission's time to its sync. Called by the job
    /// runner on the lane's driver.
    pub fn record_append(&self, append: Duration) {
        self.append.record(append);
        self.counts.metrics.write_appended(append);
    }

    /// The retry hint for a job at `position` in the queue: the measured
    /// service time of that many jobs, rounded up to whole milliseconds and
    /// held within 5 ms ..= 5 s.
    pub fn retry_after_ms(&self, position: usize) -> NonZeroU32 {
        let position = u64::try_from(position).unwrap_or(u64::MAX);
        let wait_ms = position
            .saturating_mul(self.counts.service.micros())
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
        self.counts.foreground.load(Ordering::Acquire)
            + usize::from(self.counts.background.load(Ordering::Acquire))
    }

    /// No job is admitted and no driver runs.
    pub fn is_idle(&self) -> bool {
        self.queued() == 0 && !self.running.load(Ordering::SeqCst)
    }

    /// `None` when the background seat is free now; otherwise a receiver that
    /// resolves, disconnected, once the job holding it is answered.
    pub fn background_seat_wait(&self) -> Option<flume::Receiver<()>> {
        let seen = self.counts.background_freed.epoch();
        if !self.counts.background.load(Ordering::Acquire) {
            return None;
        }
        self.counts.background_freed.listen(seen)
    }

    pub fn load(&self) -> LaneLoad {
        LaneLoad {
            queued: self.queued(),
            service_ewma_us: self.counts.service.micros(),
            append_ewma_us: self.append.micros(),
        }
    }

    /// A refusal of a `class` job, counted under its class and cause.
    fn refusal(&self, class: JobClass, cause: BackpressureCause, position: usize) -> Backpressure {
        self.counts.metrics.backpressure(class, cause);
        Backpressure {
            cause,
            retry_after_ms: self.retry_after_ms(position),
        }
    }

    fn release(&self, class: JobClass) {
        self.counts.free(class);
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

    /// A job that joins the group ahead of it when both are `groupable`; a
    /// group runs as its head, carrying every joined job behind it.
    struct FakeJob {
        id: u32,
        reply: flume::Sender<Result<u32, OpError>>,
        groupable: bool,
        joined: Vec<FakeJob>,
    }

    impl LaneWork for FakeJob {
        fn refuse(self, refusal: OpError) {
            answer(&self.reply, Err(refusal));
        }

        fn joins(&self, next: &Self) -> bool {
            self.groupable && next.groupable
        }

        fn join(&mut self, next: Self) {
            self.joined.push(next);
        }
    }

    /// A caller that stopped waiting leaves the send without a receiver.
    fn answer(reply: &flume::Sender<Result<u32, OpError>>, outcome: Result<u32, OpError>) {
        match reply.send(outcome) {
            Ok(()) | Err(flume::SendError(_)) => {}
        }
    }

    fn lane() -> (WriteLane<FakeJob>, Arc<RegistryMetrics>) {
        let metrics = Arc::new(RegistryMetrics::default());
        (WriteLane::new(Arc::clone(&metrics)), metrics)
    }

    fn job(id: u32) -> (FakeJob, flume::Receiver<Result<u32, OpError>>) {
        let (reply, observer) = flume::bounded(1);
        (
            FakeJob {
                id,
                reply,
                groupable: false,
                joined: Vec::new(),
            },
            observer,
        )
    }

    fn groupable(id: u32) -> (FakeJob, flume::Receiver<Result<u32, OpError>>) {
        let (mut work, observer) = job(id);
        work.groupable = true;
        (work, observer)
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
        let _admission = lane.try_submit(work, class, later(), None).unwrap();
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
        let (lane, _) = lane();
        let observers: Vec<_> = (0..5)
            .map(|id| submit(&lane, id, JobClass::Foreground))
            .collect();

        assert_eq!(drain(&lane), vec![0, 1, 2, 3, 4]);
        for (id, observer) in (0..5).zip(observers) {
            assert_eq!(observer.recv().unwrap().unwrap(), id);
        }
    }

    #[test]
    fn foreground_admission_is_not_capped_by_a_count() {
        let (lane, metrics) = lane();
        let observers: Vec<_> = (0..512)
            .map(|id| submit(&lane, id, JobClass::Foreground))
            .collect();
        assert_eq!(lane.queued(), 512);
        assert_eq!(
            metrics.backpressure_count(JobClass::Foreground, BackpressureCause::QueueFull),
            0
        );

        assert_eq!(drain(&lane), (0..512).collect::<Vec<_>>());
        for (id, observer) in (0..512).zip(observers) {
            assert_eq!(observer.recv().unwrap().unwrap(), id);
        }
        assert_eq!(lane.queued(), 0);
    }

    /// A runner that answers its groups only once their (simulated) sync
    /// arrives, after taking every group the lane holds.
    struct Deferred<'a> {
        lane: &'a WriteLane<FakeJob>,
        budget: &'a super::super::write_budget::WriteBudget,
        started: Vec<(FakeJob, LaneSeats)>,
        durable: bool,
        held_while_unanswered: Vec<(usize, u64)>,
    }

    impl LaneRunner<FakeJob> for &mut Deferred<'_> {
        async fn start(&mut self, job: FakeJob, seats: LaneSeats) {
            self.started.push((job, seats));
        }

        fn unsettled(&self) -> bool {
            !self.started.is_empty()
        }

        fn settleable(&mut self) -> bool {
            self.durable && !self.started.is_empty()
        }

        async fn until_settleable(&mut self) {
            self.held_while_unanswered
                .push((self.lane.queued(), self.budget.held()));
            self.durable = true;
        }

        async fn settle(&mut self) {
            for (job, seats) in self.started.drain(..) {
                answer(&job.reply, Ok(job.id));
                drop(seats);
            }
        }
    }

    #[test]
    fn a_started_group_keeps_its_seat_and_bytes_until_the_runner_answers_it() {
        let (lane, metrics) = lane();
        let budget =
            super::super::write_budget::WriteBudget::new(std::num::NonZeroU64::new(1_000).unwrap());
        let mut observers = Vec::new();
        for id in 1..=2 {
            let (work, observer) = job(id);
            let reservation = budget.try_reserve(300).unwrap();
            let _admission = lane
                .try_submit(work, JobClass::Foreground, later(), Some(reservation))
                .unwrap();
            observers.push(observer);
        }
        let mut runner = Deferred {
            lane: &lane,
            budget: &budget,
            started: Vec::new(),
            durable: false,
            held_while_unanswered: Vec::new(),
        };
        block_on(lane.drive_with(&mut runner));
        assert_eq!(
            runner.held_while_unanswered,
            [(2, 600)],
            "both groups started before either was answered, each holding its seat and bytes"
        );
        let answered: Vec<_> = observers
            .iter()
            .map(|observer| observer.try_recv().unwrap().unwrap())
            .collect();
        assert_eq!(answered, [1, 2]);
        assert_eq!(lane.queued(), 0);
        assert_eq!(budget.held(), 0, "an answered group frees its bytes");
        assert_eq!(metrics.write_jobs(), 2);
        assert!(
            lane.is_idle(),
            "the driver exits once every group is answered"
        );
    }

    #[test]
    fn a_job_holds_its_reservation_until_it_is_answered() {
        let (lane, _) = lane();
        let budget =
            super::super::write_budget::WriteBudget::new(std::num::NonZeroU64::new(1_000).unwrap());
        let (work, _observer) = job(1);
        let reservation = budget.try_reserve(400).unwrap();
        let _admission = lane
            .try_submit(work, JobClass::Foreground, later(), Some(reservation))
            .unwrap();
        assert_eq!(budget.held(), 400, "a queued job holds its bytes");

        block_on(lane.drive(|work: FakeJob| {
            assert_eq!(budget.held(), 400, "a running job holds its bytes");
            answer(&work.reply, Ok(work.id));
            async {}
        }));
        assert_eq!(budget.held(), 0, "an answered job frees its bytes");
    }

    #[test]
    fn consecutive_joining_jobs_run_as_one_group_in_admission_order() {
        let (lane, metrics) = lane();
        let mut observers = Vec::new();
        for id in 0..4 {
            let (work, observer) = groupable(id);
            let _admission = lane
                .try_submit(work, JobClass::Foreground, later(), None)
                .unwrap();
            observers.push(observer);
        }
        observers.push(submit(&lane, 4, JobClass::Foreground));
        let (work, observer) = groupable(5);
        let _admission = lane
            .try_submit(work, JobClass::Foreground, later(), None)
            .unwrap();
        observers.push(observer);

        let mut groups = Vec::new();
        block_on(lane.drive(|head: FakeJob| {
            let mut ids = vec![head.id];
            ids.extend(head.joined.iter().map(|joined| joined.id));
            groups.push(ids);
            answer(&head.reply, Ok(head.id));
            for joined in &head.joined {
                answer(&joined.reply, Ok(joined.id));
            }
            async {}
        }));

        assert_eq!(
            groups,
            vec![vec![0, 1, 2, 3], vec![4], vec![5]],
            "a job that does not join ends the group and runs next"
        );
        for (id, observer) in (0..6).zip(observers) {
            assert_eq!(observer.recv().unwrap().unwrap(), id);
        }
        assert_eq!(metrics.write_jobs(), 6, "every grouped job is served");
        assert_eq!(lane.queued(), 0);
    }

    #[test]
    fn an_expired_job_never_joins_a_group() {
        let (lane, metrics) = lane();
        let (head, head_observer) = groupable(1);
        let _admission = lane
            .try_submit(head, JobClass::Foreground, later(), None)
            .unwrap();
        let (expired, expired_observer) = groupable(2);
        let past = Instant::now()
            .checked_sub(Duration::from_millis(10))
            .unwrap();
        let _admission = lane
            .try_submit(expired, JobClass::Foreground, past, None)
            .unwrap();
        let (tail, tail_observer) = groupable(3);
        let _admission = lane
            .try_submit(tail, JobClass::Foreground, later(), None)
            .unwrap();

        let mut groups = Vec::new();
        block_on(lane.drive(|head: FakeJob| {
            let mut ids = vec![head.id];
            ids.extend(head.joined.iter().map(|joined| joined.id));
            groups.push(ids);
            answer(&head.reply, Ok(head.id));
            for joined in &head.joined {
                answer(&joined.reply, Ok(joined.id));
            }
            async {}
        }));

        assert_eq!(groups, vec![vec![1, 3]]);
        assert_eq!(head_observer.recv().unwrap().unwrap(), 1);
        assert_eq!(tail_observer.recv().unwrap().unwrap(), 3);
        assert!(matches!(
            expired_observer.recv().unwrap(),
            Err(OpError::SpaceWriteBackpressure {
                cause: BackpressureCause::QueueDeadline,
                ..
            })
        ));
        assert_eq!(
            metrics.backpressure_count(JobClass::Foreground, BackpressureCause::QueueDeadline),
            1
        );
        assert_eq!(lane.queued(), 0);
    }

    #[test]
    fn a_second_background_job_is_refused_its_seat() {
        let (lane, metrics) = lane();
        let _background = submit(&lane, 0, JobClass::Background);
        let _first = submit(&lane, 1, JobClass::Foreground);
        assert_eq!(lane.queued(), 2);

        let (background, _b) = job(2);
        let refusal = queue_full(lane.try_submit(background, JobClass::Background, later(), None));
        assert_eq!(refusal.retry_after_ms(), lane.retry_after_ms(3));
        assert_eq!(
            metrics.backpressure_count(JobClass::Background, BackpressureCause::QueueFull),
            1
        );
        let error = OpError::from(refusal);
        assert_eq!(error.retry_after_ms(), Some(refusal.retry_after_ms().get()));

        assert_eq!(drain(&lane), vec![0, 1]);
        let _again = submit(&lane, 3, JobClass::Background);
    }

    #[test]
    fn refusals_are_counted_under_the_refused_jobs_class() {
        let (lane, metrics) = lane();
        let _held = submit(&lane, 0, JobClass::Background);
        let (background, _b) = job(1);
        queue_full(lane.try_submit(background, JobClass::Background, later(), None));
        assert_eq!(lane.budget_refusal().cause(), BackpressureCause::QueueFull);
        assert_eq!(
            metrics.backpressure_count(JobClass::Background, BackpressureCause::QueueFull),
            1,
            "a background job refused its seat"
        );
        assert_eq!(
            metrics.backpressure_count(JobClass::Foreground, BackpressureCause::QueueFull),
            1,
            "a client write refused room in the write budget"
        );

        let (late, _late_observer) = job(2);
        let (_, late_turn) = lane
            .try_submit(late, JobClass::Foreground, later(), None)
            .unwrap();
        assert!(lane.expire(&late_turn).is_some());
        assert_eq!(drain(&lane), vec![0]);
        let (expired, expired_observer) = job(3);
        let past = Instant::now()
            .checked_sub(Duration::from_millis(10))
            .unwrap();
        let _admission = lane
            .try_submit(expired, JobClass::Background, past, None)
            .unwrap();
        assert!(drain(&lane).is_empty());
        assert!(expired_observer.recv().unwrap().is_err());
        assert_eq!(
            metrics.backpressure_count(JobClass::Foreground, BackpressureCause::QueueDeadline),
            1,
            "a client write expired by its waiting caller"
        );
        assert_eq!(
            metrics.backpressure_count(JobClass::Background, BackpressureCause::QueueDeadline),
            1,
            "a background job past its deadline when the driver reached it"
        );
    }

    #[test]
    fn expired_job_is_answered_queue_deadline_without_running() {
        let (lane, metrics) = lane();
        let (expired, expired_observer) = job(1);
        let past = Instant::now()
            .checked_sub(Duration::from_millis(10))
            .unwrap();
        let _admission = lane
            .try_submit(expired, JobClass::Foreground, past, None)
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
            metrics.backpressure_count(JobClass::Foreground, BackpressureCause::QueueDeadline),
            1
        );
        assert_eq!(lane.queued(), 0);
    }

    #[test]
    fn a_waiting_job_expires_behind_a_running_job_and_never_runs() {
        let (lane, metrics) = lane();
        let (head, _head_observer) = job(1);
        let (_, head_turn) = lane
            .try_submit(head, JobClass::Foreground, later(), None)
            .unwrap();
        let (waiting, waiting_observer) = job(2);
        let (_, waiting_turn) = lane
            .try_submit(waiting, JobClass::Foreground, later(), None)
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
            metrics.backpressure_count(JobClass::Foreground, BackpressureCause::QueueDeadline),
            1
        );
        assert_eq!(lane.queued(), 0);
    }

    #[test]
    fn retry_after_scales_service_time_by_position_within_bounds() {
        let (lane, _) = lane();
        assert_eq!(lane.retry_after_ms(10).get(), RETRY_AFTER_FLOOR_MS);

        lane.counts.service.record(Duration::from_micros(900));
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
        let (lane, metrics) = lane();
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
        let (lane, _) = lane();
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
        let (lane, _) = lane();
        let (first, _a) = job(1);
        assert_eq!(
            lane.try_submit(first, JobClass::Foreground, later(), None)
                .unwrap()
                .0,
            LaneAdmission::StartDriver
        );
        let (second, _b) = job(2);
        assert_eq!(
            lane.try_submit(second, JobClass::Foreground, later(), None)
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
                    lane.try_submit(third, JobClass::Foreground, later(), None)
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
            lane.try_submit(fourth, JobClass::Foreground, later(), None)
                .unwrap()
                .0,
            LaneAdmission::StartDriver
        );
    }
}
