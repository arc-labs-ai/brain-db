//! One space's write lane: the queue that orders every write to a resident
//! space.
//!
//! A lane admits any number of foreground writes, each holding a
//! reservation of its bytes against the shard's write budget, and one
//! background job (extractor, link or entity work) at a time. Callers
//! waiting for the background seat are served first come, first served: a
//! freed seat is handed to the longest waiting caller, never taken by a
//! later arrival. A caller still waiting at its deadline leaves the line
//! and is answered [`BackpressureCause::QueueFull`] with a retry estimate
//! taken from the lane's measured service time, as is a caller that finds
//! the line full. Every refusal a caller receives is counted under the
//! refused job's class. Jobs start in admission order within each class on
//! the lane's driver. A background job the driver reaches yields to the
//! foreground jobs admitted behind it whose [order](LaneWork::foreground_order)
//! is [`ForegroundOrder::AheadOfWaitingBackground`], for a share of the
//! lane derived from both classes' measured service times (see
//! `SeatCounts::background_turns`); it then starts before any later job,
//! so background work always progresses and a client write waits behind at
//! most one background job. A foreground job in
//! [`ForegroundOrder::AdmissionOrder`] runs behind it, as do jobs admitted
//! before it. Consecutive jobs
//! that [join](LaneWork::joins) run as one group: the driver hands the
//! group's head every job that joins it, in admission order, so the group
//! shares one WAL append and one sync. A job whose deadline
//! passes before it starts is answered [`BackpressureCause::QueueDeadline`]
//! and never runs, even while the job ahead of it is still running: its
//! waiting caller [expires](WriteLane::expire) it at the deadline. A job that
//! started is never expired. A job, once admitted, runs even when the caller
//! that submitted it stops waiting, so a write that reaches the WAL is always
//! applied before it is acknowledged.

use std::collections::VecDeque;
use std::future::Future;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_ops::{BackpressureCause, OpError};
use parking_lot::Mutex;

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

/// Where a foreground job starts relative to a background job admitted
/// before it that the driver holds aside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForegroundOrder {
    /// Starts ahead of the waiting background job while that job has turns
    /// left, so the job waits behind at most one background job.
    AheadOfWaitingBackground,
    /// Starts behind every job admitted before it.
    AdmissionOrder,
}

/// How the driver orders an admitted job: its seat's class and, for a
/// foreground job, its [`ForegroundOrder`]. Fixed at admission, so a
/// background job never carries a foreground order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Priority {
    Foreground(ForegroundOrder),
    Background,
}

impl Priority {
    fn class(self) -> JobClass {
        match self {
            Self::Foreground(_) => JobClass::Foreground,
            Self::Background => JobClass::Background,
        }
    }

    /// Whether the job may start while a background job waits aside.
    fn passes_waiting_background(self) -> bool {
        self == Self::Foreground(ForegroundOrder::AheadOfWaitingBackground)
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

    /// Where this job starts, when admitted on a foreground seat, relative
    /// to a background job admitted before it. A job admitted on the
    /// background seat is not asked.
    fn foreground_order(&self) -> ForegroundOrder;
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
    priority: Priority,
    admitted_at: Instant,
    deadline: Instant,
    turn: Arc<JobTurn>,
    reservation: Option<WriteReservation>,
}

impl<J> LaneJob<J> {
    fn class(&self) -> JobClass {
        self.priority.class()
    }

    /// Whether the job may still start: neither started nor answered.
    fn turn_open(&self) -> bool {
        self.turn.0.load(Ordering::Acquire) == JobTurn::WAITING
    }
}

/// A background job the driver reached, waiting aside while later
/// foreground groups start ahead of it.
struct WaitingBackground<J> {
    job: LaneJob<J>,
    /// Foreground groups that may still start ahead of it.
    turns: usize,
}

impl<J> WaitingBackground<J> {
    fn spent(&self) -> bool {
        self.turns == 0
    }

    fn into_job(self) -> LaneJob<J> {
        self.job
    }
}

/// What a started group holds for each of its jobs until the group is
/// answered.
struct Seat {
    class: JobClass,
    admitted_at: Instant,
    _reservation: Option<WriteReservation>,
}

/// The lane's seat counts, shared with the [`LaneSeats`] of every started
/// group and with every caller holding or waiting for the background seat.
struct SeatCounts {
    /// Foreground jobs admitted and not yet answered.
    foreground: AtomicUsize,
    /// The background seat and the callers waiting for it.
    background: Mutex<SeatLine>,
    /// Callers that may wait for the background seat at once.
    seat_waiters: NonZeroUsize,
    /// Time from a group's start to its answer.
    service: Ewma,
    /// The same, per class of the group's head job, indexed like
    /// [`JobClass::ALL`].
    class_service: [Ewma; JobClass::ALL.len()],
    metrics: Arc<RegistryMetrics>,
    /// Notified whenever the background seat is freed, so a caller waiting
    /// for the lane to go idle sees a seat freed outside the lane's driver.
    idle: Arc<ResidencySignal>,
}

/// Who holds the background seat and who waits for it, in arrival order.
/// A caller waits only while the seat is held, so an empty line with a
/// free seat is the only state in which a caller takes the seat at once.
#[derive(Default)]
struct SeatLine {
    /// The seat is held by a job or handed to a waiting caller.
    held: bool,
    next_ticket: u64,
    waiting: VecDeque<SeatWaiter>,
}

impl SeatLine {
    fn position(&self, ticket: u64) -> Option<usize> {
        self.waiting
            .iter()
            .position(|waiter| waiter.ticket == ticket)
    }
}

/// One caller waiting for the background seat; `handed` wakes it once the
/// seat is its own.
struct SeatWaiter {
    ticket: u64,
    handed: flume::Sender<()>,
}

impl SeatCounts {
    fn free(&self, class: JobClass) {
        match class {
            JobClass::Foreground => {
                self.foreground.fetch_sub(1, Ordering::AcqRel);
            }
            JobClass::Background => self.hand_on_background(),
        }
    }

    /// Hand the background seat to the longest waiting caller, or free it
    /// when no caller waits.
    fn hand_on_background(&self) {
        let mut line = self.background.lock();
        while let Some(next) = line.waiting.pop_front() {
            if next.handed.send(()).is_ok() {
                return;
            }
        }
        line.held = false;
        drop(line);
        self.idle.notify();
    }

    fn class_service(&self, class: JobClass) -> &Ewma {
        match class {
            JobClass::Foreground => &self.class_service[0],
            JobClass::Background => &self.class_service[1],
        }
    }

    /// Foreground groups a waiting background job lets start ahead of it.
    /// While both classes wait, the lane's service time is shared equally
    /// between them (1 / [`JobClass::ALL`] each), so a background job yields
    /// for as many foreground groups as fit in its own measured service
    /// time: ⌈S_background / S_foreground⌉, at least one. Until both classes
    /// have a measured service time, the job keeps its admission place.
    fn background_turns(&self) -> usize {
        let background = self.class_service(JobClass::Background).micros();
        let foreground = self.class_service(JobClass::Foreground).micros();
        if background == 0 || foreground == 0 {
            return 0;
        }
        usize::try_from(background.div_ceil(foreground)).unwrap_or(usize::MAX)
    }

    /// Jobs admitted and not yet answered, both classes; a background seat
    /// handed to a waiting caller counts as admitted.
    fn queued(&self) -> usize {
        self.foreground.load(Ordering::Acquire) + usize::from(self.background.lock().held)
    }

    /// The retry hint for a job at `position` in the queue: the measured
    /// service time of that many jobs, rounded up to whole milliseconds and
    /// held within 5 ms ..= 5 s.
    fn retry_after_ms(&self, position: usize) -> NonZeroU32 {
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

    /// A refusal of a `class` job, counted under its class and cause.
    fn refusal(&self, class: JobClass, cause: BackpressureCause, position: usize) -> Backpressure {
        self.metrics.backpressure(class, cause);
        Backpressure {
            cause,
            retry_after_ms: self.retry_after_ms(position),
        }
    }
}

/// What a job brings to its lane: a client write the reservation of its
/// bytes against the shard's write budget, derived work the lane's
/// background seat.
pub enum JobSeat {
    Foreground(Option<WriteReservation>),
    Background(BackgroundSeat),
}

/// A lane's background seat, held by one caller until its job is admitted.
/// Dropping it unused hands the seat to the next waiting caller.
pub struct BackgroundSeat {
    counts: Option<Arc<SeatCounts>>,
}

impl BackgroundSeat {
    fn held(counts: &Arc<SeatCounts>) -> Self {
        Self {
            counts: Some(Arc::clone(counts)),
        }
    }

    /// Give the seat to the job being admitted; the job frees it once it
    /// is answered.
    fn admit(mut self) {
        self.counts = None;
    }
}

impl Drop for BackgroundSeat {
    fn drop(&mut self) {
        if let Some(counts) = self.counts.take() {
            counts.hand_on_background();
        }
    }
}

/// A caller's answer to a request for the background seat.
pub enum SeatRequest {
    /// The seat was free and no caller waited for it: it is this caller's.
    Seated(BackgroundSeat),
    /// The caller waits in line behind every earlier caller.
    Queued(SeatTicket),
}

/// A caller's place in line for a lane's background seat. Dropping it
/// leaves the line; a ticket dropped after the seat was handed to it hands
/// the seat on to the next caller.
pub struct SeatTicket {
    counts: Arc<SeatCounts>,
    ticket: u64,
    handed: flume::Receiver<()>,
    settled: bool,
}

impl SeatTicket {
    /// Resolves once the seat may have been handed to this ticket; check
    /// with [`Self::try_take`]. Dropping it before it resolves loses
    /// nothing.
    pub async fn handed(&self) {
        let _ = self.handed.recv_async().await;
    }

    /// The seat, once it was handed to this ticket; `None` while earlier
    /// callers still hold or wait for it.
    pub fn try_take(&mut self) -> Option<BackgroundSeat> {
        if self
            .counts
            .background
            .lock()
            .position(self.ticket)
            .is_some()
        {
            return None;
        }
        self.settled = true;
        Some(BackgroundSeat::held(&self.counts))
    }

    /// The seat if it was handed to this ticket; otherwise the ticket
    /// leaves the line and the caller is refused
    /// [`BackpressureCause::QueueFull`], counted as a background refusal.
    pub fn settle(mut self) -> Result<BackgroundSeat, Backpressure> {
        let mut line = self.counts.background.lock();
        let Some(position) = line.position(self.ticket) else {
            drop(line);
            self.settled = true;
            return Ok(BackgroundSeat::held(&self.counts));
        };
        line.waiting.remove(position);
        drop(line);
        self.settled = true;
        Err(self.counts.refusal(
            JobClass::Background,
            BackpressureCause::QueueFull,
            self.counts.queued().saturating_add(position),
        ))
    }
}

impl Drop for SeatTicket {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        let mut line = self.counts.background.lock();
        if let Some(position) = line.position(self.ticket) {
            line.waiting.remove(position);
            return;
        }
        drop(line);
        self.counts.hand_on_background();
    }
}

/// The seats and reservations of one started group. Dropping it, once
/// every job in the group is answered, records the group's service time and
/// frees its seats.
pub struct LaneSeats {
    counts: Arc<SeatCounts>,
    started: Instant,
    /// The class of the group's head job.
    class: JobClass,
    seats: Vec<Seat>,
}

impl Drop for LaneSeats {
    fn drop(&mut self) {
        let service = self.started.elapsed();
        self.counts.service.record(service);
        self.counts.class_service(self.class).record(service);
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
    /// A lane admitting reserved foreground jobs plus one background job,
    /// with at most `seat_waiters` callers waiting for the background seat.
    /// `idle` is notified each time the background seat is freed.
    pub fn new(
        metrics: Arc<RegistryMetrics>,
        seat_waiters: NonZeroUsize,
        idle: Arc<ResidencySignal>,
    ) -> Self {
        let (tx, rx) = flume::unbounded();
        Self {
            tx,
            rx,
            counts: Arc::new(SeatCounts {
                foreground: AtomicUsize::new(0),
                background: Mutex::new(SeatLine::default()),
                seat_waiters,
                service: Ewma::default(),
                class_service: Default::default(),
                metrics,
                idle,
            }),
            running: AtomicBool::new(false),
            append: Ewma::default(),
        }
    }

    /// Ask for the lane's background seat. A caller takes it at once only
    /// when it is free and no caller waits for it; otherwise the caller
    /// joins the end of the line. A caller finding `seat_waiters` callers
    /// already waiting is refused [`BackpressureCause::QueueFull`].
    pub fn request_background_seat(&self) -> Result<SeatRequest, Backpressure> {
        let mut line = self.counts.background.lock();
        if !line.held {
            line.held = true;
            return Ok(SeatRequest::Seated(BackgroundSeat::held(&self.counts)));
        }
        let waiting = line.waiting.len();
        if waiting >= self.counts.seat_waiters.get() {
            drop(line);
            return Err(self.counts.refusal(
                JobClass::Background,
                BackpressureCause::QueueFull,
                self.queued().saturating_add(waiting),
            ));
        }
        let ticket = line.next_ticket;
        line.next_ticket = line.next_ticket.wrapping_add(1);
        let (handed, receiver) = flume::bounded(1);
        line.waiting.push_back(SeatWaiter { ticket, handed });
        Ok(SeatRequest::Queued(SeatTicket {
            counts: Arc::clone(&self.counts),
            ticket,
            handed: receiver,
            settled: false,
        }))
    }

    /// Whether `seat` is this lane's background seat.
    pub fn holds(&self, seat: &BackgroundSeat) -> bool {
        seat.counts
            .as_ref()
            .is_some_and(|counts| Arc::ptr_eq(counts, &self.counts))
    }

    /// Admit `work` behind every job already admitted. A foreground job
    /// brings the reservation of its bytes, held until it is answered; a
    /// background job brings the lane's background seat, held until it is
    /// answered. A background seat of another lane is refused
    /// [`BackpressureCause::QueueFull`]. A refused job is dropped unanswered;
    /// the caller answers with the refusal. An admitted job must start by
    /// `deadline`; its caller keeps the returned [`QueuedJob`] to expire it
    /// then.
    pub fn try_submit(
        &self,
        work: J,
        seat: JobSeat,
        deadline: Instant,
    ) -> Result<(LaneAdmission, QueuedJob), Backpressure> {
        self.try_admit(work, seat, deadline)
            .map_err(|(refusal, _work)| refusal)
    }

    /// [`Self::try_submit`], handing `work` back with its refusal.
    pub fn try_admit(
        &self,
        work: J,
        seat: JobSeat,
        deadline: Instant,
    ) -> Result<(LaneAdmission, QueuedJob), (Backpressure, J)> {
        let priority = match &seat {
            JobSeat::Foreground(_) => Priority::Foreground(work.foreground_order()),
            JobSeat::Background(_) => Priority::Background,
        };
        let class = priority.class();
        let reservation = match seat {
            JobSeat::Foreground(reservation) => {
                self.counts.foreground.fetch_add(1, Ordering::AcqRel);
                reservation
            }
            JobSeat::Background(seat) => {
                if !self.holds(&seat) {
                    drop(seat);
                    return Err((
                        self.refusal(
                            class,
                            BackpressureCause::QueueFull,
                            self.queued().saturating_add(1),
                        ),
                        work,
                    ));
                }
                seat.admit();
                None
            }
        };
        let turn = Arc::new(JobTurn::waiting());
        let job = LaneJob {
            work,
            priority,
            admitted_at: Instant::now(),
            deadline,
            turn: Arc::clone(&turn),
            reservation,
        };
        // The receiver lives as long as the lane, so an unbounded send
        // always finds room; the jobs' reservations bound what it holds.
        if let Err(unsent) = self.tx.send(job) {
            self.release(class);
            return Err((
                self.refusal(class, BackpressureCause::QueueFull, self.queued() + 1),
                unsent.0.work,
            ));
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

    /// Start admitted jobs through `runner` until the lane is empty and the
    /// runner has settled every group. Jobs start in admission order, except
    /// that a background job the driver reaches waits aside while up to
    /// `SeatCounts::background_turns` groups of later foreground jobs in
    /// [`ForegroundOrder::AheadOfWaitingBackground`] start; it starts as
    /// soon as its turns are spent, the lane holds no other job, or the next
    /// job is in [`ForegroundOrder::AdmissionOrder`]. Each started job
    /// takes into its group every job queued right behind it that
    /// [joins](LaneWork::joins) it; the group's seats and reservations are
    /// freed once the runner has answered every job in it. Before it starts
    /// a group, and whenever the lane is empty, the driver settles whatever
    /// the runner can settle.
    /// Exactly one driver runs per lane: start it only on
    /// [`LaneAdmission::StartDriver`].
    pub async fn drive_with<R: LaneRunner<J>>(&self, mut runner: R) {
        let mut next: Option<LaneJob<J>> = None;
        let mut waiting: Option<WaitingBackground<J>> = None;
        loop {
            if runner.settleable() {
                runner.settle().await;
                continue;
            }
            // A waiting background job whose turns are spent starts before
            // any later job, and one the lane has nothing else for starts
            // at once; either way it does not wait aside again.
            let spent = waiting
                .take_if(|aside| aside.spent())
                .map(WaitingBackground::into_job);
            let (job, reached) = match spent {
                Some(job) => (job, true),
                None => match next.take() {
                    Some(job) => (job, false),
                    None => match self.rx.try_recv() {
                        Ok(job) => (job, false),
                        Err(_) if waiting.is_some() => match waiting.take() {
                            Some(aside) => (aside.into_job(), true),
                            None => continue,
                        },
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
                                Some(job) => (job, false),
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
                },
            };
            let job = match (reached, job.priority, waiting.take()) {
                (true, _, aside) => {
                    waiting = aside;
                    job
                }
                (false, Priority::Background, None) => {
                    let turns = self.counts.background_turns();
                    if turns > 0 {
                        waiting = Some(WaitingBackground { job, turns });
                        continue;
                    }
                    job
                }
                (false, priority, Some(aside))
                    if aside.job.turn_open() && priority.passes_waiting_background() =>
                {
                    waiting = Some(aside);
                    job
                }
                (false, _, Some(aside)) => {
                    // The job behind keeps its admission place, or the
                    // waiting background job was already answered: that job
                    // starts first.
                    next = Some(job);
                    aside.into_job()
                }
                (false, _, None) => job,
            };
            let started = Instant::now();
            let class = job.class();
            let Some(LaneJob {
                mut work,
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
            // A job already held for the next turn is ahead of every queued
            // job, so the group takes none of them past it.
            while next.is_none() {
                let Ok(queued) = self.rx.try_recv() else {
                    break;
                };
                let passes = waiting.is_none() || queued.priority.passes_waiting_background();
                if !passes || !work.joins(&queued.work) {
                    next = Some(queued);
                    break;
                }
                if let Some(joined) = self.start(queued, started) {
                    let class = joined.class();
                    work.join(joined.work);
                    seats.push(Seat {
                        class,
                        admitted_at: joined.admitted_at,
                        _reservation: joined.reservation,
                    });
                }
            }
            if let Some(aside) = waiting.as_mut() {
                aside.turns = aside.turns.saturating_sub(1);
            }
            let seats = LaneSeats {
                counts: Arc::clone(&self.counts),
                started,
                class,
                seats,
            };
            runner.start(work, seats).await;
        }
    }

    /// Claim `job` for running at `now`. A job past its deadline is answered
    /// [`BackpressureCause::QueueDeadline`] instead, and one its caller
    /// already expired is dropped; either frees its seat and `None` returns.
    fn start(&self, job: LaneJob<J>, now: Instant) -> Option<LaneJob<J>> {
        let class = job.class();
        if now > job.deadline {
            if job.turn.expire() {
                let refusal = self.refusal(class, BackpressureCause::QueueDeadline, self.queued());
                job.work.refuse(refusal.into());
            }
            self.release(class);
            return None;
        }
        if !job.turn.start() {
            // Its caller was already answered QueueDeadline.
            self.release(class);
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

    /// Jobs admitted and not yet answered, both classes.
    pub fn queued(&self) -> usize {
        self.counts.queued()
    }

    /// No job is admitted and no driver runs.
    pub fn is_idle(&self) -> bool {
        self.queued() == 0 && !self.running.load(Ordering::SeqCst)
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
        self.counts.refusal(class, cause, position)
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
    /// group runs as its head, carrying every joined job behind it. `order`
    /// places it, admitted on a foreground seat, against a waiting
    /// background job.
    struct FakeJob {
        id: u32,
        reply: flume::Sender<Result<u32, OpError>>,
        groupable: bool,
        order: ForegroundOrder,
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

        fn foreground_order(&self) -> ForegroundOrder {
            self.order
        }
    }

    /// A caller that stopped waiting leaves the send without a receiver.
    fn answer(reply: &flume::Sender<Result<u32, OpError>>, outcome: Result<u32, OpError>) {
        match reply.send(outcome) {
            Ok(()) | Err(flume::SendError(_)) => {}
        }
    }

    /// Callers a test lane lets wait for its background seat.
    const SEAT_WAITERS: usize = 4;

    fn lane() -> (WriteLane<FakeJob>, Arc<RegistryMetrics>) {
        let (lane, metrics, _idle) = signalled_lane();
        (lane, metrics)
    }

    /// A test lane and the signal it notifies when its background seat frees.
    fn signalled_lane() -> (
        WriteLane<FakeJob>,
        Arc<RegistryMetrics>,
        Arc<ResidencySignal>,
    ) {
        let metrics = Arc::new(RegistryMetrics::default());
        let idle = Arc::new(ResidencySignal::default());
        (
            WriteLane::new(
                Arc::clone(&metrics),
                NonZeroUsize::new(SEAT_WAITERS).unwrap(),
                Arc::clone(&idle),
            ),
            metrics,
            idle,
        )
    }

    fn job(id: u32) -> (FakeJob, flume::Receiver<Result<u32, OpError>>) {
        let (reply, observer) = flume::bounded(1);
        (
            FakeJob {
                id,
                reply,
                groupable: false,
                order: ForegroundOrder::AheadOfWaitingBackground,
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
        let seat = match class {
            JobClass::Foreground => JobSeat::Foreground(None),
            JobClass::Background => JobSeat::Background(seated(lane)),
        };
        let _admission = lane.try_submit(work, seat, later()).unwrap();
        observer
    }

    /// The background seat of a lane whose seat is free.
    fn seated(lane: &WriteLane<FakeJob>) -> BackgroundSeat {
        match lane.request_background_seat() {
            Ok(SeatRequest::Seated(seat)) => seat,
            Ok(SeatRequest::Queued(_)) => panic!("the background seat was held"),
            Err(refusal) => panic!("the background seat was refused: {refusal:?}"),
        }
    }

    /// A place in line for a lane's held background seat.
    fn queued(lane: &WriteLane<FakeJob>) -> SeatTicket {
        match lane.request_background_seat() {
            Ok(SeatRequest::Queued(ticket)) => ticket,
            Ok(SeatRequest::Seated(_)) => panic!("a later caller took the seat at once"),
            Err(refusal) => panic!("the line refused a caller: {refusal:?}"),
        }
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
                .try_submit(work, JobSeat::Foreground(Some(reservation)), later())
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
            .try_submit(work, JobSeat::Foreground(Some(reservation)), later())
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
                .try_submit(work, JobSeat::Foreground(None), later())
                .unwrap();
            observers.push(observer);
        }
        observers.push(submit(&lane, 4, JobClass::Foreground));
        let (work, observer) = groupable(5);
        let _admission = lane
            .try_submit(work, JobSeat::Foreground(None), later())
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
            .try_submit(head, JobSeat::Foreground(None), later())
            .unwrap();
        let (expired, expired_observer) = groupable(2);
        let past = Instant::now()
            .checked_sub(Duration::from_millis(10))
            .unwrap();
        let _admission = lane
            .try_submit(expired, JobSeat::Foreground(None), past)
            .unwrap();
        let (tail, tail_observer) = groupable(3);
        let _admission = lane
            .try_submit(tail, JobSeat::Foreground(None), later())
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
    fn a_second_background_job_waits_in_line_for_the_held_seat() {
        let (lane, metrics) = lane();
        let _background = submit(&lane, 0, JobClass::Background);
        let _first = submit(&lane, 1, JobClass::Foreground);
        assert_eq!(lane.queued(), 2);

        let ticket = queued(&lane);
        assert_eq!(lane.queued(), 2, "a waiting caller is not admitted");
        let Err(refusal) = ticket.settle() else {
            panic!("a caller whose deadline passed in line took the seat");
        };
        assert_eq!(refusal.cause(), BackpressureCause::QueueFull);
        assert_eq!(refusal.retry_after_ms(), lane.counts.retry_after_ms(2));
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
    fn background_callers_get_the_seat_in_arrival_order() {
        let (lane, _) = lane();
        let held = seated(&lane);
        let mut line: Vec<(u32, SeatTicket)> = (1..=3).map(|id| (id, queued(&lane))).collect();

        drop(held);
        let newcomer = queued(&lane);
        line.push((4, newcomer));
        let mut served = Vec::new();
        while !line.is_empty() {
            let seated: Vec<_> = line
                .iter_mut()
                .filter_map(|(id, ticket)| ticket.try_take().map(|seat| (*id, seat)))
                .collect();
            assert_eq!(seated.len(), 1, "the seat is handed to exactly one caller");
            let (id, seat) = seated.into_iter().next().unwrap();
            line.retain(|(waiting, _)| *waiting != id);
            served.push(id);
            drop(seat);
        }
        assert_eq!(
            served,
            vec![1, 2, 3, 4],
            "a freed seat goes to the longest waiting caller, never to a later arrival"
        );
        assert!(lane.is_idle(), "the last caller frees the seat");
        drop(seated(&lane));
    }

    #[test]
    fn a_handed_seat_reaches_its_job_and_frees_once_the_job_is_answered() {
        let (lane, _) = lane();
        let held = seated(&lane);
        let mut ticket = queued(&lane);
        assert!(ticket.try_take().is_none());
        block_on(async {
            assert!(
                futures_lite::future::poll_once(ticket.handed())
                    .await
                    .is_none(),
                "a caller waits while the seat is held"
            );
        });
        drop(held);
        block_on(ticket.handed());
        let seat = ticket.try_take().expect("the seat was handed on");
        assert!(lane.holds(&seat));
        let (work, observer) = job(7);
        let _admission = lane
            .try_submit(work, JobSeat::Background(seat), later())
            .unwrap();
        assert_eq!(lane.queued(), 1);
        assert_eq!(drain(&lane), vec![7]);
        assert_eq!(observer.recv().unwrap().unwrap(), 7);
        assert!(lane.is_idle());
    }

    #[test]
    fn a_caller_that_leaves_the_line_does_not_hold_up_the_next() {
        let (lane, metrics) = lane();
        let held = seated(&lane);
        let timed_out = queued(&lane);
        let dropped = queued(&lane);
        let mut next = queued(&lane);
        assert!(timed_out.settle().is_err(), "its deadline passed in line");
        drop(dropped);
        assert_eq!(
            metrics.backpressure_count(JobClass::Background, BackpressureCause::QueueFull),
            1,
            "only the caller answered at its deadline is refused"
        );
        drop(held);
        assert!(
            next.try_take().is_some(),
            "the seat skips callers that left"
        );
    }

    #[test]
    fn a_caller_dropped_after_the_seat_was_handed_to_it_hands_it_on() {
        let (lane, _) = lane();
        let held = seated(&lane);
        let first = queued(&lane);
        let mut second = queued(&lane);
        let mut third = queued(&lane);
        drop(held);
        drop(first);
        let seat = second
            .try_take()
            .expect("the seat passed to the next caller");
        assert!(third.try_take().is_none());
        drop(seat);
        let seat = third
            .settle()
            .expect("a seat handed before the deadline is the caller's");
        drop(seat);
        assert!(lane.is_idle());
    }

    #[test]
    fn a_seat_freed_outside_the_driver_wakes_callers_waiting_for_the_lane_to_go_idle() {
        let (lane, _, idle) = signalled_lane();
        let held = seated(&lane);
        let ticket = queued(&lane);
        let seen = idle.epoch();
        drop(held);
        assert_eq!(
            idle.epoch(),
            seen,
            "a seat handed to a waiting caller leaves the lane busy"
        );
        assert!(!lane.is_idle());
        let waiting = idle
            .listen(seen)
            .expect("nothing freed the seat since the epoch was noted");
        drop(ticket);
        assert!(
            lane.is_idle(),
            "a caller leaving with the handed seat frees it"
        );
        assert!(
            waiting.try_recv().is_err() && waiting.is_disconnected(),
            "the caller waiting for the lane to go idle is woken"
        );
        assert_ne!(idle.epoch(), seen);
    }

    #[test]
    fn the_line_for_the_background_seat_is_bounded() {
        let (lane, metrics) = lane();
        let _held = seated(&lane);
        let _line: Vec<_> = (0..SEAT_WAITERS).map(|_| queued(&lane)).collect();
        let Err(refusal) = lane.request_background_seat() else {
            panic!("a caller beyond the bound joined the line");
        };
        assert_eq!(refusal.cause(), BackpressureCause::QueueFull);
        assert_eq!(
            metrics.backpressure_count(JobClass::Background, BackpressureCause::QueueFull),
            1
        );
    }

    #[test]
    fn a_background_seat_of_another_lane_is_refused() {
        let (other, _) = lane();
        let (lane, metrics) = lane();
        let (work, _observer) = job(1);
        queue_full(lane.try_submit(work, JobSeat::Background(seated(&other)), later()));
        assert!(
            other.is_idle(),
            "the refused seat is handed back to its lane"
        );
        assert!(lane.is_idle());
        assert_eq!(
            metrics.backpressure_count(JobClass::Background, BackpressureCause::QueueFull),
            1
        );
    }

    #[test]
    fn refusals_are_counted_under_the_refused_jobs_class() {
        let (lane, metrics) = lane();
        let _held = submit(&lane, 0, JobClass::Background);
        assert!(queued(&lane).settle().is_err());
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
            .try_submit(late, JobSeat::Foreground(None), later())
            .unwrap();
        assert!(lane.expire(&late_turn).is_some());
        assert_eq!(drain(&lane), vec![0]);
        let (expired, expired_observer) = job(3);
        let past = Instant::now()
            .checked_sub(Duration::from_millis(10))
            .unwrap();
        let _admission = lane
            .try_submit(expired, JobSeat::Background(seated(&lane)), past)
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
            .try_submit(expired, JobSeat::Foreground(None), past)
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
            .try_submit(head, JobSeat::Foreground(None), later())
            .unwrap();
        let (waiting, waiting_observer) = job(2);
        let (_, waiting_turn) = lane
            .try_submit(waiting, JobSeat::Foreground(None), later())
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
        assert_eq!(lane.counts.retry_after_ms(10).get(), RETRY_AFTER_FLOOR_MS);

        lane.counts.service.record(Duration::from_micros(900));
        assert_eq!(lane.counts.retry_after_ms(10).get(), 9);
        assert_eq!(lane.counts.retry_after_ms(11).get(), 10, "rounds up");
        assert_eq!(lane.counts.retry_after_ms(1).get(), RETRY_AFTER_FLOOR_MS);
        assert_eq!(
            lane.counts.retry_after_ms(10_000).get(),
            RETRY_AFTER_CEILING_MS
        );
        assert_eq!(
            lane.counts.retry_after_ms(usize::MAX).get(),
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
            lane.try_submit(first, JobSeat::Foreground(None), later())
                .unwrap()
                .0,
            LaneAdmission::StartDriver
        );
        let (second, _b) = job(2);
        assert_eq!(
            lane.try_submit(second, JobSeat::Foreground(None), later())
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
                    lane.try_submit(third, JobSeat::Foreground(None), later())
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
            lane.try_submit(fourth, JobSeat::Foreground(None), later())
                .unwrap()
                .0,
            LaneAdmission::StartDriver
        );
    }

    /// Seed each class's measured service time, as a lane that served both
    /// classes would hold it.
    fn measured(lane: &WriteLane<FakeJob>, foreground_us: u64, background_us: u64) {
        lane.counts
            .class_service(JobClass::Foreground)
            .record(Duration::from_micros(foreground_us));
        lane.counts
            .class_service(JobClass::Background)
            .record(Duration::from_micros(background_us));
    }

    #[test]
    fn background_turns_share_the_lane_equally_by_measured_service_time() {
        let (unmeasured, _) = lane();
        assert_eq!(
            unmeasured.counts.background_turns(),
            0,
            "an unmeasured lane keeps admission order"
        );
        let cases = [(1_000, 3_000, 3), (1_000, 2_500, 3), (1_000, 100, 1)];
        for (foreground_us, background_us, turns) in cases {
            let (lane, _) = lane();
            measured(&lane, foreground_us, background_us);
            assert_eq!(lane.counts.background_turns(), turns);
        }
    }

    #[test]
    fn a_foreground_write_waits_behind_at_most_one_background_job() {
        let (lane, _) = lane();
        measured(&lane, 1_000, 3_000);
        let background = submit(&lane, 0, JobClass::Background);
        let foreground: Vec<_> = (1..=4)
            .map(|id| submit(&lane, id, JobClass::Foreground))
            .collect();
        assert_eq!(
            drain(&lane),
            vec![1, 2, 3, 0, 4],
            "three later foreground writes start ahead of the background job, \
             which then starts before the fourth"
        );
        assert_eq!(background.recv().unwrap().unwrap(), 0);
        for (id, observer) in (1..=4).zip(foreground) {
            assert_eq!(observer.recv().unwrap().unwrap(), id);
        }

        let _background = submit(&lane, 5, JobClass::Background);
        let (barrier, _barrier_observer) = job(6);
        let barrier = FakeJob {
            order: ForegroundOrder::AdmissionOrder,
            ..barrier
        };
        let _admission = lane
            .try_submit(barrier, JobSeat::Foreground(None), later())
            .unwrap();
        let _after = submit(&lane, 7, JobClass::Foreground);
        assert_eq!(
            drain(&lane),
            vec![5, 6, 7],
            "a write in admission order runs behind the background job"
        );
        assert!(lane.is_idle());
    }

    /// One arrival step: foreground jobs as (starts ahead of a waiting
    /// background job, groupable), and whether a background job arrives.
    type Arrivals = (Vec<(bool, bool)>, bool);

    /// A group as the driver started it, with the turns a background job
    /// waiting at that moment was given.
    struct Started {
        ids: Vec<u32>,
        turns: usize,
    }

    /// A job as admitted: its priority and how many groups had started
    /// before it.
    struct Admitted {
        priority: Priority,
        after_groups: usize,
    }

    impl Admitted {
        fn class(&self) -> JobClass {
            self.priority.class()
        }
    }

    /// Drives a lane through scripted arrivals: each started group is
    /// answered at once, then the next step arrives. Background arrivals
    /// wait for the lane's seat and are admitted once it is free.
    struct Script<'a> {
        lane: &'a WriteLane<FakeJob>,
        steps: std::vec::IntoIter<Arrivals>,
        pending_background: usize,
        admitted: Vec<Admitted>,
        started: Vec<Started>,
    }

    impl Script<'_> {
        fn admit(&mut self, seat: JobSeat, ahead: bool, groupable: bool) {
            let id = u32::try_from(self.admitted.len()).unwrap();
            let (work, _observer) = job(id);
            let order = if ahead {
                ForegroundOrder::AheadOfWaitingBackground
            } else {
                ForegroundOrder::AdmissionOrder
            };
            let priority = match seat {
                JobSeat::Foreground(_) => Priority::Foreground(order),
                JobSeat::Background(_) => Priority::Background,
            };
            let work = FakeJob {
                order,
                groupable,
                ..work
            };
            self.admitted.push(Admitted {
                priority,
                after_groups: self.started.len(),
            });
            let _admission = self.lane.try_submit(work, seat, later()).unwrap();
        }

        fn arrive(&mut self) {
            if let Some((foreground, background)) = self.steps.next() {
                for (ahead, groupable) in foreground {
                    self.admit(JobSeat::Foreground(None), ahead, groupable);
                }
                self.pending_background += usize::from(background);
            }
            if self.pending_background > 0 {
                match self.lane.request_background_seat() {
                    Ok(SeatRequest::Seated(seat)) => {
                        self.pending_background -= 1;
                        self.admit(JobSeat::Background(seat), true, false);
                    }
                    Ok(SeatRequest::Queued(_)) => {}
                    Err(refusal) => panic!("an empty seat line refused: {refusal:?}"),
                }
            }
        }

        fn done(&self) -> bool {
            self.steps.len() == 0 && self.pending_background == 0
        }
    }

    impl LaneRunner<FakeJob> for &mut Script<'_> {
        async fn start(&mut self, job: FakeJob, seats: LaneSeats) {
            let mut ids = vec![job.id];
            ids.extend(job.joined.iter().map(|joined| joined.id));
            self.started.push(Started {
                ids,
                turns: self.lane.counts.background_turns(),
            });
            answer(&job.reply, Ok(job.id));
            for joined in &job.joined {
                answer(&joined.reply, Ok(joined.id));
            }
            drop(seats);
            self.arrive();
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

    proptest::proptest! {
        #[test]
        fn every_arrival_order_keeps_class_order_and_bounds_each_class_wait(
            steps in proptest::collection::vec(
                (
                    proptest::collection::vec(
                        (proptest::bool::weighted(0.8), proptest::bool::ANY),
                        0..4,
                    ),
                    proptest::bool::ANY,
                ),
                1..24,
            ),
            foreground_us in 1u64..5_000,
            background_us in 1u64..20_000,
        ) {
            let (lane, _) = lane();
            measured(&lane, foreground_us, background_us);
            let mut script = Script {
                lane: &lane,
                steps: steps.into_iter(),
                pending_background: 0,
                admitted: Vec::new(),
                started: Vec::new(),
            };
            script.arrive();
            loop {
                block_on(lane.drive_with(&mut script));
                if script.done() {
                    break;
                }
                script.arrive();
            }
            proptest::prop_assert!(lane.is_idle());

            let admitted = &script.admitted;
            let started = &script.started;
            let group_of: Vec<usize> = {
                let mut group_of = vec![usize::MAX; admitted.len()];
                for (group, start) in started.iter().enumerate() {
                    for &id in &start.ids {
                        proptest::prop_assert_eq!(group_of[id as usize], usize::MAX, "ran twice");
                        group_of[id as usize] = group;
                    }
                }
                group_of
            };
            proptest::prop_assert!(
                group_of.iter().all(|&group| group != usize::MAX),
                "every admitted job runs"
            );
            let head_class = |group: usize| admitted[started[group].ids[0] as usize].class();

            for class in JobClass::ALL {
                let order: Vec<u32> = started
                    .iter()
                    .flat_map(|start| start.ids.iter().copied())
                    .filter(|&id| admitted[id as usize].class() == class)
                    .collect();
                proptest::prop_assert!(
                    order.windows(2).all(|pair| pair[0] < pair[1]),
                    "{:?} jobs start in admission order: {:?}", class, order
                );
            }

            for (id, job) in admitted.iter().enumerate() {
                let ran = group_of[id];
                match job.class() {
                    JobClass::Foreground => {
                        let ahead = (job.after_groups..ran)
                            .filter(|&group| head_class(group) == JobClass::Background)
                            .count();
                        proptest::prop_assert!(
                            ahead <= 1,
                            "foreground job {} waited behind {} background jobs", id, ahead
                        );
                    }
                    JobClass::Background => {
                        let passers: Vec<usize> = (job.after_groups..ran)
                            .filter(|&group| {
                                started[group].ids.iter().all(|&later| later as usize > id)
                            })
                            .collect();
                        for &group in &passers {
                            proptest::prop_assert!(
                                started[group].ids.iter().all(|&later| {
                                    admitted[later as usize].priority.passes_waiting_background()
                                }),
                                "only foreground jobs ordered ahead of a waiting background job start ahead"
                            );
                        }
                        if let Some(&first) = passers.first() {
                            proptest::prop_assert!(
                                passers.len() <= started[first].turns,
                                "background job {} let {} groups ahead, share {}",
                                id, passers.len(), started[first].turns
                            );
                        }
                    }
                }
            }
        }
    }
}
