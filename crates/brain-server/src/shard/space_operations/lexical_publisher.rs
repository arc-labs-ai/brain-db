//! Publishing the pending lexical changes of a space's records.
//!
//! Every pending lexical change, including a derivation's statements, is
//! published off the space's write lane in commit order. One page takes one
//! statement-index commit. The lane dispatches the page and later settles it.
//! Writes continue while the statement indexer makes the page searchable.
//! The next page takes changes committed during the previous publication,
//! up to one page, so index commits coalesce under load without a timer.
//!
//! A write that leaves changes, a generation's admission, or an indexer
//! announcement for a deferred or failed publication triggers the publisher.
//! One run per generation drains the pending changes. Triggers during a run
//! coalesce into one further run.
//!
//! A refused, unprojectable, unwritable or uncompletable publication consumes
//! an attempt per change when the failure can be recorded, and runs again
//! once the retry backoff for its changes' failed attempts has passed, or
//! earlier on the indexer's next announcement or the space's next admission;
//! one whose failure could not be recorded consumes none and runs again after
//! the backoff's first delay, or earlier on those triggers. A publication the
//! indexer did not take, and a run that ended without finding its
//! generation's changes drained (a lane step expired or dropped, a generation
//! not resident or not readable), consume none and run again after the
//! backoff for the generation's runs in a row that ended so, or earlier on
//! the indexer's next announcement or the space's next admission. A publication the space's lane refused consumes
//! none and runs again once the lane's retry hint has passed, or earlier on
//! those triggers; a refused retry waits for the new hint. Exhausted changes
//! fail their obligations or are abandoned when no write is waiting on them.
//!
//! No pending change waits on a later write: a run ends either having read no
//! pending change of its generation, or with the generation parked on a
//! retry time the retry task wakes for.
//!
//! A generation's first lane refusal since it last published a page warns,
//! and so does each further refusal that finds it parked past one more
//! service deadline; other repeat refusals log at debug. The first page it
//! publishes after parking logs how long it was parked and how often its lane
//! refused it.
//!
//! Graceful close finishes runs triggered before close while the lanes still
//! take jobs. A generation with nothing pending takes no lane job.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_core::deadline::ServiceDeadline;
use brain_core::retry_backoff::RetryBackoff;
use brain_metadata::PendingLexicalChange;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use tracing::Instrument;

use super::registry::{ContinuationRefusal, ResidentIdentity, Slot, SlotKey};
use super::{
    LaneJob, LexicalPage, OpError, PublicationFailure, SpaceOperations, TrackedStatements,
};

/// Pending changes one page reads: as many facts as one
/// statement publication writes. The publication's bounds may end the page
/// before the last change read; the next page starts after the last change
/// published.
pub const PUBLICATION_PAGE: usize =
    brain_metadata::MAX_DERIVATIONS_PER_RECORD * brain_metadata::MAX_DERIVED_STATEMENTS;

/// Parked publications one wake of the retry task starts once their retry
/// time has passed; the rest start on the next wake, which follows at once.
const RETRIES_PER_TICK: usize = 16;

/// Resident generations awaiting their publication run, the generations whose
/// publication waits to run again, and the generations whose publication run
/// is running. Each holds at most one entry per resident generation. Counts
/// the changes abandoned after their last attempt.
pub struct LexicalPublisher {
    state: Mutex<State>,
    abandoned: AtomicU64,
    /// Disconnects once the close has begun and every run has ended.
    settled: flume::Receiver<()>,
}

struct State {
    pending: HashMap<SpaceIdentity, Admission>,
    parked: ParkedPublications,
    /// One run per generation. A trigger while it runs
    /// is kept here, the latest one only, and runs once it ends.
    running: HashMap<SpaceIdentity, Option<Admission>>,
    /// Held by every running publication run; dropped when the close begins.
    run_guard: Option<flume::Sender<()>>,
    wake: Option<flume::Sender<()>>,
    /// Tells the retry task that a parked publication's retry time moved
    /// earlier; dropped when the close begins, which ends the task.
    rearm: Option<flume::Sender<()>>,
    /// How long a publication that failed an attempt waits before it runs
    /// again with no other trigger.
    retry_backoff: RetryBackoff,
    stopped: bool,
    #[cfg(test)]
    finished: usize,
    #[cfg(test)]
    steps: usize,
}

/// Generations whose publication stopped with changes still pending and waits
/// to run again. Every entry runs again once its retry time has passed, or
/// earlier on the statement indexer's next announcement. One entry per
/// generation, at most one per resident generation, holding the earliest
/// retry time it was given.
///
/// Also tracks each generation its lane refused until it publishes a page,
/// across the retries that take its entry: when it was first refused, how
/// often, and how many stall bounds it has been reported past. A new trigger
/// of the generation keeps that record; it ends when a page publishes or the
/// generation leaves residency.
pub struct ParkedPublications {
    entries: HashMap<SpaceIdentity, Parked>,
    stalls: HashMap<SpaceIdentity, LaneStall>,
    /// Each generation's runs in a row that ended unsettled, since it last
    /// published a page or read nothing pending.
    unsettled: HashMap<SpaceIdentity, u32>,
    /// Each whole multiple of this a refused generation stays unpublished is
    /// reported once.
    stall_bound: ServiceDeadline,
}

#[derive(Clone, Copy)]
struct Parked {
    key: SlotKey,
    retry_at: Instant,
}

/// A generation its lane refused that has published no page since.
struct LaneStall {
    since: Instant,
    refusals: u64,
    bounds_reported: u64,
}

/// How one lane refusal of a generation's publication is reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneRefusalReport {
    /// The generation's first refusal since it last published a page.
    Parked,
    /// A further refusal, within a stall bound already reported.
    Refused { parked: Duration, refusals: u64 },
    /// A further refusal finding the generation parked past one more stall
    /// bound than was reported.
    PastBound { parked: Duration, refusals: u64 },
}

impl LaneRefusalReport {
    /// A first refusal and a stall bound crossed are faults an operator must
    /// see; a repeat refusal within a reported bound is a step.
    pub fn level(self) -> tracing::Level {
        match self {
            Self::Parked | Self::PastBound { .. } => tracing::Level::WARN,
            Self::Refused { .. } => tracing::Level::DEBUG,
        }
    }
}

/// A generation that had parked on lane refusals published a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resumed {
    parked: Duration,
    refusals: u64,
}

impl Resumed {
    /// From the generation's first refusal to the page's publication.
    pub fn parked(self) -> Duration {
        self.parked
    }

    /// Lane refusals while it was parked.
    pub fn refusals(self) -> u64 {
        self.refusals
    }
}

impl ParkedPublications {
    pub fn new(capacity: usize, stall_bound: ServiceDeadline) -> Self {
        Self {
            entries: HashMap::with_capacity(capacity),
            stalls: HashMap::with_capacity(capacity),
            unsettled: HashMap::with_capacity(capacity),
            stall_bound,
        }
    }

    /// Park `space`'s publication until `at`, or the indexer's next
    /// announcement if that comes first. Answers whether `at` is now the
    /// entry's retry time, which is the earlier of `at` and the one it held.
    pub fn retry_at(&mut self, space: SpaceIdentity, key: SlotKey, at: Instant) -> bool {
        let parked = self
            .entries
            .entry(space)
            .or_insert(Parked { key, retry_at: at });
        parked.key = key;
        if parked.retry_at < at {
            return false;
        }
        parked.retry_at = at;
        true
    }

    /// Park `space`'s publication until `at` unless it is parked already, on
    /// whatever retry time it holds. Answers whether it was parked now.
    pub fn park_unless_parked(&mut self, space: SpaceIdentity, key: SlotKey, at: Instant) -> bool {
        match self.entries.entry(space) {
            std::collections::hash_map::Entry::Occupied(_) => false,
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(Parked { key, retry_at: at });
                true
            }
        }
    }

    /// Unpark `space`'s publication: a new trigger runs it. Its lane-refusal
    /// record stays until a page publishes.
    pub fn remove(&mut self, space: SpaceIdentity) {
        self.entries.remove(&space);
    }

    /// `space`'s generation left residency: its entry and its lane-refusal
    /// record end.
    pub fn forget(&mut self, space: SpaceIdentity) {
        self.entries.remove(&space);
        self.stalls.remove(&space);
        self.unsettled.remove(&space);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.stalls.clear();
        self.unsettled.clear();
    }

    /// A run of `space`'s publication ended unsettled: answers its runs in a
    /// row that did, this one included.
    pub fn ended_unsettled(&mut self, space: SpaceIdentity) -> u32 {
        let runs = self.unsettled.entry(space).or_insert(0);
        *runs = runs.saturating_add(1);
        *runs
    }

    /// A run of `space`'s publication read that nothing is pending.
    pub fn drained(&mut self, space: SpaceIdentity) {
        self.unsettled.remove(&space);
    }

    /// Record a lane refusal of `space`'s publication at `now` and answer how
    /// it is reported.
    pub fn refused(&mut self, space: SpaceIdentity, now: Instant) -> LaneRefusalReport {
        let Some(stall) = self.stalls.get_mut(&space) else {
            self.stalls.insert(
                space,
                LaneStall {
                    since: now,
                    refusals: 1,
                    bounds_reported: 0,
                },
            );
            return LaneRefusalReport::Parked;
        };
        stall.refusals = stall.refusals.saturating_add(1);
        let parked = now.saturating_duration_since(stall.since);
        let bounds = u64::try_from(parked.as_nanos() / self.stall_bound.duration().as_nanos())
            .unwrap_or(u64::MAX);
        if bounds > stall.bounds_reported {
            stall.bounds_reported = bounds;
            LaneRefusalReport::PastBound {
                parked,
                refusals: stall.refusals,
            }
        } else {
            LaneRefusalReport::Refused {
                parked,
                refusals: stall.refusals,
            }
        }
    }

    /// `space`'s publication published a page at `now`: answers how long it
    /// had been parked on lane refusals, `None` when it had not.
    pub fn published(&mut self, space: SpaceIdentity, now: Instant) -> Option<Resumed> {
        self.unsettled.remove(&space);
        self.stalls.remove(&space).map(|stall| Resumed {
            parked: now.saturating_duration_since(stall.since),
            refusals: stall.refusals,
        })
    }

    /// Parked generations.
    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    /// Generations parked on lane refusals that have published no page since.
    #[cfg(test)]
    pub fn stalled(&self) -> usize {
        self.stalls.len()
    }

    /// The earliest retry time of any entry; `None` when none is parked.
    pub fn next_retry(&self) -> Option<Instant> {
        self.entries.values().map(|parked| parked.retry_at).min()
    }

    /// Take at most `limit` of the entries whose retry time is at or before
    /// `now`, earliest first; the rest stay due.
    pub fn take_due(&mut self, now: Instant, limit: usize) -> Vec<(SpaceIdentity, SlotKey)> {
        let mut due: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, parked)| parked.retry_at <= now)
            .map(|(space, parked)| (parked.retry_at, *space, parked.key))
            .collect();
        due.sort_unstable_by_key(|(at, ..)| *at);
        due.truncate(limit);
        for (_, space, _) in &due {
            self.entries.remove(space);
        }
        due.into_iter()
            .map(|(_, space, key)| (space, key))
            .collect()
    }

    /// Take every entry: the indexer announced.
    pub fn take_all(&mut self) -> Vec<(SpaceIdentity, SlotKey)> {
        self.entries
            .drain()
            .map(|(space, parked)| (space, parked.key))
            .collect()
    }
}

struct Admission {
    key: SlotKey,
    identity: ResidentIdentity<LaneJob>,
    span: tracing::Span,
}

/// A started publication run. It holds the close open until it ends.
struct PublicationRun {
    admission: Admission,
    _running: flume::Sender<()>,
}

impl State {
    /// Start a publication run of `admission`'s generation unless one is running;
    /// a running one takes `admission` up once it ends. Nothing starts once
    /// the close has begun.
    fn begin(&mut self, admission: Admission) -> Option<PublicationRun> {
        let running = self.run_guard.clone()?;
        let space = admission.identity.space();
        match self.running.get_mut(&space) {
            Some(next) => {
                *next = Some(admission);
                None
            }
            None => {
                self.running.insert(space, None);
                Some(PublicationRun {
                    admission,
                    _running: running,
                })
            }
        }
    }

    /// Park `space`'s publication until `at`, or earlier on the indexer's next
    /// announcement, and wake the retry task when `at` became its retry time.
    fn retry_at(&mut self, space: SpaceIdentity, key: SlotKey, at: Instant) {
        if self.parked.retry_at(space, key, at) {
            self.rearm();
        }
    }

    /// Wake the retry task: a parked publication's retry time moved earlier.
    fn rearm(&self) {
        if let Some(rearm) = &self.rearm {
            match rearm.try_send(()) {
                Ok(()) | Err(flume::TrySendError::Full(())) => {}
                Err(flume::TrySendError::Disconnected(())) => {
                    tracing::debug!("lexical publisher retry task stopped");
                }
            }
        }
    }

    /// Start every queued publication run.
    fn start_pending(&mut self) -> Vec<PublicationRun> {
        let pending: Vec<_> = self
            .pending
            .drain()
            .map(|(_, admission)| admission)
            .collect();
        pending
            .into_iter()
            .filter_map(|admission| self.begin(admission))
            .collect()
    }
}

impl LexicalPublisher {
    /// A publisher for at most `max_resident` generations. A generation its
    /// lane keeps refusing is reported again for each service deadline it
    /// stays unpublished: no request waits that long for it.
    pub fn new(max_resident: NonZeroUsize) -> Self {
        let (run_guard, settled) = flume::bounded(0);
        Self {
            state: Mutex::new(State {
                pending: HashMap::with_capacity(max_resident.get()),
                parked: ParkedPublications::new(
                    max_resident.get(),
                    brain_core::deadline::service(),
                ),
                running: HashMap::with_capacity(max_resident.get()),
                run_guard: Some(run_guard),
                wake: None,
                rearm: None,
                retry_backoff: RetryBackoff::default(),
                stopped: false,
                #[cfg(test)]
                finished: 0,
                #[cfg(test)]
                steps: 0,
            }),
            abandoned: AtomicU64::new(0),
            settled,
        }
    }

    /// Start publishing for `owner`'s admitted generations, including those
    /// admitted before the first bind.
    pub fn bind(&self, owner: &Arc<SpaceOperations>) {
        let mut state = self.state.lock();
        if state.wake.is_some() || state.stopped {
            return;
        }
        let (notify, wake) = flume::bounded(1);
        if !state.pending.is_empty() && notify.try_send(()).is_err() {
            tracing::debug!("lexical publisher wake already pending");
        }
        state.wake = Some(notify);
        let (rearm, rearmed) = flume::bounded(1);
        if state.parked.next_retry().is_some() && rearm.try_send(()).is_err() {
            tracing::debug!("lexical publisher retry already pending");
        }
        state.rearm = Some(rearm);
        drop(state);
        let ready = owner.lexical.statement_ready().map(|ready| ready.watch());
        let owner = Arc::downgrade(owner);
        glommio::spawn_local(retry_parked(owner.clone(), ready, rearmed).in_current_span())
            .detach();
        glommio::spawn_local(dispatch(owner, wake).in_current_span()).detach();
    }

    /// Close: start every queued publication run, and return once every running
    /// publication run of `owner`'s generations has ended, while their lanes still
    /// take jobs. Triggers after the close began are dropped.
    pub async fn close(&self, owner: &Arc<SpaceOperations>) {
        let started = {
            let mut state = self.state.lock();
            if state.stopped {
                return;
            }
            state.stopped = true;
            state.wake = None;
            state.rearm = None;
            state.parked.clear();
            let started = state.start_pending();
            state.run_guard = None;
            started
        };
        spawn_runs(Arc::downgrade(owner), started);
        // Nothing is sent: the last running publication run ending disconnects it.
        match self.settled.recv_async().await {
            Ok(()) | Err(flume::RecvError::Disconnected) => {}
        }
    }

    pub fn admitted(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        self.queue(key, identity);
    }

    /// A write applied to the resident generation left pending lexical
    /// changes of its own.
    pub fn changed(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        self.queue(key, identity);
    }

    fn queue(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        let mut state = self.state.lock();
        if state.stopped {
            return;
        }
        let space = identity.space();
        state.parked.remove(space);
        state.pending.insert(
            space,
            Admission {
                key,
                identity,
                span: tracing::Span::current(),
            },
        );
        if let Some(notify) = &state.wake {
            match notify.try_send(()) {
                Ok(()) | Err(flume::TrySendError::Full(())) => {}
                Err(flume::TrySendError::Disconnected(())) => {
                    tracing::debug!("lexical publisher dispatcher stopped");
                }
            }
        }
    }

    pub fn withdrawn(&self, space: SpaceIdentity) {
        let mut state = self.state.lock();
        state.pending.remove(&space);
        state.parked.forget(space);
        if let Some(next) = state.running.get_mut(&space) {
            *next = None;
        }
    }

    /// A publication run of `space`, the space `key` names, ended without
    /// reading that its generation holds no pending change. Unless it is
    /// parked already, on a lane's retry hint or a failed attempt's backoff,
    /// it runs again once the retry backoff for its runs in a row that ended
    /// so has passed, or earlier on the statement indexer's next announcement
    /// or the space's next admission. Dropped once the close has begun.
    pub fn unsettled(&self, space: SpaceIdentity, key: SlotKey) {
        let mut state = self.state.lock();
        if state.stopped {
            return;
        }
        let runs = state.parked.ended_unsettled(space);
        let delay = Duration::from_nanos(state.retry_backoff.delay_nanos(runs));
        if state
            .parked
            .park_unless_parked(space, key, Instant::now() + delay)
        {
            state.rearm();
        }
    }

    /// A publication run of `space` read that nothing is pending.
    fn drained(&self, space: SpaceIdentity) {
        self.state.lock().parked.drained(space);
    }

    /// The lane of `space`, the space `key` names, refused a step of its
    /// publication and its changes stay pending: the publication runs again
    /// once `retry_after` has passed, or earlier on the indexer's next
    /// announcement or the space's next admission. Answers how the refusal
    /// is reported; dropped, answering `None`, once the close has begun.
    pub fn lane_refused(
        &self,
        space: SpaceIdentity,
        key: SlotKey,
        retry_after: Duration,
    ) -> Option<LaneRefusalReport> {
        let mut state = self.state.lock();
        if state.stopped {
            return None;
        }
        let now = Instant::now();
        let report = state.parked.refused(space, now);
        state.retry_at(space, key, now + retry_after);
        Some(report)
    }

    /// A publication of `space`, the space `key` names, failed and left
    /// changes queued for another attempt, the most of them having failed
    /// `attempts` attempts, none when the failure could not be recorded: the
    /// publication runs again once the retry backoff for `attempts` has
    /// passed, or earlier on the indexer's next announcement or the space's
    /// next admission. Dropped once the close has begun.
    pub fn attempt_failed(&self, space: SpaceIdentity, key: SlotKey, attempts: u32) {
        let mut state = self.state.lock();
        if state.stopped {
            return;
        }
        let delay = Duration::from_nanos(state.retry_backoff.delay_nanos(attempts));
        state.retry_at(space, key, Instant::now() + delay);
    }

    /// Pace the retries of failed publications by `backoff`.
    #[cfg(test)]
    pub fn set_retry_backoff(&self, backoff: RetryBackoff) {
        self.state.lock().retry_backoff = backoff;
    }

    /// A page of `space`'s publication published: answers how long it had
    /// been parked on lane refusals, `None` when it had not.
    pub fn page_published(&self, space: SpaceIdentity) -> Option<Resumed> {
        self.state.lock().parked.published(space, Instant::now())
    }

    /// Generations whose publication waits to run again.
    #[cfg(test)]
    pub fn parked(&self) -> usize {
        self.state.lock().parked.count()
    }

    /// Generations parked on lane refusals that have published no page since.
    #[cfg(test)]
    pub fn stalled(&self) -> usize {
        self.state.lock().parked.stalled()
    }

    /// Recoveries that ran to their end, for tests that wait on one.
    #[cfg(test)]
    pub fn finished(&self) -> usize {
        self.state.lock().finished
    }

    /// Publication steps its lanes ran.
    #[cfg(test)]
    pub fn steps(&self) -> usize {
        self.state.lock().steps
    }

    /// `changes` failed their last attempt with no write waiting on them.
    pub fn abandoned(&self, changes: u64) {
        self.abandoned.fetch_add(changes, Ordering::Relaxed);
    }

    /// Changes abandoned after their last attempt since the process started.
    pub fn abandoned_total(&self) -> u64 {
        self.abandoned.load(Ordering::Relaxed)
    }

    fn begin(&self, admission: Admission) -> Option<PublicationRun> {
        self.state.lock().begin(admission)
    }

    /// End the publication run of `space`: the trigger that arrived while it
    /// ran, which runs next, or `None` when the run is over.
    fn end(&self, space: SpaceIdentity) -> Option<Admission> {
        let mut state = self.state.lock();
        let next = state.running.get_mut(&space).and_then(Option::take);
        if next.is_none() {
            state.running.remove(&space);
        }
        next
    }

    fn next_retry(&self) -> Option<Instant> {
        self.state.lock().parked.next_retry()
    }

    fn take_parked(&self, wake: RetryWake) -> Vec<(SpaceIdentity, SlotKey)> {
        let mut state = self.state.lock();
        match wake {
            RetryWake::Announced => state.parked.take_all(),
            RetryWake::Due => state.parked.take_due(Instant::now(), RETRIES_PER_TICK),
        }
    }

    fn start_pending(&self) -> Vec<PublicationRun> {
        self.state.lock().start_pending()
    }
}

fn spawn_runs(owner: Weak<SpaceOperations>, started: Vec<PublicationRun>) {
    for run in started {
        let span = run.admission.span.clone();
        glommio::spawn_local(publish(owner.clone(), run).instrument(span)).detach();
    }
}

async fn dispatch(owner: Weak<SpaceOperations>, wake: flume::Receiver<()>) {
    while wake.recv_async().await.is_ok() {
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let started = operations.lexical_publisher.start_pending();
        drop(operations);
        spawn_runs(owner.clone(), started);
    }
}

/// Which parked publications a retry takes up.
#[derive(Clone, Copy)]
enum RetryWake {
    /// The statement indexer announced: every parked publication.
    Announced,
    /// A retry time passed: the parked publications whose time has come.
    Due,
}

/// What ended one wait of the retry task.
enum RetryWait {
    Wake(RetryWake),
    /// A parked publication's retry time moved earlier.
    Rearmed,
    /// The indexer's announcements ended; retry times still apply.
    IndexerGone,
    /// The close began.
    Closed,
}

/// Publish again the parked publications of resident generations: all of
/// them on each announcement of the statement indexer, and each one refused
/// by its lane once its retry time has passed. The task sleeps until the
/// earliest retry time, an announcement or a rearm; it holds no lock across a
/// wait and ends when the close begins or the owner is gone.
async fn retry_parked(
    owner: Weak<SpaceOperations>,
    mut ready: Option<tokio::sync::watch::Receiver<u64>>,
    rearmed: flume::Receiver<()>,
) {
    loop {
        let next_retry = match owner.upgrade() {
            Some(operations) => operations.lexical_publisher.next_retry(),
            None => return,
        };
        let wake = match next_wait(&mut ready, &rearmed, next_retry).await {
            RetryWait::Wake(wake) => wake,
            RetryWait::Rearmed => continue,
            RetryWait::IndexerGone => {
                ready = None;
                continue;
            }
            RetryWait::Closed => return,
        };
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let parked = operations.lexical_publisher.take_parked(wake);
        let mut retries = Vec::with_capacity(parked.len());
        for (space, key) in parked {
            let identity = operations
                .registry
                .slot(key)
                .and_then(|slot| super::SpaceRegistry::resident_identity(&slot))
                .filter(|identity| identity.space() == space);
            match identity {
                Some(identity) => retries.extend(operations.lexical_publisher.begin(Admission {
                    key,
                    identity,
                    span: tracing::Span::current(),
                })),
                None => tracing::debug!(
                    space_id = %space.space().0,
                    "parked lexical publication left residency; its next admission retries it",
                ),
            }
        }
        drop(operations);
        for retry in retries {
            glommio::spawn_local(publish(owner.clone(), retry).in_current_span()).detach();
        }
    }
}

/// Wait for the close, an announcement, a rearm or `next_retry`, whichever
/// comes first; the close wins a tie.
async fn next_wait(
    ready: &mut Option<tokio::sync::watch::Receiver<u64>>,
    rearmed: &flume::Receiver<()>,
    next_retry: Option<Instant>,
) -> RetryWait {
    let rearm = async {
        match rearmed.recv_async().await {
            Ok(()) => RetryWait::Rearmed,
            Err(flume::RecvError::Disconnected) => RetryWait::Closed,
        }
    };
    let announced = async {
        match ready.as_mut() {
            Some(ready) => match ready.changed().await {
                Ok(()) => RetryWait::Wake(RetryWake::Announced),
                Err(_) => RetryWait::IndexerGone,
            },
            None => std::future::pending().await,
        }
    };
    let due = async {
        match next_retry {
            Some(at) => {
                glommio::timer::sleep(at.saturating_duration_since(Instant::now())).await;
                RetryWait::Wake(RetryWake::Due)
            }
            None => std::future::pending().await,
        }
    };
    futures_lite::future::or(rearm, futures_lite::future::or(announced, due)).await
}

/// Publish a resident generation's pending changes, one page at a time,
/// until none remain or the generation is no longer resident; then once more
/// for each trigger that arrived meanwhile, the latest only.
async fn publish(owner: Weak<SpaceOperations>, run: PublicationRun) {
    let PublicationRun {
        mut admission,
        _running,
    } = run;
    let space = admission.identity.space();
    loop {
        let ended = publish_open(&owner, &admission).await;
        let Some(operations) = owner.upgrade() else {
            return;
        };
        match ended {
            RunEnd::Unsettled => operations.lexical_publisher.unsettled(space, admission.key),
            RunEnd::Drained => operations.lexical_publisher.drained(space),
        }
        match operations.lexical_publisher.end(space) {
            Some(next) => admission = next,
            None => break,
        }
    }
    #[cfg(test)]
    if let Some(operations) = owner.upgrade() {
        operations.lexical_publisher.state.lock().finished += 1;
    }
}

/// How one publication run of a generation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunEnd {
    /// It read that the generation holds no pending change, or the owner is
    /// gone.
    Drained,
    /// It ended with changes possibly pending: a lane step was refused,
    /// expired or dropped, a publication failed, or the generation was not
    /// resident or readable. The generation must be parked on a retry time.
    Unsettled,
}

async fn publish_open(owner: &Weak<SpaceOperations>, admission: &Admission) -> RunEnd {
    if let Some(ended) = holds_open(owner, admission).await {
        return ended;
    }
    let mut after = None;
    loop {
        let dispatched = on_lane(owner, admission, |reply| LexicalWork::Dispatch {
            after,
            reply,
        })
        .await;
        let (page, tracked) = match dispatched {
            Some(Ok(Some(dispatched))) => dispatched,
            Some(Ok(None)) => return RunEnd::Drained,
            None => return RunEnd::Unsettled,
            Some(Err(failure)) => return stopped(admission, &failure),
        };
        let next = page.next;
        let searchable = tracked.searchable().await;
        let settled = on_lane(owner, admission, |reply| LexicalWork::Settle {
            page,
            searchable,
            reply,
        })
        .await;
        match settled {
            Some(Ok(())) => resumed(owner, admission),
            None => return RunEnd::Unsettled,
            Some(Err(failure)) => return stopped(admission, &failure),
        }
        match next {
            Some(last) => after = Some(last),
            None => return RunEnd::Drained,
        }
    }
}

/// Run one step of `admission`'s publication as a job on its lane and answer
/// its result; `None` when the lane refused the job or dropped it.
async fn on_lane<T>(
    owner: &Weak<SpaceOperations>,
    admission: &Admission,
    work: impl FnOnce(tokio::sync::oneshot::Sender<T>) -> LexicalWork,
) -> Option<T> {
    let operations = owner.upgrade()?;
    let (reply, answer) = tokio::sync::oneshot::channel();
    let step = LexicalStep {
        identity: admission.identity.space(),
        work: work(reply),
    };
    let admitted = operations
        .registry
        .continue_resident(
            admission.key,
            &admission.identity,
            LaneJob::Lexical(step),
            super::write_pipeline::WritePipelineStart::new(Arc::clone(&operations), admission.key),
        )
        .await;
    drop(operations);
    match admitted {
        Ok(()) => answer.await.ok(),
        Err(ContinuationRefusal::Stale) => None,
        Err(ContinuationRefusal::Backpressure(refusal)) => {
            let retry_after_ms = refusal.retry_after_ms().get();
            let report = owner.upgrade().and_then(|operations| {
                operations.lexical_publisher.lane_refused(
                    admission.identity.space(),
                    admission.key,
                    Duration::from_millis(u64::from(retry_after_ms)),
                )
            });
            if let Some(report) = report {
                report_lane_refusal(
                    owner,
                    admission,
                    report,
                    retry_after_ms,
                    refusal.cause().as_str(),
                )
                .await;
            }
            None
        }
    }
}

/// Log one lane refusal of `admission`'s publication at the level `report`
/// carries. A warning names the generation's pending changes.
async fn report_lane_refusal(
    owner: &Weak<SpaceOperations>,
    admission: &Admission,
    report: LaneRefusalReport,
    retry_after_ms: u32,
    cause: &'static str,
) {
    let space = admission.identity.space();
    let space_id = space.space().0;
    let generation = space.generation();
    let pending_changes = if report.level() == tracing::Level::WARN {
        pending_change_count(owner, admission).await
    } else {
        None
    };
    match report {
        LaneRefusalReport::Parked => {
            tracing::warn!(
                space_id = %space_id,
                %generation,
                retry_after_ms,
                pending_changes,
                cause,
                "lexical publication parked: the space's lane refused it; its \
                 committed statements stay out of the statement index until it \
                 publishes",
            );
        }
        LaneRefusalReport::PastBound { parked, refusals } => {
            tracing::warn!(
                space_id = %space_id,
                %generation,
                retry_after_ms,
                parked_ms = duration_ms(parked),
                refusals,
                pending_changes,
                cause,
                "lexical publication still parked past the service deadline: the \
                 space's lane keeps refusing it",
            );
        }
        LaneRefusalReport::Refused { parked, refusals } => tracing::debug!(
            space_id = %space_id,
            %generation,
            retry_after_ms,
            parked_ms = duration_ms(parked),
            refusals,
            cause,
            "lexical publication refused again by its lane; it runs again after \
             the retry hint, or earlier on the indexer's next announcement or the \
             space's next admission",
        ),
    }
}

/// A page of `admission`'s publication published; a generation that had
/// parked on lane refusals reports how long.
fn resumed(owner: &Weak<SpaceOperations>, admission: &Admission) {
    let space = admission.identity.space();
    let Some(resumed) = owner
        .upgrade()
        .and_then(|operations| operations.lexical_publisher.page_published(space))
    else {
        return;
    };
    tracing::info!(
        space_id = %space.space().0,
        generation = %space.generation(),
        parked_ms = duration_ms(resumed.parked()),
        refusals = resumed.refusals(),
        "lexical publication resumed after its lane refused it",
    );
}

fn duration_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// The generation's pending lexical changes, counted from table metadata on
/// the blocking pool; `None` when it is no longer resident or its records
/// cannot be read.
async fn pending_change_count(owner: &Weak<SpaceOperations>, admission: &Admission) -> Option<u64> {
    let space = admission.identity.space();
    let published = owner
        .upgrade()?
        .registry
        .resident(admission.key)
        .filter(|published| published.identity() == space)?;
    let read = match published.read() {
        Ok(read) => read,
        Err(error) => {
            tracing::debug!(space_id = %space.space().0, %error, "pending lexical changes not counted");
            return None;
        }
    };
    let span = tracing::Span::current();
    let counted = brain_blocking::spawn(move || {
        span.in_scope(|| {
            read.records().with_scoped_snapshot(
                |error| error.to_string(),
                |txn, _| {
                    brain_metadata::pending_lexical_change_count(txn)
                        .map_err(|error| error.to_string())
                },
            )
        })
    })
    .await;
    match counted {
        Ok(count) => Some(count),
        Err(error) => {
            tracing::debug!(space_id = %space.space().0, %error, "pending lexical changes not counted");
            None
        }
    }
}

/// The publication run of `admission`'s generation stopped on `failure`, its
/// retry time already set unless the failure left no change to retry; a
/// later page may still be pending, so the run is unsettled.
fn stopped(admission: &Admission, failure: &PublicationFailure) -> RunEnd {
    tracing::debug!(
        space_id = %admission.identity.space().space().0,
        %failure,
        "lexical publication stopped; its retry time, the indexer's next \
         announcement or the space's next admission resumes it",
    );
    RunEnd::Unsettled
}

/// `None` when the resident generation holds a pending change, read off its
/// lane; else how the run ends. A generation with none takes no lane job and
/// changes no lane counter. A generation not resident now, or whose records
/// cannot be read now, ends the run unsettled, so it is checked again.
async fn holds_open(owner: &Weak<SpaceOperations>, admission: &Admission) -> Option<RunEnd> {
    let Some(operations) = owner.upgrade() else {
        return Some(RunEnd::Drained);
    };
    let space = admission.identity.space();
    let Some(published) = operations
        .registry
        .resident(admission.key)
        .filter(|published| published.identity() == space)
    else {
        return Some(RunEnd::Unsettled);
    };
    match operations
        .pending_lexical_changes(published, None, Lsn(u64::MAX), 1)
        .await
    {
        Ok(open) if open.is_empty() => Some(RunEnd::Drained),
        Ok(_) => None,
        Err(error) => {
            tracing::debug!(
                space_id = %space.space().0,
                %error,
                "pending lexical changes could not be read; its retry time or the \
                 indexer's next announcement checks them again",
            );
            Some(RunEnd::Unsettled)
        }
    }
}

/// One step of a resident generation's publication on its lane.
pub struct LexicalStep {
    identity: SpaceIdentity,
    work: LexicalWork,
}

/// A page's publication holds the lane only to be dispatched and to be
/// settled: the space's writes are served while the statement indexer makes
/// it searchable.
enum LexicalWork {
    /// Dispatch the page of pending changes after `after`. Answers the page
    /// and its publication, `None` when nothing is pending.
    Dispatch {
        after: Option<PendingLexicalChange>,
        reply: tokio::sync::oneshot::Sender<DispatchAnswer>,
    },
    /// Close the dispatched page's changes with what its publication
    /// answered.
    Settle {
        page: LexicalPage,
        searchable: Result<(), PublicationFailure>,
        reply: tokio::sync::oneshot::Sender<Result<(), PublicationFailure>>,
    },
}

type DispatchAnswer = Result<Option<(LexicalPage, TrackedStatements)>, PublicationFailure>;

impl LexicalStep {
    pub async fn run(self, owner: Arc<SpaceOperations>, key: SlotKey, slot: Arc<Slot<LaneJob>>) {
        #[cfg(test)]
        {
            owner.lexical_publisher.state.lock().steps += 1;
        }
        let published = slot
            .published()
            .filter(|published| published.identity() == self.identity);
        let delivered = match (self.work, published) {
            (LexicalWork::Dispatch { after, reply }, Some(published)) => reply
                .send(
                    owner
                        .dispatch_pending_lexical(key, published, after, Lsn(u64::MAX))
                        .await,
                )
                .is_ok(),
            (LexicalWork::Dispatch { reply, .. }, None) => reply.send(Ok(None)).is_ok(),
            (
                LexicalWork::Settle {
                    page,
                    searchable,
                    reply,
                },
                Some(published),
            ) => reply
                .send(
                    owner
                        .settle_lexical_page(key, published, page, searchable)
                        .await,
                )
                .is_ok(),
            // The generation left residency: its changes stay pending for
            // its next admission.
            (LexicalWork::Settle { reply, .. }, None) => reply.send(Ok(())).is_ok(),
        };
        if !delivered {
            tracing::debug!("lexical publisher receiver closed");
        }
    }

    pub fn refuse(self, refusal: OpError) {
        tracing::debug!(error = %refusal, "lexical publisher refused by lane");
    }
}
