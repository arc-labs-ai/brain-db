//! Write flow control by processing lag.
//!
//! A space's lag is the number of its acknowledged memories still queued for
//! derived work: embedding, extraction and statement publication. The queues live on disk, so the
//! budget a space may lag by comes from the disk that holds them: the free
//! bytes of the shard's data volume divided by [`BYTES_PER_QUEUED_WRITE`],
//! held within [`MIN_LAG_BUDGET`]..=[`MAX_LAG_BUDGET`]. Memory is bounded
//! separately, by the shard's write byte budget.
//!
//! Extraction is also held to the space's own pace: once the space's
//! extraction queue has been seen draining, it may hold no more than
//! [`EXTRACTION_LAG_HORIZON`] of work at the measured rate, and never less
//! than one resident window of the shard's extraction. A space never seen
//! draining has no extraction pace limit. Statement publication has its
//! own budget of one page of pending lexical changes.
//!
//! An ENCODE whose space lags within budget is admitted at once. Above it,
//! the writer waits — flow control, not an error — until the space's lag
//! falls within budget or the write's deadline passes; only then is it
//! refused [`BackpressureCause::ProcessingLag`], with a retry estimate taken
//! from how fast the space has been draining. Lag below budget is never
//! reported as an error.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_ops::{BackpressureCause, OpError};
use parking_lot::Mutex;

use super::lexical_publisher;
use super::registry::{ResidencySignal, SlotKey};
use super::SpaceOperations;

/// Disk a queued write is allowed to cost before its space stops admitting:
/// its WAL record, queue rows and the derived rows its processing writes.
pub const BYTES_PER_QUEUED_WRITE: u64 = 64 * 1024;
/// The smallest lag budget a space gets, whatever the disk reports.
pub const MIN_LAG_BUDGET: u64 = 1_024;
/// The largest lag budget a space gets.
pub const MAX_LAG_BUDGET: u64 = 1_000_000;
/// How long the disk-derived budget is reused before it is measured again.
const BUDGET_REFRESH: Duration = Duration::from_secs(30);
/// How long a write waits for its space to drain when it names no deadline.
pub const DEFAULT_WRITE_FLOW_WAIT: Duration = Duration::from_secs(30);
/// The most spaces whose lag the shard tracks; beyond it a space is admitted
/// as if it did not lag.
const MAX_TRACKED_SPACES: usize = 65_536;
/// The shortest and longest retry hint a lag refusal gives.
const RETRY_AFTER_FLOOR_MS: u64 = 100;
const RETRY_AFTER_CEILING_MS: u64 = 60_000;
/// Each drain sample moves the drain-rate average by 1/4 of its distance.
const RATE_WEIGHT: f64 = 0.25;
/// The extraction work a space may hold queued, in time at its measured
/// drain rate: two composition request bounds (each two provider read-idle
/// bounds), so one straggling provider request never refuses writes, and a
/// write admitted now starts its extraction within about ten minutes.
pub const EXTRACTION_LAG_HORIZON: Duration = brain_llm::PROVIDER_READ_IDLE.saturating_mul(4);

/// The changes one statement publication takes: past it the publisher is a
/// whole publication behind the space's writes, and writes wait for it.
const LEXICAL_BACKLOG_BUDGET: u64 = lexical_publisher::PUBLICATION_PAGE as u64;

/// A space's derived work still queued after a commit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessingBacklog {
    /// Memories queued for extraction.
    pub extraction: u64,
    /// Memories queued for their embedding.
    pub embedding: u64,
    /// Statement changes awaiting publication.
    pub lexical: u64,
}

impl ProcessingBacklog {
    /// The space's processing lag: all queued work.
    pub fn lag(self) -> u64 {
        self.extraction
            .saturating_add(self.embedding)
            .saturating_add(self.lexical)
    }
}

/// One space's lag: its queued work and how fast its extraction drains.
#[derive(Clone, Copy, Debug)]
struct SpaceLag {
    backlog: ProcessingBacklog,
    /// When the extraction queue last fell, or first held work.
    measured_at: Instant,
    /// Extraction queue entries drained per second; zero before the first
    /// drain.
    drain_per_sec: f64,
}

impl SpaceLag {
    /// The extraction entries this space may hold queued: its drain over
    /// [`EXTRACTION_LAG_HORIZON`], at least `window`; unbounded before any
    /// drain was measured.
    fn extraction_budget(&self, window: u64) -> u64 {
        if self.drain_per_sec <= 0.0 {
            return u64::MAX;
        }
        let paced = self.drain_per_sec * EXTRACTION_LAG_HORIZON.as_secs_f64();
        (paced as u64).max(window)
    }
}

/// A shard's processing lag per space, its disk-derived budget, and the
/// signal that wakes writers waiting for a space to drain.
pub struct ProcessingFlow {
    data_dir: Option<PathBuf>,
    budget: AtomicU64,
    /// Extraction entries every space may hold whatever its pace: the
    /// memories the shard's extraction holds resident at once.
    window: u64,
    budget_measured: Mutex<Option<Instant>>,
    spaces: Mutex<HashMap<SlotKey, SpaceLag>>,
    drained: ResidencySignal,
    wait: Duration,
}

impl ProcessingFlow {
    /// A flow whose budget comes from the volume holding `data_dir`, measured
    /// now, before the shard admits its first write, and again at most every
    /// [`BUDGET_REFRESH`]. A volume that cannot be measured leaves the budget
    /// at [`MIN_LAG_BUDGET`]. Writes wait at most `wait` for their space to
    /// drain. Blocking: it reads the volume's free space once.
    pub fn on_volume(data_dir: PathBuf, wait: Duration) -> Self {
        let flow = Self {
            data_dir: Some(data_dir),
            budget: AtomicU64::new(MIN_LAG_BUDGET),
            window: brain_core::bounds::active().inflight_memories.max(1) as u64,
            budget_measured: Mutex::new(Some(Instant::now())),
            spaces: Mutex::new(HashMap::new()),
            drained: ResidencySignal::default(),
            wait,
        };
        flow.measure_budget();
        flow
    }

    /// A flow whose budget is fixed at `budget` and whose spaces may always
    /// queue `window` extractions. Writes wait at most `wait` for their space
    /// to drain.
    #[cfg(test)]
    pub fn fixed(budget: u64, window: u64, wait: Duration) -> Self {
        Self {
            data_dir: None,
            budget: AtomicU64::new(budget.clamp(1, MAX_LAG_BUDGET)),
            window,
            budget_measured: Mutex::new(None),
            spaces: Mutex::new(HashMap::new()),
            drained: ResidencySignal::default(),
            wait,
        }
    }

    /// The lag budget a space currently gets.
    pub fn budget(&self) -> u64 {
        self.budget.load(Ordering::Acquire)
    }

    /// `key`'s last measured lag; zero for a space never measured.
    pub fn lag(&self, key: SlotKey) -> u64 {
        self.spaces
            .lock()
            .get(&key)
            .map_or(0, |space| space.backlog.lag())
    }

    /// The lag at which `key`'s writes start waiting, based on the disk
    /// budget, the space's extraction pace and one page of lexical changes.
    pub fn budget_for(&self, key: SlotKey) -> u64 {
        let disk = self.budget();
        let Some(space) = self.spaces.lock().get(&key).copied() else {
            return disk;
        };
        let extraction = space
            .extraction_budget(self.window)
            .saturating_add(space.backlog.lexical);
        let lexical = LEXICAL_BACKLOG_BUDGET.saturating_add(space.backlog.extraction);
        extraction
            .min(lexical)
            .saturating_add(space.backlog.embedding)
            .min(disk)
    }

    /// Record `key`'s queued work after a commit. A fall wakes waiting
    /// writers; a fall of the extraction queue updates its drain rate.
    pub fn record(&self, key: SlotKey, backlog: ProcessingBacklog) {
        let now = Instant::now();
        let drained = {
            let mut spaces = self.spaces.lock();
            let tracked = spaces.len();
            let space = match spaces.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(_) if backlog.lag() == 0 => return,
                std::collections::hash_map::Entry::Vacant(_) if tracked >= MAX_TRACKED_SPACES => {
                    return
                }
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(SpaceLag {
                    backlog,
                    measured_at: now,
                    drain_per_sec: 0.0,
                }),
            };
            let previous = space.backlog;
            if backlog.extraction < previous.extraction {
                let elapsed = now.duration_since(space.measured_at).as_secs_f64();
                if elapsed > 0.0 {
                    let rate = (previous.extraction - backlog.extraction) as f64 / elapsed;
                    space.drain_per_sec = if space.drain_per_sec == 0.0 {
                        rate
                    } else {
                        space.drain_per_sec + (rate - space.drain_per_sec) * RATE_WEIGHT
                    };
                }
                space.measured_at = now;
            } else if previous.extraction == 0 {
                space.measured_at = now;
            }
            space.backlog = backlog;
            backlog.lag() < previous.lag()
                || backlog.extraction < previous.extraction
                || backlog.lexical < previous.lexical
        };
        if drained {
            self.drained.notify();
        }
    }

    /// Forget a space that left the shard.
    pub fn forget(&self, key: SlotKey) {
        self.spaces.lock().remove(&key);
        self.drained.notify();
    }

    /// The instant a write admitted now waits for its space at most.
    pub fn deadline(&self) -> Instant {
        Instant::now() + self.wait
    }

    /// The entries `key` must drain before its writes are admitted; zero
    /// when within budget.
    fn excess(&self, key: SlotKey) -> u64 {
        let disk = self.budget();
        let Some(space) = self.spaces.lock().get(&key).copied() else {
            return 0;
        };
        let over_disk = space.backlog.lag().saturating_sub(disk);
        let over_pace = space
            .backlog
            .extraction
            .saturating_sub(space.extraction_budget(self.window));
        let over_lexical = space.backlog.lexical.saturating_sub(LEXICAL_BACKLOG_BUDGET);
        over_disk.max(over_pace).max(over_lexical)
    }

    /// The longest a write waits while a test holds this shard's lag above
    /// budget.
    #[cfg(feature = "deterministic-test-hooks")]
    fn held(&self) -> Option<Duration> {
        self.data_dir
            .as_deref()
            .and_then(crate::shard::deterministic_hooks::processing_lag::held)
    }

    /// Wait until `key` lags within budget, or refuse at `deadline`.
    pub async fn admit(&self, key: SlotKey, deadline: Instant) -> Result<(), OpError> {
        loop {
            let seen = self.drained.epoch();
            let excess = self.excess(key);
            #[cfg(feature = "deterministic-test-hooks")]
            let excess = self.held().map_or(excess, |_| excess.max(1));
            if excess == 0 {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(OpError::SpaceWriteBackpressure {
                    cause: BackpressureCause::ProcessingLag,
                    retry_after_ms: self.retry_after(key, excess),
                });
            }
            if let Some(drained) = self.drained.listen(seen) {
                futures_lite::future::or(
                    async {
                        let _ = drained.recv_async().await;
                    },
                    glommio::timer::sleep(deadline - now),
                )
                .await;
            }
        }
    }

    /// The time `key` needs to drain `excess` memories at its measured rate.
    fn retry_after(&self, key: SlotKey, excess: u64) -> NonZeroU32 {
        let rate = self
            .spaces
            .lock()
            .get(&key)
            .map_or(0.0, |space| space.drain_per_sec);
        let ms = if rate > 0.0 {
            (excess as f64 / rate * 1_000.0).ceil() as u64
        } else {
            RETRY_AFTER_CEILING_MS
        };
        let ms = ms.clamp(RETRY_AFTER_FLOOR_MS, RETRY_AFTER_CEILING_MS);
        NonZeroU32::new(u32::try_from(ms).unwrap_or(u32::MAX)).unwrap_or(NonZeroU32::MIN)
    }

    /// Whether the budget is due for a new disk measurement; marks it taken.
    fn budget_due(&self) -> bool {
        if self.data_dir.is_none() {
            return false;
        }
        let mut measured = self.budget_measured.lock();
        let now = Instant::now();
        if measured.is_some_and(|at| now.duration_since(at) < BUDGET_REFRESH) {
            return false;
        }
        *measured = Some(now);
        true
    }

    /// Measure the data volume's free bytes and set the budget. Blocking.
    fn measure_budget(&self) {
        let Some(dir) = &self.data_dir else {
            return;
        };
        match free_bytes(dir) {
            Some(free) => self
                .budget
                .store(budget_for_free_bytes(free), Ordering::Release),
            None => tracing::warn!(
                path = %dir.display(),
                "data volume free space could not be measured; the lag budget is unchanged",
            ),
        }
    }
}

/// The lag budget `free` bytes of disk allow a space.
pub fn budget_for_free_bytes(free: u64) -> u64 {
    (free / BYTES_PER_QUEUED_WRITE).clamp(MIN_LAG_BUDGET, MAX_LAG_BUDGET)
}

/// The free bytes of the volume holding `dir` that an unprivileged writer may use.
fn free_bytes(dir: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is NUL-terminated and `stat` is a valid out pointer.
    let status = unsafe { libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) };
    if status != 0 {
        return None;
    }
    // SAFETY: statvfs returned 0, so it initialised `stat`.
    let stat = unsafe { stat.assume_init() };
    Some(stat.f_bavail.saturating_mul(stat.f_frsize))
}

impl SpaceOperations {
    /// Wait until the space `key` lags within budget, or refuse the write at
    /// `deadline` with the space's retry estimate.
    pub async fn await_processing_lag(
        &self,
        key: SlotKey,
        deadline: Instant,
    ) -> Result<(), OpError> {
        if self.flow.budget_due() {
            let flow = Arc::clone(&self.flow);
            brain_blocking::spawn(move || flow.measure_budget()).await;
        }
        #[cfg(feature = "deterministic-test-hooks")]
        let deadline = self
            .flow
            .held()
            .map_or(deadline, |wait| deadline.min(Instant::now() + wait));
        self.flow.admit(key, deadline).await
    }

    /// The shard's processing-lag flow control.
    pub fn processing_flow(&self) -> &Arc<ProcessingFlow> {
        &self.flow
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{NamespaceId, SpaceId};

    fn key() -> SlotKey {
        SlotKey::new(NamespaceId(7), SpaceId(uuid::Uuid::from_u128(9))).unwrap()
    }

    fn extracting(extraction: u64) -> ProcessingBacklog {
        ProcessingBacklog {
            extraction,
            ..ProcessingBacklog::default()
        }
    }

    /// A flow whose one space holds `extraction` queued extractions and has
    /// been draining them at `drain_per_sec`.
    fn paced(disk: u64, window: u64, extraction: u64, drain_per_sec: f64) -> ProcessingFlow {
        let flow = ProcessingFlow::fixed(disk, window, Duration::from_secs(5));
        flow.spaces.lock().insert(
            key(),
            SpaceLag {
                backlog: extracting(extraction),
                measured_at: Instant::now(),
                drain_per_sec,
            },
        );
        flow
    }

    fn refusal_hint(flow: &ProcessingFlow) -> Option<u64> {
        match futures_lite::future::block_on(flow.admit(key(), Instant::now())) {
            Ok(()) => None,
            Err(OpError::SpaceWriteBackpressure {
                cause: BackpressureCause::ProcessingLag,
                retry_after_ms,
            }) => Some(u64::from(retry_after_ms.get())),
            Err(other) => panic!("a lag refusal is space write backpressure, got {other:?}"),
        }
    }

    #[test]
    fn the_lag_budget_is_a_share_of_the_free_disk_within_its_bounds() {
        assert_eq!(budget_for_free_bytes(0), MIN_LAG_BUDGET);
        assert_eq!(
            budget_for_free_bytes(10_000 * BYTES_PER_QUEUED_WRITE),
            10_000
        );
        assert_eq!(budget_for_free_bytes(u64::MAX), MAX_LAG_BUDGET);
    }

    #[test]
    fn a_flow_on_a_volume_measures_its_budget_before_the_first_write() {
        let dir = tempfile::tempdir().unwrap();
        let before = free_bytes(dir.path()).map(budget_for_free_bytes).unwrap();
        let flow = ProcessingFlow::on_volume(dir.path().to_path_buf(), Duration::from_secs(5));
        let after = free_bytes(dir.path()).map(budget_for_free_bytes).unwrap();
        let budget = flow.budget();
        assert!(
            (before.min(after)..=before.max(after)).contains(&budget),
            "budget {budget} is the volume's, measured between {before} and {after}"
        );
        assert!(
            !flow.budget_due(),
            "the boot measurement counts as the latest"
        );
    }

    #[test]
    fn a_space_within_budget_is_admitted_at_once() {
        let flow = ProcessingFlow::fixed(10, 1, Duration::from_secs(5));
        flow.record(key(), extracting(10));
        let admitted = futures_lite::future::block_on(flow.admit(key(), Instant::now()));
        assert!(admitted.is_ok(), "a lag at the budget is not an error");
    }

    #[test]
    fn a_lagging_space_refuses_at_the_deadline_with_its_drain_estimate() {
        let flow = ProcessingFlow::fixed(10, 1, Duration::from_secs(5));
        flow.record(key(), extracting(50));
        std::thread::sleep(Duration::from_millis(20));
        flow.record(key(), extracting(30));
        let refused = futures_lite::future::block_on(flow.admit(key(), Instant::now()))
            .expect_err("over budget at its deadline");
        let OpError::SpaceWriteBackpressure {
            cause,
            retry_after_ms,
        } = refused
        else {
            panic!("a lag refusal is space write backpressure");
        };
        assert_eq!(cause, BackpressureCause::ProcessingLag);
        assert!(
            (u64::from(retry_after_ms.get())) < RETRY_AFTER_CEILING_MS,
            "a draining space estimates from its drain rate"
        );
    }

    #[test]
    fn a_space_whose_unpublished_lexical_changes_exceed_one_publication_waits_until_they_drain() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let flow = ProcessingFlow::fixed(MAX_LAG_BUDGET, 1, Duration::from_secs(5));
                flow.record(
                    key(),
                    ProcessingBacklog {
                        lexical: LEXICAL_BACKLOG_BUDGET + 1,
                        ..ProcessingBacklog::default()
                    },
                );
                assert_eq!(flow.lag(key()), LEXICAL_BACKLOG_BUDGET + 1);
                assert_eq!(flow.budget_for(key()), LEXICAL_BACKLOG_BUDGET);
                assert!(matches!(
                    flow.admit(key(), Instant::now()).await,
                    Err(OpError::SpaceWriteBackpressure {
                        cause: BackpressureCause::ProcessingLag,
                        ..
                    })
                ));

                let mut waiting = std::pin::pin!(flow.admit(key(), flow.deadline()));
                assert!(futures_lite::future::poll_once(&mut waiting)
                    .await
                    .is_none());
                flow.record(
                    key(),
                    ProcessingBacklog {
                        lexical: LEXICAL_BACKLOG_BUDGET,
                        ..ProcessingBacklog::default()
                    },
                );
                assert!(matches!(
                    futures_lite::future::poll_once(&mut waiting).await,
                    Some(Ok(()))
                ));
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn a_drain_wakes_a_writer_waiting_on_a_lagging_space() {
        let flow = Arc::new(ProcessingFlow::fixed(10, 1, Duration::from_secs(5)));
        flow.record(key(), extracting(11));
        let seen = flow.drained.epoch();
        let waiting = flow.drained.listen(seen).expect("no drain yet");
        flow.record(key(), extracting(10));
        assert!(waiting.recv().is_err(), "the drain disconnects the wait");
        let admitted = futures_lite::future::block_on(flow.admit(key(), Instant::now()));
        assert!(admitted.is_ok());
    }

    /// Extraction pace bounds a draining space's queue: ten minutes of its
    /// own drain, far below what the disk allows.
    #[test]
    fn a_space_queuing_more_than_ten_minutes_of_its_drain_waits_and_is_refused() {
        assert_eq!(EXTRACTION_LAG_HORIZON, Duration::from_secs(600));
        let flow = paced(MAX_LAG_BUDGET, 4, 700, 1.0);
        let hint = refusal_hint(&flow).expect("700 queued at 1/s is past 600 s of drain");
        assert_eq!(hint, 100_000.min(RETRY_AFTER_CEILING_MS));
        assert_eq!(flow.budget_for(key()), 600);
    }

    #[test]
    fn a_draining_space_within_its_drain_budget_is_admitted_at_once() {
        let flow = paced(MAX_LAG_BUDGET, 4, 600, 1.0);
        assert_eq!(refusal_hint(&flow), None);
    }

    /// However slowly a space drains, it may queue one resident window of
    /// extraction.
    #[test]
    fn a_slowly_draining_space_may_always_queue_one_resident_window() {
        let flow = paced(MAX_LAG_BUDGET, 60, 60, 0.001);
        assert_eq!(refusal_hint(&flow), None);
        let flow = paced(MAX_LAG_BUDGET, 60, 61, 0.001);
        assert!(refusal_hint(&flow).is_some());
    }

    /// A space whose extraction was never seen draining keeps the disk
    /// budget: no pace is known to hold it to.
    #[test]
    fn a_space_never_drained_keeps_the_disk_budget() {
        let flow = ProcessingFlow::fixed(1_000, 4, Duration::from_secs(5));
        flow.record(key(), extracting(900));
        flow.record(key(), extracting(1_000));
        assert_eq!(refusal_hint(&flow), None);
        assert_eq!(flow.budget_for(key()), 1_000);
        flow.record(key(), extracting(1_001));
        assert!(refusal_hint(&flow).is_some());
    }

    /// Embedding entries count toward the lag the status reports beside its
    /// budget, but only extraction is held to the space's pace.
    #[test]
    fn the_status_budget_is_the_lag_at_which_writes_wait() {
        let flow = paced(MAX_LAG_BUDGET, 4, 100, 1.0);
        flow.spaces
            .lock()
            .get_mut(&key())
            .unwrap()
            .backlog
            .embedding = 50;
        assert_eq!(flow.budget_for(key()), 650);
        assert_eq!(refusal_hint(&flow), None);
        let flow = paced(500, 4, 100, 1.0);
        assert_eq!(flow.budget_for(key()), 500);
    }
}
