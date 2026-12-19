//! Write flow control by processing lag.
//!
//! A space's lag is the number of its acknowledged memories still queued for
//! derived work: embedding plus extraction. The queues live on disk, so the
//! budget a space may lag by comes from the disk that holds them: the free
//! bytes of the shard's data volume divided by [`BYTES_PER_QUEUED_WRITE`],
//! held within [`MIN_LAG_BUDGET`]..=[`MAX_LAG_BUDGET`]. Memory is bounded
//! separately, by the shard's write byte budget.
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

/// One space's lag: its queued memories and how fast they drain.
#[derive(Clone, Copy, Debug)]
struct SpaceLag {
    queued: u64,
    measured_at: Instant,
    /// Memories drained per second; zero before the first drain.
    drain_per_sec: f64,
}

/// A shard's processing lag per space, its disk-derived budget, and the
/// signal that wakes writers waiting for a space to drain.
pub struct ProcessingFlow {
    data_dir: Option<PathBuf>,
    budget: AtomicU64,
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
            budget_measured: Mutex::new(Some(Instant::now())),
            spaces: Mutex::new(HashMap::new()),
            drained: ResidencySignal::default(),
            wait,
        };
        flow.measure_budget();
        flow
    }

    /// A flow whose budget is fixed at `budget`. Writes wait at most `wait`
    /// for their space to drain.
    #[cfg(test)]
    pub fn fixed(budget: u64, wait: Duration) -> Self {
        Self {
            data_dir: None,
            budget: AtomicU64::new(budget.clamp(1, MAX_LAG_BUDGET)),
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
        self.spaces.lock().get(&key).map_or(0, |space| space.queued)
    }

    /// Record `key`'s queued memories after a commit. A fall wakes waiting
    /// writers and updates the space's drain rate.
    pub fn record(&self, key: SlotKey, queued: u64) {
        let now = Instant::now();
        let drained = {
            let mut spaces = self.spaces.lock();
            let tracked = spaces.len();
            let space = match spaces.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(_) if queued == 0 => return,
                std::collections::hash_map::Entry::Vacant(_) if tracked >= MAX_TRACKED_SPACES => {
                    return
                }
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(SpaceLag {
                    queued,
                    measured_at: now,
                    drain_per_sec: 0.0,
                }),
            };
            let previous = space.queued;
            if queued < previous {
                let elapsed = now.duration_since(space.measured_at).as_secs_f64();
                if elapsed > 0.0 {
                    let rate = (previous - queued) as f64 / elapsed;
                    space.drain_per_sec = if space.drain_per_sec == 0.0 {
                        rate
                    } else {
                        space.drain_per_sec + (rate - space.drain_per_sec) * RATE_WEIGHT
                    };
                }
                space.measured_at = now;
            } else if previous == 0 {
                space.measured_at = now;
            }
            space.queued = queued;
            queued < previous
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

    /// Wait until `key` lags within budget, or refuse at `deadline`.
    pub async fn admit(&self, key: SlotKey, deadline: Instant) -> Result<(), OpError> {
        loop {
            let seen = self.drained.epoch();
            let lag = self.lag(key);
            let budget = self.budget();
            if lag <= budget {
                return Ok(());
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(OpError::SpaceWriteBackpressure {
                    cause: BackpressureCause::ProcessingLag,
                    retry_after_ms: self.retry_after(key, lag - budget),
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
            glommio::executor()
                .spawn_blocking(move || flow.measure_budget())
                .await;
        }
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
        let flow = ProcessingFlow::fixed(10, Duration::from_secs(5));
        flow.record(key(), 10);
        let admitted = futures_lite::future::block_on(flow.admit(key(), Instant::now()));
        assert!(admitted.is_ok(), "a lag at the budget is not an error");
    }

    #[test]
    fn a_lagging_space_refuses_at_the_deadline_with_its_drain_estimate() {
        let flow = ProcessingFlow::fixed(10, Duration::from_secs(5));
        flow.record(key(), 50);
        std::thread::sleep(Duration::from_millis(20));
        flow.record(key(), 30);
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
    fn a_drain_wakes_a_writer_waiting_on_a_lagging_space() {
        let flow = Arc::new(ProcessingFlow::fixed(10, Duration::from_secs(5)));
        flow.record(key(), 11);
        let seen = flow.drained.epoch();
        let waiting = flow.drained.listen(seen).expect("no drain yet");
        flow.record(key(), 10);
        assert!(waiting.recv().is_err(), "the drain disconnects the wait");
        let admitted = futures_lite::future::block_on(flow.admit(key(), Instant::now()));
        assert!(admitted.is_ok());
    }
}
