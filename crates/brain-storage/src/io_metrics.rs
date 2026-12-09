//! Process-wide disk I/O attribution.

use brain_telemetry::{at_least, per_thread, Buckets, Histogram, Level, LocalCounter, Unit};
use std::time::{Duration, Instant};

/// File classes in snapshot order. Append new variants and labels together.
#[derive(Clone, Copy, Debug)]
pub enum DiskClass {
    Wal,
    Frames,
    RedbMetadata,
    RedbRecords,
    Postings,
    Lexical,
    Snapshot,
    Arena,
    Control,
}

/// Disk class labels in snapshot order.
pub const DISK_CLASS_LABELS: [&str; DISK_CLASSES] = [
    "wal",
    "frames",
    "redb_metadata",
    "redb_records",
    "postings",
    "lexical",
    "snapshot",
    "arena",
    "control",
];

/// Commit classes in snapshot order. Append new variants and labels together.
#[derive(Clone, Copy, Debug)]
pub enum CommitClass {
    Records,
    Lexical,
    LexicalMerge,
}

/// Commit class labels in snapshot order.
pub const COMMIT_CLASS_LABELS: [&str; COMMIT_CLASSES] = ["records", "lexical", "lexical_merge"];

/// Disk direction labels in snapshot order.
pub const DISK_DIRECTION_LABELS: [&str; 2] = ["read", "write"];

const PAGE_BYTES: u64 = 4096;
const DISK_CLASSES: usize = DiskClass::Control as usize + 1;
const COMMIT_CLASSES: usize = CommitClass::LexicalMerge as usize + 1;
const DIRECTIONS: usize = DISK_DIRECTION_LABELS.len();

/// Inclusive duration bounds in milliseconds.
pub const IO_DURATION_BUCKETS_MS: [f64; 16] = [
    0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0,
    10000.0,
];

const FINITE_BUCKETS: usize = IO_DURATION_BUCKETS_MS.len();

static DURATION_BUCKETS: Buckets = Buckets {
    le: &IO_DURATION_BUCKETS_MS,
    unit: Unit::Millis,
};

type ByteCounters = [[LocalCounter; DIRECTIONS]; DISK_CLASSES];

struct IoSlot {
    bytes: ByteCounters,
    page_bytes: ByteCounters,
    fsync_counts: [LocalCounter; DISK_CLASSES],
    fsync_duration: [Histogram; DISK_CLASSES],
    commit_duration: [Histogram; COMMIT_CLASSES],
}

impl Default for IoSlot {
    fn default() -> Self {
        Self {
            bytes: Default::default(),
            page_bytes: Default::default(),
            fsync_counts: Default::default(),
            fsync_duration: std::array::from_fn(|_| Histogram::new(&DURATION_BUCKETS)),
            commit_duration: std::array::from_fn(|_| Histogram::new(&DURATION_BUCKETS)),
        }
    }
}

impl IoSlot {
    #[inline]
    fn record_sync(&self, class: DiskClass, duration: Option<Duration>) {
        let index = class as usize;
        self.fsync_counts[index].inc();
        if let Some(duration) = duration {
            self.fsync_duration[index].observe_duration(duration);
        }
    }
}

per_thread! { static IO: IoSlot }

fn page_rounded_bytes(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE_BYTES).saturating_mul(PAGE_BYTES)
}

#[inline]
fn record_bytes(class: DiskClass, dir: usize, n: usize) {
    IO.with(|slot| {
        let bytes = n as u64;
        slot.bytes[class as usize][dir].add(bytes);
        slot.page_bytes[class as usize][dir].add(page_rounded_bytes(bytes));
    });
}

/// Add read bytes and page-rounded read bytes to the calling thread's counters.
#[inline]
pub fn record_read(class: DiskClass, n: usize) {
    record_bytes(class, 0, n);
}

/// Add written bytes and page-rounded written bytes to the calling thread's counters.
#[inline]
pub fn record_write(class: DiskClass, n: usize) {
    record_bytes(class, 1, n);
}

/// Start a timing sample only at the timers tier or higher.
#[inline]
pub fn start_sync_sample() -> Option<Instant> {
    at_least(Level::Timers).then(Instant::now)
}

/// Count a successful sync and observe elapsed time when a sample was started.
#[inline]
pub fn record_sync(class: DiskClass, started: Option<Instant>) {
    let duration = started.map(|start| start.elapsed());
    IO.with(|slot| slot.record_sync(class, duration));
}

/// Record a successful commit's supplied duration at the timers tier or higher.
#[inline]
pub fn record_commit(class: CommitClass, duration: Duration) {
    if at_least(Level::Timers) {
        IO.with(|slot| slot.commit_duration[class as usize].observe_duration(duration));
    }
}

#[inline]
fn time_success<T, E>(
    f: impl FnOnce() -> Result<T, E>,
    record: impl FnOnce(Option<Duration>),
) -> Result<T, E> {
    let start = at_least(Level::Timers).then(Instant::now);
    let value = f()?;
    record(start.map(|start| start.elapsed()));
    Ok(value)
}

/// Count a successful sync, reading the clock only at the timers tier or higher.
#[inline]
pub fn timed_sync<T, E>(class: DiskClass, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    time_success(f, |duration| {
        IO.with(|slot| slot.record_sync(class, duration))
    })
}

/// Time a successful commit only at the timers tier or higher.
#[inline]
pub fn timed_commit<T, E>(class: CommitClass, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    time_success(f, |duration| {
        if let Some(duration) = duration {
            IO.with(|slot| slot.commit_duration[class as usize].observe_duration(duration));
        }
    })
}

/// Cumulative duration samples in the storage I/O bucket layout.
#[derive(Clone, Copy, Debug, Default)]
pub struct IoDurationSnapshot {
    buckets: [u64; FINITE_BUCKETS],
    count: u64,
    sum_ms: f64,
}

impl IoDurationSnapshot {
    fn merge(&mut self, histogram: &Histogram) {
        let snapshot = histogram.snapshot();
        for (total, count) in self.buckets.iter_mut().zip(snapshot.cumulative) {
            *total = total.wrapping_add(count);
        }
        self.count = self.count.wrapping_add(snapshot.count);
        self.sum_ms += snapshot.sum;
    }

    /// Cumulative counts in bound order. The +Inf bucket is total count.
    pub fn buckets(&self) -> &[u64] {
        &self.buckets
    }

    /// Return the total number of duration samples.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Return the sum of sampled durations in milliseconds.
    pub fn sum_ms(&self) -> f64 {
        self.sum_ms
    }
}

/// Process-wide disk I/O totals assembled at scrape time.
#[derive(Debug, Default)]
pub struct IoMetricsSnapshot {
    bytes: [[u64; DIRECTIONS]; DISK_CLASSES],
    page_bytes: [[u64; DIRECTIONS]; DISK_CLASSES],
    fsync_counts: [u64; DISK_CLASSES],
    fsync_duration: [IoDurationSnapshot; DISK_CLASSES],
    commit_duration: [IoDurationSnapshot; COMMIT_CLASSES],
}

impl IoMetricsSnapshot {
    /// Borrow byte totals by disk class and direction.
    pub fn bytes(&self) -> &[[u64; DIRECTIONS]] {
        &self.bytes
    }

    /// Borrow page-rounded byte totals by disk class and direction.
    pub fn page_bytes(&self) -> &[[u64; DIRECTIONS]] {
        &self.page_bytes
    }

    /// Borrow successful sync totals by disk class, including at the counters tier.
    pub fn fsync_counts(&self) -> &[u64] {
        &self.fsync_counts
    }

    /// Borrow sampled sync durations by disk class.
    pub fn fsync_duration(&self) -> &[IoDurationSnapshot] {
        &self.fsync_duration
    }

    /// Borrow sampled commit durations by commit class.
    pub fn commit_duration(&self) -> &[IoDurationSnapshot] {
        &self.commit_duration
    }
}

/// Aggregate each registered thread's I/O totals. Concurrent metrics may be read at
/// different points in time.
pub fn snapshot() -> IoMetricsSnapshot {
    IO.fold(IoMetricsSnapshot::default(), |mut totals, slot| {
        for class in 0..DISK_CLASSES {
            for dir in 0..DIRECTIONS {
                totals.bytes[class][dir] =
                    totals.bytes[class][dir].wrapping_add(slot.bytes[class][dir].get());
                totals.page_bytes[class][dir] =
                    totals.page_bytes[class][dir].wrapping_add(slot.page_bytes[class][dir].get());
            }
            totals.fsync_counts[class] =
                totals.fsync_counts[class].wrapping_add(slot.fsync_counts[class].get());
            totals.fsync_duration[class].merge(&slot.fsync_duration[class]);
        }
        for (total, histogram) in totals.commit_duration.iter_mut().zip(&slot.commit_duration) {
            total.merge(histogram);
        }
        totals
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_each_io_to_pages() {
        assert_eq!(page_rounded_bytes(0), 0);
        assert_eq!(page_rounded_bytes(1), 4096);
        assert_eq!(page_rounded_bytes(4096), 4096);
        assert_eq!(page_rounded_bytes(4097), 8192);
    }

    #[test]
    fn failed_sync_and_commit_return_original_errors_without_observations() {
        let class = DiskClass::Control;
        let index = class as usize;
        let before = snapshot();
        let error = String::from("writeback error");
        let original_allocation = error.as_ptr();
        let result = timed_sync(class, || Err::<(), _>(error));
        let error = result.unwrap_err();
        assert_eq!(error.as_ptr(), original_allocation);
        let result = timed_commit(CommitClass::Records, || Err::<(), _>(error));
        let error = result.unwrap_err();
        assert_eq!(error.as_ptr(), original_allocation);

        time_success(
            || Err::<(), _>(error),
            |_| panic!("a failed operation was recorded"),
        )
        .unwrap_err();
        let mut recorded = false;
        assert_eq!(
            time_success(|| Ok::<_, ()>(42), |_| recorded = true),
            Ok(42)
        );
        assert!(recorded);

        let failed = snapshot();
        assert_eq!(failed.fsync_counts()[index], before.fsync_counts()[index]);
        assert_eq!(
            failed.fsync_duration()[index].count(),
            before.fsync_duration()[index].count()
        );
        assert_eq!(timed_sync(class, || Ok::<_, ()>(42)), Ok(42));
        let success = snapshot();
        assert_eq!(
            success.fsync_counts()[index] - failed.fsync_counts()[index],
            u64::from(brain_telemetry::ENABLED)
        );
        assert_eq!(
            success.fsync_duration()[index].count() - failed.fsync_duration()[index].count(),
            u64::from(at_least(Level::Timers))
        );
    }

    #[test]
    fn manual_sync_counts_and_times_at_configured_tier() {
        const TIER: &str = "BRAIN_TEST_MANUAL_SYNC_TIER";
        let Some(tier) = std::env::var_os(TIER) else {
            for tier in ["counters", "timers"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        concat!(
                            module_path!(),
                            "::manual_sync_counts_and_times_at_configured_tier"
                        )
                        .split_once("::")
                        .unwrap()
                        .1,
                    ])
                    .env(TIER, tier)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success()
                        && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                    "{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return;
        };

        let tier = tier.to_str().unwrap().parse::<Level>().unwrap();
        brain_telemetry::install_level(tier).unwrap();
        let timed = brain_telemetry::ENABLED && tier == Level::Timers;
        let class = DiskClass::Control;
        let index = class as usize;
        let before = snapshot();
        let sample = start_sync_sample();
        assert_eq!(sample.is_some(), timed);
        record_sync(class, sample);
        let after = snapshot();
        assert_eq!(
            after.fsync_counts()[index] - before.fsync_counts()[index],
            u64::from(brain_telemetry::ENABLED)
        );
        assert_eq!(
            after.fsync_duration()[index].count() - before.fsync_duration()[index].count(),
            u64::from(timed)
        );
    }

    #[test]
    fn histogram_counts_and_sums_samples_including_overflow() {
        let histogram = Histogram::new(&DURATION_BUCKETS);
        histogram.observe_duration(Duration::from_micros(100));
        histogram.observe_duration(Duration::from_micros(101));
        histogram.observe_duration(Duration::from_secs(11));

        let mut snapshot = IoDurationSnapshot::default();
        snapshot.merge(&histogram);
        if brain_telemetry::ENABLED {
            assert_eq!(snapshot.buckets()[0], 1);
            assert!(snapshot.buckets()[1..].iter().all(|&count| count == 2));
            assert_eq!(snapshot.count(), 3);
            assert!((snapshot.sum_ms() - 11_000.201).abs() < 1e-9);
        } else {
            assert!(snapshot.buckets().iter().all(|&count| count == 0));
            assert_eq!(snapshot.count(), 0);
            assert_eq!(snapshot.sum_ms(), 0.0);
        }
    }

    #[test]
    fn snapshot_sums_writes_from_two_threads() {
        let before = snapshot();
        std::thread::scope(|scope| {
            scope.spawn(|| record_write(DiskClass::Control, 1));
            scope.spawn(|| record_write(DiskClass::Control, 4097));
        });
        let after = snapshot();
        let class = DiskClass::Control as usize;
        let expected = if brain_telemetry::ENABLED {
            (4098, 12288)
        } else {
            (0, 0)
        };
        assert_eq!(
            after.bytes()[class][1] - before.bytes()[class][1],
            expected.0
        );
        assert_eq!(
            after.page_bytes()[class][1] - before.page_bytes()[class][1],
            expected.1
        );
    }
}
