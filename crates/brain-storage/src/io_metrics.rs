//! Process-wide disk I/O attribution.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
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

pub const COMMIT_CLASS_LABELS: [&str; COMMIT_CLASSES] = ["records", "lexical", "lexical_merge"];

pub const DISK_DIRECTION_LABELS: [&str; 2] = ["read", "write"];

const PAGE_BYTES: u64 = 4096;
const DISK_CLASSES: usize = DiskClass::Control as usize + 1;
const COMMIT_CLASSES: usize = CommitClass::LexicalMerge as usize + 1;
const DIRECTIONS: usize = DISK_DIRECTION_LABELS.len();

pub const IO_DURATION_BUCKETS_MS: [f64; 16] = [
    0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0,
    10000.0,
];

const FINITE_BUCKETS: usize = IO_DURATION_BUCKETS_MS.len();

struct Histogram {
    counts: [AtomicU64; FINITE_BUCKETS + 1],
    sum_nanos: AtomicU64,
}

impl Histogram {
    const fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; FINITE_BUCKETS + 1],
            sum_nanos: AtomicU64::new(0),
        }
    }

    fn observe(&self, duration: Duration) {
        let nanos = duration.as_nanos().min(u128::from(u64::MAX)) as u64;
        let ms = nanos as f64 / 1_000_000.0;
        let bucket = IO_DURATION_BUCKETS_MS.partition_point(|&bound| bound < ms);
        self.sum_nanos.fetch_add(nanos, Relaxed);
        self.counts[bucket].fetch_add(1, Relaxed);
    }

    fn snapshot(&self) -> IoDurationSnapshot {
        let mut count = 0_u64;
        let buckets = std::array::from_fn(|i| {
            count = count.wrapping_add(self.counts[i].load(Relaxed));
            count
        });
        count = count.wrapping_add(self.counts[FINITE_BUCKETS].load(Relaxed));
        IoDurationSnapshot {
            buckets,
            count,
            sum_ms: self.sum_nanos.load(Relaxed) as f64 / 1_000_000.0,
        }
    }

    fn time<T, E>(&self, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        let start = Instant::now();
        let value = f()?;
        self.observe(start.elapsed());
        Ok(value)
    }
}

static BYTES: [[AtomicU64; DIRECTIONS]; DISK_CLASSES] =
    [const { [const { AtomicU64::new(0) }; DIRECTIONS] }; DISK_CLASSES];
static ROUNDED_BYTES: [[AtomicU64; DIRECTIONS]; DISK_CLASSES] =
    [const { [const { AtomicU64::new(0) }; DIRECTIONS] }; DISK_CLASSES];
static FSYNC: [Histogram; DISK_CLASSES] = [const { Histogram::new() }; DISK_CLASSES];
static COMMIT: [Histogram; COMMIT_CLASSES] = [const { Histogram::new() }; COMMIT_CLASSES];

fn page_rounded_bytes(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE_BYTES).saturating_mul(PAGE_BYTES)
}

fn record_bytes(class: DiskClass, dir: usize, n: usize) {
    let bytes = n as u64;
    BYTES[class as usize][dir].fetch_add(bytes, Relaxed);
    ROUNDED_BYTES[class as usize][dir].fetch_add(page_rounded_bytes(bytes), Relaxed);
}

pub fn record_read(class: DiskClass, n: usize) {
    record_bytes(class, 0, n);
}

pub fn record_write(class: DiskClass, n: usize) {
    record_bytes(class, 1, n);
}

/// Record a completed, successful sync.
pub fn record_sync(class: DiskClass, duration: Duration) {
    FSYNC[class as usize].observe(duration);
}

/// Record a completed, successful commit.
pub fn record_commit(class: CommitClass, duration: Duration) {
    COMMIT[class as usize].observe(duration);
}

pub fn timed_sync<T, E>(class: DiskClass, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    FSYNC[class as usize].time(f)
}

pub fn timed_commit<T, E>(class: CommitClass, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    COMMIT[class as usize].time(f)
}

#[derive(Clone, Copy, Debug)]
pub struct IoDurationSnapshot {
    buckets: [u64; FINITE_BUCKETS],
    count: u64,
    sum_ms: f64,
}

impl IoDurationSnapshot {
    /// Cumulative counts in bound order. The +Inf bucket is total count.
    pub fn buckets(&self) -> &[u64] {
        &self.buckets
    }

    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn sum_ms(&self) -> f64 {
        self.sum_ms
    }
}

#[derive(Debug)]
pub struct IoMetricsSnapshot {
    bytes: [[u64; DIRECTIONS]; DISK_CLASSES],
    page_bytes: [[u64; DIRECTIONS]; DISK_CLASSES],
    fsync_duration: [IoDurationSnapshot; DISK_CLASSES],
    commit_duration: [IoDurationSnapshot; COMMIT_CLASSES],
}

impl IoMetricsSnapshot {
    pub fn bytes(&self) -> &[[u64; DIRECTIONS]] {
        &self.bytes
    }

    pub fn page_bytes(&self) -> &[[u64; DIRECTIONS]] {
        &self.page_bytes
    }

    /// The duration count is also the successful fsync count for each class.
    pub fn fsync_duration(&self) -> &[IoDurationSnapshot] {
        &self.fsync_duration
    }

    pub fn commit_duration(&self) -> &[IoDurationSnapshot] {
        &self.commit_duration
    }
}

pub fn snapshot() -> IoMetricsSnapshot {
    IoMetricsSnapshot {
        bytes: BYTES
            .each_ref()
            .map(|row| row.each_ref().map(|v| v.load(Relaxed))),
        page_bytes: ROUNDED_BYTES
            .each_ref()
            .map(|row| row.each_ref().map(|v| v.load(Relaxed))),
        fsync_duration: FSYNC.each_ref().map(Histogram::snapshot),
        commit_duration: COMMIT.each_ref().map(Histogram::snapshot),
    }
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
        let error = String::from("writeback error");
        let original_allocation = error.as_ptr();
        let result = timed_sync(DiskClass::Control, || Err::<(), _>(error));
        let error = result.unwrap_err();
        assert_eq!(error.as_ptr(), original_allocation);
        let result = timed_commit(CommitClass::Records, || Err::<(), _>(error));
        let error = result.unwrap_err();
        assert_eq!(error.as_ptr(), original_allocation);

        let histogram = Histogram::new();
        assert!(histogram.time(|| Err::<(), _>(error)).is_err());
        let failed = histogram.snapshot();
        assert_eq!(failed.count(), 0);
        assert_eq!(failed.sum_ms(), 0.0);

        assert_eq!(histogram.time(|| Ok::<_, ()>(42)), Ok(42));
        assert_eq!(histogram.snapshot().count(), 1);
    }

    #[test]
    fn histogram_counts_and_sums_samples_including_overflow() {
        let histogram = Histogram::new();
        histogram.observe(Duration::from_micros(100));
        histogram.observe(Duration::from_micros(101));
        histogram.observe(Duration::from_secs(11));

        let snapshot = histogram.snapshot();
        assert_eq!(snapshot.buckets()[0], 1);
        assert!(snapshot.buckets()[1..].iter().all(|&count| count == 2));
        assert_eq!(snapshot.count(), 3);
        assert!((snapshot.sum_ms() - 11_000.201).abs() < 1e-9);
    }
}
