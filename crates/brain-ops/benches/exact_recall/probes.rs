//! Per-RECALL measurements for the exact-recall bench: latency percentiles,
//! this thread's read/write syscall counts, process memory, and the lane work a
//! traced RECALL reports. Every field a platform or container refuses prints as
//! `unavailable`.

use std::fmt;
use std::fs;
use std::time::Duration;

use brain_protocol::ops::memory::RecallTrace;
use brain_protocol::RetrieverNameWire;

/// A measurement that may be refused by the host.
#[derive(Clone, Copy)]
pub struct Reading<T>(pub Option<T>);

impl<T: fmt::Display> fmt::Display for Reading<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("unavailable"),
        }
    }
}

/// Cumulative `syscr` and `syscw` of the calling thread.
#[derive(Clone, Copy)]
pub struct ThreadIo {
    syscr: u64,
    syscw: u64,
}

impl ThreadIo {
    pub fn read() -> Option<Self> {
        Self::parse(&fs::read_to_string("/proc/thread-self/io").ok()?)
    }

    fn parse(text: &str) -> Option<Self> {
        Some(Self {
            syscr: field(text, "syscr")?,
            syscw: field(text, "syscw")?,
        })
    }
}

fn field(text: &str, name: &str) -> Option<u64> {
    text.lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

/// Sums the thread's syscall counts across a run of RECALLs.
#[derive(Default)]
pub struct SyscallTally {
    syscr: u64,
    syscw: u64,
    counted: u64,
    refused: bool,
}

impl SyscallTally {
    pub fn add(&mut self, before: Option<ThreadIo>, after: Option<ThreadIo>) {
        match before.zip(after) {
            Some((before, after)) => {
                self.syscr += after.syscr.saturating_sub(before.syscr);
                self.syscw += after.syscw.saturating_sub(before.syscw);
                self.counted += 1;
            }
            None => self.refused = true,
        }
    }

    pub fn reads_per_recall(&self) -> Reading<f64> {
        self.per_recall(self.syscr)
    }

    pub fn writes_per_recall(&self) -> Reading<f64> {
        self.per_recall(self.syscw)
    }

    fn per_recall(&self, total: u64) -> Reading<f64> {
        Reading((!self.refused && self.counted > 0).then(|| total as f64 / self.counted as f64))
    }
}

/// Process resident-set readings from `/proc/self`.
pub struct Memory;

impl Memory {
    pub fn rss_kb() -> Option<u64> {
        status_kb("VmRSS")
    }

    pub fn peak_kb() -> Option<u64> {
        status_kb("VmHWM")
    }

    /// Restarts the peak counter at the current RSS; false when the host refuses.
    pub fn reset_peak() -> bool {
        fs::write("/proc/self/clear_refs", "5").is_ok()
    }
}

fn status_kb(name: &str) -> Option<u64> {
    field(&fs::read_to_string("/proc/self/status").ok()?, name)
}

/// Nearest-rank percentiles over per-RECALL wall times.
pub struct Latencies(Vec<Duration>);

impl Latencies {
    pub fn new(mut samples: Vec<Duration>) -> Self {
        assert!(!samples.is_empty(), "no latency samples");
        samples.sort_unstable();
        Self(samples)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn p50_us(&self) -> u128 {
        self.percentile(50)
    }

    pub fn p99_us(&self) -> u128 {
        self.percentile(99)
    }

    fn percentile(&self, pct: usize) -> u128 {
        self.0[(self.0.len() * pct).div_ceil(100) - 1].as_micros()
    }
}

/// Lane latency and lexical work read from a traced RECALL.
pub struct TracedLanes {
    lexical_ms: Reading<f64>,
    semantic_ms: Reading<f64>,
    source_rows: Reading<u64>,
    posting_entries: Reading<u64>,
}

impl TracedLanes {
    pub fn from_trace(trace: Option<&RecallTrace>) -> Self {
        let lane =
            |name| trace.and_then(|trace| trace.retrievers.iter().find(|lane| lane.name == name));
        let lexical = lane(RetrieverNameWire::Lexical);
        let semantic = lane(RetrieverNameWire::Semantic);
        let counter = |key| lexical.and_then(|lane| detail_counter(&lane.status_detail, key));
        Self {
            lexical_ms: Reading(lexical.map(|lane| lane.latency_ms)),
            semantic_ms: Reading(semantic.map(|lane| lane.latency_ms)),
            source_rows: Reading(counter("source_rows")),
            posting_entries: Reading(counter("posting_entries")),
        }
    }
}

fn detail_counter(detail: &str, key: &str) -> Option<u64> {
    detail
        .split_whitespace()
        .find_map(|pair| pair.strip_prefix(key)?.strip_prefix('='))?
        .parse()
        .ok()
}

/// One `(rows, arm)` result, rendered as a single `key=value` line.
pub struct ArmReport {
    pub arm: &'static str,
    pub rows: u64,
    pub cue_rows: u64,
    pub text_bytes: u64,
    pub latencies: Latencies,
    pub tally: SyscallTally,
    pub rss_seed_kb: Option<u64>,
    pub rss_kb: Option<u64>,
    pub peak_kb: Option<u64>,
    pub lanes: TracedLanes,
}

impl fmt::Display for ArmReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let lanes = &self.lanes;
        write!(
            f,
            "rows={} arm={} cue_rows={} text_bytes={} n={} p50_us={} p99_us={} syscr_per_recall={:.1} syscw_per_recall={:.1} \
             rss_seed_kb={} vmrss_kb={} vmhwm_kb={} lexical_ms={:.3} semantic_ms={:.3} \
             source_rows={} posting_entries={}",
            self.rows,
            self.arm,
            self.cue_rows,
            self.text_bytes,
            self.latencies.len(),
            self.latencies.p50_us(),
            self.latencies.p99_us(),
            self.tally.reads_per_recall(),
            self.tally.writes_per_recall(),
            Reading(self.rss_seed_kb),
            Reading(self.rss_kb),
            Reading(self.peak_kb),
            lanes.lexical_ms,
            lanes.semantic_ms,
            lanes.source_rows,
            lanes.posting_entries,
        )
    }
}
