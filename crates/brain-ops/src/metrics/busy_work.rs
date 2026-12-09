use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use brain_telemetry::{Counter, PollSink, PollTimer};

use super::refusals::{RefusalOp, REFUSAL_OP_LABELS};

/// Number of worker labels supplied in dense worker-index order.
pub const BUSY_WORKER_COUNT: usize = 34;
const WORK_COUNT: usize = REFUSAL_OP_LABELS.len() + BUSY_WORKER_COUNT;

/// A worker index validated against the fixed label table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerBusyIndex(usize);

impl WorkerBusyIndex {
    /// Checks the worker index with one bounds comparison.
    #[must_use]
    pub fn new(index: usize) -> Option<Self> {
        (index < BUSY_WORKER_COUNT).then_some(Self(index))
    }
}

/// Work categories for per-shard poll time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusyWork {
    /// A dispatched operation.
    Op(RefusalOp),
    /// A scheduled worker.
    Worker(WorkerBusyIndex),
}

impl BusyWork {
    #[inline]
    fn index(self) -> usize {
        match self {
            Self::Op(op) => op as usize,
            Self::Worker(worker) => REFUSAL_OP_LABELS.len() + worker.0,
        }
    }
}

/// Per-shard nanosecond totals with one inline counter per operation and worker.
pub struct BusyWorkMetrics {
    ns: [Counter; WORK_COUNT],
    worker_labels: &'static [&'static str; BUSY_WORKER_COUNT],
}

impl BusyWorkMetrics {
    /// Initializes the fixed counter table without allocating. Supply bare worker
    /// names in the same dense order as the worker indices.
    #[must_use]
    pub fn new(worker_labels: &'static [&'static str; BUSY_WORKER_COUNT]) -> Self {
        Self {
            ns: [const { Counter::new() }; WORK_COUNT],
            worker_labels,
        }
    }

    /// Copies the fixed table without allocating. Counters are read independently.
    #[must_use]
    pub fn snapshot(&self) -> BusyWorkMetricsSnapshot {
        BusyWorkMetricsSnapshot {
            ns: std::array::from_fn(|index| self.ns[index].get()),
            worker_labels: self.worker_labels,
        }
    }
}

/// A fixed-size copy of one shard's work totals.
#[derive(Clone, Copy)]
pub struct BusyWorkMetricsSnapshot {
    ns: [u64; WORK_COUNT],
    worker_labels: &'static [&'static str; BUSY_WORKER_COUNT],
}

impl BusyWorkMetricsSnapshot {
    /// Yields operation totals followed by worker totals, converting to seconds
    /// without allocating.
    pub fn iter(&self) -> impl Iterator<Item = (BusyWorkLabel, f64)> + '_ {
        REFUSAL_OP_LABELS
            .iter()
            .map(|&name| BusyWorkLabel { kind: "op", name })
            .chain(self.worker_labels.iter().map(|&name| BusyWorkLabel {
                kind: "worker",
                name,
            }))
            .zip(self.ns.iter().map(|&ns| ns as f64 / 1e9))
    }
}

/// A static work label rendered as `kind:name` without an intermediate allocation.
#[derive(Clone, Copy)]
pub struct BusyWorkLabel {
    kind: &'static str,
    name: &'static str,
}

impl BusyWorkLabel {
    /// Returns the static category prefix.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        self.kind
    }

    /// Returns the static name within the category.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }
}

impl fmt::Display for BusyWorkLabel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.kind(), self.name())
    }
}

struct WorkPollSink {
    metrics: Arc<BusyWorkMetrics>,
    work: BusyWork,
}

impl PollSink for WorkPollSink {
    #[inline]
    fn add_busy_ns(&self, ns: u64) {
        self.metrics.ns[self.work.index()].add(ns);
    }
}

/// Forwards a pinned future's polls and records their wall time at the detailed tier.
pub struct BusyTimed<'a, F: ?Sized> {
    timer: PollTimer<'a, F, WorkPollSink>,
}

impl<'a, F: ?Sized> BusyTimed<'a, F> {
    /// Wraps a pinned future without allocating or reading a clock.
    #[inline]
    #[must_use]
    pub fn new(
        future: Pin<&'a mut F>,
        metrics: Option<Arc<BusyWorkMetrics>>,
        work: BusyWork,
    ) -> Self {
        Self {
            timer: PollTimer::new(
                future,
                metrics.map(|metrics| WorkPollSink { metrics, work }),
            ),
        }
    }
}

impl<F: Future + ?Sized> Future for BusyTimed<'_, F> {
    type Output = F::Output;

    #[inline]
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.get_mut().timer).poll(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_telemetry::{install_level, Level, ENABLED};
    use std::future::poll_fn;
    use std::process::Command;
    use std::task::Waker;
    use std::time::{Duration, Instant};

    static WORKERS: [&str; BUSY_WORKER_COUNT] = ["test"; BUSY_WORKER_COUNT];

    fn check_tier(test: &str, level: Level) {
        const CHILD: &str = "BRAIN_OPS_BUSY_WORK_TEST_CHILD";
        let (_, module) = module_path!().split_once("::").unwrap();
        let test = format!("{module}::{test}");
        if std::env::var(CHILD).ok().as_deref() != Some(test.as_str()) {
            let output = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", &test, "--nocapture"])
                .env(CHILD, &test)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        // Each test installs the tier in a separate test process.
        install_level(level).unwrap();
        let metrics = Arc::new(BusyWorkMetrics::new(&WORKERS));
        let before = metrics.snapshot();
        let work = BusyWork::Op(RefusalOp::Encode);
        let mut future = std::pin::pin!(poll_fn(|_| {
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(1) {
                std::hint::spin_loop();
            }
            Poll::Ready(42)
        }));
        let mut timed = BusyTimed::new(future.as_mut(), Some(Arc::clone(&metrics)), work);
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(Pin::new(&mut timed).poll(&mut cx), Poll::Ready(42));

        let after = metrics.snapshot();
        assert_eq!(before.iter().count(), WORK_COUNT);
        assert_eq!(after.iter().count(), WORK_COUNT);
        for (label, seconds) in after.iter() {
            match label.to_string().as_str() {
                "op:encode" if ENABLED && level == Level::Detailed => {
                    assert!(seconds >= 0.001);
                }
                _ => assert_eq!(seconds, 0.0),
            }
        }
        assert_eq!(after.iter().next().unwrap().0.to_string(), "op:encode");
        assert_eq!(after.iter().last().unwrap().0.to_string(), "worker:test");
        assert!(WorkerBusyIndex::new(BUSY_WORKER_COUNT - 1).is_some());
        assert!(WorkerBusyIndex::new(BUSY_WORKER_COUNT).is_none());
    }

    #[test]
    fn busy_time_is_charged_at_detailed() {
        check_tier("busy_time_is_charged_at_detailed", Level::Detailed);
    }

    #[test]
    fn busy_time_is_zero_below_detailed() {
        check_tier("busy_time_is_zero_below_detailed", Level::Timers);
    }
}
