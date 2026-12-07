use std::cell::Cell;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};

use super::refusals::{RefusalOp, REFUSAL_OP_LABELS};

/// The caller supplies exactly this many worker labels in dense `WorkerKind` order.
pub const CPU_WORKER_COUNT: usize = 32;
const MAIN_INDEX: usize = REFUSAL_OP_LABELS.len() + CPU_WORKER_COUNT;
const WORK_COUNT: usize = MAIN_INDEX + 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerCpuIndex(usize);

impl WorkerCpuIndex {
    /// Returns `None` if the index is outside `0..CPU_WORKER_COUNT`.
    #[must_use]
    pub fn new(index: usize) -> Option<Self> {
        (index < CPU_WORKER_COUNT).then_some(Self(index))
    }
}

/// CPU work categories. `Op` indices follow [`REFUSAL_OP_LABELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuWork {
    Op(RefusalOp),
    Worker(WorkerCpuIndex),
    ShardMain,
}

impl CpuWork {
    fn index(self) -> usize {
        match self {
            Self::Op(op) => op as usize,
            Self::Worker(worker) => REFUSAL_OP_LABELS.len() + worker.0,
            Self::ShardMain => MAIN_INDEX,
        }
    }
}

#[derive(Debug)]
pub struct CpuWorkMetrics {
    ns: [AtomicU64; WORK_COUNT],
    worker_labels: &'static [&'static str; CPU_WORKER_COUNT],
}

impl CpuWorkMetrics {
    /// Worker labels are bare names in the same dense order as the worker indices.
    #[must_use]
    pub fn new(worker_labels: &'static [&'static str; CPU_WORKER_COUNT]) -> Self {
        Self {
            ns: std::array::from_fn(|_| AtomicU64::new(0)),
            worker_labels,
        }
    }

    pub fn record(&self, work: CpuWork, ns: u64) {
        self.ns[work.index()].fetch_add(ns, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> CpuWorkMetricsSnapshot {
        CpuWorkMetricsSnapshot {
            ns: std::array::from_fn(|index| self.ns[index].load(Ordering::Relaxed)),
            worker_labels: self.worker_labels,
        }
    }
}

#[derive(Clone, Copy)]
pub struct CpuWorkMetricsSnapshot {
    ns: [u64; WORK_COUNT],
    worker_labels: &'static [&'static str; CPU_WORKER_COUNT],
}

impl CpuWorkMetricsSnapshot {
    pub fn iter(&self) -> impl Iterator<Item = (CpuWorkLabel, f64)> + '_ {
        REFUSAL_OP_LABELS
            .iter()
            .map(|&name| CpuWorkLabel { kind: "op", name })
            .chain(self.worker_labels.iter().map(|&name| CpuWorkLabel {
                kind: "worker",
                name,
            }))
            .chain(std::iter::once(CpuWorkLabel {
                kind: "shard",
                name: "main",
            }))
            .zip(self.ns.iter().map(|&ns| ns as f64 / 1e9))
    }
}

#[derive(Clone, Copy)]
pub struct CpuWorkLabel {
    kind: &'static str,
    name: &'static str,
}

impl CpuWorkLabel {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        self.kind
    }

    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }
}

impl fmt::Display for CpuWorkLabel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.kind(), self.name())
    }
}

thread_local! {
    // Cumulative exclusive time already charged on this thread.
    static CHARGED_NS: Cell<u64> = const { Cell::new(0) };
}

/// Charges thread CPU time per poll, excluding time charged to nested
/// `CpuTimed` polls on the same thread.
///
/// Polling requires `F: Unpin`. Use `std::pin::pin!(fut)` to pin a
/// non-`Unpin` future on the stack and avoid a heap allocation on the hot path.
/// With no metrics or a failed clock read, the wrapper returns the inner
/// future's poll result without recording a charge for that poll.
pub struct CpuTimed<F> {
    future: F,
    metrics: Option<Arc<CpuWorkMetrics>>,
    work: CpuWork,
}

impl<F> CpuTimed<F> {
    #[must_use]
    pub fn new(future: F, metrics: Option<Arc<CpuWorkMetrics>>, work: CpuWork) -> Self {
        Self {
            future,
            metrics,
            work,
        }
    }
}

impl<F: Future + Unpin> CpuTimed<F> {
    fn poll_with_clock(
        &mut self,
        cx: &mut Context<'_>,
        mut clock: impl FnMut() -> Option<u64>,
    ) -> Poll<F::Output> {
        let Some(metrics) = &self.metrics else {
            return Pin::new(&mut self.future).poll(cx);
        };
        let Some(start) = clock() else {
            return Pin::new(&mut self.future).poll(cx);
        };
        let charged_before = CHARGED_NS.get();
        let result = Pin::new(&mut self.future).poll(cx);
        if let Some(end) = clock() {
            let charged_after = CHARGED_NS.get();
            let nested = charged_after.wrapping_sub(charged_before);
            let exclusive = end.saturating_sub(start).saturating_sub(nested);
            metrics.record(self.work, exclusive);
            CHARGED_NS.set(charged_after.wrapping_add(exclusive));
        }
        result
    }
}

impl<F: Future + Unpin> Future for CpuTimed<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.get_mut().poll_with_clock(cx, thread_cpu_ns)
    }
}

#[cfg(target_os = "linux")]
fn thread_cpu_ns() -> Option<u64> {
    let time = cpu_time::ThreadTime::try_now().ok()?;
    time.as_duration().as_nanos().try_into().ok()
}

#[cfg(not(target_os = "linux"))]
fn thread_cpu_ns() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::{poll_fn, ready};
    use std::task::Waker;

    static WORKERS: [&str; CPU_WORKER_COUNT] = ["test"; CPU_WORKER_COUNT];
    const ENCODE: CpuWork = CpuWork::Op(RefusalOp::Encode);

    #[cfg(target_os = "linux")]
    #[test]
    fn busy_poll_charges_encode_cpu() {
        let metrics = Arc::new(CpuWorkMetrics::new(&WORKERS));
        let busy = poll_fn(|_| {
            let start = thread_cpu_ns().unwrap();
            let elapsed = loop {
                let elapsed = thread_cpu_ns().unwrap() - start;
                if elapsed >= 1_000_000 {
                    break elapsed;
                }
                std::hint::spin_loop();
            };
            Poll::Ready(elapsed)
        });
        let measured =
            futures_lite::future::block_on(CpuTimed::new(busy, Some(Arc::clone(&metrics)), ENCODE));
        let snapshot = metrics.snapshot();
        let (label, seconds) = snapshot.iter().next().unwrap();
        assert_eq!(label.to_string(), "op:encode");
        assert_eq!(snapshot.iter().last().unwrap().0.to_string(), "shard:main");
        assert!(seconds >= (measured - 1_000) as f64 / 1e9);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nested_polls_charge_each_interval_once() {
        let metrics = Arc::new(CpuWorkMetrics::new(&WORKERS));
        let mut inner = CpuTimed::new(ready(42), Some(Arc::clone(&metrics)), ENCODE);
        let outer = poll_fn(|cx| {
            let mut times = [120, 170].into_iter();
            inner.poll_with_clock(cx, || times.next())
        });
        let mut timed = CpuTimed::new(outer, Some(Arc::clone(&metrics)), CpuWork::ShardMain);
        let mut times = [100, 200].into_iter();
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(
            timed.poll_with_clock(&mut cx, || times.next()),
            Poll::Ready(42)
        );

        let snapshot = metrics.snapshot();
        let (_, encode) = snapshot.iter().next().unwrap();
        let (_, main) = snapshot.iter().last().unwrap();
        assert_eq!(encode, 50.0 / 1e9);
        assert_eq!(main, 50.0 / 1e9);
        assert_eq!(encode + main, 100.0 / 1e9);
    }

    #[test]
    fn failed_clock_preserves_poll_result_and_meter() {
        let metrics = Arc::new(CpuWorkMetrics::new(&WORKERS));
        let mut cx = Context::from_waker(Waker::noop());
        let mut timed = CpuTimed::new(
            poll_fn(|_| Poll::<()>::Pending),
            Some(Arc::clone(&metrics)),
            ENCODE,
        );
        assert_eq!(timed.poll_with_clock(&mut cx, || None), Poll::Pending);

        let mut timed = CpuTimed::new(ready(42), Some(Arc::clone(&metrics)), ENCODE);
        let mut times = [123].into_iter();
        assert_eq!(
            timed.poll_with_clock(&mut cx, || times.next()),
            Poll::Ready(42)
        );
        assert!(metrics.snapshot().iter().all(|(_, seconds)| seconds == 0.0));
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn platform_without_thread_clock_is_a_no_op() {
        let metrics = Arc::new(CpuWorkMetrics::new(&WORKERS));
        let timed = CpuTimed::new(ready(42), Some(Arc::clone(&metrics)), ENCODE);
        assert_eq!(futures_lite::future::block_on(timed), 42);
        assert!(metrics.snapshot().iter().all(|(_, seconds)| seconds == 0.0));
    }
}
