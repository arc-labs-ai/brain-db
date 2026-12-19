//! Dedicated workers for space stats rebuild scans.

use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};

use brain_core::{bounds::MachineBounds, CacheConsumer, CacheGrant, CacheRefusal, MemoryBudget};
use tokio::sync::oneshot;

const CONSUMER: CacheConsumer = CacheConsumer::StatsRebuildScans;

type Job = Box<dyn FnOnce() + Send>;

#[derive(Debug, thiserror::Error)]
pub enum StatsScanStartError {
    #[error(transparent)]
    Budget(#[from] CacheRefusal),
    #[error("could not start stats scan worker {slot}")]
    Spawn {
        slot: usize,
        #[source]
        source: std::io::Error,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum StatsScanSubmitError {
    #[error("all stats scan workers are busy")]
    Busy,
    #[error(transparent)]
    Budget(#[from] CacheRefusal),
    #[error("stats scan worker stopped")]
    WorkerStopped,
}

#[derive(Debug, thiserror::Error)]
pub enum StatsScanFailure {
    /// A scan unwound before completing.
    #[error("stats scan panicked")]
    Panicked,
    #[error("stats scan worker stopped before reporting completion")]
    WorkerStopped,
}

/// Runs scans on dedicated threads, with one active scan at most per thread.
///
/// The owner must cancel any blocked scans before shutdown and drop this
/// executor on the blocking pool. Drop closes the handoffs and joins the threads.
pub struct StatsScanExecutor {
    workers: Vec<Worker>,
    envelope: MemoryBudget,
    bytes_per_scan: u64,
}

impl StatsScanExecutor {
    /// Start the dedicated scan threads for a shard from a blocking context.
    ///
    /// # Errors
    /// Returns an invalid layout or thread startup failure. Started workers
    /// are stopped and joined on failure.
    pub fn new(
        envelope: MemoryBudget,
        bounds: &MachineBounds,
    ) -> Result<Self, StatsScanStartError> {
        bounds.stats_rebuild_scan_cache_capacity(&envelope)?;
        let workers = (0..bounds.stats_rebuild_scans_per_shard)
            .map(Worker::start)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            workers,
            envelope,
            bytes_per_scan: bounds.stats_rebuild_scan_cache_bytes_per_store,
        })
    }

    /// Hand a charged scan to an idle worker. Dropping the completion future
    /// does not cancel the scan.
    ///
    /// # Errors
    /// Returns immediately if the workers are busy, the envelope refuses the
    /// charge, or the selected worker has stopped.
    pub fn try_submit<T: Send + 'static>(
        &self,
        job: impl FnOnce(CacheGrant) -> T + Send + 'static,
    ) -> Result<impl Future<Output = Result<T, StatsScanFailure>>, StatsScanSubmitError> {
        if self.all_busy() {
            return Err(StatsScanSubmitError::Busy);
        }
        let grant = match self.envelope.reserve(CONSUMER, self.bytes_per_scan) {
            Ok(grant) => grant,
            Err(_) if self.all_busy() => return Err(StatsScanSubmitError::Busy),
            Err(refusal) => return Err(refusal.into()),
        };
        let (worker, lease) = self
            .workers
            .iter()
            .find_map(|worker| worker.try_claim().map(|lease| (worker, lease)))
            .ok_or(StatsScanSubmitError::Busy)?;

        let (complete, completion) = oneshot::channel();
        let span = tracing::Span::current();
        worker.try_send(Box::new(move || {
            span.in_scope(|| {
                let result = catch_unwind(AssertUnwindSafe(|| job(grant)))
                    .map_err(|_| StatsScanFailure::Panicked);
                drop(lease);
                if complete.send(result).is_err() {
                    tracing::debug!("stats scan completion receiver dropped");
                }
            });
        }))?;
        Ok(async move {
            completion
                .await
                .map_err(|_| StatsScanFailure::WorkerStopped)?
        })
    }

    fn all_busy(&self) -> bool {
        self.workers
            .iter()
            .all(|worker| worker.busy.load(Ordering::Acquire))
    }
}

struct Worker {
    handoff: Option<(mpsc::SyncSender<Job>, JoinHandle<()>)>,
    busy: Arc<AtomicBool>,
}

impl Worker {
    fn start(slot: usize) -> Result<Self, StatsScanStartError> {
        let (tx, rx) = mpsc::sync_channel::<Job>(1);
        let thread = thread::Builder::new()
            .name(format!("stats-scan-{slot}"))
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                }
            })
            .map_err(|source| StatsScanStartError::Spawn { slot, source })?;
        Ok(Self {
            handoff: Some((tx, thread)),
            busy: Arc::new(AtomicBool::new(false)),
        })
    }

    fn try_claim(&self) -> Option<WorkerLease> {
        match self
            .busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        {
            Ok(_) => Some(WorkerLease(Arc::clone(&self.busy))),
            Err(_) => None,
        }
    }

    fn try_send(&self, job: Job) -> Result<(), StatsScanSubmitError> {
        let (tx, _) = self
            .handoff
            .as_ref()
            .ok_or(StatsScanSubmitError::WorkerStopped)?;
        tx.try_send(job).map_err(|err| match err {
            mpsc::TrySendError::Full(_) => StatsScanSubmitError::Busy,
            mpsc::TrySendError::Disconnected(_) => StatsScanSubmitError::WorkerStopped,
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some((tx, thread)) = self.handoff.take() {
            drop(tx);
            if thread.join().is_err() {
                tracing::warn!("stats scan worker unwound during shutdown");
            }
        }
    }
}

struct WorkerLease(Arc<AtomicBool>);

impl Drop for WorkerLease {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(5);
    const CACHE_BYTES: u64 = 1024 * 1024;

    fn bounds(slots: usize) -> MachineBounds {
        MachineBounds {
            stats_rebuild_scans_per_shard: slots,
            stats_rebuild_scan_cache_bytes_per_store: CACHE_BYTES,
            ..MachineBounds::default()
        }
    }

    #[test]
    fn stats_scan_resources_busy_refuses_without_queueing() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .max_blocking_threads(1)
            .build()
            .expect("lane-style executor");
        for slots in [1, 2] {
            let bounds = bounds(slots);
            let envelope = MemoryBudget::from_sensed(Some(CACHE_BYTES * slots as u64));
            let executor = StatsScanExecutor::new(envelope.clone(), &bounds).unwrap();
            let mut senders = Vec::new();
            let mut completions = Vec::new();
            for slot in 0..slots {
                let (ready, parked) = mpsc::channel();
                let (release, blocked) = mpsc::channel();
                senders.push(release);
                completions.push(
                    executor
                        .try_submit(move |grant| {
                            assert_eq!(grant.bytes(), CACHE_BYTES);
                            assert_eq!(
                                thread::current().name(),
                                Some(format!("stats-scan-{slot}").as_str())
                            );
                            ready.send(()).expect("test waiting for scan");
                            blocked.recv().expect("test releases scan");
                        })
                        .expect("idle worker"),
                );
                parked.recv_timeout(TIMEOUT).expect("scan is parked");
            }
            assert_eq!(envelope.reserved_bytes(), CACHE_BYTES * slots as u64);
            assert!(matches!(
                executor.try_submit(|_| panic!("busy scan was queued")),
                Err(StatsScanSubmitError::Busy)
            ));

            runtime.block_on(async {
                let span = tracing::Span::current();
                let lane = tokio::task::spawn_blocking(move || span.in_scope(|| 42));
                assert_eq!(
                    tokio::time::timeout(TIMEOUT, lane).await.unwrap().unwrap(),
                    42
                );
                for release in senders {
                    release.send(()).expect("parked scan");
                }
                for completion in completions {
                    tokio::time::timeout(TIMEOUT, completion)
                        .await
                        .unwrap()
                        .unwrap();
                }
            });
            assert_eq!(envelope.reserved_bytes(), 0);
        }
    }

    #[test]
    fn stats_scan_resources_budget_refusal() {
        let envelope = MemoryBudget::from_sensed(Some(CACHE_BYTES));
        let held = envelope.reserve(CONSUMER, CACHE_BYTES).unwrap();
        let executor = StatsScanExecutor::new(envelope.clone(), &bounds(1)).unwrap();

        let refused = executor.try_submit(|_| panic!("scan ran without a charge"));
        let Err(StatsScanSubmitError::Budget(refusal)) = refused else {
            panic!("expected the envelope to refuse an idle worker's charge");
        };
        assert_eq!(refusal.consumer(), CONSUMER);
        assert_eq!(refusal.requested(), CACHE_BYTES);
        assert_eq!(refusal.available(), 0);
        assert_eq!(envelope.reserved_bytes(), CACHE_BYTES);
        drop(held);

        let completion = executor
            .try_submit(|grant| grant.bytes())
            .expect("worker still idle");
        assert_eq!(
            futures_lite::future::block_on(completion).unwrap(),
            CACHE_BYTES
        );
        assert_eq!(envelope.reserved_bytes(), 0);
    }

    #[test]
    fn stats_scan_resources_job_panic_releases_grant() {
        let envelope = MemoryBudget::from_sensed(Some(CACHE_BYTES));
        let executor = StatsScanExecutor::new(envelope.clone(), &bounds(1)).unwrap();
        let completion = executor
            .try_submit::<()>(|_grant| panic!("injected scan panic"))
            .expect("first scan admitted");
        assert!(matches!(
            futures_lite::future::block_on(completion),
            Err(StatsScanFailure::Panicked)
        ));
        assert_eq!(envelope.reserved_bytes(), 0);
        let completion = executor
            .try_submit(|grant| grant.bytes())
            .expect("worker recovered");
        assert_eq!(
            futures_lite::future::block_on(completion).unwrap(),
            CACHE_BYTES
        );
        assert_eq!(envelope.reserved_bytes(), 0);
    }
}
