//! Backfill worker.
//!
//! Admin-triggered worker that scans a memory range and checkpoints
//! each memory and extractor pair.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{
    BackfillId, BackfillProgress, BackfillRange, BackfillRequest, MemoryId, NamespaceId, SpaceId,
};
use brain_metadata::BackfillVisit;
pub use brain_metadata::{
    BACKFILL_WORKER_ID as WORKER_ID, MAX_BACKFILL_ATTEMPTS as MAX_ATTEMPTS_PER_ITEM,
};
use brain_ops::RealWriterHandle;
use brain_storage::wal::payload::BackfillMode;
use parking_lot::Mutex;

use super::placements::{self, Cursor};
use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// Visit the next memory after an exclusive lower bound and through an inclusive upper bound.
pub struct BackfillStep {
    pub after: Option<MemoryId>,
    pub last: MemoryId,
    pub extractor_ids: Vec<u32>,
    pub mode: BackfillMode,
}

/// Outcome of stepping through a space during backfill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackfillNext {
    /// The next memory was visited and its extractor pairs were accounted for.
    Visit(BackfillVisit),
    /// No memories remain within the range, or the space is gone or retiring.
    Finished,
    /// The space cannot admit maintenance until a later cycle.
    Deferred,
}

pub trait BackfillOwner {
    fn backfill_next(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        step: BackfillStep,
    ) -> Pin<Box<dyn Future<Output = Result<BackfillNext, WorkerError>> + '_>>;
}

pub struct BackfillWorker {
    writer: Arc<RealWriterHandle>,
    owner: Rc<dyn BackfillOwner>,
    config: WorkerConfig,
    state: Arc<BackfillState>,
}

#[derive(Default)]
struct BackfillState {
    pending: Mutex<VecDeque<BackfillRequest>>,
    current: Mutex<Option<RunningBackfill>>,
    last_progress: Mutex<BackfillProgress>,
}

struct RunningBackfill {
    request: BackfillRequest,
    placement: Option<Cursor>,
    active: Option<(NamespaceId, SpaceId, Option<MemoryId>)>,
    last_processed: Option<MemoryId>,
    completed: u64,
    failed: u64,
    skipped_already_completed: u64,
    consecutive_faults: u32,
    cancelled: bool,
}

impl RunningBackfill {
    /// A run ends after more than `MAX_ATTEMPTS_PER_ITEM` consecutive step faults.
    /// It counts one failed item and the next queued request runs on the next cycle.
    fn record_fault(&mut self) -> bool {
        self.consecutive_faults += 1;
        if self.consecutive_faults > MAX_ATTEMPTS_PER_ITEM {
            self.failed += 1;
            return true;
        }
        false
    }
}

impl BackfillWorker {
    #[must_use]
    pub fn new(writer: Arc<RealWriterHandle>, owner: Rc<dyn BackfillOwner>) -> Self {
        Self {
            writer,
            owner,
            config: WorkerConfig::defaults_for(WorkerKind::Backfill),
            state: Arc::new(BackfillState::default()),
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    /// Submit a backfill request. Returns the request id. The
    /// worker picks it up on its next tick.
    ///
    /// Submitting an id that is queued or running without cancellation
    /// returns the id without adding another request. A resubmission
    /// after cancellation queues a fresh pass that resumes from durable
    /// checkpoints once the current run finalises.
    pub fn submit(&self, request: BackfillRequest) -> BackfillId {
        let id = request.request_id;
        // Lock order matches `dequeue_if_idle` (current before pending)
        // so the two can never deadlock.
        let current = self.state.current.lock();
        let mut pending = self.state.pending.lock();
        let already_present = current
            .as_ref()
            .is_some_and(|r| r.request.request_id == id && !r.cancelled)
            || pending.iter().any(|r| r.request_id == id);
        if !already_present {
            pending.push_back(request);
        }
        id
    }

    /// Cancel the request matching `request_id`. Returns `true` if the
    /// cancel took effect on this shard — either the in-flight run's
    /// cancel flag was flipped, or a not-yet-started run was removed
    /// from the pending queue — and `false` if no such request is
    /// known here.
    ///
    /// A `DELETE` issued before the worker's next tick lands while the
    /// run is still only pending; dropping it from the queue there
    /// stops it from ever being promoted and executed. Cancelling a
    /// pending run is not a durable veto: it removes the queued request
    /// but records no permanent block, so a later re-submit of the same
    /// id is honoured (resuming from checkpoints, as after an in-flight
    /// cancel).
    pub fn cancel(&self, request_id: BackfillId) -> bool {
        // Lock order matches `dequeue_if_idle`/`submit` (current before
        // pending).
        let mut current = self.state.current.lock();
        let mut acted = false;
        if let Some(running) = current.as_mut() {
            if running.request.request_id == request_id {
                running.cancelled = true;
                acted = true;
            }
        }
        let mut pending = self.state.pending.lock();
        let before = pending.len();
        pending.retain(|req| req.request_id != request_id);
        if pending.len() != before {
            acted = true;
        }
        acted
    }

    /// Snapshot of the worker's progress on the most-recent run.
    #[must_use]
    pub fn progress(&self) -> BackfillProgress {
        self.state.last_progress.lock().clone()
    }

    /// Dequeue the next request if no run is in flight.
    fn dequeue_if_idle(&self) -> Option<BackfillRequest> {
        let mut current = self.state.current.lock();
        if current.is_some() {
            return None;
        }
        let mut pending = self.state.pending.lock();
        let req = pending.pop_front()?;
        *current = Some(RunningBackfill {
            request: req.clone(),
            placement: None,
            active: None,
            last_processed: None,
            completed: 0,
            failed: 0,
            skipped_already_completed: 0,
            consecutive_faults: 0,
            cancelled: false,
        });
        Some(req)
    }

    /// Process up to `cfg.batch_size` items from the in-flight
    /// request. Returns the number of items advanced (matches the
    /// `Worker::run_cycle` contract).
    async fn drive_one_batch(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        // Acquire current run (or dequeue a new one). Clone the request out
        // and drop the `current` guard *before* calling `dequeue_if_idle` —
        // the guard must not be held across that call, which re-locks
        // `current` (parking_lot mutexes are non-reentrant, so holding it
        // across the match would deadlock).
        let existing = self
            .state
            .current
            .lock()
            .as_ref()
            .map(|r| r.request.clone());
        let req = match existing {
            Some(r) => r,
            None => match self.dequeue_if_idle() {
                Some(r) => r,
                None => return Ok(0),
            },
        };

        let result = self.visit_batch(ctx, &req).await;
        let should_finalise = self.state.current.lock().as_mut().is_some_and(|run| {
            let exhausted = result.is_err() && run.record_fault();
            run.cancelled || exhausted
        });
        if should_finalise {
            self.finalise_run();
        }
        self.publish_progress();
        result
    }

    async fn visit_batch(
        &self,
        ctx: &WorkerContext,
        req: &BackfillRequest,
    ) -> Result<usize, WorkerError> {
        let (after, last) = match req.memory_range {
            BackfillRange::All => (None, MemoryId::from_raw(u128::MAX)),
            BackfillRange::ById { start, end } if start <= end => {
                (start.raw().checked_sub(1).map(MemoryId::from_raw), end)
            }
            BackfillRange::ById { .. } => {
                self.finalise_run();
                return Ok(0);
            }
        };
        if req.extractor_ids.is_empty() {
            self.finalise_run();
            return Ok(0);
        }
        let mode = if req.dry_run {
            BackfillMode::DryRun
        } else {
            BackfillMode::Live
        };
        let mut items_processed = 0;
        let started = Instant::now();

        for _ in 0..self.config.batch_size {
            if ctx.is_shutdown()
                || started.elapsed() >= self.config.max_runtime
                || items_processed >= self.config.batch_size
            {
                break;
            }
            let (placement, active) = {
                let current = self.state.current.lock();
                let run = current.as_ref().expect("backfill run is active");
                if run.cancelled {
                    break;
                }
                (run.placement, run.active)
            };
            if let Some((namespace, space, previous)) = active {
                let step = BackfillStep {
                    after: previous.or(after),
                    last,
                    extractor_ids: req.extractor_ids.iter().map(|id| id.raw()).collect(),
                    mode,
                };
                let next = self.owner.backfill_next(namespace, space, step).await?;
                let mut current = self.state.current.lock();
                let run = current.as_mut().expect("backfill run is active");
                match next {
                    BackfillNext::Visit(visit) => {
                        run.completed += visit.pairs.completed;
                        run.failed += visit.pairs.failed;
                        run.skipped_already_completed += visit.pairs.skipped;
                        run.active = Some((namespace, space, Some(visit.memory_id)));
                        run.last_processed = Some(visit.memory_id);
                        items_processed +=
                            (visit.pairs.completed + visit.pairs.failed + visit.pairs.skipped)
                                as usize;
                    }
                    BackfillNext::Finished => run.active = None,
                    BackfillNext::Deferred => break,
                }
                run.consecutive_faults = 0;
            } else {
                let stores = ctx.ops.executor.stores.clone();
                let visit = self
                    .writer
                    .run_frame_reclaim_job(move || placements::discover(&stores, placement))
                    .await
                    .map_err(|error| WorkerError::Ops(format!("backfill discovery: {error}")))?;
                let Some(visit) = visit else {
                    self.finalise_run();
                    break;
                };
                let resume = visit.resume();
                let active = visit
                    .target()?
                    .map(|space| (resume.namespace(), space, None));
                let mut current = self.state.current.lock();
                let run = current.as_mut().expect("backfill run is active");
                run.consecutive_faults = 0;
                run.placement = Some(resume);
                run.active = active;
            }
            futures_lite::future::yield_now().await;
        }
        Ok(items_processed)
    }

    fn finalise_run(&self) {
        let mut current = self.state.current.lock();
        if let Some(r) = current.take() {
            *self.state.last_progress.lock() = BackfillProgress {
                request_id: Some(r.request.request_id),
                completed: r.completed,
                failed: r.failed,
                skipped_already_completed: r.skipped_already_completed,
                last_processed_memory_id: r.last_processed,
                running: false,
                eta: None,
            };
        }
    }

    fn publish_progress(&self) {
        let current = self.state.current.lock();
        if let Some(r) = current.as_ref() {
            *self.state.last_progress.lock() = BackfillProgress {
                request_id: Some(r.request.request_id),
                completed: r.completed,
                failed: r.failed,
                skipped_already_completed: r.skipped_already_completed,
                last_processed_memory_id: r.last_processed,
                running: true,
                eta: None,
            };
        }
    }
}

/// Bridge the worker's inherent submit/cancel/progress onto the
/// `brain-planner` control trait so the dispatch path can drive it
/// through `ExecutorContext::backfill_handle` without a back-dependency
/// on this crate.
impl brain_planner::BackfillControl for BackfillWorker {
    fn submit(&self, request: BackfillRequest) -> BackfillId {
        BackfillWorker::submit(self, request)
    }
    fn cancel(&self, request_id: BackfillId) -> bool {
        BackfillWorker::cancel(self, request_id)
    }
    fn progress(&self) -> BackfillProgress {
        BackfillWorker::progress(self)
    }
}

impl Worker for BackfillWorker {
    fn name(&self) -> &'static str {
        WorkerKind::Backfill.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::Backfill
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(self.drive_one_batch(ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::ExtractorId;
    use brain_metadata::BackfillPairs;
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::AtomicBool;

    struct UnusedEmbedder;

    impl brain_embed::Dispatcher for UnusedEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            panic!("backfill worker must not embed")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            panic!("backfill worker must not embed")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    #[derive(Default)]
    struct FakeOwner {
        calls: RefCell<Vec<(SpaceId, Option<MemoryId>)>>,
        refuse_once: Cell<bool>,
        refuse_always: Cell<bool>,
        before_reply: RefCell<Option<Box<dyn FnOnce()>>>,
    }

    impl BackfillOwner for FakeOwner {
        fn backfill_next(
            &self,
            _: NamespaceId,
            space: SpaceId,
            step: BackfillStep,
        ) -> Pin<Box<dyn Future<Output = Result<BackfillNext, WorkerError>> + '_>> {
            Box::pin(async move {
                self.calls.borrow_mut().push((space, step.after));
                assert_eq!(step.extractor_ids, [1, 2]);
                assert_eq!(step.mode, BackfillMode::DryRun);
                let ids = if space == SpaceId::from([1; 16]) {
                    [9, 10, 11]
                } else {
                    [10, 12, 13]
                };
                let candidate = ids
                    .into_iter()
                    .map(MemoryId::from_raw)
                    .find(|&id| step.after.is_none_or(|after| id > after) && id <= step.last);
                if self.refuse_always.get()
                    || (candidate == Some(MemoryId::from_raw(11))
                        && self.refuse_once.replace(false))
                {
                    return Err(WorkerError::Ops("owner refused backfill".into()));
                }
                if let Some(callback) = self.before_reply.borrow_mut().take() {
                    callback();
                }
                let Some(memory_id) = candidate else {
                    return Ok(BackfillNext::Finished);
                };
                Ok(BackfillNext::Visit(BackfillVisit {
                    memory_id,
                    pairs: match memory_id.raw() {
                        10 => BackfillPairs {
                            completed: 1,
                            skipped: 1,
                            failed: 0,
                        },
                        _ => BackfillPairs {
                            completed: 1,
                            skipped: 0,
                            failed: 1,
                        },
                    },
                    writes: true,
                }))
            })
        }
    }

    fn fixture(
        root: &std::path::Path,
        spaces: impl IntoIterator<Item = u8>,
    ) -> (BackfillWorker, WorkerContext, Rc<FakeOwner>) {
        let parts = crate::test_support::shard_parts(root);
        crate::test_support::provision_placements(root, &parts.stores, spaces);
        let writer = Arc::new(RealWriterHandle::new(
            parts.stores.clone(),
            parts.hnsw_writer,
        ));
        let executor = crate::test_support::executor_over(
            &parts.stores,
            parts.index,
            Arc::new(UnusedEmbedder),
            writer.clone(),
        );
        let ctx = WorkerContext {
            ops: Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        let owner = Rc::new(FakeOwner::default());
        (BackfillWorker::new(writer, owner.clone()), ctx, owner)
    }

    #[test]
    fn submit_enqueues_request_idempotently() {
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let req = BackfillRequest::new(BackfillRange::All, vec![ExtractorId(1)]);
        let id = req.request_id;
        let got = w.submit(req);
        assert_eq!(got, id);
        assert_eq!(w.state.pending.lock().len(), 1);
    }

    #[test]
    fn cancel_unknown_request_is_noop() {
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let unknown = BackfillId::new();
        assert!(!w.cancel(unknown));
    }

    #[test]
    fn cancel_removes_pending_run_before_first_tick() {
        // A DELETE issued before the worker's next tick must drop the
        // still-pending run so it never starts.
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let req = BackfillRequest::new(BackfillRange::All, vec![ExtractorId(1)]);
        let id = w.submit(req);
        assert_eq!(w.state.pending.lock().len(), 1);

        assert!(w.cancel(id), "cancel of a pending run reports it acted");
        assert_eq!(
            w.state.pending.lock().len(),
            0,
            "the pending run is dropped from the queue"
        );

        // Promotion finds nothing to run.
        assert!(w.dequeue_if_idle().is_none());
        assert!(w.state.current.lock().is_none());
    }

    #[test]
    fn cancel_pending_leaves_other_runs_queued() {
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let keep = w.submit(BackfillRequest::new(
            BackfillRange::All,
            vec![ExtractorId(1)],
        ));
        let drop_id = w.submit(BackfillRequest::new(
            BackfillRange::All,
            vec![ExtractorId(2)],
        ));
        assert_eq!(w.state.pending.lock().len(), 2);

        assert!(w.cancel(drop_id));
        let pending = w.state.pending.lock();
        assert_eq!(pending.len(), 1, "only the cancelled run is removed");
        assert_eq!(pending.front().map(|r| r.request_id), Some(keep));
    }

    #[test]
    fn cancel_pending_does_not_block_resubmit() {
        // Cancelling a pending run records no durable veto: the same id
        // can be re-submitted afterwards.
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let req = BackfillRequest::new(BackfillRange::All, vec![ExtractorId(1)]);
        let id = req.request_id;
        w.submit(req.clone());
        assert!(w.cancel(id));
        assert_eq!(w.state.pending.lock().len(), 0);

        w.submit(req);
        assert_eq!(
            w.state.pending.lock().len(),
            1,
            "the same id can be re-queued after a pending cancel"
        );
    }

    #[test]
    fn submit_is_idempotent_by_request_id_while_pending() {
        // Submitting the same BackfillId twice while it is still queued
        // is a harmless no-op — the fan-out to every shard is safe to
        // retry.
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let req = BackfillRequest::new(BackfillRange::All, vec![ExtractorId(1)]);
        let id = req.request_id;
        let first = w.submit(req.clone());
        let second = w.submit(req);
        assert_eq!(first, id);
        assert_eq!(second, id);
        assert_eq!(
            w.state.pending.lock().len(),
            1,
            "the duplicate submit did not enqueue a second copy"
        );
    }

    #[test]
    fn submit_distinct_ids_both_queue() {
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let a = w.submit(BackfillRequest::new(
            BackfillRange::All,
            vec![ExtractorId(1)],
        ));
        let b = w.submit(BackfillRequest::new(
            BackfillRange::All,
            vec![ExtractorId(2)],
        ));
        assert_ne!(a, b);
        assert_eq!(w.state.pending.lock().len(), 2);
    }

    #[test]
    fn submit_while_running_same_id_is_noop() {
        // A run already promoted to `current` must not be re-queued by a
        // duplicate submit of its id.
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let req = BackfillRequest::new(BackfillRange::All, vec![ExtractorId(1)]);
        w.submit(req.clone());
        // Promote it to the in-flight slot.
        assert!(w.dequeue_if_idle().is_some());
        assert!(w.state.current.lock().is_some());
        assert_eq!(w.state.pending.lock().len(), 0);

        // Re-submitting the in-flight id does nothing.
        w.submit(req);
        assert_eq!(
            w.state.pending.lock().len(),
            0,
            "an in-flight id is not re-queued"
        );
    }

    #[test]
    fn progress_starts_idle() {
        let root = tempfile::tempdir().unwrap();
        let (w, _, _) = fixture(root.path(), []);
        let p = w.progress();
        assert!(!p.running);
        assert_eq!(p.completed, 0);
    }

    fn dry_run_request() -> BackfillRequest {
        BackfillRequest::new(
            BackfillRange::ById {
                start: MemoryId::from_raw(10),
                end: MemoryId::from_raw(12),
            },
            vec![ExtractorId(1), ExtractorId(2)],
        )
        .dry_run()
    }

    #[tokio::test]
    async fn backfill_retries_refused_visit_without_recounting() {
        let root = tempfile::tempdir().unwrap();
        let (worker, ctx, owner) = fixture(root.path(), [1, 2]);
        owner.refuse_once.set(true);
        worker.submit(dry_run_request());
        assert!(matches!(
            worker.run_cycle(&ctx).await,
            Err(WorkerError::Ops(message)) if message == "owner refused backfill"
        ));
        let progress = worker.progress();
        assert!(progress.running);
        assert_eq!(progress.completed, 1);
        assert_eq!(progress.skipped_already_completed, 1);
        assert_eq!(
            progress.last_processed_memory_id,
            Some(MemoryId::from_raw(10))
        );

        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 6);
        let progress = worker.progress();
        assert!(!progress.running);
        assert_eq!(progress.completed, 4);
        assert_eq!(progress.failed, 2);
        assert_eq!(progress.skipped_already_completed, 2);
        assert_eq!(
            progress.last_processed_memory_id,
            Some(MemoryId::from_raw(12))
        );
        let expected = [(1, 9), (1, 10), (1, 10), (1, 11), (2, 9), (2, 10), (2, 12)]
            .map(|(space, after)| (SpaceId::from([space; 16]), Some(MemoryId::from_raw(after))));
        assert_eq!(owner.calls.borrow().as_slice(), &expected);
    }

    #[tokio::test]
    async fn backfill_owner_faults_end_run_at_attempt_cap() {
        let root = tempfile::tempdir().unwrap();
        let (worker, ctx, owner) = fixture(root.path(), [1]);
        owner.refuse_always.set(true);
        let stuck = worker.submit(dry_run_request());
        let next = worker.submit(dry_run_request());

        for attempt in 1..=MAX_ATTEMPTS_PER_ITEM + 1 {
            assert!(matches!(
                worker.run_cycle(&ctx).await,
                Err(WorkerError::Ops(message)) if message == "owner refused backfill"
            ));
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(stuck));
            assert_eq!(progress.running, attempt <= MAX_ATTEMPTS_PER_ITEM);
            assert_eq!(progress.failed, u64::from(attempt > MAX_ATTEMPTS_PER_ITEM));
        }
        assert_eq!(
            owner.calls.borrow().len(),
            (MAX_ATTEMPTS_PER_ITEM + 1) as usize
        );

        owner.refuse_always.set(false);
        assert!(worker.run_cycle(&ctx).await.unwrap() > 0);
        assert_eq!(worker.progress().request_id, Some(next));
    }

    #[tokio::test]
    async fn backfill_discovery_faults_end_run_at_attempt_cap() {
        let root = tempfile::tempdir().unwrap();
        let (worker, ctx, owner) = fixture(root.path(), [1]);
        let catalog = ctx.ops.executor.stores.catalog();
        let namespace = *catalog
            .snapshot()
            .keys()
            .find(|&&namespace| namespace != NamespaceId::SYSTEM)
            .unwrap();
        let control = catalog.lookup(namespace).unwrap().metadata_db();
        let backup = control.with_extension("backup");
        std::fs::rename(&control, &backup).unwrap();
        std::fs::create_dir(&control).unwrap();

        let stuck = worker.submit(dry_run_request());
        let next = worker.submit(dry_run_request());
        for attempt in 1..=MAX_ATTEMPTS_PER_ITEM + 1 {
            assert!(matches!(
                worker.run_cycle(&ctx).await,
                Err(WorkerError::Ops(message))
                    if message == "placement scan: namespace control path is not a file"
            ));
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(stuck));
            assert_eq!(progress.running, attempt <= MAX_ATTEMPTS_PER_ITEM);
            assert_eq!(progress.failed, u64::from(attempt > MAX_ATTEMPTS_PER_ITEM));
        }
        assert!(owner.calls.borrow().is_empty());

        std::fs::remove_dir(&control).unwrap();
        std::fs::rename(&backup, &control).unwrap();
        assert!(worker.run_cycle(&ctx).await.unwrap() > 0);
        assert_eq!(worker.progress().request_id, Some(next));
    }

    #[tokio::test]
    async fn backfill_cancel_during_owner_visit_finalises_in_same_cycle() {
        let root = tempfile::tempdir().unwrap();
        let (worker, ctx, owner) = fixture(root.path(), [1, 2]);
        let mut config = worker.config();
        config.batch_size = 2;
        let worker = Rc::new(worker.with_config(config));
        let id = worker.submit(dry_run_request());
        let weak = Rc::downgrade(&worker);
        *owner.before_reply.borrow_mut() = Some(Box::new(move || {
            assert!(weak.upgrade().unwrap().cancel(id));
        }));

        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 2);
        let progress = worker.progress();
        assert_eq!(progress.request_id, Some(id));
        assert!(!progress.running);
        assert_eq!(progress.completed, 1);
        assert_eq!(
            progress.last_processed_memory_id,
            Some(MemoryId::from_raw(10))
        );
        assert_eq!(owner.calls.borrow().len(), 1);
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 0);
    }
}
