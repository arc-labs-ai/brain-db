//! Backfill worker — run lifecycle under owner faults, cancellation and
//! degenerate requests.
//!
//! Guarantees this file proves, each read back from the worker's published
//! progress and the owner's recorded calls rather than from a cycle's return
//! value:
//!
//! - **Queue liveness.** A run whose owner refuses forever still ends, so the
//!   next submitted request is promoted (row 7).
//! - **Cancel then restart.** A request id resubmitted after a cancel and
//!   before the cancelled run is finalised is honoured, not dropped (row 9).
//! - **Space deleted mid-run.** An owner answering "no such space" moves the
//!   run on to the next placement, keeps the counts already made and ends with
//!   `running: false` (row 18).
//! - **Degenerate requests.** An inverted id range, a range starting at id 0
//!   and an empty extractor list each finalise with the right counts, never
//!   wedge the queue, and the id-0 range has no off-by-one (row 22).
//!
//! The owner is scripted: each space holds a fixed list of memory ids and
//! every visit reports one completed pair per requested extractor.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use brain_core::{BackfillRange, BackfillRequest, ExtractorId, MemoryId, NamespaceId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::{BackfillPairs, BackfillVisit};
use brain_ops::RealWriterHandle;
use brain_workers::test_support::{executor_over, provision_placements, shard_parts};
use brain_workers::workers::backfill::{
    BackfillNext, BackfillOwner, BackfillStep, BackfillWorker, MAX_ATTEMPTS_PER_ITEM,
};
use brain_workers::{Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct NopDispatcher;
impl Dispatcher for NopDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

/// One owner call as the scripted owner received it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Call {
    space: SpaceId,
    after: Option<MemoryId>,
    last: MemoryId,
    extractors: Vec<u32>,
}

/// An owner over fixed per-space memory lists.
///
/// - `refuse`: a `(space, extractor list)` pair the owner refuses on every
///   call, forever.
/// - `defer_first`: the number of initial calls each space defers.
/// - `vanish_after`: a space that answers `Finished` (deleted) once it has been
///   visited this many times.
#[derive(Default)]
struct ScriptedOwner {
    memories: HashMap<SpaceId, Vec<u128>>,
    refuse: RefCell<HashSet<(SpaceId, Vec<u32>)>>,
    vanish_after: RefCell<HashMap<SpaceId, usize>>,
    defer_first: RefCell<HashMap<SpaceId, usize>>,
    visits: RefCell<HashMap<SpaceId, usize>>,
    calls: RefCell<Vec<Call>>,
}

impl ScriptedOwner {
    fn calls(&self) -> Vec<Call> {
        self.calls.borrow().clone()
    }
}

impl BackfillOwner for ScriptedOwner {
    fn backfill_next(
        &self,
        _namespace: NamespaceId,
        space: SpaceId,
        step: BackfillStep,
    ) -> Pin<Box<dyn Future<Output = Result<BackfillNext, WorkerError>> + '_>> {
        Box::pin(async move {
            self.calls.borrow_mut().push(Call {
                space,
                after: step.after,
                last: step.last,
                extractors: step.extractor_ids.clone(),
            });
            if let Some(remaining) = self.defer_first.borrow_mut().get_mut(&space) {
                if *remaining > 0 {
                    *remaining -= 1;
                    return Ok(BackfillNext::Deferred);
                }
            }
            if self
                .refuse
                .borrow()
                .contains(&(space, step.extractor_ids.clone()))
            {
                return Err(WorkerError::Ops("owner refuses this space".into()));
            }
            let visits = {
                let mut visits = self.visits.borrow_mut();
                let seen = visits.entry(space).or_default();
                *seen += 1;
                *seen
            };
            if self
                .vanish_after
                .borrow()
                .get(&space)
                .is_some_and(|&after| visits > after)
            {
                return Ok(BackfillNext::Finished);
            }
            let candidate = self
                .memories
                .get(&space)
                .into_iter()
                .flatten()
                .map(|&raw| MemoryId::from_raw(raw))
                .find(|&id| step.after.is_none_or(|after| id > after) && id <= step.last);
            let Some(memory_id) = candidate else {
                return Ok(BackfillNext::Finished);
            };
            Ok(BackfillNext::Visit(BackfillVisit {
                memory_id,
                pairs: BackfillPairs {
                    completed: step.extractor_ids.len() as u64,
                    failed: 0,
                    skipped: 0,
                },
                writes: true,
            }))
        })
    }
}

fn space(id: u8) -> SpaceId {
    SpaceId::from([id; 16])
}

struct Fixture {
    ctx: WorkerContext,
    owner: Rc<ScriptedOwner>,
    writer: Arc<RealWriterHandle>,
}

impl Fixture {
    /// Two provisioned spaces: space 1 holds memories 1..=3, space 2 holds
    /// 4..=6. `extra` adds ids to space 1.
    fn new(root: &std::path::Path, extra: &[u128]) -> Self {
        let parts = shard_parts(root);
        provision_placements!(root, &parts.stores, [1u8, 2u8]);
        let writer = Arc::new(RealWriterHandle::new(
            parts.stores.clone(),
            parts.hnsw_writer,
        ));
        let executor = executor_over(
            &parts.stores,
            parts.index,
            Arc::new(NopDispatcher),
            writer.clone(),
        );
        let mut first: Vec<u128> = extra.to_vec();
        first.extend([1, 2, 3]);
        first.sort_unstable();
        let owner = Rc::new(ScriptedOwner {
            memories: HashMap::from([(space(1), first), (space(2), vec![4, 5, 6])]),
            ..ScriptedOwner::default()
        });
        Self {
            ctx: WorkerContext {
                ops: Rc::new(
                    brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor),
                ),
                shutdown: Arc::new(AtomicBool::new(false)),
            },
            owner,
            writer,
        }
    }

    fn worker(&self, batch: usize) -> BackfillWorker {
        BackfillWorker::new(self.writer.clone(), self.owner.clone()).with_config(WorkerConfig {
            batch_size: batch,
            ..WorkerConfig::defaults_for(WorkerKind::Backfill)
        })
    }

    /// Run `cycles` cycles, keeping each cycle's result.
    async fn cycles(
        &self,
        worker: &BackfillWorker,
        cycles: usize,
    ) -> Vec<Result<usize, WorkerError>> {
        let mut out = Vec::with_capacity(cycles);
        for _ in 0..cycles {
            out.push(worker.run_cycle(&self.ctx).await);
        }
        out
    }

    /// Cycle until the worker reports no run in flight.
    async fn finish(&self, worker: &BackfillWorker) {
        for _ in 0..32 {
            worker.run_cycle(&self.ctx).await.unwrap();
            if !worker.progress().running {
                return;
            }
        }
        panic!("backfill did not finish");
    }
}

fn all(extractors: &[u32]) -> BackfillRequest {
    BackfillRequest::new(
        BackfillRange::All,
        extractors.iter().map(|&id| ExtractorId(id)).collect(),
    )
}

fn by_id(start: u128, end: u128, extractors: &[u32]) -> BackfillRequest {
    BackfillRequest::new(
        BackfillRange::ById {
            start: MemoryId::from_raw(start),
            end: MemoryId::from_raw(end),
        },
        extractors.iter().map(|&id| ExtractorId(id)).collect(),
    )
}

fn glommio_run<F, Fut, T>(f: F) -> T
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = T> + 'static,
    T: Send + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .name("deep-backfill-test")
        .spawn(move || async move { f().await })
        .expect("spawn glommio test executor")
        .join()
        .expect("test executor join")
}

#[test]
fn deferred_space_resumes_at_the_same_cursor_and_owner_faults_still_count() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::new(dir.path(), &[]);
        fixture.owner.defer_first.borrow_mut().insert(space(1), 2);
        let worker = fixture.worker(4);
        let request = worker.submit(by_id(1, 3, &[1]));

        for expected_calls in 1..=2 {
            assert_eq!(worker.run_cycle(&fixture.ctx).await.unwrap(), 0);
            assert_eq!(fixture.owner.calls().len(), expected_calls);
            let progress = worker.progress();
            assert!(progress.running);
            assert_eq!(progress.completed, 0);
            assert_eq!(progress.failed, 0);
        }

        fixture.finish(&worker).await;
        let calls = fixture.owner.calls();
        assert_eq!(calls[0], calls[2]);
        assert_eq!(calls[1], calls[2]);
        assert_eq!(calls[2].space, space(1));
        let progress = worker.progress();
        assert_eq!(progress.request_id, Some(request));
        assert_eq!(progress.completed, 3);
        assert_eq!(
            progress.last_processed_memory_id,
            Some(MemoryId::from_raw(3))
        );
        assert_eq!(progress.failed, 0);
        assert!(!progress.running);

        fixture
            .owner
            .refuse
            .borrow_mut()
            .insert((space(1), vec![2]));
        let request = worker.submit(by_id(1, 3, &[2]));
        for _ in 0..MAX_ATTEMPTS_PER_ITEM {
            assert!(worker.run_cycle(&fixture.ctx).await.is_err());
            assert!(worker.progress().running);
            assert_eq!(worker.progress().failed, 0);
        }
        assert!(worker.run_cycle(&fixture.ctx).await.is_err());
        let progress = worker.progress();
        assert_eq!(progress.request_id, Some(request));
        assert_eq!(progress.completed, 0);
        assert_eq!(progress.failed, 1);
        assert!(!progress.running);
        assert_eq!(
            fixture.owner.calls().len() - calls.len(),
            MAX_ATTEMPTS_PER_ITEM as usize + 1,
        );
    });
}

// ---------------------------------------------------------------------------
// Queue liveness under a permanently refusing owner.
// ---------------------------------------------------------------------------

mod owner_faults {
    use super::*;

    #[test]
    fn a_run_whose_owner_refuses_forever_ends_and_the_next_request_runs() {
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[]);
            fixture
                .owner
                .refuse
                .borrow_mut()
                .insert((space(1), vec![1]));
            let worker = fixture.worker(4);
            let stuck = worker.submit(all(&[1]));
            let next = worker.submit(all(&[2]));
            assert_ne!(stuck, next);

            let results = fixture.cycles(&worker, 48).await;
            assert!(
                results.iter().any(Result::is_err),
                "the refusal is surfaced by the cycles it fails",
            );

            // Read back: the second request reached the owner and finished.
            let calls = fixture.owner.calls();
            assert!(
                calls.iter().any(|call| call.extractors == [2]),
                "the queued request was never promoted: {} calls, all for the stuck run",
                calls.len(),
            );
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(next));
            assert!(!progress.running);
            assert_eq!(progress.completed, 6, "one pair for each of six memories");
        });
    }

    #[test]
    fn a_refusal_leaves_the_run_current_with_its_counts_and_reports_running() {
        // The half of row 7 that holds today: the refused run is not lost or
        // recounted while it is current.
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[]);
            fixture
                .owner
                .refuse
                .borrow_mut()
                .insert((space(1), vec![1]));
            let worker = fixture.worker(4);
            let id = worker.submit(all(&[1]));
            for result in fixture.cycles(&worker, 3).await {
                assert!(result.is_err(), "every visit to space 1 is refused");
            }
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(id));
            assert!(progress.running);
            assert_eq!(progress.completed, 0);
            assert_eq!(progress.last_processed_memory_id, None);
        });
    }
}

// ---------------------------------------------------------------------------
// Cancel, then resubmit the same id.
// ---------------------------------------------------------------------------

mod cancel_and_resubmit {
    use super::*;

    #[test]
    fn a_resubmit_before_the_cancel_is_finalised_still_runs_the_request() {
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[]);
            let worker = fixture.worker(1);
            let request = all(&[1]);
            let id = worker.submit(request.clone());
            assert_eq!(
                worker.run_cycle(&fixture.ctx).await.unwrap(),
                0,
                "discovery"
            );
            assert_eq!(worker.run_cycle(&fixture.ctx).await.unwrap(), 1);
            assert!(worker.progress().running);

            assert!(worker.cancel(id), "the in-flight run was flagged");
            assert_eq!(worker.submit(request), id, "the call returns the id");
            let calls_at_cancel = fixture.owner.calls().len();

            fixture.finish(&worker).await;
            // The resubmitted run starts from the beginning of the range (the
            // scripted owner keeps no checkpoints) and visits all six.
            for _ in 0..32 {
                if fixture.owner.calls().len() > calls_at_cancel && !worker.progress().running {
                    break;
                }
                worker.run_cycle(&fixture.ctx).await.unwrap();
            }
            assert!(
                fixture.owner.calls().len() > calls_at_cancel,
                "the resubmitted request never reached the owner",
            );
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(id));
            assert!(!progress.running);
            assert_eq!(progress.completed, 6);
        });
    }

    #[test]
    fn a_resubmit_after_the_cancel_is_finalised_runs_again() {
        // The supported order: cancel, a cycle finalises it, then resubmit.
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[]);
            let worker = fixture.worker(1);
            let request = all(&[1]);
            let id = worker.submit(request.clone());
            fixture.cycles(&worker, 2).await;
            assert!(worker.cancel(id));
            assert_eq!(worker.run_cycle(&fixture.ctx).await.unwrap(), 0);
            let cancelled = worker.progress();
            assert!(!cancelled.running);
            assert_eq!(cancelled.completed, 1, "the counts made before the cancel");

            worker.submit(request);
            fixture.finish(&worker).await;
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(id));
            assert_eq!(progress.completed, 6);
            assert_eq!(
                progress.last_processed_memory_id,
                Some(MemoryId::from_raw(6))
            );
        });
    }
}

// ---------------------------------------------------------------------------
// A space deleted mid-run.
// ---------------------------------------------------------------------------

mod space_deleted_mid_run {
    use super::*;

    #[test]
    fn a_space_deleted_mid_run_moves_on_to_the_next_placement_and_keeps_its_counts() {
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[]);
            // Space 1 answers its first visit, then is purged.
            fixture.owner.vanish_after.borrow_mut().insert(space(1), 1);
            let worker = fixture.worker(2);
            let id = worker.submit(all(&[1, 2]));
            fixture.finish(&worker).await;

            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(id));
            assert!(!progress.running);
            // Memory 1 of space 1 (two pairs) plus memories 4..=6 of space 2.
            assert_eq!(progress.completed, 2 + 3 * 2);
            assert_eq!(progress.failed, 0);
            assert_eq!(
                progress.last_processed_memory_id,
                Some(MemoryId::from_raw(6))
            );

            let calls = fixture.owner.calls();
            let first_space_calls = calls.iter().filter(|c| c.space == space(1)).count();
            assert_eq!(
                first_space_calls, 2,
                "one visit, then the answer that the space is gone; never asked again",
            );
            let second: Vec<_> = calls
                .iter()
                .filter(|c| c.space == space(2))
                .map(|c| c.after)
                .collect();
            assert_eq!(
                second,
                vec![
                    None,
                    Some(MemoryId::from_raw(4)),
                    Some(MemoryId::from_raw(5)),
                    Some(MemoryId::from_raw(6)),
                ],
                "the next space starts at the range's own lower bound, not the purged space's cursor",
            );
        });
    }
}

// ---------------------------------------------------------------------------
// Degenerate requests.
// ---------------------------------------------------------------------------

mod degenerate_requests {
    use super::*;

    #[test]
    fn an_inverted_range_finalises_with_zero_counts_and_the_next_request_runs() {
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[]);
            let worker = fixture.worker(4);
            let inverted = worker.submit(by_id(5, 2, &[1]));
            let next = worker.submit(all(&[1]));

            assert_eq!(worker.run_cycle(&fixture.ctx).await.unwrap(), 0);
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(inverted));
            assert!(!progress.running);
            assert_eq!(progress.completed, 0);
            assert_eq!(progress.last_processed_memory_id, None);
            assert!(fixture.owner.calls().is_empty(), "no owner visit");

            fixture.finish(&worker).await;
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(next));
            assert_eq!(progress.completed, 6);
        });
    }

    #[test]
    fn an_empty_extractor_list_finalises_with_zero_counts_and_the_next_request_runs() {
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[]);
            let worker = fixture.worker(4);
            let empty = worker.submit(all(&[]));
            let next = worker.submit(all(&[3]));

            assert_eq!(worker.run_cycle(&fixture.ctx).await.unwrap(), 0);
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(empty));
            assert!(!progress.running);
            assert_eq!(progress.completed, 0);
            assert!(fixture.owner.calls().is_empty(), "no owner visit");

            fixture.finish(&worker).await;
            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(next));
            assert_eq!(progress.completed, 6);
            assert!(fixture
                .owner
                .calls()
                .iter()
                .all(|call| call.extractors == [3]));
        });
    }

    #[test]
    fn a_range_starting_at_id_zero_visits_memory_zero_with_no_lower_bound() {
        glommio_run(|| async {
            let dir = tempfile::tempdir().unwrap();
            let fixture = Fixture::new(dir.path(), &[0]);
            let worker = fixture.worker(8);
            let id = worker.submit(by_id(0, 2, &[1]));
            fixture.finish(&worker).await;

            let progress = worker.progress();
            assert_eq!(progress.request_id, Some(id));
            assert!(!progress.running);
            assert_eq!(progress.completed, 3, "memories 0, 1 and 2");
            assert_eq!(
                progress.last_processed_memory_id,
                Some(MemoryId::from_raw(2))
            );
            let calls = fixture.owner.calls();
            let first = calls.first().expect("the owner was visited");
            assert_eq!(first.space, space(1));
            assert_eq!(first.after, None, "start 0 has no exclusive lower bound");
            assert_eq!(first.last, MemoryId::from_raw(2), "the end is inclusive");
            assert!(
                calls
                    .iter()
                    .filter(|c| c.space == space(2))
                    .all(|c| c.after.is_none()),
                "space 2 holds nothing in range and is visited from the lower bound",
            );
        });
    }
}
