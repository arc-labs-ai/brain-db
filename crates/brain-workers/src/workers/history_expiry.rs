//! Bounded physical expiry of history in active records generations.

use std::cell::Cell;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{NamespaceId, SpaceId};
use brain_ops::RealWriterHandle;

use super::placements::{self, Cursor};
use crate::{Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

/// Expires at most `budget` rows through the exact-space records owner.
pub trait HistoryExpiryOwner {
    fn expire_history(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        now: u64,
        budget: NonZeroUsize,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + '_>>;
}

/// Schedules physical history expiry independently of frame reclamation.
pub struct HistoryExpiryWorker {
    pass: HistoryExpiryPass,
    owner: Rc<dyn HistoryExpiryOwner>,
    config: WorkerConfig,
}

impl HistoryExpiryWorker {
    pub fn new(
        writer: Arc<RealWriterHandle>,
        owner: Rc<dyn HistoryExpiryOwner>,
        row_budget: NonZeroUsize,
    ) -> Self {
        Self {
            pass: HistoryExpiryPass::new(writer, row_budget),
            owner,
            config: WorkerConfig::defaults_for(WorkerKind::HistoryExpiry),
        }
    }
}

impl Worker for HistoryExpiryWorker {
    fn name(&self) -> &'static str {
        self.kind().name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::HistoryExpiry
    }

    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(
            self.pass
                .run_cycle(ctx, &self.config, |namespace, space, now, budget| {
                    self.owner.expire_history(namespace, space, now, budget)
                }),
        )
    }
}

/// Owns the durable placement scan position for one shard.
pub struct HistoryExpiryPass {
    writer: Arc<RealWriterHandle>,
    cursor: Cell<Option<Cursor>>,
    row_budget: NonZeroUsize,
}

impl HistoryExpiryPass {
    pub fn new(writer: Arc<RealWriterHandle>, row_budget: NonZeroUsize) -> Self {
        Self {
            writer,
            cursor: Cell::new(None),
            row_budget,
        }
    }

    /// Visit at most `config.batch_size` placement steps and delete at most
    /// the configured row budget. The expiry callback must acquire the exact
    /// generation's writer and hold it until its blocking transaction ends.
    pub async fn run_cycle<F, Fut>(
        &self,
        ctx: &WorkerContext,
        config: &WorkerConfig,
        mut expire: F,
    ) -> Result<usize, WorkerError>
    where
        F: FnMut(NamespaceId, SpaceId, u64, NonZeroUsize) -> Fut,
        Fut: Future<Output = Result<usize, WorkerError>>,
    {
        if !config.enabled {
            return Ok(0);
        }
        let start = Instant::now();
        let now = brain_ops::clock::now_unix_nanos();
        let mut remaining = self.row_budget.get();
        for _ in 0..config.batch_size {
            let Some(budget) = NonZeroUsize::new(remaining) else {
                break;
            };
            if ctx.is_shutdown() || start.elapsed() >= config.max_runtime {
                break;
            }
            let stores = ctx.ops.executor.stores.clone();
            let cursor = self.cursor.get();
            let visit = self
                .writer
                .run_frame_reclaim_job(move || placements::discover(&stores, cursor))
                .await
                .map_err(expiry_error)?;
            let Some(visit) = visit else {
                self.cursor.set(None);
                break;
            };
            // A failed placement is retried on the next rotation.
            let resume = visit.resume();
            self.cursor.set(Some(resume));
            if let Some(space) = visit.target()? {
                let removed = expire(resume.namespace(), space, now, budget).await?;
                remaining = remaining
                    .checked_sub(removed)
                    .ok_or_else(|| expiry_error("records owner exceeded its history row budget"))?;
            }
            futures_lite::future::yield_now().await;
        }
        Ok(self.row_budget.get() - remaining)
    }
}

fn expiry_error(error: impl std::fmt::Display) -> WorkerError {
    WorkerError::Ops(format!("history expiry: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::sync::atomic::AtomicBool;

    use crate::test_support::provision_placements;

    #[test]
    fn memories_history_expiry_discovers_idle_placements() {
        let root = tempfile::tempdir().unwrap();
        let stores = crate::test_support::shard_parts(root.path())
            .with_open_stores(1)
            .stores;
        let namespace = provision_placements(root.path(), &stores, [1, 2]);
        let other = stores.admit_namespace("other").unwrap();
        drop(stores.get(other).unwrap());
        assert_ne!(stores.last_open_namespace(), Some(namespace));

        let first = placements::discover(&stores, None).unwrap();
        let first_resume = first.resume();
        assert_eq!(first_resume.namespace(), namespace);
        assert_eq!(first.target().unwrap(), Some(SpaceId::from([1; 16])));
        let second = placements::discover(&stores, Some(first_resume)).unwrap();
        let second_resume = second.resume();
        assert_eq!(second.target().unwrap(), Some(SpaceId::from([2; 16])));
        let exhausted = placements::discover(&stores, Some(second_resume)).unwrap();
        let exhausted_resume = exhausted.resume();
        assert_eq!(exhausted_resume.namespace(), namespace);
        assert_eq!(exhausted.target().unwrap(), None);
        let empty = placements::discover(&stores, Some(exhausted_resume)).unwrap();
        let empty_resume = empty.resume();
        assert_eq!(empty_resume.namespace(), other);
        assert_eq!(empty.target().unwrap(), None);
        assert!(placements::discover(&stores, Some(empty_resume)).is_none());
    }

    struct UnusedEmbedder;

    impl brain_embed::Dispatcher for UnusedEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            panic!("history expiry must not embed")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            panic!("history expiry must not embed")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    struct FakeOwner {
        namespace: NamespaceId,
        calls: RefCell<Vec<(SpaceId, usize)>>,
        refuse_once: Cell<bool>,
    }

    impl FakeOwner {
        fn assert_calls(&self, expected: &[(u8, usize)]) {
            let expected: Vec<_> = expected
                .iter()
                .map(|&(id, budget)| (SpaceId::from([id; 16]), budget))
                .collect();
            assert_eq!(self.calls.take(), expected);
        }
    }

    impl HistoryExpiryOwner for FakeOwner {
        fn expire_history(
            &self,
            namespace: NamespaceId,
            space: SpaceId,
            _now: u64,
            budget: NonZeroUsize,
        ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + '_>> {
            Box::pin(async move {
                assert_eq!(namespace, self.namespace);
                self.calls.borrow_mut().push((space, budget.get()));
                if space == SpaceId::from([3; 16]) && self.refuse_once.replace(false) {
                    return Err(WorkerError::Ops("owner refused expiry".into()));
                }
                Ok(1)
            })
        }
    }

    #[tokio::test]
    async fn memories_history_expiry_worker() {
        let root = tempfile::tempdir().unwrap();
        let parts = crate::test_support::shard_parts(root.path());
        let namespace = provision_placements(root.path(), &parts.stores, 1..=10);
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
        let owner = Rc::new(FakeOwner {
            namespace,
            calls: RefCell::new(Vec::new()),
            refuse_once: Cell::new(true),
        });
        let worker = HistoryExpiryWorker::new(writer, owner.clone(), NonZeroUsize::new(2).unwrap());
        assert_eq!(worker.kind(), WorkerKind::HistoryExpiry);
        assert_eq!(worker.name(), "history_expiry");
        assert!(worker.config().enabled);
        assert!(!WorkerConfig::defaults_for(WorkerKind::FrameReclaim).enabled);

        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 2);
        owner.assert_calls(&[(1, 2), (2, 1)]);
        assert!(matches!(
            worker.run_cycle(&ctx).await,
            Err(WorkerError::Ops(message)) if message == "owner refused expiry"
        ));
        owner.assert_calls(&[(3, 2)]);

        for first in [4, 6, 8] {
            assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 2);
            owner.assert_calls(&[(first, 2), (first + 1, 1)]);
        }
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
        owner.assert_calls(&[(10, 2)]);
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 2);
        owner.assert_calls(&[(1, 2), (2, 1)]);
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 2);
        owner.assert_calls(&[(3, 2), (4, 1)]);
    }
}
