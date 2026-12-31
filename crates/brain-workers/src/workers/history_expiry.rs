//! Bounded physical expiry of history in active records generations.

use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;

use brain_core::{NamespaceId, SpaceId};
use brain_ops::RealWriterHandle;

use super::placements::PlacementPass;
use crate::{Worker, WorkerClock, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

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

/// Schedules physical history expiry independently of frame reclamation. Each cycle expires
/// as of one decision instant and stops at its time limit, both read from the clock the
/// worker is constructed with.
pub struct HistoryExpiryWorker {
    pass: PlacementPass,
    owner: Rc<dyn HistoryExpiryOwner>,
    config: WorkerConfig,
}

impl HistoryExpiryWorker {
    pub fn new(
        writer: Arc<RealWriterHandle>,
        owner: Rc<dyn HistoryExpiryOwner>,
        row_budget: NonZeroUsize,
        clock: Rc<dyn WorkerClock>,
    ) -> Self {
        Self {
            pass: PlacementPass::new(writer, row_budget, "history expiry", clock),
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

#[cfg(test)]
mod clock_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::sync::atomic::AtomicBool;

    use crate::test_support::provision_placements;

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
        exceed_budget_once: Cell<bool>,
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
                if self.exceed_budget_once.replace(false) {
                    return Ok(budget.get() + 1);
                }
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
            exceed_budget_once: Cell::new(false),
        });
        let worker = HistoryExpiryWorker::new(
            writer,
            owner.clone(),
            NonZeroUsize::new(2).unwrap(),
            Rc::new(crate::SystemWorkerClock),
        );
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

    #[tokio::test]
    async fn memories_history_expiry_rejects_owner_over_budget_and_advances_cursor() {
        let root = tempfile::tempdir().unwrap();
        let parts = crate::test_support::shard_parts(root.path());
        let namespace = provision_placements(root.path(), &parts.stores, 1..=3);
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
            refuse_once: Cell::new(false),
            exceed_budget_once: Cell::new(true),
        });
        let worker = HistoryExpiryWorker::new(
            writer,
            owner.clone(),
            NonZeroUsize::new(2).unwrap(),
            Rc::new(crate::SystemWorkerClock),
        );

        assert!(matches!(
            worker.run_cycle(&ctx).await,
            Err(WorkerError::Ops(message)) if message == "history expiry: owner exceeded its row budget"
        ));
        owner.assert_calls(&[(1, 2)]);

        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 2);
        owner.assert_calls(&[(2, 2), (3, 1)]);
    }
}
