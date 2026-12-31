//! History expiry reads time only from the clock it is constructed with: a cycle expires every
//! space it visits as of the one instant the clock read when the cycle began, and visits no
//! further space once the clock shows the cycle's time limit spent.

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use super::*;
use crate::test_support::{provision_placements, SteppingClock};

/// Spaces provisioned with active placements.
const SPACES: u8 = 3;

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

/// Records each space it is asked to expire and the instant it was asked to expire it as of.
#[derive(Default)]
struct RecordingOwner {
    calls: RefCell<Vec<(SpaceId, u64)>>,
}

impl HistoryExpiryOwner for RecordingOwner {
    fn expire_history(
        &self,
        _namespace: NamespaceId,
        space: SpaceId,
        now: u64,
        _budget: NonZeroUsize,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + '_>> {
        self.calls.borrow_mut().push((space, now));
        Box::pin(async { Ok(0) })
    }
}

/// Runs one cycle of a worker over `SPACES` placements, reading `clock`, with `max_runtime` as
/// its time limit; returns the owner's calls.
async fn one_cycle(clock: Rc<SteppingClock>, max_runtime: Duration) -> Vec<(SpaceId, u64)> {
    let root = tempfile::tempdir().unwrap();
    let parts = crate::test_support::shard_parts(root.path());
    provision_placements(root.path(), &parts.stores, 1..=SPACES);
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
    let owner = Rc::new(RecordingOwner::default());
    let mut worker = HistoryExpiryWorker::new(
        writer,
        owner.clone(),
        NonZeroUsize::new(usize::from(SPACES)).unwrap(),
        clock,
    );
    worker.config.max_runtime = max_runtime;
    worker.run_cycle(&ctx).await.unwrap();
    owner.calls.take()
}

#[tokio::test]
async fn a_history_expiry_cycle_expires_every_space_as_of_its_clocks_instant() {
    let instant = 1_700_000_000_000_000_000;
    let calls = one_cycle(SteppingClock::new(Duration::ZERO, instant), Duration::MAX).await;
    let expected: Vec<_> = (1..=SPACES)
        .map(|id| (SpaceId::from([id; 16]), instant))
        .collect();
    assert_eq!(calls, expected);
}

#[tokio::test]
async fn a_history_expiry_cycle_visits_no_space_once_its_clock_shows_the_time_limit_spent() {
    let limit = Duration::from_secs(10);
    // Each reading is a full limit later: the first check already finds the limit spent.
    let spent = one_cycle(SteppingClock::new(limit, 7), limit).await;
    assert!(spent.is_empty(), "{spent:?}");

    // Each reading is 40% of the limit later: checks at 40% and 80% pass, the third at 120%
    // stops the cycle before the last space.
    let step = limit * 2 / 5;
    let visited = one_cycle(SteppingClock::new(step, 7), limit).await;
    let spaces: Vec<_> = visited.iter().map(|call| call.0).collect();
    assert_eq!(spaces, [SpaceId::from([1; 16]), SpaceId::from([2; 16])]);
}
