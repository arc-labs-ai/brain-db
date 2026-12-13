//! Reclaims dead memory-frame bytes under per-space write exclusion.

use redb::ReadableTable;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, LinkedList};
use std::future::Future;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::frames::reclaim::{
    plan_and_stage, ReclaimCursor, SweepContinuation, SweepSnapshot, TrackedProgress,
    TrackedReclaim,
};
use brain_metadata::tables::space::{space_key, space_range_bounds, SPACES_TABLE};
use brain_ops::RealWriterHandle;
use brain_planner::{executor::context::NamespaceStores, SharedMetadataDb};
use brain_storage::layout::SpacePaths;
use futures_util::future::{FutureExt, LocalBoxFuture, Shared};

use crate::{Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

struct SpaceSweep {
    snapshot: SweepSnapshot,
    progress: SweepProgress,
}

enum SweepProgress {
    InFlight {
        cursor: ReclaimCursor,
        appended: bool,
    },
    Complete,
}

impl SpaceSweep {
    #[cfg(test)]
    fn cursor(&self) -> Option<&ReclaimCursor> {
        match &self.progress {
            SweepProgress::InFlight { cursor, .. } => Some(cursor),
            SweepProgress::Complete => None,
        }
    }
}

/// Limits source-frame work under each space's write exclusion.
#[derive(Clone, Copy, Debug)]
pub struct FrameReclaimKnobs {
    /// Maximum source frames inspected per pass; defaults to 64.
    pub frame_ceiling: usize,
}

impl Default for FrameReclaimKnobs {
    fn default() -> Self {
        Self { frame_ceiling: 64 }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SpaceWindow {
    after: SpaceId,
    through: SpaceId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DiscoveryCursor {
    Start,
    AfterNamespace {
        namespace: NamespaceId,
        through: NamespaceId,
    },
    InNamespace {
        namespace: NamespaceId,
        through: NamespaceId,
        spaces: SpaceWindow,
    },
}

struct DiscoveryTarget {
    namespace: NamespaceId,
    space: SpaceId,
    store: SharedMetadataDb,
    paths: SpacePaths,
}

struct DiscoveryVisit {
    resume: DiscoveryCursor,
    target: Result<Option<DiscoveryTarget>, WorkerError>,
}

struct DiscoveryPage {
    visits: Vec<DiscoveryVisit>,
    finishes_rotation: bool,
}

impl DiscoveryPage {
    fn read(stores: &NamespaceStores, mut cursor: DiscoveryCursor, budget: usize) -> Self {
        let mut page = Self {
            visits: Vec::new(),
            finishes_rotation: false,
        };
        while page.visits.len() < budget {
            let (opened, through, window) = match cursor {
                DiscoveryCursor::Start => {
                    let Some(through) = stores.last_open_namespace() else {
                        page.finishes_rotation = true;
                        break;
                    };
                    (
                        stores.next_open_namespace(Unbounded, through),
                        through,
                        None,
                    )
                }
                DiscoveryCursor::AfterNamespace { namespace, through } => (
                    stores.next_open_namespace(Excluded(namespace), through),
                    through,
                    None,
                ),
                DiscoveryCursor::InNamespace {
                    namespace,
                    through,
                    spaces,
                } => {
                    let opened = stores.next_open_namespace(Included(namespace), namespace);
                    if opened.is_none() {
                        cursor = DiscoveryCursor::AfterNamespace { namespace, through };
                        continue;
                    }
                    (opened, through, Some(spaces))
                }
            };
            let Some((namespace, store, paths)) = opened else {
                page.finishes_rotation = true;
                break;
            };
            let after_namespace = DiscoveryCursor::AfterNamespace { namespace, through };
            let spaces = if paths.root().is_dir() {
                read_space_page(&store, namespace, window, budget - page.visits.len())
            } else {
                Ok(None)
            };
            match spaces {
                Ok(Some((spaces, last, space_through))) => {
                    for space in spaces {
                        cursor = if space == last {
                            after_namespace
                        } else {
                            DiscoveryCursor::InNamespace {
                                namespace,
                                through,
                                spaces: SpaceWindow {
                                    after: space,
                                    through: space_through,
                                },
                            }
                        };
                        page.visits.push(DiscoveryVisit {
                            resume: cursor,
                            target: Ok(Some(DiscoveryTarget {
                                namespace,
                                space,
                                store: Arc::clone(&store),
                                paths: paths.space(space),
                            })),
                        });
                    }
                }
                Ok(None) => {
                    cursor = after_namespace;
                    page.visits.push(DiscoveryVisit {
                        resume: cursor,
                        target: Ok(None),
                    });
                }
                Err(error) => {
                    cursor = after_namespace;
                    page.visits.push(DiscoveryVisit {
                        resume: cursor,
                        target: Err(error),
                    });
                    break;
                }
            }
            if cursor
                == (DiscoveryCursor::AfterNamespace {
                    namespace: through,
                    through,
                })
            {
                page.finishes_rotation = true;
                break;
            }
        }
        if let DiscoveryCursor::AfterNamespace { namespace, through } = cursor {
            page.finishes_rotation |= namespace == through;
        }
        page
    }
}

fn space_id_from_key(key: [u8; 20]) -> SpaceId {
    SpaceId::from(<[u8; 16]>::try_from(&key[4..]).unwrap())
}

fn read_space_page(
    store: &brain_metadata::MetadataDb,
    namespace: NamespaceId,
    window: Option<SpaceWindow>,
    limit: usize,
) -> Result<Option<(Vec<SpaceId>, SpaceId, SpaceId)>, WorkerError> {
    let snapshot = store.read_txn().map_err(internal)?;
    let table = snapshot.open_table(SPACES_TABLE).map_err(internal)?;
    let (lo, hi) = space_range_bounds(namespace.raw());
    let (lower, upper) = match window {
        Some(window) => (
            Excluded(space_key(namespace.raw(), *window.after.0.as_bytes())),
            space_key(namespace.raw(), *window.through.0.as_bytes()),
        ),
        None => (Included(lo), hi),
    };
    let mut rows = table.range((lower, Included(upper))).map_err(internal)?;
    let Some(last) = rows.next_back().transpose().map_err(internal)? else {
        return Ok(None);
    };
    let last = space_id_from_key(last.0.value());
    let through = window.map_or(last, |window| window.through);
    let spaces = rows
        .map(|row| {
            row.map(|(key, _)| space_id_from_key(key.value()))
                .map_err(internal)
        })
        .chain(std::iter::once(Ok(last)))
        .take(limit)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some((spaces, last, through)))
}

type SweepKey = (NamespaceId, SpaceId);
type SweepMap = BTreeMap<SweepKey, SpaceSweep>;

#[derive(Default)]
struct SweepCache {
    current: SweepMap,
    previous: SweepMap,
    retired: LinkedList<SweepMap>,
}

impl SweepCache {
    fn remove(&mut self, key: &SweepKey) -> Option<SpaceSweep> {
        self.current
            .remove(key)
            .or_else(|| self.previous.remove(key))
    }

    fn insert(&mut self, key: SweepKey, sweep: SpaceSweep) {
        self.current.insert(key, sweep);
    }

    fn finish_rotation(&mut self) {
        let unvisited = std::mem::replace(&mut self.previous, std::mem::take(&mut self.current));
        if !unvisited.is_empty() {
            self.retired.push_back(unvisited);
        }
    }

    fn release_retired(&mut self, budget: usize) {
        for _ in 0..budget {
            let Some(entries) = self.retired.front_mut() else {
                break;
            };
            entries.pop_first();
            if entries.is_empty() {
                self.retired.pop_front();
            }
        }
    }

    #[cfg(test)]
    fn get(&self, key: &SweepKey) -> Option<&SpaceSweep> {
        self.current.get(key).or_else(|| self.previous.get(key))
    }

    #[cfg(test)]
    fn contains_key(&self, key: &SweepKey) -> bool {
        self.get(key).is_some()
    }
}

type ReclaimJob = Shared<LocalBoxFuture<'static, Result<(), String>>>;

pub struct FrameReclaimWorker {
    config: WorkerConfig,
    knobs: FrameReclaimKnobs,
    enabled: bool,
    writer: Arc<RealWriterHandle>,
    cursor: Cell<DiscoveryCursor>,
    sweeps: RefCell<SweepCache>,
    in_flight: RefCell<Option<ReclaimJob>>,
}

impl FrameReclaimWorker {
    #[must_use]
    /// The writer must be the context's shard writer, sharing its namespace stores.
    pub fn new(writer: Arc<RealWriterHandle>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::FrameReclaim),
            knobs: FrameReclaimKnobs::default(),
            enabled: false,
            writer,
            cursor: Cell::new(DiscoveryCursor::Start),
            sweeps: RefCell::new(SweepCache::default()),
            in_flight: RefCell::new(None),
        }
    }

    #[must_use]
    pub fn with_config(mut self, config: WorkerConfig) -> Self {
        self.enabled = config.enabled;
        self.config = config;
        self
    }

    #[must_use]
    pub fn with_knobs(mut self, knobs: FrameReclaimKnobs) -> Self {
        self.knobs = knobs;
        self
    }

    #[must_use]
    pub fn knobs(&self) -> FrameReclaimKnobs {
        self.knobs
    }

    #[must_use]
    pub fn enabled(self) -> Self {
        self.set_enabled(true)
    }

    #[must_use]
    pub fn set_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self.config.enabled = enabled;
        self
    }

    #[must_use]
    pub fn with_period_seconds(mut self, seconds: u64) -> Self {
        self.config.interval = Duration::from_secs(seconds.max(1));
        self
    }

    async fn reclaim_once(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        if !self.enabled
            || !self.config.enabled
            || self.config.batch_size == 0
            || self.knobs.frame_ceiling == 0
        {
            return Ok(0);
        }
        let start = Instant::now();
        let budget = self.config.batch_size;
        let cursor = self.cursor.get();
        if ctx.is_shutdown() {
            return Ok(0);
        }
        self.sweeps.borrow_mut().release_retired(budget);
        let stores = ctx.ops.executor.stores.clone();
        let page = self
            .writer
            .run_frame_reclaim_job(move || DiscoveryPage::read(&stores, cursor, budget))
            .await
            .map_err(internal)?;
        let mut visited = 0;
        let mut visits = page.visits.into_iter().peekable();
        while let Some(visit) = visits.next() {
            if ctx.is_shutdown() || start.elapsed() >= self.config.max_runtime {
                return Ok(visited);
            }
            self.cursor.set(visit.resume);
            let reclaimed = match visit.target {
                Ok(Some(target)) => self.reclaim_space(target).await,
                Ok(None) => Ok(false),
                Err(error) => Err(error),
            };
            if reclaimed.is_err() && page.finishes_rotation && visits.peek().is_none() {
                self.finish_rotation();
            }
            visited += usize::from(reclaimed?);
            futures_lite::future::yield_now().await;
        }
        if page.finishes_rotation {
            self.finish_rotation();
        }
        Ok(visited)
    }

    fn finish_rotation(&self) {
        self.cursor.set(DiscoveryCursor::Start);
        self.sweeps.borrow_mut().finish_rotation();
    }

    async fn run_job<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> Result<T, WorkerError> {
        let (send, receive) = flume::bounded(1);
        let writer = self.writer.clone();
        let completion = async move {
            writer
                .run_frame_reclaim_job(move || {
                    let _ = send.try_send(catch_unwind(AssertUnwindSafe(job)));
                })
                .await
                .map_err(|error| error.to_string())
        }
        .boxed_local()
        .shared();
        self.in_flight.replace(Some(completion.clone()));
        let result = completion.await;
        self.in_flight.take();
        result.map_err(internal)?;
        match receive.recv_async().await.map_err(internal)? {
            Ok(outcome) => Ok(outcome),
            Err(panic) => resume_unwind(panic),
        }
    }

    /// Appends preserve an in-flight sweep and require another sweep before
    /// the space can be cached as clean. Other changes invalidate coverage.
    /// A refusal discards the continuation and requires a fresh sweep.
    async fn reclaim_space(&self, target: DiscoveryTarget) -> Result<bool, WorkerError> {
        let DiscoveryTarget {
            namespace,
            space,
            store,
            paths,
        } = target;
        self.drain().await;
        let pass = self.writer.frame_reclaim_pass(namespace, space).await;
        let scope = brain_metadata::RowScope::new(namespace, space);
        let previous = self.sweeps.borrow_mut().remove(&(namespace, space));
        let staging_store = store.clone();
        let staging_paths = paths.clone();
        let ceiling = self.knobs.frame_ceiling;
        // The job owns the pass guard until staging ends. Successful staging
        // hands it back with the batch for publication and retirement.
        let (staged, previous, was_appended, pass) = self
            .run_job(move || {
                let keys = staging_store.subject_keys().ok_or_else(|| {
                    WorkerError::Internal("frame reclaim requires payload keys".into())
                })?;
                let (progress, was_appended) = match previous.as_ref() {
                    Some(SpaceSweep {
                        snapshot,
                        progress: SweepProgress::Complete,
                    }) => (Some(TrackedProgress::Complete { snapshot }), false),
                    Some(SpaceSweep {
                        snapshot,
                        progress: SweepProgress::InFlight { cursor, appended },
                    }) => (
                        Some(TrackedProgress::InFlight { snapshot, cursor }),
                        *appended,
                    ),
                    None => (None, false),
                };
                let staged = plan_and_stage(
                    &staging_store,
                    scope,
                    &staging_paths,
                    keys,
                    ceiling,
                    progress,
                )
                .map_err(WorkerError::FrameReclaim)?;
                Ok::<_, WorkerError>((staged, previous, was_appended, pass))
            })
            .await??;
        let committed = staged.commit(&store).map_err(WorkerError::FrameReclaim)?;
        let outcome = if committed.needs_retirement() {
            self.run_job(move || {
                let _pass = pass;
                committed.finish(&store, &paths)
            })
            .await?
        } else {
            committed.finish(&store, &paths)
        }
        .map_err(WorkerError::FrameReclaim)?;
        let (report, snapshot, appended) = match outcome {
            TrackedReclaim::Unchanged => {
                if let Some(previous) = previous {
                    self.sweeps
                        .borrow_mut()
                        .insert((namespace, space), previous);
                }
                return Ok(false);
            }
            TrackedReclaim::Ran {
                report,
                snapshot,
                continuation,
            } => {
                let appended = match continuation {
                    SweepContinuation::Unchanged => was_appended,
                    SweepContinuation::Appended => true,
                    SweepContinuation::Restarted => false,
                };
                (*report, snapshot, appended)
            }
        };
        if let Some(refusal) = report.refused_frame {
            return Err(WorkerError::FrameReclaimRefused {
                namespace,
                space,
                refusal: Box::new(refusal),
            });
        }
        if !report.restart_required {
            let progress = match report.next_batch {
                Some(cursor) => Some(SweepProgress::InFlight { cursor, appended }),
                None if report.space_complete && !appended => Some(SweepProgress::Complete),
                None => None,
            };
            if let (Some(progress), Some(snapshot)) = (progress, snapshot) {
                self.sweeps
                    .borrow_mut()
                    .insert((namespace, space), SpaceSweep { snapshot, progress });
            }
        }
        tracing::debug_span!(
            "frame_reclaim_space",
            namespace = namespace.raw(),
            space = %space.0.simple(),
        )
        .in_scope(|| {
            tracing::debug!(
                active_sequence = report.active_sequence,
                frames_examined = report.frames_examined,
                frames_rewritten = report.frames_rewritten,
                skipped_changed = report.skipped_changed,
                skipped_gone = report.skipped_gone,
                frames_dropped_unopened = report.frames_dropped_unopened,
                dead_frame_sealed_bytes_omitted_from_replacement =
                    report.dead_frame_sealed_bytes_omitted_from_replacement,
                segments_retired = report.segments_retired.len() as u64,
                segments_superseded_pending_retirement =
                    report.segments_superseded_pending_retirement.len() as u64,
                space_complete = report.space_complete,
                restart_required = report.restart_required,
                "frame reclaim batch finished"
            );
        });
        Ok(true)
    }
}

fn internal(error: impl std::fmt::Display) -> WorkerError {
    WorkerError::Internal(format!("frame reclaim: {error}"))
}

impl Worker for FrameReclaimWorker {
    fn name(&self) -> &'static str {
        WorkerKind::FrameReclaim.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::FrameReclaim
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn drain(&self) -> Pin<Box<dyn Future<Output = ()> + '_>> {
        Box::pin(async {
            // Shutdown drains the blocking job even if its cycle was cancelled.
            let completion = self.in_flight.borrow().clone();
            if let Some(completion) = completion {
                let _ = completion.await;
                self.in_flight.take();
            }
        })
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(self.reclaim_once(ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier, VECTOR_DIM};
    use brain_embed::Dispatcher;
    use brain_metadata::frames::reclaim::reclaim_memory_frames_tracked;
    use brain_metadata::tables::space::SpaceMetadata;
    use brain_ops::write::phase::TombstoneMode;
    use brain_ops::write::{Phase, TombstoneTarget, Write, WriteId};
    use brain_storage::frames::segment::read_tip;
    use std::rc::Rc;
    use std::sync::atomic::AtomicBool;

    struct FixedDispatcher;
    impl Dispatcher for FixedDispatcher {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async { Ok([0.25; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.25; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    fn fixture() -> (tempfile::TempDir, crate::test_support::ShardFixture) {
        let dir = tempfile::tempdir().unwrap();
        let fx = crate::test_support::shard_fixture(dir.path(), Arc::new(FixedDispatcher));
        (dir, fx)
    }

    #[test]
    fn cancelled_reclaim_job_holds_pass_and_drain_waits_for_completion() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let root = tempfile::tempdir().unwrap();
                let parts = crate::test_support::shard_parts(root.path());
                let writer = Arc::new(
                    RealWriterHandle::new(parts.stores, parts.hnsw_writer).with_glommio_frame_io(),
                );
                let worker = FrameReclaimWorker::new(writer.clone());
                let namespace = NamespaceId::SYSTEM;
                let space = SpaceId::default();
                let pass = writer.frame_reclaim_pass(namespace, space).await;
                let (started, running) = flume::bounded(1);
                let (release, wait) = flume::bounded(1);
                let budget = Duration::from_secs(5);

                let mut cycle = Box::pin(worker.run_job(move || {
                    started.try_send(()).unwrap();
                    wait.recv_timeout(budget).unwrap();
                    pass
                }));
                assert!(futures_lite::future::poll_once(&mut cycle).await.is_none());
                glommio::timer::timeout(budget, async {
                    running.recv_async().await.unwrap();
                    Ok(())
                })
                .await
                .expect("stage must start on the blocking pool");
                drop(cycle);

                let mut next_pass = Box::pin(writer.frame_reclaim_pass(namespace, space));
                assert!(futures_lite::future::poll_once(&mut next_pass)
                    .await
                    .is_none());
                let mut drain = worker.drain();
                assert!(futures_lite::future::poll_once(&mut drain).await.is_none());
                release.try_send(()).unwrap();
                glommio::timer::timeout(budget, async {
                    drain.await;
                    drop(next_pass.await);
                    Ok(())
                })
                .await
                .expect("the cancelled job must drain and release the space gate");
                assert!(worker.in_flight.borrow().is_none());
            })
            .unwrap()
            .join()
            .unwrap();
    }

    fn seed_discovery_namespace(stores: &NamespaceStores, namespace: u32, spaces: &[u8]) {
        let namespace = NamespaceId::from(namespace);
        let store = stores.get(namespace).unwrap();
        let txn = store.write_txn().unwrap();
        {
            let mut table = txn.open_table(SPACES_TABLE).unwrap();
            for &space in spaces {
                table
                    .insert(
                        space_key(namespace.raw(), [space; 16]),
                        SpaceMetadata::new(1, "discovery-test".into(), None),
                    )
                    .unwrap();
            }
        }
        txn.commit().unwrap();
    }

    fn discovery_targets(page: &DiscoveryPage) -> Vec<(u32, SpaceId)> {
        page.visits
            .iter()
            .filter_map(|visit| {
                let target = visit.target.as_ref().unwrap().as_ref()?;
                Some((target.namespace.raw(), target.space))
            })
            .collect()
    }

    fn next_discovery_cursor(page: &DiscoveryPage) -> DiscoveryCursor {
        if page.finishes_rotation {
            DiscoveryCursor::Start
        } else {
            page.visits.last().unwrap().resume
        }
    }

    #[test]
    fn discovery_bounds_and_completes_a_stable_rotation() {
        let dir = tempfile::tempdir().unwrap();
        let stores = crate::test_support::shard_parts(dir.path())
            .with_open_stores(7)
            .stores;
        for namespace in 1..=5 {
            seed_discovery_namespace(&stores, namespace, &[1]);
        }
        let budget = 2;
        let mut cursor = DiscoveryCursor::Start;
        let mut seen = Vec::new();
        for expected_done in [false, false, true] {
            let page = DiscoveryPage::read(&stores, cursor, budget);
            assert!(page.visits.len() <= budget);
            assert_eq!(page.finishes_rotation, expected_done);
            seen.extend(discovery_targets(&page));
            cursor = next_discovery_cursor(&page);
        }
        assert_eq!(
            seen,
            (1..=5)
                .map(|id| (id, SpaceId::from([1; 16])))
                .collect::<Vec<_>>()
        );
        assert_eq!(cursor, DiscoveryCursor::Start);

        seed_discovery_namespace(&stores, 6, &[]);
        seed_discovery_namespace(&stores, 7, &[1, 2, 3]);
        let page = DiscoveryPage::read(
            &stores,
            DiscoveryCursor::AfterNamespace {
                namespace: NamespaceId::from(5),
                through: NamespaceId::from(7),
            },
            budget,
        );
        assert_eq!(page.visits.len(), 2);
        assert!(page.visits[0].target.as_ref().unwrap().is_none());
        assert_eq!(discovery_targets(&page), vec![(7, SpaceId::from([1; 16]))]);
        let page = DiscoveryPage::read(&stores, next_discovery_cursor(&page), budget);
        assert_eq!(page.visits.len(), 2);
        assert_eq!(
            discovery_targets(&page),
            vec![(7, SpaceId::from([2; 16])), (7, SpaceId::from([3; 16]))]
        );
        assert!(page.finishes_rotation);
    }

    #[test]
    fn discovery_resumes_across_namespace_addition_and_removal() {
        let dir = tempfile::tempdir().unwrap();
        let stores = crate::test_support::shard_parts(dir.path())
            .with_open_stores(5)
            .stores;
        for namespace in [2, 4, 6] {
            seed_discovery_namespace(&stores, namespace, &[1]);
        }
        let first = DiscoveryPage::read(&stores, DiscoveryCursor::Start, 1);
        assert_eq!(discovery_targets(&first), vec![(2, SpaceId::from([1; 16]))]);

        seed_discovery_namespace(&stores, 1, &[1]);
        seed_discovery_namespace(&stores, 8, &[1]);
        let removed = stores.namespace_paths(NamespaceId::from(4)).unwrap();
        std::fs::rename(removed.root(), dir.path().join("removed-namespace")).unwrap();

        let second = DiscoveryPage::read(&stores, next_discovery_cursor(&first), 1);
        assert_eq!(second.visits.len(), 1);
        assert!(discovery_targets(&second).is_empty());
        assert!(!second.finishes_rotation);
        let third = DiscoveryPage::read(&stores, next_discovery_cursor(&second), 1);
        assert_eq!(discovery_targets(&third), vec![(6, SpaceId::from([1; 16]))]);
        assert!(third.finishes_rotation);

        let next = DiscoveryPage::read(&stores, next_discovery_cursor(&third), 5);
        assert_eq!(next.visits.len(), 5);
        assert_eq!(
            discovery_targets(&next),
            [1, 2, 6, 8]
                .into_iter()
                .map(|id| (id, SpaceId::from([1; 16])))
                .collect::<Vec<_>>()
        );
        assert!(next.finishes_rotation);
    }

    #[test]
    fn discovery_sweep_cache_releases_retired_entries_within_budget() {
        let (_dir, fx) = fixture();
        let mut cache = SweepCache::default();
        let namespace = fx.executor.caller_namespace;
        let namespace_paths = fx.executor.stores.namespace_paths(namespace).unwrap();
        let key = |id| (namespace, SpaceId::from([id; 16]));
        for id in 1..=3 {
            let (_, space) = key(id);
            let scope = brain_metadata::RowScope::new(namespace, space);
            let TrackedReclaim::Ran {
                report,
                snapshot: Some(snapshot),
                ..
            } = reclaim_memory_frames_tracked(
                &fx.tenant,
                scope,
                &namespace_paths.space(space),
                fx.tenant.subject_keys().unwrap(),
                1,
                None,
            )
            .unwrap()
            else {
                panic!("an empty space must produce a tracked observation");
            };
            assert!(report.space_complete);
            cache.insert(
                key(id),
                SpaceSweep {
                    snapshot,
                    progress: SweepProgress::Complete,
                },
            );
        }
        cache.finish_rotation();
        let retained = cache.remove(&key(2)).unwrap();
        cache.insert(key(2), retained);
        cache.finish_rotation();
        assert!(cache.contains_key(&key(2)));
        assert!(!cache.contains_key(&key(1)));
        assert_eq!(cache.retired.front().unwrap().len(), 2);
        cache.release_retired(1);
        assert_eq!(cache.retired.front().unwrap().len(), 1);
        cache.release_retired(1);
        assert!(cache.retired.is_empty());
        assert!(cache.contains_key(&key(2)));
    }

    #[test]
    fn disabled_by_default() {
        let (_dir, fx) = fixture();
        let worker = FrameReclaimWorker {
            config: WorkerConfig::defaults_for(WorkerKind::FrameReclaim),
            knobs: FrameReclaimKnobs::default(),
            enabled: false,
            writer: fx.writer,
            cursor: Cell::new(DiscoveryCursor::Start),
            sweeps: RefCell::new(SweepCache::default()),
            in_flight: RefCell::new(None),
        };
        assert!(!worker.enabled);
        assert!(!worker.config.enabled);
        assert_eq!(worker.knobs().frame_ceiling, 64);
    }

    #[test]
    fn enabled_builder_flips_both_flags() {
        let (_dir, fx) = fixture();
        let worker = FrameReclaimWorker::new(fx.writer).enabled();
        assert!(worker.enabled);
        assert!(worker.config.enabled);
    }

    fn upsert(n: u64) -> Phase {
        Phase::UpsertMemory {
            speaker: None,
            id: MemoryId::pack(0, n, 0),
            text: format!("memory {n}"),
            vector: Box::new([n as f32 / 16.0; VECTOR_DIM]),
            kind: MemoryKind::Episodic,
            salience: brain_core::Salience::default(),
            session_id: SessionId::DEFAULT,
            created_at_unix_nanos: 1_700_000_000_000,
            arena_slot: n,
            embedding_model_fp: [0; 16],
            content_hash: None,
            occurred_at_unix_nanos: None,
            deduplicate: false,
            subject: None,
            tier: TrustTier::Observed,
        }
    }

    fn context(
        fx: crate::test_support::ShardFixture,
        space: SpaceId,
    ) -> (
        Arc<RealWriterHandle>,
        WorkerContext,
        brain_planner::SharedMetadataDb,
        brain_storage::layout::SpacePaths,
    ) {
        let namespace = fx.executor.caller_namespace;
        let paths = fx
            .executor
            .stores
            .namespace_paths(namespace)
            .unwrap()
            .space(space);
        let wtxn = fx.tenant.write_txn().unwrap();
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(namespace.raw(), *space.0.as_bytes()),
                SpaceMetadata::new(1, "frame-reclaim-test".into(), None),
            )
            .unwrap();
        wtxn.commit().unwrap();
        let ops =
            Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor));
        (
            fx.writer,
            WorkerContext {
                ops,
                shutdown: Arc::new(AtomicBool::new(false)),
            },
            fx.tenant,
            paths,
        )
    }

    #[tokio::test]
    async fn cycle_reclaims_hard_forgotten_frame_bytes_without_catalog() {
        let (dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        for n in 1..=2 {
            writer
                .submit(
                    Write::from_phases(WriteId::new(), space, vec![upsert(n)])
                        .with_namespace(namespace),
                )
                .await
                .unwrap();
        }
        let old_tip = read_tip(&paths).unwrap();
        let old_path = paths.vector_segment(old_tip.sequence);
        let old_len = std::fs::metadata(&old_path).unwrap().len();
        writer
            .submit(
                Write::from_phases(
                    WriteId::new(),
                    space,
                    vec![Phase::Tombstone {
                        target: TombstoneTarget::Memory {
                            id: MemoryId::pack(0, 1, 0),
                            mode: TombstoneMode::Hard,
                        },
                        reason: 0,
                        at_unix_nanos: 1_700_000_000_001,
                    }],
                )
                .with_namespace(namespace),
            )
            .await
            .unwrap();
        assert!(brain_metadata::memory_vector_pointer_get(
            &store.read_txn().unwrap(),
            MemoryId::pack(0, 1, 0),
        )
        .unwrap()
        .is_none());
        std::fs::remove_file(brain_storage::ShardPaths::at(dir.path()).namespace_catalog())
            .unwrap();
        let worker = FrameReclaimWorker::new(writer).enabled();
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
        let tip = read_tip(&paths).unwrap();
        assert!(tip.sequence > old_tip.sequence);
        // A pass leaves the segment it superseded on disk so a reader holding
        // a pointer it resolved before the commit can still open it. The next
        // pass retires it.
        assert!(old_path.exists());
        assert!(
            std::fs::metadata(paths.vector_segment(tip.sequence))
                .unwrap()
                .len()
                < old_len
        );
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
        assert!(!old_path.exists());
        let pointer = brain_metadata::memory_vector_pointer_get(
            &store.read_txn().unwrap(),
            MemoryId::pack(0, 2, 0),
        )
        .unwrap()
        .unwrap();
        assert_eq!(pointer.segment, tip.sequence);
    }

    #[tokio::test]
    async fn cycle_over_clean_space_preserves_tip_and_segment_bytes() {
        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, _store, paths) = context(fx, space);
        writer
            .submit(
                Write::from_phases(WriteId::new(), space, vec![upsert(1)])
                    .with_namespace(ctx.ops.executor.caller_namespace),
            )
            .await
            .unwrap();
        let tip = read_tip(&paths).unwrap();
        let bytes = std::fs::read(paths.vector_segment(tip.sequence)).unwrap();
        let worker = FrameReclaimWorker::new(writer.clone()).enabled();
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
        assert_eq!(read_tip(&paths).unwrap(), tip);
        assert_eq!(
            std::fs::read(paths.vector_segment(tip.sequence)).unwrap(),
            bytes
        );
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 0);
        assert_eq!(read_tip(&paths).unwrap(), tip);
        assert_eq!(
            std::fs::read(paths.vector_segment(tip.sequence)).unwrap(),
            bytes
        );
        writer
            .submit(
                Write::from_phases(WriteId::new(), space, vec![upsert(2)])
                    .with_namespace(ctx.ops.executor.caller_namespace),
            )
            .await
            .unwrap();
        assert_eq!(read_tip(&paths).unwrap().rows, 2);
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
    }

    fn bounded_worker(writer: Arc<RealWriterHandle>, batch_size: usize) -> FrameReclaimWorker {
        FrameReclaimWorker::new(writer)
            .with_config(WorkerConfig {
                enabled: true,
                batch_size,
                ..WorkerConfig::defaults_for(WorkerKind::FrameReclaim)
            })
            .with_knobs(FrameReclaimKnobs { frame_ceiling: 1 })
    }

    async fn write_memory(
        writer: &RealWriterHandle,
        namespace: NamespaceId,
        space: SpaceId,
        n: u64,
    ) {
        writer
            .submit(
                Write::from_phases(WriteId::new(), space, vec![upsert(n)])
                    .with_namespace(namespace),
            )
            .await
            .unwrap();
    }

    async fn forget_memory(
        writer: &RealWriterHandle,
        namespace: NamespaceId,
        space: SpaceId,
        n: u64,
    ) {
        writer
            .submit(
                Write::from_phases(
                    WriteId::new(),
                    space,
                    vec![Phase::Tombstone {
                        target: TombstoneTarget::Memory {
                            id: MemoryId::pack(0, n, 0),
                            mode: TombstoneMode::Hard,
                        },
                        reason: 0,
                        at_unix_nanos: 1_700_000_000_001,
                    }],
                )
                .with_namespace(namespace),
            )
            .await
            .unwrap();
    }

    fn pointer(store: &brain_metadata::MetadataDb, n: u64) -> brain_metadata::VectorPointer {
        brain_metadata::memory_vector_pointer_get(
            &store.read_txn().unwrap(),
            MemoryId::pack(0, n, 0),
        )
        .unwrap()
        .unwrap()
    }

    fn assert_vector(
        store: &brain_metadata::MetadataDb,
        namespace: NamespaceId,
        space: SpaceId,
        paths: &brain_storage::layout::SpacePaths,
        n: u64,
    ) {
        use brain_storage::frames::{
            decode_body, pipeline::open_frame, segment::VectorSegment, writer::FrameKey,
        };
        let p = pointer(store, n);
        let segment = VectorSegment::open_read_only(paths, space, p.segment).unwrap();
        let body = open_frame(
            &segment,
            &brain_metadata::FrameCrypto::new(
                brain_metadata::RowScope::new(namespace, space),
                store.subject_keys().unwrap(),
            ),
            FrameKey {
                space,
                subject: None,
            },
            p.frame_offset,
            "memory_embedding",
        )
        .unwrap();
        assert_eq!(
            decode_body(&body).unwrap()[usize::from(p.row_index())],
            (MemoryId::pack(0, n, 0).raw(), [n as f32 / 16.0; VECTOR_DIM])
        );
    }

    async fn finish_space(
        worker: &FrameReclaimWorker,
        ctx: &WorkerContext,
        key: (NamespaceId, SpaceId),
    ) {
        for _ in 0..32 {
            if worker
                .sweeps
                .borrow()
                .get(&key)
                .is_some_and(|sweep| matches!(&sweep.progress, SweepProgress::Complete))
            {
                return;
            }
            worker.run_cycle(ctx).await.unwrap();
        }
        panic!("space did not complete its bounded sweep");
    }

    #[tokio::test]
    async fn cycle_recovers_unpublished_successor_without_vector_write() {
        use brain_storage::frames::segment::VectorSegment;

        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        for n in 1..=2 {
            write_memory(&writer, namespace, space, n).await;
        }
        let forgotten = pointer(&store, 1);
        let segment = VectorSegment::open_read_only(&paths, space, forgotten.segment).unwrap();
        let (_, seal) = segment.read_at(forgotten.frame_offset).unwrap();
        drop(segment);
        forget_memory(&writer, namespace, space, 1).await;

        let tip = read_tip(&paths).unwrap();
        let successor = tip.sequence.checked_add(1).unwrap();
        let staged = b"unpublished replacement bytes";
        std::fs::write(paths.vector_segment(successor), staged).unwrap();

        let worker = bounded_worker(writer, 1);
        finish_space(&worker, &ctx, (namespace, space)).await;
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 0);
        assert!(!paths.vector_segment(forgotten.segment).exists());
        for entry in std::fs::read_dir(paths.vectors()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("vec") {
                let bytes = std::fs::read(path).unwrap();
                assert!(!bytes.windows(staged.len()).any(|window| window == staged));
                assert!(!bytes.windows(seal.len()).any(|window| window == seal));
            }
        }
        assert_vector(&store, namespace, space, &paths, 2);
    }

    #[tokio::test]
    async fn bounded_cycles_finish_and_preserve_every_vector() {
        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        for n in 1..=3 {
            write_memory(&writer, namespace, space, n).await;
        }
        let original: Vec<_> = (1..=3).map(|n| pointer(&store, n)).collect();
        let worker = bounded_worker(writer, 1);
        for cycle in 1..=3 {
            assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
            for n in 1..=3 {
                assert_eq!(pointer(&store, n) != original[n as usize - 1], n <= cycle);
                assert_vector(&store, namespace, space, &paths, n);
            }
        }
        finish_space(&worker, &ctx, (namespace, space)).await;
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 0);
        for n in 1..=3 {
            assert_vector(&store, namespace, space, &paths, n);
        }
    }

    #[tokio::test]
    async fn append_before_every_pass_still_retires_hard_forgotten_bytes() {
        use brain_storage::frames::segment::VectorSegment;

        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        for n in 1..=4 {
            write_memory(&writer, namespace, space, n).await;
        }
        let forgotten = pointer(&store, 3);
        let old_path = paths.vector_segment(forgotten.segment);
        let segment = VectorSegment::open_read_only(&paths, space, forgotten.segment).unwrap();
        let (_, seal) = segment.read_at(forgotten.frame_offset).unwrap();
        drop(segment);
        forget_memory(&writer, namespace, space, 3).await;
        assert!(old_path.exists());

        let worker = bounded_worker(writer.clone(), 1);
        const FIRST_APPEND: u64 = 5;
        let key = (namespace, space);
        let mut last_written = FIRST_APPEND - 1;
        for n in FIRST_APPEND..=16 {
            write_memory(&writer, namespace, space, n).await;
            last_written = n;
            assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
            if !old_path.exists() {
                break;
            }
            if n > FIRST_APPEND {
                assert!(matches!(
                    worker
                        .sweeps
                        .borrow()
                        .get(&key)
                        .map(|sweep| &sweep.progress),
                    Some(SweepProgress::InFlight { appended: true, .. })
                ));
            }
        }

        let passes = last_written - FIRST_APPEND + 1;
        assert!(
            !old_path.exists(),
            "original segment remains after {passes} passes"
        );
        // The original segment has five frames and may need one more pass to retire.
        assert!(
            passes <= 6,
            "original segment retired after {passes} passes"
        );
        for entry in std::fs::read_dir(paths.vectors()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("vec") {
                let bytes = std::fs::read(path).unwrap();
                assert!(!bytes.windows(seal.len()).any(|window| window == seal));
            }
        }
        for n in (1..=last_written).filter(|&n| n != 3) {
            assert_vector(&store, namespace, space, &paths, n);
        }
    }

    #[tokio::test]
    async fn append_then_forget_between_passes_preserves_cursor_and_requires_another_sweep() {
        use brain_storage::frames::segment::VectorSegment;
        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        for n in 1..=3 {
            write_memory(&writer, namespace, space, n).await;
        }
        let worker = bounded_worker(writer.clone(), 1);
        worker.run_cycle(&ctx).await.unwrap();
        let tip = read_tip(&paths).unwrap();
        let pointers = [pointer(&store, 1), pointer(&store, 2), pointer(&store, 3)];
        let second = pointer(&store, 2);
        write_memory(&writer, namespace, space, 4).await;
        let p = pointer(&store, 4);
        let segment = VectorSegment::open_read_only(&paths, space, p.segment).unwrap();
        let (_, forgotten_seal) = segment.read_at(p.frame_offset).unwrap();
        drop(segment);
        forget_memory(&writer, namespace, space, 4).await;
        assert_ne!(read_tip(&paths).unwrap(), tip);
        assert_eq!(
            [pointer(&store, 1), pointer(&store, 2), pointer(&store, 3)],
            pointers
        );
        worker.run_cycle(&ctx).await.unwrap();
        assert_ne!(pointer(&store, 2), second);
        let key = (namespace, space);
        for _ in 0..32 {
            match worker
                .sweeps
                .borrow()
                .get(&key)
                .map(|sweep| &sweep.progress)
            {
                Some(SweepProgress::InFlight { appended: true, .. }) => {}
                None => break,
                _ => panic!("appended frames require a fresh sweep"),
            }
            worker.run_cycle(&ctx).await.unwrap();
        }
        assert!(!worker.sweeps.borrow().contains_key(&key));
        finish_space(&worker, &ctx, key).await;
        for n in 1..=3 {
            assert_vector(&store, namespace, space, &paths, n);
        }
        for entry in std::fs::read_dir(paths.vectors()).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("vec") {
                let bytes = std::fs::read(path).unwrap();
                assert!(!bytes
                    .windows(forgotten_seal.len())
                    .any(|w| w == forgotten_seal));
            }
        }
    }

    #[tokio::test]
    async fn interleaved_spaces_keep_independent_cursors() {
        let (_dir, fx) = fixture();
        let spaces = [SpaceId::from([1; 16]), SpaceId::from([2; 16])];
        let (writer, ctx, store, paths) = context(fx, spaces[0]);
        let namespace = ctx.ops.executor.caller_namespace;
        let txn = store.write_txn().unwrap();
        txn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(namespace.raw(), *spaces[1].0.as_bytes()),
                SpaceMetadata::new(1, "second".into(), None),
            )
            .unwrap();
        txn.commit().unwrap();
        for (i, space) in spaces.iter().enumerate() {
            for n in 1..=3 {
                write_memory(&writer, namespace, *space, i as u64 * 3 + n).await;
            }
        }
        let worker = bounded_worker(writer, 1);
        let original = [pointer(&store, 2), pointer(&store, 5)];
        worker.run_cycle(&ctx).await.unwrap();
        let first_cursor = worker
            .sweeps
            .borrow()
            .get(&(namespace, spaces[0]))
            .unwrap()
            .cursor()
            .cloned();
        worker.run_cycle(&ctx).await.unwrap();
        assert_eq!(
            worker
                .sweeps
                .borrow()
                .get(&(namespace, spaces[0]))
                .unwrap()
                .cursor(),
            first_cursor.as_ref()
        );
        worker.run_cycle(&ctx).await.unwrap();
        assert_ne!(pointer(&store, 2), original[0]);
        assert_eq!(pointer(&store, 5), original[1]);
        worker.run_cycle(&ctx).await.unwrap();
        assert_ne!(pointer(&store, 5), original[1]);
        for space in spaces {
            finish_space(&worker, &ctx, (namespace, space)).await;
        }
        let second_paths = ctx
            .ops
            .executor
            .stores
            .namespace_paths(namespace)
            .unwrap()
            .space(spaces[1]);
        for n in 1..=3 {
            assert_vector(&store, namespace, spaces[0], &paths, n);
        }
        for n in 4..=6 {
            assert_vector(&store, namespace, spaces[1], &second_paths, n);
        }
    }

    #[tokio::test]
    async fn restart_required_discards_cursor_and_retries_repaired_frame() {
        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        for n in 1..=3 {
            write_memory(&writer, namespace, space, n).await;
        }
        let worker = bounded_worker(writer, 1);
        worker.run_cycle(&ctx).await.unwrap();
        assert!(worker
            .sweeps
            .borrow()
            .get(&(namespace, space))
            .unwrap()
            .cursor()
            .is_some());
        let second = pointer(&store, 2);
        let path = paths.vector_segment(second.segment);
        let original = std::fs::read(&path).unwrap();
        let mut corrupt = original.clone();
        corrupt[second.frame_offset as usize] ^= 1;
        std::fs::write(&path, corrupt).unwrap();
        let Err(WorkerError::FrameReclaimRefused {
            namespace: refused_namespace,
            space: refused_space,
            refusal,
        }) = worker.run_cycle(&ctx).await
        else {
            panic!("corrupt live frame must fail the worker cycle");
        };
        let refusal = refusal.as_ref();
        assert_eq!(refused_namespace, namespace);
        assert_eq!(refused_space, space);
        assert_eq!(refusal.segment, second.segment);
        assert_eq!(refusal.frame_offset, second.frame_offset);
        assert!(matches!(
            refusal.reason(),
            brain_metadata::frames::reclaim::FrameRefusalReason::Open(_)
        ));
        assert!(!worker.sweeps.borrow().contains_key(&(namespace, space)));
        assert_eq!(pointer(&store, 2), second);
        std::fs::write(path, original).unwrap();
        worker.run_cycle(&ctx).await.unwrap();
        assert_eq!(pointer(&store, 2), second);
        worker.run_cycle(&ctx).await.unwrap();
        assert_ne!(pointer(&store, 2), second);
        finish_space(&worker, &ctx, (namespace, space)).await;
        for n in 1..=3 {
            assert_vector(&store, namespace, space, &paths, n);
        }
    }

    #[tokio::test]
    async fn hard_forget_below_watched_length_restarts_in_flight_sweep() {
        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        for n in 1..=3 {
            write_memory(&writer, namespace, space, n).await;
        }
        let worker = bounded_worker(writer.clone(), 1);
        let key = (namespace, space);
        worker.run_cycle(&ctx).await.unwrap();
        assert!(worker.sweeps.borrow().get(&key).unwrap().cursor().is_some());

        let tip = read_tip(&paths).unwrap();
        let forgotten = pointer(&store, 1);
        assert_eq!(forgotten.segment, tip.sequence);
        let forgotten_path = paths.vector_segment(forgotten.segment);
        assert!(forgotten.frame_offset < std::fs::metadata(&forgotten_path).unwrap().len());
        let second = pointer(&store, 2);
        forget_memory(&writer, namespace, space, 1).await;
        assert_eq!(read_tip(&paths).unwrap(), tip);

        worker.run_cycle(&ctx).await.unwrap();
        assert_eq!(pointer(&store, 2), second);
        finish_space(&worker, &ctx, key).await;
        assert!(!forgotten_path.exists());
        for n in 2..=3 {
            assert_vector(&store, namespace, space, &paths, n);
        }
    }

    #[tokio::test]
    async fn hard_forget_invalidates_completed_space_without_tip_change() {
        let (_dir, fx) = fixture();
        let space = SpaceId::new();
        let (writer, ctx, store, paths) = context(fx, space);
        let namespace = ctx.ops.executor.caller_namespace;
        write_memory(&writer, namespace, space, 1).await;
        let worker = bounded_worker(writer.clone(), 1);
        finish_space(&worker, &ctx, (namespace, space)).await;
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 0);
        let tip = read_tip(&paths).unwrap();
        let old_path = paths.vector_segment(tip.sequence);
        forget_memory(&writer, namespace, space, 1).await;
        assert_eq!(read_tip(&paths).unwrap(), tip);
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
        finish_space(&worker, &ctx, (namespace, space)).await;
        assert!(!old_path.exists());
        assert!(brain_metadata::memory_vector_pointer_get(
            &store.read_txn().unwrap(),
            MemoryId::pack(0, 1, 0),
        )
        .unwrap()
        .is_none());
    }
}
