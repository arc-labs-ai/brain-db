//! Reclaims dead memory-frame bytes under per-space write exclusion.

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::tables::space::{space_range_bounds, SPACES_TABLE};
use brain_ops::RealWriterHandle;

use crate::{Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

pub struct FrameReclaimWorker {
    config: WorkerConfig,
    enabled: bool,
    writer: Arc<RealWriterHandle>,
    cursor: Cell<Option<(NamespaceId, SpaceId)>>,
}

impl FrameReclaimWorker {
    #[must_use]
    /// The writer must be the context's shard writer, sharing its namespace stores.
    pub fn new(writer: Arc<RealWriterHandle>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::FrameReclaim),
            enabled: false,
            writer,
            cursor: Cell::new(None),
        }
    }

    #[must_use]
    pub fn with_config(mut self, config: WorkerConfig) -> Self {
        self.enabled = config.enabled;
        self.config = config;
        self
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
        if !self.enabled || !self.config.enabled || self.config.batch_size == 0 {
            return Ok(0);
        }
        let start = Instant::now();
        let stores = &ctx.ops.executor.stores;
        let mut spaces = Vec::new();
        for (namespace, store) in stores.sweep_namespaces() {
            let snapshot = store.read_txn().map_err(internal)?;
            let table = snapshot.open_table(SPACES_TABLE).map_err(internal)?;
            let (lo, hi) = space_range_bounds(namespace.raw());
            for entry in table.range(lo..=hi).map_err(internal)? {
                let (key, _) = entry.map_err(internal)?;
                let bytes = key.value();
                spaces.push((
                    namespace,
                    SpaceId::from(<[u8; 16]>::try_from(&bytes[4..]).unwrap()),
                ));
            }
        }
        spaces.sort_by_key(|(namespace, space)| (namespace.raw(), *space.0.as_bytes()));
        if let Some((namespace, space)) = self.cursor.get() {
            let cursor = (namespace.raw(), *space.0.as_bytes());
            let split = spaces.partition_point(|(namespace, space)| {
                (namespace.raw(), *space.0.as_bytes()) <= cursor
            });
            spaces.rotate_left(split);
        }
        let mut visited = 0;
        // At most batch_size spaces acquire exclusion per cycle. A space's
        // complete pass is indivisible; this bounds visits, not its bytes or time.
        for (namespace, space) in spaces.into_iter().take(self.config.batch_size) {
            if ctx.is_shutdown() || start.elapsed() >= self.config.max_runtime {
                break;
            }
            let store = stores.get(namespace).map_err(internal)?;
            let paths = stores
                .namespace_paths(namespace)
                .map_err(internal)?
                .space(space);
            let keys = store.subject_keys().ok_or_else(|| {
                WorkerError::Internal("frame reclaim requires payload keys".into())
            })?;
            let pass = self.writer.frame_reclaim_pass(namespace, space).await;
            let report = brain_metadata::reclaim_memory_frames(
                &store,
                brain_metadata::RowScope::new(namespace, space),
                &paths,
                keys,
            )
            .map_err(internal)?;
            drop(pass);
            if let Some(refused) = &report.refused_frame {
                tracing::warn!(
                    ?namespace,
                    ?space,
                    ?refused,
                    "frame reclaim refused live frame"
                );
            } else {
                tracing::debug!(?namespace, ?space, ?report, "frame reclaim completed");
            }
            visited += 1;
            self.cursor.set(Some((namespace, space)));
            futures_lite::future::yield_now().await;
        }
        Ok(visited)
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
    use brain_metadata::tables::space::{space_key, SpaceMetadata};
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
    fn disabled_by_default() {
        let (_dir, fx) = fixture();
        let worker = FrameReclaimWorker {
            config: WorkerConfig::defaults_for(WorkerKind::FrameReclaim),
            enabled: false,
            writer: fx.writer,
            cursor: Cell::new(None),
        };
        assert!(!worker.enabled);
        assert!(!worker.config.enabled);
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
            id: MemoryId::pack(0, n, 0),
            text: format!("memory {n}"),
            vector: Box::new([0.25; VECTOR_DIM]),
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
    async fn cycle_reclaims_hard_forgotten_frame_bytes() {
        let (_dir, fx) = fixture();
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
        assert_eq!(worker.run_cycle(&ctx).await.unwrap(), 1);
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
    }
}
