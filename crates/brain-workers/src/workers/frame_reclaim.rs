//! Reclaims dead memory-frame bytes under per-space write exclusion.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::frames::reclaim::{reclaim_memory_frames_bounded, ReclaimCursor};
use brain_metadata::tables::space::{space_range_bounds, SPACES_TABLE};
use brain_metadata::tables::vector_pointer::memory_vector_pointer_scan_space;
use brain_ops::RealWriterHandle;
use brain_storage::frames::{segment::read_tip, Tip};

use crate::{Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

type PointerState = Vec<(
    [u8; 16],
    Option<brain_core::SubjectId>,
    brain_metadata::VectorPointer,
)>;

struct SweepSnapshot {
    tip: Tip,
    active_len: u64,
    pointers: PointerState,
}

impl SweepSnapshot {
    fn read(
        store: &brain_metadata::MetadataDb,
        scope: brain_metadata::RowScope,
        paths: &brain_storage::layout::SpacePaths,
    ) -> Result<Self, WorkerError> {
        let tip = read_tip(paths).map_err(internal)?;
        let active_len = match std::fs::metadata(paths.vector_segment(tip.sequence)) {
            Ok(metadata) => metadata.len(),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && tip == Tip::empty() => 0,
            Err(error) => return Err(internal(error)),
        };
        Ok(Self {
            tip,
            active_len,
            pointers: pointer_state(store, scope)?,
        })
    }

    fn matches(&self, current: &Self) -> bool {
        self.tip == current.tip
            && self.active_len == current.active_len
            && self.pointers == current.pointers
    }

    fn extended_by_append(&self, current: &Self) -> bool {
        if self.tip.sequence != current.tip.sequence
            || self.tip.frames >= current.tip.frames
            || self.tip.rows >= current.tip.rows
            || self.active_len >= current.active_len
        {
            return false;
        }

        let mut previous = self.pointers.iter().peekable();
        for entry in &current.pointers {
            if previous.peek().is_some_and(|old| *old == entry) {
                previous.next();
                continue;
            }
            let pointer = &entry.2;
            if pointer.segment != self.tip.sequence || pointer.frame_offset < self.active_len {
                return false;
            }
        }
        previous.next().is_none()
    }
}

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

fn pointer_state(
    store: &brain_metadata::MetadataDb,
    scope: brain_metadata::RowScope,
) -> Result<PointerState, WorkerError> {
    Ok(
        memory_vector_pointer_scan_space(&store.read_txn().map_err(internal)?, scope)
            .map_err(internal)?
            .into_iter()
            .map(|(row, pointer)| (row.memory_id_bytes, row.subject(), pointer))
            .collect(),
    )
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

pub struct FrameReclaimWorker {
    config: WorkerConfig,
    knobs: FrameReclaimKnobs,
    enabled: bool,
    writer: Arc<RealWriterHandle>,
    cursor: Cell<Option<(NamespaceId, SpaceId)>>,
    sweeps: RefCell<HashMap<(NamespaceId, SpaceId), SpaceSweep>>,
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
            cursor: Cell::new(None),
            sweeps: RefCell::new(HashMap::new()),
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

    /// Appends preserve an in-flight sweep and require another sweep before
    /// the space can be cached as clean. Other changes invalidate coverage.
    /// A refusal discards the continuation and requires a fresh sweep.
    async fn reclaim_once(&self, ctx: &WorkerContext) -> Result<usize, WorkerError> {
        if !self.enabled
            || !self.config.enabled
            || self.config.batch_size == 0
            || self.knobs.frame_ceiling == 0
        {
            return Ok(0);
        }
        let start = Instant::now();
        let stores = &ctx.ops.executor.stores;
        let discovery_stores = stores.clone();
        let mut spaces = self
            .writer
            .run_frame_reclaim_discovery(move || {
                let mut spaces = Vec::new();
                for (namespace, store) in discovery_stores.sweep_open_namespaces() {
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
                Ok::<_, WorkerError>(spaces)
            })
            .await
            .map_err(internal)??;
        self.sweeps.borrow_mut().retain(|(namespace, space), _| {
            spaces
                .binary_search_by_key(
                    &(namespace.raw(), *space.0.as_bytes()),
                    |(namespace, space)| (namespace.raw(), *space.0.as_bytes()),
                )
                .is_ok()
        });
        if let Some((namespace, space)) = self.cursor.get() {
            let cursor = (namespace.raw(), *space.0.as_bytes());
            let split = spaces.partition_point(|(namespace, space)| {
                (namespace.raw(), *space.0.as_bytes()) <= cursor
            });
            spaces.rotate_left(split);
        }
        let mut visited = 0;
        // Each cycle acquires exclusion for at most batch_size spaces; each
        // pass inspects at most frame_ceiling source frames.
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
            self.cursor.set(Some((namespace, space)));
            let scope = brain_metadata::RowScope::new(namespace, space);
            let previous = self.sweeps.borrow_mut().remove(&(namespace, space));
            let current = SweepSnapshot::read(&store, scope, &paths)?;
            let (cursor, appended) = match previous {
                Some(SpaceSweep {
                    snapshot,
                    progress: SweepProgress::Complete,
                }) if snapshot.matches(&current) => {
                    self.sweeps.borrow_mut().insert(
                        (namespace, space),
                        SpaceSweep {
                            snapshot: current,
                            progress: SweepProgress::Complete,
                        },
                    );
                    drop(pass);
                    futures_lite::future::yield_now().await;
                    continue;
                }
                Some(SpaceSweep {
                    snapshot,
                    progress: SweepProgress::InFlight { cursor, appended },
                }) => {
                    if snapshot.matches(&current) {
                        (Some(cursor), appended)
                    } else if snapshot.extended_by_append(&current) {
                        (Some(cursor), true)
                    } else {
                        (None, false)
                    }
                }
                _ => (None, false),
            };
            drop(current);
            let report = reclaim_memory_frames_bounded(
                &store,
                scope,
                &paths,
                keys,
                self.knobs.frame_ceiling,
                cursor,
            )
            .map_err(WorkerError::FrameReclaim)?;
            if let Some(refusal) = report.refused_frame {
                return Err(WorkerError::FrameReclaimRefused {
                    namespace,
                    space,
                    refusal,
                });
            }
            if !report.restart_required {
                let progress = match report.next_batch.clone() {
                    Some(cursor) => Some(SweepProgress::InFlight { cursor, appended }),
                    None if report.space_complete && !appended => Some(SweepProgress::Complete),
                    None => None,
                };
                if let Some(progress) = progress {
                    let snapshot = SweepSnapshot::read(&store, scope, &paths)?;
                    self.sweeps
                        .borrow_mut()
                        .insert((namespace, space), SpaceSweep { snapshot, progress });
                }
            }
            drop(pass);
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
            visited += 1;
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
            knobs: FrameReclaimKnobs::default(),
            enabled: false,
            writer: fx.writer,
            cursor: Cell::new(None),
            sweeps: RefCell::new(HashMap::new()),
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
        let pointers =
            pointer_state(&store, brain_metadata::RowScope::new(namespace, space)).unwrap();
        let second = pointer(&store, 2);
        write_memory(&writer, namespace, space, 4).await;
        let p = pointer(&store, 4);
        let segment = VectorSegment::open_read_only(&paths, space, p.segment).unwrap();
        let (_, forgotten_seal) = segment.read_at(p.frame_offset).unwrap();
        drop(segment);
        forget_memory(&writer, namespace, space, 4).await;
        assert_ne!(read_tip(&paths).unwrap(), tip);
        assert_eq!(
            pointer_state(&store, brain_metadata::RowScope::new(namespace, space)).unwrap(),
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
        let first_cursor = worker.sweeps.borrow()[&(namespace, spaces[0])]
            .cursor()
            .cloned();
        worker.run_cycle(&ctx).await.unwrap();
        assert_eq!(
            worker.sweeps.borrow()[&(namespace, spaces[0])].cursor(),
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
        assert!(worker.sweeps.borrow()[&(namespace, space)]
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
        assert!(
            pointer_state(&store, brain_metadata::RowScope::new(namespace, space))
                .unwrap()
                .is_empty()
        );
    }
}
