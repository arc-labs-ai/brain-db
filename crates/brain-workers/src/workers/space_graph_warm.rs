//! Per-space graph warm worker.
//!
//! A read scoped to one tenant too large for an exact scan walks that
//! tenant's own HNSW graph. No query builds that graph — a query over a
//! space whose graph does not yet cover it is served by the shared graph and
//! marks the space — so this worker is what makes the per-space lane
//! available, and index construction costs no caller latency.
//!
//! The worker guarantees that a marked space's graph is built without a
//! caller waiting for it, and that the build never holds the shard's
//! executor: folding runs in
//! [`brain_ops::index::semantic_retriever::SPACE_GRAPH_WARM_BUDGET`]-vector
//! chunks with a yield between them, and stops at the cycle's runtime bound
//! or on shutdown. A space left part-folded resumes on the next cycle; a
//! query never reads a part-folded graph, because coverage is proved against
//! the space's whole timeline on every read.
//!
//! ## Why its own cadence
//!
//! Graph construction is bursty and finite — a space is folded once, then its
//! graph only absorbs new writes — while a rebuild decision is periodic
//! forever. The two want opposite clocks: construction wants a short interval
//! so a cold tenant's degraded window is short, and a generous per-cycle
//! bound so a large space finishes in one pass; a whole-index rebuild wants a
//! long interval, because firing it ten times as often is ten whole-index
//! rebuilds.
//!
//! A cycle with nothing marked costs one metadata read transaction, one table
//! open and one lock acquisition: a covered graph is filtered out of the warm
//! order, so there is no per-space scan and nothing to allocate. A shard with
//! no large spaces therefore pays the short interval and nothing else.

use std::future::Future;
use std::pin::Pin;
use std::time::Instant;

use tracing::trace;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

pub struct SpaceGraphWarmWorker {
    config: WorkerConfig,
}

impl SpaceGraphWarmWorker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::SpaceGraphWarm),
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }
}

impl Default for SpaceGraphWarmWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl Worker for SpaceGraphWarmWorker {
    fn name(&self) -> &'static str {
        WorkerKind::SpaceGraphWarm.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::SpaceGraphWarm
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_warm_cycle(self, ctx))
    }
}

/// Fold the per-space graphs the read path asked for, and report how many
/// vectors this cycle folded.
pub async fn do_warm_cycle(
    worker: &SpaceGraphWarmWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let budget = worker.config.max_runtime;
    let start = Instant::now();
    let mut warmed = 0usize;
    loop {
        if ctx.is_shutdown() || start.elapsed() >= budget {
            break;
        }
        let folded = ctx
            .ops
            .semantic_retriever
            .warm_space_graphs(brain_ops::index::semantic_retriever::SPACE_GRAPH_WARM_BUDGET);
        if folded == 0 {
            break;
        }
        warmed += folded;
        glommio::executor().yield_if_needed().await;
    }
    if warmed > 0 {
        trace!(warmed, "per-space graphs warmed");
    }
    Ok(warmed)
}

#[cfg(test)]
mod tests {
    //! The per-space graph build runs here, not on a query. These pin the
    //! wiring a cold tenant depends on: the worker reaches the shard's
    //! semantic retriever, folds the space the read path marked, and reports
    //! what it folded.

    use std::rc::Rc;

    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::{
        SemanticFilters, SemanticFiltersConfigSlot, SemanticQuery, SemanticRetrieverConfig,
        SemanticScope, SpaceVectorSource,
    };
    use brain_metadata::tables::memory::{
        space_timeline_key, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    };
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_ops::index::semantic_retriever::{SPACE_BRUTEFORCE_MAX, SPACE_GRAPH_WARM_BUDGET};
    use brain_ops::OpsContext;
    use brain_planner::executor::context::NamespaceStores;

    use super::{do_warm_cycle, SpaceGraphWarmWorker};
    use crate::context::WorkerContext;

    /// Embedder that answers every text with one fixed vector, so the test
    /// can aim a cue at a planted memory.
    struct FixedDispatcher;

    impl Dispatcher for FixedDispatcher {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok(cue()) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(texts.iter().map(|_| cue()).collect()) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0u8; 16]
        }
    }

    /// Empty arena: the single-space lanes read the live by-id vector store,
    /// never the arena. Its handle is only the shard-read-path marker.
    struct EmptyArena;

    impl SpaceVectorSource for EmptyArena {
        fn vector_at(&self, _slot: u64, _expected_version: u32) -> Option<[f32; VECTOR_DIM]> {
            None
        }
    }

    fn cue() -> [f32; VECTOR_DIM] {
        let mut v = [0.0f32; VECTOR_DIM];
        v[0] = 1.0;
        v
    }

    fn vector_for(n: usize) -> [f32; VECTOR_DIM] {
        let mut v = [0.0f32; VECTOR_DIM];
        let t = n as f32 / 256.0;
        v[0] = (1.0 - t * t).sqrt();
        v[1 + (n % (VECTOR_DIM - 1))] = t;
        v
    }

    /// Plant a memory in `space`'s own row store, under an id carrying that
    /// space's ordinal — the store a read over the space resolves.
    fn plant(fx: &Fixture, slot: u64, space: SpaceId, vector: [f32; VECTOR_DIM]) {
        let namespace = brain_core::NamespaceId::SYSTEM;
        let metadata = fx.stores.space(namespace, space).unwrap();
        let ord = fx.stores.space_ord(namespace, space).unwrap();
        let id = MemoryId::pack_in(namespace.raw(), ord, slot, 1);
        let row = MemoryMetadata::new_active(
            id,
            namespace,
            space,
            SessionId::from(0),
            id.slot(),
            id.version(),
            None,
            brain_core::TrustTier::Observed,
            MemoryKind::Semantic,
            [0u8; 16],
            0.5,
            0,
            slot * 1_000_000,
        );
        let space_bytes: [u8; 16] = space.into();
        let wtxn = metadata.write_txn().unwrap();
        {
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&id.raw().to_be_bytes(), &row)
                .unwrap();
            let key = space_timeline_key(
                namespace.raw(),
                space_bytes,
                slot * 1_000_000,
                0,
                id.raw().to_be_bytes(),
            );
            wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                .unwrap()
                .insert(&key[..], &())
                .unwrap();
            let mut bytes = Vec::with_capacity(VECTOR_DIM * 4);
            for f in &vector {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            // Sealed against the row written just above: the little-endian
            // run is the plaintext, not the stored value.
            brain_metadata::tables::memory_payload::put_vector_self_scoped(
                &wtxn,
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                id,
                &bytes,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// Declare a row count past the exact-scan cap, which is what routes the
    /// space to its own graph. The space registry is the namespace's own
    /// (`ns.meta`).
    fn register_space(fx: &Fixture, space: SpaceId) {
        let metadata = fx
            .stores
            .namespace(brain_core::NamespaceId::SYSTEM)
            .unwrap();
        let space_bytes: [u8; 16] = space.into();
        let mut meta = SpaceMetadata::new(0, String::new(), None);
        meta.memory_count = SPACE_BRUTEFORCE_MAX + 1;
        let wtxn = metadata.write_txn().unwrap();
        {
            wtxn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(
                    &space_key(brain_core::NamespaceId::SYSTEM.raw(), space_bytes),
                    &meta,
                )
                .unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn space_query(space: SpaceId) -> SemanticRetrieverConfig {
        SemanticRetrieverConfig {
            top_k: 10,
            filters: SemanticFiltersConfigSlot(SemanticFilters {
                namespace_id: brain_core::NamespaceId::SYSTEM.raw(),
                space_ids: vec![space],
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn read(ops: &OpsContext, space: SpaceId) -> usize {
        ops.semantic_retriever
            .retrieve(
                &SemanticQuery::Vector(Box::new(cue())),
                SemanticScope::Memory,
                &space_query(space),
                Some(&EmptyArena),
            )
            .expect("retrieve")
            .len()
    }

    struct Fixture {
        stores: NamespaceStores,
        ops: Rc<OpsContext>,
        _tempdir: tempfile::TempDir,
    }

    fn build_fixture() -> Fixture {
        let tempdir = tempfile::tempdir().unwrap();

        let fx = crate::test_support::shard_fixture(
            tempdir.path(),
            Arc::new(FixedDispatcher) as Arc<dyn Dispatcher>,
        );
        let stores = fx.executor.stores.clone();
        let executor = fx.executor;

        let ops = Rc::new(brain_ops::test_support::ops_context_for_tests(
            executor,
            tempdir.path(),
        ));
        Fixture {
            stores,
            ops,
            _tempdir: tempdir,
        }
    }

    fn glommio_run<F, Fut, T>(f: F) -> T
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = T> + 'static,
        T: Send + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .name("space-graph-warm-test")
            .spawn(move || async move { f().await })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor join")
    }

    /// A cycle folds the space the read path marked, and the space is served
    /// by its own graph afterwards. The shared HNSW is empty, so a hit can
    /// only have come from that graph.
    #[test]
    fn a_cycle_builds_the_space_a_query_marked() {
        let folded_and_hits = glommio_run(|| async {
            let fx = build_fixture();
            let space = SpaceId::new();
            let rows = SPACE_GRAPH_WARM_BUDGET + 8;
            for n in 1..=rows {
                plant(&fx, n as u64, space, vector_for(n));
            }
            register_space(&fx, space);

            // The query marks the space and is served by the shared graph,
            // which holds nothing.
            let before = read(&fx.ops, space);

            let worker = SpaceGraphWarmWorker::new();
            let wctx = WorkerContext {
                ops: fx.ops.clone(),
                shutdown: Arc::new(AtomicBool::new(false)),
            };
            let folded = do_warm_cycle(&worker, &wctx).await.expect("cycle");

            let after = read(&fx.ops, space);
            (before, folded, after, rows)
        });
        let (before, folded, after, rows) = folded_and_hits;
        assert_eq!(before, 0, "no query builds the graph");
        assert_eq!(
            folded, rows,
            "the cycle folds every row the space's timeline lists"
        );
        assert_eq!(after, 10, "the space's own graph fills top_k");
    }

    /// With nothing marked, a cycle folds nothing — the pass costs an idle
    /// shard one empty look at its resident graphs.
    #[test]
    fn a_cycle_with_no_marked_space_folds_nothing() {
        let folded = glommio_run(|| async {
            let fx = build_fixture();
            let worker = SpaceGraphWarmWorker::new();
            let wctx = WorkerContext {
                ops: fx.ops.clone(),
                shutdown: Arc::new(AtomicBool::new(false)),
            };
            do_warm_cycle(&worker, &wctx).await.expect("cycle")
        });
        assert_eq!(folded, 0);
    }

    /// A covered space is folded once: a second cycle over the same space
    /// finds nothing left, so a shard whose tenants are all built pays only
    /// the empty look.
    #[test]
    fn a_covered_space_is_not_refolded() {
        let (first, second) = glommio_run(|| async {
            let fx = build_fixture();
            let space = SpaceId::new();
            for n in 1..=(SPACE_GRAPH_WARM_BUDGET + 8) {
                plant(&fx, n as u64, space, vector_for(n));
            }
            register_space(&fx, space);
            read(&fx.ops, space);

            let worker = SpaceGraphWarmWorker::new();
            let wctx = WorkerContext {
                ops: fx.ops.clone(),
                shutdown: Arc::new(AtomicBool::new(false)),
            };
            let first = do_warm_cycle(&worker, &wctx).await.expect("cycle");
            let second = do_warm_cycle(&worker, &wctx).await.expect("cycle");
            (first, second)
        });
        assert_eq!(first, SPACE_GRAPH_WARM_BUDGET + 8);
        assert_eq!(second, 0, "a covered graph has nothing left to fold");
    }

    /// A cycle asked to stop folds nothing, so shutdown is not held open by
    /// a build.
    #[test]
    fn a_shutdown_cycle_folds_nothing() {
        let folded = glommio_run(|| async {
            let fx = build_fixture();
            let space = SpaceId::new();
            // More rows than a query absorbs, so the space genuinely has a
            // build outstanding when the cycle is asked to stop.
            for n in 1..=(SPACE_GRAPH_WARM_BUDGET + 8) {
                plant(&fx, n as u64, space, vector_for(n));
            }
            register_space(&fx, space);
            read(&fx.ops, space);

            let worker = SpaceGraphWarmWorker::new();
            let wctx = WorkerContext {
                ops: fx.ops.clone(),
                shutdown: Arc::new(AtomicBool::new(true)),
            };
            do_warm_cycle(&worker, &wctx).await.expect("cycle")
        });
        assert_eq!(folded, 0);
    }

    /// The cadence the warm pass runs on is its own, not the rebuild
    /// decision's: a cold tenant's degraded window is the warm interval, and
    /// a large space finishes inside one warm cycle.
    #[test]
    fn the_warm_cadence_is_not_the_rebuild_cadence() {
        use crate::config::WorkerConfig;
        let warm = WorkerConfig::defaults_for(crate::config::WorkerKind::SpaceGraphWarm);
        let rebuild = WorkerConfig::defaults_for(crate::config::WorkerKind::HnswMaintenance);
        assert!(
            warm.interval < rebuild.interval,
            "a marked space must not wait a rebuild interval for its graph"
        );
        assert!(
            warm.max_runtime > rebuild.max_runtime,
            "a space's build must fit one cycle rather than span several"
        );
    }
}
