//! Tantivy text-indexer workers.
//!
//! Implements the post-commit text-indexing pipeline.
//!
//! Two indexers per shard (memory + statement), one per lexical scope. Each
//! drains operations for every namespace and routes each operation to that
//! namespace's own index. A namespace's documents are written only to that
//! namespace's index. Both:
//!
//! - Run as detached `glommio::spawn_local` tasks in the shard
//!   executor's default task queue — the same lane the request path
//!   uses.
//! - Use a bounded `flume` channel; on overflow the foreground
//!   awaits the send (backpressure).
//! - Drain via an async loop that borrows writers from a bounded pool; at most
//!   one writer per namespace per scope is open at a time.
//! - Group-commit on N=256 writes OR T=1 s, both overridable through
//!   the `[index]` config keys `tantivy_commit_n` / `tantivy_commit_ms`.
//! - Stamp the brain schema-version payload on
//!   every commit so subsequent opens see a current
//!   version.
//! - Retry once on commit failure, then escalate to shard-fatal
//!   — text indexing is correctness, not best-effort.

pub mod memory;
pub mod rebuild;
pub mod space_scope;
pub mod statement;
pub mod writer_heap;

pub use memory::{
    reindex_with_questions, MemoryTextDispatcher, MemoryTextOp, ReindexError, ReindexOutcome,
};
pub use rebuild::{rebuild_memory_text, rebuild_statements, RebuildError, RebuildReport};
pub use statement::{StatementTextDispatcher, StatementTextOp};

/// Resolves a namespace's lexical index directories through the shard's
/// storage layout. A namespace's lexical index directories sit inside that
/// namespace's own store directory — the one named by the address the shard's
/// `namespaces.catalog` holds for it — and `brain_storage`'s layout is the
/// single definition of where. Two namespaces never resolve to one directory.
#[derive(Debug, Clone)]
pub struct ShardLexicalDirs {
    shard_root: std::path::PathBuf,
}

impl ShardLexicalDirs {
    #[must_use]
    pub fn new(shard_root: impl Into<std::path::PathBuf>) -> Self {
        Self {
            shard_root: shard_root.into(),
        }
    }

    #[must_use]
    pub fn shard_root(&self) -> &std::path::Path {
        &self.shard_root
    }
}

impl brain_index::LexicalDirs for ShardLexicalDirs {
    fn dir(
        &self,
        namespace: brain_core::NamespaceId,
        scope: brain_index::LexicalScope,
    ) -> Result<std::path::PathBuf, brain_index::LexicalOpenError> {
        // A namespace whose address cannot be read has no directory yet, and
        // naming another would put its postings where a neighbour's, or its
        // own once the catalog recovers, belong. The registry caches what it
        // opens, so the refusal is what keeps a transient fault transient.
        let paths = brain_storage::NamespacePaths::resolve(&self.shard_root, namespace).map_err(
            |error| brain_index::LexicalOpenError::Unaddressed {
                namespace,
                reason: error.to_string(),
            },
        )?;
        Ok(match scope {
            brain_index::LexicalScope::MemoryText => paths.memory_text_tantivy(),
            brain_index::LexicalScope::StatementText => paths.statements_tantivy(),
        })
    }
}

/// A registry over `shard_root` at the shard's default caps.
#[must_use]
pub fn lexical_indexes_at(
    shard_root: impl Into<std::path::PathBuf>,
) -> std::sync::Arc<brain_index::LexicalIndexes> {
    std::sync::Arc::new(brain_index::LexicalIndexes::new(
        std::sync::Arc::new(ShardLexicalDirs::new(shard_root)),
        brain_index::DEFAULT_RESIDENT_NAMESPACES,
        brain_index::WriterPermits::new(brain_index::DEFAULT_WRITER_PERMITS),
    ))
}

#[cfg(target_os = "linux")]
pub use memory::spawn_memory_text_indexer_local;
#[cfg(target_os = "linux")]
pub use statement::spawn_statement_text_indexer_local;

use std::time::Duration;

// ---------------------------------------------------------------------------
// Live-rebuild control plane.
//
// A hot tantivy rebuild must take the exclusive per-directory writer lock
// away from the running indexer, rebuild the index from authoritative redb,
// swap it into place, then hand the indexer a writer on the new index — all
// without the read side ever serving stale-mixed lexical data (invariant #7).
// Both per-shard text indexers listen on an `IndexerControl` channel in
// parallel with their op queue so the shard's rebuild dance can drive them.
// ---------------------------------------------------------------------------

/// Control-plane message for a live tantivy rebuild.
#[cfg(target_os = "linux")]
pub enum IndexerControl {
    /// Close one namespace's writer, releasing tantivy's exclusive
    /// per-directory lock so that namespace's index can be rebuilt from
    /// authoritative redb and swapped into place. Every other namespace keeps
    /// draining. Acked once the writer is closed. The namespace's uncommitted
    /// batch is discarded, not flushed: every op in it was applied after its
    /// redb commit, so the authoritative rows are in redb and the rebuild
    /// reconstructs them.
    Quiesce {
        namespace: brain_core::NamespaceId,
        ack: flume::Sender<()>,
    },
    /// Resume draining for one namespace. The indexer asks the registry for
    /// that namespace's handle again, so it picks up the post-swap index and
    /// its commit generation. Acked once running again. A `Resume` for a
    /// namespace that was never quiesced is acked and does nothing.
    Resume {
        namespace: brain_core::NamespaceId,
        ack: flume::Sender<()>,
    },
}

/// Build the group-commit `IndexWriter` shared by both indexers: one writer
/// thread, on the heap [`writer_heap::bytes`] holds for every lexical writer
/// in this process. A caller must hold a [`brain_index::WriterPermit`] before
/// calling it; the permit, not this function, bounds how many writer heaps
/// exist.
#[cfg(target_os = "linux")]
pub(crate) fn build_indexer_writer(
    handle: &brain_index::IndexHandle,
) -> Result<tantivy::IndexWriter, tantivy::TantivyError> {
    handle
        .index
        .writer_with_num_threads(1, writer_heap::bytes())
}

/// A per-scope writer pool that guarantees at most one writer per namespace
/// per scope, and at most `WriterPermits::total()` writer heaps in the process
/// across both scopes and every namespace. A namespace that is not being
/// written to holds no writer, so a thousand-namespace shard allocates no more
/// writer heap than a one-namespace shard under the same write load. Writers
/// sitting in the pool are always freshly committed. When no permit is free,
/// the caller defers; nothing is dropped and no heap is allocated past the
/// pool.
#[cfg(target_os = "linux")]
pub(crate) struct NamespaceWriters<F> {
    indexes: std::sync::Arc<brain_index::LexicalIndexes>,
    scope: brain_index::LexicalScope,
    open: std::collections::HashMap<brain_core::NamespaceId, OpenWriter<F>>,
    quiesced: std::collections::HashSet<brain_core::NamespaceId>,
    clock: u64,
}

#[cfg(target_os = "linux")]
pub(crate) struct OpenWriter<F> {
    pub writer: tantivy::IndexWriter,
    pub fields: F,
    pub commit_gen: std::sync::Arc<std::sync::atomic::AtomicU64>,
    last_used: u64,
    /// Held for as long as the writer exists; dropping it returns the slot to
    /// the pool, so a writer can never outlive its permit.
    _permit: brain_index::WriterPermit,
}

#[cfg(target_os = "linux")]
pub(crate) enum Checkout<F> {
    /// The namespace's writer, removed from the pool. The caller must return
    /// it with `give_back` or drop it with `discard`. Boxed so the three
    /// payload-free variants don't each carry the writer's footprint.
    Ready(Box<OpenWriter<F>>),
    /// This namespace is quiesced for a rebuild. Its ops stay batched.
    Quiesced,
    /// Every writer permit is held and no open writer could be closed to free
    /// one. The caller leaves the batch pending and retries on its next pass.
    NoPermit,
    /// The namespace's index, writer, or schema fields could not be opened or
    /// resolved. The caller logs and drops this namespace's batch only.
    Failed(String),
}

#[cfg(target_os = "linux")]
impl<F> NamespaceWriters<F> {
    pub(crate) fn new(
        indexes: std::sync::Arc<brain_index::LexicalIndexes>,
        scope: brain_index::LexicalScope,
    ) -> Self {
        Self {
            indexes,
            scope,
            open: std::collections::HashMap::new(),
            quiesced: std::collections::HashSet::new(),
            clock: 0,
        }
    }

    pub(crate) fn quiesce(&mut self, namespace: brain_core::NamespaceId) -> bool {
        let was_open = self.open.remove(&namespace).is_some();
        self.quiesced.insert(namespace);
        was_open
    }

    pub(crate) fn resume(&mut self, namespace: brain_core::NamespaceId) -> bool {
        self.quiesced.remove(&namespace)
    }

    pub(crate) fn checkout<R>(
        &mut self,
        namespace: brain_core::NamespaceId,
        resolve: R,
    ) -> Checkout<F>
    where
        R: FnOnce(&brain_index::IndexHandle) -> Result<F, String>,
    {
        if self.quiesced.contains(&namespace) {
            return Checkout::Quiesced;
        }
        if let Some(open) = self.open.remove(&namespace) {
            return Checkout::Ready(Box::new(open));
        }

        let lexical = match self.indexes.get(namespace) {
            Ok(lexical) => lexical,
            Err(error) => return Checkout::Failed(error.to_string()),
        };
        let handle = match self.scope {
            brain_index::LexicalScope::MemoryText => &lexical.memory_text,
            brain_index::LexicalScope::StatementText => &lexical.statements,
        };
        let fields = match resolve(handle) {
            Ok(fields) => fields,
            Err(message) => return Checkout::Failed(message),
        };
        let writers = self.indexes.writers().clone();
        let permit = match writers.try_acquire() {
            Some(permit) => permit,
            None => {
                // Closing an idle writer frees its permit. A writer in the
                // pool holds no uncommitted work, so this loses nothing.
                let least_recent = self
                    .open
                    .iter()
                    .min_by_key(|(_, open)| open.last_used)
                    .map(|(namespace, _)| *namespace);
                if let Some(namespace) = least_recent {
                    drop(self.open.remove(&namespace));
                }
                match writers.try_acquire() {
                    Some(permit) => permit,
                    None => return Checkout::NoPermit,
                }
            }
        };
        let writer = match build_indexer_writer(handle) {
            Ok(writer) => writer,
            Err(error) => return Checkout::Failed(error.to_string()),
        };
        Checkout::Ready(Box::new(OpenWriter {
            writer,
            fields,
            commit_gen: handle.commit_generation_counter(),
            last_used: self.tick(),
            _permit: permit,
        }))
    }

    pub(crate) fn give_back(
        &mut self,
        namespace: brain_core::NamespaceId,
        mut open: OpenWriter<F>,
    ) {
        open.last_used = self.tick();
        self.open.insert(namespace, open);
    }

    /// Drop a writer rather than returning it to the pool, releasing its
    /// permit. A caller whose commit failed uses this so the next pass builds
    /// a fresh writer instead of reusing one in an unknown state.
    #[allow(clippy::unused_self)]
    pub(crate) fn discard(&mut self, open: OpenWriter<F>) {
        drop(open);
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }
}

/// Default queue capacity — bounded queues with
/// capacity 4096 by default.
pub const DEFAULT_QUEUE_CAPACITY: usize = 4096;

/// Default commit cadence — group commit every
/// 256 writes or 1 second, whichever first.
pub const DEFAULT_COMMIT_N: usize = 256;
pub const DEFAULT_COMMIT_MS: u64 = 1000;

/// Commit cadence config. Built from `[index]` config at shard
/// startup via [`CommitPolicy::new`]; hot-reload is post-v1.
#[derive(Debug, Clone, Copy)]
pub struct CommitPolicy {
    pub n_writes: usize,
    pub interval: Duration,
}

impl Default for CommitPolicy {
    fn default() -> Self {
        Self {
            n_writes: DEFAULT_COMMIT_N,
            interval: Duration::from_millis(DEFAULT_COMMIT_MS),
        }
    }
}

impl CommitPolicy {
    /// Build from explicit values (the `[index]` config knobs
    /// `tantivy_commit_n` / `tantivy_commit_ms`, plumbed at shard
    /// startup).
    #[must_use]
    pub fn new(n_writes: usize, interval: Duration) -> Self {
        Self { n_writes, interval }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_policy_default_matches_spec() {
        let p = CommitPolicy::default();
        assert_eq!(p.n_writes, 256);
        assert_eq!(p.interval, Duration::from_millis(1000));
    }

    /// A namespace opened while the catalog is unreadable is refused and not
    /// cached. Once the catalog reads again the same registry opens the
    /// namespace's own directory, so no stand-in index outlives the fault.
    #[test]
    fn an_unreadable_catalog_refuses_the_open_and_caches_nothing() {
        let root = tempfile::tempdir().expect("a shard root");
        let indexes = lexical_indexes_at(root.path());
        // A populated `ns/` is what makes an unreadable catalog a fault and
        // not a fresh shard.
        indexes
            .get(brain_core::NamespaceId::from(2))
            .expect("an addressable namespace opens");
        let catalog = brain_storage::ShardPaths::at(root.path()).namespace_catalog();
        let good = std::fs::read(&catalog).expect("the catalog was written");
        std::fs::write(&catalog, b"not a catalog").expect("corrupt the catalog");

        let namespace = brain_core::NamespaceId::from(1);
        let refused = indexes.get(namespace);
        assert!(
            matches!(
                refused,
                Err(brain_index::LexicalOpenError::Unaddressed { .. })
            ),
            "an unaddressable namespace must be refused, got {refused:?}",
        );
        assert!(!indexes.is_resident(namespace), "a refusal caches nothing");

        std::fs::write(&catalog, good).expect("repair the catalog");
        indexes
            .get(namespace)
            .expect("the open succeeds once it can be addressed");
        let own = brain_storage::NamespacePaths::resolve(root.path(), namespace)
            .expect("the namespace's address")
            .memory_text_tantivy();
        assert!(
            own.is_dir(),
            "the index lives in the namespace's own directory"
        );
        let strays: Vec<_> = std::fs::read_dir(root.path().join(brain_storage::NS_DIR))
            .expect("the ns directory")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().starts_with('.'))
            .collect();
        assert!(
            strays.is_empty(),
            "no reserved stand-in directory: {strays:?}"
        );
    }
}
