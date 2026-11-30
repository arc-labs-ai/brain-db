//! Tantivy text-indexer workers.
//!
//! Implements the post-commit text-indexing pipeline.
//!
//! Two indexers per shard (memory + statement), one per lexical scope. Each
//! drains operations for every space and routes each operation to that
//! space's own index. A space's documents are written only to that space's
//! index. Both:
//!
//! - Run as detached `glommio::spawn_local` tasks in the shard
//!   executor's default task queue — the same lane the request path
//!   uses.
//! - Use a bounded `flume` channel; on overflow the foreground
//!   awaits the send (backpressure).
//! - Drain via an async loop that borrows writers from a bounded pool; at most
//!   one writer per space per scope is open at a time.
//! - Group-commit on N=256 writes OR T=1 s, both overridable through
//!   the `[index]` config keys `tantivy_commit_n` / `tantivy_commit_ms`.
//! - Stamp the brain schema-version payload on
//!   every commit so subsequent opens see a current
//!   version.
//! - Retry once on commit failure, then escalate to shard-fatal
//!   — text indexing is correctness, not best-effort.

pub mod memory;
pub mod rebuild;
pub mod statement;
pub mod writer_heap;

pub use memory::{
    reindex_with_questions, MemoryTextDispatcher, MemoryTextOp, ReindexError, ReindexOutcome,
};
pub use rebuild::{rebuild_memory_text, rebuild_statements, RebuildError, RebuildReport};
pub use statement::{StatementTextDispatcher, StatementTextOp};

/// Resolves a space's lexical index directories through the shard's storage
/// layout. A space's lexical index directories sit inside that space's own
/// directory, and `brain_storage`'s layout is the single definition of where.
/// Two spaces never resolve to one directory.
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
        key: brain_index::LexicalKey,
        scope: brain_index::LexicalScope,
    ) -> std::path::PathBuf {
        let paths = brain_storage::SpacePaths::at(&self.shard_root, key.namespace, key.space_ord);
        match scope {
            brain_index::LexicalScope::MemoryText => paths.memory_text_tantivy(),
            brain_index::LexicalScope::StatementText => paths.statements_tantivy(),
        }
    }
}

/// The caller's own space's lexical index, or `None` (logged) when its
/// ordinal cannot be read — the op is then skipped, as every other indexer
/// dispatch failure is: the rows are in redb and a rebuild restores the index.
pub(crate) fn caller_lexical_key(ctx: &crate::OpsContext) -> Option<brain_index::LexicalKey> {
    let namespace = ctx.executor.caller_namespace;
    match ctx
        .executor
        .stores
        .space_ord(namespace, ctx.executor.caller_space)
    {
        Ok(ord) => Some(brain_index::LexicalKey::new(namespace, ord)),
        Err(error) => {
            tracing::warn!(
                target: "brain_ops::text_indexer",
                namespace = namespace.raw(),
                %error,
                "caller's space ordinal unreadable; lexical op skipped",
            );
            None
        }
    }
}

/// A registry over `shard_root` at the shard's default caps.
#[must_use]
pub fn lexical_indexes_at(
    shard_root: impl Into<std::path::PathBuf>,
) -> std::sync::Arc<brain_index::LexicalIndexes> {
    std::sync::Arc::new(brain_index::LexicalIndexes::new(
        std::sync::Arc::new(ShardLexicalDirs::new(shard_root)),
        brain_index::DEFAULT_RESIDENT_SPACES,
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
    /// Close one space's writer, releasing tantivy's exclusive
    /// per-directory lock so that space's index can be rebuilt from
    /// authoritative redb and swapped into place. Every other space keeps
    /// draining. Acked once the writer is closed. The space's uncommitted
    /// batch is discarded, not flushed: every op in it was applied after its
    /// redb commit, so the authoritative rows are in redb and the rebuild
    /// reconstructs them.
    Quiesce {
        key: brain_index::LexicalKey,
        ack: flume::Sender<()>,
    },
    /// Resume draining for one space. The indexer asks the registry for
    /// that space's handle again, so it picks up the post-swap index and
    /// its commit generation. Acked once running again. A `Resume` for a
    /// space that was never quiesced is acked and does nothing.
    Resume {
        key: brain_index::LexicalKey,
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

/// A per-scope writer pool that guarantees at most one writer per space per
/// scope, and at most `WriterPermits::total()` writer heaps in the process
/// across both scopes and every space. A space that is not being written to
/// holds no writer, so a thousand-space shard allocates no more writer heap
/// than a one-space shard under the same write load. Writers
/// sitting in the pool are always freshly committed. When no permit is free,
/// the caller defers; nothing is dropped and no heap is allocated past the
/// pool.
#[cfg(target_os = "linux")]
pub(crate) struct SpaceWriters<F> {
    indexes: std::sync::Arc<brain_index::LexicalIndexes>,
    scope: brain_index::LexicalScope,
    open: std::collections::HashMap<brain_index::LexicalKey, OpenWriter<F>>,
    quiesced: std::collections::HashSet<brain_index::LexicalKey>,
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
    /// The space's writer, removed from the pool. The caller must return
    /// it with `give_back` or drop it with `discard`. Boxed so the three
    /// payload-free variants don't each carry the writer's footprint.
    Ready(Box<OpenWriter<F>>),
    /// This space is quiesced for a rebuild. Its ops stay batched.
    Quiesced,
    /// Every writer permit is held and no open writer could be closed to free
    /// one. The caller leaves the batch pending and retries on its next pass.
    NoPermit,
    /// The space's index, writer, or schema fields could not be opened or
    /// resolved. The caller logs and drops this space's batch only.
    Failed(String),
}

#[cfg(target_os = "linux")]
impl<F> SpaceWriters<F> {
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

    pub(crate) fn quiesce(&mut self, key: brain_index::LexicalKey) -> bool {
        let was_open = self.open.remove(&key).is_some();
        self.quiesced.insert(key);
        was_open
    }

    pub(crate) fn resume(&mut self, key: brain_index::LexicalKey) -> bool {
        self.quiesced.remove(&key)
    }

    pub(crate) fn checkout<R>(&mut self, key: brain_index::LexicalKey, resolve: R) -> Checkout<F>
    where
        R: FnOnce(&brain_index::IndexHandle) -> Result<F, String>,
    {
        if self.quiesced.contains(&key) {
            return Checkout::Quiesced;
        }
        if let Some(open) = self.open.remove(&key) {
            return Checkout::Ready(Box::new(open));
        }

        let lexical = match self.indexes.get(key) {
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
                    .map(|(key, _)| *key);
                if let Some(key) = least_recent {
                    drop(self.open.remove(&key));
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

    pub(crate) fn give_back(&mut self, key: brain_index::LexicalKey, mut open: OpenWriter<F>) {
        open.last_used = self.tick();
        self.open.insert(key, open);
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

    /// Two spaces of one namespace get two index directories, each under its
    /// own space directory, and a space-scoped read never returns the sibling
    /// space's row — even for a term both spaces hold and with no filter.
    #[test]
    fn each_space_has_its_own_lexical_index() {
        use brain_core::{MemoryId, NamespaceId};
        use brain_index::{
            LexicalDirs, LexicalKey, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
            LexicalScope, RankedItemId, TantivyLexicalRetriever,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let ns = NamespaceId::from(7);
        let (one, two) = (LexicalKey::new(ns, 1), LexicalKey::new(ns, 2));
        let indexes = lexical_indexes_at(dir.path());
        let dirs = ShardLexicalDirs::new(dir.path());

        let mut ids = Vec::new();
        for key in [one, two] {
            let space = brain_storage::SpacePaths::at(dir.path(), ns, key.space_ord);
            assert_eq!(
                dirs.dir(key, LexicalScope::MemoryText),
                space.memory_text_tantivy()
            );
            assert_eq!(
                dirs.dir(key, LexicalScope::StatementText),
                space.statements_tantivy()
            );
            let handle = &indexes.get(key).expect("open space").memory_text;
            assert!(space.memory_text_tantivy().join("meta.json").exists());
            assert!(space.statements_tantivy().join("meta.json").exists());

            let id = MemoryId::pack_in(ns.raw(), key.space_ord, 1, 0);
            let schema = handle.index.schema();
            let field = |name| schema.get_field(name).expect("field");
            let mut doc = tantivy::TantivyDocument::default();
            doc.add_bytes(field("memory_id"), &id.raw().to_be_bytes());
            doc.add_text(field("text"), "sharedword");
            doc.add_bytes(field("space_id"), &[key.space_ord as u8; 16]);
            doc.add_u64(field("kind"), 0);
            doc.add_u64(field("created_at"), 0);
            doc.add_u64(field("session"), 0);
            let mut writer = handle
                .index
                .writer_with_num_threads(1, 15_000_000)
                .expect("writer");
            writer.add_document(doc).expect("add");
            writer.commit().expect("commit");
            handle.bump_commit_generation();
            ids.push(RankedItemId::Memory(id));
        }
        assert_ne!(
            dirs.dir(one, LexicalScope::MemoryText),
            dirs.dir(two, LexicalScope::MemoryText)
        );

        let retriever = TantivyLexicalRetriever::new(indexes);
        let query = LexicalQuery {
            terms: vec!["sharedword".into()],
            ..Default::default()
        };
        let read = |ords: &[u16]| -> Vec<RankedItemId> {
            retriever
                .retrieve(
                    ns,
                    ords,
                    &query,
                    LexicalScope::MemoryText,
                    &LexicalRetrieverConfig::default(),
                )
                .expect("retrieve")
                .into_iter()
                .map(|hit| hit.id)
                .collect()
        };
        assert_eq!(read(&[1]), vec![ids[0]], "space 1 reads its own row only");
        assert_eq!(read(&[2]), vec![ids[1]], "space 2 reads its own row only");
        let mut both = read(&[1, 2]);
        both.sort_by_key(|id| format!("{id:?}"));
        let mut want = ids.clone();
        want.sort_by_key(|id| format!("{id:?}"));
        assert_eq!(both, want, "a namespace-wide read fans out over both");
    }
}
