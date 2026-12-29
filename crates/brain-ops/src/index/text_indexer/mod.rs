//! Tantivy text-indexer workers.
//!
//! Implements the post-commit text-indexing pipeline.
//!
//! Two indexers per shard (memory + statement), one per lexical scope. Each
//! drains operations for every space on the shard and routes each operation to
//! the index of the `(namespace, space)` it names. A space's documents are
//! written only to that space's own index. Both:
//!
//! - Run as detached `glommio::spawn_local` tasks in the shard
//!   executor's default task queue — the same lane the request path
//!   uses.
//! - Use a bounded `flume` channel; on overflow the foreground
//!   awaits the send (backpressure).
//! - Drain via an async loop that borrows writers from a bounded pool; at most
//!   one writer per space per scope is open at a time, and at most
//!   `WriterPermits::total()` across the process.
//! - Group-commit on N=256 writes OR T=1 s, both overridable through
//!   the `[index]` config keys `tantivy_commit_n` / `tantivy_commit_ms`.
//! - Record the stemming language in every commit payload.
//! - Retry once on commit failure, then escalate to shard-fatal
//!   — text indexing is correctness, not best-effort.
//! - Erase a deleted space by closing its writer and removing its index
//!   directory after the delete commits, so its plaintext leaves the disk
//!   before the purge is acked.

#[cfg(all(test, target_os = "linux"))]
mod erase;
pub mod memory;
pub mod merge_policy;
#[cfg(target_os = "linux")]
mod purge;
pub mod rebuild;
pub mod statement;
mod updates;
pub mod writer_heap;
#[cfg(target_os = "linux")]
mod writers;

pub use memory::{MemoryTextDispatcher, MemoryTextOp, ReindexError};
pub use rebuild::{
    rebuild_memory_text, rebuild_statements, RebuildError, RebuildReport, RebuildSnapshot,
};
pub use statement::{
    project_lexical_subject, read_statement_tail, StatementIndexerReady, StatementTailError,
    StatementTextDispatcher, StatementTextOp,
};
pub use updates::{FactContribution, LexicalChange, LexicalUpdates, MemoryFact};
#[cfg(target_os = "linux")]
use writers::{Checkout, OpenWriter, SpaceWriters};

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use brain_index::tantivy_shard::KeyedLexicalDirectory;
use brain_index::{
    LexicalCipher, LexicalCipherError, LexicalDirs, LexicalGenerationIdentity, LexicalOpenError,
    LexicalScope, SpaceAddress,
};

/// Resolves a space's lexical index directories through the shard's storage
/// layout. A space's lexical index directories sit inside that space's own
/// directory, under the namespace directory named by the address the shard's
/// `namespaces.catalog` holds for it; `brain_storage`'s layout is the single
/// definition of where. Two spaces never resolve to one directory.
#[derive(Debug, Clone)]
pub struct ShardLexicalLayout {
    catalog: Arc<brain_storage::NamespaceCatalog>,
}

impl ShardLexicalLayout {
    #[must_use]
    pub fn new(catalog: Arc<brain_storage::NamespaceCatalog>) -> Self {
        Self { catalog }
    }

    fn dir(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<PathBuf, LexicalOpenError> {
        use brain_storage::layout::{MEMORY_TEXT_TANTIVY_DIR, STATEMENTS_TANTIVY_DIR};
        use brain_storage::{NamespaceUuid, SpaceGenerationPaths, SpaceIdentity};

        let paths = self.namespace_paths(space)?;
        let refuse = |reason| LexicalOpenError::Unaddressed { space, reason };
        let generation = SpaceIdentity::new(
            NamespaceUuid::from_bytes(*identity.namespace()),
            space.space(),
            uuid::Uuid::from_bytes(*identity.generation()),
        )
        .map_err(|error| refuse(error.to_string()))?;
        let paths = SpaceGenerationPaths::new(self.catalog.shard_root(), &paths, generation)
            .map_err(|error| refuse(error.to_string()))?;
        let leaf = match scope {
            LexicalScope::MemoryText => MEMORY_TEXT_TANTIVY_DIR,
            LexicalScope::StatementText => STATEMENTS_TANTIVY_DIR,
        };
        Ok(paths.derived().join(leaf))
    }

    fn namespace_paths(
        &self,
        space: SpaceAddress,
    ) -> Result<brain_storage::NamespacePaths, LexicalOpenError> {
        self.catalog
            .lookup(space.namespace())
            .ok_or_else(|| LexicalOpenError::Unaddressed {
                space,
                reason: brain_storage::NamespaceCatalogError::UnknownNamespace(
                    space.namespace().raw(),
                )
                .to_string(),
            })
    }
}

/// Resolves the shard's active placement and existing generation custody.
pub trait ShardLexicalKeys: fmt::Debug + Send + Sync {
    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError>;

    fn cipher(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<Arc<dyn LexicalCipher>, LexicalOpenError>;
}

#[derive(Debug, Clone)]
pub struct ShardLexicalDirs {
    layout: ShardLexicalLayout,
    keys: Arc<dyn ShardLexicalKeys>,
}

impl ShardLexicalDirs {
    #[must_use]
    pub fn new(layout: ShardLexicalLayout, keys: Arc<dyn ShardLexicalKeys>) -> Self {
        Self { layout, keys }
    }
}

impl LexicalDirs for ShardLexicalDirs {
    fn dir(&self, space: SpaceAddress, scope: LexicalScope) -> Result<PathBuf, LexicalOpenError> {
        let identity = self
            .generation(space)?
            .ok_or_else(|| LexicalOpenError::Unaddressed {
                space,
                reason: "space has no active lexical generation".into(),
            })?;
        self.layout.dir(space, identity, scope)
    }

    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError> {
        let paths = self.layout.namespace_paths(space)?;
        let identity = self.keys.generation(space)?;
        if identity.is_some_and(|identity| {
            identity.namespace() != paths.uuid().as_bytes()
                || identity.space() != space.space().0.as_bytes()
        }) {
            return Err(LexicalOpenError::Unaddressed {
                space,
                reason: "physical lexical owner disagrees with the catalog address".into(),
            });
        }
        Ok(identity)
    }

    fn admit(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<KeyedLexicalDirectory, LexicalOpenError> {
        if self.generation(space)? != Some(identity) {
            return Err(LexicalOpenError::Key {
                space,
                scope,
                source: LexicalCipherError::ScopeMismatch,
            });
        }
        let path = self.layout.dir(space, identity, scope)?;
        let cipher = self.keys.cipher(space, identity, scope)?;
        KeyedLexicalDirectory::new(path, space, identity, scope, cipher)
    }
}

/// A registry whose writer pool grants the machine bounds' `text_writers_per_shard`
/// heaps — the same installed table `writer_heap::bytes()` reads the heap per writer
/// from — to indexers committing at the default commit interval. Processes that
/// have never installed bounds use `MachineBounds::default()`.
#[must_use]
pub fn lexical_indexes(dirs: Arc<ShardLexicalDirs>) -> Arc<brain_index::LexicalIndexes> {
    lexical_indexes_sized(
        dirs,
        brain_core::bounds::active().text_writers_per_shard,
        CommitPolicy::default(),
    )
}

/// The pool grants at most `writers` writer heaps at once across every space
/// and both scopes. A shard passes its machine bounds' `text_writers_per_shard`,
/// the count of heaps reserved by its memory budget, and the commit policy its
/// indexers run: an indexer wakes at least once per commit interval and gives
/// an idle writer back then, so that interval bounds a waiter's wait.
#[must_use]
pub fn lexical_indexes_sized(
    dirs: Arc<ShardLexicalDirs>,
    writers: usize,
    policy: CommitPolicy,
) -> Arc<brain_index::LexicalIndexes> {
    Arc::new(brain_index::LexicalIndexes::new(
        dirs,
        brain_index::DEFAULT_RESIDENT_SPACES,
        brain_index::WriterPermits::new(writers, policy.interval),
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
    /// Close one space's writer, releasing tantivy's exclusive per-directory
    /// lock so that space's index can be rebuilt from authoritative redb and
    /// swapped into place. Every other space keeps draining. Acked once the
    /// writer is closed. The space's uncommitted batch is discarded, not
    /// flushed: every op in it was applied after its redb commit, so the
    /// authoritative rows are in redb and the rebuild reconstructs them.
    Quiesce {
        space: brain_index::SpaceAddress,
        ack: flume::Sender<()>,
    },
    /// Resume draining for one space. The indexer asks the registry for that
    /// space's handle again, so it picks up the post-swap index and its commit
    /// generation. Acked once running again. A `Resume` for a space that was
    /// never quiesced is acked and does nothing.
    Resume {
        space: brain_index::SpaceAddress,
        ack: flume::Sender<()>,
    },
}

/// An indexer that has stopped takes no more operations.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("the lexical indexer has stopped")]
pub struct IndexerClosed;

/// Default queue capacity — bounded queues with
/// capacity 4096 by default.
pub const DEFAULT_QUEUE_CAPACITY: usize = 4096;

pub use brain_core::worker_defaults::{
    TEXT_INDEX_COMMIT_MS as DEFAULT_COMMIT_MS, TEXT_INDEX_COMMIT_N as DEFAULT_COMMIT_N,
};

/// Commit cadence config. Built from `[index]` config at shard
/// startup via [`CommitPolicy::new`].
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

/// The longest a text indexer waits between two retries of a deferred writer
/// checkout: the pool's release bound. Every holder of an idle writer sees a
/// release request within that bound, so retries spaced further apart would
/// leave a returned writer unclaimed for the difference, and retries closer
/// together than it find nothing new once the delays have doubled up to it.
#[must_use]
pub fn checkout_retry_cap(writers: &brain_index::WriterPermits) -> Duration {
    writers.release_bound()
}

/// How long a stopping indexer keeps retrying deferred writer checkouts, and
/// how long a running indexer retries a transient checkout failure before it
/// requires a rebuild: one writer release bound, within which a holder of an
/// idle writer sees the request and gives a writer back, then one retry delay
/// cap, within which the next retry finds it. The indexer's own commit
/// interval does not shorten it.
#[must_use]
pub fn shutdown_retry_window(writers: &brain_index::WriterPermits) -> Duration {
    writers
        .release_bound()
        .saturating_add(checkout_retry_cap(writers))
}

/// How long shard teardown waits for a text indexer's final commit before it
/// stops waiting and logs: the shutdown retry window, then one more writer
/// release bound for the commit itself, since the pool's release bound is the
/// commit interval its indexers run, the period within which a commit policy
/// already requires each commit to finish.
#[must_use]
pub fn teardown_flush_wait(writers: &brain_index::WriterPermits) -> Duration {
    shutdown_retry_window(writers).saturating_add(writers.release_bound())
}

#[cfg(test)]
mod teardown_window_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commit_policy_default_matches_spec() {
        let p = CommitPolicy::default();
        assert_eq!(p.n_writes, 256);
        assert_eq!(p.interval, Duration::from_millis(1000));
    }

    fn space(raw: u8) -> brain_core::SpaceId {
        brain_core::SpaceId::from([raw; 16])
    }

    fn generation(
        catalog: &brain_storage::NamespaceCatalog,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
    ) -> (
        LexicalGenerationIdentity,
        brain_storage::SpaceGenerationPaths,
    ) {
        let paths = catalog.resolve(namespace).unwrap();
        let generation = uuid::Uuid::from_bytes([3; 16]);
        let identity = brain_storage::SpaceIdentity::new(paths.uuid(), space, generation).unwrap();
        let lexical = LexicalGenerationIdentity::new(
            *paths.uuid().as_bytes(),
            *space.0.as_bytes(),
            *generation.as_bytes(),
        )
        .unwrap();
        let paths =
            brain_storage::SpaceGenerationPaths::new(catalog.shard_root(), &paths, identity)
                .unwrap();
        (lexical, paths)
    }

    #[derive(Debug)]
    struct Unplaced;

    impl ShardLexicalKeys for Unplaced {
        fn generation(
            &self,
            _: SpaceAddress,
        ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError> {
            Ok(None)
        }

        fn cipher(
            &self,
            space: SpaceAddress,
            _: LexicalGenerationIdentity,
            scope: LexicalScope,
        ) -> Result<Arc<dyn LexicalCipher>, LexicalOpenError> {
            Err(LexicalOpenError::Key {
                space,
                scope,
                source: LexicalCipherError::Unavailable,
            })
        }
    }

    #[test]
    fn an_unaddressed_namespace_is_refused_and_caches_nothing() {
        let root = tempfile::tempdir().expect("a shard root");
        let namespace = brain_core::NamespaceId::from(1);
        let address = SpaceAddress::new(namespace, space(1));
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(root.path(), &[(2, "other".into())])
                .expect("seed namespace addresses");
        let layout = ShardLexicalLayout::new(catalog.clone());
        let indexes = lexical_indexes(Arc::new(ShardLexicalDirs::new(
            layout.clone(),
            Arc::new(Unplaced),
        )));
        let refused = indexes.get(address);
        assert!(matches!(refused, Err(LexicalOpenError::Unaddressed { .. })));
        assert!(!indexes.is_resident(address));
        let identity =
            LexicalGenerationIdentity::new([1; 16], *address.space().0.as_bytes(), [3; 16])
                .unwrap();
        assert!(matches!(
            layout.dir(address, identity, LexicalScope::MemoryText),
            Err(LexicalOpenError::Unaddressed { .. })
        ));
        assert!(matches!(
            indexes.get_existing(address),
            Err(LexicalOpenError::Unaddressed { .. })
        ));
        assert!(!indexes.is_resident(address));
        let mut pending = vec![root.path().to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                assert_ne!(
                    path.file_name().and_then(|name| name.to_str()),
                    Some(brain_storage::layout::MEMORY_TEXT_TANTIVY_DIR),
                    "a refused namespace creates no lexical index on disk"
                );
                if path.is_dir() {
                    pending.push(path);
                }
            }
        }
    }

    #[test]
    fn live_lexical_resolution_uses_the_published_address() {
        let root = tempfile::tempdir().expect("a shard root");
        let namespace = brain_core::NamespaceId::from(1);
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(root.path(), &[(1, "acme".into())]).unwrap();
        let (identity, paths) = generation(&catalog, namespace, space(1));
        let expected = paths
            .derived()
            .join(brain_storage::layout::MEMORY_TEXT_TANTIVY_DIR);
        let layout = ShardLexicalLayout::new(catalog);
        std::fs::remove_file(brain_storage::ShardPaths::at(root.path()).namespace_catalog())
            .unwrap();
        assert_eq!(
            layout
                .dir(
                    SpaceAddress::new(namespace, space(1)),
                    identity,
                    LexicalScope::MemoryText
                )
                .unwrap(),
            expected,
        );
    }

    /// A space's indexes resolve inside that space's directory, so two spaces
    /// of one namespace never share an index and the namespace directory
    /// itself holds none.
    #[test]
    fn each_space_of_a_namespace_resolves_to_its_own_index_directory() {
        let root = tempfile::tempdir().expect("a shard root");
        let namespace = brain_core::NamespaceId::from(1);
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(root.path(), &[(1, "acme".into())]).unwrap();
        let namespace_root = catalog.resolve(namespace).unwrap().root().to_path_buf();
        let layout = ShardLexicalLayout::new(catalog.clone());
        let resolve = |raw, scope| {
            let (identity, _) = generation(&catalog, namespace, space(raw));
            layout
                .dir(SpaceAddress::new(namespace, space(raw)), identity, scope)
                .unwrap()
        };
        for scope in [
            brain_index::LexicalScope::MemoryText,
            brain_index::LexicalScope::StatementText,
        ] {
            let a = resolve(1, scope);
            let b = resolve(2, scope);
            assert_ne!(a, b);
            assert!(a.starts_with(namespace_root.join("spaces").join(space(1).0.to_string())));
            assert_ne!(a.parent(), Some(namespace_root.as_path()));
        }
    }
}
