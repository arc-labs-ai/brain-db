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
//! - Stamp the brain schema-version payload on
//!   every commit so subsequent opens see a current
//!   version.
//! - Retry once on commit failure, then escalate to shard-fatal
//!   — text indexing is correctness, not best-effort.
//! - Erase a deleted space by closing its writer and removing its index
//!   directory after the delete commits, so its plaintext leaves the disk
//!   before the purge is acked.

#[cfg(target_os = "linux")]
mod erase;
pub mod memory;
pub mod rebuild;
pub mod statement;
mod updates;
pub mod writer_heap;
#[cfg(target_os = "linux")]
mod writers;

pub use memory::{
    reindex_with_questions, MemoryTextDispatcher, MemoryTextOp, ReindexError, ReindexOutcome,
};
pub use rebuild::{rebuild_memory_text, rebuild_statements, RebuildError, RebuildReport};
pub use statement::{StatementTextDispatcher, StatementTextOp};
pub use updates::{LexicalChange, LexicalUpdates};
#[cfg(target_os = "linux")]
use writers::{Checkout, OpenWriter, SpaceWriters};

/// Resolves a space's lexical index directories through the shard's storage
/// layout. A space's lexical index directories sit inside that space's own
/// directory, under the namespace directory named by the address the shard's
/// `namespaces.catalog` holds for it; `brain_storage`'s layout is the single
/// definition of where. Two spaces never resolve to one directory.
#[derive(Debug, Clone)]
pub struct ShardLexicalDirs {
    catalog: std::sync::Arc<brain_storage::NamespaceCatalog>,
}

impl ShardLexicalDirs {
    /// Resolve addresses using the shard's live catalog.
    #[must_use]
    pub fn from_catalog(catalog: std::sync::Arc<brain_storage::NamespaceCatalog>) -> Self {
        Self { catalog }
    }

    #[must_use]
    pub fn shard_root(&self) -> &std::path::Path {
        self.catalog.shard_root()
    }
}

impl brain_index::LexicalDirs for ShardLexicalDirs {
    fn dir(
        &self,
        space: brain_index::SpaceAddress,
        scope: brain_index::LexicalScope,
    ) -> Result<std::path::PathBuf, brain_index::LexicalOpenError> {
        let paths = self.catalog.lookup(space.namespace()).ok_or_else(|| {
            brain_index::LexicalOpenError::Unaddressed {
                space,
                reason: brain_storage::NamespaceCatalogError::UnknownNamespace(
                    space.namespace().raw(),
                )
                .to_string(),
            }
        })?;
        let space_paths = paths.space(space.space());
        Ok(match scope {
            brain_index::LexicalScope::MemoryText => space_paths.memory_text_tantivy(),
            brain_index::LexicalScope::StatementText => space_paths.statements_tantivy(),
        })
    }
}

/// A registry using the supplied shard address resolver.
#[must_use]
pub fn lexical_indexes(dirs: ShardLexicalDirs) -> std::sync::Arc<brain_index::LexicalIndexes> {
    std::sync::Arc::new(brain_index::LexicalIndexes::new(
        std::sync::Arc::new(dirs),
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

/// Remove one scope's index directory of a deleted space, off the reactor.
/// The space's records are already committed as deleted; see [`erase`] for
/// what a crash during removal leaves.
///
/// The caller has already closed the space's writer. The resident entry is
/// released before and after the removal, so a handle opened in between is not
/// left serving a directory that no longer exists. An absent directory is
/// already erased.
#[cfg(target_os = "linux")]
async fn erase_space_index(
    indexes: &std::sync::Arc<brain_index::LexicalIndexes>,
    space: brain_index::SpaceAddress,
    scope: brain_index::LexicalScope,
) {
    indexes.release(space);
    let dir = match indexes.dirs().dir(space, scope) {
        Ok(dir) => dir,
        Err(error) => {
            tracing::error!(
                target: "brain_ops::text_indexer",
                namespace = space.namespace().raw(),
                space = %space.space().0,
                ?scope,
                %error,
                "deleted space's lexical index could not be located; its directory remains",
            );
            return;
        }
    };
    let removed = glommio::executor()
        .spawn_blocking(move || erase::erase_index_dir(&dir))
        .await;
    indexes.release(space);
    if let Err(error) = removed {
        tracing::error!(
            target: "brain_ops::text_indexer",
            namespace = space.namespace().raw(),
            space = %space.space().0,
            ?scope,
            %error,
            "deleted space's lexical index could not be removed",
        );
    }
}

/// An indexer that has stopped takes no more operations.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("the lexical indexer has stopped")]
pub struct IndexerClosed;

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

    fn space(raw: u8) -> brain_core::SpaceId {
        brain_core::SpaceId::from([raw; 16])
    }

    #[test]
    fn an_unaddressed_namespace_is_refused_and_caches_nothing() {
        let root = tempfile::tempdir().expect("a shard root");
        let namespace = brain_core::NamespaceId::from(1);
        let address = brain_index::SpaceAddress::new(namespace, space(1));
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(root.path(), &[(2, "other".into())])
                .expect("seed namespace addresses");
        let indexes = lexical_indexes(ShardLexicalDirs::from_catalog(catalog.clone()));
        indexes
            .get(brain_index::SpaceAddress::new(
                brain_core::NamespaceId::from(2),
                space(1),
            ))
            .expect("an addressable namespace opens");
        let refused = indexes.get(address);
        assert!(
            matches!(
                refused,
                Err(brain_index::LexicalOpenError::Unaddressed { .. })
            ),
            "an unaddressable namespace must be refused, got {refused:?}",
        );
        assert!(!indexes.is_resident(address));
        let expected = catalog
            .resolve(namespace)
            .unwrap()
            .space(space(1))
            .memory_text_tantivy();
        assert!(!expected.exists());
        indexes
            .get(address)
            .expect("open after address publication");
        assert!(indexes.is_resident(address));
        assert!(expected.is_dir());
    }

    #[test]
    fn live_lexical_resolution_uses_the_published_address() {
        let root = tempfile::tempdir().expect("a shard root");
        let namespace = brain_core::NamespaceId::from(1);
        let catalog =
            brain_storage::NamespaceCatalog::reconcile(root.path(), &[(1, "acme".into())]).unwrap();
        let expected = catalog
            .resolve(namespace)
            .unwrap()
            .space(space(1))
            .memory_text_tantivy();
        let dirs = ShardLexicalDirs::from_catalog(catalog);
        std::fs::remove_file(brain_storage::ShardPaths::at(root.path()).namespace_catalog())
            .unwrap();
        assert_eq!(
            brain_index::LexicalDirs::dir(
                &dirs,
                brain_index::SpaceAddress::new(namespace, space(1)),
                brain_index::LexicalScope::MemoryText,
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
        let dirs = ShardLexicalDirs::from_catalog(catalog);
        let resolve = |raw, scope| {
            brain_index::LexicalDirs::dir(
                &dirs,
                brain_index::SpaceAddress::new(namespace, space(raw)),
                scope,
            )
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
