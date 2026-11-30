//! The shard's on-demand rebuild of derived state, and the namespace sweep
//! a rebuild runs over.
//!
//! What a rebuild can target is each space's two lexical indexes, rebuilt
//! live from authoritative rows (`Shard::do_rebuild_tantivy`). Every vector
//! structure — a space's memory graph and its HyPE, statement,
//! statement-question and entity pools — is per space, loaded from the
//! space's own rows on first use and dropped with the space's store, so
//! there is nothing shard-wide to restore at boot or rebuild on demand.

use std::sync::Arc;

use brain_planner::executor::context::NamespaceStores;
use brain_planner::SharedMetadataDb;

/// The space stores a rebuild sweeps: every tenant row lives in a space
/// store under `ns/<id>/`, and the shard store holds the namespace registry
/// and no tenant row.
///
/// The production implementor is [`NamespaceSweep`], which is the only way to
/// obtain one outside tests — a bare store handle does not implement this
/// trait in a non-test build, so the shard store cannot reach a rebuild by
/// being passed where a tenant store belongs.
pub(crate) trait TenantStores {
    /// The stores to read, in a stable order.
    fn tenant_stores(&self) -> &[SharedMetadataDb];
}

/// Every per-namespace store under the shard's `ns/`, or a refusal naming the
/// namespace whose store would not open.
///
/// **Complete or refused.** A background sweep may skip a namespace it cannot
/// open, because a missed pass is cheaper than an aborted one. A rebuild may
/// not: the index it publishes replaces the live one, so a set missing one
/// tenant publishes that tenant's entities as absent. This is the one caller
/// for which partial coverage is worse than no rebuild at all.
#[derive(Debug)]
pub(crate) struct NamespaceSweep {
    /// Every space store with the space it belongs to, in namespace order.
    spaces: Vec<(brain_index::LexicalKey, SharedMetadataDb)>,
    /// Every space store, flat, in namespace order.
    stores: Vec<SharedMetadataDb>,
}

impl NamespaceSweep {
    /// Open the store for every `ns/<id>` directory the shard holds, in
    /// ascending namespace order.
    pub(crate) fn complete(
        stores: &NamespaceStores,
        shard_root: &std::path::Path,
    ) -> Result<Self, String> {
        Self::collect(stores, shard_root, false)
    }

    /// As [`Self::complete`], over Active spaces only: what boot recovers.
    /// An Inactive space's derived indexes are recovered when it is activated.
    ///
    /// # Errors
    /// As [`Self::complete`].
    pub(crate) fn active(
        stores: &NamespaceStores,
        shard_root: &std::path::Path,
    ) -> Result<Self, String> {
        Self::collect(stores, shard_root, true)
    }

    fn collect(
        stores: &NamespaceStores,
        shard_root: &std::path::Path,
        active_only: bool,
    ) -> Result<Self, String> {
        let ns_root = brain_storage::ShardPaths::at(shard_root).ns_root();
        let mut ids: Vec<u32> = match std::fs::read_dir(&ns_root) {
            Ok(entries) => entries
                .flatten()
                .filter_map(|entry| {
                    entry
                        .file_name()
                        .to_str()
                        .and_then(|name| name.parse::<u32>().ok())
                })
                .collect(),
            // A shard that has provisioned no namespace has no `ns/` yet, and
            // an index over no rows is empty rather than unknown.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(error) => {
                return Err(format!(
                    "namespace directory {} unreadable: {error}; a rebuild cannot prove it \
                     covered every namespace",
                    ns_root.display()
                ))
            }
        };
        ids.sort_unstable();
        let mut spaces_opened = Vec::with_capacity(ids.len());
        let mut stores_opened = Vec::with_capacity(ids.len());
        for id in ids {
            let namespace = brain_core::NamespaceId::from(id);
            let refused = |error: brain_metadata::MetadataDbError| {
                format!(
                    "namespace {id}'s stores will not open: {error}; refusing to publish a \
                     derived index that would report its rows as absent"
                )
            };
            let spaces = if active_only {
                stores.active_namespace_spaces(namespace)
            } else {
                stores.namespace_spaces(namespace)
            };
            for (ord, store) in spaces.map_err(refused)? {
                stores_opened.push(Arc::clone(&store));
                spaces_opened.push((brain_index::LexicalKey::new(namespace, ord), store));
            }
        }
        Ok(Self {
            spaces: spaces_opened,
            stores: stores_opened,
        })
    }

    /// Each space with its store, in ascending namespace order.
    ///
    /// A per-space derived index — either lexical index — is addressed by
    /// space, so a caller rebuilding one needs the key as well as the store.
    /// A shard-wide index does not, which is what
    /// [`TenantStores::tenant_stores`] still answers.
    pub(crate) fn spaces(
        &self,
    ) -> impl Iterator<Item = (brain_index::LexicalKey, &SharedMetadataDb)> {
        self.spaces.iter().map(|(key, store)| (*key, store))
    }
}

impl TenantStores for NamespaceSweep {
    fn tenant_stores(&self) -> &[SharedMetadataDb] {
        &self.stores
    }
}

/// Which derived index to rebuild.
///
/// Both targets rebuild live via the shard's quiesce → rebuild → swap dance
/// (`Shard::do_rebuild_tantivy`): the running indexers drop their writers to
/// release tantivy's exclusive per-directory lock, the on-disk indexes are
/// rebuilt from authoritative redb and atomically swapped, the shard is
/// reopened, and the retriever's cached readers + the indexer writers are
/// live-swapped onto the rebuilt indexes — without a read ever observing a
/// partial or stale-mixed index (invariant #7). Tantivy is also rebuilt from
/// authoritative redb at boot when a directory is missing or stale (see
/// `tantivy_recovery`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebuildTarget {
    /// Every space's memory-text lexical index. Rebuilt live from
    /// authoritative redb via the shard's per-namespace quiesce → rebuild →
    /// reopen → resume dance (`Shard::do_rebuild_tantivy`), which
    /// reconstructs both of a namespace's lexical indexes before moving to
    /// the next namespace.
    TantivyMemory,
    /// Every space's statement-text lexical index. Rebuilt alongside
    /// [`TantivyMemory`](Self::TantivyMemory) by the same dance.
    TantivyStatement,
}

impl RebuildTarget {
    /// Parse the `?index=` admin query value. Returns `None` for an
    /// unknown target so the route can answer `400`.
    pub(crate) fn from_query(s: &str) -> Option<Self> {
        match s {
            "tantivy_memory" | "memory_text" | "lexical_memory" => Some(Self::TantivyMemory),
            "tantivy_statement" | "statement_text" | "lexical_statement" => {
                Some(Self::TantivyStatement)
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_metadata::MetadataDb;
    use tempfile::TempDir;

    /// A namespace whose store will not open REFUSES the sweep rather than
    /// yielding the others.
    ///
    /// A background sweep may skip a namespace, because a missed pass costs a
    /// pass. A rebuild may not: it replaces the live index, so a set missing
    /// one tenant publishes that tenant's rows as absent.
    #[test]
    fn a_namespace_store_that_will_not_open_refuses_the_sweep_naming_it() {
        use brain_core::NamespaceId;
        use brain_planner::executor::context::FixtureKeySources;

        let root = TempDir::new().unwrap();
        let shard_store: SharedMetadataDb = Arc::new(
            MetadataDb::open(brain_storage::ShardPaths::at(root.path()).metadata_db())
                .expect("open"),
        );
        let resolver = NamespaceStores::new(shard_store, root.path().to_path_buf())
            .with_key_sources(Arc::new(FixtureKeySources));
        resolver
            .space(NamespaceId::from(1), [0u8; 16])
            .expect("namespace 1 opens");
        // Namespace 7's own store (`ns.meta`) path is a DIRECTORY, so redb
        // cannot open it.
        let unopenable =
            brain_storage::NamespacePaths::at(root.path(), NamespaceId::from(7)).ns_meta();
        std::fs::create_dir_all(&unopenable).unwrap();

        let err = NamespaceSweep::complete(&resolver, root.path())
            .expect_err("an unopenable namespace store refuses the sweep");
        assert!(
            err.contains("namespace 7"),
            "the refusal names the namespace: {err}"
        );
    }

    /// A shard with no `ns/` directory has provisioned no namespace, so a
    /// sweep over it is empty rather than unknown.
    #[test]
    fn a_shard_with_no_namespace_directory_sweeps_to_an_empty_set() {
        let root = TempDir::new().unwrap();
        let shard_store: SharedMetadataDb =
            Arc::new(MetadataDb::open(root.path().join("metadata.redb")).expect("open"));
        let resolver = NamespaceStores::new(shard_store, root.path().to_path_buf());
        let stores = NamespaceSweep::complete(&resolver, root.path()).expect("sweep");
        assert!(stores.tenant_stores().is_empty());
    }

    #[test]
    fn rebuild_target_from_query_parses_known_and_rejects_unknown() {
        // The vector structures are per space and loaded from rows; none is
        // a rebuild target any more.
        for gone in [
            "memory_hnsw",
            "entity_hnsw",
            "hype_hnsw",
            "statement_question_hnsw",
            "all",
        ] {
            assert_eq!(RebuildTarget::from_query(gone), None, "{gone}");
        }
        assert_eq!(
            RebuildTarget::from_query("tantivy_memory"),
            Some(RebuildTarget::TantivyMemory)
        );
        assert_eq!(
            RebuildTarget::from_query("memory_text"),
            Some(RebuildTarget::TantivyMemory)
        );
        assert_eq!(
            RebuildTarget::from_query("tantivy_statement"),
            Some(RebuildTarget::TantivyStatement)
        );
        assert_eq!(
            RebuildTarget::from_query("statement_text"),
            Some(RebuildTarget::TantivyStatement)
        );
        // Bare "tantivy" is ambiguous (which lexical index?) → unknown.
        assert_eq!(RebuildTarget::from_query("tantivy"), None);
        assert_eq!(RebuildTarget::from_query(""), None);
    }
}
