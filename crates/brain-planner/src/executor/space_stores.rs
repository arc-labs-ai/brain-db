//! Bounded directory resolution for spaces, with cached arrival-order tips.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use brain_core::{NamespaceId, SpaceId};
use brain_storage::frames::{Tip, TIP_BYTES};
use brain_storage::layout::SpacePaths;
use brain_storage::{NamespaceCatalogError, NamespacePaths};

/// A space's resolved directory plus what it holds.
#[derive(Debug, Clone)]
pub struct ResolvedSpace {
    pub paths: SpacePaths,
    /// A snapshot of the durable tip. Coverage after a write requires a refresh.
    pub tip: Tip,
}

/// A directory or durable tip that could not be resolved.
#[derive(Debug, thiserror::Error)]
pub enum SpaceStoreError {
    #[error("cannot resolve namespace {namespace:?} under {shard_root}: {source}")]
    Namespace {
        shard_root: PathBuf,
        namespace: NamespaceId,
        #[source]
        source: NamespaceCatalogError,
    },
    #[error("cannot create space directories under {path}: {source}")]
    CreateDirectories {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("cannot read space tip at {path}: {source}")]
    ReadTip {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    /// At most one byte beyond the required tip is inspected.
    #[error("space tip at {path} yielded {found} bytes; exactly {needed} are required")]
    TipLength {
        path: PathBuf,
        found: usize,
        needed: usize,
    },
}

#[derive(Debug)]
struct ResidentSpace {
    shard_root: PathBuf,
    namespace: NamespaceId,
    space: SpaceId,
    resolved: ResolvedSpace,
}

impl ResidentSpace {
    #[must_use]
    fn matches(&self, shard_root: &Path, namespace: NamespaceId, space: SpaceId) -> bool {
        self.shard_root == shard_root && self.namespace == namespace && self.space == space
    }
}

/// Resolves `(namespace, space)` to a directory, bounded by resident spaces.
///
/// Cache entries also belong to a shard root: interned namespace ids may repeat
/// on different shards. Entries are searched in memory, least recently resolved
/// first, and every successful resolve moves its entry to the back.
///
/// Only paths and tip snapshots remain resident. Resolution opens no metadata
/// databases, reserves no vector extents, and keeps no separate namespace cache.
/// Eviction and forgetting leave authoritative files untouched.
#[derive(Debug)]
pub struct SpaceStores {
    spaces: VecDeque<ResidentSpace>,
    capacity: usize,
}

impl SpaceStores {
    /// Cache at most `resident` spaces. Zero disables caching.
    ///
    /// Entries are allocated on first use, rather than at construction.
    #[must_use]
    pub fn with_capacity(resident: usize) -> Self {
        Self {
            spaces: VecDeque::new(),
            capacity: resident,
        }
    }

    /// The space's directory, resolving and caching it on first use.
    ///
    /// Creates the directory tree when absent. An absent tip means the space
    /// holds nothing. Cache hits return the saved tip without reading disk;
    /// coverage after a write requires [`Self::refresh_tip`].
    ///
    /// # Errors
    /// Refuses catalog failures, directory creation failures, unreadable tips,
    /// and tips whose durable encoding is not exactly [`TIP_BYTES`] bytes.
    pub fn resolve(
        &mut self,
        shard_root: &Path,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<ResolvedSpace, SpaceStoreError> {
        let position = self
            .spaces
            .iter()
            .position(|entry| entry.matches(shard_root, namespace, space));
        if let Some(entry) = position.and_then(|position| self.spaces.remove(position)) {
            let resolved = entry.resolved.clone();
            self.spaces.push_back(entry);
            return Ok(resolved);
        }

        let namespace_paths = NamespacePaths::resolve(shard_root, namespace).map_err(|source| {
            SpaceStoreError::Namespace {
                shard_root: shard_root.to_path_buf(),
                namespace,
                source,
            }
        })?;
        let paths = namespace_paths.space(space);
        paths
            .ensure_dirs()
            .map_err(|source| SpaceStoreError::CreateDirectories {
                path: paths.root().to_path_buf(),
                source,
            })?;
        let tip = read_tip(&paths)?;
        let resolved = ResolvedSpace { paths, tip };

        if self.capacity > 0 {
            if self.spaces.len() == self.capacity {
                self.spaces.pop_front();
            }
            self.spaces.push_back(ResidentSpace {
                shard_root: shard_root.to_path_buf(),
                namespace,
                space,
                resolved: resolved.clone(),
            });
        }
        Ok(resolved)
    }

    /// Re-read a space's tip, for a reader proving coverage after a write.
    ///
    /// Resolves the directory and updates its recency as a resolve would. A
    /// successful read replaces the cached snapshot. A failed read returns no
    /// coverage proof and leaves the previous snapshot unchanged.
    ///
    /// # Errors
    /// The same refusals as [`Self::resolve`], including a malformed tip that
    /// was written after the space entered the cache.
    pub fn refresh_tip(
        &mut self,
        shard_root: &Path,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<Tip, SpaceStoreError> {
        let resolved = self.resolve(shard_root, namespace, space)?;
        let tip = read_tip(&resolved.paths)?;
        if let Some(entry) = self
            .spaces
            .iter_mut()
            .find(|entry| entry.matches(shard_root, namespace, space))
        {
            entry.resolved.tip = tip;
        }
        Ok(tip)
    }

    /// Forget a space, for a delete or an eviction.
    ///
    /// Forgets the pair on every cached shard root and returns whether any
    /// resident entry was removed. No directory or file is deleted.
    pub fn forget(&mut self, namespace: NamespaceId, space: SpaceId) -> bool {
        let before = self.spaces.len();
        self.spaces
            .retain(|entry| entry.namespace != namespace || entry.space != space);
        self.spaces.len() != before
    }

    #[must_use]
    pub fn resident(&self) -> usize {
        self.spaces.len()
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

fn read_tip(paths: &SpacePaths) -> Result<Tip, SpaceStoreError> {
    let path = paths.tip();
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(source) if source.kind() == io::ErrorKind::NotFound => return Ok(Tip::empty()),
        Err(source) => return Err(SpaceStoreError::ReadTip { path, source }),
    };

    let mut bytes = Vec::new();
    file.take(TIP_BYTES.saturating_add(1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|source| SpaceStoreError::ReadTip {
            path: path.clone(),
            source,
        })?;
    let raw: [u8; TIP_BYTES] =
        bytes
            .try_into()
            .map_err(|bytes: Vec<u8>| SpaceStoreError::TipLength {
                path,
                found: bytes.len(),
                needed: TIP_BYTES,
            })?;
    Ok(Tip::from_bytes(raw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_storage::ShardPaths;
    use std::fs;
    use uuid::Uuid;

    fn space(number: u128) -> SpaceId {
        SpaceId(Uuid::from_u128(number))
    }

    #[test]
    fn unseen_space_creates_only_its_directory_tree_and_has_an_empty_tip() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let mut stores = SpaceStores::with_capacity(2);
        assert_eq!(stores.capacity(), 2);
        assert_eq!(stores.resident(), 0);

        let resolved = stores.resolve(shard.path(), namespace, space).unwrap();
        let expected = NamespacePaths::resolve(shard.path(), namespace)
            .unwrap()
            .space(space);
        assert_eq!(resolved.paths.root(), expected.root());
        assert!(resolved.paths.vectors().is_dir());
        assert!(resolved.paths.derived().is_dir());
        assert_eq!(resolved.tip, Tip::empty());
        assert!(!resolved.paths.tip().exists());
        assert_eq!(fs::read_dir(resolved.paths.vectors()).unwrap().count(), 0);
        assert_eq!(fs::read_dir(resolved.paths.derived()).unwrap().count(), 0);
        assert_eq!(stores.resident(), 1);
    }

    #[test]
    fn existing_empty_space_needs_no_tip_file() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let paths = NamespacePaths::resolve(shard.path(), namespace)
            .unwrap()
            .space(space);
        paths.ensure_dirs().unwrap();
        let mut stores = SpaceStores::with_capacity(1);

        let resolved = stores.resolve(shard.path(), namespace, space).unwrap();
        assert_eq!(resolved.paths.root(), paths.root());
        assert_eq!(resolved.tip, Tip::empty());
        assert_eq!(
            stores.refresh_tip(shard.path(), namespace, space).unwrap(),
            Tip::empty()
        );
        assert!(!paths.tip().exists());
        assert_eq!(stores.resident(), 1);
    }

    #[test]
    fn repeated_resolve_reuses_the_path_and_cached_snapshot() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let mut stores = SpaceStores::with_capacity(2);
        let first = stores.resolve(shard.path(), namespace, space).unwrap();
        let persisted = Tip::empty().appended(7);
        fs::write(first.paths.tip(), persisted.to_bytes()).unwrap();

        let second = stores.resolve(shard.path(), namespace, space).unwrap();
        assert_eq!(second.paths.root(), first.paths.root());
        assert_eq!(second.tip, first.tip);
        assert_ne!(second.tip, persisted);
        assert_eq!(stores.resident(), 1);
    }

    #[test]
    fn namespace_and_space_both_separate_tenant_directories() {
        let shard = tempfile::tempdir().unwrap();
        let first_namespace = NamespaceId::from(1);
        let second_namespace = NamespaceId::from(2);
        let first_space = space(1);
        let second_space = space(2);
        let mut stores = SpaceStores::with_capacity(3);
        let first = stores
            .resolve(shard.path(), first_namespace, first_space)
            .unwrap();
        let other_space = stores
            .resolve(shard.path(), first_namespace, second_space)
            .unwrap();
        let other_namespace = stores
            .resolve(shard.path(), second_namespace, first_space)
            .unwrap();

        assert_ne!(first.paths.root(), other_space.paths.root());
        assert_ne!(first.paths.root(), other_namespace.paths.root());
        assert_ne!(other_space.paths.root(), other_namespace.paths.root());
        assert_ne!(first.paths.vectors(), other_namespace.paths.vectors());
        assert_ne!(first.paths.vectors(), other_space.paths.vectors());
        assert_eq!(stores.resident(), 3);
        for (namespace, space, resolved) in [
            (first_namespace, first_space, first),
            (first_namespace, second_space, other_space),
            (second_namespace, first_space, other_namespace),
        ] {
            let expected = NamespacePaths::resolve(shard.path(), namespace)
                .unwrap()
                .space(space);
            assert_eq!(resolved.paths.root(), expected.root());
        }
    }

    #[test]
    fn resolve_hits_determine_which_resident_is_evicted() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let first = space(1);
        let second = space(2);
        let third = space(3);
        let mut stores = SpaceStores::with_capacity(2);
        stores.resolve(shard.path(), namespace, first).unwrap();
        stores.resolve(shard.path(), namespace, second).unwrap();
        assert_eq!(stores.resident(), 2);
        stores.resolve(shard.path(), namespace, first).unwrap();
        stores.resolve(shard.path(), namespace, third).unwrap();

        assert_eq!(stores.resident(), stores.capacity());
        assert!(!stores.forget(namespace, second));
        assert_eq!(stores.resident(), 2);
        assert!(stores.forget(namespace, first));
        assert!(stores.forget(namespace, third));
        assert_eq!(stores.resident(), 0);
    }

    #[test]
    fn evicted_space_recovers_its_persisted_tip_and_vectors() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let first = space(1);
        let mut stores = SpaceStores::with_capacity(1);
        let resolved = stores.resolve(shard.path(), namespace, first).unwrap();
        let persisted = Tip::empty().appended(7).appended(3);
        let segment = resolved.paths.vector_segment(0);
        fs::write(resolved.paths.tip(), persisted.to_bytes()).unwrap();
        fs::write(&segment, b"sealed vector frames").unwrap();

        stores.resolve(shard.path(), namespace, space(2)).unwrap();
        assert_eq!(stores.resident(), 1);
        assert!(!stores.forget(namespace, first));
        let reopened = stores.resolve(shard.path(), namespace, first).unwrap();
        assert_eq!(reopened.paths.root(), resolved.paths.root());
        assert_eq!(reopened.tip, persisted);
        assert_eq!(fs::read(segment).unwrap(), b"sealed vector frames");
        assert_eq!(stores.resident(), 1);
    }

    #[test]
    fn forget_reports_residency_and_preserves_the_directory() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let mut stores = SpaceStores::with_capacity(1);
        assert!(!stores.forget(namespace, space));
        let resolved = stores.resolve(shard.path(), namespace, space).unwrap();
        assert!(!stores.forget(NamespaceId::from(2), space));
        assert_eq!(stores.resident(), 1);
        assert!(stores.forget(namespace, space));
        assert_eq!(stores.resident(), 0);
        assert!(!stores.forget(namespace, space));
        assert!(resolved.paths.vectors().is_dir());
        assert!(resolved.paths.derived().is_dir());
    }

    #[test]
    fn refresh_reads_a_new_durable_tip_and_replaces_the_cached_snapshot() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let mut stores = SpaceStores::with_capacity(1);
        let first = stores.resolve(shard.path(), namespace, space).unwrap();
        let persisted = Tip::empty().appended(11).appended(4);
        fs::write(first.paths.tip(), persisted.to_bytes()).unwrap();

        let refreshed = stores.refresh_tip(shard.path(), namespace, space).unwrap();
        assert_ne!(refreshed, first.tip);
        assert_eq!(
            refreshed,
            Tip {
                sequence: 0,
                frames: 2,
                rows: 15
            }
        );
        assert_eq!(
            stores.resolve(shard.path(), namespace, space).unwrap().tip,
            persisted
        );
        assert_eq!(stores.resident(), 1);
    }

    #[test]
    fn zero_capacity_resolves_without_retaining_a_snapshot() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let mut stores = SpaceStores::with_capacity(0);
        assert_eq!(stores.capacity(), 0);
        let first = stores.resolve(shard.path(), namespace, space).unwrap();
        assert_eq!(first.tip, Tip::empty());
        assert_eq!(stores.resident(), 0);
        let persisted = Tip::empty().appended(5);
        fs::write(first.paths.tip(), persisted.to_bytes()).unwrap();

        let second = stores.resolve(shard.path(), namespace, space).unwrap();
        assert_eq!(second.paths.root(), first.paths.root());
        assert_eq!(second.tip, persisted);
        assert_eq!(
            stores.refresh_tip(shard.path(), namespace, space).unwrap(),
            persisted
        );
        assert_eq!(stores.resident(), 0);
        assert!(!stores.forget(namespace, space));
    }

    #[test]
    fn repeated_ids_on_different_shards_keep_separate_cached_snapshots() {
        let first_shard = tempfile::tempdir().unwrap();
        let second_shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let mut stores = SpaceStores::with_capacity(2);
        let first = stores
            .resolve(first_shard.path(), namespace, space)
            .unwrap();
        let persisted = Tip::empty().appended(9);
        fs::write(first.paths.tip(), persisted.to_bytes()).unwrap();
        assert_eq!(
            stores
                .refresh_tip(first_shard.path(), namespace, space)
                .unwrap(),
            persisted
        );
        let second = stores
            .resolve(second_shard.path(), namespace, space)
            .unwrap();

        assert_ne!(first.paths.root(), second.paths.root());
        assert_eq!(second.tip, Tip::empty());
        assert_eq!(
            stores
                .resolve(first_shard.path(), namespace, space)
                .unwrap()
                .tip,
            persisted
        );
        assert_eq!(stores.resident(), 2);
        assert!(stores.forget(namespace, space));
        assert_eq!(stores.resident(), 0);
        assert!(!stores.forget(namespace, space));
    }

    #[test]
    fn malformed_tip_lengths_are_refused_without_evicting_a_resident_space() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let retained_space = space(1);
        let malformed_space = space(2);
        let mut stores = SpaceStores::with_capacity(1);
        stores
            .resolve(shard.path(), namespace, retained_space)
            .unwrap();
        let paths = NamespacePaths::resolve(shard.path(), namespace)
            .unwrap()
            .space(malformed_space);
        paths.ensure_dirs().unwrap();

        for found in [0, TIP_BYTES.saturating_sub(1), TIP_BYTES.saturating_add(1)] {
            fs::write(paths.tip(), vec![0; found]).unwrap();
            let error = stores
                .resolve(shard.path(), namespace, malformed_space)
                .unwrap_err();
            assert!(matches!(
                error,
                SpaceStoreError::TipLength { path, found: actual, needed }
                    if path == paths.tip() && actual == found && needed == TIP_BYTES
            ));
            assert_eq!(stores.resident(), 1);
        }
        assert!(!stores.forget(namespace, malformed_space));
        assert!(stores.forget(namespace, retained_space));
    }

    #[test]
    fn failed_refresh_refuses_coverage_and_preserves_the_previous_snapshot() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let paths = NamespacePaths::resolve(shard.path(), namespace)
            .unwrap()
            .space(space);
        paths.ensure_dirs().unwrap();
        let persisted = Tip::empty().appended(6);
        fs::write(paths.tip(), persisted.to_bytes()).unwrap();
        let mut stores = SpaceStores::with_capacity(1);
        assert_eq!(
            stores.resolve(shard.path(), namespace, space).unwrap().tip,
            persisted
        );
        fs::write(paths.tip(), [0; 3]).unwrap();

        let error = stores
            .refresh_tip(shard.path(), namespace, space)
            .unwrap_err();
        assert!(matches!(
            error,
            SpaceStoreError::TipLength { path, found: 3, needed }
                if path == paths.tip() && needed == TIP_BYTES
        ));
        assert_eq!(
            stores.resolve(shard.path(), namespace, space).unwrap().tip,
            persisted
        );
        assert_eq!(stores.resident(), 1);
    }

    #[test]
    fn tip_read_errors_are_not_reported_as_empty_spaces() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let paths = NamespacePaths::resolve(shard.path(), namespace)
            .unwrap()
            .space(space);
        paths.ensure_dirs().unwrap();
        fs::create_dir(paths.tip()).unwrap();
        let mut stores = SpaceStores::with_capacity(1);

        let error = stores.resolve(shard.path(), namespace, space).unwrap_err();
        assert!(matches!(
            error,
            SpaceStoreError::ReadTip { path, source }
                if path == paths.tip() && source.kind() == io::ErrorKind::IsADirectory
        ));
        assert_eq!(stores.resident(), 0);
    }

    #[test]
    fn directory_creation_errors_are_not_cached() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let paths = NamespacePaths::resolve(shard.path(), namespace)
            .unwrap()
            .space(space);
        fs::create_dir_all(paths.root()).unwrap();
        fs::write(paths.vectors(), b"occupied").unwrap();
        let mut stores = SpaceStores::with_capacity(1);

        let error = stores.resolve(shard.path(), namespace, space).unwrap_err();
        assert!(matches!(
            error,
            SpaceStoreError::CreateDirectories { path, .. } if path == paths.root()
        ));
        assert_eq!(stores.resident(), 0);
        assert_eq!(fs::read(paths.vectors()).unwrap(), b"occupied");
    }

    #[test]
    fn lost_namespace_catalog_refuses_to_allocate_another_tenant_directory() {
        let shard = tempfile::tempdir().unwrap();
        let namespace = NamespaceId::from(1);
        let space = space(1);
        let mut stores = SpaceStores::with_capacity(1);
        let resolved = stores.resolve(shard.path(), namespace, space).unwrap();
        assert!(stores.forget(namespace, space));
        fs::remove_file(ShardPaths::at(shard.path()).namespace_catalog()).unwrap();

        let error = stores.resolve(shard.path(), namespace, space).unwrap_err();
        assert!(matches!(
            error,
            SpaceStoreError::Namespace {
                namespace: refused,
                source: NamespaceCatalogError::WouldOrphan { existing: 1, .. },
                ..
            } if refused == namespace
        ));
        assert_eq!(stores.resident(), 0);
        assert!(resolved.paths.vectors().is_dir());
    }
}
