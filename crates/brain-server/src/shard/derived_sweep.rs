//! Boot sweep of derived index directories whose space no longer exists.
//!
//! A space directory is an orphan when its namespace control holds no
//! placement for the space in any state, and the space is not one lexical
//! recovery settles (a space in the namespace registry, or the namespace's
//! knowledge space). A pending placement keeps its directory whole: its
//! creation may still resume.
//!
//! The sweep removes only an orphan's `derived/` content, and then the space
//! directory itself when nothing else is left in it. Generations, staging, the
//! tip and vector segments are never touched. Cost is one directory listing
//! per namespace and one placement lookup per space directory present; no
//! memory table is read.
//!
//! Removal is crash-safe and idempotent: `derived/` is renamed to a tombstone
//! in one step before the tombstone is deleted, so a crash leaves either a
//! whole `derived/` or a tombstone, and the next boot's sweep finishes either.

use std::collections::HashSet;
use std::io;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, SpaceId};
use brain_index::{LexicalDirs, LexicalScope, SpaceAddress};
use brain_metadata::{MetadataDb, PlacementError, SpacePlacements};
use brain_storage::layout::SpacePaths;
use brain_storage::{NamespacePaths, NamespaceUuid};
use thiserror::Error;

/// The name an orphan's `derived/` directory takes while it is being deleted.
/// It only ever holds derived content of a space with no placement.
pub const DERIVED_TOMBSTONE: &str = ".derived.removing";

#[derive(Debug, Error)]
pub enum SweepError {
    /// The namespace's control store and lexical directories do not sit in
    /// one namespace directory, so no space directory can be judged against
    /// that control.
    #[error(
        "namespace {namespace}: control store {} is not in the namespace directory its lexical \
         indexes resolve to",
        store.display()
    )]
    Layout { namespace: u32, store: PathBuf },
    /// The namespace's placements could not be read, so no space directory
    /// in it can be judged an orphan.
    #[error("space placements of namespace {namespace}: {source}")]
    Placements {
        namespace: u32,
        #[source]
        source: PlacementError,
    },
}

/// One namespace to sweep: its control store and the spaces lexical recovery
/// settles in it.
pub struct SweepNamespace<'a> {
    namespace: NamespaceId,
    store: &'a MetadataDb,
    settled: &'a [SpaceId],
}

impl<'a> SweepNamespace<'a> {
    pub fn new(namespace: NamespaceId, store: &'a MetadataDb, settled: &'a [SpaceId]) -> Self {
        Self {
            namespace,
            store,
            settled,
        }
    }
}

/// What one shard's sweep examined and removed.
#[derive(Debug, Default)]
pub struct SweepSummary {
    spaces_checked: usize,
    orphans_removed: usize,
    elapsed: Duration,
}

impl SweepSummary {
    /// Space directories examined, across every namespace.
    pub fn spaces_checked(&self) -> usize {
        self.spaces_checked
    }

    /// Orphaned space directories from which the sweep removed anything.
    pub fn orphans_removed(&self) -> usize {
        self.orphans_removed
    }

    /// One line per shard: WARN when orphans were removed, since that is a
    /// repair, INFO otherwise.
    pub fn log(&self) {
        let elapsed_ms = u64::try_from(self.elapsed.as_millis()).unwrap_or(u64::MAX);
        let orphans_removed = self.orphans_removed();
        let spaces_checked = self.spaces_checked();
        if orphans_removed > 0 {
            tracing::warn!(
                target: "brain_server::shard",
                orphans_removed,
                spaces_checked,
                elapsed_ms,
                "orphaned derived indexes removed",
            );
        } else {
            tracing::info!(
                target: "brain_server::shard",
                orphans_removed,
                spaces_checked,
                elapsed_ms,
                "derived index sweep complete",
            );
        }
    }
}

/// Sweeps every namespace supplied. A space directory that cannot be removed
/// is a WARN and the sweep goes on: its content is derived. A namespace
/// whose placements cannot be read, or whose store is not in its namespace
/// directory, refuses the sweep.
pub fn sweep(
    dirs: &dyn LexicalDirs,
    namespaces: &[SweepNamespace<'_>],
) -> Result<SweepSummary, SweepError> {
    let started = Instant::now();
    let mut summary = SweepSummary::default();
    for target in namespaces {
        sweep_namespace(dirs, target, &mut summary)?;
    }
    summary.elapsed = started.elapsed();
    Ok(summary)
}

fn sweep_namespace(
    dirs: &dyn LexicalDirs,
    target: &SweepNamespace<'_>,
    summary: &mut SweepSummary,
) -> Result<(), SweepError> {
    let paths = locate(dirs, target)?;
    let placements_failed = |source| SweepError::Placements {
        namespace: target.namespace.raw(),
        source,
    };
    let placements = SpacePlacements::new(target.store.db(), paths.uuid(), NonZeroU64::MIN)
        .map_err(placements_failed)?;
    let settled: HashSet<SpaceId> = target.settled.iter().copied().collect();
    let spaces_root = paths.spaces_root();
    let entries = match std::fs::read_dir(&spaces_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            tracing::warn!(
                target: "brain_server::shard",
                path = %spaces_root.display(),
                error = %error,
                "space directories could not be listed; derived index sweep skipped them",
            );
            return Ok(());
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::warn!(
                    target: "brain_server::shard",
                    path = %spaces_root.display(),
                    error = %error,
                    "space directory entry could not be read",
                );
                continue;
            }
        };
        let Some(space) = space_dir(&entry) else {
            continue;
        };
        summary.spaces_checked += 1;
        if settled.contains(&space) || placed(&placements, space).map_err(placements_failed)? {
            continue;
        }
        let space_paths = paths.space(space);
        match remove_orphan(&space_paths) {
            Ok(true) => summary.orphans_removed += 1,
            Ok(false) => {}
            Err(failure) => tracing::warn!(
                target: "brain_server::shard",
                path = %failure.path.display(),
                error = %failure.source,
                "orphaned derived index could not be removed",
            ),
        }
    }
    Ok(())
}

/// The namespace directory `target`'s control store sits in, refused unless
/// the lexical resolver places the namespace's indexes in that same directory.
fn locate(
    dirs: &dyn LexicalDirs,
    target: &SweepNamespace<'_>,
) -> Result<NamespacePaths, SweepError> {
    let store = target.store.path();
    let mislocated = || SweepError::Layout {
        namespace: target.namespace.raw(),
        store: store.to_path_buf(),
    };
    let root = store.parent().ok_or_else(mislocated)?;
    let uuid = root
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(NamespaceUuid::parse_dir_name)
        .ok_or_else(mislocated)?;
    let shard_root = root
        .parent()
        .and_then(Path::parent)
        .ok_or_else(mislocated)?;
    let paths = NamespacePaths::at(shard_root, uuid);
    let knowledge = SpaceId::from(brain_metadata::knowledge_space(target.namespace.raw()));
    let lexical = dirs
        .dir(
            SpaceAddress::new(target.namespace, knowledge),
            LexicalScope::MemoryText,
        )
        .ok();
    if paths.metadata_db() != store
        || lexical.as_deref() != Some(paths.space(knowledge).memory_text_tantivy().as_path())
    {
        return Err(mislocated());
    }
    Ok(paths)
}

/// The space a directory entry names: a real directory (not a link) whose
/// name is the canonical spelling of a non-nil space id.
fn space_dir(entry: &std::fs::DirEntry) -> Option<SpaceId> {
    if !entry.file_type().ok()?.is_dir() {
        return None;
    }
    let name = entry.file_name();
    let name = name.to_str()?;
    let parsed = uuid::Uuid::try_parse(name).ok()?;
    (parsed.hyphenated().to_string() == name && !parsed.is_nil()).then_some(SpaceId(parsed))
}

/// Whether the namespace control holds a placement for `space` in any state.
/// A control store that never initialised its placement tables holds none.
fn placed(placements: &SpacePlacements<'_>, space: SpaceId) -> Result<bool, PlacementError> {
    match placements.lookup(space) {
        Ok(placement) => Ok(placement.is_some()),
        Err(PlacementError::Table(redb::TableError::TableDoesNotExist(_))) => Ok(false),
        Err(error) => Err(error),
    }
}

struct RemovalFailure {
    path: PathBuf,
    source: io::Error,
}

/// Removes an orphan's derived content, then its directory if that left it
/// empty. Returns whether anything was removed.
fn remove_orphan(space: &SpacePaths) -> Result<bool, RemovalFailure> {
    let root = space.root();
    let derived = space.derived();
    let tombstone = root.join(DERIVED_TOMBSTONE);
    let failed = |path: &Path| {
        let path = path.to_path_buf();
        move |source| RemovalFailure { path, source }
    };
    let mut removed = remove_tree(&tombstone).map_err(failed(&tombstone))?;
    match std::fs::rename(&derived, &tombstone) {
        Ok(()) => {
            sync_dir(root).map_err(failed(root))?;
            remove_tree(&tombstone).map_err(failed(&tombstone))?;
            removed = true;
            tracing::debug!(
                target: "brain_server::shard",
                path = %derived.display(),
                "orphaned derived index removed",
            );
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(failed(&derived)(error)),
    }
    let empty = match std::fs::read_dir(root) {
        Ok(mut entries) => entries.next().is_none(),
        Err(error) if error.kind() == io::ErrorKind::NotFound => false,
        Err(error) => return Err(failed(root)(error)),
    };
    if empty {
        std::fs::remove_dir(root).map_err(failed(root))?;
        if let Some(parent) = root.parent() {
            sync_dir(parent).map_err(failed(parent))?;
        }
        removed = true;
        tracing::debug!(
            target: "brain_server::shard",
            path = %root.display(),
            "orphaned space directory removed",
        );
    }
    Ok(removed)
}

/// Deletes `path` whole, whether a directory or a file. Returns whether it
/// existed.
fn remove_tree(path: &Path) -> io::Result<bool> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    if metadata.is_dir() {
        std::fs::remove_dir_all(path)?;
    } else {
        std::fs::remove_file(path)?;
    }
    Ok(true)
}

fn sync_dir(path: &Path) -> io::Result<()> {
    std::fs::File::open(path)?.sync_all()
}
