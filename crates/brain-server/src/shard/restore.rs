//! Verify a complete backup and place its durable files into an empty or
//! existing shard root. The caller must stop the shard before placement and can
//! spawn it afterwards to replay the bundled WAL above its durable point.

#![cfg(target_os = "linux")]

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::num::NonZeroU64;
use std::path::{Component, Path, PathBuf};

use brain_metadata::{PlacementState, RowScope, SpacePlacements};
use brain_storage::layout::SpacePaths;
use brain_storage::layout::{
    ARENA_FILE, METADATA_DB_FILE, NAMESPACE_CATALOG_FILE, NS_DIR, SHARD_UUID_FILE, SNAPSHOTS_DIR,
    SPACE_STAGING_DIR, SPACE_VECTORS_DIR, WAL_DIR, WAL_SEGMENT_EXTENSION,
};
use brain_storage::{NamespacePaths, SpaceGenerationPaths};

use super::snapshot_capture::{generation_root, is_wal_segment};
use super::snapshot_manifest::{blake3_hex, SnapshotManifest, MANIFEST_FILE};

/// Outcome of a successful restore.
#[derive(Debug, Clone)]
pub struct RestoreReport {
    /// The checkpoint's durable replay point.
    pub snapshot_lsn: u64,
    /// The snapshot's checkpoint ID.
    pub checkpoint_id: u64,
    /// Number of WAL segments placed.
    pub wal_segments_placed: usize,
    /// Number of durable files placed.
    pub files_placed: usize,
}

/// Verification errors leave the target untouched. A placement error can
/// leave a partial tree that must be restored successfully before spawning.
#[derive(Debug, thiserror::Error)]
pub enum RestoreError {
    #[error("manifest unreadable at {}: {source}", path.display())]
    Manifest { path: PathBuf, source: io::Error },
    #[error("shard_uuid mismatch: bundle is {bundle}, target is {target}")]
    ShardUuidMismatch { bundle: String, target: String },
    #[error("integrity check failed for {file}: {detail}")]
    Integrity { file: String, detail: String },
    #[error("snapshot bundle is missing {file}")]
    Incomplete { file: String },
    #[error("placing {file}: {source}")]
    Place { file: String, source: io::Error },
}

/// Verify shard identity, file integrity and the presence of required files.
pub fn verify_snapshot(
    snapshot_dir: &Path,
    target_shard_uuid: [u8; 16],
) -> Result<SnapshotManifest, RestoreError> {
    let manifest_path = snapshot_dir.join(MANIFEST_FILE);
    let manifest =
        SnapshotManifest::read_from(&manifest_path).map_err(|source| RestoreError::Manifest {
            path: manifest_path,
            source,
        })?;

    let target_hex = uuid::Uuid::from_bytes(target_shard_uuid)
        .simple()
        .to_string();
    if manifest.shard_uuid != target_hex {
        return Err(RestoreError::ShardUuidMismatch {
            bundle: manifest.shard_uuid,
            target: target_hex,
        });
    }

    for (relative, digest) in &manifest.files {
        let mut path = snapshot_dir.to_path_buf();
        let mut components = Path::new(relative).components().peekable();
        if relative
            .split('/')
            .any(|part| matches!(part, "" | "." | ".."))
            // protocol-token: Brain's data layout name
            || Path::new(relative).starts_with(SNAPSHOTS_DIR)
        {
            return Err(integrity(relative, "invalid relative bundle path"));
        }
        while let Some(component) = components.next() {
            let Component::Normal(name) = component else {
                return Err(integrity(relative, "invalid relative bundle path"));
            };
            path.push(name);
            let meta = fs::symlink_metadata(&path).map_err(|e| integrity(relative, e))?;
            if components.peek().is_some() {
                if !meta.is_dir() {
                    return Err(integrity(relative, "path component is not a directory"));
                }
            } else if !meta.is_file() || meta.len() != digest.size {
                return Err(integrity(
                    relative,
                    "expected a regular file of the manifest size",
                ));
            }
        }
        if blake3_hex(&path).map_err(|e| integrity(relative, e))? != digest.blake3 {
            return Err(integrity(relative, "BLAKE3 does not match manifest"));
        }
    }

    let files = manifest.files.keys().cloned().collect();
    require_complete(snapshot_dir, &files)?;
    Ok(manifest)
}

/// Require the substrate, every catalogued namespace control store and the
/// publication and records files of each Active generation.
pub fn require_complete(
    bundle_root: &Path,
    manifest_files: &BTreeSet<String>,
) -> Result<(), RestoreError> {
    for file in [SHARD_UUID_FILE, METADATA_DB_FILE, ARENA_FILE] {
        require_file(manifest_files, file)?;
    }
    if !manifest_files
        .iter()
        .any(|file| is_wal_segment(Path::new(file)))
    {
        return Err(RestoreError::Incomplete {
            file: format!("{WAL_DIR}/*.{WAL_SEGMENT_EXTENSION}"),
        });
    }
    if !manifest_files.contains(NAMESPACE_CATALOG_FILE) {
        if manifest_files
            .iter()
            // protocol-token: Brain's data layout name
            .any(|file| Path::new(file).starts_with(NS_DIR))
        {
            require_file(manifest_files, NAMESPACE_CATALOG_FILE)?;
        }
        return Ok(());
    }

    let root = fs::canonicalize(bundle_root).map_err(|e| integrity(NAMESPACE_CATALOG_FILE, e))?;
    let catalog =
        brain_storage::load_catalog(&root).map_err(|e| integrity(NAMESPACE_CATALOG_FILE, e))?;
    for entry in catalog {
        let namespace = NamespacePaths::at(&root, entry.uuid);
        let metadata = namespace.metadata_db();
        let relative = relative_name(&root, &metadata)?;
        require_file(manifest_files, relative)?;

        // A crash image may need redb repair. Confine the writable open
        // and any repair to a private copy alongside the bundle.
        let parent = root
            .parent()
            .ok_or_else(|| integrity(relative, "bundle has no parent"))?;
        let temporary = tempfile::tempdir_in(parent).map_err(|e| integrity(relative, e))?;
        let copy = temporary.path().join(METADATA_DB_FILE);
        brain_storage::reflink_or_copy(&metadata, &copy).map_err(|e| integrity(relative, e))?;
        let db = redb::Database::open(copy).map_err(|e| integrity(relative, e))?;
        let placements = SpacePlacements::new(&db, entry.uuid, NonZeroU64::MIN)
            .map_err(|e| integrity(relative, e))?;
        // An unused namespace can have no placement tables yet.
        placements
            .initialize()
            .map_err(|e| integrity(relative, e))?;
        let namespace_id = brain_core::NamespaceId::from(entry.id);
        {
            use redb::ReadableDatabase;
            let read = db.begin_read().map_err(|e| integrity(relative, e))?;
            for space in
                namespace_spaces(&read, namespace_id).map_err(|e| integrity(relative, e))?
            {
                require_segments(
                    &root,
                    manifest_files,
                    relative,
                    &read,
                    RowScope::new(namespace_id, space),
                    &namespace.space(space),
                )?;
            }
        }
        let mut after = None;
        loop {
            let (page, next) = placements
                .placement_page(after, SpacePlacements::MAX_PAGE_SIZE)
                .map_err(|e| integrity(relative, e))?
                .into_parts();
            for placement in page {
                if matches!(placement.state(), PlacementState::Active(_)) {
                    let generation =
                        SpaceGenerationPaths::new(&root, &namespace, placement.intent().identity())
                            .map_err(|e| integrity(relative, e))?;
                    for required in [generation.publication_record(), generation.records()] {
                        require_file(manifest_files, relative_name(&root, &required)?)?;
                    }
                    let records = generation.records();
                    let store = relative_name(&root, &records)?;
                    let frames = SpacePaths {
                        root: generation.root().to_path_buf(),
                    };
                    let scope = RowScope::new(namespace_id, placement.intent().identity().space());
                    with_store_image(&root, &records, store, |read| {
                        require_segments(&root, manifest_files, store, read, scope, &frames)
                    })?;
                }
            }
            let Some(next) = next else { break };
            after = Some(next);
        }
    }
    Ok(())
}

/// The spaces a namespace control store records.
fn namespace_spaces(
    read: &redb::ReadTransaction,
    namespace: brain_core::NamespaceId,
) -> Result<Vec<brain_core::SpaceId>, redb::Error> {
    use brain_metadata::tables::space::{space_range_bounds, SPACES_TABLE};
    use redb::ReadableTable;

    let table = match read.open_table(SPACES_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let (first, last) = space_range_bounds(namespace.raw());
    let spaces = table
        .range(first..=last)?
        .map(|row| {
            let key = row?.0.value();
            let mut space = [0; 16];
            space.copy_from_slice(&key[4..]);
            Ok(brain_core::SpaceId::from(space))
        })
        .collect();
    spaces
}

/// Every vector segment a pointer in the captured store names is in the
/// bundle, so no restored row points at bytes the backup left behind.
fn require_segments(
    root: &Path,
    manifest_files: &BTreeSet<String>,
    store: &str,
    read: &redb::ReadTransaction,
    scope: RowScope,
    frames: &SpacePaths,
) -> Result<(), RestoreError> {
    let segments = brain_metadata::frames::referenced_segments(read, scope)
        .map_err(|e| integrity(store, e))?;
    for segment in segments {
        let path = frames.vector_segment(segment);
        require_file(manifest_files, relative_name(root, &path)?)?;
    }
    Ok(())
}

/// Read a captured store. An image that needs redb repair is repaired in a
/// private copy beside the bundle, never in place.
fn with_store_image<T>(
    root: &Path,
    image: &Path,
    name: &str,
    read: impl FnOnce(&redb::ReadTransaction) -> Result<T, RestoreError>,
) -> Result<T, RestoreError> {
    use redb::ReadableDatabase;

    match redb::ReadOnlyDatabase::open(image) {
        Ok(db) => read(&db.begin_read().map_err(|e| integrity(name, e))?),
        Err(redb::DatabaseError::RepairAborted) => {
            let parent = root
                .parent()
                .ok_or_else(|| integrity(name, "bundle has no parent"))?;
            let temporary = tempfile::tempdir_in(parent).map_err(|e| integrity(name, e))?;
            let copy = temporary.path().join(METADATA_DB_FILE);
            brain_storage::reflink_or_copy(image, &copy).map_err(|e| integrity(name, e))?;
            let db = redb::Database::open(copy).map_err(|e| integrity(name, e))?;
            read(&db.begin_read().map_err(|e| integrity(name, e))?)
        }
        Err(error) => Err(integrity(name, error)),
    }
}

fn relative_name<'p>(root: &Path, path: &'p Path) -> Result<&'p str, RestoreError> {
    path.strip_prefix(root)
        .ok()
        .and_then(Path::to_str)
        .ok_or_else(|| integrity(&path.display().to_string(), "invalid shard-relative path"))
}

fn require_file(files: &BTreeSet<String>, path: &str) -> Result<(), RestoreError> {
    if files.contains(path) {
        Ok(())
    } else {
        Err(RestoreError::Incomplete {
            file: path.to_owned(),
        })
    }
}

fn integrity(file: &str, detail: impl std::fmt::Display) -> RestoreError {
    RestoreError::Integrity {
        file: file.to_owned(),
        detail: detail.to_string(),
    }
}

/// Verify the bundle and replace the offline shard's durable tree.
pub fn restore_snapshot(
    snapshot_dir: &Path,
    target_root: &Path,
    target_shard_uuid: [u8; 16],
) -> Result<RestoreReport, RestoreError> {
    let manifest = verify_snapshot(snapshot_dir, target_shard_uuid)?;
    let snapshot_dir = fs::canonicalize(snapshot_dir).map_err(|e| place(snapshot_dir, e))?;
    let mut created = BTreeSet::new();
    // Include missing ancestors so a new shard root survives a crash.
    for dir in target_root
        .ancestors()
        .take_while(|dir| !dir.as_os_str().is_empty() && !dir.exists())
    {
        if let Some(parent) = dir.parent() {
            let parent = if parent.as_os_str().is_empty() {
                Path::new(".")
            } else {
                parent
            };
            created.insert(parent.to_path_buf());
        }
    }
    fs::create_dir_all(target_root).map_err(|e| place(target_root, e))?;
    let root = fs::canonicalize(target_root).map_err(|e| place(target_root, e))?;
    if root.starts_with(&snapshot_dir)
        || (snapshot_dir.starts_with(&root) && !snapshot_dir.starts_with(root.join(SNAPSHOTS_DIR)))
    {
        return Err(place(
            &root,
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "source bundle overlaps the replaced target tree",
            ),
        ));
    }
    for entry in fs::read_dir(&root).map_err(|e| place(&root, e))? {
        let entry = entry.map_err(|e| place(&root, e))?;
        // protocol-token: Brain's data layout name
        if entry.file_name() == SNAPSHOTS_DIR {
            continue;
        }
        let path = entry.path();
        let kind = entry.file_type().map_err(|e| place(&path, e))?;
        let result = if kind.is_dir() {
            fs::remove_dir_all(&path)
        } else {
            fs::remove_file(&path)
        };
        result.map_err(|e| place(&path, e))?;
    }

    let mut directories = BTreeSet::new();
    let mut wal_segments_placed = 0;
    for relative in manifest.files.keys().map(Path::new) {
        let dst = root.join(relative);
        if let Some(parent) = relative.parent() {
            ensure_layout_dir(&root, parent, &mut directories)?;
        }
        brain_storage::reflink_or_copy(&snapshot_dir.join(relative), &dst)
            .map_err(|e| place(relative, e))?;
        sync(&dst)?;
        if is_wal_segment(relative) {
            wal_segments_placed += 1;
        }
        if let Some(generation) = generation_root(relative) {
            // A generation may have no vector files or staged incarnation.
            ensure_layout_dir(&root, &generation.join(SPACE_VECTORS_DIR), &mut directories)?;
            if let Some(space) = generation.parent().and_then(Path::parent) {
                ensure_layout_dir(&root, &space.join(SPACE_STAGING_DIR), &mut directories)?;
            }
        }
    }
    // Descendants sort after their parents, so sync them first.
    for dir in directories.iter().rev() {
        sync(&root.join(dir))?;
    }
    sync(&root)?;
    for dir in created.iter().rev() {
        sync(dir)?;
    }

    Ok(RestoreReport {
        snapshot_lsn: manifest.snapshot_lsn,
        checkpoint_id: manifest.checkpoint_id,
        wal_segments_placed,
        files_placed: manifest.files.len(),
    })
}

fn ensure_layout_dir(
    root: &Path,
    relative: &Path,
    directories: &mut BTreeSet<PathBuf>,
) -> Result<(), RestoreError> {
    if relative.as_os_str().is_empty() || directories.contains(relative) {
        return Ok(());
    }
    let path = root.join(relative);
    fs::create_dir_all(&path).map_err(|e| place(&path, e))?;
    for dir in relative
        .ancestors()
        .filter(|dir| !dir.as_os_str().is_empty())
    {
        directories.insert(dir.to_path_buf());
    }
    Ok(())
}

fn sync(path: &Path) -> Result<(), RestoreError> {
    fs::File::open(path)
        .and_then(|file| file.sync_all())
        .map_err(|e| place(path, e))
}

fn place(path: &Path, source: io::Error) -> RestoreError {
    RestoreError::Place {
        file: path.display().to_string(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::shard::snapshot_bundle::NewSnapshotManifest as _;
    use crate::shard::snapshot_manifest::FileDigest;
    use brain_storage::ShardPaths;

    fn write_bundle(dir: &Path, uuid: [u8; 16]) -> SnapshotManifest {
        let paths = ShardPaths::at(dir);
        std::fs::create_dir_all(paths.wal_dir()).unwrap();
        std::fs::write(paths.arena(), b"arena-bytes").unwrap();
        std::fs::write(paths.metadata_db(), b"redb-bytes").unwrap();
        std::fs::write(paths.shard_uuid(), uuid).unwrap();
        // The WAL file name encodes the starting segment sequence.
        let wal = format!("{WAL_DIR}/0000000000.{WAL_SEGMENT_EXTENSION}");
        std::fs::write(dir.join(&wal), b"wal-seg-0").unwrap();

        let mut files = BTreeMap::new();
        for rel in [ARENA_FILE, METADATA_DB_FILE, SHARD_UUID_FILE, &wal] {
            let p = dir.join(rel);
            files.insert(
                rel.to_string(),
                FileDigest {
                    size: std::fs::metadata(&p).unwrap().len(),
                    blake3: blake3_hex(&p).unwrap(),
                },
            );
        }
        // Distinct fixture values identify the replay point, checkpoint and capture time.
        let m = SnapshotManifest::new(
            123,
            4,
            uuid::Uuid::from_bytes(uuid).simple().to_string(),
            99,
            files,
            false,
        );
        m.write_to(&dir.join(MANIFEST_FILE)).unwrap();
        m
    }

    #[test]
    fn verify_accepts_clean_bundle() {
        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp.path().join("snap");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        write_bundle(&snap, uuid);
        verify_snapshot(&snap, uuid).expect("clean bundle verifies");
    }

    #[test]
    fn verify_rejects_uuid_mismatch() {
        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp.path().join("snap");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        write_bundle(&snap, uuid);
        let other: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let err = verify_snapshot(&snap, other).unwrap_err();
        assert!(matches!(err, RestoreError::ShardUuidMismatch { .. }));
    }

    #[test]
    fn verify_rejects_corrupt_byte() {
        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp.path().join("snap");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        write_bundle(&snap, uuid);
        // Flip one byte of arena.bin without touching the manifest.
        let arena = snap.join("arena.bin");
        let mut bytes = std::fs::read(&arena).unwrap();
        bytes[0] ^= 0xFF;
        std::fs::write(&arena, bytes).unwrap();

        let err = verify_snapshot(&snap, uuid).unwrap_err();
        match err {
            RestoreError::Integrity { file, .. } => assert_eq!(file, "arena.bin"),
            other => panic!("expected Integrity, got {other:?}"),
        }
    }

    #[test]
    fn restore_places_files_into_data_dir() {
        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp.path().join("snap");
        let target = tmp.path().join("shard-0");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let manifest = write_bundle(&snap, uuid);
        brain_storage::ensure_dirs(&target).unwrap();
        let snapshots = target.join(SNAPSHOTS_DIR);
        fs::create_dir(&snapshots).unwrap();
        fs::write(target.join(SPACE_VECTORS_DIR), b"stale").unwrap();
        // Pre-existing stale WAL segment that must be cleared.
        std::fs::write(target.join("wal/0000000009.wal"), b"stale").unwrap();

        let report = restore_snapshot(&snap, &target, uuid).expect("restore");
        assert_eq!(report.snapshot_lsn, 123);
        assert_eq!(report.checkpoint_id, 4);
        // The fixture has one WAL segment.
        assert_eq!(report.wal_segments_placed, 1);
        assert_eq!(report.files_placed, manifest.files.len());
        assert!(snapshots.is_dir());
        assert!(!target.join(SPACE_VECTORS_DIR).exists());

        let paths = ShardPaths::at(&target);
        assert_eq!(std::fs::read(paths.arena()).unwrap(), b"arena-bytes");
        assert_eq!(std::fs::read(paths.metadata_db()).unwrap(), b"redb-bytes");
        assert_eq!(
            std::fs::read(target.join("wal/0000000000.wal")).unwrap(),
            b"wal-seg-0"
        );
        assert!(
            !target.join("wal/0000000009.wal").exists(),
            "stale WAL segment must be removed"
        );
    }

    #[test]
    fn restore_refuses_corrupt_bundle_without_touching_target() {
        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp.path().join("snap");
        let target = tmp.path().join("shard-0");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        write_bundle(&snap, uuid);
        brain_storage::ensure_dirs(&target).unwrap();
        std::fs::write(ShardPaths::at(&target).arena(), b"original-arena").unwrap();

        // Corrupt the bundle.
        std::fs::write(snap.join("metadata.redb"), b"tampered").unwrap();

        let err = restore_snapshot(&snap, &target, uuid).unwrap_err();
        assert!(matches!(err, RestoreError::Integrity { .. }));
        // Target arena untouched — verification ran before any placement.
        assert_eq!(
            std::fs::read(ShardPaths::at(&target).arena()).unwrap(),
            b"original-arena"
        );
    }

    #[test]
    fn restore_refuses_a_bundle_missing_a_required_store() {
        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp.path().join("bundle");
        let target = tmp.path().join("target");
        let uuid = *uuid::Uuid::now_v7().as_bytes();
        let mut manifest = write_bundle(&snap, uuid);
        manifest.files.remove(METADATA_DB_FILE).unwrap();
        fs::remove_file(snap.join(METADATA_DB_FILE)).unwrap();
        manifest.write_to(&snap.join(MANIFEST_FILE)).unwrap();

        let error = restore_snapshot(&snap, &target, uuid).unwrap_err();
        assert!(matches!(error, RestoreError::Incomplete { file } if file == METADATA_DB_FILE));
        assert!(!target.exists());
    }

    #[test]
    fn restore_refuses_a_manifest_path_outside_the_bundle() {
        let tmp = tempfile::tempdir().unwrap();
        let snap = tmp.path().join("bundle");
        let target = tmp.path().join("target");
        let uuid = *uuid::Uuid::now_v7().as_bytes();
        let mut manifest = write_bundle(&snap, uuid);
        let outside = format!("../{ARENA_FILE}");
        fs::copy(snap.join(ARENA_FILE), snap.join(&outside)).unwrap();
        manifest
            .files
            .insert(outside.clone(), manifest.files[ARENA_FILE].clone());
        manifest.write_to(&snap.join(MANIFEST_FILE)).unwrap();

        let error = restore_snapshot(&snap, &target, uuid).unwrap_err();
        assert!(matches!(error, RestoreError::Integrity { file, .. } if file == outside));
        assert!(!target.exists());
    }
}
