//! Ordered capture of a shard's durable tree.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path};

use brain_metadata::{CheckpointDurability, StoreCaptureError};
use brain_storage::block_image::ImageCapture;
use brain_storage::layout::{
    captured_as, CapturedAs, ARENA_FILE, METADATA_DB_FILE, NAMESPACE_CATALOG_FILE, NS_DIR,
    SPACES_DIR, SPACE_GENERATIONS_DIR, SPACE_RECORDS_FILE, SPACE_VECTORS_DIR, WAL_DIR,
};

use super::restore::{require_complete, RestoreError};
use super::snapshot_manifest::{blake3_hex, FileDigest, MANIFEST_FILE};

#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Store(#[from] StoreCaptureError),
    #[error(transparent)]
    Verify(#[from] RestoreError),
    #[error("verify captured WAL headers: {0}")]
    Wal(#[from] brain_storage::wal::reader::WalReadError),
}

/// Whether this manifest path is an immediate WAL segment.
pub fn is_wal_segment(relative: &Path) -> bool {
    relative.parent() == Some(Path::new(WAL_DIR))
        && captured_as(relative) == Some(CapturedAs::AppendOnly)
}

/// The root of a generation's records, relative to the shard.
pub fn generation_root(relative: &Path) -> Option<&Path> {
    let mut components = relative.components();
    match (
        components.next()?,
        components.next()?,
        components.next()?,
        components.next()?,
        components.next()?,
        components.next()?,
        components.next()?,
    ) {
        (
            Component::Normal(ns),
            Component::Normal(_namespace),
            Component::Normal(spaces),
            Component::Normal(_space),
            Component::Normal(generations),
            Component::Normal(_generation),
            Component::Normal(file),
        ) if ns == NS_DIR // protocol-token: Brain's data layout name
            && spaces == SPACES_DIR // protocol-token: Brain's data layout name
            && generations == SPACE_GENERATIONS_DIR // protocol-token: Brain's data layout name
            && file == SPACE_RECORDS_FILE
            && components.next().is_none() =>
        {
            relative.parent()
        }
        _ => None,
    }
}

/// Capture stores before their WAL tail, then capture the remaining files.
/// A completed staged inventory is the only input to the manifest.
pub fn capture_tree(
    root: &Path,
    staging: &Path,
    checkpoint: &CheckpointDurability,
    shard_uuid: [u8; 16],
    durable_lsn: u64,
    arena_image: ImageCapture,
) -> Result<BTreeSet<String>, CaptureError> {
    let pre_staged = [METADATA_DB_FILE, ARENA_FILE];
    let mut files = BTreeSet::from(pre_staged.map(str::to_owned));
    let mut capture = |relative: &Path| {
        if pre_staged.iter().any(|file| relative == Path::new(file)) {
            return Ok(());
        }
        let policy = captured_as(relative);
        if matches!(policy, Some(CapturedAs::Excluded(_))) {
            return Ok(());
        }
        let source = root.join(relative);
        let target = staging.join(relative);
        let key = relative
            .to_str()
            .filter(|key| *key != MANIFEST_FILE)
            .ok_or_else(|| invalid_entry(&source))?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        match policy {
            Some(CapturedAs::InPlaceStore) => checkpoint.capture_store(&source, &target)?,
            Some(CapturedAs::MemoryMapped) => return Err(invalid_entry(&source).into()),
            _ => brain_storage::reflink_or_copy(&source, &target)?,
        }
        files.insert(key.to_owned());
        Ok::<_, CaptureError>(())
    };
    let ns = Path::new(NS_DIR);
    match fs::symlink_metadata(root.join(ns)) {
        Ok(meta) if meta.is_dir() => walk(root, ns, generation_directory, &mut |relative| {
            if generation_root(relative).is_some() {
                capture(relative)?;
            }
            Ok(())
        })?,
        Ok(_) => return Err(invalid_entry(&root.join(ns)).into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    let mut segments = Vec::new();
    let wal = Path::new(WAL_DIR);
    if !fs::symlink_metadata(root.join(wal))?.is_dir() {
        return Err(invalid_entry(&root.join(wal)).into());
    }
    walk(root, wal, |_| false, &mut |relative| {
        if is_wal_segment(relative) {
            segments.push(relative.to_owned());
        }
        Ok(())
    })?;
    // The highest sequence may still be growing. Capture it first, so a
    // rollover cannot put a torn copy before a later captured segment.
    segments.sort_unstable();
    for relative in segments.iter().rev() {
        match capture(relative) {
            Ok(()) => {}
            Err(CaptureError::Io(error)) if error.kind() == io::ErrorKind::NotFound => {
                // Retention may unlink an older prefix below the pinned point.
                // The staged suffix must still reach the replay boundary.
                let target = staging.join(relative);
                match fs::remove_file(target) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
                break;
            }
            Err(error) => return Err(error),
        }
    }
    let reader = brain_storage::wal::reader::WalReader::open(staging.join(wal), shard_uuid)?;
    let replay_start = durable_lsn.saturating_add(1);
    if let Some(first) = reader.segments().first() {
        if first.starting_lsn > replay_start {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "captured WAL starts at {}, needs LSN {replay_start}",
                    first.starting_lsn
                ),
            )
            .into());
        }
    }

    walk(root, Path::new(""), |_| true, &mut |relative| {
        if generation_root(relative).is_none() {
            capture(relative)?;
        }
        Ok(())
    })?;
    arena_image.finish()?;
    require_complete(staging, &files)?;
    if files.contains(NAMESPACE_CATALOG_FILE) {
        require_registered_namespaces(staging)?;
    }
    Ok(files)
}

/// WAL routing requires every captured namespace to have an entry in the
/// shard registry imaged at the recovery point.
fn require_registered_namespaces(staging: &Path) -> Result<(), CaptureError> {
    use redb::ReadableDatabase;

    let catalog = brain_storage::load_catalog(staging).map_err(io::Error::other)?;
    if catalog.is_empty() {
        return Ok(());
    }
    // redb can repair a crash image on open. Keep the staged bytes intact.
    let temporary = tempfile::tempdir_in(staging)?;
    let copy = temporary.path().join(METADATA_DB_FILE);
    brain_storage::reflink_or_copy(&staging.join(METADATA_DB_FILE), &copy)?;
    let db = redb::Database::open(copy).map_err(io::Error::other)?;
    let txn = db.begin_read().map_err(io::Error::other)?;
    for entry in catalog {
        let registered = brain_metadata::namespace::namespace_name(
            &txn,
            brain_core::NamespaceId::from(entry.id),
        )
        .map_err(io::Error::other)?;
        if registered.is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "namespace {} is absent from the captured shard registry",
                    entry.id
                ),
            )
            .into());
        }
    }
    Ok(())
}

pub fn digest_tree(
    staging: &Path,
    files: BTreeSet<String>,
) -> io::Result<BTreeMap<String, FileDigest>> {
    files
        .into_iter()
        .map(|relative| {
            let path = staging.join(&relative);
            let size = fs::metadata(&path)?.len();
            let blake3 = blake3_hex(&path)?;
            Ok((relative, FileDigest { size, blake3 }))
        })
        .collect()
}

// Components below ns/ alternate between layout directories and identifiers.
fn generation_directory(relative: &Path) -> bool {
    let mut components = relative.components();
    let expected = [
        Some(NS_DIR),
        None,
        Some(SPACES_DIR),
        None,
        Some(SPACE_GENERATIONS_DIR),
        None,
    ];
    for dir in expected {
        match components.next() {
            Some(Component::Normal(name)) if dir.is_none_or(|dir| name == dir) => {}
            None => return true,
            _ => return false,
        }
    }
    components.next().is_none()
}

fn walk(
    root: &Path,
    dir: &Path,
    descend: impl Fn(&Path) -> bool + Copy,
    file: &mut impl FnMut(&Path) -> Result<(), CaptureError>,
) -> Result<(), CaptureError> {
    let mut vectors = None;
    for entry in fs::read_dir(root.join(dir))? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let relative = dir.join(entry.file_name());
        if kind.is_dir() {
            let name = entry.file_name();
            if relative != Path::new(WAL_DIR)
                && !matches!(captured_as(&relative), Some(CapturedAs::Excluded(_)))
                && descend(&relative)
            {
                // protocol-token: Brain's data layout name
                if name == SPACE_VECTORS_DIR {
                    vectors = Some(relative);
                } else {
                    walk(root, &relative, descend, file)?;
                }
            }
        } else if kind.is_file() {
            file(&relative)?;
        } else {
            return Err(invalid_entry(&entry.path()).into());
        }
    }
    // Copy the tip in this directory before the vector segments it names.
    if let Some(vectors) = vectors {
        walk(root, &vectors, descend, file)?;
    }
    Ok(())
}

fn invalid_entry(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("unsupported backup entry {}", path.display()),
    )
}
