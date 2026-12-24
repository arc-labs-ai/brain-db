//! Ordered capture of a shard's durable tree.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Component, Path};

use brain_metadata::{CheckpointDurability, StoreCaptureError};
use brain_storage::layout::{
    AIDS_CACHE_FILE, ENTITY_HNSW_FILE, LLM_CACHE_DB_FILE, NS_DIR, SNAPSHOTS_DIR, SPACES_DIR,
    SPACE_DERIVED_DIR, SPACE_GENERATIONS_DIR, SPACE_RECORDS_FILE, SPACE_STAGING_DIR,
    SPACE_VECTORS_DIR, STATEMENT_HNSW_FILE, WAL_DIR, WAL_SEGMENT_EXTENSION,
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
        && relative.extension() == Some(OsStr::new(WAL_SEGMENT_EXTENSION))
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
) -> Result<BTreeSet<String>, CaptureError> {
    let mut files = BTreeSet::new();
    let mut capture = |relative: &Path, store: bool| {
        let source = root.join(relative);
        let target = staging.join(relative);
        let key = relative
            .to_str()
            .filter(|key| *key != MANIFEST_FILE)
            .ok_or_else(|| invalid_entry(&source))?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let copy = || brain_storage::reflink_or_copy(&source, &target);
        if store {
            checkpoint.capture(&source, copy)?;
        } else {
            copy()?;
        }
        files.insert(key.to_owned());
        Ok::<_, CaptureError>(())
    };
    let ns = Path::new(NS_DIR);
    match fs::symlink_metadata(root.join(ns)) {
        Ok(meta) if meta.is_dir() => walk(root, ns, generation_directory, &mut |relative| {
            if generation_root(relative).is_some() {
                capture(relative, true)?;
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
        capture(relative, false)?;
    }
    if !segments.is_empty() {
        brain_storage::wal::reader::WalReader::open(staging.join(wal), shard_uuid)?;
    }

    walk(root, Path::new(""), |_| true, &mut |relative| {
        if generation_root(relative).is_none()
            && ![
                ENTITY_HNSW_FILE,
                SPACE_VECTORS_DIR,
                STATEMENT_HNSW_FILE,
                LLM_CACHE_DB_FILE,
                AIDS_CACHE_FILE,
            ]
            .iter()
            .any(|name| relative.file_name() == Some(OsStr::new(name)))
        {
            capture(relative, true)?;
        }
        Ok(())
    })?;
    require_complete(staging, &files)?;
    Ok(files)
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
            if relative != Path::new(SNAPSHOTS_DIR)
                && relative != Path::new(WAL_DIR)
                && name != SPACE_DERIVED_DIR
                && name != SPACE_STAGING_DIR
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
