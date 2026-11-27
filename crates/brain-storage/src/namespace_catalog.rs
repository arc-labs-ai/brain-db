//! The shard namespace catalog.
//!
//! This is a cache, not an authority.  Today `metadata.redb`'s
//! `NAMESPACE_BY_NAME_TABLE` is load-bearing: if this file is absent, stale,
//! corrupt, or contradictory, the store wins and the catalog is rebuilt from
//! it.  That authority flips only when per-namespace `metadata.redb` lands
//! (B4), because that is the first point at which boot cannot read the
//! authority before opening a namespace store.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::ShardPaths;

const CATALOG_VERSION: u32 = 1;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct NamespaceCatalogEntry {
    pub id: u32,
    pub name: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
struct NamespaceCatalogFile {
    version: u32,
    namespaces: Vec<NamespaceCatalogEntry>,
}

#[derive(Debug, thiserror::Error)]
pub enum NamespaceCatalogError {
    #[error("catalog I/O: {0}")]
    Io(#[from] io::Error),
    #[error("catalog JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported catalog version {0}")]
    Version(u32),
}

/// Load the cache. `NotFound` is intentionally preserved so boot can treat an
/// absent catalog as the normal first-open and rebuild it from the store.
pub fn load_catalog(
    shard_root: &Path,
) -> Result<Vec<NamespaceCatalogEntry>, NamespaceCatalogError> {
    let bytes = fs::read(ShardPaths::at(shard_root).namespace_catalog())?;
    let file: NamespaceCatalogFile = serde_json::from_slice(&bytes)?;
    if file.version != CATALOG_VERSION {
        return Err(NamespaceCatalogError::Version(file.version));
    }
    Ok(file.namespaces)
}

/// Replace the cache with a durable, same-directory atomic rename.
pub fn write_catalog(
    shard_root: &Path,
    entries: &[NamespaceCatalogEntry],
) -> Result<(), NamespaceCatalogError> {
    let paths = ShardPaths::at(shard_root);
    let target = paths.namespace_catalog();
    let tmp = catalog_temp_path(&target);
    let bytes = serde_json::to_vec_pretty(&NamespaceCatalogFile {
        version: CATALOG_VERSION,
        namespaces: entries.to_vec(),
    })?;

    let result = (|| {
        let mut file = OpenOptions::new().create_new(true).write(true).open(&tmp)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, &target)?;
        sync_directory(shard_root)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result.map_err(NamespaceCatalogError::Io)
}

fn catalog_temp_path(target: &Path) -> PathBuf {
    target.with_file_name(format!(
        ".{}.{}.tmp",
        target.file_name().unwrap().to_string_lossy(),
        std::process::id()
    ))
}

fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    fn entry(id: u32, name: &str) -> NamespaceCatalogEntry {
        NamespaceCatalogEntry {
            id,
            name: name.to_owned(),
        }
    }

    #[test]
    fn atomic_catalog_round_trips_after_reopen() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        write_catalog(dir.path(), &[entry(0, "brain"), entry(1, "acme")]).unwrap();

        assert_eq!(
            load_catalog(dir.path()).unwrap(),
            vec![entry(0, "brain"), entry(1, "acme")]
        );
    }

    #[test]
    fn truncated_catalog_is_reported_as_unreadable() {
        let dir = tempfile::tempdir().unwrap();
        crate::ensure_dirs(dir.path()).unwrap();
        fs::write(
            ShardPaths::at(dir.path()).namespace_catalog(),
            b"{\"version\":1",
        )
        .unwrap();

        assert!(matches!(
            load_catalog(dir.path()),
            Err(NamespaceCatalogError::Json(_))
        ));
    }
}
