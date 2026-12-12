//! Crash-safe removal of a deleted space's index directory.
//!
//! A deleted space's index directory leaves its live name in one rename before
//! any file in it is removed. A crash therefore leaves either the whole live
//! directory or its tombstone, never a partly removed index under the live
//! name. Both belong to a space whose records are already gone, and the boot
//! sweep removes either.

use std::io;
use std::path::{Path, PathBuf};

/// The suffix a deleted space's index directory carries while it is removed.
pub const TOMBSTONE_SUFFIX: &str = "erasing";

/// Remove one index directory of a deleted space. An absent directory is
/// already erased; a tombstone a crash left behind is removed first.
pub fn erase_index_dir(dir: &Path) -> io::Result<()> {
    let tombstone = tombstone_of(dir);
    remove_if_present(&tombstone)?;
    match std::fs::rename(dir, &tombstone) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    }
    if let Some(parent) = dir.parent() {
        std::fs::File::open(parent)?.sync_all()?;
    }
    remove_if_present(&tombstone)
}

fn tombstone_of(dir: &Path) -> PathBuf {
    let mut name = dir.file_name().unwrap_or_default().to_os_string();
    name.push(".");
    name.push(TOMBSTONE_SUFFIX);
    dir.with_file_name(name)
}

fn remove_if_present(dir: &Path) -> io::Result<()> {
    match std::fs::remove_dir_all(dir) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index_dir(root: &Path) -> PathBuf {
        let dir = root
            .join("derived")
            .join(brain_storage::layout::MEMORY_TEXT_TANTIVY_DIR);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("meta.json"), b"{}").unwrap();
        std::fs::write(dir.join("segment.idx"), b"plaintext").unwrap();
        dir
    }

    #[test]
    fn an_erased_index_leaves_neither_its_directory_nor_a_tombstone() {
        let root = tempfile::tempdir().unwrap();
        let dir = index_dir(root.path());
        erase_index_dir(&dir).unwrap();
        assert!(!dir.exists());
        assert!(!tombstone_of(&dir).exists());
        assert_eq!(
            std::fs::read_dir(root.path().join("derived"))
                .unwrap()
                .count(),
            0
        );
    }

    #[test]
    fn a_tombstone_left_by_a_crash_is_removed_by_the_next_erase() {
        let root = tempfile::tempdir().unwrap();
        let dir = index_dir(root.path());
        std::fs::rename(&dir, tombstone_of(&dir)).unwrap();
        erase_index_dir(&dir).unwrap();
        assert!(!dir.exists());
        assert!(!tombstone_of(&dir).exists());
    }

    #[test]
    fn erasing_an_absent_index_succeeds() {
        let root = tempfile::tempdir().unwrap();
        erase_index_dir(
            &root
                .path()
                .join("derived")
                .join(brain_storage::layout::STATEMENTS_TANTIVY_DIR),
        )
        .unwrap();
    }

    #[test]
    fn the_tombstone_sits_beside_the_index_under_the_same_space() {
        let dir = Path::new("/ns/spaces/s/derived/statements.tantivy");
        assert_eq!(
            tombstone_of(dir),
            Path::new("/ns/spaces/s/derived/statements.tantivy.erasing")
        );
    }
}
