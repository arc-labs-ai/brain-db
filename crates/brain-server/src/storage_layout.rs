//! The storage layout record — what a data directory was created with.
//!
//! `shard_count` is not a tuning knob. A space is assigned to a shard by
//! hashing its id modulo `shard_count`, and each shard's data lives under
//! `<data_dir>/<shard_id>/`. Starting the server with a different count sends
//! every space at a shard that does not hold it: the data is intact and
//! unreachable, with nothing to say so.
//!
//! That is load-bearing because the count is DERIVED from the machine for any
//! deployment that does not pin it. Without a record, moving a data directory
//! to a host with a different core count would quietly change the routing. The
//! record makes the first boot's decision durable and gives every later boot
//! something to check itself against.

/// File name of the admitted topology record under the data directory.
pub const LAYOUT_FILE: &str = "layout.json";

#[cfg(target_os = "linux")]
pub use space_layout::{admit_space_layout, AdmittedSpaceLayout, SpaceLayoutError};

#[cfg(target_os = "linux")]
mod space_layout {
    use std::fs::{self, File, Metadata, OpenOptions};
    use std::io::{self, Read, Write};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;
    use std::path::{Component, Path, PathBuf};

    use serde::{Deserialize, Serialize};

    use super::LAYOUT_FILE;

    const SPACE_FORMAT: &str = "space";
    const STAGED_FILE: &str = ".layout.json.staging";
    const MAX_RECORD_BYTES: u64 = 256;

    #[derive(Deserialize, Serialize)]
    #[serde(deny_unknown_fields)]
    struct Record {
        format: String,
        shard_count: usize,
    }

    #[derive(Debug, thiserror::Error)]
    pub enum SpaceLayoutError {
        #[error("storage root must be a directory with an existing, symlink-free parent path")]
        InvalidRoot,
        #[error("storage root changed during layout admission")]
        RootChanged,
        #[error("storage layout record must be a regular file without symlinks")]
        InvalidMarker,
        #[error("storage layout record changed during admission")]
        MarkerChanged,
        #[error("storage layout record exceeds the bounded size")]
        RecordTooLarge,
        #[error("malformed storage layout record: {0}")]
        Malformed(#[from] serde_json::Error),
        #[error("unsupported storage layout format (expected {})", SPACE_FORMAT)]
        UnsupportedFormat,
        #[error("invalid storage shard count {0}; expected 1 through 65535")]
        InvalidShardCount(usize),
        #[error("storage shard count is {recorded}, but configuration requested {configured}")]
        ShardCountMismatch { configured: usize, recorded: usize },
        #[error("unmarked storage root is not empty")]
        UnmarkedNonempty,
        #[error("interrupted storage layout publication requires inspection")]
        InterruptedPublication,
        #[error("storage layout publication collided with an existing artifact")]
        PublicationConflict,
        #[error("storage layout I/O: {0}")]
        Io(#[from] io::Error),
    }

    /// Admitted space topology and the pinned directory that was inspected.
    #[derive(Debug)]
    pub struct AdmittedSpaceLayout {
        root: PinnedDirectory,
        shard_count: usize,
    }

    impl AdmittedSpaceLayout {
        #[must_use]
        pub fn shard_count(&self) -> usize {
            self.shard_count
        }

        pub fn check_root(&self) -> Result<(), SpaceLayoutError> {
            self.root.check()
        }
    }

    #[derive(Debug)]
    struct PinnedDirectory {
        path: PathBuf,
        handle: File,
        identity: (u64, u64),
    }

    impl PinnedDirectory {
        fn open(path: PathBuf, expected: &Metadata) -> Result<Self, SpaceLayoutError> {
            let handle = File::open(&path)?;
            let opened = handle.metadata()?;
            if !opened.is_dir() || identity(&opened) != identity(expected) {
                return Err(SpaceLayoutError::RootChanged);
            }
            let root = Self {
                path,
                handle,
                identity: identity(&opened),
            };
            root.check()?;
            Ok(root)
        }

        fn check(&self) -> Result<(), SpaceLayoutError> {
            match inspect_directory(&self.path) {
                Ok(Some(found)) if identity(&found) == self.identity => Ok(()),
                Ok(_) | Err(SpaceLayoutError::InvalidRoot) => Err(SpaceLayoutError::RootChanged),
                Err(err) => Err(err),
            }
        }

        // Anchor all child operations to the directory descriptor for this admission.
        fn anchor(&self) -> PathBuf {
            Path::new("/proc/self/fd").join(self.handle.as_raw_fd().to_string())
        }
    }

    fn identity(metadata: &Metadata) -> (u64, u64) {
        (metadata.dev(), metadata.ino())
    }

    fn inspect_entry(path: &Path) -> Result<Option<Metadata>, SpaceLayoutError> {
        match fs::symlink_metadata(path) {
            Ok(metadata) => Ok(Some(metadata)),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    fn inspect_directory(path: &Path) -> Result<Option<Metadata>, SpaceLayoutError> {
        let mut prefix = PathBuf::new();
        let mut directories = path.components().peekable();
        let mut last = None;
        while let Some(component) = directories.next() {
            if !matches!(component, Component::RootDir | Component::Normal(_)) {
                return Err(SpaceLayoutError::InvalidRoot);
            }
            prefix.push(component.as_os_str());
            last = inspect_entry(&prefix)?;
            match &last {
                Some(metadata) if metadata.is_dir() => {}
                None if directories.peek().is_none() => return Ok(None),
                _ => return Err(SpaceLayoutError::InvalidRoot),
            }
        }
        Ok(last)
    }

    fn checked_shard_count(count: usize) -> Result<usize, SpaceLayoutError> {
        if (1..=usize::from(u16::MAX)).contains(&count) {
            Ok(count)
        } else {
            Err(SpaceLayoutError::InvalidShardCount(count))
        }
    }

    /// Admit an operator-owned root with the space layout marker, or publish a
    /// marker in an empty root. A missing root needs an existing parent.
    /// The parent chain and root contents must be protected from external edits.
    pub fn admit_space_layout(
        data_dir: &Path,
        configured: Option<usize>,
        derive: impl FnOnce() -> usize,
    ) -> Result<AdmittedSpaceLayout, SpaceLayoutError> {
        if data_dir.as_os_str().is_empty() {
            return Err(SpaceLayoutError::InvalidRoot);
        }
        let path = std::path::absolute(data_dir)?;
        let expected = inspect_directory(&path)?;
        let root = if let Some(expected) = expected {
            PinnedDirectory::open(path, &expected)?
        } else {
            let shard_count = checked_shard_count(configured.unwrap_or_else(derive))?;
            let root = create_root(path)?;
            publish_new_record(&root, shard_count)?;
            return Ok(AdmittedSpaceLayout { root, shard_count });
        };
        let anchor = root.anchor();
        if inspect_entry(&anchor.join(STAGED_FILE))?.is_some() {
            return Err(SpaceLayoutError::InterruptedPublication);
        }

        let marker = anchor.join(LAYOUT_FILE);
        let shard_count = if let Some(expected) = inspect_entry(&marker)? {
            let count = read_record(&marker, &expected)?;
            if let Some(configured) = configured {
                checked_shard_count(configured)?;
                if configured != count {
                    return Err(SpaceLayoutError::ShardCountMismatch {
                        configured,
                        recorded: count,
                    });
                }
            }
            count
        } else {
            require_empty(&anchor)?;
            let count = checked_shard_count(configured.unwrap_or_else(derive))?;
            publish_new_record(&root, count)?;
            count
        };
        root.check()?;
        Ok(AdmittedSpaceLayout { root, shard_count })
    }

    fn create_root(path: PathBuf) -> Result<PinnedDirectory, SpaceLayoutError> {
        let parent = path.parent().ok_or(SpaceLayoutError::InvalidRoot)?;
        let name = path.file_name().ok_or(SpaceLayoutError::InvalidRoot)?;
        let expected = inspect_directory(parent)?.ok_or(SpaceLayoutError::InvalidRoot)?;
        let parent = PinnedDirectory::open(parent.to_owned(), &expected)?;
        let child = parent.anchor().join(name);
        fs::create_dir(&child).map_err(publication_io)?;
        parent.handle.sync_all()?;
        let expected = inspect_entry(&child)?.ok_or(SpaceLayoutError::RootChanged)?;
        parent.check()?;
        PinnedDirectory::open(path, &expected)
    }

    fn read_record(path: &Path, expected: &Metadata) -> Result<usize, SpaceLayoutError> {
        if !expected.is_file() {
            return Err(SpaceLayoutError::InvalidMarker);
        }
        let handle = File::open(path)?;
        check_marker(path, expected)?;
        if identity(&handle.metadata()?) != identity(expected) {
            return Err(SpaceLayoutError::MarkerChanged);
        }
        let mut bytes = Vec::new();
        handle.take(MAX_RECORD_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_RECORD_BYTES {
            return Err(SpaceLayoutError::RecordTooLarge);
        }
        check_marker(path, expected)?;
        if bytes.trim_ascii_start().first() != Some(&b'{') {
            return Err(SpaceLayoutError::Malformed(
                <serde_json::Error as serde::de::Error>::custom("expected a storage layout object"),
            ));
        }
        let record: Record = serde_json::from_slice(&bytes)?;
        if record.format != SPACE_FORMAT {
            return Err(SpaceLayoutError::UnsupportedFormat);
        }
        checked_shard_count(record.shard_count)
    }

    fn require_empty(anchor: &Path) -> Result<(), SpaceLayoutError> {
        if fs::read_dir(anchor)?.next().transpose()?.is_some() {
            return Err(SpaceLayoutError::UnmarkedNonempty);
        }
        Ok(())
    }

    fn check_marker(path: &Path, expected: &Metadata) -> Result<(), SpaceLayoutError> {
        match inspect_entry(path)? {
            Some(found) if found.is_file() && identity(&found) == identity(expected) => Ok(()),
            _ => Err(SpaceLayoutError::MarkerChanged),
        }
    }

    fn publish_new_record(
        root: &PinnedDirectory,
        shard_count: usize,
    ) -> Result<(), SpaceLayoutError> {
        root.check()?;
        let anchor = root.anchor();
        require_empty(&anchor)?;
        let bytes = serde_json::to_vec(&Record {
            format: SPACE_FORMAT.to_owned(),
            shard_count,
        })?;
        let stage = anchor.join(STAGED_FILE);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage)
            .map_err(publication_io)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        // Keep the staging name durable until the final name is durable too.
        root.handle.sync_all()?;
        install_staged_record(root, &stage, &file.metadata()?)
    }

    fn install_staged_record(
        root: &PinnedDirectory,
        stage: &Path,
        expected: &Metadata,
    ) -> Result<(), SpaceLayoutError> {
        root.check()?;
        check_marker(stage, expected)?;
        let anchor = root.anchor();
        let mut entries = fs::read_dir(&anchor)?;
        let only_stage = entries.next().transpose()?.is_some_and(|entry| {
            entry.file_name().as_os_str() == std::ffi::OsStr::new(STAGED_FILE)
        }) && entries.next().transpose()?.is_none();
        if !only_stage {
            return Err(SpaceLayoutError::PublicationConflict);
        }
        let marker = anchor.join(LAYOUT_FILE);
        // Linking installs the synced file atomically and never replaces an existing name.
        fs::hard_link(stage, &marker).map_err(publication_io)?;
        check_marker(&marker, expected)?;
        root.handle.sync_all()?;
        root.check()?;
        check_marker(stage, expected)?;
        fs::remove_file(stage)?;
        root.handle.sync_all()?;
        root.check()?;
        check_marker(&marker, expected)
    }

    fn publication_io(err: io::Error) -> SpaceLayoutError {
        if err.kind() == io::ErrorKind::AlreadyExists {
            SpaceLayoutError::PublicationConflict
        } else {
            err.into()
        }
    }

    #[cfg(test)]
    pub mod fault_fixtures {
        use super::*;

        pub fn publish_against_existing_marker(path: &Path) -> Result<(), SpaceLayoutError> {
            let expected = inspect_directory(path)?.expect("fixture root");
            let root = PinnedDirectory::open(path.to_owned(), &expected)?;
            let stage = root.anchor().join(STAGED_FILE);
            let expected = fs::symlink_metadata(&stage)?;
            install_staged_record(&root, &stage, &expected)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use super::*;
    use tempfile::TempDir;

    #[cfg(target_os = "linux")]
    mod space_layout_cases {
        use std::ffi::OsString;
        use std::os::unix::fs::symlink;

        use super::super::space_layout::fault_fixtures::publish_against_existing_marker;
        use super::*;

        const SPACE_MARKER: &[u8] = br#"{"format":"space","shard_count":4}"#;
        const STAGED: &str = ".layout.json.staging";

        fn names(path: &Path) -> Vec<OsString> {
            let mut entries: Vec<_> = fs::read_dir(path)
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            entries.sort_unstable();
            entries
        }

        #[test]
        fn space_layout_publishes_then_reopens_without_resizing() {
            let d = dir();
            let root = d.path().join("data");
            let first = admit_space_layout(&root, None, || 4).unwrap();
            assert_eq!(first.shard_count(), 4);
            assert_eq!(fs::read(root.join(LAYOUT_FILE)).unwrap(), SPACE_MARKER);
            assert_eq!(names(&root), vec![OsString::from(LAYOUT_FILE)]);
            drop(first);
            fs::create_dir(root.join("0")).unwrap();
            let reopened =
                admit_space_layout(&root, None, || panic!("derive after publish")).unwrap();
            assert_eq!(reopened.shard_count(), 4);
            reopened.check_root().unwrap();
        }

        #[test]
        fn space_layout_refuses_mismatch_without_rewriting() {
            let d = dir();
            let marker = d.path().join(LAYOUT_FILE);
            fs::write(&marker, SPACE_MARKER).unwrap();
            assert!(matches!(
                admit_space_layout(d.path(), Some(5), || panic!("already configured")),
                Err(SpaceLayoutError::ShardCountMismatch {
                    configured: 5,
                    recorded: 4
                })
            ));
            assert_eq!(fs::read(marker).unwrap(), SPACE_MARKER);
            assert_eq!(names(d.path()), vec![OsString::from(LAYOUT_FILE)]);
        }

        #[test]
        fn space_layout_refuses_numeric_and_unknown_formats_in_place() {
            for (contents, unknown_format) in [
                (br#"{"version":1,"shard_count":4}"#.as_slice(), false),
                (br#"{"version":2,"shard_count":4}"#.as_slice(), false),
                (
                    br#"{"format":"unrecognized","shard_count":4}"#.as_slice(),
                    true,
                ),
            ] {
                let d = dir();
                let marker = d.path().join(LAYOUT_FILE);
                fs::write(&marker, contents).unwrap();
                fs::create_dir(d.path().join("0")).unwrap();
                let before = names(d.path());
                let error = admit_space_layout(d.path(), None, || panic!("marker already exists"))
                    .unwrap_err();
                if unknown_format {
                    assert!(matches!(error, SpaceLayoutError::UnsupportedFormat));
                } else {
                    assert!(matches!(error, SpaceLayoutError::Malformed(_)));
                }
                assert_eq!(names(d.path()), before);
                assert_eq!(fs::read(marker).unwrap(), contents);
            }
        }

        #[test]
        fn space_layout_refuses_an_unmarked_root_with_foreign_data() {
            let d = dir();
            let foreign = d.path().join("existing");
            fs::write(&foreign, b"fixture bytes").unwrap();
            let before = names(d.path());
            assert!(matches!(
                admit_space_layout(d.path(), None, || 4),
                Err(SpaceLayoutError::UnmarkedNonempty)
            ));
            assert_eq!(names(d.path()), before);
            assert_eq!(fs::read(foreign).unwrap(), b"fixture bytes");
        }

        #[test]
        fn space_layout_refuses_interrupted_stage_with_or_without_marker() {
            for marker_exists in [false, true] {
                let d = dir();
                let phase = d.path().join(STAGED);
                let marker = d.path().join(LAYOUT_FILE);
                fs::write(&phase, b"partial or foreign staging bytes").unwrap();
                if marker_exists {
                    fs::write(&marker, SPACE_MARKER).unwrap();
                }
                let before = names(d.path());
                assert!(matches!(
                    admit_space_layout(d.path(), None, || panic!("must refuse")),
                    Err(SpaceLayoutError::InterruptedPublication)
                ));
                assert_eq!(names(d.path()), before);
                assert_eq!(
                    fs::read(phase).unwrap(),
                    b"partial or foreign staging bytes"
                );
                if marker_exists {
                    assert_eq!(fs::read(marker).unwrap(), SPACE_MARKER);
                }
            }
        }

        #[test]
        fn space_layout_publisher_cannot_overwrite_a_collision() {
            let d = dir();
            let marker = d.path().join(LAYOUT_FILE);
            let stage = d.path().join(STAGED);
            fs::write(&marker, b"another publisher").unwrap();
            fs::write(&stage, SPACE_MARKER).unwrap();
            let before = names(d.path());
            assert!(matches!(
                publish_against_existing_marker(d.path()),
                Err(SpaceLayoutError::PublicationConflict)
            ));
            assert_eq!(names(d.path()), before);
            assert_eq!(fs::read(marker).unwrap(), b"another publisher");
            assert_eq!(fs::read(stage).unwrap(), SPACE_MARKER);
        }

        #[test]
        fn space_layout_bounds_marker_reads_and_rejects_unknown_fields() {
            for (bytes, oversized) in [
                (vec![0; 257], true),
                (
                    br#"{"format":"space","shard_count":4,"unknown":true}"#.to_vec(),
                    false,
                ),
                (
                    br#"{"format":"space","format":"space","shard_count":4}"#.to_vec(),
                    false,
                ),
                (br#"{"format":2,"shard_count":4}"#.to_vec(), false),
                (br#"["space",4]"#.to_vec(), false),
                (b"{".to_vec(), false),
            ] {
                let d = dir();
                let marker = d.path().join(LAYOUT_FILE);
                fs::write(&marker, &bytes).unwrap();
                let err = admit_space_layout(d.path(), None, || 4).unwrap_err();
                if oversized {
                    assert!(matches!(err, SpaceLayoutError::RecordTooLarge));
                } else {
                    assert!(matches!(err, SpaceLayoutError::Malformed(_)));
                }
                assert_eq!(names(d.path()), vec![OsString::from(LAYOUT_FILE)]);
                assert_eq!(fs::read(marker).unwrap(), bytes);
            }
        }

        #[test]
        fn space_layout_refuses_invalid_counts_before_creating_anything() {
            let d = dir();
            let absent = d.path().join("data");
            assert!(matches!(
                admit_space_layout(&absent, None, || 0),
                Err(SpaceLayoutError::InvalidShardCount(0))
            ));
            assert!(matches!(
                admit_space_layout(&absent, Some(65_536), || 4),
                Err(SpaceLayoutError::InvalidShardCount(65_536))
            ));
            assert!(names(d.path()).is_empty());
            let marker = d.path().join(LAYOUT_FILE);
            let bytes = br#"{"format":"space","shard_count":0}"#;
            fs::write(&marker, bytes).unwrap();
            assert!(matches!(
                admit_space_layout(d.path(), None, || 4),
                Err(SpaceLayoutError::InvalidShardCount(0))
            ));
            assert_eq!(fs::read(marker).unwrap(), bytes);
        }

        #[test]
        fn space_layout_refuses_symlinked_root_ancestors_and_marker() {
            let d = dir();
            let owned = d.path().join("owned");
            fs::create_dir(&owned).unwrap();
            let alias = d.path().join("alias");
            symlink(&owned, &alias).unwrap();
            let absent = alias.join("data");
            for symlinked in [&alias, &absent] {
                assert!(matches!(
                    admit_space_layout(symlinked, None, || 4),
                    Err(SpaceLayoutError::InvalidRoot)
                ));
            }
            assert!(names(&owned).is_empty());
            let contents = d.path().join("foreign");
            fs::write(&contents, SPACE_MARKER).unwrap();
            let marker = owned.join(LAYOUT_FILE);
            symlink(&contents, &marker).unwrap();
            assert!(matches!(
                admit_space_layout(&owned, None, || 4),
                Err(SpaceLayoutError::InvalidMarker)
            ));
            assert_eq!(fs::read_link(marker).unwrap(), contents);
            assert_eq!(fs::read(contents).unwrap(), SPACE_MARKER);
        }

        #[test]
        fn space_layout_reports_an_admitted_root_replacement() {
            let d = dir();
            let root = d.path().join("data");
            let admitted = admit_space_layout(&root, Some(4), || 1).unwrap();
            let moved = d.path().join("moved");
            fs::rename(&root, &moved).unwrap();
            fs::create_dir(&root).unwrap();
            assert!(matches!(
                admitted.check_root(),
                Err(SpaceLayoutError::RootChanged)
            ));
            assert_eq!(fs::read(moved.join(LAYOUT_FILE)).unwrap(), SPACE_MARKER);
            assert!(names(&root).is_empty());
        }
    }

    fn dir() -> TempDir {
        TempDir::new().expect("tempdir")
    }
}
