//! Bounded, read-only evidence for one exact physical space generation.
//!
//! This module does not register, publish, repair, create or open an engine.
//! Admission is a filesystem snapshot, not authorization for a mutating open.
//! The lifecycle owner must separately hold publication/operation leases and
//! pass verified descriptors to engine adapters before serving the generation.
//! Existing symlinks and direct hardlinked files are refused. Concurrent
//! pathname replacement is not excluded by a snapshot; descriptor-relative
//! engine opens and lifecycle leases remain required. Nested vector/index
//! contents are not recursively scanned or admitted by this record check.

use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{
    GenerationFileIdentity, NamespaceUuid, SpaceGenerationPaths, SpaceIdentity, SpaceLayoutError,
};

const MAX_PUBLICATION_BYTES: usize = 1024;
const MAX_PATH_COMPONENTS: usize = 80;

#[derive(Debug, thiserror::Error)]
pub enum SpaceCatalogError {
    #[error(transparent)]
    Layout(#[from] SpaceLayoutError),
    #[error("space publication I/O at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("required space publication member is absent: {0}")]
    Missing(PathBuf),
    #[error("unsafe space publication member: {0}")]
    UnsafeMember(PathBuf),
    #[error("space generation has too many direct members")]
    TooManyMembers,
    #[error("space publication exceeds its byte bound")]
    TooLarge,
    #[error("invalid space publication JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid canonical UUID in space publication field {0}")]
    InvalidUuid(&'static str),
    #[error("space publication does not match the requested namespace, space and generation")]
    OwnerMismatch,
    #[error("space publication changed during read: {0}")]
    Changed(PathBuf),
    #[error("published space records are empty: {0}")]
    EmptyRecords(PathBuf),
    #[error("space publication checksum does not match its fields")]
    Checksum,
}

/// Strict identity record of one generation and the records file it owns.
/// It contains no caller-selected paths or filenames. The records file identity
/// is durable: it survives a file-level copy of the data directory, and a
/// manifest whose checksum does not cover its exact fields is refused.
#[derive(Clone, Debug)]
pub struct SpacePublicationRecord {
    identity: SpaceIdentity,
    records: GenerationFileIdentity,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PublicationWire {
    namespace: String,
    space: String,
    generation: String,
    records: String,
    checksum: String,
}

impl SpacePublicationRecord {
    #[must_use]
    pub fn new(identity: SpaceIdentity, records: GenerationFileIdentity) -> Self {
        Self { identity, records }
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    /// The durable identity of the generation's records file.
    #[must_use]
    pub fn records(&self) -> GenerationFileIdentity {
        self.records
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, SpaceCatalogError> {
        let bytes = serde_json::to_vec(&PublicationWire {
            namespace: self.identity.namespace().to_string(),
            space: self.identity.space().0.to_string(),
            generation: self.identity.generation().to_string(),
            records: Uuid::from_bytes(self.records.as_bytes()).to_string(),
            checksum: format!("{:08x}", publication_checksum(self.identity, self.records)),
        })?;
        if bytes.len() > MAX_PUBLICATION_BYTES {
            return Err(SpaceCatalogError::TooLarge);
        }
        Ok(bytes)
    }

    /// Decode only the declared exact owner; malformed state is never absence.
    pub fn from_bytes(bytes: &[u8], expected: SpaceIdentity) -> Result<Self, SpaceCatalogError> {
        if bytes.len() > MAX_PUBLICATION_BYTES {
            return Err(SpaceCatalogError::TooLarge);
        }
        if bytes.trim_ascii_start().first() != Some(&b'{') {
            return Err(<serde_json::Error as serde::de::Error>::custom(
                "expected a space publication object",
            )
            .into());
        }
        let wire: PublicationWire = serde_json::from_slice(bytes)?;
        let namespace = canonical_uuid(&wire.namespace, "namespace")?;
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(*namespace.as_bytes()),
            brain_core::SpaceId(canonical_uuid(&wire.space, "space")?),
            canonical_uuid(&wire.generation, "generation")?,
        )?;
        let records =
            GenerationFileIdentity::new(*canonical_uuid(&wire.records, "records")?.as_bytes())
                .map_err(|_| SpaceCatalogError::InvalidUuid("records"))?;
        if wire.checksum != format!("{:08x}", publication_checksum(identity, records)) {
            return Err(SpaceCatalogError::Checksum);
        }
        if identity != expected {
            return Err(SpaceCatalogError::OwnerMismatch);
        }
        Ok(Self { identity, records })
    }

    /// Read at most the publication format's byte bound from an opened member.
    pub fn from_reader(
        reader: impl Read,
        expected: SpaceIdentity,
    ) -> Result<Self, SpaceCatalogError> {
        let mut bytes = Vec::with_capacity(MAX_PUBLICATION_BYTES + 1);
        reader
            .take((MAX_PUBLICATION_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|source| SpaceCatalogError::Io {
                path: PathBuf::from("space publication descriptor"),
                source,
            })?;
        Self::from_bytes(&bytes, expected)
    }
}

/// CRC-32C over the raw bytes of the four identity fields, in wire order.
fn publication_checksum(identity: SpaceIdentity, records: GenerationFileIdentity) -> u32 {
    let mut bytes = [0u8; 64];
    bytes[..16].copy_from_slice(identity.namespace().as_bytes());
    bytes[16..32].copy_from_slice(identity.space().0.as_bytes());
    bytes[32..48].copy_from_slice(identity.generation().as_bytes());
    bytes[48..].copy_from_slice(&records.as_bytes());
    crc32c::crc32c(&bytes)
}

fn canonical_uuid(value: &str, field: &'static str) -> Result<Uuid, SpaceCatalogError> {
    let uuid = Uuid::try_parse(value).map_err(|_| SpaceCatalogError::InvalidUuid(field))?;
    if uuid.to_string() != value {
        return Err(SpaceCatalogError::InvalidUuid(field));
    }
    Ok(uuid)
}

/// Read-only publication evidence. It grants no creation or mutation rights.
#[derive(Debug)]
pub struct SpacePublication {
    paths: SpaceGenerationPaths,
    record: SpacePublicationRecord,
}

impl SpacePublication {
    /// Inspect a generation without creating, repairing or initializing files.
    ///
    /// Direct generation membership and each projected path component are
    /// bounded. Vector/index contents and engine/key validity belong to their
    /// adapters; this snapshot cannot authorize a later pathname-based open.
    pub fn admit(paths: &SpaceGenerationPaths) -> Result<Self, SpaceCatalogError> {
        check_directory_chain(paths.root())?;
        let root_before = required_metadata(paths.root())?;
        inspect_members(paths)?;
        let manifest = paths.publication_record();
        let before = required_metadata(&manifest)?;
        require_regular(&manifest, &before)?;
        if before.len() > MAX_PUBLICATION_BYTES as u64 {
            return Err(SpaceCatalogError::TooLarge);
        }
        // O_NONBLOCK also keeps a replaced FIFO from blocking this reader.
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&manifest)
            .map_err(|source| io_error(&manifest, source))?;
        let opened = file
            .metadata()
            .map_err(|source| io_error(&manifest, source))?;
        require_regular(&manifest, &opened)?;
        if !same_file(&before, &opened) {
            return Err(SpaceCatalogError::Changed(manifest));
        }
        let bytes = read_bounded(file, &manifest)?;
        let record = SpacePublicationRecord::from_bytes(&bytes, paths.identity())?;
        check_directory_chain(paths.root())?;
        let root_after = required_metadata(paths.root())?;
        let after = required_metadata(&manifest)?;
        if !same_file(&root_before, &root_after) || !same_file(&opened, &after) {
            return Err(SpaceCatalogError::Changed(manifest));
        }
        inspect_members(paths)?;
        Ok(Self {
            paths: paths.clone(),
            record,
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.record.identity()
    }

    #[must_use]
    pub fn paths(&self) -> &SpaceGenerationPaths {
        &self.paths
    }
}

fn io_error(path: &Path, source: io::Error) -> SpaceCatalogError {
    if source.kind() == io::ErrorKind::NotFound {
        SpaceCatalogError::Missing(path.to_path_buf())
    } else {
        SpaceCatalogError::Io {
            path: path.to_path_buf(),
            source,
        }
    }
}

fn required_metadata(path: &Path) -> Result<Metadata, SpaceCatalogError> {
    fs::symlink_metadata(path).map_err(|source| io_error(path, source))
}

fn require_regular(path: &Path, metadata: &Metadata) -> Result<(), SpaceCatalogError> {
    if !metadata.file_type().is_file() || metadata.nlink() != 1 {
        return Err(SpaceCatalogError::UnsafeMember(path.to_path_buf()));
    }
    Ok(())
}

fn same_file(first: &Metadata, second: &Metadata) -> bool {
    first.dev() == second.dev()
        && first.ino() == second.ino()
        && first.len() == second.len()
        && first.mtime() == second.mtime()
        && first.mtime_nsec() == second.mtime_nsec()
        && first.ctime() == second.ctime()
        && first.ctime_nsec() == second.ctime_nsec()
        && first.file_type() == second.file_type()
}

fn check_directory_chain(path: &Path) -> Result<(), SpaceCatalogError> {
    if !path.is_absolute() || path.components().count() > MAX_PATH_COMPONENTS {
        return Err(SpaceCatalogError::UnsafeMember(path.to_path_buf()));
    }
    let mut cursor = PathBuf::new();
    for component in path.components() {
        match component {
            Component::RootDir | Component::Normal(_) => cursor.push(component.as_os_str()),
            _ => return Err(SpaceCatalogError::UnsafeMember(path.to_path_buf())),
        }
        let metadata = required_metadata(&cursor)?;
        if !metadata.file_type().is_dir() {
            return Err(SpaceCatalogError::UnsafeMember(cursor));
        }
    }
    Ok(())
}

fn read_bounded(file: File, path: &Path) -> Result<Vec<u8>, SpaceCatalogError> {
    let mut bytes = Vec::with_capacity(MAX_PUBLICATION_BYTES + 1);
    file.take((MAX_PUBLICATION_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|source| io_error(path, source))?;
    if bytes.len() > MAX_PUBLICATION_BYTES {
        return Err(SpaceCatalogError::TooLarge);
    }
    Ok(bytes)
}

fn inspect_members(paths: &SpaceGenerationPaths) -> Result<(), SpaceCatalogError> {
    let records = paths.records();
    let metadata = required_metadata(&records)?;
    require_regular(&records, &metadata)?;
    if metadata.len() == 0 {
        return Err(SpaceCatalogError::EmptyRecords(records));
    }
    let vectors = paths.vectors();
    if !required_metadata(&vectors)?.file_type().is_dir() {
        return Err(SpaceCatalogError::UnsafeMember(vectors));
    }
    for (count, entry) in fs::read_dir(paths.root())
        .map_err(|source| io_error(paths.root(), source))?
        .enumerate()
    {
        if count >= SpaceGenerationPaths::MEMBERS {
            return Err(SpaceCatalogError::TooManyMembers);
        }
        let entry = entry.map_err(|source| io_error(paths.root(), source))?;
        let path = entry.path();
        let metadata = required_metadata(&path)?;
        if path == paths.publication_record() || path == paths.records() || path == paths.tip() {
            require_regular(&path, &metadata)?;
        } else if path == paths.vectors() || path == paths.derived() {
            if !metadata.file_type().is_dir() {
                return Err(SpaceCatalogError::UnsafeMember(path));
            }
        } else {
            return Err(SpaceCatalogError::UnsafeMember(path));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NamespacePaths, SpaceGenerationPaths};
    use brain_core::SpaceId;

    fn identity(namespace: u8, space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([namespace; 16]),
            SpaceId(Uuid::from_bytes([space; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn paths(root: &Path, id: SpaceIdentity) -> SpaceGenerationPaths {
        let namespace = NamespacePaths::at(root, id.namespace());
        SpaceGenerationPaths::new(root, &namespace, id).unwrap()
    }

    fn fixture() -> (tempfile::TempDir, SpaceGenerationPaths) {
        let dir = tempfile::tempdir().unwrap();
        let projected = paths(dir.path(), identity(1, 2, 3));
        fs::create_dir_all(projected.vectors()).unwrap();
        fs::write(projected.records(), b"owned synthetic records").unwrap();
        fs::write(
            projected.publication_record(),
            SpacePublicationRecord::new(projected.identity(), GenerationFileIdentity::mint())
                .to_bytes()
                .unwrap(),
        )
        .unwrap();
        (dir, projected)
    }

    #[test]
    fn identity_rejects_nil_namespace_space_and_generation() {
        for (namespace, space, generation) in [(0, 2, 3), (1, 0, 3), (1, 2, 0)] {
            assert!(matches!(
                SpaceIdentity::new(
                    NamespaceUuid::from_bytes([namespace; 16]),
                    SpaceId(Uuid::from_bytes([space; 16])),
                    Uuid::from_bytes([generation; 16]),
                ),
                Err(SpaceLayoutError::NilIdentity(_)),
            ));
        }
    }

    #[test]
    fn paths_separate_namespaces_siblings_and_recreated_generations() {
        let dir = tempfile::tempdir().unwrap();
        let first = paths(dir.path(), identity(1, 2, 3));
        for other in [identity(4, 2, 3), identity(1, 4, 3), identity(1, 2, 4)] {
            let second = paths(dir.path(), other);
            assert_ne!(first.root(), second.root());
            assert_ne!(first.staged_root(), second.staged_root());
            assert_ne!(first.records(), second.records());
            assert_ne!(first.tip(), second.tip());
            assert_ne!(first.vectors(), second.vectors());
            assert_ne!(first.derived(), second.derived());
        }
        let id = first.identity();
        let space = first
            .namespace_root()
            .join("spaces")
            .join(id.space().0.to_string());
        assert_eq!(
            first.root(),
            space.join("generations").join(id.generation().to_string())
        );
        assert_eq!(
            first.staged_root(),
            space.join(".staging").join(id.generation().to_string())
        );
        assert_eq!(first.records(), first.root().join("records.redb"));
        assert_eq!(first.tip(), first.root().join("tip"));
        assert_eq!(first.vectors(), first.root().join("vectors"));
        assert_eq!(first.derived(), first.root().join("derived"));
        assert_eq!(
            first.staged_records(),
            first.staged_root().join("records.redb")
        );
        assert_eq!(first.staged_tip(), first.staged_root().join("tip"));
        assert_eq!(first.staged_vectors(), first.staged_root().join("vectors"));
        assert_eq!(first.staged_derived(), first.staged_root().join("derived"));
        assert_ne!(first.root(), first.staged_root());
    }

    #[test]
    fn namespace_path_cannot_supply_a_foreign_owner_or_shard() {
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let id = identity(1, 2, 3);
        let foreign_namespace = NamespacePaths::at(dir.path(), identity(4, 2, 3).namespace());
        assert!(matches!(
            SpaceGenerationPaths::new(dir.path(), &foreign_namespace, id),
            Err(SpaceLayoutError::NamespaceMismatch),
        ));
        let foreign_shard = NamespacePaths::at(other.path(), id.namespace());
        assert!(matches!(
            SpaceGenerationPaths::new(dir.path(), &foreign_shard, id),
            Err(SpaceLayoutError::NamespacePathMismatch),
        ));
    }

    #[test]
    fn anchor_is_absolute_bounded_and_has_no_parent_components() {
        let id = identity(1, 2, 3);
        for root in [
            PathBuf::from("relative"),
            PathBuf::from("/owned/../foreign"),
            PathBuf::from(format!("/{}", "x/".repeat(65))),
            PathBuf::from(format!("/{}", "x".repeat(2049))),
        ] {
            let namespace = NamespacePaths::at(&root, id.namespace());
            assert!(matches!(
                SpaceGenerationPaths::new(&root, &namespace, id),
                Err(SpaceLayoutError::InvalidAnchor),
            ));
        }
    }

    #[test]
    fn record_round_trip_binds_the_exact_three_part_identity() {
        let id = identity(1, 2, 3);
        let bytes = SpacePublicationRecord::new(id, GenerationFileIdentity::mint())
            .to_bytes()
            .unwrap();
        assert!(bytes.len() <= MAX_PUBLICATION_BYTES);
        assert_eq!(
            SpacePublicationRecord::from_bytes(&bytes, id)
                .unwrap()
                .identity(),
            id
        );
        for foreign in [identity(4, 2, 3), identity(1, 4, 3), identity(1, 2, 4)] {
            assert!(matches!(
                SpacePublicationRecord::from_bytes(&bytes, foreign),
                Err(SpaceCatalogError::OwnerMismatch),
            ));
        }
    }

    #[test]
    fn record_refuses_unknown_duplicate_missing_and_malformed_fields() {
        let id = identity(1, 2, 3);
        let bytes = SpacePublicationRecord::new(id, GenerationFileIdentity::mint())
            .to_bytes()
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let extra = text.replacen('{', "{\"path\":\"../foreign\",", 1);
        let duplicate = text.replacen('{', "{\"namespace\":\"foreign\",", 1);
        for malformed in [
            extra.as_bytes(),
            duplicate.as_bytes(),
            b"{}",
            b"not-json",
            &text.as_bytes()[..text.len() - 1],
        ] {
            assert!(matches!(
                SpacePublicationRecord::from_bytes(malformed, id),
                Err(SpaceCatalogError::Json(_)),
            ));
        }
    }

    #[test]
    fn record_refuses_noncanonical_and_nil_uuid_spellings() {
        let id = identity(10, 11, 12);
        let bytes = SpacePublicationRecord::new(id, GenerationFileIdentity::mint())
            .to_bytes()
            .unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let upper = text.replace(
            &id.generation().to_string(),
            &id.generation().to_string().to_uppercase(),
        );
        assert!(matches!(
            SpacePublicationRecord::from_bytes(upper.as_bytes(), id),
            Err(SpaceCatalogError::InvalidUuid("generation")),
        ));
        let nil = text.replace(&id.generation().to_string(), &Uuid::nil().to_string());
        assert!(matches!(
            SpacePublicationRecord::from_bytes(nil.as_bytes(), id),
            Err(SpaceCatalogError::Layout(SpaceLayoutError::NilIdentity(
                "generation"
            ))),
        ));
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "admission reads the publication record through a non-blocking open, which Miri does not model"
    )]
    fn published_snapshot_is_read_only_and_missing_does_not_create() {
        let (_dir, projected) = fixture();
        let manifest = fs::read(projected.publication_record()).unwrap();
        let records = fs::read(projected.records()).unwrap();
        let snapshot = SpacePublication::admit(&projected).unwrap();
        assert_eq!(snapshot.identity(), projected.identity());
        assert_eq!(snapshot.paths().records(), projected.records());
        assert_eq!(fs::read(projected.publication_record()).unwrap(), manifest);
        assert_eq!(fs::read(projected.records()).unwrap(), records);
        let missing = paths(
            projected
                .namespace_root()
                .parent()
                .unwrap()
                .parent()
                .unwrap(),
            identity(1, 2, 8),
        );
        assert!(matches!(
            SpacePublication::admit(&missing),
            Err(SpaceCatalogError::Missing(_))
        ));
        assert!(!missing.root().exists());
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "admission reads the publication record through a non-blocking open, which Miri does not model"
    )]
    fn foreign_or_stale_publication_refuses_without_rewriting_it() {
        let (_dir, projected) = fixture();
        for foreign in [identity(4, 2, 3), identity(1, 4, 3), identity(1, 2, 4)] {
            let bytes = SpacePublicationRecord::new(foreign, GenerationFileIdentity::mint())
                .to_bytes()
                .unwrap();
            fs::write(projected.publication_record(), &bytes).unwrap();
            assert!(matches!(
                SpacePublication::admit(&projected),
                Err(SpaceCatalogError::OwnerMismatch)
            ));
            assert_eq!(fs::read(projected.publication_record()).unwrap(), bytes);
        }
    }

    #[test]
    fn uncommitted_stage_cannot_satisfy_publication() {
        let dir = tempfile::tempdir().unwrap();
        let projected = paths(dir.path(), identity(1, 2, 3));
        fs::create_dir_all(projected.staged_vectors()).unwrap();
        fs::write(projected.staged_records(), b"staged records").unwrap();
        fs::write(
            projected.staged_publication_record(),
            SpacePublicationRecord::new(projected.identity(), GenerationFileIdentity::mint())
                .to_bytes()
                .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            SpacePublication::admit(&projected),
            Err(SpaceCatalogError::Missing(_))
        ));
        assert!(!projected.root().exists());
        assert!(projected.staged_records().exists());
    }

    #[test]
    fn oversized_manifest_is_bounded_on_disk_and_in_the_codec() {
        let (_dir, projected) = fixture();
        let bytes = vec![b' '; MAX_PUBLICATION_BYTES + 1];
        assert!(matches!(
            SpacePublicationRecord::from_bytes(&bytes, projected.identity()),
            Err(SpaceCatalogError::TooLarge)
        ));
        let file = File::create(projected.publication_record()).unwrap();
        file.set_len(1 << 30).unwrap();
        assert!(matches!(
            SpacePublication::admit(&projected),
            Err(SpaceCatalogError::TooLarge)
        ));
        assert_eq!(
            fs::metadata(projected.publication_record()).unwrap().len(),
            1 << 30
        );
    }

    #[test]
    fn records_must_exist_and_be_nonempty_regular_files() {
        let (_dir, projected) = fixture();
        fs::write(projected.records(), b"").unwrap();
        assert!(matches!(
            SpacePublication::admit(&projected),
            Err(SpaceCatalogError::EmptyRecords(_))
        ));
        fs::remove_file(projected.records()).unwrap();
        assert!(matches!(
            SpacePublication::admit(&projected),
            Err(SpaceCatalogError::Missing(_))
        ));
        fs::create_dir(projected.records()).unwrap();
        assert!(matches!(
            SpacePublication::admit(&projected),
            Err(SpaceCatalogError::UnsafeMember(_))
        ));
    }

    #[test]
    fn missing_manifest_and_unknown_member_refuse_without_cleanup() {
        let (_dir, projected) = fixture();
        fs::remove_file(projected.publication_record()).unwrap();
        assert!(matches!(
            SpacePublication::admit(&projected),
            Err(SpaceCatalogError::Missing(_))
        ));
        fs::write(
            projected.publication_record(),
            SpacePublicationRecord::new(projected.identity(), GenerationFileIdentity::mint())
                .to_bytes()
                .unwrap(),
        )
        .unwrap();
        let unknown = projected.root().join("foreign.redb");
        fs::write(&unknown, b"foreign bytes").unwrap();
        assert!(matches!(
            SpacePublication::admit(&projected),
            Err(SpaceCatalogError::UnsafeMember(_))
        ));
        assert_eq!(fs::read(unknown).unwrap(), b"foreign bytes");
    }

    #[test]
    fn symlinked_direct_members_are_never_admitted() {
        use std::os::unix::fs::symlink;
        for member in ["manifest", "records", "vectors", "tip", "derived"] {
            let (_dir, projected) = fixture();
            let outside = tempfile::tempdir().unwrap();
            let file = outside.path().join("foreign");
            fs::write(&file, b"foreign bytes").unwrap();
            let (link, target) = match member {
                "manifest" => (projected.publication_record(), file.clone()),
                "records" => (projected.records(), file.clone()),
                "vectors" => (projected.vectors(), outside.path().to_path_buf()),
                "tip" => (projected.tip(), file.clone()),
                _ => (projected.derived(), outside.path().to_path_buf()),
            };
            if link.is_dir() {
                fs::remove_dir(&link).unwrap();
            } else if link.exists() {
                fs::remove_file(&link).unwrap();
            }
            symlink(target, &link).unwrap();
            assert!(matches!(
                SpacePublication::admit(&projected),
                Err(SpaceCatalogError::UnsafeMember(_))
            ));
            assert_eq!(fs::read(&file).unwrap(), b"foreign bytes");
        }
    }

    #[test]
    fn symlinked_generation_or_namespace_ancestor_is_never_admitted() {
        use std::os::unix::fs::symlink;
        for namespace_ancestor in [false, true] {
            let (_dir, projected) = fixture();
            let original = if namespace_ancestor {
                projected.namespace_root()
            } else {
                projected.root()
            };
            let moved = original.with_extension("moved");
            fs::rename(original, &moved).unwrap();
            symlink(&moved, original).unwrap();
            assert!(matches!(
                SpacePublication::admit(&projected),
                Err(SpaceCatalogError::UnsafeMember(_))
            ));
            assert!(moved.is_dir());
        }
    }

    #[test]
    fn hardlinked_manifest_or_records_cannot_alias_foreign_files() {
        for manifest in [false, true] {
            let (_dir, projected) = fixture();
            let outside = tempfile::tempdir().unwrap();
            let original = if manifest {
                projected.publication_record()
            } else {
                projected.records()
            };
            let foreign = outside.path().join("linked");
            fs::hard_link(&original, &foreign).unwrap();
            assert!(matches!(
                SpacePublication::admit(&projected),
                Err(SpaceCatalogError::UnsafeMember(_))
            ));
            assert!(foreign.is_file());
        }
    }
}
