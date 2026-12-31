//! Descriptor-pinned generation evidence and no-replace directory publication.
//!
//! The caller holds the provisioning or Active lifecycle lease and runs this
//! blocking I/O off the reactor. These handles confer no placement, key or
//! engine authority. Operator-controlled directory ancestry must remain owned;
//! in-place writes by another holder of the same inode are outside this proof.
//! A generation's records file is identified by a durable random identity kept
//! in its manifest and in the records' owner record, so a file-level copy of a
//! stopped data directory keeps every identity; descriptor and inode checks
//! only guard the pathnames a running process has already pinned.
//! Staging initialization must close its writer and durably flush nested frame
//! contents before publication; this adapter syncs direct members and directories.

use std::ffi::{CString, OsStr};
use std::fs::{self, File, Metadata};
use std::io::{self, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};

use crate::layout::{SpacePaths, SPACE_VECTORS_DIR};
use crate::{SpaceCatalogError, SpaceGenerationPaths, SpaceIdentity, SpacePublicationRecord};

const MAX_COMPONENTS: usize = 80;
const MAX_REMOVAL_DEPTH: usize = 16;
const REMOVAL_BATCH: usize = 1024;

#[derive(Debug, thiserror::Error)]
pub enum GenerationIoError {
    #[error("generation I/O: {0}")]
    Io(#[from] io::Error),
    #[error(transparent)]
    Publication(#[from] SpaceCatalogError),
    #[error("generation member is missing")]
    Missing,
    #[error("generation member is not a safe directory or single-link regular file")]
    UnsafeMember,
    #[error("generation has unexpected or too many direct members")]
    Membership,
    #[error("generation records are empty")]
    EmptyRecords,
    #[error("generation file identity is nil")]
    InvalidFileIdentity,
    #[error("generation file identity changed")]
    Changed,
    #[error("new records descriptor belongs to a different staging locator")]
    StageLocatorMismatch,
    #[error("staged and final generation conflict")]
    Conflict,
    #[error("rename succeeded but publication needs reconciliation: {0}")]
    PublishedUncertain(#[source] Box<GenerationIoError>),
}

/// Durable identity of one generation's records file, minted once when the
/// stage is created and stored in the generation manifest and the records'
/// owner record. It never names a filesystem location, so it is unchanged by
/// a file-level copy or restore, and a records file or manifest from any other
/// stage carries a different identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GenerationFileIdentity([u8; 16]);

impl GenerationFileIdentity {
    pub fn new(bytes: [u8; 16]) -> Result<Self, GenerationIoError> {
        if bytes == [0; 16] {
            return Err(GenerationIoError::InvalidFileIdentity);
        }
        Ok(Self(bytes))
    }

    /// A fresh random identity; never nil.
    #[must_use]
    pub fn mint() -> Self {
        Self(*uuid::Uuid::new_v4().as_bytes())
    }

    #[must_use]
    pub fn as_bytes(self) -> [u8; 16] {
        self.0
    }
}

/// The file a descriptor names inside this process; never persisted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct OpenedFile {
    device: u64,
    inode: u64,
}

impl OpenedFile {
    fn of(metadata: &Metadata) -> Self {
        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
        }
    }
}

#[derive(Debug)]
struct Directory(File);

impl Directory {
    fn open_path(path: &Path) -> Result<Self, GenerationIoError> {
        if !path.is_absolute() || path.components().count() > MAX_COMPONENTS {
            return Err(GenerationIoError::UnsafeMember);
        }
        let mut directory = Self(File::open("/")?);
        for component in path.components() {
            match component {
                Component::RootDir => {}
                Component::Normal(name) => directory = directory.child(name)?,
                _ => return Err(GenerationIoError::UnsafeMember),
            }
        }
        Ok(directory)
    }

    fn child(&self, name: &OsStr) -> Result<Self, GenerationIoError> {
        Ok(Self(open_at(&self.0, name, true)?))
    }

    fn optional_child(&self, name: &OsStr) -> Result<Option<Self>, GenerationIoError> {
        match self.child(name) {
            Ok(child) => Ok(Some(child)),
            Err(GenerationIoError::Missing) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn create_child(&self, name: &OsStr, exclusive: bool) -> Result<Self, GenerationIoError> {
        let encoded = c_name(name)?;
        // SAFETY: the live directory descriptor and single-component C string
        // remain valid; mkdirat receives a fixed private permission mode.
        let result = unsafe { libc::mkdirat(self.0.as_raw_fd(), encoded.as_ptr(), 0o700) };
        if result != 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::EEXIST) {
                return Err(error.into());
            }
            if exclusive {
                return Err(GenerationIoError::Conflict);
            }
            return self.child(name);
        }
        let child = self.child(name)?;
        child.sync()?;
        self.sync()?;
        Ok(child)
    }

    fn anchor(&self) -> PathBuf {
        descriptor_path(&self.0)
    }

    fn sync(&self) -> Result<(), GenerationIoError> {
        self.0.sync_all().map_err(Into::into)
    }

    fn identity(&self) -> Result<OpenedFile, GenerationIoError> {
        Ok(OpenedFile::of(&self.0.metadata()?))
    }
}

fn c_name(name: &OsStr) -> Result<CString, GenerationIoError> {
    if name.is_empty() || name.as_bytes().contains(&b'/') || name == "." || name == ".." {
        return Err(GenerationIoError::UnsafeMember);
    }
    CString::new(name.as_bytes()).map_err(|_| GenerationIoError::UnsafeMember)
}

fn open_at(parent: &File, name: &OsStr, directory: bool) -> Result<File, GenerationIoError> {
    let name = c_name(name)?;
    let flags = libc::O_RDONLY
        | libc::O_CLOEXEC
        | libc::O_NOFOLLOW
        | libc::O_NONBLOCK
        | if directory { libc::O_DIRECTORY } else { 0 };
    // SAFETY: parent is an owned live descriptor; name is one NUL-terminated
    // component. No create flag or variadic mode is used and no memory is written.
    let descriptor = unsafe { libc::openat(parent.as_raw_fd(), name.as_ptr(), flags) };
    if descriptor < 0 {
        let error = io::Error::last_os_error();
        return Err(match error.raw_os_error() {
            Some(libc::ENOENT) => GenerationIoError::Missing,
            Some(libc::ELOOP | libc::ENOTDIR) => GenerationIoError::UnsafeMember,
            _ => error.into(),
        });
    }
    // SAFETY: successful openat returned a new descriptor owned only here.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

fn descriptor_path(file: &File) -> PathBuf {
    Path::new("/proc/self/fd").join(file.as_raw_fd().to_string())
}

fn create_new_file(parent: &Directory, name: &OsStr) -> Result<File, GenerationIoError> {
    let name = c_name(name)?;
    let flags = libc::O_RDWR
        | libc::O_CLOEXEC
        | libc::O_NOFOLLOW
        | libc::O_NONBLOCK
        | libc::O_CREAT
        | libc::O_EXCL;
    // SAFETY: the borrowed directory and NUL-terminated single component are
    // live. O_CREAT is paired with an explicit mode, and O_EXCL forbids reuse.
    let descriptor = unsafe { libc::openat(parent.0.as_raw_fd(), name.as_ptr(), flags, 0o600) };
    if descriptor < 0 {
        let error = io::Error::last_os_error();
        return Err(if error.raw_os_error() == Some(libc::EEXIST) {
            GenerationIoError::Conflict
        } else {
            error.into()
        });
    }
    // SAFETY: the successful syscall transfers this new descriptor solely here.
    Ok(unsafe { File::from_raw_fd(descriptor) })
}

/// Descriptor adapter used by the private staging owner, not a placement lease.
#[derive(Debug)]
pub struct ExclusiveStageDirectory {
    paths: SpaceGenerationPaths,
    directory: Directory,
    parents: Parents,
    records: File,
    records_opened: OpenedFile,
    file_identity: GenerationFileIdentity,
}

impl ExclusiveStageDirectory {
    pub fn create(paths: &SpaceGenerationPaths) -> Result<(Self, File), GenerationIoError> {
        let stage_parent = paths
            .staged_root()
            .parent()
            .ok_or(GenerationIoError::UnsafeMember)?;
        let space_root = stage_parent
            .parent()
            .ok_or(GenerationIoError::UnsafeMember)?;
        let spaces_root = space_root.parent().ok_or(GenerationIoError::UnsafeMember)?;
        if spaces_root.parent() != Some(paths.namespace_root()) {
            return Err(GenerationIoError::UnsafeMember);
        }
        // Namespace admission is mandatory; creation begins strictly below it.
        let namespace = Directory::open_path(paths.namespace_root())?;
        let spaces = namespace.create_child(member_name(spaces_root)?, false)?;
        let space = spaces.create_child(member_name(space_root)?, false)?;
        let final_parent = space.create_child(
            member_name(
                paths
                    .root()
                    .parent()
                    .ok_or(GenerationIoError::UnsafeMember)?,
            )?,
            false,
        )?;
        if final_parent
            .optional_child(member_name(paths.root())?)?
            .is_some()
        {
            return Err(GenerationIoError::Conflict);
        }
        let stage_parent = space.create_child(member_name(stage_parent)?, false)?;
        let directory = stage_parent.create_child(member_name(paths.staged_root())?, true)?;
        let records = create_new_file(&directory, member_name(&paths.records())?)?;
        regular(&records)?;
        records.sync_all()?;
        // A separate open-file description must not prolong the engine's lock.
        let records_pin = open_at(&directory.0, member_name(&paths.records())?, false)?;
        let records_opened = OpenedFile::of(&regular(&records)?);
        if OpenedFile::of(&regular(&records_pin)?) != records_opened {
            return Err(GenerationIoError::Changed);
        }
        directory.create_child(member_name(&paths.vectors())?, true)?;
        let file_identity = GenerationFileIdentity::mint();
        let mut publication =
            create_new_file(&directory, member_name(&paths.publication_record())?)?;
        let bytes = SpacePublicationRecord::new(paths.identity(), file_identity).to_bytes()?;
        publication.write_all(&bytes)?;
        publication.sync_all()?;
        directory.sync()?;
        let parents = Parents {
            stage: stage_parent,
            final_dir: final_parent,
        };
        parents.sync()?;
        let owner = Self {
            paths: paths.clone(),
            directory,
            parents,
            records: records_pin,
            records_opened,
            file_identity,
        };
        owner.verify_new(&records)?;
        Ok((owner, records))
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.paths.identity()
    }

    #[must_use]
    pub fn paths(&self) -> &SpaceGenerationPaths {
        &self.paths
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.file_identity
    }

    fn check_current(&self) -> Result<(), GenerationIoError> {
        let current = Parents::open(&self.paths)?;
        if current.stage.identity()? != self.parents.stage.identity()?
            || current.final_dir.identity()? != self.parents.final_dir.identity()?
        {
            return Err(GenerationIoError::Changed);
        }
        if current
            .final_dir
            .optional_child(member_name(self.paths.root())?)?
            .is_some()
        {
            return Err(GenerationIoError::Conflict);
        }
        let stage = current
            .stage
            .child(member_name(self.paths.staged_root())?)?;
        if stage.identity()? != self.directory.identity()? {
            return Err(GenerationIoError::Changed);
        }
        let records = open_at(&stage.0, member_name(&self.paths.records())?, false)?;
        if OpenedFile::of(&regular(&records)?) != self.records_opened {
            return Err(GenerationIoError::Changed);
        }
        Ok(())
    }

    pub fn verify_new(&self, records: &File) -> Result<(), GenerationIoError> {
        self.check_current()?;
        let metadata = regular(records)?;
        if OpenedFile::of(&metadata) != self.records_opened {
            return Err(GenerationIoError::Changed);
        }
        if metadata.len() != 0 || regular(&self.records)?.len() != 0 {
            return Err(GenerationIoError::Changed);
        }
        inspect_members(&self.paths, &self.directory, false)?;
        let mut entries = fs::read_dir(self.directory.anchor())?;
        // A fresh stage has exactly manifest, records and vectors, with no extras.
        if entries.nth(3).is_some() {
            return Err(GenerationIoError::Membership);
        }
        let publication = open_at(
            &self.directory.0,
            member_name(&self.paths.publication_record())?,
            false,
        )?;
        regular(&publication)?;
        if SpacePublicationRecord::from_reader(publication, self.identity())?.records()
            != self.file_identity
        {
            return Err(GenerationIoError::Changed);
        }
        Ok(())
    }

    /// The initializing engine must be closed before this durability boundary.
    pub fn sync_and_pin(self) -> Result<PinnedSpaceGeneration, GenerationIoError> {
        self.check_current()?;
        self.records.sync_all()?;
        let pin =
            PinnedSpaceGeneration::pin(&self.paths, self.directory, Some(self.file_identity))?;
        if OpenedFile::of(&regular(&pin.records)?) != self.records_opened {
            return Err(GenerationIoError::Changed);
        }
        pin.sync(&self.paths)?;
        self.parents.sync()?;
        Ok(pin)
    }
}

fn regular(file: &File) -> Result<Metadata, GenerationIoError> {
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.nlink() != 1 {
        return Err(GenerationIoError::UnsafeMember);
    }
    Ok(metadata)
}

fn member_name(path: &Path) -> Result<&OsStr, GenerationIoError> {
    path.file_name().ok_or(GenerationIoError::UnsafeMember)
}

/// Pins the scope manifest, generation directory and the records file whose
/// durable identity the manifest names.
/// Keep this owner alive throughout any existing-only engine open through its
/// descriptor path, and retain the independent Active/key/lifecycle authority.
#[derive(Debug)]
pub struct PinnedSpaceGeneration {
    identity: SpaceIdentity,
    directory: Directory,
    vectors: Directory,
    publication: File,
    records: File,
    file_identity: GenerationFileIdentity,
}

impl PinnedSpaceGeneration {
    pub fn open_staged(paths: &SpaceGenerationPaths) -> Result<Self, GenerationIoError> {
        let parents = Parents::open(paths)?;
        let (stage, final_dir) = parents.locations(paths)?;
        match (stage, final_dir) {
            (Some(stage), None) => Self::pin(paths, stage, None),
            (None, None) | (None, Some(_)) => Err(GenerationIoError::Missing),
            (Some(_), Some(_)) => Err(GenerationIoError::Conflict),
        }
    }

    pub fn open_published(
        paths: &SpaceGenerationPaths,
        expected: GenerationFileIdentity,
    ) -> Result<Self, GenerationIoError> {
        let parents = Parents::open(paths)?;
        let (stage, final_dir) = parents.locations(paths)?;
        match (stage, final_dir) {
            (None, Some(final_dir)) => Self::pin(paths, final_dir, Some(expected)),
            (Some(_), Some(_)) => Err(GenerationIoError::Conflict),
            _ => Err(GenerationIoError::Missing),
        }
    }

    fn pin(
        paths: &SpaceGenerationPaths,
        directory: Directory,
        expected: Option<GenerationFileIdentity>,
    ) -> Result<Self, GenerationIoError> {
        inspect_members(paths, &directory, false)?;
        let publication = open_at(
            &directory.0,
            member_name(&paths.publication_record())?,
            false,
        )?;
        regular(&publication)?;
        let file_identity =
            SpacePublicationRecord::from_reader(&publication, paths.identity())?.records();
        let records = open_at(&directory.0, member_name(&paths.records())?, false)?;
        let vectors = directory.child(OsStr::new(SPACE_VECTORS_DIR))?;
        let metadata = regular(&records)?;
        if metadata.len() == 0 {
            return Err(GenerationIoError::EmptyRecords);
        }
        if expected.is_some_and(|expected| expected != file_identity) {
            return Err(GenerationIoError::Changed);
        }
        inspect_members(paths, &directory, false)?;
        Ok(Self {
            identity: paths.identity(),
            directory,
            vectors,
            publication,
            records,
            file_identity,
        })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.file_identity
    }

    #[must_use]
    pub fn records_file(&self) -> &File {
        &self.records
    }

    /// This kernel descriptor path is usable only while this pin is alive.
    #[must_use]
    pub fn records_path(&self) -> PathBuf {
        descriptor_path(&self.records)
    }

    /// Existing frame codecs use this held generation directory, never its
    /// former pathname. Keep this pin borrowed through all frame I/O. The
    /// caller's lifecycle authority excludes mutation during that operation.
    pub fn frame_paths(&self) -> Result<SpacePaths, GenerationIoError> {
        let current = self.directory.child(OsStr::new(SPACE_VECTORS_DIR))?;
        if current.identity()? != self.vectors.identity()? {
            return Err(GenerationIoError::Changed);
        }
        Ok(SpacePaths {
            root: self.directory.anchor(),
        })
    }

    fn sync(&self, paths: &SpaceGenerationPaths) -> Result<(), GenerationIoError> {
        self.records.sync_all()?;
        self.publication.sync_all()?;
        inspect_members(paths, &self.directory, true)?;
        self.directory.sync()
    }
}

fn inspect_members(
    paths: &SpaceGenerationPaths,
    directory: &Directory,
    sync: bool,
) -> Result<(), GenerationIoError> {
    let publication = paths.publication_record();
    let records = paths.records();
    let tip = paths.tip();
    let vectors = paths.vectors();
    let derived = paths.derived();
    let mut required = [false; 3];
    // /proc/self/fd resolves the held directory descriptor, never an input path.
    let mut count = 0;
    for entry in fs::read_dir(directory.anchor())? {
        let name = entry?.file_name();
        // A tip being replaced is staged beside it and renamed over it; the
        // staging file belongs to an in-flight write, not to the generation.
        if is_tip_staging(&name) {
            continue;
        }
        if count >= SpaceGenerationPaths::MEMBERS {
            return Err(GenerationIoError::Membership);
        }
        count += 1;
        let is_directory = if name == member_name(&vectors)? {
            required[2] = true;
            true
        } else if name == member_name(&derived)? {
            true
        } else if name == member_name(&publication)? {
            required[0] = true;
            false
        } else if name == member_name(&records)? {
            required[1] = true;
            false
        } else if name == member_name(&tip)? {
            false
        } else {
            return Err(GenerationIoError::Membership);
        };
        let file = open_at(&directory.0, &name, is_directory)?;
        if !is_directory {
            regular(&file)?;
        }
        if sync {
            file.sync_all()?;
        }
    }
    if required.iter().all(|found| *found) {
        Ok(())
    } else {
        Err(GenerationIoError::Missing)
    }
}

/// Whether `name` is the staging file of a tip replacement:
/// `tip.<uuid>.tmp`.
fn is_tip_staging(name: &std::ffi::OsStr) -> bool {
    name.to_str()
        .and_then(|name| name.strip_prefix("tip."))
        .and_then(|rest| rest.strip_suffix(".tmp"))
        .is_some_and(|id| uuid::Uuid::try_parse(id).is_ok())
}

#[derive(Debug)]
struct Parents {
    stage: Directory,
    final_dir: Directory,
}

impl Parents {
    fn open(paths: &SpaceGenerationPaths) -> Result<Self, GenerationIoError> {
        Ok(Self {
            stage: Directory::open_path(
                paths
                    .staged_root()
                    .parent()
                    .ok_or(GenerationIoError::UnsafeMember)?,
            )?,
            final_dir: Directory::open_path(
                paths
                    .root()
                    .parent()
                    .ok_or(GenerationIoError::UnsafeMember)?,
            )?,
        })
    }

    fn locations(
        &self,
        paths: &SpaceGenerationPaths,
    ) -> Result<(Option<Directory>, Option<Directory>), GenerationIoError> {
        Ok((
            self.stage
                .optional_child(member_name(paths.staged_root())?)?,
            self.final_dir.optional_child(member_name(paths.root())?)?,
        ))
    }

    fn sync(&self) -> Result<(), GenerationIoError> {
        self.stage.sync()?;
        self.final_dir.sync()
    }
}

#[derive(Debug)]
pub enum GenerationPublication {
    Published(PinnedSpaceGeneration),
    AlreadyPublished(PinnedSpaceGeneration),
}

/// Publish only the prepared inode under exclusive generation lifecycle authority.
/// Existing destinations are never replaced; errors never remove either artifact.
pub fn publish_space_generation(
    paths: &SpaceGenerationPaths,
    expected: GenerationFileIdentity,
) -> Result<GenerationPublication, GenerationIoError> {
    let parents = Parents::open(paths)?;
    let (stage, final_dir) = parents.locations(paths)?;
    let stage = match (stage, final_dir) {
        (Some(_), Some(_)) => return Err(GenerationIoError::Conflict),
        (None, None) => return Err(GenerationIoError::Missing),
        (None, Some(final_dir)) => {
            let pin = PinnedSpaceGeneration::pin(paths, final_dir, Some(expected))?;
            pin.sync(paths)?;
            parents.sync()?;
            return Ok(GenerationPublication::AlreadyPublished(pin));
        }
        (Some(stage), None) => PinnedSpaceGeneration::pin(paths, stage, Some(expected))?,
    };
    stage.sync(paths)?;
    parents.sync()?;
    let current = parents.stage.child(member_name(paths.staged_root())?)?;
    if current.identity()? != stage.directory.identity()? {
        return Err(GenerationIoError::Changed);
    }
    let checked = PinnedSpaceGeneration::pin(paths, current, Some(expected))?;
    if OpenedFile::of(&checked.publication.metadata()?)
        != OpenedFile::of(&stage.publication.metadata()?)
        || OpenedFile::of(&checked.records.metadata()?)
            != OpenedFile::of(&stage.records.metadata()?)
    {
        return Err(GenerationIoError::Changed);
    }
    rename_no_replace(
        &parents.stage,
        member_name(paths.staged_root())?,
        &parents.final_dir,
        member_name(paths.root())?,
    )?;
    let finish = || {
        let final_dir = parents.final_dir.child(member_name(paths.root())?)?;
        if final_dir.identity()? != stage.directory.identity()? {
            return Err(GenerationIoError::Changed);
        }
        let pin = PinnedSpaceGeneration::pin(paths, final_dir, Some(expected))?;
        if OpenedFile::of(&pin.publication.metadata()?)
            != OpenedFile::of(&stage.publication.metadata()?)
            || OpenedFile::of(&pin.records.metadata()?)
                != OpenedFile::of(&stage.records.metadata()?)
        {
            return Err(GenerationIoError::Changed);
        }
        pin.sync(paths)?;
        parents.sync()?;
        Ok(GenerationPublication::Published(pin))
    };
    finish().map_err(|cause| GenerationIoError::PublishedUncertain(Box::new(cause)))
}

fn rename_no_replace(
    source: &Directory,
    source_name: &OsStr,
    destination: &Directory,
    destination_name: &OsStr,
) -> Result<(), GenerationIoError> {
    let source_name = c_name(source_name)?;
    let destination_name = c_name(destination_name)?;
    // SAFETY: both directory descriptors and single-component C strings live
    // through the syscall. RENAME_NOREPLACE cannot overwrite an existing name.
    let result = unsafe {
        libc::renameat2(
            source.0.as_raw_fd(),
            source_name.as_ptr(),
            destination.0.as_raw_fd(),
            destination_name.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    if matches!(error.raw_os_error(), Some(libc::EEXIST | libc::ENOTEMPTY)) {
        Err(GenerationIoError::Conflict)
    } else {
        Err(error.into())
    }
}

/// What one removal deleted: every non-directory entry, and the bytes of the
/// regular files among them. Entries already absent are not counted.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RemovedGeneration {
    files: u64,
    bytes: u64,
}

impl RemovedGeneration {
    #[must_use]
    pub fn files(self) -> u64 {
        self.files
    }

    #[must_use]
    pub fn bytes(self) -> u64 {
        self.bytes
    }

    fn add(&mut self, other: Self) {
        self.files += other.files;
        self.bytes += other.bytes;
    }
}

/// Removes a retired generation's final and staged roots after its root key
/// is destroyed, and fsyncs every parent whose entries can have changed.
/// Both generation parents and the space directory stay in place while either
/// parent contains an entry.
///
/// An absent entry is already removed, so a rerun after an interruption
/// completes the removal and repeats the parent fsyncs. A symlinked or
/// non-directory root or ancestor is refused before anything is removed.
/// Other entries in the space directory keep that directory in place.
/// Entries inside a root are unlinked, never followed.
pub fn remove_retired_generation(paths: &SpaceGenerationPaths) -> io::Result<RemovedGeneration> {
    remove_generation(paths).map_err(|error| match error {
        GenerationIoError::Io(error) => error,
        GenerationIoError::UnsafeMember => io::Error::new(io::ErrorKind::InvalidInput, error),
        other => io::Error::other(other),
    })
}

fn remove_generation(paths: &SpaceGenerationPaths) -> Result<RemovedGeneration, GenerationIoError> {
    let final_parent_path = paths
        .root()
        .parent()
        .ok_or(GenerationIoError::UnsafeMember)?;
    let stage_parent_path = paths
        .staged_root()
        .parent()
        .ok_or(GenerationIoError::UnsafeMember)?;
    let space_path = final_parent_path
        .parent()
        .ok_or(GenerationIoError::UnsafeMember)?;
    let spaces_path = space_path.parent().ok_or(GenerationIoError::UnsafeMember)?;
    if stage_parent_path.parent() != Some(space_path)
        || spaces_path.parent() != Some(paths.namespace_root())
    {
        return Err(GenerationIoError::UnsafeMember);
    }
    let removed = RemovedGeneration::default();
    let namespace = match Directory::open_path(paths.namespace_root()) {
        Ok(namespace) => namespace,
        Err(GenerationIoError::Missing) => return Ok(removed),
        Err(error) => return Err(error),
    };
    let Some(spaces) = namespace.optional_child(member_name(spaces_path)?)? else {
        return Ok(removed);
    };
    let Some(space) = spaces.optional_child(member_name(space_path)?)? else {
        spaces.sync()?;
        return Ok(removed);
    };
    let mut locations = Vec::with_capacity(2);
    for (parent_path, root_path) in [
        (final_parent_path, paths.root()),
        (stage_parent_path, paths.staged_root()),
    ] {
        let parent_name = member_name(parent_path)?;
        let root_name = member_name(root_path)?;
        let parent = space.optional_child(parent_name)?;
        let root = match &parent {
            Some(parent) => parent.optional_child(root_name)?,
            None => None,
        };
        locations.push((parent_name, parent, root_name, root));
    }
    let mut removed = removed;
    for (_, parent, root_name, root) in &locations {
        let Some(parent) = parent else { continue };
        if let Some(root) = root {
            removed.add(empty_directory(root, 0)?);
            unlink(parent, root_name, true)?;
        }
        parent.sync()?;
    }
    let mut parents_empty = true;
    for (_, parent, _, _) in &locations {
        if let Some(parent) = parent {
            if fs::read_dir(parent.anchor())?.next().transpose()?.is_some() {
                parents_empty = false;
                break;
            }
        }
    }
    if parents_empty {
        for (parent_name, parent, _, _) in &locations {
            if parent.is_some() {
                remove_if_empty(&space, parent_name)?;
            }
        }
    }
    space.sync()?;
    if parents_empty {
        remove_if_empty(&spaces, member_name(space_path)?)?;
    }
    spaces.sync()?;
    Ok(removed)
}

fn empty_directory(
    directory: &Directory,
    depth: usize,
) -> Result<RemovedGeneration, GenerationIoError> {
    if depth >= MAX_REMOVAL_DEPTH {
        return Err(GenerationIoError::UnsafeMember);
    }
    let mut removed = RemovedGeneration::default();
    loop {
        // Each pass lists at most one batch; removed entries leave the listing.
        let batch = fs::read_dir(directory.anchor())?
            .take(REMOVAL_BATCH)
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<io::Result<Vec<_>>>()?;
        if batch.is_empty() {
            return Ok(removed);
        }
        for name in batch {
            let metadata = match fs::symlink_metadata(directory.anchor().join(&name)) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            if metadata.is_dir() {
                removed.add(empty_directory(&directory.child(&name)?, depth + 1)?);
                unlink(directory, &name, true)?;
            } else {
                removed.files += 1;
                if metadata.is_file() {
                    removed.bytes += metadata.len();
                }
                unlink(directory, &name, false)?;
            }
        }
    }
}

fn unlink(parent: &Directory, name: &OsStr, directory: bool) -> Result<(), GenerationIoError> {
    match unlink_at(parent, name, directory) {
        Err(error) if error.raw_os_error() == Some(libc::ENOENT) => Ok(()),
        result => result.map_err(Into::into),
    }
}

fn remove_if_empty(parent: &Directory, name: &OsStr) -> Result<(), GenerationIoError> {
    match unlink_at(parent, name, true) {
        Err(error)
            if matches!(
                error.raw_os_error(),
                Some(libc::ENOENT | libc::ENOTEMPTY | libc::EEXIST)
            ) =>
        {
            Ok(())
        }
        result => result.map_err(Into::into),
    }
}

fn unlink_at(parent: &Directory, name: &OsStr, directory: bool) -> io::Result<()> {
    let encoded = c_name(name).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
    let flags = if directory { libc::AT_REMOVEDIR } else { 0 };
    // SAFETY: the live directory descriptor and single-component C string
    // remain valid through the syscall, which never follows the final name.
    let result = unsafe { libc::unlinkat(parent.0.as_raw_fd(), encoded.as_ptr(), flags) };
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

// Every test stages or opens a generation through non-blocking `openat`,
// which Miri does not model.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::{NamespacePaths, NamespaceUuid};
    use brain_core::SpaceId;
    use std::io::Read;
    use std::os::unix::fs::symlink;
    use uuid::Uuid;

    fn paths(root: &Path, namespace: u8, generation: u8) -> SpaceGenerationPaths {
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([namespace; 16]),
            SpaceId(Uuid::from_bytes([2; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap();
        SpaceGenerationPaths::new(
            root,
            &NamespacePaths::at(root, identity.namespace()),
            identity,
        )
        .unwrap()
    }

    fn staged(paths: &SpaceGenerationPaths) -> GenerationFileIdentity {
        fs::create_dir_all(paths.staged_vectors()).unwrap();
        fs::create_dir_all(paths.root().parent().unwrap()).unwrap();
        fs::write(paths.staged_records(), b"original prepared records").unwrap();
        fs::write(
            paths.staged_publication_record(),
            SpacePublicationRecord::new(paths.identity(), GenerationFileIdentity::mint())
                .to_bytes()
                .unwrap(),
        )
        .unwrap();
        PinnedSpaceGeneration::open_staged(paths)
            .unwrap()
            .file_identity()
    }

    fn bytes(file: &File) -> Vec<u8> {
        let mut result = Vec::new();
        File::open(descriptor_path(file))
            .unwrap()
            .read_to_end(&mut result)
            .unwrap();
        result
    }

    #[test]
    fn staged_publication_pins_the_same_file_and_reopens_the_final_owner() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path(), 1, 3);
        let expected = staged(&paths);
        let pin = match publish_space_generation(&paths, expected).unwrap() {
            GenerationPublication::Published(pin) => pin,
            _ => panic!("fresh stage"),
        };
        assert_eq!(pin.identity(), paths.identity());
        assert_eq!(pin.file_identity(), expected);
        assert_eq!(bytes(pin.records_file()), b"original prepared records");
        assert!(!paths.staged_root().exists());
        let final_pin = PinnedSpaceGeneration::open_published(&paths, expected).unwrap();
        assert_eq!(final_pin.file_identity(), expected);
        assert_eq!(
            fs::read(final_pin.records_path()).unwrap(),
            b"original prepared records"
        );
        assert!(matches!(
            publish_space_generation(&paths, expected).unwrap(),
            GenerationPublication::AlreadyPublished(_)
        ));
    }

    #[test]
    fn interrupted_rename_is_verified_final_and_neither_location_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let projected = paths(dir.path(), 1, 3);
        let expected = staged(&projected);
        fs::rename(projected.staged_root(), projected.root()).unwrap();
        assert!(matches!(
            publish_space_generation(&projected, expected).unwrap(),
            GenerationPublication::AlreadyPublished(_)
        ));
        let absent = paths(dir.path(), 1, 4);
        assert!(matches!(
            publish_space_generation(&absent, expected),
            Err(GenerationIoError::Missing)
        ));
    }

    #[test]
    fn both_locations_conflict_without_modifying_either_or_a_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let one = paths(dir.path(), 1, 3);
        let sibling = paths(dir.path(), 4, 3);
        let expected = staged(&one);
        staged(&sibling);
        fs::create_dir(one.root()).unwrap();
        fs::write(one.root().join("foreign"), b"destination bytes").unwrap();
        assert!(matches!(
            publish_space_generation(&one, expected),
            Err(GenerationIoError::Conflict)
        ));
        assert_eq!(
            fs::read(one.root().join("foreign")).unwrap(),
            b"destination bytes"
        );
        assert_eq!(
            fs::read(one.staged_records()).unwrap(),
            b"original prepared records"
        );
        assert_eq!(
            fs::read(sibling.staged_records()).unwrap(),
            b"original prepared records"
        );
    }

    #[test]
    fn no_replace_syscall_refuses_even_an_empty_concurrent_destination() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("source")).unwrap();
        fs::create_dir(dir.path().join("destination")).unwrap();
        fs::write(dir.path().join("source/retained"), b"source bytes").unwrap();
        let parent = Directory::open_path(dir.path()).unwrap();
        assert!(matches!(
            rename_no_replace(
                &parent,
                OsStr::new("source"),
                &parent,
                OsStr::new("destination")
            ),
            Err(GenerationIoError::Conflict)
        ));
        assert_eq!(
            fs::read(dir.path().join("source/retained")).unwrap(),
            b"source bytes"
        );
        assert!(dir.path().join("destination").is_dir());
    }

    /// Rewrite `manifest` as the same generation's manifest naming another records file.
    fn replace_with_foreign_manifest(paths: &SpaceGenerationPaths, manifest: &Path) {
        let foreign = SpacePublicationRecord::new(paths.identity(), GenerationFileIdentity::mint())
            .to_bytes()
            .unwrap();
        fs::remove_file(manifest).unwrap();
        fs::write(manifest, foreign).unwrap();
    }

    fn copy_tree(from: &Path, to: &Path) {
        fs::create_dir_all(to).unwrap();
        for entry in fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let target = to.join(entry.file_name());
            if entry.file_type().unwrap().is_dir() {
                copy_tree(&entry.path(), &target);
            } else {
                fs::copy(entry.path(), &target).unwrap();
            }
        }
    }

    #[test]
    fn a_manifest_naming_another_records_file_is_refused_before_publication_and_at_final_open() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path(), 1, 3);
        let expected = staged(&paths);
        replace_with_foreign_manifest(&paths, &paths.staged_publication_record());
        assert!(matches!(
            publish_space_generation(&paths, expected),
            Err(GenerationIoError::Changed)
        ));
        assert!(!paths.root().exists());
        assert_eq!(
            fs::read(paths.staged_records()).unwrap(),
            b"original prepared records"
        );
        fs::rename(paths.staged_root(), paths.root()).unwrap();
        assert!(matches!(
            PinnedSpaceGeneration::open_published(&paths, expected),
            Err(GenerationIoError::Changed)
        ));
    }

    #[test]
    fn descriptor_handoff_stays_on_the_opened_file_after_path_swap() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path(), 1, 3);
        let expected = staged(&paths);
        publish_space_generation(&paths, expected).unwrap();
        let pin = PinnedSpaceGeneration::open_published(&paths, expected).unwrap();
        fs::rename(paths.records(), dir.path().join("retained")).unwrap();
        fs::write(paths.records(), b"foreign replacement").unwrap();
        replace_with_foreign_manifest(&paths, &paths.publication_record());
        assert_eq!(
            fs::read(pin.records_path()).unwrap(),
            b"original prepared records"
        );
        assert_eq!(bytes(pin.records_file()), b"original prepared records");
        assert_eq!(fs::read(paths.records()).unwrap(), b"foreign replacement");
        assert!(matches!(
            PinnedSpaceGeneration::open_published(&paths, expected),
            Err(GenerationIoError::Changed)
        ));
    }

    #[test]
    fn a_file_level_copy_of_a_published_generation_opens_with_its_recorded_identity() {
        let original = tempfile::tempdir().unwrap();
        let source = paths(original.path(), 1, 3);
        let expected = staged(&source);
        publish_space_generation(&source, expected).unwrap();
        let restored = tempfile::tempdir().unwrap();
        copy_tree(original.path(), restored.path());
        let copy = paths(restored.path(), 1, 3);
        let source_inode = fs::metadata(source.records()).unwrap().ino();
        assert_ne!(fs::metadata(copy.records()).unwrap().ino(), source_inode);
        let pin = PinnedSpaceGeneration::open_published(&copy, expected).unwrap();
        assert_eq!(pin.file_identity(), expected);
        assert_eq!(bytes(pin.records_file()), b"original prepared records");
        assert!(matches!(
            PinnedSpaceGeneration::open_published(&copy, GenerationFileIdentity::mint()),
            Err(GenerationIoError::Changed)
        ));
    }

    #[test]
    fn missing_empty_or_linked_records_refuse_without_initializing() {
        for kind in ["missing", "empty", "symlink", "hardlink", "directory"] {
            let dir = tempfile::tempdir().unwrap();
            let paths = paths(dir.path(), 1, 3);
            let expected = staged(&paths);
            match kind {
                "hardlink" => {
                    fs::hard_link(paths.staged_records(), dir.path().join("alias")).unwrap()
                }
                "empty" => fs::write(paths.staged_records(), b"").unwrap(),
                _ => {
                    fs::remove_file(paths.staged_records()).unwrap();
                    if kind == "symlink" {
                        let outside = dir.path().join("outside");
                        fs::write(&outside, b"outside bytes").unwrap();
                        symlink(outside, paths.staged_records()).unwrap();
                    } else if kind == "directory" {
                        fs::create_dir(paths.staged_records()).unwrap();
                    }
                }
            }
            assert!(
                publish_space_generation(&paths, expected).is_err(),
                "{kind}"
            );
            assert!(!paths.root().exists());
            assert!(paths.staged_root().exists());
            if kind == "missing" {
                assert!(!paths.staged_records().exists());
            }
            if kind == "symlink" {
                assert_eq!(
                    fs::read(dir.path().join("outside")).unwrap(),
                    b"outside bytes"
                );
            }
        }
    }

    #[test]
    fn foreign_manifest_and_unsafe_ancestry_refuse_before_publication() {
        let dir = tempfile::tempdir().unwrap();
        let one = paths(dir.path(), 1, 3);
        let expected = staged(&one);
        let foreign = paths(dir.path(), 4, 3);
        let bytes = SpacePublicationRecord::new(foreign.identity(), GenerationFileIdentity::mint())
            .to_bytes()
            .unwrap();
        fs::write(one.staged_publication_record(), &bytes).unwrap();
        assert!(matches!(
            publish_space_generation(&one, expected),
            Err(GenerationIoError::Publication(
                SpaceCatalogError::OwnerMismatch
            ))
        ));
        assert_eq!(fs::read(one.staged_publication_record()).unwrap(), bytes);
        assert!(!one.root().exists());
        let original = one.namespace_root();
        let moved = original.with_extension("retained");
        fs::rename(original, &moved).unwrap();
        symlink(&moved, original).unwrap();
        assert!(matches!(
            publish_space_generation(&one, expected),
            Err(GenerationIoError::UnsafeMember)
        ));
    }

    #[test]
    fn unexpected_members_and_linked_or_oversized_manifest_are_preserved() {
        for kind in ["extra", "linked", "oversized"] {
            let dir = tempfile::tempdir().unwrap();
            let paths = paths(dir.path(), 1, 3);
            let expected = staged(&paths);
            match kind {
                "extra" => fs::write(paths.staged_root().join("foreign"), b"retained").unwrap(),
                "linked" => {
                    fs::hard_link(paths.staged_publication_record(), dir.path().join("alias"))
                        .unwrap()
                }
                _ => fs::write(paths.staged_publication_record(), vec![b' '; 1025]).unwrap(),
            }
            assert!(publish_space_generation(&paths, expected).is_err());
            assert!(!paths.root().exists());
            assert!(paths.staged_publication_record().exists());
        }
    }

    #[test]
    fn a_tip_replacement_in_flight_does_not_unpublish_the_generation() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path(), 1, 3);
        published(&paths);
        fs::write(
            paths
                .root()
                .join(format!("tip.{}.tmp", uuid::Uuid::now_v7())),
            b"tip",
        )
        .unwrap();
        let directory = Directory::open_path(paths.root()).unwrap();
        inspect_members(&paths, &directory, false).unwrap();
        fs::write(paths.root().join("tip.not-an-id.tmp"), b"tip").unwrap();
        assert!(matches!(
            inspect_members(&paths, &directory, false),
            Err(GenerationIoError::Membership)
        ));
    }

    fn published(paths: &SpaceGenerationPaths) {
        let expected = staged(paths);
        publish_space_generation(paths, expected).unwrap();
        fs::create_dir_all(paths.derived().join("memory_text")).unwrap();
        fs::write(
            paths.derived().join("memory_text").join("segment"),
            b"12345",
        )
        .unwrap();
        fs::write(paths.vectors().join("frame"), b"vector").unwrap();
    }

    fn tree(root: &Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut entries = Vec::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(path) = pending.pop() {
            for entry in fs::read_dir(&path).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path.clone());
                    entries.push((path, Vec::new()));
                } else {
                    let bytes = fs::read(&path).unwrap();
                    entries.push((path, bytes));
                }
            }
        }
        entries.sort();
        entries
    }

    #[test]
    fn remove_retired_generation_removes_both_roots_and_empty_parents_and_repeats_as_a_no_op() {
        let dir = tempfile::tempdir().unwrap();
        let retired = paths(dir.path(), 1, 3);
        let absent = paths(&dir.path().join("absent"), 7, 3);
        published(&retired);
        fs::create_dir_all(retired.staged_vectors()).unwrap();
        fs::write(retired.staged_records(), b"stage").unwrap();
        let publication = fs::metadata(retired.publication_record()).unwrap().len();
        let records = b"original prepared records".len() as u64;
        let removed = remove_retired_generation(&retired).unwrap();
        assert_eq!(removed.files(), 5);
        assert_eq!(removed.bytes(), publication + records + 5 + 6 + 5);
        let space = retired.root().parent().unwrap().parent().unwrap();
        assert!(!space.exists());
        assert!(space.parent().unwrap().is_dir());
        assert_eq!(
            remove_retired_generation(&retired).unwrap(),
            RemovedGeneration::default()
        );
        assert_eq!(
            remove_retired_generation(&absent).unwrap(),
            RemovedGeneration::default()
        );
    }

    #[test]
    fn remove_retired_generation_keeps_a_sibling_generation_namespace_and_unrelated_file() {
        let dir = tempfile::tempdir().unwrap();
        let retired = paths(dir.path(), 1, 3);
        let sibling = paths(dir.path(), 1, 4);
        let other_namespace = paths(dir.path(), 4, 3);
        for generation in [&retired, &sibling, &other_namespace] {
            published(generation);
        }
        let space = retired.root().parent().unwrap().parent().unwrap();
        fs::write(space.join("unrelated"), b"unrelated contents").unwrap();
        let sibling_before = tree(sibling.root());
        let namespace_before = tree(other_namespace.namespace_root());
        let removed = remove_retired_generation(&retired).unwrap();
        assert_eq!(removed.files(), 4);
        assert!(!retired.root().exists());
        assert!(retired.staged_root().parent().unwrap().is_dir());
        assert_eq!(tree(sibling.root()), sibling_before);
        assert_eq!(tree(other_namespace.namespace_root()), namespace_before);
        assert_eq!(
            fs::read(space.join("unrelated")).unwrap(),
            b"unrelated contents"
        );
        remove_retired_generation(&sibling).unwrap();
        assert!(!sibling.root().parent().unwrap().exists());
        assert_eq!(
            fs::read(space.join("unrelated")).unwrap(),
            b"unrelated contents"
        );
    }

    #[test]
    fn retirement_replay_preserves_the_published_successor() {
        let dir = tempfile::tempdir().unwrap();
        let retired = paths(dir.path(), 1, 3);
        let successor = paths(dir.path(), 1, 4);
        published(&retired);
        remove_retired_generation(&retired).unwrap();
        let expected = staged(&successor);
        publish_space_generation(&successor, expected).unwrap();

        remove_retired_generation(&retired).unwrap();

        let pin = PinnedSpaceGeneration::open_published(&successor, expected).unwrap();
        assert_eq!(pin.identity(), successor.identity());
        assert!(successor.staged_root().parent().unwrap().is_dir());
    }

    #[test]
    fn retirement_of_the_last_generation_removes_the_space_directory() {
        let dir = tempfile::tempdir().unwrap();
        let retired = paths(dir.path(), 1, 3);
        published(&retired);
        let space = retired.root().parent().unwrap().parent().unwrap();

        remove_retired_generation(&retired).unwrap();

        assert!(!space.exists());
    }

    #[test]
    fn retirement_preserves_the_staged_successor_until_publication() {
        let dir = tempfile::tempdir().unwrap();
        let retired = paths(dir.path(), 1, 3);
        let successor = paths(dir.path(), 1, 4);
        published(&retired);
        let expected = staged(&successor);

        remove_retired_generation(&retired).unwrap();

        let GenerationPublication::Published(pin) =
            publish_space_generation(&successor, expected).unwrap()
        else {
            panic!("the staged successor must publish");
        };
        assert_eq!(pin.file_identity(), expected);
    }

    #[test]
    fn remove_retired_generation_completes_an_interrupted_removal() {
        let dir = tempfile::tempdir().unwrap();
        let partial = paths(dir.path(), 1, 3);
        let emptied = paths(dir.path(), 2, 3);
        published(&partial);
        fs::remove_file(partial.records()).unwrap();
        fs::remove_dir_all(partial.derived()).unwrap();
        let publication = fs::metadata(partial.publication_record()).unwrap().len();
        let removed = remove_retired_generation(&partial).unwrap();
        assert_eq!(removed.files(), 2);
        assert_eq!(removed.bytes(), publication + 6);
        assert!(!partial.root().parent().unwrap().parent().unwrap().exists());

        published(&emptied);
        fs::remove_dir_all(emptied.root()).unwrap();
        assert!(emptied.root().parent().unwrap().is_dir());
        assert_eq!(
            remove_retired_generation(&emptied).unwrap(),
            RemovedGeneration::default()
        );
        assert!(!emptied.root().parent().unwrap().parent().unwrap().exists());
    }

    #[test]
    fn remove_retired_generation_refuses_symlinks_and_never_follows_one() {
        for kind in ["final", "staged", "generations"] {
            let dir = tempfile::tempdir().unwrap();
            let paths = paths(dir.path(), 1, 3);
            published(&paths);
            fs::create_dir_all(paths.staged_root()).unwrap();
            fs::write(paths.staged_records(), b"stage").unwrap();
            let outside = dir.path().join("outside");
            fs::create_dir(&outside).unwrap();
            fs::write(outside.join("kept"), b"outside bytes").unwrap();
            let link = match kind {
                "final" => paths.root().to_path_buf(),
                "staged" => paths.staged_root().to_path_buf(),
                _ => paths.root().parent().unwrap().to_path_buf(),
            };
            let moved = dir.path().join("moved");
            fs::rename(&link, &moved).unwrap();
            symlink(&outside, &link).unwrap();
            let before = tree(dir.path());
            let error = remove_retired_generation(&paths).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{kind}");
            assert_eq!(tree(dir.path()), before, "{kind}");
        }

        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path(), 1, 3);
        published(&paths);
        let outside = dir.path().join("outside");
        fs::write(&outside, b"outside bytes").unwrap();
        symlink(&outside, paths.vectors().join("linked")).unwrap();
        assert_eq!(remove_retired_generation(&paths).unwrap().files(), 5);
        assert_eq!(fs::read(&outside).unwrap(), b"outside bytes");
    }
}
