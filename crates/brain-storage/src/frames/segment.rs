//! Durable sealed frames in arrival order, and atomic publication of a space's tip.
//!
//! The caller serializes writers to each segment and keeps its pathname stable
//! while it is open. Readers use independent file handles and never move the
//! writer's cursor. Sealing and sealing-key ownership belong to the caller.
//!
//! A read-only handle answers from the whole frames on disk: a trailing frame
//! still being appended ends what it accounts for, scans and resolves, and
//! never refuses the frames before it. A committed pointer always names a
//! whole frame, because a frame is synced before the record naming it
//! commits. A handle opened to append refuses an incomplete tail.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::ControlFlow;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::SpaceId;

use super::format::{FormatError, SegmentHeader, SEGMENT_HEADER_BYTES};
use super::framing::{self, FrameHeader, FramePosition, TailPolicy, FRAME_HEADER_BYTES};
use super::{sealed_frame_length, FrameError, Tip, FRAME_NONCE_BYTES, TIP_BYTES};
use crate::layout::SpacePaths;

/// The first frame of every segment, before any frame is counted.
const FIRST_FRAME: FramePosition = FramePosition {
    index: 0,
    offset: SEGMENT_HEADER_BYTES,
};

/// One appended frame and its position within the segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentFrame {
    pub frame_index: u64,
    pub offset: u64,
    pub nonce: [u8; FRAME_NONCE_BYTES],
    pub sealed: Vec<u8>,
}

/// A refused segment operation or tip publication.
#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("segment {} already exists", path.display())]
    AlreadyExists { path: PathBuf },
    #[error(transparent)]
    Frame(#[from] FrameError),
    #[error(transparent)]
    Format(#[from] FormatError),
    #[error("segment header is torn: found {found} bytes; a whole header requires {needed}")]
    TornHeader { found: u64, needed: usize },
    #[error("offset {offset} precedes the first frame at byte {first_frame}")]
    OffsetBeforeFrames { offset: u64, first_frame: usize },
    #[error("offset {offset} is not the start of a frame")]
    NotFrameBoundary { offset: u64 },
    #[error(
        "frame at {offset} has no indexed frame number: the segment's offset index was discarded"
    )]
    OffsetIndexDiscarded { offset: u64 },
    #[error("segment header names sequence {found}; expected {expected}")]
    ForeignSequence { expected: u64, found: u64 },
    #[error("segment creation time precedes the Unix epoch: {0}")]
    CreationBeforeEpoch(#[from] std::time::SystemTimeError),
    #[error("segment creation time {nanos} nanoseconds exceeds the header's u64 timestamp")]
    CreationTimeOverflow { nanos: u128 },
    #[error("segment has {bytes} bytes; its offsets cannot be addressed on this platform")]
    SegmentTooLarge { bytes: u64 },
    #[error("frame at {offset} with {sealed} sealed bytes exceeds the segment byte counter")]
    ByteCountOverflow { offset: u64, sealed: usize },
    #[error("segment already contains {frames} frames; another cannot be counted")]
    FrameCountOverflow { frames: u64 },
    #[error("tip has {found} bytes; a whole tip requires exactly {needed}")]
    InvalidTipLength { found: u64, needed: usize },
    #[error("segment {} requires recovery after an unsuccessful append", path.display())]
    RecoveryRequired { path: PathBuf },
    #[error("segment {} has {found} bytes; its writer recorded {recorded}", path.display())]
    SegmentLengthChanged {
        path: PathBuf,
        found: u64,
        recorded: u64,
    },
    #[error("segment {} was opened for reading only", path.display())]
    ReadOnly { path: PathBuf },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppendState {
    Ready,
    RecoveryRequired,
    ReadOnly,
}

/// One append-only `.vec` file in one space.
///
/// Appends require exclusive writer ownership, including across other handles
/// and processes. Every successful append syncs its bytes before returning its
/// offset. A failed write or sync refuses further appends until the caller
/// performs recovery and reopens the file. Opening to append refuses an
/// incomplete tail; a read-only open accounts for the whole frames before it.
/// Neither truncates nor discards authoritative bytes.
#[derive(Debug)]
pub struct VectorSegment {
    file: File,
    path: PathBuf,
    header: SegmentHeader,
    bytes_written: u64,
    frames: u64,
    append_state: AppendState,
}

/// One scan's bounded frame-offset index. No descriptors, plaintext or keys
/// survive a read; the next read opens and checks the current pathname.
///
/// The byte budget bounds the offset Vec's capacity. An index that exceeds
/// that budget is discarded; reads retain exact prefix traversal instead.
pub struct SegmentReadContext {
    index_budget_bytes: usize,
    cached: Option<CachedSegmentIndex>,
    #[cfg(test)]
    full_header_visits: usize,
    #[cfg(test)]
    prefix_header_visits: usize,
    #[cfg(test)]
    indexed_lookups: usize,
    /// Runs after a read's sealed bytes are read and before the file is
    /// checked again, to change the file at that point.
    #[cfg(test)]
    before_recheck: Option<Box<dyn FnMut()>>,
}

struct CachedSegmentIndex {
    path: PathBuf,
    header: SegmentHeader,
    change: FileChange,
    offsets: Option<Vec<u64>>,
    /// Where the whole frames end.
    whole_end: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileChange {
    device: u64,
    inode: u64,
    length: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl FileChange {
    fn from_metadata(metadata: &fs::Metadata) -> Option<Self> {
        // Coarse or unavailable change timestamps cannot establish reuse.
        if metadata.ino() == 0 || metadata.mtime_nsec() == 0 || metadata.ctime_nsec() == 0 {
            return None;
        }
        Some(Self {
            device: metadata.dev(),
            inode: metadata.ino(),
            length: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        })
    }
}

impl SegmentReadContext {
    #[must_use]
    pub const fn new(index_budget_bytes: usize) -> Self {
        Self {
            index_budget_bytes,
            cached: None,
            #[cfg(test)]
            full_header_visits: 0,
            #[cfg(test)]
            prefix_header_visits: 0,
            #[cfg(test)]
            indexed_lookups: 0,
            #[cfg(test)]
            before_recheck: None,
        }
    }

    /// Read one frame at a validated boundary under the supplied space and sequence.
    /// Complete framing is revalidated whenever the current file's identity,
    /// length, header or modification/change timestamps differ.
    ///
    /// The whole frames on disk are readable while a later frame is still
    /// being appended: a pointer at or past that frame is a framing refusal,
    /// and growth during the read leaves the frame read intact. A file that
    /// shrinks, or changes without growing, during the read refuses it and
    /// leaves no reusable index.
    pub fn read_frame(
        &mut self,
        paths: &SpacePaths,
        space: SpaceId,
        sequence: u64,
        frame_offset: u64,
    ) -> Result<SegmentFrame, SegmentError> {
        let cached = self.cached.take();
        let path = paths.vector_segment(sequence);
        let mut file = File::open(&path)?;
        let before = file.metadata()?;
        let change = FileChange::from_metadata(&before);
        let length = addressable_length(before.len())?;
        let header = read_segment_header(&mut file, space, sequence, before.len())?;
        let reusable = cached.filter(|cached| {
            cached.path == path && cached.header == header && Some(cached.change) == change
        });
        let (offsets, whole_end) = if let Some(cached) = reusable {
            (cached.offsets, cached.whole_end)
        } else {
            let max_offsets = self.index_budget_bytes / std::mem::size_of::<u64>();
            let possible_frames = length.saturating_sub(SEGMENT_HEADER_BYTES) / FRAME_HEADER_BYTES;
            let capacity = max_offsets.min(possible_frames);
            let mut offsets = (capacity != 0).then(|| Vec::with_capacity(capacity));
            let whole_end = framing::walk(
                &file,
                FIRST_FRAME,
                length,
                TailPolicy::StopAtIncomplete,
                |at, _| {
                    #[cfg(test)]
                    {
                        self.full_header_visits += 1;
                    }
                    if let Some(index) = &mut offsets {
                        if index.len() == capacity || index.capacity() > max_offsets {
                            offsets = None;
                        } else {
                            index.push(at.offset as u64);
                        }
                    }
                    Ok(ControlFlow::Continue(()))
                },
            )?
            .offset;
            (offsets, whole_end)
        };
        if whole_end < length && frame_offset >= whole_end as u64 {
            framing::read_header(&file, whole_end, length)?;
        }
        if frame_offset < SEGMENT_HEADER_BYTES as u64 {
            return Err(SegmentError::OffsetBeforeFrames {
                offset: frame_offset,
                first_frame: SEGMENT_HEADER_BYTES,
            });
        }
        let frame_index = if let Some(index) = &offsets {
            #[cfg(test)]
            {
                self.indexed_lookups += 1;
            }
            index
                .binary_search(&frame_offset)
                .map(|index| index as u64)
                .map_err(|_| SegmentError::NotFrameBoundary {
                    offset: frame_offset,
                })?
        } else {
            let mut found = None;
            framing::walk(
                &file,
                FIRST_FRAME,
                whole_end,
                TailPolicy::Refuse,
                |at, _| {
                    if at.offset as u64 > frame_offset {
                        return Ok(ControlFlow::Break(()));
                    }
                    #[cfg(test)]
                    {
                        self.prefix_header_visits += 1;
                    }
                    if at.offset as u64 == frame_offset {
                        found = Some(at.index);
                        return Ok(ControlFlow::Break(()));
                    }
                    Ok(ControlFlow::Continue(()))
                },
            )?;
            found.ok_or(SegmentError::NotFrameBoundary {
                offset: frame_offset,
            })?
        };
        let frame = framing::read_header(&file, addressable_length(frame_offset)?, length)?;
        let sealed = read_sealed(&file, &frame)?;
        #[cfg(test)]
        if let Some(hook) = &mut self.before_recheck {
            hook();
        }
        let after = file.metadata()?;
        let shrank = after.len() < before.len();
        let rewritten = after.len() == before.len() && change != FileChange::from_metadata(&after);
        if shrank || rewritten {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "vector segment shrank or was rewritten during frame read",
            )
            .into());
        }
        if let Some(change) = change {
            self.cached = Some(CachedSegmentIndex {
                path,
                header,
                change,
                offsets,
                whole_end,
            });
        }
        Ok(SegmentFrame {
            frame_index,
            offset: frame_offset,
            nonce: frame.nonce,
            sealed,
        })
    }
}

/// An unpublished replacement whose header and frames are synced together.
pub struct ReclaimSegment(VectorSegment);

impl ReclaimSegment {
    pub fn create(paths: &SpacePaths, space: SpaceId, sequence: u64) -> Result<Self, SegmentError> {
        VectorSegment::create_exclusive_with_sync(paths, space, sequence, |_| Ok(())).map(Self)
    }

    /// The offset becomes durable only after the batch sync succeeds.
    pub fn append_sealed(
        &mut self,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<u64, SegmentError> {
        self.0.append_with_sync(nonce, sealed, |_| Ok(()))
    }

    /// Durably seal the replacement before publishing its tip.
    pub fn finish(self, sync: impl FnOnce(&File) -> io::Result<()>) -> Result<(), SegmentError> {
        if self.0.append_state == AppendState::RecoveryRequired {
            return Err(SegmentError::RecoveryRequired { path: self.0.path });
        }
        sync(&self.0.file)?;
        Ok(())
    }
}

impl VectorSegment {
    /// Create a new, empty segment, refusing an existing sequence without changes.
    ///
    /// The header and directory entry are synced before success is returned.
    /// A failed creation may leave a file that subsequent attempts must refuse.
    pub fn create_exclusive(
        paths: &SpacePaths,
        space: SpaceId,
        sequence: u64,
    ) -> Result<Self, SegmentError> {
        Self::create_exclusive_with_sync(paths, space, sequence, File::sync_all)
    }

    fn create_exclusive_with_sync(
        paths: &SpacePaths,
        space: SpaceId,
        sequence: u64,
        sync: impl FnOnce(&File) -> io::Result<()>,
    ) -> Result<Self, SegmentError> {
        ensure_durable_directory(&paths.vectors())?;
        let path = paths.vector_segment(sequence);
        let mut file = match OpenOptions::new()
            .create_new(true)
            .append(true)
            .read(true)
            .open(&path)
        {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                return Err(SegmentError::AlreadyExists { path });
            }
            Err(error) => return Err(error.into()),
        };
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let created_at =
            u64::try_from(nanos).map_err(|_| SegmentError::CreationTimeOverflow { nanos })?;
        let header = SegmentHeader::new(*space.0.as_bytes(), sequence, created_at);
        file.write_all(&header.to_bytes())?;
        sync(&file)?;
        File::open(paths.vectors())?.sync_all()?;
        Ok(Self {
            file,
            path,
            header,
            bytes_written: SEGMENT_HEADER_BYTES as u64,
            frames: 0,
            append_state: AppendState::Ready,
        })
    }

    /// Remove a segment and sync its directory, without changing the space's tip.
    ///
    /// The caller retires only segments that no committed pointer names, after
    /// committing any replacement pointers, and serializes retirement with users
    /// of this pathname. An absent segment returns false after syncing its
    /// directory when present. A directory sync error can leave the segment
    /// absent. Calling this method again with the same sequence retries the sync.
    pub fn retire(
        paths: &SpacePaths,
        _space: SpaceId,
        sequence: u64,
    ) -> Result<bool, SegmentError> {
        let removed = match fs::remove_file(paths.vector_segment(sequence)) {
            Ok(()) => true,
            Err(error) if error.kind() == io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        };
        match File::open(paths.vectors()) {
            Ok(directory) => directory.sync_all()?,
            Err(error) if !removed && error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        Ok(removed)
    }

    /// Open or create `sequence` under this space's vector directory.
    ///
    /// New and zero-length files receive a synced header before any frame.
    /// Existing headers must name this space, sequence, and build's vector layout;
    /// corrupt or incomplete headers are refused without changing their bytes.
    /// Existing frames are counted in arrival order. The file and its directory
    /// entry are synced before the segment is returned.
    pub fn open(paths: &SpacePaths, space: SpaceId, sequence: u64) -> Result<Self, SegmentError> {
        ensure_durable_directory(&paths.vectors())?;
        let path = paths.vector_segment(sequence);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&path)?;
        let mut bytes_written = file.metadata()?.len();
        let header = if bytes_written == 0 {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let created_at =
                u64::try_from(nanos).map_err(|_| SegmentError::CreationTimeOverflow { nanos })?;
            let header = SegmentHeader::new(*space.0.as_bytes(), sequence, created_at);
            file.write_all(&header.to_bytes())?;
            file.sync_all()?;
            bytes_written = SEGMENT_HEADER_BYTES as u64;
            header
        } else {
            if bytes_written < SEGMENT_HEADER_BYTES as u64 {
                return Err(SegmentError::TornHeader {
                    found: bytes_written,
                    needed: SEGMENT_HEADER_BYTES,
                });
            }
            let mut raw = [0; SEGMENT_HEADER_BYTES];
            file.read_exact(&mut raw)?;
            let header = SegmentHeader::from_bytes(&raw)?;
            header.accept(*space.0.as_bytes())?;
            if header.sequence != sequence {
                return Err(SegmentError::ForeignSequence {
                    expected: sequence,
                    found: header.sequence,
                });
            }
            header
        };
        let frames = framing::walk(
            &file,
            FIRST_FRAME,
            addressable_length(bytes_written)?,
            TailPolicy::Refuse,
            |_, _| Ok(ControlFlow::Continue(())),
        )?
        .index;
        file.sync_all()?;
        File::open(paths.vectors())?.sync_all()?;
        Ok(Self {
            file,
            path,
            header,
            bytes_written,
            frames,
            append_state: AppendState::Ready,
        })
    }

    /// Open an existing segment without creating, writing, or syncing any bytes.
    ///
    /// Missing files are I/O errors. Empty files, incomplete segment headers,
    /// and headers naming another space, sequence, or vector layout are refused.
    /// The handle accounts for the whole frames on disk; a trailing frame still
    /// being appended is left out of [`Self::frame_count`] and [`Self::bytes`].
    /// The returned handle refuses appends.
    pub fn open_read_only(
        paths: &SpacePaths,
        space: SpaceId,
        sequence: u64,
    ) -> Result<Self, SegmentError> {
        let path = paths.vector_segment(sequence);
        let mut file = File::open(&path)?;
        let bytes_written = file.metadata()?.len();
        let header = read_segment_header(&mut file, space, sequence, bytes_written)?;
        let whole = framing::walk(
            &file,
            FIRST_FRAME,
            addressable_length(bytes_written)?,
            TailPolicy::StopAtIncomplete,
            |_, _| Ok(ControlFlow::Continue(())),
        )?;
        Ok(Self {
            file,
            path,
            header,
            bytes_written: whole.offset as u64,
            frames: whole.index,
            append_state: AppendState::ReadOnly,
        })
    }

    /// Append one sealed frame in arrival order and return its byte offset.
    ///
    /// `fsync` completes before success is returned: the returned offset names
    /// bytes that survive a crash. The caller may publish a tip counting this
    /// frame only after this operation succeeds. No tip is advanced here.
    pub fn append_sealed(
        &mut self,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<u64, SegmentError> {
        self.append_with_sync(nonce, sealed, File::sync_all)
    }

    fn append_with_sync(
        &mut self,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
        sync: impl FnOnce(&File) -> io::Result<()>,
    ) -> Result<u64, SegmentError> {
        if self.append_state == AppendState::ReadOnly {
            return Err(SegmentError::ReadOnly {
                path: self.path.clone(),
            });
        }
        if self.append_state == AppendState::RecoveryRequired {
            return Err(SegmentError::RecoveryRequired {
                path: self.path.clone(),
            });
        }
        let sealed_length = sealed_frame_length(sealed.len())?;
        let offset = self.bytes_written;
        let bytes_written = offset
            .checked_add(FRAME_HEADER_BYTES as u64)
            .and_then(|bytes| bytes.checked_add(u64::from(sealed_length)))
            .ok_or(SegmentError::ByteCountOverflow {
                offset,
                sealed: sealed.len(),
            })?;
        addressable_length(bytes_written)?;
        let frames = self
            .frames
            .checked_add(1)
            .ok_or(SegmentError::FrameCountOverflow {
                frames: self.frames,
            })?;
        let found = self.file.metadata()?.len();
        if found != offset {
            self.append_state = AppendState::RecoveryRequired;
            return Err(SegmentError::SegmentLengthChanged {
                path: self.path.clone(),
                found,
                recorded: offset,
            });
        }

        self.append_state = AppendState::RecoveryRequired;
        self.file.write_all(nonce)?;
        self.file.write_all(&sealed_length.to_le_bytes())?;
        self.file.write_all(sealed)?;
        sync(&self.file)?;
        self.bytes_written = bytes_written;
        self.frames = frames;
        self.append_state = AppendState::Ready;
        Ok(offset)
    }

    /// Read the nonce and sealed bytes at an offset returned by an append.
    ///
    /// Offsets inside the segment header are refused. An incomplete frame
    /// header or payload is a framing refusal, including an offset at or beyond
    /// the end of the file. Interior offsets are not frame identifiers; callers
    /// must retain offsets returned by the writer.
    pub fn read_at(&self, offset: u64) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), SegmentError> {
        if offset < SEGMENT_HEADER_BYTES as u64 {
            return Err(SegmentError::OffsetBeforeFrames {
                offset,
                first_frame: SEGMENT_HEADER_BYTES,
            });
        }
        let file = File::open(&self.path)?;
        let length = addressable_length(file.metadata()?.len())?;
        let header = framing::read_header(&file, addressable_length(offset)?, length)?;
        Ok((header.nonce, read_sealed(&file, &header)?))
    }

    /// Resolve an append's byte offset to its zero-based frame index.
    ///
    /// Only frame starts are accepted. Interior offsets and offsets at or beyond
    /// the end of the segment are refused. The scan reads framing headers only.
    /// A read-only handle resolves only whole frames: an offset in a trailing
    /// frame still being appended is not a frame boundary. A handle opened to
    /// append refuses an incomplete tail it reaches.
    pub fn frame_index_at(&self, frame_offset: u64) -> Result<u64, SegmentError> {
        if frame_offset < SEGMENT_HEADER_BYTES as u64 {
            return Err(SegmentError::OffsetBeforeFrames {
                offset: frame_offset,
                first_frame: SEGMENT_HEADER_BYTES,
            });
        }
        let file = File::open(&self.path)?;
        let length = addressable_length(file.metadata()?.len())?;
        let mut found = None;
        framing::walk(&file, FIRST_FRAME, length, self.tail_policy(), |at, _| {
            if at.offset as u64 == frame_offset {
                found = Some(at.index);
            }
            Ok(if at.offset as u64 >= frame_offset {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })?;
        found.ok_or(SegmentError::NotFrameBoundary {
            offset: frame_offset,
        })
    }

    /// Read every frame in append order with its zero-based index and byte offset.
    ///
    /// A read-only handle answers from the whole frames on disk; a trailing
    /// frame still being appended is left out. A handle opened to append
    /// refuses a crash-truncated trailing header or payload with
    /// [`FrameError::FramingTruncated`]: no partial tail is silently dropped,
    /// and the caller decides recovery. Each scan uses an independent file
    /// handle.
    pub fn read_all(&self) -> Result<Vec<SegmentFrame>, SegmentError> {
        let file = File::open(&self.path)?;
        let length = addressable_length(file.metadata()?.len())?;
        let mut frames = Vec::new();
        framing::walk(
            &file,
            FIRST_FRAME,
            length,
            self.tail_policy(),
            |at, header| {
                frames.push(SegmentFrame {
                    frame_index: at.index,
                    offset: at.offset as u64,
                    nonce: header.nonce,
                    sealed: read_sealed(&file, header)?,
                });
                Ok(ControlFlow::Continue(()))
            },
        )?;
        Ok(frames)
    }

    /// What a frame that is not whole at the end of the file means to this
    /// handle: an append handle owns the file and refuses it; a read-only
    /// handle reads alongside the writer and stops before it.
    fn tail_policy(&self) -> TailPolicy {
        match self.append_state {
            AppendState::ReadOnly => TailPolicy::StopAtIncomplete,
            AppendState::Ready | AppendState::RecoveryRequired => TailPolicy::Refuse,
        }
    }

    /// The accepted header identifying this segment's space and vector layout.
    #[must_use]
    pub fn header(&self) -> SegmentHeader {
        self.header
    }

    /// Header and frame bytes accounted for at open or by synced appends.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes_written
    }

    /// Complete frames accounted for at open or by successful, synced appends.
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.frames
    }
}

fn read_segment_header(
    file: &mut File,
    space: SpaceId,
    sequence: u64,
    bytes_written: u64,
) -> Result<SegmentHeader, SegmentError> {
    if bytes_written < SEGMENT_HEADER_BYTES as u64 {
        return Err(SegmentError::TornHeader {
            found: bytes_written,
            needed: SEGMENT_HEADER_BYTES,
        });
    }
    let mut raw = [0; SEGMENT_HEADER_BYTES];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut raw)?;
    let header = SegmentHeader::from_bytes(&raw)?;
    header.accept(*space.0.as_bytes())?;
    if header.sequence != sequence {
        return Err(SegmentError::ForeignSequence {
            expected: sequence,
            found: header.sequence,
        });
    }
    Ok(header)
}

fn addressable_length(bytes: u64) -> Result<usize, SegmentError> {
    usize::try_from(bytes).map_err(|_| SegmentError::SegmentTooLarge { bytes })
}

/// The sealed bytes of a whole frame, read at its position.
fn read_sealed(file: &File, header: &FrameHeader) -> Result<Vec<u8>, SegmentError> {
    let mut sealed = vec![0; header.sealed_length];
    file.read_exact_at(&mut sealed, header.sealed_start() as u64)?;
    Ok(sealed)
}

/// Read a whole space tip without opening any vector segment.
///
/// A space with no tip file returns [`Tip::empty()`], including a space whose
/// directory has never been created. Any present file must be exactly
/// [`TIP_BYTES`] bytes; damaged tips are refused rather than treated as empty.
pub fn read_tip(paths: &SpacePaths) -> Result<Tip, SegmentError> {
    let mut file = match File::open(paths.tip()) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Tip::empty()),
        Err(error) => return Err(error.into()),
    };
    let found = file.metadata()?.len();
    if found != TIP_BYTES as u64 {
        return Err(SegmentError::InvalidTipLength {
            found,
            needed: TIP_BYTES,
        });
    }
    let mut bytes = [0; TIP_BYTES];
    file.read_exact(&mut bytes)?;
    Ok(Tip::from_bytes(bytes))
}

/// Atomically publish a whole space tip and sync its directory entry.
///
/// A unique sibling temporary file is written and synced, renamed over `tip`,
/// then the directory is synced. A reader observes either the whole previous
/// tip or the whole new tip, never a partial write. Success makes the new tip
/// durable. An error after rename can leave the whole new tip visible.
///
/// The caller serializes tip writers and supplies only counts of frames whose
/// appends have already succeeded; publication does not inspect sealed bodies.
pub fn write_tip(paths: &SpacePaths, tip: Tip) -> Result<(), SegmentError> {
    write_tip_with_sync(paths, tip, File::sync_all)
}

fn write_tip_with_sync(
    paths: &SpacePaths,
    tip: Tip,
    mut sync: impl FnMut(&File) -> io::Result<()>,
) -> Result<(), SegmentError> {
    ensure_durable_directory(paths.root())?;
    let temporary = paths
        .root()
        .join(format!("tip.{}.tmp", uuid::Uuid::now_v7()));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let staged = file.write_all(&tip.to_bytes()).and_then(|()| sync(&file));
    if let Err(error) = staged {
        drop(file);
        fs::remove_file(&temporary)?;
        return Err(error.into());
    }
    drop(file);
    if let Err(error) = fs::rename(&temporary, paths.tip()) {
        fs::remove_file(&temporary)?;
        return Err(error.into());
    }
    sync(&File::open(paths.root())?)?;
    Ok(())
}

/// Newly created directories and their parent entries are durable on return.
fn ensure_durable_directory(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => return Ok(()),
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} is not a directory", path.display()),
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    ensure_durable_directory(parent)?;
    match fs::create_dir(path) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            if !fs::metadata(path)?.is_dir() {
                return Err(error);
            }
        }
        Err(error) => return Err(error),
    }
    File::open(path)?.sync_all()?;
    File::open(parent)?.sync_all()
}

// Miri cannot fsync a directory, which every segment open does.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    use super::super::format::VECTOR_SEGMENT_MAGIC;
    use super::super::FRAME_MAX_SEALED_BYTES;

    const SPACE: SpaceId = SpaceId(uuid::Uuid::from_bytes([0xA5; 16]));

    fn space(root: &Path) -> SpacePaths {
        SpacePaths::at(root, SPACE)
    }

    fn indexed_fixture(bodies: &[&[u8]]) -> (tempfile::TempDir, SpacePaths, Vec<u64>) {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut writer = VectorSegment::open(&paths, SPACE, 7).unwrap();
        let offsets = bodies
            .iter()
            .enumerate()
            .map(|(index, body)| {
                writer
                    .append_sealed(&[index as u8; FRAME_NONCE_BYTES], body)
                    .unwrap()
            })
            .collect();
        drop(writer);
        (directory, paths, offsets)
    }

    fn indexed_change_time(file: &File) {
        let modified = file.metadata().unwrap().modified().unwrap();
        file.set_times(
            fs::FileTimes::new().set_modified(modified + std::time::Duration::from_secs(1)),
        )
        .unwrap();
    }

    #[test]
    fn indexed_reader_reuses_headers_with_bounded_capacity_and_no_retained_descriptor() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"one", b"second", b"third"]);
        let budget = 3 * std::mem::size_of::<u64>();
        let mut context = SegmentReadContext::new(budget);
        for index in [2, 0, 1, 2] {
            let frame = context
                .read_frame(&paths, SPACE, 7, offsets[index])
                .unwrap();
            assert_eq!(frame.frame_index, index as u64);
        }
        assert_eq!(context.full_header_visits, 3);
        assert_eq!(context.prefix_header_visits, 0);
        assert_eq!(context.indexed_lookups, 4);
        let cached = context.cached.as_ref().unwrap();
        let index = cached.offsets.as_ref().unwrap();
        assert_eq!(index, &offsets);
        assert!(index.capacity() * std::mem::size_of::<u64>() <= budget);
        let retained = fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(Result::ok)
            .filter_map(|entry| fs::read_link(entry.path()).ok())
            .filter(|path| path == &paths.vector_segment(7))
            .count();
        assert_eq!(
            retained, 0,
            "scan context must not pin a segment descriptor"
        );
    }

    #[test]
    fn indexed_reader_budget_overflow_preserves_exact_reads() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"one", b"two", b"three"]);
        let point = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
        for budget in [0, 7, 8, 16] {
            let mut context = SegmentReadContext::new(budget);
            for &offset in offsets.iter().rev() {
                let frame = context.read_frame(&paths, SPACE, 7, offset).unwrap();
                assert_eq!(frame.frame_index, point.frame_index_at(offset).unwrap());
                assert_eq!((frame.nonce, frame.sealed), point.read_at(offset).unwrap());
            }
            assert!(context.cached.as_ref().unwrap().offsets.is_none());
            assert_eq!(context.full_header_visits, 3);
            assert_eq!(context.prefix_header_visits, 6);
        }
    }

    #[test]
    fn indexed_reader_coarse_timestamps_refuse_cross_read_reuse() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"first", b"second"]);
        let file = OpenOptions::new()
            .write(true)
            .open(paths.vector_segment(7))
            .unwrap();
        file.set_times(
            fs::FileTimes::new().set_modified(UNIX_EPOCH + std::time::Duration::from_secs(10)),
        )
        .unwrap();
        drop(file);
        let mut context = SegmentReadContext::new(64);
        for _ in 0..2 {
            assert_eq!(
                context
                    .read_frame(&paths, SPACE, 7, offsets[1])
                    .unwrap()
                    .sealed,
                b"second"
            );
            assert!(context.cached.is_none());
        }
        assert_eq!(context.full_header_visits, 4);
    }

    #[test]
    fn indexed_reader_refuses_interior_offsets_and_foreign_headers() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"first", b"second"]);
        let mut context = SegmentReadContext::new(64);
        context.read_frame(&paths, SPACE, 7, offsets[0]).unwrap();
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, 0),
            Err(SegmentError::OffsetBeforeFrames { .. })
        ));
        let length = fs::metadata(paths.vector_segment(7)).unwrap().len();
        for offset in [
            offsets[0] + 1,
            offsets[0] + FRAME_HEADER_BYTES as u64,
            length,
            length + 1,
        ] {
            assert!(matches!(
                context.read_frame(&paths, SPACE, 7, offset),
                Err(SegmentError::NotFrameBoundary { .. })
            ));
        }
        let other = SpaceId(uuid::Uuid::from_bytes([9; 16]));
        assert!(matches!(
            context.read_frame(&paths, other, 7, offsets[0]),
            Err(SegmentError::Format(_))
        ));
        let mut header = VectorSegment::open_read_only(&paths, SPACE, 7)
            .unwrap()
            .header;
        header.sequence = 8;
        overwrite_header(&paths, 7, header);
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, offsets[0]),
            Err(SegmentError::ForeignSequence {
                expected: 7,
                found: 8
            })
        ));
        assert!(context.cached.is_none());
    }

    #[test]
    fn indexed_reader_missing_path_never_uses_a_previous_descriptor() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"first"]);
        let mut context = SegmentReadContext::new(64);
        context.read_frame(&paths, SPACE, 7, offsets[0]).unwrap();
        fs::remove_file(paths.vector_segment(7)).unwrap();
        assert!(
            matches!(context.read_frame(&paths, SPACE, 7, offsets[0]), Err(SegmentError::Io(error)) if error.kind() == io::ErrorKind::NotFound)
        );
        assert!(context.cached.is_none());
        let mut writer = VectorSegment::open(&paths, SPACE, 7).unwrap();
        let offset = writer
            .append_sealed(&[8; FRAME_NONCE_BYTES], b"new")
            .unwrap();
        drop(writer);
        let frame = context.read_frame(&paths, SPACE, 7, offset).unwrap();
        assert_eq!(frame.nonce, [8; FRAME_NONCE_BYTES]);
        assert_eq!(frame.sealed, b"new");
    }

    #[test]
    fn indexed_reader_replacement_invalidates_same_length_offsets() {
        let (_old_dir, paths, old) = indexed_fixture(&[b"one", b"fives"]);
        let (_new_dir, replacement, new) = indexed_fixture(&[b"fives", b"one"]);
        let mut context = SegmentReadContext::new(64);
        context.read_frame(&paths, SPACE, 7, old[1]).unwrap();
        assert_eq!(
            fs::metadata(paths.vector_segment(7)).unwrap().len(),
            fs::metadata(replacement.vector_segment(7)).unwrap().len()
        );
        fs::rename(replacement.vector_segment(7), paths.vector_segment(7)).unwrap();
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, old[1]),
            Err(SegmentError::NotFrameBoundary { .. })
        ));
        let frame = context.read_frame(&paths, SPACE, 7, new[1]).unwrap();
        assert_eq!(frame.frame_index, 1);
        assert_eq!(frame.sealed, b"one");
    }

    #[test]
    fn indexed_reader_reads_whole_frames_before_a_torn_tail_and_revalidates_after_truncation() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"first"]);
        let mut context = SegmentReadContext::new(64);
        context.read_frame(&paths, SPACE, 7, offsets[0]).unwrap();
        let mut writer = VectorSegment::open(&paths, SPACE, 7).unwrap();
        let second = writer
            .append_sealed(&[2; FRAME_NONCE_BYTES], b"second")
            .unwrap();
        drop(writer);
        assert_eq!(
            context
                .read_frame(&paths, SPACE, 7, second)
                .unwrap()
                .frame_index,
            1
        );
        let mut file = OpenOptions::new()
            .append(true)
            .open(paths.vector_segment(7))
            .unwrap();
        let torn = file.metadata().unwrap().len();
        file.write_all(&[0]).unwrap();
        indexed_change_time(&file);
        assert_eq!(
            context
                .read_frame(&paths, SPACE, 7, offsets[0])
                .unwrap()
                .sealed,
            b"first"
        );
        assert_eq!(
            context.read_frame(&paths, SPACE, 7, second).unwrap().sealed,
            b"second"
        );
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, torn),
            Err(SegmentError::Frame(FrameError::FramingTruncated { .. }))
        ));
        file.set_len(second + 1).unwrap();
        indexed_change_time(&file);
        assert_eq!(
            context
                .read_frame(&paths, SPACE, 7, offsets[0])
                .unwrap()
                .sealed,
            b"first"
        );
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, second),
            Err(SegmentError::Frame(FrameError::FramingTruncated { .. }))
        ));
        file.set_len(1).unwrap();
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, offsets[0]),
            Err(SegmentError::TornHeader { .. })
        ));
        assert!(context.cached.is_none());
    }

    /// A context whose next reads append `bytes` to segment 7 after reading
    /// the sealed bytes and before checking the file again.
    fn appending_between_reads(paths: &SpacePaths, bytes: Vec<u8>) -> SegmentReadContext {
        let path = paths.vector_segment(7);
        let mut context = SegmentReadContext::new(64);
        context.before_recheck = Some(Box::new(move || {
            let mut file = OpenOptions::new().append(true).open(&path).unwrap();
            file.write_all(&bytes).unwrap();
            indexed_change_time(&file);
        }));
        context
    }

    #[test]
    fn indexed_reader_reads_a_frame_while_the_file_grows_during_the_read() {
        let mut whole = vec![9; FRAME_NONCE_BYTES];
        whole.extend_from_slice(&5u32.to_le_bytes());
        whole.extend_from_slice(b"third");
        for appended in [
            whole[..1].to_vec(),
            whole[..FRAME_NONCE_BYTES + 2].to_vec(),
            whole,
        ] {
            let (_dir, paths, offsets) = indexed_fixture(&[b"first", b"second"]);
            let mut context = appending_between_reads(&paths, appended.clone());
            for (index, body) in [(0, &b"first"[..]), (1, &b"second"[..])] {
                let frame = context
                    .read_frame(&paths, SPACE, 7, offsets[index])
                    .unwrap();
                assert_eq!(
                    frame.frame_index,
                    index as u64,
                    "appended {}",
                    appended.len()
                );
                assert_eq!(frame.sealed, body, "appended {}", appended.len());
            }
        }
    }

    #[test]
    fn indexed_reader_refuses_a_file_that_shrinks_during_the_read() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"first", b"second"]);
        let path = paths.vector_segment(7);
        let mut context = SegmentReadContext::new(64);
        let cut = offsets[1];
        context.before_recheck = Some(Box::new(move || {
            OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(cut)
                .unwrap();
        }));
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, offsets[0]),
            Err(SegmentError::Io(error)) if error.kind() == io::ErrorKind::Interrupted
        ));
        assert!(context.cached.is_none());
    }

    #[test]
    fn indexed_reader_same_length_header_mutation_cannot_reuse_offsets() {
        let (_dir, paths, offsets) = indexed_fixture(&[b"first", b"second"]);
        let mut context = SegmentReadContext::new(64);
        context.read_frame(&paths, SPACE, 7, offsets[1]).unwrap();
        let original_length = fs::metadata(paths.vector_segment(7)).unwrap().len();
        let mut file = OpenOptions::new()
            .write(true)
            .open(paths.vector_segment(7))
            .unwrap();
        file.seek(SeekFrom::Start(offsets[0] + FRAME_NONCE_BYTES as u64))
            .unwrap();
        file.write_all(&u32::MAX.to_le_bytes()).unwrap();
        indexed_change_time(&file);
        assert_eq!(file.metadata().unwrap().len(), original_length);
        assert!(matches!(
            context.read_frame(&paths, SPACE, 7, offsets[1]),
            Err(SegmentError::Frame(FrameError::SealedLengthImpossible { offset, .. }))
                if offset as u64 == offsets[0]
        ));
        assert!(context.cached.is_none());
    }

    fn overwrite_header(paths: &SpacePaths, sequence: u64, mut header: SegmentHeader) {
        header.header_crc32c = 0;
        header.header_crc32c = crc32c::crc32c(&header.to_bytes());
        let mut file = OpenOptions::new()
            .write(true)
            .open(paths.vector_segment(sequence))
            .unwrap();
        file.write_all(&header.to_bytes()).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    fn reclaim_segment_syncs_header_and_all_frames_together() {
        let root = tempfile::tempdir().unwrap();
        let paths = space(root.path());
        let mut segment = ReclaimSegment::create(&paths, SPACE, 7).unwrap();
        let nonce = [1; FRAME_NONCE_BYTES];
        let first = segment.append_sealed(&nonce, b"first").unwrap();
        let second = segment.append_sealed(&nonce, b"second").unwrap();
        let mut syncs = 0;
        segment
            .finish(|file| {
                syncs += 1;
                file.sync_all()
            })
            .unwrap();
        assert_eq!(syncs, 1);
        let reopened = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
        assert_eq!(reopened.read_at(first).unwrap(), (nonce, b"first".to_vec()));
        assert_eq!(
            reopened.read_at(second).unwrap(),
            (nonce, b"second".to_vec())
        );
    }

    #[test]
    fn exclusive_creation_initializes_an_appendable_segment_and_refuses_clashes() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::create_exclusive(&paths, SPACE, 7).unwrap();
        assert_eq!(segment.bytes(), SEGMENT_HEADER_BYTES as u64);
        assert_eq!(segment.frame_count(), 0);
        assert!(segment.read_all().unwrap().is_empty());
        assert_eq!(segment.header().space, *SPACE.0.as_bytes());
        assert_eq!(segment.header().sequence, 7);
        assert_eq!(
            fs::read(paths.vector_segment(7)).unwrap(),
            segment.header().to_bytes(),
        );
        let offset = segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"original")
            .unwrap();
        assert_eq!(offset, SEGMENT_HEADER_BYTES as u64);
        drop(segment);
        let original = fs::read(paths.vector_segment(7)).unwrap();
        assert!(matches!(
            VectorSegment::create_exclusive(&paths, SPACE, 7),
            Err(SegmentError::AlreadyExists { path }) if path == paths.vector_segment(7),
        ));
        assert_eq!(fs::read(paths.vector_segment(7)).unwrap(), original);
        let reopened = VectorSegment::open(&paths, SPACE, 7).unwrap();
        assert_eq!(reopened.frame_count(), 1);
        assert_eq!(
            reopened.read_at(offset).unwrap(),
            ([1; FRAME_NONCE_BYTES], b"original".to_vec()),
        );

        // Even an empty abandoned file must never be adopted or initialized.
        fs::write(paths.vector_segment(8), b"").unwrap();
        assert!(matches!(
            VectorSegment::create_exclusive(&paths, SPACE, 8),
            Err(SegmentError::AlreadyExists { .. }),
        ));
        assert!(fs::read(paths.vector_segment(8)).unwrap().is_empty());
        assert!(!paths.tip().exists());
    }

    #[test]
    fn retiring_a_segment_is_idempotent_and_preserves_the_tip_and_other_segments() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        assert!(!VectorSegment::retire(&paths, SPACE, 7).unwrap());
        assert!(!paths.root().exists());
        let mut segment = VectorSegment::create_exclusive(&paths, SPACE, 7).unwrap();
        segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"retired")
            .unwrap();
        drop(segment);
        drop(VectorSegment::create_exclusive(&paths, SPACE, 8).unwrap());
        let retained = fs::read(paths.vector_segment(8)).unwrap();
        write_tip(
            &paths,
            Tip {
                sequence: 8,
                frames: 0,
                rows: 0,
            },
        )
        .unwrap();
        let tip = fs::read(paths.tip()).unwrap();

        assert!(VectorSegment::retire(&paths, SPACE, 7).unwrap());
        assert!(!paths.vector_segment(7).exists());
        assert!(!VectorSegment::retire(&paths, SPACE, 7).unwrap());
        assert_eq!(fs::read(paths.vector_segment(8)).unwrap(), retained);
        assert_eq!(fs::read(paths.tip()).unwrap(), tip);
    }

    #[test]
    fn read_all_preserves_frame_indexes_and_offsets_in_append_order() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::create_exclusive(&paths, SPACE, 7).unwrap();
        let bodies: [&[u8]; 3] = [b"later", b"backdated", b""];
        let mut offsets = Vec::new();
        for (index, body) in bodies.iter().enumerate() {
            offsets.push(
                segment
                    .append_sealed(&[index as u8; FRAME_NONCE_BYTES], body)
                    .unwrap(),
            );
        }
        drop(segment);
        let segment = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
        let frames = segment.read_all().unwrap();
        assert_eq!(frames.len(), 3);
        for (index, frame) in frames.iter().enumerate() {
            assert_eq!(frame.frame_index, index as u64);
            assert_eq!(frame.offset, offsets[index]);
            assert_eq!(frame.nonce, [index as u8; FRAME_NONCE_BYTES]);
            assert_eq!(frame.sealed.as_slice(), bodies[index]);
            assert_eq!(
                segment.frame_index_at(frame.offset).unwrap(),
                frame.frame_index,
            );
        }
    }

    #[test]
    fn read_only_open_refuses_absent_segments_without_creating_directories() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        assert!(matches!(
            VectorSegment::open_read_only(&paths, SPACE, 7),
            Err(SegmentError::Io(error)) if error.kind() == io::ErrorKind::NotFound,
        ));
        assert!(!paths.root().exists());

        fs::create_dir_all(paths.vectors()).unwrap();
        assert!(matches!(
            VectorSegment::open_read_only(&paths, SPACE, 7),
            Err(SegmentError::Io(error)) if error.kind() == io::ErrorKind::NotFound,
        ));
        assert!(!paths.vector_segment(7).exists());
    }

    #[test]
    fn read_only_open_reads_frames_and_refuses_appends_without_changing_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut writer = VectorSegment::open(&paths, SPACE, 7).unwrap();
        let offset = writer
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"sealed")
            .unwrap();
        drop(writer);
        let bytes = fs::read(paths.vector_segment(7)).unwrap();
        let mut reader = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
        assert_eq!(reader.frame_count(), 1);
        assert_eq!(reader.bytes(), bytes.len() as u64);
        assert_eq!(reader.header().sequence, 7);
        assert_eq!(reader.frame_index_at(offset).unwrap(), 0);
        assert_eq!(
            reader.read_at(offset).unwrap(),
            ([1; FRAME_NONCE_BYTES], b"sealed".to_vec()),
        );
        assert!(matches!(
            reader.append_sealed(&[2; FRAME_NONCE_BYTES], b"unwanted"),
            Err(SegmentError::ReadOnly { .. }),
        ));
        assert_eq!(fs::read(paths.vector_segment(7)).unwrap(), bytes);
    }

    #[test]
    fn read_only_open_refuses_empty_files_and_foreign_headers() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        fs::create_dir_all(paths.vectors()).unwrap();
        fs::write(paths.vector_segment(7), b"").unwrap();
        assert!(matches!(
            VectorSegment::open_read_only(&paths, SPACE, 7),
            Err(SegmentError::TornHeader { found: 0, .. }),
        ));
        assert!(fs::read(paths.vector_segment(7)).unwrap().is_empty());

        let mut writer = VectorSegment::open(&paths, SPACE, 7).unwrap();
        writer
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"sealed")
            .unwrap();
        drop(writer);
        fs::copy(paths.vector_segment(7), paths.vector_segment(8)).unwrap();
        assert!(matches!(
            VectorSegment::open_read_only(&paths, SPACE, 8),
            Err(SegmentError::ForeignSequence {
                expected: 8,
                found: 7,
            }),
        ));
        assert!(matches!(
            VectorSegment::open_read_only(&paths, SpaceId::from([9; 16]), 7),
            Err(SegmentError::Format(_)),
        ));
    }

    #[test]
    fn read_only_open_reads_the_whole_frames_before_a_frame_still_being_appended() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut writer = VectorSegment::open(&paths, SPACE, 7).unwrap();
        let first = writer
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"first")
            .unwrap();
        let second = writer
            .append_sealed(&[2; FRAME_NONCE_BYTES], b"second")
            .unwrap();
        drop(writer);
        let whole = fs::read(paths.vector_segment(7)).unwrap();
        let mut trailing = vec![3; FRAME_NONCE_BYTES];
        trailing.extend_from_slice(&5u32.to_le_bytes());
        trailing.extend_from_slice(b"third");
        for kept in 1..trailing.len() {
            let mut bytes = whole.clone();
            bytes.extend_from_slice(&trailing[..kept]);
            fs::write(paths.vector_segment(7), &bytes).unwrap();

            let reader = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
            assert_eq!(reader.frame_count(), 2, "kept {kept}");
            assert_eq!(reader.bytes(), whole.len() as u64, "kept {kept}");
            assert_eq!(reader.frame_index_at(first).unwrap(), 0);
            assert_eq!(reader.frame_index_at(second).unwrap(), 1);
            assert_eq!(
                reader.read_at(first).unwrap(),
                ([1; FRAME_NONCE_BYTES], b"first".to_vec())
            );
            assert_eq!(
                reader.read_at(second).unwrap(),
                ([2; FRAME_NONCE_BYTES], b"second".to_vec())
            );
            let scanned = reader.read_all().unwrap();
            assert_eq!(
                scanned
                    .iter()
                    .map(|frame| (frame.frame_index, frame.offset, frame.sealed.as_slice()))
                    .collect::<Vec<_>>(),
                [(0, first, &b"first"[..]), (1, second, &b"second"[..])],
                "kept {kept}"
            );
            assert!(
                matches!(reader.frame_index_at(whole.len() as u64),
                    Err(SegmentError::NotFrameBoundary { offset })
                    if offset == whole.len() as u64),
                "kept {kept}"
            );
            assert!(
                matches!(
                    reader.read_at(whole.len() as u64),
                    Err(SegmentError::Frame(FrameError::FramingTruncated { .. }))
                ),
                "kept {kept}"
            );
            assert_eq!(fs::read(paths.vector_segment(7)).unwrap(), bytes);

            let mut completed = whole.clone();
            completed.extend_from_slice(&trailing);
            fs::write(paths.vector_segment(7), &completed).unwrap();
            assert_eq!(
                reader.read_at(whole.len() as u64).unwrap(),
                ([3; FRAME_NONCE_BYTES], b"third".to_vec())
            );
            let reopened = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
            assert_eq!(reopened.frame_count(), 3);
            assert_eq!(reopened.bytes(), completed.len() as u64);
            assert_eq!(reopened.frame_index_at(whole.len() as u64).unwrap(), 2);
        }
    }

    #[test]
    fn an_append_larger_than_any_frame_is_refused_without_writing() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        let before = fs::read(paths.vector_segment(0)).unwrap();
        let sealed = vec![0; FRAME_MAX_SEALED_BYTES + 1];
        assert!(matches!(
            segment.append_sealed(&[1; FRAME_NONCE_BYTES], &sealed),
            Err(SegmentError::Frame(FrameError::SealedTooLarge { found, .. }))
                if found == sealed.len()
        ));
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), before);
        assert_eq!(segment.frame_count(), 0);
        let largest = &sealed[1..];
        let offset = segment
            .append_sealed(&[2; FRAME_NONCE_BYTES], largest)
            .unwrap();
        assert_eq!(segment.read_at(offset).unwrap().1, largest);
    }

    #[test]
    fn frame_indexes_count_frame_starts_and_refuse_other_offsets() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        let first = segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"first")
            .unwrap();
        let second = segment
            .append_sealed(&[2; FRAME_NONCE_BYTES], b"second")
            .unwrap();
        assert_eq!(segment.frame_index_at(first).unwrap(), 0);
        assert_eq!(segment.frame_index_at(second).unwrap(), 1);
        for offset in [first + 1, second - 1, segment.bytes(), u64::MAX] {
            assert!(matches!(segment.frame_index_at(offset),
                Err(SegmentError::NotFrameBoundary { offset: found }) if found == offset));
        }
        assert!(matches!(
            segment.frame_index_at(0),
            Err(SegmentError::OffsetBeforeFrames { .. })
        ));
    }

    #[test]
    fn relocating_a_whole_segment_to_another_sequence_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        drop(segment);
        fs::copy(paths.vector_segment(0), paths.vector_segment(1)).unwrap();
        let bytes = fs::read(paths.vector_segment(1)).unwrap();
        assert!(matches!(
            VectorSegment::open(&paths, SPACE, 1),
            Err(SegmentError::ForeignSequence {
                expected: 1,
                found: 0
            })
        ));
        assert_eq!(fs::read(paths.vector_segment(1)).unwrap(), bytes);
    }

    #[test]
    fn empty_segment_and_unwritten_space_have_no_frames_or_tip() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert!(!paths.root().exists());

        let segment = VectorSegment::open(&paths, SPACE, 7).unwrap();
        assert_eq!(segment.bytes(), SEGMENT_HEADER_BYTES as u64);
        assert_eq!(segment.frame_count(), 0);
        assert_eq!(segment.read_all().unwrap(), Vec::new());
        let raw = fs::read(paths.vector_segment(7)).unwrap();
        assert_eq!(&raw[..VECTOR_SEGMENT_MAGIC.len()], &VECTOR_SEGMENT_MAGIC);
        assert_eq!(raw, segment.header().to_bytes());
        assert_eq!(segment.header().space, *SPACE.0.as_bytes());
        assert_eq!(segment.header().sequence, 7);
        assert_eq!(segment.header().vector_dim, brain_core::VECTOR_DIM as u32);
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert!(!paths.tip().exists());
    }

    #[test]
    fn zero_length_file_receives_a_header_and_first_frame_follows_it() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        fs::create_dir_all(paths.vectors()).unwrap();
        fs::write(paths.vector_segment(4), b"").unwrap();

        let mut segment = VectorSegment::open(&paths, SPACE, 4).unwrap();
        let raw = fs::read(paths.vector_segment(4)).unwrap();
        assert_eq!(raw.len(), SEGMENT_HEADER_BYTES);
        assert_eq!(&raw[..VECTOR_SEGMENT_MAGIC.len()], &VECTOR_SEGMENT_MAGIC);
        assert_eq!(raw, segment.header().to_bytes());
        assert_eq!(segment.header().sequence, 4);
        assert_eq!(segment.frame_count(), 0);
        assert_eq!(segment.read_all().unwrap(), Vec::new());
        let offset = segment
            .append_sealed(&[3; FRAME_NONCE_BYTES], b"sealed")
            .unwrap();
        assert_eq!(offset, SEGMENT_HEADER_BYTES as u64);
        assert_eq!(
            segment.read_at(offset).unwrap(),
            ([3; FRAME_NONCE_BYTES], b"sealed".to_vec())
        );
    }

    #[test]
    fn segment_restored_into_another_space_is_refused_without_changes() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 2).unwrap();
        segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"foreign vectors")
            .unwrap();
        drop(segment);
        let foreign_space = SpaceId(uuid::Uuid::from_bytes([0x5A; 16]));
        let destination = SpacePaths::at(directory.path(), foreign_space);
        fs::create_dir_all(destination.vectors()).unwrap();
        let original = fs::read(paths.vector_segment(2)).unwrap();
        fs::copy(paths.vector_segment(2), destination.vector_segment(2)).unwrap();

        assert!(matches!(
            VectorSegment::open(&destination, foreign_space, 2),
            Err(SegmentError::Format(FormatError::ForeignSpace))
        ));
        assert_eq!(fs::read(destination.vector_segment(2)).unwrap(), original);
    }

    #[test]
    fn foreign_magic_is_refused_before_frames_are_read() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"sealed")
            .unwrap();
        let mut header = segment.header();
        drop(segment);
        let foreign_magic = *b"FOREIGN!";
        header.magic = foreign_magic;
        overwrite_header(&paths, 0, header);
        let original = fs::read(paths.vector_segment(0)).unwrap();

        assert!(matches!(VectorSegment::open(&paths, SPACE, 0),
            Err(SegmentError::Format(FormatError::NotASegment { found }))
            if found == foreign_magic));
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), original);
    }

    #[test]
    fn another_vector_dimension_is_refused_instead_of_reading_at_the_wrong_stride() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"vectors with another width")
            .unwrap();
        let mut header = segment.header();
        drop(segment);
        header.vector_dim = 768;
        overwrite_header(&paths, 0, header);
        let original = fs::read(paths.vector_segment(0)).unwrap();

        assert!(matches!(VectorSegment::open(&paths, SPACE, 0),
            Err(SegmentError::Format(FormatError::Dim { found: 768, expected }))
            if expected == brain_core::VECTOR_DIM as u32));
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), original);
    }

    #[test]
    fn a_flipped_header_bit_is_refused_without_repair() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        drop(segment);
        let mut damaged = fs::read(paths.vector_segment(0)).unwrap();
        damaged[31] ^= 1;
        fs::write(paths.vector_segment(0), &damaged).unwrap();

        assert!(matches!(
            VectorSegment::open(&paths, SPACE, 0),
            Err(SegmentError::Format(FormatError::HeaderChecksum))
        ));
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), damaged);
    }

    #[test]
    fn every_nonempty_short_header_is_refused_as_a_torn_create() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        fs::create_dir_all(paths.vectors()).unwrap();
        let header = SegmentHeader::new(*SPACE.0.as_bytes(), 0, 1).to_bytes();
        for length in 1..SEGMENT_HEADER_BYTES {
            let torn = &header[..length];
            fs::write(paths.vector_segment(0), torn).unwrap();
            assert!(matches!(VectorSegment::open(&paths, SPACE, 0),
                Err(SegmentError::TornHeader { found, needed })
                if found == length as u64 && needed == SEGMENT_HEADER_BYTES));
            assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), torn);
        }
    }

    #[test]
    fn headerless_frames_are_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        fs::create_dir_all(paths.vectors()).unwrap();
        let mut headerless = vec![1; FRAME_NONCE_BYTES];
        headerless.extend_from_slice(&(SEGMENT_HEADER_BYTES as u32).to_le_bytes());
        headerless.extend_from_slice(&[2; SEGMENT_HEADER_BYTES]);
        fs::write(paths.vector_segment(0), &headerless).unwrap();

        assert!(matches!(VectorSegment::open(&paths, SPACE, 0),
            Err(SegmentError::Format(FormatError::NotASegment { found }))
            if found == [1; 8]));
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), headerless);
    }

    #[test]
    fn returned_offsets_and_counters_survive_reopening_in_arrival_order() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 3).unwrap();
        let first = segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"later")
            .unwrap();
        let second = segment
            .append_sealed(&[2; FRAME_NONCE_BYTES], b"backdated")
            .unwrap();
        let first_frame = SEGMENT_HEADER_BYTES as u64;
        assert_eq!(first, first_frame);
        assert_eq!(second, first_frame.saturating_add(33));
        assert_eq!(segment.bytes(), first_frame.saturating_add(70));
        assert_eq!(segment.frame_count(), 2);
        assert_eq!(
            segment.read_at(second).unwrap(),
            ([2; FRAME_NONCE_BYTES], b"backdated".to_vec())
        );
        assert_eq!(
            segment.read_at(first).unwrap(),
            ([1; FRAME_NONCE_BYTES], b"later".to_vec())
        );
        let header = segment.header();
        drop(segment);

        let mut reopened = VectorSegment::open(&paths, SPACE, 3).unwrap();
        assert_eq!(reopened.header(), header);
        assert_eq!(reopened.bytes(), first_frame.saturating_add(70));
        assert_eq!(
            reopened.read_at(first).unwrap(),
            ([1; FRAME_NONCE_BYTES], b"later".to_vec())
        );
        assert_eq!(
            reopened.read_at(second).unwrap(),
            ([2; FRAME_NONCE_BYTES], b"backdated".to_vec())
        );
        assert_eq!(reopened.frame_count(), 2);
        assert_eq!(
            reopened.read_all().unwrap(),
            vec![
                SegmentFrame {
                    frame_index: 0,
                    offset: first,
                    nonce: [1; FRAME_NONCE_BYTES],
                    sealed: b"later".to_vec(),
                },
                SegmentFrame {
                    frame_index: 1,
                    offset: second,
                    nonce: [2; FRAME_NONCE_BYTES],
                    sealed: b"backdated".to_vec(),
                },
            ]
        );
        let third = reopened
            .append_sealed(&[3; FRAME_NONCE_BYTES], b"")
            .unwrap();
        assert_eq!(third, first_frame.saturating_add(70));
        assert_eq!(reopened.bytes(), first_frame.saturating_add(98));
        assert_eq!(reopened.frame_count(), 3);
        assert_eq!(
            reopened.read_at(third).unwrap(),
            ([3; FRAME_NONCE_BYTES], Vec::new())
        );
    }

    #[test]
    fn append_syncs_the_complete_frame_before_acknowledging_it() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        let mut sync_calls = 0;
        let segment_header = segment.header();
        let offset = segment
            .append_with_sync(&[9; FRAME_NONCE_BYTES], b"sealed", |file| {
                assert_eq!(
                    file.metadata()?.len(),
                    (SEGMENT_HEADER_BYTES as u64).saturating_add(34)
                );
                let mut expected = segment_header.to_bytes().to_vec();
                expected.extend_from_slice(&[9; FRAME_NONCE_BYTES]);
                expected.extend_from_slice(&6u32.to_le_bytes());
                expected.extend_from_slice(b"sealed");
                assert_eq!(fs::read(paths.vector_segment(0))?, expected);
                file.sync_all()?;
                sync_calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(sync_calls, 1);
        assert_eq!(offset, SEGMENT_HEADER_BYTES as u64);
        assert_eq!(
            segment.bytes(),
            (SEGMENT_HEADER_BYTES as u64).saturating_add(34)
        );
        assert_eq!(segment.frame_count(), 1);
    }

    #[test]
    fn failed_sync_does_not_acknowledge_a_frame_and_requires_recovery() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"first")
            .unwrap();
        let result = segment.append_with_sync(&[2; FRAME_NONCE_BYTES], b"second", |file| {
            assert_eq!(
                file.metadata()?.len(),
                (SEGMENT_HEADER_BYTES as u64).saturating_add(67)
            );
            Err(io::Error::other("sync refused"))
        });
        match result {
            Err(SegmentError::Io(error)) => assert_eq!(error.to_string(), "sync refused"),
            other => panic!("expected sync refusal, found {other:?}"),
        }
        assert_eq!(
            segment.bytes(),
            (SEGMENT_HEADER_BYTES as u64).saturating_add(33)
        );
        assert_eq!(segment.frame_count(), 1);
        assert!(
            matches!(segment.append_sealed(&[3; FRAME_NONCE_BYTES], b"third"),
            Err(SegmentError::RecoveryRequired { path }) if path == paths.vector_segment(0))
        );
        assert_eq!(
            fs::metadata(paths.vector_segment(0)).unwrap().len(),
            (SEGMENT_HEADER_BYTES as u64).saturating_add(67)
        );
    }

    #[test]
    fn scans_refuse_every_incomplete_trailing_header_and_payload() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        segment
            .append_sealed(&[1; FRAME_NONCE_BYTES], b"first")
            .unwrap();
        let complete = fs::read(paths.vector_segment(0)).unwrap();
        let mut trailing = vec![2; FRAME_NONCE_BYTES];
        trailing.extend_from_slice(&3u32.to_le_bytes());
        trailing.extend_from_slice(b"tag");
        for kept in 1..trailing.len() {
            let mut bytes = complete.clone();
            bytes.extend_from_slice(&trailing[..kept]);
            fs::write(paths.vector_segment(0), &bytes).unwrap();
            let (claimed, available) = if kept < FRAME_HEADER_BYTES {
                (0, kept)
            } else {
                (3, kept.saturating_sub(FRAME_HEADER_BYTES))
            };
            let expected = FrameError::FramingTruncated {
                offset: SEGMENT_HEADER_BYTES.saturating_add(33),
                claimed,
                available,
            };
            match segment.read_all() {
                Err(SegmentError::Frame(found)) => assert_eq!(found, expected),
                other => panic!("expected truncated scan at {kept}, found {other:?}"),
            }
            match VectorSegment::open(&paths, SPACE, 0) {
                Err(SegmentError::Frame(found)) => assert_eq!(found, expected),
                other => panic!("expected truncated open at {kept}, found {other:?}"),
            }
            assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), bytes);
        }
    }

    #[test]
    fn invalid_offsets_and_external_length_changes_are_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, SPACE, 0).unwrap();
        for offset in 0..SEGMENT_HEADER_BYTES as u64 {
            assert!(matches!(segment.read_at(offset),
                Err(SegmentError::OffsetBeforeFrames { offset: found, first_frame })
                if found == offset && first_frame == SEGMENT_HEADER_BYTES));
        }
        for offset in [
            SEGMENT_HEADER_BYTES as u64,
            (SEGMENT_HEADER_BYTES as u64).saturating_add(1),
            u64::MAX,
        ] {
            match segment.read_at(offset) {
                Err(SegmentError::Frame(FrameError::FramingTruncated {
                    claimed,
                    available,
                    ..
                })) => {
                    assert_eq!((claimed, available), (0, 0));
                }
                Err(SegmentError::SegmentTooLarge { bytes }) => assert_eq!(bytes, offset),
                other => panic!("expected invalid offset refusal, found {other:?}"),
            }
        }
        fs::write(paths.vector_segment(0), b"partial").unwrap();
        assert!(
            matches!(segment.append_sealed(&[0; FRAME_NONCE_BYTES], b"sealed"),
            Err(SegmentError::SegmentLengthChanged { found: 7, recorded, .. })
            if recorded == SEGMENT_HEADER_BYTES as u64)
        );
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), b"partial");
    }

    #[test]
    fn a_tip_with_a_nonzero_sequence_round_trips_through_disk() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let tip = Tip {
            sequence: 0x0102_0304_0506_0708,
            frames: 11,
            rows: 257,
        };
        write_tip(&paths, tip).unwrap();
        assert_eq!(read_tip(&paths).unwrap(), tip);
        let bytes = fs::read(paths.tip()).unwrap();
        assert_eq!(bytes.len(), 24);
        assert_eq!(&bytes[..8], &tip.sequence.to_le_bytes());
        assert_eq!(&bytes[8..16], &tip.frames.to_le_bytes());
        assert_eq!(&bytes[16..], &tip.rows.to_le_bytes());
    }

    #[test]
    fn tip_publication_syncs_before_rename_and_syncs_directory_afterward() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let old = Tip {
            sequence: 0,
            frames: 2,
            rows: 19,
        };
        let new = Tip {
            sequence: 0,
            frames: 3,
            rows: 25,
        };
        write_tip(&paths, old).unwrap();
        let mut old_reader = File::open(paths.tip()).unwrap();
        let mut sync_calls = 0;
        write_tip_with_sync(&paths, new, |file| {
            match sync_calls {
                0 => {
                    assert!(file.metadata()?.is_file());
                    assert_eq!(file.metadata()?.len(), TIP_BYTES as u64);
                    assert_eq!(read_tip(&paths).unwrap(), old);
                }
                1 => {
                    assert!(file.metadata()?.is_dir());
                    assert_eq!(read_tip(&paths).unwrap(), new);
                }
                _ => panic!("unexpected additional publication sync"),
            }
            file.sync_all()?;
            sync_calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(sync_calls, 2);
        let mut old_bytes = Vec::new();
        old_reader.read_to_end(&mut old_bytes).unwrap();
        assert_eq!(old_bytes, old.to_bytes());
        assert_eq!(fs::read(paths.tip()).unwrap(), new.to_bytes());
        assert_eq!(read_tip(&paths).unwrap(), new);
        assert_eq!(fs::read_dir(paths.root()).unwrap().count(), 1);
        assert!(!paths.vectors().exists());
    }

    #[test]
    fn failed_staging_sync_preserves_the_previous_whole_tip() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let old = Tip {
            sequence: 0,
            frames: 1,
            rows: 7,
        };
        write_tip(&paths, old).unwrap();
        let result = write_tip_with_sync(
            &paths,
            Tip {
                sequence: 0,
                frames: 2,
                rows: 12,
            },
            |_| Err(io::Error::other("tip sync refused")),
        );
        match result {
            Err(SegmentError::Io(error)) => assert_eq!(error.to_string(), "tip sync refused"),
            other => panic!("expected tip sync refusal, found {other:?}"),
        }
        assert_eq!(read_tip(&paths).unwrap(), old);
        assert_eq!(fs::read_dir(paths.root()).unwrap().count(), 1);
    }

    #[test]
    fn readers_observe_only_whole_tips_during_replacement() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let old = Tip {
            sequence: 0x5555_5555_5555_5555,
            frames: 0x1111_1111_1111_1111,
            rows: 0x2222_2222_2222_2222,
        };
        let new = Tip {
            sequence: 0x6666_6666_6666_6666,
            frames: 0x3333_3333_3333_3333,
            rows: 0x4444_4444_4444_4444,
        };
        write_tip(&paths, old).unwrap();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                start.wait();
                for _ in 0..512 {
                    let observed = read_tip(&paths).unwrap();
                    assert!(observed == old || observed == new, "torn tip: {observed:?}");
                }
            });
            start.wait();
            for _ in 0..16 {
                write_tip(&paths, new).unwrap();
                write_tip(&paths, old).unwrap();
            }
            reader.join().unwrap();
        });
        assert_eq!(read_tip(&paths).unwrap(), old);
    }

    #[test]
    fn present_tips_with_wrong_lengths_are_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        fs::create_dir_all(paths.root()).unwrap();
        for found in [0, 1, 15, 16, 17, 23, 25, 32] {
            fs::write(paths.tip(), vec![0; found]).unwrap();
            assert!(matches!(read_tip(&paths),
                Err(SegmentError::InvalidTipLength { found: actual, needed: TIP_BYTES })
                if actual == found as u64));
        }
        fs::remove_file(paths.tip()).unwrap();
        fs::create_dir(paths.tip()).unwrap();
        assert!(read_tip(&paths).is_err());
    }
}
