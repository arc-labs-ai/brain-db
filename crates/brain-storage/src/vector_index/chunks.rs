//! Chunk segments: append-only files of sealed code chunks.
//!
//! A chunk segment has the vector segment's 64-byte header and framing: each
//! chunk is `[nonce][sealed length u32][sealed bytes]`. Sealing belongs to the
//! caller, as it does for frames; one chunk holds one list's codes under one
//! key domain, so destroying a subject's key makes its chunks unreadable.
//!
//! A chunk is reachable only through a [`ChunkPointer`] a published manifest
//! carries. The pointer names the chunk's extent and the CRC32C of its framed
//! bytes, so a chunk read back is the chunk the manifest published or it is
//! refused.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::FileExt;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::SpaceId;

use crate::frames::format::{FormatError, SegmentHeader, SEGMENT_HEADER_BYTES};
use crate::frames::{FRAME_LEN_BYTES, FRAME_NONCE_BYTES};
use crate::layout::SpacePaths;

/// Bytes of framing before a chunk's sealed bytes: its nonce and its length
/// prefix, the framing a vector segment uses.
pub const CHUNK_FRAMING_BYTES: usize = FRAME_NONCE_BYTES + FRAME_LEN_BYTES;

/// Bytes one pointer occupies in a manifest's chunk table: segment `u64`,
/// offset `u64`, sealed length `u32`, CRC32C `u32`, little-endian.
pub const CHUNK_POINTER_BYTES: usize = 8 + 8 + 4 + 4;

/// A refused chunk segment operation.
#[derive(Debug, thiserror::Error)]
pub enum ChunkError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("chunk segment {segment}: {source}")]
    Format {
        segment: u64,
        #[source]
        source: FormatError,
    },
    #[error("chunk segment {segment} has {found} bytes; a whole header needs {needed}")]
    TornHeader {
        segment: u64,
        found: u64,
        needed: usize,
    },
    #[error("chunk segment {expected} carries the header of segment {found}")]
    ForeignSequence { expected: u64, found: u64 },
    #[error("chunk segment {segment} framing at {offset} runs past byte {end}")]
    FramingTruncated { segment: u64, offset: u64, end: u64 },
    #[error("chunk at segment {segment} offset {offset} is not a chunk boundary")]
    NotChunkBoundary { segment: u64, offset: u64 },
    #[error("chunk at segment {segment} offset {offset} has {found} sealed bytes; its pointer names {expected}")]
    LengthMismatch {
        segment: u64,
        offset: u64,
        expected: u32,
        found: u32,
    },
    #[error("chunk at segment {segment} offset {offset} ends past the segment's {length} bytes")]
    OutsideSegment {
        segment: u64,
        offset: u64,
        length: u64,
    },
    #[error("chunk at segment {segment} offset {offset} fails its checksum")]
    Checksum { segment: u64, offset: u64 },
    #[error("sealed chunk has {found} bytes; the length prefix holds at most {maximum}")]
    SealedTooLarge { found: usize, maximum: u32 },
    #[error("chunk segment {segment} offset counter overflows")]
    OffsetOverflow { segment: u64 },
    #[error("chunk segment {segment} has {found} bytes; its writer recorded {recorded}")]
    LengthChanged {
        segment: u64,
        found: u64,
        recorded: u64,
    },
    #[error("chunk segment {segment} refuses appends after a failed write")]
    RecoveryRequired { segment: u64 },
    #[error("segment creation time is not representable: {0}")]
    Clock(String),
}

/// Where one chunk is and what its framed bytes hash to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkPointer {
    segment: u64,
    offset: u64,
    sealed_len: u32,
    crc32c: u32,
}

impl ChunkPointer {
    /// The chunk segment holding the chunk.
    #[must_use]
    pub const fn segment(self) -> u64 {
        self.segment
    }

    /// Byte offset of the chunk's framing inside its segment.
    #[must_use]
    pub const fn offset(self) -> u64 {
        self.offset
    }

    /// Sealed bytes the chunk carries after its framing.
    #[must_use]
    pub const fn sealed_len(self) -> u32 {
        self.sealed_len
    }

    /// Bytes the chunk occupies in its segment, framing included: the extent
    /// one read of this chunk covers.
    #[must_use]
    pub const fn framed_len(self) -> u64 {
        CHUNK_FRAMING_BYTES as u64 + self.sealed_len as u64
    }

    /// The first byte past the chunk, or `None` when it is not addressable.
    #[must_use]
    pub const fn end(self) -> Option<u64> {
        self.offset.checked_add(self.framed_len())
    }

    /// The pointer as a manifest's chunk table stores it.
    #[must_use]
    pub fn to_bytes(self) -> [u8; CHUNK_POINTER_BYTES] {
        let mut raw = [0; CHUNK_POINTER_BYTES];
        raw[..8].copy_from_slice(&self.segment.to_le_bytes());
        raw[8..16].copy_from_slice(&self.offset.to_le_bytes());
        raw[16..20].copy_from_slice(&self.sealed_len.to_le_bytes());
        raw[20..].copy_from_slice(&self.crc32c.to_le_bytes());
        raw
    }

    /// Read a pointer back from a manifest's chunk table.
    ///
    /// Any bit pattern is a pointer; whether it names a published chunk is
    /// decided when the manifest is opened against its segments.
    #[must_use]
    pub fn from_bytes(raw: &[u8; CHUNK_POINTER_BYTES]) -> Self {
        let u64_at = |at: usize| {
            let mut bytes = [0; 8];
            bytes.copy_from_slice(&raw[at..at + 8]);
            u64::from_le_bytes(bytes)
        };
        let u32_at = |at: usize| {
            let mut bytes = [0; 4];
            bytes.copy_from_slice(&raw[at..at + 4]);
            u32::from_le_bytes(bytes)
        };
        Self {
            segment: u64_at(0),
            offset: u64_at(8),
            sealed_len: u32_at(16),
            crc32c: u32_at(20),
        }
    }

    /// Accept the framed bytes read at this pointer's extent.
    ///
    /// The bytes must be exactly [`Self::framed_len`] long, hash to the
    /// pointer's CRC32C and carry the pointer's sealed length; anything else is
    /// refused, so a caller never hands a damaged or substituted chunk to its
    /// opener.
    pub fn accept(self, framed: &[u8]) -> Result<SealedChunk<'_>, ChunkError> {
        let outside = || ChunkError::OutsideSegment {
            segment: self.segment,
            offset: self.offset,
            length: framed.len() as u64,
        };
        if framed.len() as u64 != self.framed_len() {
            return Err(outside());
        }
        if crc32c::crc32c(framed) != self.crc32c {
            return Err(ChunkError::Checksum {
                segment: self.segment,
                offset: self.offset,
            });
        }
        let (nonce, rest) = framed
            .split_first_chunk::<FRAME_NONCE_BYTES>()
            .ok_or_else(outside)?;
        let (length, sealed) = rest
            .split_first_chunk::<FRAME_LEN_BYTES>()
            .ok_or_else(outside)?;
        let found = u32::from_le_bytes(*length);
        if found != self.sealed_len {
            return Err(ChunkError::LengthMismatch {
                segment: self.segment,
                offset: self.offset,
                expected: self.sealed_len,
                found,
            });
        }
        Ok(SealedChunk { nonce, sealed })
    }
}

/// A chunk's nonce and sealed bytes, accepted against its pointer and ready
/// for the caller to open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealedChunk<'a> {
    nonce: &'a [u8; FRAME_NONCE_BYTES],
    sealed: &'a [u8],
}

impl<'a> SealedChunk<'a> {
    /// The nonce the chunk was sealed under.
    #[must_use]
    pub const fn nonce(&self) -> &'a [u8; FRAME_NONCE_BYTES] {
        self.nonce
    }

    /// The sealed bytes, authentication tag included.
    #[must_use]
    pub const fn sealed(&self) -> &'a [u8] {
        self.sealed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppendState {
    Ready,
    RecoveryRequired,
}

/// The one writer of a new chunk segment.
///
/// Appends are not synced one by one: publishing a manifest syncs every
/// segment it names before the manifest becomes visible, so a chunk is
/// durable before anything can point at it. A failed write refuses every later
/// append, because the file's tail is then unknown.
#[derive(Debug)]
pub struct ChunkSegmentWriter {
    file: File,
    sequence: u64,
    bytes: u64,
    state: AppendState,
}

impl ChunkSegmentWriter {
    /// Create segment `sequence`, refusing one that already exists.
    ///
    /// The header and the directory entry are synced before success.
    pub fn create(paths: &SpacePaths, space: SpaceId, sequence: u64) -> Result<Self, ChunkError> {
        let mut file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .read(true)
            .open(paths.memory_ivf_chunk_segment(sequence))?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| ChunkError::Clock(error.to_string()))?
            .as_nanos();
        let created_at =
            u64::try_from(nanos).map_err(|error| ChunkError::Clock(error.to_string()))?;
        let header = SegmentHeader::new(*space.0.as_bytes(), sequence, created_at);
        file.write_all(&header.to_bytes())?;
        file.sync_all()?;
        File::open(paths.memory_ivf_chunks())?.sync_all()?;
        Ok(Self {
            file,
            sequence,
            bytes: SEGMENT_HEADER_BYTES as u64,
            state: AppendState::Ready,
        })
    }

    /// The segment this writer appends to.
    #[must_use]
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Append one sealed chunk and return the pointer a manifest records.
    pub fn append(
        &mut self,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<ChunkPointer, ChunkError> {
        if self.state == AppendState::RecoveryRequired {
            return Err(ChunkError::RecoveryRequired {
                segment: self.sequence,
            });
        }
        let sealed_len = u32::try_from(sealed.len()).map_err(|_| ChunkError::SealedTooLarge {
            found: sealed.len(),
            maximum: u32::MAX,
        })?;
        let offset = self.bytes;
        let mut framing = [0; CHUNK_FRAMING_BYTES];
        framing[..FRAME_NONCE_BYTES].copy_from_slice(nonce);
        framing[FRAME_NONCE_BYTES..].copy_from_slice(&sealed_len.to_le_bytes());
        let pointer = ChunkPointer {
            segment: self.sequence,
            offset,
            sealed_len,
            crc32c: crc32c::crc32c_append(crc32c::crc32c(&framing), sealed),
        };
        let end = pointer.end().ok_or(ChunkError::OffsetOverflow {
            segment: self.sequence,
        })?;
        let found = self.file.metadata()?.len();
        if found != offset {
            self.state = AppendState::RecoveryRequired;
            return Err(ChunkError::LengthChanged {
                segment: self.sequence,
                found,
                recorded: offset,
            });
        }
        self.state = AppendState::RecoveryRequired;
        self.file.write_all(&framing)?;
        self.file.write_all(sealed)?;
        self.bytes = end;
        self.state = AppendState::Ready;
        Ok(pointer)
    }

    /// Sync every chunk appended so far.
    pub fn sync(&mut self) -> Result<(), ChunkError> {
        self.file.sync_all()?;
        Ok(())
    }
}

/// Open segment `sequence` for reading and check its header.
pub fn open_segment(
    paths: &SpacePaths,
    space: SpaceId,
    sequence: u64,
    writable: bool,
) -> Result<File, ChunkError> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(writable)
        .open(paths.memory_ivf_chunk_segment(sequence))?;
    let found = file.metadata()?.len();
    if found < SEGMENT_HEADER_BYTES as u64 {
        return Err(ChunkError::TornHeader {
            segment: sequence,
            found,
            needed: SEGMENT_HEADER_BYTES,
        });
    }
    let mut raw = [0; SEGMENT_HEADER_BYTES];
    file.read_exact(&mut raw)?;
    let format = |source| ChunkError::Format {
        segment: sequence,
        source,
    };
    let header = SegmentHeader::from_bytes(&raw).map_err(format)?;
    header.accept(*space.0.as_bytes()).map_err(format)?;
    if header.sequence != sequence {
        return Err(ChunkError::ForeignSequence {
            expected: sequence,
            found: header.sequence,
        });
    }
    Ok(file)
}

/// Check that every pointer of one segment names a whole chunk of its framing.
///
/// `pointers` are this segment's pointers sorted by offset. The framing is
/// walked from the header to the end of the last pointer; every pointer must
/// start a chunk and carry that chunk's sealed length. Bytes past the last
/// pointer are not read. Returns that end, the segment's published length.
pub fn validate_published(
    file: &File,
    sequence: u64,
    pointers: &[ChunkPointer],
) -> Result<u64, ChunkError> {
    let length = file.metadata()?.len();
    let mut published = SEGMENT_HEADER_BYTES as u64;
    for pointer in pointers {
        let end = pointer
            .end()
            .ok_or(ChunkError::OffsetOverflow { segment: sequence })?;
        published = published.max(end);
    }
    if published > length {
        return Err(ChunkError::OutsideSegment {
            segment: sequence,
            offset: published,
            length,
        });
    }
    let mut offset = SEGMENT_HEADER_BYTES as u64;
    let mut pending = pointers.iter().peekable();
    while let Some(pointer) = pending.peek() {
        let mut framing = [0; CHUNK_FRAMING_BYTES];
        let framing_end = offset
            .checked_add(CHUNK_FRAMING_BYTES as u64)
            .filter(|end| *end <= published)
            .ok_or(ChunkError::FramingTruncated {
                segment: sequence,
                offset,
                end: published,
            })?;
        file.read_exact_at(&mut framing, offset)?;
        let mut length_prefix = [0; FRAME_LEN_BYTES];
        length_prefix.copy_from_slice(&framing[FRAME_NONCE_BYTES..]);
        let sealed_len = u32::from_le_bytes(length_prefix);
        let next = framing_end
            .checked_add(u64::from(sealed_len))
            .filter(|end| *end <= published)
            .ok_or(ChunkError::FramingTruncated {
                segment: sequence,
                offset,
                end: published,
            })?;
        if pointer.offset < offset {
            return Err(ChunkError::NotChunkBoundary {
                segment: sequence,
                offset: pointer.offset,
            });
        }
        if pointer.offset == offset {
            if pointer.sealed_len != sealed_len {
                return Err(ChunkError::LengthMismatch {
                    segment: sequence,
                    offset,
                    expected: pointer.sealed_len,
                    found: sealed_len,
                });
            }
            pending.next();
        }
        offset = next;
    }
    Ok(published)
}

/// Cut a segment back to its published length and sync it.
///
/// Bytes past the last published chunk belong to no manifest: a chunk written
/// after the last publish, or a write torn by a crash.
pub fn truncate_to(file: &File, published: u64) -> Result<bool, ChunkError> {
    if file.metadata()?.len() <= published {
        return Ok(false);
    }
    file.set_len(published)?;
    file.sync_all()?;
    Ok(true)
}

/// Read one chunk's framed bytes into `buffer` and accept them.
pub fn read_chunk<'b>(
    file: &File,
    pointer: ChunkPointer,
    buffer: &'b mut Vec<u8>,
) -> Result<SealedChunk<'b>, ChunkError> {
    let framed = usize::try_from(pointer.framed_len()).map_err(|_| ChunkError::OffsetOverflow {
        segment: pointer.segment,
    })?;
    buffer.clear();
    buffer.resize(framed, 0);
    match file.read_exact_at(buffer, pointer.offset) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            return Err(ChunkError::OutsideSegment {
                segment: pointer.segment,
                offset: pointer.offset,
                length: file.metadata()?.len(),
            });
        }
        Err(error) => return Err(error.into()),
    }
    pointer.accept(buffer)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pointer survives the manifest's table encoding unchanged, so the
    /// extent and checksum a reader checks are the ones the writer recorded.
    #[test]
    fn a_chunk_pointer_round_trips_through_its_table_bytes() {
        let pointer = ChunkPointer {
            segment: 7,
            offset: 64,
            sealed_len: 300,
            crc32c: 0xDEAD_BEEF,
        };
        assert_eq!(ChunkPointer::from_bytes(&pointer.to_bytes()), pointer);
        assert_eq!(pointer.framed_len(), CHUNK_FRAMING_BYTES as u64 + 300);
    }
}
