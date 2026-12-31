//! Descriptor-holding readers over a space's vector segments.
//!
//! A [`HeldSegment`] opens one segment once, validates its header and frame
//! framing, and serves every later read by `pread` on that descriptor.
//! A row read reads its frame's head and its one record.
//! [`SegmentHandles`] holds a bounded set of them for one space and
//! revalidates each against the file once per scan, so a scan that reads many
//! frames costs one open and one `fstat`/`stat` pair per segment.
//!
//! ## What the readers guarantee
//!
//! **A frame index comes only from validated framing.** An offset resolves to
//! an index only when it is the start of a frame the walk reached from the
//! segment header; interior offsets, offsets inside the header and offsets at
//! or past the end of the file are refused. The index is what the frame's
//! authentication binds, so a pointer never supplies it.
//!
//! **A frame still being appended is not yet readable, and never blocks the
//! frames before it.** The index covers whole frames only: a trailing frame
//! whose header or sealed bytes are not all on disk ends the indexed range,
//! and a later scan indexes it once it is complete. A committed pointer
//! always names a whole frame, because a frame is synced before the record
//! naming it commits.
//!
//! **A held descriptor never serves a replaced or rewritten file.** Each scan
//! compares the descriptor's length with what was indexed, the pathname's
//! device and inode with the descriptor's, and the last indexed frame's header
//! with the bytes now on disk. Growth extends the index from the last indexed
//! end; shrinkage, an unrelated frame at the last indexed offset, or a
//! different inode rebuilds it from the current file.
//!
//! **Memory is bounded.** The offset index never exceeds its byte budget. A
//! segment whose frame count outgrows the budget is read without an index:
//! each read walks frame headers from the first frame, correct but linear.
//! The handle set never exceeds its handle cap; the least recently used
//! descriptor closes first.
//!
//! **No plaintext, key or descriptor outlives its owner.** Dropping a reader
//! closes every descriptor it holds.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::PathBuf;

use brain_core::SpaceId;

use super::format::{SegmentHeader, SEGMENT_HEADER_BYTES};
use super::pipeline::{open_frame_held, FrameOpener, PipelineError};
use super::segment::{SegmentError, SegmentFrame};
use super::writer::FrameKey;
use super::{
    row_record_offset, sealed_rows, FrameError, FRAME_HEAD_BYTES, FRAME_LEN_BYTES,
    FRAME_NONCE_BYTES, ROW_RECORD_BYTES, SEALED_FRAME_KEY_BYTES,
};
use crate::layout::SpacePaths;

const FRAME_HEADER_BYTES: usize = FRAME_NONCE_BYTES.saturating_add(FRAME_LEN_BYTES);
const OFFSET_BYTES: usize = std::mem::size_of::<u64>();

/// The bytes of one frame header and where its payload ends.
struct FrameHeader {
    nonce: [u8; FRAME_NONCE_BYTES],
    sealed_length: usize,
    next: usize,
}

/// Parse the frame header at `offset`, requiring its whole payload to lie
/// within `length`.
fn read_frame_header(
    file: &File,
    offset: usize,
    length: usize,
) -> Result<FrameHeader, SegmentError> {
    let header_end = frame_header_end(offset, length)?;
    let mut raw = [0; FRAME_HEADER_BYTES];
    file.read_exact_at(&mut raw, offset as u64)?;
    parse_frame_header(&raw, offset, header_end, length)
}

fn frame_header_end(offset: usize, length: usize) -> Result<usize, FrameError> {
    offset
        .checked_add(FRAME_HEADER_BYTES)
        .filter(|end| *end <= length)
        .ok_or(FrameError::FramingTruncated {
            offset,
            claimed: 0,
            available: length.saturating_sub(offset),
        })
}

/// Interpret a frame header already read from a validated start.
fn parse_frame_header(
    raw: &[u8; FRAME_HEADER_BYTES],
    offset: usize,
    header_end: usize,
    length: usize,
) -> Result<FrameHeader, SegmentError> {
    let mut nonce = [0; FRAME_NONCE_BYTES];
    nonce.copy_from_slice(&raw[..FRAME_NONCE_BYTES]);
    let mut prefix = [0; FRAME_LEN_BYTES];
    prefix.copy_from_slice(&raw[FRAME_NONCE_BYTES..]);
    let claimed = u32::from_le_bytes(prefix) as usize;
    let available = length - header_end;
    if claimed > available {
        return Err(FrameError::FramingTruncated {
            offset,
            claimed,
            available,
        }
        .into());
    }
    Ok(FrameHeader {
        nonce,
        sealed_length: claimed,
        next: header_end + claimed,
    })
}

fn addressable(bytes: u64) -> Result<usize, SegmentError> {
    usize::try_from(bytes).map_err(|_| SegmentError::SegmentTooLarge { bytes })
}

/// The file identity a held descriptor must still share with its pathname.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    device: u64,
    inode: u64,
}

impl FileIdentity {
    fn of(metadata: &fs::Metadata) -> Self {
        Self {
            device: metadata.dev(),
            inode: metadata.ino(),
        }
    }
}

/// The last indexed frame: where it starts and the header bytes it carried.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Anchor {
    offset: usize,
    nonce: [u8; FRAME_NONCE_BYTES],
    sealed_length: usize,
}

/// The frame identity and key wrap returned alongside a row record.
pub struct SegmentRowHead {
    pub frame_index: u64,
    pub nonce: [u8; FRAME_NONCE_BYTES],
    pub wrapped_key: [u8; SEALED_FRAME_KEY_BYTES],
}

/// One vector segment, opened once and read by offset.
pub struct HeldSegment {
    file: File,
    path: PathBuf,
    header: SegmentHeader,
    /// Length of the file the index covers; always a frame boundary.
    indexed_end: usize,
    frames: u64,
    anchor: Option<Anchor>,
    /// Start offsets of every frame in arrival order, or `None` once the
    /// frame count outgrew the byte budget.
    offsets: Option<Vec<u64>>,
}

impl HeldSegment {
    /// Open `sequence` once under `paths`, validate its header and frame
    /// framing, and index frame offsets within `index_budget_bytes`.
    ///
    /// Refuses a missing, empty or torn file, and a header naming another
    /// space, sequence or vector layout. A trailing frame not yet wholly on
    /// disk stays outside the index.
    pub fn open(
        paths: &SpacePaths,
        space: SpaceId,
        sequence: u64,
        index_budget_bytes: usize,
    ) -> Result<Self, SegmentError> {
        let path = paths.vector_segment(sequence);
        let file = File::open(&path)?;
        Self::adopt(file, path, space, sequence, index_budget_bytes)
    }

    fn adopt(
        file: File,
        path: PathBuf,
        space: SpaceId,
        sequence: u64,
        index_budget_bytes: usize,
    ) -> Result<Self, SegmentError> {
        let length = file.metadata()?.len();
        if length < SEGMENT_HEADER_BYTES as u64 {
            return Err(SegmentError::TornHeader {
                found: length,
                needed: SEGMENT_HEADER_BYTES,
            });
        }
        let mut raw = [0; SEGMENT_HEADER_BYTES];
        file.read_exact_at(&mut raw, 0)?;
        let header = SegmentHeader::from_bytes(&raw)?;
        header.accept(*space.0.as_bytes())?;
        if header.sequence != sequence {
            return Err(SegmentError::ForeignSequence {
                expected: sequence,
                found: header.sequence,
            });
        }
        let mut held = Self {
            file,
            path,
            header,
            indexed_end: SEGMENT_HEADER_BYTES,
            frames: 0,
            anchor: None,
            offsets: Some(Vec::new()),
        };
        held.index_through(addressable(length)?, index_budget_bytes)?;
        Ok(held)
    }

    /// The validated header.
    #[must_use]
    pub fn header(&self) -> SegmentHeader {
        self.header
    }

    /// Complete frames the index covers.
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    /// Bytes the offset index holds; zero once it has been discarded.
    #[must_use]
    pub fn index_bytes(&self) -> usize {
        self.offsets
            .as_ref()
            .map_or(0, |offsets| offsets.capacity().saturating_mul(OFFSET_BYTES))
    }

    /// Whether reads resolve frame indexes from the offset index.
    #[must_use]
    pub fn is_indexed(&self) -> bool {
        self.offsets.is_some()
    }

    /// Walk frames from `indexed_end` up to `length`, extending the index
    /// through the last whole frame; a trailing frame that runs past `length`
    /// is still being appended and ends the walk. State changes only when the
    /// whole walk succeeds.
    fn index_through(&mut self, length: usize, budget_bytes: usize) -> Result<(), SegmentError> {
        let held = self.offsets.as_ref().map_or(0, Vec::len);
        let max_new = (budget_bytes / OFFSET_BYTES).saturating_sub(held);
        let possible = length.saturating_sub(self.indexed_end) / FRAME_HEADER_BYTES;
        let mut fresh = self
            .offsets
            .is_some()
            .then(|| Vec::with_capacity(max_new.min(possible)));
        let mut cap = max_new.min(possible);
        let mut offset = self.indexed_end;
        let mut frames = self.frames;
        let mut anchor = self.anchor;
        while offset < length {
            let frame = match read_frame_header(&self.file, offset, length) {
                Ok(frame) => frame,
                Err(SegmentError::Frame(FrameError::FramingTruncated { .. })) => break,
                Err(error) => return Err(error),
            };
            if let Some(list) = &mut fresh {
                if list.len() == cap {
                    fresh = None;
                    cap = 0;
                } else {
                    list.push(offset as u64);
                }
            }
            anchor = Some(Anchor {
                offset,
                nonce: frame.nonce,
                sealed_length: frame.sealed_length,
            });
            frames = frames
                .checked_add(1)
                .ok_or(SegmentError::FrameCountOverflow { frames })?;
            offset = frame.next;
        }
        match (&mut self.offsets, fresh) {
            (Some(offsets), Some(fresh)) => {
                offsets.reserve_exact(fresh.len());
                offsets.extend(fresh);
            }
            (offsets, _) => *offsets = None,
        }
        self.indexed_end = offset;
        self.frames = frames;
        self.anchor = anchor;
        Ok(())
    }

    /// Bring the index up to date with the file. Returns `false` when the
    /// descriptor's file was replaced or rewritten and the segment must be
    /// reopened from its pathname.
    fn refresh(&mut self, budget_bytes: usize) -> Result<bool, SegmentError> {
        let on_disk = fs::metadata(&self.path)?;
        let held = self.file.metadata()?;
        if FileIdentity::of(&on_disk) != FileIdentity::of(&held) {
            return Ok(false);
        }
        let length = addressable(held.len())?;
        if length < self.indexed_end {
            return Ok(false);
        }
        if let Some(anchor) = self.anchor {
            let current = read_frame_header(&self.file, anchor.offset, self.indexed_end);
            let unchanged = matches!(&current, Ok(frame)
                if frame.nonce == anchor.nonce && frame.sealed_length == anchor.sealed_length);
            if !unchanged {
                return Ok(false);
            }
        }
        if length > self.indexed_end {
            self.index_through(length, budget_bytes)?;
        }
        Ok(true)
    }

    /// Read the frame starting at `frame_offset`, deriving its zero-based
    /// index from validated framing.
    ///
    /// Refuses offsets inside the header, interior offsets, and offsets at or
    /// past the indexed end.
    pub fn read_frame(&self, frame_offset: u64) -> Result<SegmentFrame, SegmentError> {
        let frame_index = self.frame_index(frame_offset)?;
        let start = addressable(frame_offset)?;
        let header = read_frame_header(&self.file, start, self.indexed_end)?;
        let mut sealed = vec![0; header.sealed_length];
        self.file
            .read_exact_at(&mut sealed, (start + FRAME_HEADER_BYTES) as u64)?;
        Ok(SegmentFrame {
            frame_index,
            offset: frame_offset,
            nonce: header.nonce,
            sealed,
        })
    }

    /// Read one row into the caller's buffer after validating the frame start
    /// and row extent. An indexed segment needs two positioned reads: the
    /// frame head and the row record. The unindexed walk reads framing before
    /// the requested frame to resolve its index.
    ///
    /// # Errors
    /// Refuses invalid frame boundaries, sealed lengths, and row indexes.
    pub fn read_row_into(
        &self,
        frame_offset: u64,
        row_index: u16,
        record: &mut [u8; ROW_RECORD_BYTES],
    ) -> Result<SegmentRowHead, SegmentError> {
        self.read_row_with(frame_offset, row_index, record, |bytes, offset| {
            self.file.read_exact_at(bytes, offset)
        })
    }

    fn read_row_with(
        &self,
        frame_offset: u64,
        row_index: u16,
        record: &mut [u8; ROW_RECORD_BYTES],
        mut read: impl FnMut(&mut [u8], u64) -> io::Result<()>,
    ) -> Result<SegmentRowHead, SegmentError> {
        let frame_index = self.frame_index(frame_offset)?;
        let start = addressable(frame_offset)?;
        let header_end = frame_header_end(start, self.indexed_end)?;
        let mut raw = [0; FRAME_HEAD_BYTES];
        let head_length = FRAME_HEAD_BYTES.min(self.indexed_end - start);
        read(&mut raw[..head_length], frame_offset)?;
        let (header, wrapped_key) = raw.split_first_chunk::<FRAME_HEADER_BYTES>().unwrap();
        let header = parse_frame_header(header, start, header_end, self.indexed_end)?;
        let rows = sealed_rows(header.sealed_length)?;
        if usize::from(row_index) >= rows {
            return Err(FrameError::RowOutOfBounds { row_index, rows }.into());
        }
        let offset =
            row_record_offset(frame_offset, row_index).ok_or(SegmentError::ByteCountOverflow {
                offset: frame_offset,
                sealed: header.sealed_length,
            })?;
        read(record, offset)?;
        Ok(SegmentRowHead {
            frame_index,
            nonce: header.nonce,
            wrapped_key: wrapped_key.try_into().unwrap(),
        })
    }

    /// Validate a row's frame head that the caller read itself, without any
    /// I/O: the frame index comes from the segment's offset index, and the
    /// head must frame a sealed length that holds `row_index` within the
    /// indexed end.
    ///
    /// # Errors
    /// Refuses an offset that is not an indexed frame start, a segment whose
    /// offset index was discarded ([`SegmentError::OffsetIndexDiscarded`]: its
    /// frame index needs a header walk), a head whose framing runs past the
    /// indexed end, and a row index outside the frame.
    pub fn row_head_of(
        &self,
        frame_offset: u64,
        row_index: u16,
        head: &[u8; FRAME_HEAD_BYTES],
    ) -> Result<SegmentRowHead, SegmentError> {
        if self.offsets.is_none() {
            return Err(SegmentError::OffsetIndexDiscarded {
                offset: frame_offset,
            });
        }
        let frame_index = self.frame_index(frame_offset)?;
        let start = addressable(frame_offset)?;
        let header_end = frame_header_end(start, self.indexed_end)?;
        let (header, wrapped_key) = head.split_first_chunk::<FRAME_HEADER_BYTES>().unwrap();
        let header = parse_frame_header(header, start, header_end, self.indexed_end)?;
        let rows = sealed_rows(header.sealed_length)?;
        if usize::from(row_index) >= rows {
            return Err(FrameError::RowOutOfBounds { row_index, rows }.into());
        }
        Ok(SegmentRowHead {
            frame_index,
            nonce: header.nonce,
            wrapped_key: wrapped_key.try_into().unwrap(),
        })
    }

    fn frame_index(&self, frame_offset: u64) -> Result<u64, SegmentError> {
        if frame_offset < SEGMENT_HEADER_BYTES as u64 {
            return Err(SegmentError::OffsetBeforeFrames {
                offset: frame_offset,
                first_frame: SEGMENT_HEADER_BYTES,
            });
        }
        match &self.offsets {
            Some(offsets) => offsets
                .binary_search(&frame_offset)
                .map(|index| index as u64)
                .map_err(|_| SegmentError::NotFrameBoundary {
                    offset: frame_offset,
                }),
            None => self.walk_to(frame_offset),
        }
    }

    /// Exact frame index by walking headers from the first frame.
    fn walk_to(&self, frame_offset: u64) -> Result<u64, SegmentError> {
        let mut offset = SEGMENT_HEADER_BYTES;
        let mut index = 0_u64;
        loop {
            if offset >= self.indexed_end || offset as u64 > frame_offset {
                return Err(SegmentError::NotFrameBoundary {
                    offset: frame_offset,
                });
            }
            if offset as u64 == frame_offset {
                return Ok(index);
            }
            offset = read_frame_header(&self.file, offset, self.indexed_end)?.next;
            index = index
                .checked_add(1)
                .ok_or(SegmentError::FrameCountOverflow { frames: index })?;
        }
    }
}

/// A bounded set of held segments for one space.
///
/// Segments open lazily on first read. [`SegmentHandles::scan`] revalidates
/// every held segment once and returns the only handle through which frames
/// are read, so a read never uses a descriptor a scan has not checked.
pub struct SegmentHandles {
    paths: SpacePaths,
    space: SpaceId,
    max_handles: usize,
    index_budget_bytes: usize,
    held: BTreeMap<u64, Held>,
    tick: u64,
    opens: u64,
    closes: u64,
}

struct Held {
    segment: HeldSegment,
    last_used: u64,
}

impl SegmentHandles {
    /// Handles for `space` holding at most `max_handles` descriptors, with
    /// all offset indexes together within `index_budget_bytes`.
    /// A cap of zero is raised to one so a read can always proceed.
    #[must_use]
    pub fn new(
        paths: SpacePaths,
        space: SpaceId,
        max_handles: usize,
        index_budget_bytes: usize,
    ) -> Self {
        Self {
            paths,
            space,
            max_handles: max_handles.max(1),
            index_budget_bytes,
            held: BTreeMap::new(),
            tick: 0,
            opens: 0,
            closes: 0,
        }
    }

    /// Descriptors opened over this set's lifetime, including reopenings.
    #[must_use]
    pub fn opens(&self) -> u64 {
        self.opens
    }

    /// Descriptors closed by eviction, invalidation or replacement.
    #[must_use]
    pub fn closes(&self) -> u64 {
        self.closes
    }

    /// Descriptors currently held.
    #[must_use]
    pub fn held(&self) -> usize {
        self.held.len()
    }

    /// Bytes every held offset index occupies.
    #[must_use]
    pub fn index_bytes(&self) -> usize {
        self.held
            .values()
            .map(|held| held.segment.index_bytes())
            .fold(0, usize::saturating_add)
    }

    /// Revalidate every held segment against its file, once, and start a scan.
    ///
    /// A segment that was truncated, rewritten or replaced is reopened from
    /// its pathname; one that can no longer be opened is dropped, and the
    /// read that needs it reports why.
    pub fn scan(&mut self) -> HandleScan<'_> {
        let sequences: Vec<u64> = self.held.keys().copied().collect();
        for sequence in sequences {
            let budget = self.budget_excluding(sequence);
            let Some(mut entry) = self.held.remove(&sequence) else {
                continue;
            };
            match entry.segment.refresh(budget) {
                Ok(true) => {
                    self.held.insert(sequence, entry);
                }
                Ok(false) => {
                    self.closes += 1;
                    self.reopen(sequence, entry.last_used);
                }
                Err(_) => {
                    self.closes += 1;
                }
            }
        }
        HandleScan { handles: self }
    }

    fn budget_excluding(&self, sequence: u64) -> usize {
        let others = self
            .held
            .iter()
            .filter(|(other, _)| **other != sequence)
            .map(|(_, held)| held.segment.index_bytes())
            .fold(0, usize::saturating_add);
        self.index_budget_bytes.saturating_sub(others)
    }

    fn reopen(&mut self, sequence: u64, last_used: u64) {
        let budget = self.budget_excluding(sequence);
        if let Ok(segment) =
            HeldSegment::open(&self.paths, self.space, sequence, budget).inspect(|_| {
                self.opens += 1;
            })
        {
            self.held.insert(sequence, Held { segment, last_used });
        }
    }

    fn segment(&mut self, sequence: u64) -> Result<&HeldSegment, SegmentError> {
        self.tick += 1;
        let tick = self.tick;
        if !self.held.contains_key(&sequence) {
            let budget = self.budget_excluding(sequence);
            let segment = HeldSegment::open(&self.paths, self.space, sequence, budget)?;
            self.opens += 1;
            while self.held.len() >= self.max_handles {
                let Some(oldest) = self
                    .held
                    .iter()
                    .min_by_key(|(_, held)| held.last_used)
                    .map(|(sequence, _)| *sequence)
                else {
                    break;
                };
                self.held.remove(&oldest);
                self.closes += 1;
            }
            self.held.insert(
                sequence,
                Held {
                    segment,
                    last_used: tick,
                },
            );
        }
        let entry = self
            .held
            .get_mut(&sequence)
            .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))?;
        entry.last_used = tick;
        Ok(&entry.segment)
    }
}

/// One scan over revalidated handles.
pub struct HandleScan<'a> {
    handles: &'a mut SegmentHandles,
}

impl HandleScan<'_> {
    /// The held segment for `sequence`, opened if this set has none.
    pub fn segment(&mut self, sequence: u64) -> Result<&HeldSegment, SegmentError> {
        self.handles.segment(sequence)
    }

    /// Read the frame at `frame_offset` in `sequence`.
    pub fn read_frame(
        &mut self,
        sequence: u64,
        frame_offset: u64,
    ) -> Result<SegmentFrame, SegmentError> {
        self.segment(sequence)?.read_frame(frame_offset)
    }

    /// Open and authenticate the frame at `frame_offset` in `sequence`.
    pub fn open_frame<O: FrameOpener>(
        &mut self,
        opener: &O,
        key: FrameKey,
        sequence: u64,
        frame_offset: u64,
        class: &str,
    ) -> Result<Vec<u8>, PipelineError> {
        let segment = self.segment(sequence)?;
        open_frame_held(segment, opener, key, frame_offset, class)
    }
}

// Miri cannot fsync a directory, which every segment open does.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    use std::fs::OpenOptions;

    use brain_core::VECTOR_DIM;

    use super::super::pipeline::{FrameBinding, FrameHead};
    use super::super::segment::VectorSegment;
    use super::super::{sealed_frame_bytes, ROW_ID_BYTES, ROW_PLAINTEXT_BYTES};

    const SPACE: SpaceId = SpaceId(uuid::Uuid::from_bytes([0xA5; 16]));
    const BUDGET: usize = 1 << 12;

    fn fixture(bodies: &[&[u8]]) -> (tempfile::TempDir, SpacePaths, Vec<u64>) {
        let directory = tempfile::tempdir().unwrap();
        let paths = SpacePaths::at(directory.path(), SPACE);
        let offsets = append(&paths, 0, bodies);
        (directory, paths, offsets)
    }

    /// Append `bodies` with nonces seeded by `seed + position`.
    fn append(paths: &SpacePaths, seed: u8, bodies: &[&[u8]]) -> Vec<u64> {
        let mut writer = VectorSegment::open(paths, SPACE, 7).unwrap();
        bodies
            .iter()
            .enumerate()
            .map(|(index, body)| {
                writer
                    .append_sealed(&[seed + index as u8; FRAME_NONCE_BYTES], body)
                    .unwrap()
            })
            .collect()
    }

    fn handles(paths: &SpacePaths, max: usize, budget: usize) -> SegmentHandles {
        SegmentHandles::new(paths.clone(), SPACE, max, budget)
    }

    fn open_descriptors(path: &std::path::Path) -> usize {
        fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(Result::ok)
            .filter_map(|entry| fs::read_link(entry.path()).ok())
            .filter(|target| target == path)
            .count()
    }

    #[test]
    fn held_segment_opens_once_across_many_reads() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"second", b"third"]);
        let mut set = handles(&paths, 4, BUDGET);
        for _ in 0..3 {
            let mut scan = set.scan();
            for index in [2, 0, 1, 2] {
                let frame = scan.read_frame(7, offsets[index]).unwrap();
                assert_eq!(frame.frame_index, index as u64);
                assert_eq!(frame.nonce, [index as u8; FRAME_NONCE_BYTES]);
            }
        }
        assert_eq!(set.opens(), 1);
        assert_eq!(set.closes(), 0);
        assert_eq!(set.held(), 1);
    }

    #[test]
    fn held_segment_matches_the_point_reader() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"two", b"three"]);
        let point = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
        for budget in [0, 8, BUDGET] {
            let held = HeldSegment::open(&paths, SPACE, 7, budget).unwrap();
            assert_eq!(held.is_indexed(), budget >= 3 * OFFSET_BYTES);
            for &offset in &offsets {
                let frame = held.read_frame(offset).unwrap();
                assert_eq!(frame.frame_index, point.frame_index_at(offset).unwrap());
                assert_eq!((frame.nonce, frame.sealed), point.read_at(offset).unwrap());
            }
        }
    }

    #[test]
    fn held_segment_append_extends_the_index_without_reopening() {
        let (_dir, paths, mut offsets) = fixture(&[b"one", b"two"]);
        let mut set = handles(&paths, 4, BUDGET);
        set.scan().read_frame(7, offsets[1]).unwrap();
        offsets.extend(append(&paths, 10, &[b"three", b"four"]));
        let mut scan = set.scan();
        for (index, &offset) in offsets.iter().enumerate() {
            assert_eq!(
                scan.read_frame(7, offset).unwrap().frame_index,
                index as u64
            );
        }
        assert_eq!(scan.segment(7).unwrap().frame_count(), 4);
        assert_eq!(set.opens(), 1);
    }

    #[test]
    fn held_segment_rebuilds_after_truncation() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"two", b"three"]);
        let mut set = handles(&paths, 4, BUDGET);
        set.scan().read_frame(7, offsets[2]).unwrap();
        OpenOptions::new()
            .write(true)
            .open(paths.vector_segment(7))
            .unwrap()
            .set_len(offsets[1])
            .unwrap();
        let rewritten = append(&paths, 50, &[b"replacement-frame-longer-than-before"]);
        assert_eq!(rewritten, vec![offsets[1]]);
        let mut scan = set.scan();
        let frame = scan.read_frame(7, offsets[1]).unwrap();
        assert_eq!(frame.nonce, [50; FRAME_NONCE_BYTES]);
        assert_eq!(frame.sealed, b"replacement-frame-longer-than-before");
        assert!(matches!(
            scan.read_frame(7, offsets[2]),
            Err(SegmentError::NotFrameBoundary { .. })
        ));
        assert_eq!(set.opens(), 2);
        assert_eq!(set.closes(), 1);
    }

    #[test]
    fn held_segment_rebuilds_after_same_length_rewrite() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"two"]);
        let mut set = handles(&paths, 4, BUDGET);
        set.scan().read_frame(7, offsets[1]).unwrap();
        OpenOptions::new()
            .write(true)
            .open(paths.vector_segment(7))
            .unwrap()
            .set_len(offsets[0])
            .unwrap();
        append(&paths, 90, &[b"one", b"two"]);
        let frame = set.scan().read_frame(7, offsets[1]).unwrap();
        assert_eq!(frame.nonce, [91; FRAME_NONCE_BYTES]);
        assert_eq!(set.opens(), 2);
    }

    #[test]
    fn held_segment_rebuilds_after_replacement() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"two"]);
        let mut set = handles(&paths, 4, BUDGET);
        set.scan().read_frame(7, offsets[1]).unwrap();
        let live = paths.vector_segment(7);
        let staged = live.with_extension("staged");
        fs::rename(&live, &staged).unwrap();
        let replacement = append(&paths, 70, &[b"x", b"y"]);
        fs::remove_file(&staged).unwrap();
        assert_ne!(replacement, Vec::<u64>::new());
        let frame = set.scan().read_frame(7, replacement[1]).unwrap();
        assert_eq!(frame.nonce, [71; FRAME_NONCE_BYTES]);
        assert_eq!(frame.sealed, b"y");
        assert_eq!(set.opens(), 2);
        assert_eq!(set.closes(), 1);
    }

    #[test]
    fn held_segment_over_budget_index_falls_back() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"two", b"three"]);
        let mut set = handles(&paths, 4, 2 * OFFSET_BYTES);
        {
            let mut scan = set.scan();
            for &offset in offsets.iter().rev() {
                scan.read_frame(7, offset).unwrap();
            }
            let segment = scan.segment(7).unwrap();
            assert!(!segment.is_indexed());
            assert_eq!(segment.index_bytes(), 0);
        }
        let more = append(&paths, 20, &[b"four"]);
        let mut scan = set.scan();
        assert_eq!(scan.read_frame(7, more[0]).unwrap().frame_index, 3);
        assert_eq!(scan.read_frame(7, offsets[1]).unwrap().sealed, b"two");
        assert_eq!(set.opens(), 1);
        assert!(set.index_bytes() <= 2 * OFFSET_BYTES);
    }

    #[test]
    fn held_segment_index_stays_within_budget() {
        let (_dir, paths, _) = fixture(&[b"a", b"b", b"c", b"d"]);
        let held = HeldSegment::open(&paths, SPACE, 7, 4 * OFFSET_BYTES).unwrap();
        assert!(held.is_indexed());
        assert!(held.index_bytes() <= 4 * OFFSET_BYTES);
    }

    #[test]
    fn held_segment_refuses_interior_offset() {
        let (_dir, paths, offsets) = fixture(&[b"first", b"second"]);
        let mut set = handles(&paths, 4, BUDGET);
        let mut scan = set.scan();
        assert!(matches!(
            scan.read_frame(7, 0),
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
                scan.read_frame(7, offset),
                Err(SegmentError::NotFrameBoundary { .. })
            ));
        }
        let unindexed = HeldSegment::open(&paths, SPACE, 7, 0).unwrap();
        assert!(matches!(
            unindexed.read_frame(offsets[0] + 1),
            Err(SegmentError::NotFrameBoundary { .. })
        ));
    }

    #[test]
    fn held_segment_refuses_foreign_space_and_sequence() {
        let (_dir, paths, _) = fixture(&[b"first"]);
        let other = SpaceId(uuid::Uuid::from_bytes([9; 16]));
        assert!(matches!(
            HeldSegment::open(&paths, other, 7, BUDGET),
            Err(SegmentError::Format(_))
        ));
        fs::copy(paths.vector_segment(7), paths.vector_segment(8)).unwrap();
        assert!(matches!(
            HeldSegment::open(&paths, SPACE, 8, BUDGET),
            Err(SegmentError::ForeignSequence {
                expected: 8,
                found: 7
            })
        ));
        assert!(matches!(
            HeldSegment::open(&paths, SPACE, 9, BUDGET),
            Err(SegmentError::Io(_))
        ));
    }

    /// Append the first `written` bytes of a frame holding `body`, as a
    /// writer mid-append leaves the file.
    fn append_partial(paths: &SpacePaths, nonce: u8, body: &[u8], written: usize) {
        let mut frame = vec![nonce; FRAME_NONCE_BYTES];
        frame.extend_from_slice(&u32::try_from(body.len()).unwrap().to_le_bytes());
        frame.extend_from_slice(body);
        let mut file = OpenOptions::new()
            .append(true)
            .open(paths.vector_segment(7))
            .unwrap();
        io::Write::write_all(&mut file, &frame[..written]).unwrap();
    }

    #[test]
    fn a_frame_still_being_appended_is_unindexed_and_the_frames_before_it_read() {
        let body: &[u8] = b"third-frame";
        let whole = FRAME_HEADER_BYTES + body.len();
        for written in [1, FRAME_NONCE_BYTES, FRAME_HEADER_BYTES, whole - 1] {
            let (_dir, paths, offsets) = fixture(&[b"first", b"second"]);
            let partial = fs::metadata(paths.vector_segment(7)).unwrap().len();
            append_partial(&paths, 9, body, written);
            for budget in [0, BUDGET] {
                let held = HeldSegment::open(&paths, SPACE, 7, budget).unwrap();
                assert_eq!(held.frame_count(), 2, "written {written}");
                assert_eq!(held.read_frame(offsets[0]).unwrap().sealed, b"first");
                assert_eq!(held.read_frame(offsets[1]).unwrap().sealed, b"second");
                assert!(
                    matches!(
                        held.read_frame(partial),
                        Err(SegmentError::NotFrameBoundary { .. })
                    ),
                    "written {written}"
                );
            }
        }
    }

    #[test]
    fn a_held_segment_reads_through_an_append_in_progress_and_indexes_it_once_whole() {
        let body: &[u8] = b"third-frame";
        let (_dir, paths, offsets) = fixture(&[b"first", b"second"]);
        let mut set = handles(&paths, 4, BUDGET);
        set.scan().read_frame(7, offsets[1]).unwrap();
        let third = fs::metadata(paths.vector_segment(7)).unwrap().len();
        let split = FRAME_HEADER_BYTES + 3;
        append_partial(&paths, 9, body, split);
        {
            let mut scan = set.scan();
            assert_eq!(scan.read_frame(7, offsets[0]).unwrap().sealed, b"first");
            assert_eq!(scan.read_frame(7, offsets[1]).unwrap().sealed, b"second");
            assert!(matches!(
                scan.read_frame(7, third),
                Err(SegmentError::NotFrameBoundary { .. })
            ));
        }
        let mut file = OpenOptions::new()
            .append(true)
            .open(paths.vector_segment(7))
            .unwrap();
        io::Write::write_all(&mut file, &body[3..]).unwrap();
        let mut scan = set.scan();
        let frame = scan.read_frame(7, third).unwrap();
        assert_eq!(frame.frame_index, 2);
        assert_eq!(frame.nonce, [9; FRAME_NONCE_BYTES]);
        assert_eq!(frame.sealed, body);
        assert_eq!(scan.segment(7).unwrap().frame_count(), 3);
        assert_eq!(set.opens(), 1);
        assert_eq!(set.closes(), 0);
    }

    #[test]
    fn held_segment_handle_cap_evicts_least_recently_used() {
        let (_dir, paths, offsets) = fixture(&[b"one"]);
        for sequence in [8, 9] {
            let mut writer = VectorSegment::open(&paths, SPACE, sequence).unwrap();
            writer
                .append_sealed(&[sequence as u8; FRAME_NONCE_BYTES], b"x")
                .unwrap();
        }
        let mut set = handles(&paths, 2, BUDGET);
        let mut scan = set.scan();
        scan.read_frame(7, offsets[0]).unwrap();
        scan.read_frame(8, 64).unwrap();
        scan.read_frame(7, offsets[0]).unwrap();
        scan.read_frame(9, 64).unwrap();
        assert_eq!(set.held(), 2);
        assert_eq!(set.opens(), 3);
        assert_eq!(set.closes(), 1);
        assert_eq!(open_descriptors(&paths.vector_segment(8)), 0);
        assert_eq!(open_descriptors(&paths.vector_segment(7)), 1);
    }

    #[test]
    fn held_segment_leaves_no_descriptor_after_drop() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"two"]);
        let live = paths.vector_segment(7);
        let mut set = handles(&paths, 4, BUDGET);
        set.scan().read_frame(7, offsets[0]).unwrap();
        assert_eq!(open_descriptors(&live), 1);
        drop(set);
        assert_eq!(open_descriptors(&live), 0);
    }

    #[test]
    fn a_row_index_past_its_frame_is_refused() {
        let body = vec![0; sealed_frame_bytes(2)];
        let (_dir, paths, offsets) = fixture(&[&[], &body, &[]]);
        let mut record = [0; ROW_RECORD_BYTES];
        for budget in [0, BUDGET] {
            let segment = HeldSegment::open(&paths, SPACE, 7, budget).unwrap();
            assert!(matches!(
                segment.read_row_into(offsets[1], 2, &mut record),
                Err(SegmentError::Frame(FrameError::RowOutOfBounds {
                    row_index: 2,
                    rows: 2
                })),
            ));
            assert!(matches!(
                segment.read_row_into(offsets[1] + 1, 0, &mut record),
                Err(SegmentError::NotFrameBoundary { .. }),
            ));
            assert!(matches!(
                segment.read_row_into(offsets[2], 0, &mut record),
                Err(SegmentError::Frame(FrameError::SealedLayout { found: 0 })),
            ));
            let head = segment.read_row_into(offsets[1], 1, &mut record).unwrap();
            assert_eq!(head.frame_index, 1);
        }
    }

    #[test]
    fn an_indexed_row_read_fetches_only_its_head_and_record() {
        let mut body = vec![0; sealed_frame_bytes(4)];
        let row_index = 2;
        let row_at = SEALED_FRAME_KEY_BYTES + usize::from(row_index) * ROW_RECORD_BYTES;
        body[row_at..row_at + ROW_RECORD_BYTES].fill(3);
        let (_dir, paths, offsets) = fixture(&[&[], &body]);
        let segment = HeldSegment::open(&paths, SPACE, 7, BUDGET).unwrap();
        assert!(segment.is_indexed());
        let offset = offsets[1];
        let mut reads = Vec::new();
        let mut record = [0; ROW_RECORD_BYTES];
        let head = segment
            .read_row_with(offset, row_index, &mut record, |bytes, at| {
                reads.push((at, bytes.len()));
                segment.file.read_exact_at(bytes, at)
            })
            .unwrap();
        assert_eq!(head.frame_index, 1);
        assert_eq!(head.nonce, [1; FRAME_NONCE_BYTES]);
        assert_eq!(head.wrapped_key, [0; SEALED_FRAME_KEY_BYTES]);
        assert_eq!(record, [3; ROW_RECORD_BYTES]);
        assert_eq!(
            reads,
            [
                (offset, FRAME_HEAD_BYTES),
                (
                    offset + (FRAME_HEAD_BYTES + usize::from(row_index) * ROW_RECORD_BYTES) as u64,
                    ROW_RECORD_BYTES
                ),
            ]
        );
    }

    struct EchoOpener;

    impl FrameOpener for EchoOpener {
        fn open(
            &self,
            _key: FrameKey,
            binding: FrameBinding<'_>,
            nonce: &[u8; FRAME_NONCE_BYTES],
            sealed: &[u8],
        ) -> Result<Vec<u8>, PipelineError> {
            let mut out = binding.associated_data();
            out.extend_from_slice(nonce);
            out.extend_from_slice(sealed);
            Ok(out)
        }

        fn open_row(
            &self,
            _key: FrameKey,
            _binding: FrameBinding<'_>,
            _head: FrameHead<'_>,
            _row_index: u16,
            record: &mut [u8; ROW_RECORD_BYTES],
            out: &mut [f32; VECTOR_DIM],
        ) -> Result<u128, PipelineError> {
            let (id, vector) = record[..ROW_PLAINTEXT_BYTES].split_at(ROW_ID_BYTES);
            for (lane, bytes) in out.iter_mut().zip(vector.as_chunks().0) {
                *lane = f32::from_le_bytes(*bytes);
            }
            Ok(u128::from_le_bytes(id.try_into().unwrap()))
        }
    }

    #[test]
    fn held_open_frame_binds_the_same_associated_data_as_open_frame() {
        let (_dir, paths, offsets) = fixture(&[b"one", b"two", b"three"]);
        let key = FrameKey {
            space: SPACE,
            subject: None,
        };
        let point = VectorSegment::open_read_only(&paths, SPACE, 7).unwrap();
        let mut set = handles(&paths, 4, BUDGET);
        let mut scan = set.scan();
        for &offset in &offsets {
            let expected = super::super::pipeline::open_frame(
                &point,
                &EchoOpener,
                key,
                offset,
                "memory_embedding",
            )
            .unwrap();
            let held = scan
                .open_frame(&EchoOpener, key, 7, offset, "memory_embedding")
                .unwrap();
            assert_eq!(held, expected);
        }
        let other = FrameKey {
            space: SpaceId(uuid::Uuid::from_bytes([9; 16])),
            subject: None,
        };
        assert!(scan
            .open_frame(&EchoOpener, other, 7, offsets[0], "memory_embedding")
            .is_err());
    }
}
