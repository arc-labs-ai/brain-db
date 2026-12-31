//! Publish key-homogeneous frames through one segment and one tip per space.
//!
//! Publication order is seal → append → fsync → advance and persist the tip.
//! `VectorSegment::append_sealed` completes the append and fsync before it
//! returns. Only then may this appender publish a tip covering that frame.
//! A reader must never prove coverage over bytes a crash could remove.

use std::fs;
use std::io;
use std::path::PathBuf;

use brain_core::{SpaceId, VECTOR_DIM};

use super::format::SEGMENT_HEADER_BYTES;
use super::segment::{read_tip, write_tip, SegmentError, SegmentReadContext, VectorSegment};
use super::segment_reader::HeldSegment;
use super::writer::{FrameKey, FrameWriter, WriterError};
use super::{
    Tip, FRAME_HEAD_BYTES, FRAME_LEN_BYTES, FRAME_MAX_ROWS, FRAME_NONCE_BYTES, ROW_RECORD_BYTES,
    SEALED_FRAME_KEY_BYTES,
};
use crate::layout::SpacePaths;

/// The destination authenticated with a sealed frame.
///
/// `frame_index` is zero-based within `segment`, independent of the space's
/// total frame count. `class` identifies the payload purpose, such as
/// `"memory_embedding"`. Opening requires the same segment, index, and class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameBinding<'a> {
    pub segment: u64,
    pub frame_index: u64,
    pub class: &'a str,
}

impl FrameBinding<'_> {
    /// Associated data: domain tag, little-endian segment and index, then class.
    ///
    /// The two integers have fixed widths; all remaining bytes belong to class.
    #[must_use]
    pub fn associated_data(self) -> Vec<u8> {
        let mut bytes = b"brain:vector-frame\0".to_vec();
        bytes.extend_from_slice(&self.segment.to_le_bytes());
        bytes.extend_from_slice(&self.frame_index.to_le_bytes());
        bytes.extend_from_slice(self.class.as_bytes());
        bytes
    }
}

/// Seals a frame under its key and authenticates its destination and class.
///
/// Implementations must use [`FrameBinding::associated_data`] as AEAD
/// associated data. The key selects the space payload key or subject data key
/// that wraps the frame key. The sealed bytes contain that wrap followed by
/// independently sealed row records in the [frame layout](super).
/// Frame-only test sealers may use opaque bytes.
pub trait FrameSealer {
    /// Returns the wrap nonce field and the sealed bytes.
    fn seal(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        body: &[u8],
    ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError>;
}

/// The wrap nonce and wrapped frame key needed to open any one row.
pub struct FrameHead<'a> {
    pub nonce: &'a [u8; FRAME_NONCE_BYTES],
    pub wrapped_key: &'a [u8; SEALED_FRAME_KEY_BYTES],
}

/// Opens a frame only under its sealing key, destination, and payload class.
/// The row method requires the wrapped key and one record from the
/// [frame layout](super).
pub trait FrameOpener {
    /// Authenticate [`FrameBinding::associated_data`] before returning plaintext.
    ///
    /// A wrong key, destination, class, nonce, or altered seal must be refused.
    fn open(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        nonce: &[u8; FRAME_NONCE_BYTES],
        sealed: &[u8],
    ) -> Result<Vec<u8>, PipelineError>;

    /// Open one record at its sealed index, returning its id and filling
    /// `out` with the vector on success.
    fn open_row(
        &self,
        key: FrameKey,
        binding: FrameBinding<'_>,
        head: FrameHead<'_>,
        row_index: u16,
        record: &mut [u8; ROW_RECORD_BYTES],
        out: &mut [f32; VECTOR_DIM],
    ) -> Result<u128, PipelineError>;
}

/// Open a frame using its actual segment and zero-based index at `frame_offset`.
///
/// Refuses another space or an offset that is not a frame boundary. The opener
/// authenticates the derived destination and the caller's expected class;
/// relocating a seal requires opening and resealing it at the new position.
pub fn open_frame<O: FrameOpener>(
    segment: &VectorSegment,
    opener: &O,
    key: FrameKey,
    frame_offset: u64,
    class: &str,
) -> Result<Vec<u8>, PipelineError> {
    let header = segment.header();
    header
        .accept(*key.space.0.as_bytes())
        .map_err(SegmentError::from)?;
    let frame_index = segment.frame_index_at(frame_offset)?;
    let (nonce, sealed) = segment.read_at(frame_offset)?;
    authenticate_frame(
        opener,
        key,
        FrameBinding {
            segment: header.sequence,
            frame_index,
            class,
        },
        &nonce,
        &sealed,
    )
}

/// Open a current-path frame using one scan's bounded offset index.
/// The context derives the authenticated frame index from validated headers;
/// key, destination and class authentication are identical to [`open_frame`].
pub fn open_frame_with_context<O: FrameOpener>(
    context: &mut SegmentReadContext,
    paths: &SpacePaths,
    opener: &O,
    key: FrameKey,
    sequence: u64,
    frame_offset: u64,
    class: &str,
) -> Result<Vec<u8>, PipelineError> {
    let frame = context.read_frame(paths, key.space, sequence, frame_offset)?;
    authenticate_frame(
        opener,
        key,
        FrameBinding {
            segment: sequence,
            frame_index: frame.frame_index,
            class,
        },
        &frame.nonce,
        &frame.sealed,
    )
}

/// Open a frame through a held segment descriptor.
/// The frame index comes from the segment's validated framing; key,
/// destination and class authentication are identical to [`open_frame`].
pub fn open_frame_held<O: FrameOpener>(
    segment: &HeldSegment,
    opener: &O,
    key: FrameKey,
    frame_offset: u64,
    class: &str,
) -> Result<Vec<u8>, PipelineError> {
    let header = segment.header();
    header
        .accept(*key.space.0.as_bytes())
        .map_err(SegmentError::from)?;
    let frame = segment.read_frame(frame_offset)?;
    authenticate_frame(
        opener,
        key,
        FrameBinding {
            segment: header.sequence,
            frame_index: frame.frame_index,
            class,
        },
        &frame.nonce,
        &frame.sealed,
    )
}

/// Open a row through a held segment descriptor and verify its sealed id
/// against the pointer. The frame index comes from validated framing.
///
/// # Errors
/// Refuses invalid pointers, foreign spaces, unreadable seals, and stale ids.
/// The vector is usable only after the function returns success.
#[allow(clippy::too_many_arguments)]
pub fn open_row_held<O: FrameOpener>(
    segment: &HeldSegment,
    opener: &O,
    key: FrameKey,
    frame_offset: u64,
    row_index: u16,
    class: &str,
    expected_row_id: u128,
    out: &mut [f32; VECTOR_DIM],
) -> Result<(), PipelineError> {
    let header = segment.header();
    header
        .accept(*key.space.0.as_bytes())
        .map_err(SegmentError::from)?;
    let mut record = [0; ROW_RECORD_BYTES];
    let row = segment.read_row_into(frame_offset, row_index, &mut record)?;
    let found = opener.open_row(
        key,
        FrameBinding {
            segment: header.sequence,
            frame_index: row.frame_index,
            class,
        },
        FrameHead {
            nonce: &row.nonce,
            wrapped_key: &row.wrapped_key,
        },
        row_index,
        &mut record,
        out,
    )?;
    if found != expected_row_id {
        return Err(PipelineError::RowIdMismatch {
            expected: expected_row_id,
            found,
        });
    }
    Ok(())
}

/// Open a row from its frame head and record, both read by the caller, and
/// verify its sealed id against the pointer. The segment supplies the frame
/// index from its offset index and validates the head without any I/O;
/// key, destination and class authentication are identical to
/// [`open_row_held`].
///
/// # Errors
/// As [`open_row_held`], and [`SegmentError::OffsetIndexDiscarded`] when the
/// segment's frame numbers are not indexed.
#[allow(clippy::too_many_arguments)]
pub fn open_read_row<O: FrameOpener>(
    segment: &HeldSegment,
    opener: &O,
    key: FrameKey,
    (frame_offset, row_index): (u64, u16),
    class: &str,
    expected_row_id: u128,
    (head, record): (&[u8; FRAME_HEAD_BYTES], &mut [u8; ROW_RECORD_BYTES]),
    out: &mut [f32; VECTOR_DIM],
) -> Result<(), PipelineError> {
    let header = segment.header();
    header
        .accept(*key.space.0.as_bytes())
        .map_err(SegmentError::from)?;
    let row = segment.row_head_of(frame_offset, row_index, head)?;
    let found = opener.open_row(
        key,
        FrameBinding {
            segment: header.sequence,
            frame_index: row.frame_index,
            class,
        },
        FrameHead {
            nonce: &row.nonce,
            wrapped_key: &row.wrapped_key,
        },
        row_index,
        record,
        out,
    )?;
    if found != expected_row_id {
        return Err(PipelineError::RowIdMismatch {
            expected: expected_row_id,
            found,
        });
    }
    Ok(())
}

fn authenticate_frame<O: FrameOpener>(
    opener: &O,
    key: FrameKey,
    binding: FrameBinding<'_>,
    nonce: &[u8; FRAME_NONCE_BYTES],
    sealed: &[u8],
) -> Result<Vec<u8>, PipelineError> {
    opener.open(key, binding, nonce, sealed)
}

/// Where one row's vector landed, for the pointer table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    pub key: FrameKey,
    pub row_id: u128,
    pub segment: u64,
    pub frame_offset: u64,
    pub row_index: u16,
}

/// A refused frame write, seal, or coverage publication.
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Writer(#[from] WriterError),
    #[error(transparent)]
    Segment(#[from] SegmentError),
    #[error("seal refused for frame key {key:?}: {source}")]
    Seal {
        key: FrameKey,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("open refused for frame key {key:?}: {source}")]
    Open {
        key: FrameKey,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("row pointer expects id {expected}; the sealed row has id {found}")]
    RowIdMismatch { expected: u128, found: u128 },
    #[error("appender for space {expected:?} refuses frame key {found:?}")]
    ForeignSpace { expected: SpaceId, found: FrameKey },
    #[error("vector segment {} has no canonical sequence name", path.display())]
    InvalidSegmentName { path: PathBuf },
    #[error("vector segment {} is not a regular file", path.display())]
    InvalidSegmentFile { path: PathBuf },
    /// The published active segment is absent from the durable directory.
    #[error("tip names missing active segment {sequence}; highest segment present is {highest:?}")]
    MissingActiveSegment { sequence: u64, highest: Option<u64> },
    /// The published tip names frames missing from the active segment.
    #[error(
        "tip publishes {tip_frames} frames but the active segment contains only {segment_frames}; \
         published frames are missing"
    )]
    TipFrameCountMismatch {
        tip_frames: u64,
        segment_frames: u64,
    },
    #[error("tip {tip:?} cannot count another frame containing {rows} rows")]
    TipOverflow { tip: Tip, rows: u64 },
    #[error("flush must publish the durable frame's pending tip {tip:?} before accepting rows")]
    TipPublicationPending { tip: Tip },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SegmentSequence(u64);

/// One exclusively owned appender for all sealing keys in a space.
///
/// The caller serializes segment and tip writers across handles and processes,
/// and supplies paths belonging to `space`. Each key has its own partial frame;
/// rows under different keys never share a frame. Rows retain arrival order
/// within each key. Full frames publish immediately; `flush` seals every partial
/// frame, including short frames, in order of their first staged row.
///
/// The tip advances only after a frame is sealed and its append is synced.
/// A failed seal retains staged rows. A frame-filling push is accepted only
/// after sealing succeeds, so retrying a seal refusal cannot duplicate its row.
/// A failed tip publication retains the durable frame's placements; `flush`
/// retries publication without another seal or append. New pushes are refused
/// until that publication succeeds. Placements from earlier frames in a failed
/// flush remain available through the next successful push or flush.
///
/// Appends extend the segment named by the tip. Segments below it are closed
/// and published in full. No segment rotation policy is imposed.
///
/// ```
/// use brain_core::VECTOR_DIM;
/// use brain_storage::frames::pipeline::{FrameAppender, FrameSealer, PipelineError};
/// use brain_storage::frames::writer::FrameKey;
/// use brain_storage::layout::SpacePaths;
///
/// # fn append<S: FrameSealer>(
/// #     paths: SpacePaths, key: FrameKey, sealer: &S,
/// # ) -> Result<(), PipelineError> {
/// let mut appender = FrameAppender::open(paths, key.space, "memory_embedding")?;
/// appender.push(sealer, key, 42, [0.0; VECTOR_DIM])?;
/// let placements = appender.flush(sealer)?;
/// assert_eq!(placements[0].key, key);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct FrameAppender {
    paths: SpacePaths,
    segment: VectorSegment,
    writers: Vec<FrameWriter>,
    space: SpaceId,
    class: String,
    tip: Tip,
    pending_tip: Option<Tip>,
    placements: Vec<Placement>,
    sequence: SegmentSequence,
}

impl FrameAppender {
    /// Open a space's appender for `class`, resuming its published active segment.
    ///
    /// Segments above the tip's sequence are unpublished and retired. Only the
    /// active segment's unpublished tail is truncated and synced; preceding
    /// segments are closed and preserved in full. A missing active segment or
    /// missing published frame is refused. A new space starts at sequence zero.
    pub fn open(
        paths: SpacePaths,
        space: SpaceId,
        class: impl Into<String>,
    ) -> Result<Self, PipelineError> {
        let tip = read_tip(&paths)?;
        let sequences = segment_sequences(&paths)?;
        let sequence = SegmentSequence(tip.sequence);
        let highest = sequences.last().map(|sequence| sequence.0);
        let new_space = sequences.is_empty() && tip == Tip::empty();
        if !new_space && !sequences.contains(&sequence) {
            return Err(PipelineError::MissingActiveSegment {
                sequence: tip.sequence,
                highest,
            });
        }
        for unpublished in sequences.iter().filter(|candidate| **candidate > sequence) {
            VectorSegment::retire(&paths, space, unpublished.0)?;
        }
        let mut segment = VectorSegment::open(&paths, space, sequence.0)?;
        let segment_frames = segment.frame_count();
        if segment_frames < tip.frames {
            return Err(PipelineError::TipFrameCountMismatch {
                tip_frames: tip.frames,
                segment_frames,
            });
        }
        if segment_frames > tip.frames {
            truncate_unpublished_frames(&paths, sequence, &segment, tip.frames)?;
            segment = VectorSegment::open(&paths, space, sequence.0)?;
        }
        Ok(Self {
            paths,
            segment,
            writers: Vec::new(),
            space,
            class: class.into(),
            tip,
            pending_tip: None,
            placements: Vec::new(),
            sequence,
        })
    }

    /// Stage a row under its sealing key, returning any newly published placements.
    ///
    /// A key from another space is refused. Filling a key's buffer seals only
    /// that key's frame. A seal refusal does not accept the offered row. An
    /// append failure can require recovery. Rows left staged are not durable;
    /// flush to seal and sync them. A tip publication failure accepts the row into
    /// a durable frame; retry `flush` before offering another row.
    pub fn push<S: FrameSealer>(
        &mut self,
        sealer: &S,
        key: FrameKey,
        row_id: u128,
        vector: [f32; VECTOR_DIM],
    ) -> Result<Vec<Placement>, PipelineError> {
        if key.space != self.space {
            return Err(PipelineError::ForeignSpace {
                expected: self.space,
                found: key,
            });
        }
        if let Some(tip) = self.pending_tip {
            return Err(PipelineError::TipPublicationPending { tip });
        }
        let index = self.writers.iter().position(|writer| writer.key() == key);
        let index = index.unwrap_or_else(|| {
            self.writers.push(FrameWriter::new(key));
            self.writers.len() - 1
        });
        if self.writers[index].len() + 1 < FRAME_MAX_ROWS {
            self.writers[index].push(key, row_id, vector)?;
        } else {
            self.seal_staged(sealer, index, Some((row_id, vector)))?;
            self.publish_tip()?;
        }
        Ok(std::mem::take(&mut self.placements))
    }

    /// Seal every partial frame and return all newly published placements.
    ///
    /// Short frames are legal. An idle flush changes nothing. A failed seal
    /// retains that key's rows and all remaining partial frames. Placements for
    /// frames already appended are retained across failures. A failed tip
    /// publication is retried before sealing another frame.
    pub fn flush<S: FrameSealer>(&mut self, sealer: &S) -> Result<Vec<Placement>, PipelineError> {
        self.publish_tip()?;
        while !self.writers.is_empty() {
            self.seal_staged(sealer, 0, None)?;
            self.publish_tip()?;
        }
        Ok(std::mem::take(&mut self.placements))
    }

    /// The published tip, counting only frames already sealed and synced.
    #[must_use]
    pub fn tip(&self) -> Tip {
        self.tip
    }

    /// Whether this appender may extend the segment without reopening: no row
    /// is staged, no tip awaits publication, and the space's published tip is
    /// still the one this appender resumed or published. Reads only the tip.
    pub fn holds_published_tip(&self) -> Result<bool, PipelineError> {
        Ok(self.pending_tip.is_none()
            && self.writers.is_empty()
            && read_tip(&self.paths)? == self.tip)
    }

    /// Rows staged across all keys but not yet in any durable frame.
    ///
    /// Staged rows are not durable until a flush seals and syncs them. Rows
    /// awaiting tip publication are already in a durable frame and are excluded.
    #[must_use]
    pub fn staged(&self) -> usize {
        self.writers.iter().map(FrameWriter::len).sum()
    }

    fn publish_tip(&mut self) -> Result<(), PipelineError> {
        if let Some(tip) = self.pending_tip {
            write_tip(&self.paths, tip)?;
            self.tip = tip;
            self.pending_tip = None;
        }
        Ok(())
    }

    fn seal_staged<S: FrameSealer>(
        &mut self,
        sealer: &S,
        index: usize,
        additional: Option<(u128, [f32; VECTOR_DIM])>,
    ) -> Result<(), PipelineError> {
        let mut writer = self.writers[index].clone();
        if let Some((row_id, vector)) = additional {
            writer.push(writer.key(), row_id, vector)?;
        }
        let body = writer.take_body()?.expect("staged frames contain rows");
        let rows = body.rows() as u64;
        let overflow = || PipelineError::TipOverflow {
            tip: self.tip,
            rows,
        };
        let tip = Tip {
            sequence: self.tip.sequence,
            frames: self.tip.frames.checked_add(1).ok_or_else(overflow)?,
            rows: self.tip.rows.checked_add(rows).ok_or_else(overflow)?,
        };
        let binding = FrameBinding {
            segment: self.sequence.0,
            frame_index: self.segment.frame_count(),
            class: &self.class,
        };
        let (nonce, sealed) = sealer.seal(body.key, binding, &body.body)?;
        let frame_offset = self.segment.append_sealed(&nonce, &sealed)?;
        self.writers.remove(index);
        self.placements.extend(
            (0u16..)
                .zip(body.row_ids)
                .map(|(row_index, row_id)| Placement {
                    key: body.key,
                    row_id,
                    segment: self.sequence.0,
                    frame_offset,
                    row_index,
                }),
        );
        self.pending_tip = Some(tip);
        Ok(())
    }
}

fn truncate_unpublished_frames(
    paths: &SpacePaths,
    sequence: SegmentSequence,
    segment: &VectorSegment,
    published_frames: u64,
) -> Result<(), PipelineError> {
    let mut published_end = SEGMENT_HEADER_BYTES as u64;
    for _ in 0..published_frames {
        let (_, sealed) = segment.read_at(published_end)?;
        published_end = published_end
            .checked_add(FRAME_NONCE_BYTES as u64)
            .and_then(|bytes| bytes.checked_add(FRAME_LEN_BYTES as u64))
            .and_then(|bytes| bytes.checked_add(sealed.len() as u64))
            .ok_or(SegmentError::ByteCountOverflow {
                offset: published_end,
                sealed: sealed.len(),
            })?;
    }
    let file = fs::OpenOptions::new()
        .write(true)
        .open(paths.vector_segment(sequence.0))?;
    file.set_len(published_end)?;
    file.sync_all()?;
    Ok(())
}

fn segment_sequences(paths: &SpacePaths) -> Result<Vec<SegmentSequence>, PipelineError> {
    let entries = match fs::read_dir(paths.vectors()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut sequences = Vec::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        // protocol-token: frame file extension
        if path.extension().and_then(|extension| extension.to_str()) != Some("vec") {
            continue;
        }
        let invalid_name = || PipelineError::InvalidSegmentName { path: path.clone() };
        let sequence = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(invalid_name)?
            .parse::<u64>()
            .map_err(|_| invalid_name())?;
        if path != paths.vector_segment(sequence) {
            return Err(invalid_name());
        }
        if !entry.file_type()?.is_file() {
            return Err(PipelineError::InvalidSegmentFile { path });
        }
        sequences.push(SegmentSequence(sequence));
    }
    sequences.sort_unstable();
    Ok(sequences)
}

// Miri cannot fsync a directory, which every segment open does.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::super::format::SEGMENT_HEADER_BYTES;
    use super::super::{decode_body, encode_body, row_ids};
    use super::*;
    use brain_core::{SpaceId, SubjectId};

    const KEY: FrameKey = FrameKey {
        space: SpaceId(uuid::Uuid::from_bytes([1; 16])),
        subject: Some(SubjectId::from_bytes([2; 16])),
    };
    const CLASS: &str = "memory_embedding";
    const NONCE: [u8; FRAME_NONCE_BYTES] = [7; FRAME_NONCE_BYTES];

    /// Identity sealing with a fixed nonce is a test double, not encryption.
    struct IdentitySealer;

    impl FrameSealer for IdentitySealer {
        fn seal(
            &self,
            key: FrameKey,
            binding: FrameBinding<'_>,
            body: &[u8],
        ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
            assert_eq!(key, KEY);
            assert_eq!(binding.class, CLASS);
            Ok((NONCE, body.to_vec()))
        }
    }

    struct RefusingSealer;

    impl FrameSealer for RefusingSealer {
        fn seal(
            &self,
            key: FrameKey,
            _binding: FrameBinding<'_>,
            _body: &[u8],
        ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
            Err(PipelineError::Seal {
                key,
                source: Box::new(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "seal refused",
                )),
            })
        }
    }

    fn space(root: &std::path::Path) -> SpacePaths {
        SpacePaths::at(root, KEY.space)
    }

    fn assert_placements(paths: &SpacePaths, placements: &[Placement]) {
        for placement in placements {
            let segment = VectorSegment::open(paths, KEY.space, placement.segment).unwrap();
            let (nonce, body) = segment.read_at(placement.frame_offset).unwrap();
            assert_eq!(nonce, NONCE);
            let ids = row_ids(&body).unwrap();
            assert_eq!(ids[usize::from(placement.row_index)], placement.row_id);
        }
    }

    struct OracleFrame {
        key: FrameKey,
        aad: Vec<u8>,
        body: Vec<u8>,
    }

    /// An authenticated-seal oracle that checks the supplied associated data.
    #[derive(Default)]
    struct BindingSealer {
        frames: std::cell::RefCell<Vec<OracleFrame>>,
    }

    impl FrameSealer for BindingSealer {
        fn seal(
            &self,
            key: FrameKey,
            binding: FrameBinding<'_>,
            body: &[u8],
        ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
            let mut frames = self.frames.borrow_mut();
            let token = (frames.len() as u64).to_le_bytes().to_vec();
            frames.push(OracleFrame {
                key,
                aad: binding.associated_data(),
                body: body.to_vec(),
            });
            Ok((NONCE, token))
        }
    }

    impl FrameOpener for BindingSealer {
        fn open(
            &self,
            key: FrameKey,
            binding: FrameBinding<'_>,
            nonce: &[u8; FRAME_NONCE_BYTES],
            sealed: &[u8],
        ) -> Result<Vec<u8>, PipelineError> {
            let frames = self.frames.borrow();
            for (index, frame) in frames.iter().enumerate() {
                if sealed == (index as u64).to_le_bytes()
                    && *nonce == NONCE
                    && key == frame.key
                    && binding.associated_data() == frame.aad
                {
                    return Ok(frame.body.clone());
                }
            }
            Err(PipelineError::Open {
                key,
                source: Box::new(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "frame authentication refused",
                )),
            })
        }

        fn open_row(
            &self,
            key: FrameKey,
            _binding: FrameBinding<'_>,
            _head: FrameHead<'_>,
            _row_index: u16,
            _record: &mut [u8; ROW_RECORD_BYTES],
            _out: &mut [f32; VECTOR_DIM],
        ) -> Result<u128, PipelineError> {
            Err(PipelineError::Open {
                key,
                source: Box::new(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "frame oracle requires a whole frame token",
                )),
            })
        }
    }

    #[test]
    fn several_keys_share_one_segment_and_tip_without_sharing_frames() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let other = FrameKey {
            subject: Some(SubjectId::from_bytes([3; 16])),
            ..KEY
        };
        let space_key = FrameKey {
            subject: None,
            ..KEY
        };
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        for key in [KEY, other, space_key] {
            assert!(appender
                .push(&sealer, key, 1, [1.0; VECTOR_DIM])
                .unwrap()
                .is_empty());
        }
        assert_eq!(appender.staged(), 3);
        assert_eq!(appender.tip(), Tip::empty());
        for row_id in 2..FRAME_MAX_ROWS as u128 {
            assert!(appender
                .push(&sealer, other, row_id, [2.0; VECTOR_DIM])
                .unwrap()
                .is_empty());
        }
        let full = appender
            .push(&sealer, other, 256, [2.0; VECTOR_DIM])
            .unwrap();
        assert_eq!(full.len(), FRAME_MAX_ROWS);
        assert!(full.iter().all(|placement| placement.key == other));
        assert_eq!(appender.staged(), 2);
        assert_eq!(
            appender.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 256
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), appender.tip());
        appender.push(&sealer, KEY, 2, [3.0; VECTOR_DIM]).unwrap();
        appender
            .push(&sealer, space_key, 2, [4.0; VECTOR_DIM])
            .unwrap();
        let short = appender.flush(&sealer).unwrap();
        assert_eq!(
            short.iter().map(|p| p.key).collect::<Vec<_>>(),
            vec![KEY, KEY, space_key, space_key]
        );
        assert_eq!(
            short.iter().map(|p| p.row_id).collect::<Vec<_>>(),
            vec![1, 2, 1, 2]
        );
        assert_eq!(
            appender.tip(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 260
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), appender.tip());
        assert_eq!(appender.staged(), 0);
        assert_eq!(appender.segment.frame_count(), 3);
        assert!(appender.flush(&RefusingSealer).unwrap().is_empty());
        for (index, frame) in [&full[..], &short[..2], &short[2..]]
            .into_iter()
            .enumerate()
        {
            let first = frame[0];
            assert!(frame.iter().all(|p| p.key == first.key
                && p.segment == 0
                && p.frame_offset == first.frame_offset));
            let body = open_frame(
                &appender.segment,
                &sealer,
                first.key,
                first.frame_offset,
                CLASS,
            )
            .unwrap();
            assert_eq!(
                row_ids(&body).unwrap(),
                frame.iter().map(|p| p.row_id).collect::<Vec<_>>()
            );
            assert_eq!(
                appender.segment.frame_index_at(first.frame_offset).unwrap(),
                index as u64
            );
            for wrong_key in [KEY, other, space_key]
                .into_iter()
                .filter(|key| *key != first.key)
            {
                assert!(matches!(
                    open_frame(
                        &appender.segment,
                        &sealer,
                        wrong_key,
                        first.frame_offset,
                        CLASS
                    ),
                    Err(PipelineError::Open { .. })
                ));
            }
        }
    }

    #[test]
    fn a_later_key_seal_refusal_retains_earlier_placements_and_remaining_rows() {
        struct RefuseKey<'a> {
            sealer: &'a BindingSealer,
            key: FrameKey,
        }
        impl FrameSealer for RefuseKey<'_> {
            fn seal(
                &self,
                key: FrameKey,
                binding: FrameBinding<'_>,
                body: &[u8],
            ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
                if key == self.key {
                    RefusingSealer.seal(key, binding, body)
                } else {
                    self.sealer.seal(key, binding, body)
                }
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let other = FrameKey {
            subject: None,
            ..KEY
        };
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        appender.push(&sealer, KEY, 1, [1.0; VECTOR_DIM]).unwrap();
        appender.push(&sealer, other, 2, [2.0; VECTOR_DIM]).unwrap();
        let refusing = RefuseKey {
            sealer: &sealer,
            key: other,
        };
        assert!(matches!(
            appender.flush(&refusing),
            Err(PipelineError::Seal { .. })
        ));
        assert_eq!(
            appender.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 1
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), appender.tip());
        assert_eq!(appender.staged(), 1);
        assert_eq!(appender.segment.frame_count(), 1);
        let placements = appender.flush(&sealer).unwrap();
        assert_eq!(
            placements.iter().map(|p| p.row_id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(
            placements.iter().map(|p| p.key).collect::<Vec<_>>(),
            vec![KEY, other]
        );
        assert_eq!(
            appender.tip(),
            Tip {
                sequence: 0,
                frames: 2,
                rows: 2
            }
        );
        assert_eq!(appender.segment.frame_count(), 2);
        assert_eq!(sealer.frames.borrow().len(), 2);
        assert!(appender.flush(&sealer).unwrap().is_empty());
    }

    #[test]
    fn foreign_space_refusal_keeps_every_keys_partial_frame_and_tip() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        appender.push(&sealer, KEY, 1, [1.0; VECTOR_DIM]).unwrap();
        let other = FrameKey {
            subject: None,
            ..KEY
        };
        appender.push(&sealer, other, 2, [2.0; VECTOR_DIM]).unwrap();
        let foreign = FrameKey {
            space: SpaceId(uuid::Uuid::from_bytes([9; 16])),
            ..KEY
        };
        assert!(
            matches!(appender.push(&sealer, foreign, 3, [3.0; VECTOR_DIM]),
            Err(PipelineError::ForeignSpace { expected, found })
                if expected == KEY.space && found == foreign)
        );
        assert_eq!(appender.tip(), Tip::empty());
        assert_eq!(appender.staged(), 2);
        assert_eq!(appender.segment.frame_count(), 0);
        assert_eq!(appender.flush(&sealer).unwrap().len(), 2);
    }

    #[test]
    fn failed_tip_publication_preserves_other_keys_and_never_appends_twice() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let other = FrameKey {
            subject: None,
            ..KEY
        };
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        appender.push(&sealer, KEY, 1, [1.0; VECTOR_DIM]).unwrap();
        appender.push(&sealer, other, 2, [2.0; VECTOR_DIM]).unwrap();
        fs::create_dir(paths.tip()).unwrap();
        for _ in 0..2 {
            assert!(matches!(
                appender.flush(&sealer),
                Err(PipelineError::Segment(SegmentError::Io(_)))
            ));
            assert_eq!(appender.tip(), Tip::empty());
            assert_eq!(appender.segment.frame_count(), 1);
            assert_eq!(appender.staged(), 1);
            assert_eq!(sealer.frames.borrow().len(), 1);
        }
        assert!(matches!(
            appender.push(&sealer, other, 3, [3.0; VECTOR_DIM]),
            Err(PipelineError::TipPublicationPending { .. })
        ));
        fs::remove_dir(paths.tip()).unwrap();
        let placements = appender.flush(&sealer).unwrap();
        assert_eq!(
            placements.iter().map(|p| p.row_id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(
            placements.iter().map(|p| p.key).collect::<Vec<_>>(),
            vec![KEY, other]
        );
        assert_eq!(
            appender.tip(),
            Tip {
                sequence: 0,
                frames: 2,
                rows: 2
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), appender.tip());
        assert_eq!(appender.segment.frame_count(), 2);
        assert_eq!(appender.staged(), 0);
        assert_eq!(sealer.frames.borrow().len(), 2);
    }

    #[test]
    fn indexed_reader_pipeline_preserves_key_position_and_class_authentication() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        appender.push(&sealer, KEY, 42, [4.2; VECTOR_DIM]).unwrap();
        let original = appender.flush(&sealer).unwrap()[0];
        let mut context = SegmentReadContext::new(64);
        let body = open_frame_with_context(
            &mut context,
            &paths,
            &sealer,
            KEY,
            original.segment,
            original.frame_offset,
            CLASS,
        )
        .unwrap();
        assert_eq!(decode_body(&body).unwrap(), vec![(42, [4.2; VECTOR_DIM])]);
        let wrong_subject = FrameKey {
            subject: Some(SubjectId::from_bytes([8; 16])),
            ..KEY
        };
        for (key, class) in [(wrong_subject, CLASS), (KEY, "memory_text")] {
            assert!(matches!(
                open_frame_with_context(
                    &mut context,
                    &paths,
                    &sealer,
                    key,
                    original.segment,
                    original.frame_offset,
                    class
                ),
                Err(PipelineError::Open { .. })
            ));
        }
        let (nonce, sealed) = appender.segment.read_at(original.frame_offset).unwrap();
        let moved = appender.segment.append_sealed(&nonce, &sealed).unwrap();
        assert!(matches!(
            open_frame_with_context(
                &mut context,
                &paths,
                &sealer,
                KEY,
                original.segment,
                moved,
                CLASS
            ),
            Err(PipelineError::Open { .. })
        ));
        let mut other_segment = VectorSegment::open(&paths, KEY.space, 7).unwrap();
        let relocated = other_segment.append_sealed(&nonce, &sealed).unwrap();
        assert!(matches!(
            open_frame_with_context(&mut context, &paths, &sealer, KEY, 7, relocated, CLASS),
            Err(PipelineError::Open { .. })
        ));
        assert_eq!(
            open_frame_with_context(
                &mut context,
                &paths,
                &sealer,
                KEY,
                original.segment,
                original.frame_offset,
                CLASS
            )
            .unwrap(),
            body
        );
    }

    #[test]
    fn moving_a_sealed_frame_to_another_position_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        appender.push(&sealer, KEY, 42, [4.2; VECTOR_DIM]).unwrap();
        let original = appender.flush(&sealer).unwrap()[0];
        let body = open_frame(
            &appender.segment,
            &sealer,
            KEY,
            original.frame_offset,
            CLASS,
        )
        .unwrap();
        assert_eq!(decode_body(&body).unwrap(), vec![(42, [4.2; VECTOR_DIM])]);
        let (nonce, sealed) = appender.segment.read_at(original.frame_offset).unwrap();
        let moved_offset = appender.segment.append_sealed(&nonce, &sealed).unwrap();
        assert_ne!(moved_offset, original.frame_offset);
        assert_eq!(appender.segment.frame_index_at(moved_offset).unwrap(), 1);
        assert!(matches!(
            open_frame(&appender.segment, &sealer, KEY, moved_offset, CLASS),
            Err(PipelineError::Open { .. })
        ));
        let mut other_segment = VectorSegment::open(&paths, KEY.space, 1).unwrap();
        let other_offset = other_segment.append_sealed(&nonce, &sealed).unwrap();
        assert_eq!(other_segment.frame_index_at(other_offset).unwrap(), 0);
        assert!(matches!(
            open_frame(&other_segment, &sealer, KEY, other_offset, CLASS),
            Err(PipelineError::Open { .. })
        ));
        assert!(matches!(
            open_frame(
                &appender.segment,
                &sealer,
                KEY,
                original.frame_offset,
                "memory_text"
            ),
            Err(PipelineError::Open { .. })
        ));
        assert_eq!(
            open_frame(
                &appender.segment,
                &sealer,
                KEY,
                original.frame_offset,
                CLASS
            )
            .unwrap(),
            body
        );
    }

    #[test]
    fn resumed_binding_uses_the_segment_local_index() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let body = encode_body(&[(1, [1.0; VECTOR_DIM])]).unwrap();
        for sequence in [0, 7] {
            let binding = FrameBinding {
                segment: sequence,
                frame_index: 0,
                class: CLASS,
            };
            let (nonce, sealed) = sealer.seal(KEY, binding, &body).unwrap();
            let mut segment = VectorSegment::open(&paths, KEY.space, sequence).unwrap();
            segment.append_sealed(&nonce, &sealed).unwrap();
        }
        write_tip(
            &paths,
            Tip {
                sequence: 7,
                frames: 1,
                rows: 1,
            },
        )
        .unwrap();
        for index in [1, 2] {
            let mut appender = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            appender.push(&sealer, KEY, 42, [4.2; VECTOR_DIM]).unwrap();
            let placement = appender.flush(&sealer).unwrap()[0];
            assert_eq!(placement.segment, 7);
            let binding = FrameBinding {
                segment: 7,
                frame_index: index,
                class: CLASS,
            };
            assert_eq!(
                sealer.frames.borrow().last().unwrap().aad,
                binding.associated_data()
            );
            let opened = open_frame(
                &appender.segment,
                &sealer,
                KEY,
                placement.frame_offset,
                CLASS,
            )
            .unwrap();
            assert_eq!(row_ids(&opened).unwrap(), vec![42]);
            assert_eq!(
                appender.tip(),
                Tip {
                    sequence: 7,
                    frames: index + 1,
                    rows: index + 1
                }
            );
        }
    }

    #[test]
    fn associated_data_encoding_covers_segment_index_and_class() {
        let binding = FrameBinding {
            segment: 7,
            frame_index: 11,
            class: CLASS,
        };
        let mut expected = b"brain:vector-frame\0".to_vec();
        expected.extend_from_slice(&7u64.to_le_bytes());
        expected.extend_from_slice(&11u64.to_le_bytes());
        expected.extend_from_slice(CLASS.as_bytes());
        assert_eq!(binding.associated_data(), expected);
        for other in [
            FrameBinding {
                segment: 8,
                ..binding
            },
            FrameBinding {
                frame_index: 12,
                ..binding
            },
            FrameBinding {
                class: "memory_text",
                ..binding
            },
        ] {
            assert_ne!(binding.associated_data(), other.associated_data());
        }
    }

    #[test]
    fn filling_a_frame_publishes_all_rows_at_one_offset() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 0);
        assert_eq!(pipeline.flush(&RefusingSealer).unwrap(), Vec::new());
        assert!(!paths.tip().exists());

        for row_id in 0..FRAME_MAX_ROWS.saturating_sub(1) {
            let placements = pipeline
                .push(
                    &RefusingSealer,
                    KEY,
                    row_id as u128,
                    [row_id as f32; VECTOR_DIM],
                )
                .unwrap();
            assert_eq!(placements, Vec::new());
            assert_eq!(pipeline.staged(), row_id.saturating_add(1));
            assert_eq!(pipeline.tip(), Tip::empty());
            assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
            assert_eq!(pipeline.segment.frame_count(), 0);
        }
        let last = FRAME_MAX_ROWS.saturating_sub(1);
        let placements = pipeline
            .push(
                &IdentitySealer,
                KEY,
                last as u128,
                [last as f32; VECTOR_DIM],
            )
            .unwrap();
        assert_eq!(placements.len(), FRAME_MAX_ROWS);
        for (index, placement) in placements.iter().enumerate() {
            assert_eq!(
                *placement,
                Placement {
                    key: KEY,
                    row_id: index as u128,
                    segment: 0,
                    frame_offset: SEGMENT_HEADER_BYTES as u64,
                    row_index: index as u16,
                }
            );
        }
        assert_eq!(pipeline.staged(), 0);
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 256
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.segment.frame_count(), 1);
        assert_placements(&paths, &placements);
    }

    #[test]
    fn partial_flush_publishes_once_and_reopen_continues_the_segment() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        for row_id in [90, 3, 90] {
            assert_eq!(
                pipeline
                    .push(&IdentitySealer, KEY, row_id, [2.0; VECTOR_DIM])
                    .unwrap(),
                Vec::new()
            );
        }
        let first = pipeline.flush(&IdentitySealer).unwrap();
        assert_eq!(
            first
                .iter()
                .map(|placement| placement.row_id)
                .collect::<Vec<_>>(),
            vec![90, 3, 90]
        );
        assert_eq!(
            first
                .iter()
                .map(|placement| placement.row_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 3
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.staged(), 0);
        let append_offset = pipeline.segment.bytes();
        assert_eq!(pipeline.flush(&RefusingSealer).unwrap(), Vec::new());
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 3
            }
        );
        assert_eq!(pipeline.segment.bytes(), append_offset);
        let segment_bytes = fs::read(paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();
        drop(pipeline);

        let mut reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(
            reopened.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 3
            }
        );
        assert_eq!(reopened.staged(), 0);
        assert_eq!(reopened.segment.frame_count(), 1);
        assert_eq!(reopened.segment.bytes(), append_offset);
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), segment_bytes);
        assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
        assert_eq!(
            reopened
                .push(&IdentitySealer, KEY, 1, [-1.0; VECTOR_DIM])
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            reopened.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 3
            }
        );
        let second = reopened.flush(&IdentitySealer).unwrap();
        assert_eq!(
            second,
            vec![Placement {
                key: KEY,
                row_id: 1,
                segment: 0,
                frame_offset: append_offset,
                row_index: 0,
            }]
        );
        assert!(append_offset > 0);
        assert_eq!(
            reopened.tip(),
            Tip {
                sequence: 0,
                frames: 2,
                rows: 4
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), reopened.tip());
        assert_eq!(reopened.segment.frame_count(), 2);
        assert_placements(&paths, &first);
        assert_placements(&paths, &second);
    }

    #[test]
    fn several_full_and_partial_frames_count_every_pushed_row() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        let mut placements = Vec::new();
        for row_id in 0..519u128 {
            placements.extend(
                pipeline
                    .push(&IdentitySealer, KEY, row_id, [0.5; VECTOR_DIM])
                    .unwrap(),
            );
        }
        assert_eq!(placements.len(), 512);
        assert_eq!(pipeline.staged(), 7);
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 2,
                rows: 512
            }
        );
        placements.extend(pipeline.flush(&IdentitySealer).unwrap());
        assert_eq!(placements.len(), 519);
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 519
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.staged(), 0);
        for (index, placement) in placements.iter().enumerate() {
            assert_eq!(placement.row_id, index as u128);
        }
        for frame in placements.chunks(FRAME_MAX_ROWS) {
            for (index, placement) in frame.iter().enumerate() {
                assert_eq!(placement.row_index, index as u16);
            }
        }
        assert_placements(&paths, &placements);
    }

    #[test]
    fn refused_seals_preserve_partial_rows_and_the_published_tip() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        pipeline
            .push(&IdentitySealer, KEY, 8, [8.0; VECTOR_DIM])
            .unwrap();
        pipeline.flush(&IdentitySealer).unwrap();
        pipeline
            .push(&IdentitySealer, KEY, 9, [9.0; VECTOR_DIM])
            .unwrap();
        pipeline
            .push(&IdentitySealer, KEY, 2, [-2.0; VECTOR_DIM])
            .unwrap();
        let tip = pipeline.tip();
        let bytes = pipeline.segment.bytes();
        for _ in 0..2 {
            assert!(matches!(
                pipeline.flush(&RefusingSealer),
                Err(PipelineError::Seal { key: KEY, .. })
            ));
            assert_eq!(pipeline.tip(), tip);
            assert_eq!(pipeline.staged(), 2);
            assert_eq!(read_tip(&paths).unwrap(), tip);
            assert_eq!(pipeline.segment.bytes(), bytes);
        }
        let placements = pipeline.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements
                .iter()
                .map(|placement| placement.row_id)
                .collect::<Vec<_>>(),
            vec![9, 2]
        );
        let (_, body) = pipeline
            .segment
            .read_at(placements[0].frame_offset)
            .unwrap();
        assert_eq!(
            decode_body(&body).unwrap(),
            vec![(9, [9.0; VECTOR_DIM]), (2, [-2.0; VECTOR_DIM])]
        );
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 2,
                rows: 3
            }
        );
        assert_eq!(pipeline.staged(), 0);
    }

    #[test]
    fn refused_frame_filling_push_can_be_retried_without_losing_or_duplicating_rows() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        for row_id in 0..255u128 {
            pipeline
                .push(&IdentitySealer, KEY, row_id, [1.0; VECTOR_DIM])
                .unwrap();
        }
        assert!(matches!(
            pipeline.push(&RefusingSealer, KEY, 255, [2.0; VECTOR_DIM]),
            Err(PipelineError::Seal { .. })
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert_eq!(pipeline.staged(), 255);
        assert_eq!(pipeline.segment.bytes(), SEGMENT_HEADER_BYTES as u64);
        let placements = pipeline
            .push(&IdentitySealer, KEY, 255, [2.0; VECTOR_DIM])
            .unwrap();
        assert_eq!(placements.len(), 256);
        assert_eq!(
            placements
                .iter()
                .filter(|placement| placement.row_id == 255)
                .count(),
            1
        );
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 256
            }
        );
        assert_eq!(pipeline.staged(), 0);
        assert_placements(&paths, &placements);
    }

    #[test]
    fn sealing_precedes_appending_and_tip_publication() {
        struct ObservingSealer {
            paths: SpacePaths,
            tip: Tip,
            bytes: u64,
        }
        impl FrameSealer for ObservingSealer {
            fn seal(
                &self,
                key: FrameKey,
                binding: FrameBinding<'_>,
                body: &[u8],
            ) -> Result<([u8; FRAME_NONCE_BYTES], Vec<u8>), PipelineError> {
                assert_eq!(read_tip(&self.paths).unwrap(), self.tip);
                assert_eq!(
                    fs::metadata(self.paths.vector_segment(0)).unwrap().len(),
                    self.bytes
                );
                IdentitySealer.seal(key, binding, body)
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        for row_id in [7, 4] {
            let sealer = ObservingSealer {
                paths: paths.clone(),
                tip: pipeline.tip(),
                bytes: pipeline.segment.bytes(),
            };
            pipeline
                .push(&sealer, KEY, row_id, [1.0; VECTOR_DIM])
                .unwrap();
            let placements = pipeline.flush(&sealer).unwrap();
            assert_eq!(placements.len(), 1);
            assert_placements(&paths, &placements);
            assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        }
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 2,
                rows: 2
            }
        );
    }

    #[test]
    fn failed_tip_publication_retries_after_the_durable_append_without_appending_twice() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        pipeline
            .push(&IdentitySealer, KEY, 42, [4.2; VECTOR_DIM])
            .unwrap();
        fs::create_dir(paths.tip()).unwrap();
        assert!(matches!(
            pipeline.flush(&IdentitySealer),
            Err(PipelineError::Segment(SegmentError::Io(_)))
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 0);
        let durable = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        assert_eq!(durable.frame_count(), 1);
        assert_eq!(
            row_ids(&durable.read_at(SEGMENT_HEADER_BYTES as u64).unwrap().1).unwrap(),
            vec![42]
        );
        let bytes = durable.bytes();
        assert!(matches!(
            pipeline.push(&IdentitySealer, KEY, 99, [9.9; VECTOR_DIM]),
            Err(PipelineError::TipPublicationPending {
                tip: Tip {
                    sequence: 0,
                    frames: 1,
                    rows: 1
                }
            })
        ));
        fs::remove_dir(paths.tip()).unwrap();
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        let placements = pipeline.flush(&RefusingSealer).unwrap();
        assert_eq!(
            placements,
            vec![Placement {
                key: KEY,
                row_id: 42,
                segment: 0,
                frame_offset: SEGMENT_HEADER_BYTES as u64,
                row_index: 0
            }]
        );
        assert_eq!(pipeline.segment.bytes(), bytes);
        assert_eq!(pipeline.segment.frame_count(), 1);
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 0,
                frames: 1,
                rows: 1
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), pipeline.tip());
        assert_eq!(pipeline.flush(&RefusingSealer).unwrap(), Vec::new());
        assert_placements(&paths, &placements);
    }

    #[test]
    fn unpublished_tail_is_truncated_idempotently_before_the_next_append() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        for row_ids in [vec![90, 3], vec![7]] {
            for row_id in row_ids {
                pipeline
                    .push(&IdentitySealer, KEY, row_id, [row_id as f32; VECTOR_DIM])
                    .unwrap();
            }
            pipeline.flush(&IdentitySealer).unwrap();
        }
        let published_tip = Tip {
            sequence: 0,
            frames: 2,
            rows: 3,
        };
        assert_eq!(pipeline.tip(), published_tip);
        let published_end = pipeline.segment.bytes();
        let published_bytes = fs::read(paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();
        drop(pipeline);

        let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let orphan = encode_body(&[(999, [999.0; VECTOR_DIM])]).unwrap();
        assert_eq!(
            segment.append_sealed(&NONCE, &orphan).unwrap(),
            published_end
        );
        assert_eq!(segment.frame_count(), 3);
        assert!(segment.bytes() > published_end);
        assert_eq!(read_tip(&paths).unwrap(), published_tip);
        drop(segment);

        for _ in 0..2 {
            let reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(reopened.tip(), published_tip);
            assert_eq!(reopened.staged(), 0);
            assert_eq!(reopened.segment.frame_count(), 2);
            assert_eq!(reopened.segment.bytes(), published_end);
            assert_eq!(
                fs::metadata(paths.vector_segment(0)).unwrap().len(),
                published_end
            );
            assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), published_bytes);
            assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
        }

        let mut reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        for (row_id, vector) in [(2, [2.0; VECTOR_DIM]), (1, [-1.0; VECTOR_DIM])] {
            assert_eq!(
                reopened.push(&IdentitySealer, KEY, row_id, vector).unwrap(),
                Vec::new()
            );
        }
        let placements = reopened.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements,
            vec![
                Placement {
                    key: KEY,
                    row_id: 2,
                    segment: 0,
                    frame_offset: published_end,
                    row_index: 0,
                },
                Placement {
                    key: KEY,
                    row_id: 1,
                    segment: 0,
                    frame_offset: published_end,
                    row_index: 1,
                },
            ]
        );
        assert_eq!(
            reopened.tip(),
            Tip {
                sequence: 0,
                frames: 3,
                rows: 5
            }
        );
        assert_eq!(read_tip(&paths).unwrap(), reopened.tip());
        assert_eq!(reopened.segment.frame_count(), 3);
        let frames = reopened.segment.read_all().unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[2].offset, published_end);
        let mut rows = Vec::new();
        for super::super::segment::SegmentFrame {
            nonce,
            sealed: body,
            ..
        } in frames
        {
            assert_eq!(nonce, NONCE);
            rows.extend(decode_body(&body).unwrap());
        }
        assert_eq!(
            rows,
            vec![
                (90, [90.0; VECTOR_DIM]),
                (3, [3.0; VECTOR_DIM]),
                (7, [7.0; VECTOR_DIM]),
                (2, [2.0; VECTOR_DIM]),
                (1, [-1.0; VECTOR_DIM]),
            ]
        );
        assert_placements(&paths, &placements);
    }

    #[test]
    fn an_empty_published_tip_discards_every_unpublished_frame() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let header = fs::read(paths.vector_segment(0)).unwrap();
        segment.append_sealed(&NONCE, b"unpublished seal").unwrap();
        assert_eq!(segment.frame_count(), 1);
        drop(segment);

        let reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        assert_eq!(reopened.tip(), Tip::empty());
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert_eq!(reopened.segment.frame_count(), 0);
        assert_eq!(reopened.segment.bytes(), SEGMENT_HEADER_BYTES as u64);
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), header);
        assert!(!paths.tip().exists());
    }

    #[test]
    fn a_tip_publishing_more_frames_than_the_segment_holds_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, KEY.space, 0).unwrap();
        let body = encode_body(&[(7, [7.0; VECTOR_DIM])]).unwrap();
        segment.append_sealed(&NONCE, &body).unwrap();
        drop(segment);
        let tip = Tip {
            sequence: 0,
            frames: 2,
            rows: 3,
        };
        write_tip(&paths, tip).unwrap();
        let segment_bytes = fs::read(paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();

        assert!(matches!(
            FrameAppender::open(paths.clone(), KEY.space, CLASS),
            Err(PipelineError::TipFrameCountMismatch {
                tip_frames: 2,
                segment_frames: 1,
            })
        ));
        assert_eq!(read_tip(&paths).unwrap(), tip);
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), segment_bytes);
        assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
    }

    #[test]
    fn recovery_retires_unpublished_higher_segments_and_resumes_the_active_one() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let body = encode_body(&[(7, [7.0; VECTOR_DIM])]).unwrap();
        let mut segment = VectorSegment::open(&paths, KEY.space, 7).unwrap();
        segment.append_sealed(&NONCE, &body).unwrap();
        let published_end = segment.bytes();
        let published_bytes = fs::read(paths.vector_segment(7)).unwrap();
        segment.append_sealed(&NONCE, b"unpublished seal").unwrap();
        drop(segment);
        for sequence in [9_999_999_999, 10_000_000_000] {
            let mut segment = VectorSegment::open(&paths, KEY.space, sequence).unwrap();
            segment.append_sealed(&NONCE, b"unpublished seal").unwrap();
        }
        let tip = Tip {
            sequence: 7,
            frames: 1,
            rows: 1,
        };
        write_tip(&paths, tip).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();

        for _ in 0..2 {
            let reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
            assert_eq!(reopened.tip(), tip);
            assert_eq!(reopened.segment.frame_count(), 1);
            assert_eq!(fs::read(paths.vector_segment(7)).unwrap(), published_bytes);
            assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
            for sequence in [9_999_999_999, 10_000_000_000] {
                assert!(!paths.vector_segment(sequence).exists());
            }
        }
        let mut reopened = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        reopened
            .push(&IdentitySealer, KEY, 3, [3.0; VECTOR_DIM])
            .unwrap();
        let placements = reopened.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements,
            vec![Placement {
                key: KEY,
                row_id: 3,
                segment: 7,
                frame_offset: published_end,
                row_index: 0,
            }]
        );
        assert_eq!(reopened.tip(), tip.appended(1));
        assert_eq!(read_tip(&paths).unwrap(), reopened.tip());
        assert_placements(&paths, &placements);
    }

    #[test]
    fn a_tip_above_the_highest_segment_names_the_missing_sequence() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut segment = VectorSegment::open(&paths, KEY.space, 7).unwrap();
        segment.append_sealed(&NONCE, b"published seal").unwrap();
        drop(segment);
        let tip = Tip {
            sequence: 8,
            frames: 1,
            rows: 1,
        };
        write_tip(&paths, tip).unwrap();
        let segment_bytes = fs::read(paths.vector_segment(7)).unwrap();
        let tip_bytes = fs::read(paths.tip()).unwrap();

        let error = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap_err();
        assert!(error.to_string().contains("missing active segment 8"));
        assert!(matches!(
            error,
            PipelineError::MissingActiveSegment {
                sequence: 8,
                highest: Some(7),
            }
        ));
        assert!(!paths.vector_segment(8).exists());
        assert_eq!(fs::read(paths.vector_segment(7)).unwrap(), segment_bytes);
        assert_eq!(fs::read(paths.tip()).unwrap(), tip_bytes);
    }

    #[test]
    fn a_missing_active_segment_below_the_highest_is_not_recreated() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        for sequence in [0, 9] {
            VectorSegment::open(&paths, KEY.space, sequence).unwrap();
        }
        let tip = Tip {
            sequence: 7,
            frames: 1,
            rows: 1,
        };
        write_tip(&paths, tip).unwrap();
        assert!(matches!(
            FrameAppender::open(paths.clone(), KEY.space, CLASS),
            Err(PipelineError::MissingActiveSegment {
                sequence: 7,
                highest: Some(9)
            })
        ));
        assert!(!paths.vector_segment(7).exists());
        assert!(paths.vector_segment(9).exists());
        assert_eq!(read_tip(&paths).unwrap(), tip);
    }

    #[test]
    fn append_refusal_preserves_the_tip_and_staged_rows() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        pipeline
            .push(&IdentitySealer, KEY, 42, [4.2; VECTOR_DIM])
            .unwrap();
        fs::write(paths.vector_segment(0), b"foreign").unwrap();
        assert!(matches!(
            pipeline.flush(&IdentitySealer),
            Err(PipelineError::Segment(SegmentError::SegmentLengthChanged {
                found: 7,
                recorded,
                ..
            })) if recorded == SEGMENT_HEADER_BYTES as u64
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 1);
        assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        assert_eq!(fs::read(paths.vector_segment(0)).unwrap(), b"foreign");
        assert!(matches!(
            pipeline.flush(&IdentitySealer),
            Err(PipelineError::Segment(
                SegmentError::RecoveryRequired { .. }
            ))
        ));
        assert_eq!(pipeline.tip(), Tip::empty());
        assert_eq!(pipeline.staged(), 1);
    }

    #[test]
    fn active_segment_with_a_large_numeric_sequence_is_extended() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let body = encode_body(&[(7, [1.0; VECTOR_DIM])]).unwrap();
        for sequence in [9_999_999_999, 10_000_000_000] {
            let mut segment = VectorSegment::open(&paths, KEY.space, sequence).unwrap();
            segment.append_sealed(&NONCE, &body).unwrap();
        }
        write_tip(
            &paths,
            Tip {
                sequence: 10_000_000_000,
                frames: 1,
                rows: 1,
            },
        )
        .unwrap();
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        let offset = pipeline.segment.bytes();
        pipeline
            .push(&IdentitySealer, KEY, 8, [2.0; VECTOR_DIM])
            .unwrap();
        let placements = pipeline.flush(&IdentitySealer).unwrap();
        assert_eq!(
            placements,
            vec![Placement {
                key: KEY,
                row_id: 8,
                segment: 10_000_000_000,
                frame_offset: offset,
                row_index: 0
            }]
        );
        assert_eq!(
            pipeline.tip(),
            Tip {
                sequence: 10_000_000_000,
                frames: 2,
                rows: 2
            }
        );
        assert_eq!(
            VectorSegment::open(&paths, KEY.space, 9_999_999_999)
                .unwrap()
                .frame_count(),
            1
        );
        assert_placements(&paths, &placements);
    }

    #[test]
    fn malformed_segment_names_and_absent_published_segments_are_refused() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        paths.ensure_dirs().unwrap();
        let malformed = paths.vectors().join("7.vec");
        fs::write(&malformed, []).unwrap();
        let result = FrameAppender::open(paths.clone(), KEY.space, CLASS);
        assert!(matches!(result,
            Err(PipelineError::InvalidSegmentName { path }) if path == malformed));
        fs::remove_file(malformed).unwrap();
        write_tip(
            &paths,
            Tip {
                sequence: 0,
                frames: 1,
                rows: 1,
            },
        )
        .unwrap();
        assert!(matches!(
            FrameAppender::open(paths, KEY.space, CLASS),
            Err(PipelineError::MissingActiveSegment {
                sequence: 0,
                highest: None,
            })
        ));
    }

    #[test]
    fn tip_overflow_refuses_before_sealing_or_appending() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let mut pipeline = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        pipeline
            .push(&IdentitySealer, KEY, 1, [1.0; VECTOR_DIM])
            .unwrap();
        for tip in [
            Tip {
                sequence: 0,
                frames: u64::MAX,
                rows: 1,
            },
            Tip {
                sequence: 0,
                frames: 1,
                rows: u64::MAX,
            },
        ] {
            pipeline.tip = tip;
            let result = pipeline.flush(&RefusingSealer);
            assert!(matches!(result,
                Err(PipelineError::TipOverflow { tip: found, rows: 1 }) if found == tip));
            assert_eq!(pipeline.tip(), tip);
            assert_eq!(pipeline.staged(), 1);
            assert_eq!(pipeline.segment.bytes(), SEGMENT_HEADER_BYTES as u64);
            assert_eq!(read_tip(&paths).unwrap(), Tip::empty());
        }
    }

    #[test]
    fn a_held_appender_extends_only_the_tip_it_published() {
        let directory = tempfile::tempdir().unwrap();
        let paths = space(directory.path());
        let sealer = BindingSealer::default();
        let mut held = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        assert!(held.holds_published_tip().unwrap());
        held.push(&sealer, KEY, 1, [1.0; VECTOR_DIM]).unwrap();
        assert!(!held.holds_published_tip().unwrap(), "a staged row");
        held.flush(&sealer).unwrap();
        assert!(held.holds_published_tip().unwrap());

        let mut other = FrameAppender::open(paths.clone(), KEY.space, CLASS).unwrap();
        other.push(&sealer, KEY, 2, [2.0; VECTOR_DIM]).unwrap();
        other.flush(&sealer).unwrap();
        assert!(other.holds_published_tip().unwrap());
        assert!(
            !held.holds_published_tip().unwrap(),
            "another appender published a later tip"
        );
    }
}
