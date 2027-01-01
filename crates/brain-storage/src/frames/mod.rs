//! Contiguous vector frames are the units a space's vectors are stored in.
//!
//! The on-disk frame is `[wrap nonce field][sealed length u32 LE][sealed bytes]`.
//! The 24-byte nonce field carries a 12-byte wrap nonce followed by 12 zero
//! bytes. The sealed bytes hold the frame key wrap (LE32 key selector, 32-byte
//! key ciphertext, 16-byte Poly1305 tag), followed by fixed-width row records.
//! Each record seals one LE128 id and one vector of LE f32 lanes with
//! AES-256-GCM and carries its own 16-byte tag.
//!
//! A fresh frame key seals one frame. The subject data key or space payload
//! key wraps it for that frame's destination. Destroying the subject key
//! makes all its rows unreadable. [`pipeline::FrameAppender`] keeps these key
//! domains apart. Each row's seal authenticates its position in the frame and
//! the id the writer supplied.
//!
//! A scan decodes the opened body, with its count and run of ids preceding its
//! run of vectors. A point read can open a single record using the frame key
//! wrap and the validated destination.

use brain_core::VECTOR_DIM;

pub mod backpressure;
pub mod compact;
pub mod format;
mod framing;
pub mod grouping;
pub mod pipeline;
pub mod rebuild;
pub mod rehydrate;
pub mod segment;
pub mod segment_reader;
pub mod snapshot_set;
pub mod writer;

pub use segment::{SegmentError, SegmentFrame, VectorSegment};
pub use segment_reader::{HandleScan, HeldSegment, SegmentHandles};

/// Bytes one vector occupies inside a frame body.
pub const VECTOR_BYTES: usize = VECTOR_DIM.saturating_mul(core::mem::size_of::<f32>());

/// Bytes one row id occupies inside a frame body.
pub const ROW_ID_BYTES: usize = core::mem::size_of::<u128>();

/// Bytes a frame body spends before its first row id.
pub const BODY_PREFIX_BYTES: usize = core::mem::size_of::<u16>();

/// Rows one frame holds at most.
///
/// At `VECTOR_DIM` of 1024 this is a body just over one mebibyte, which is
/// one sequential read for 256 rows. A writer that fills a frame opens the
/// next one. A short frame carries only the rows it holds.
pub const FRAME_MAX_ROWS: usize = 256;

/// The 12-byte key wrap nonce and 12 zero padding bytes.
pub const FRAME_NONCE_BYTES: usize = 24;
/// Length prefix width for a sealed body.
pub const FRAME_LEN_BYTES: usize = core::mem::size_of::<u32>();

/// A row's little-endian id and vector.
pub const ROW_PLAINTEXT_BYTES: usize = ROW_ID_BYTES + VECTOR_BYTES;

/// The row format uses the 128-bit GCM tag (NIST SP 800-38D §5.2.1.2).
pub const ROW_TAG_BYTES: usize = 16;

/// A sealed row contains the ciphertext and its authentication tag.
pub const ROW_RECORD_BYTES: usize = ROW_PLAINTEXT_BYTES + ROW_TAG_BYTES;

/// The ChaCha20-Poly1305 key wrap carries a 4-byte selector, 32-byte AES-256
/// key ciphertext, and 16-byte Poly1305 tag.
pub const SEALED_FRAME_KEY_BYTES: usize = 52;

/// The largest sealed frame: the key wrap and [`FRAME_MAX_ROWS`] row records.
/// No writer frames more; a length prefix claiming more is corruption.
pub const FRAME_MAX_SEALED_BYTES: usize = sealed_frame_bytes(FRAME_MAX_ROWS);

/// The frame nonce field, sealed length, and wrapped frame key precede the rows.
pub const FRAME_HEAD_BYTES: usize = FRAME_NONCE_BYTES + FRAME_LEN_BYTES + SEALED_FRAME_KEY_BYTES;

/// A frame that did not parse, or a writer that asked for one that cannot be
/// represented.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FrameError {
    /// The body is shorter than its own row count requires.
    #[error("frame body is {found} bytes; {rows} rows need {needed}")]
    Truncated {
        /// Bytes present.
        found: usize,
        /// Rows the body's header claims.
        rows: usize,
        /// Bytes those rows require.
        needed: usize,
    },

    /// The body does not even carry its row count.
    #[error("frame body is {0} bytes and carries no row count")]
    NoHeader(usize),

    /// A writer asked for more rows than a frame holds.
    #[error("a frame holds fewer rows than the {0} offered")]
    TooManyRows(usize),

    /// A sealed body cannot fit in its length prefix.
    #[error("sealed frame has {found} bytes; the length prefix holds at most {maximum}")]
    SealedTooLarge { found: usize, maximum: u32 },

    /// The sealed bytes do not contain a wrap followed by a valid run of rows.
    #[error("sealed frame length {found} does not fit the row layout")]
    SealedLayout { found: usize },

    /// A pointer names a row outside the frame's declared extent.
    #[error("row index {row_index} is outside a frame of {rows} rows")]
    RowOutOfBounds { row_index: u16, rows: usize },

    /// A body to seal contains bytes after its last vector.
    #[error("frame body is {found} bytes; its row count requires exactly {expected}")]
    TrailingBodyBytes { found: usize, expected: usize },

    /// The framing around a sealed body does not parse.
    #[error("frame at offset {offset} claims {claimed} sealed bytes; {available} remain")]
    FramingTruncated {
        /// Offset the frame starts at.
        offset: usize,
        /// Sealed length the framing claims.
        claimed: usize,
        /// Bytes left in the segment after the framing.
        available: usize,
    },

    /// A whole length prefix claims more sealed bytes than any frame holds.
    #[error(
        "frame at offset {offset} claims {claimed} sealed bytes; a frame holds at most {maximum}"
    )]
    SealedLengthImpossible {
        /// Offset the frame starts at.
        offset: usize,
        /// Sealed length the framing claims.
        claimed: usize,
        /// The largest sealed frame.
        maximum: usize,
    },
}

/// Sealed length for `rows`, excluding the nonce and length prefix.
/// Saturates at `usize::MAX` when the size cannot be represented.
#[must_use]
pub const fn sealed_frame_bytes(rows: usize) -> usize {
    SEALED_FRAME_KEY_BYTES.saturating_add(rows.saturating_mul(ROW_RECORD_BYTES))
}

/// Number of complete rows in a sealed frame.
///
/// # Errors
/// Refuses lengths that do not encode one through [`FRAME_MAX_ROWS`] records.
pub fn sealed_rows(sealed_len: usize) -> Result<usize, FrameError> {
    let records = sealed_len.saturating_sub(SEALED_FRAME_KEY_BYTES);
    let rows = records / ROW_RECORD_BYTES;
    if !(1..=FRAME_MAX_ROWS).contains(&rows) || !records.is_multiple_of(ROW_RECORD_BYTES) {
        return Err(FrameError::SealedLayout { found: sealed_len });
    }
    Ok(rows)
}

/// Absolute byte offset of a row record, or `None` on offset overflow.
/// Callers must check the row index against the frame's sealed length.
#[must_use]
pub fn row_record_offset(frame_offset: u64, row_index: u16) -> Option<u64> {
    let record_offset = u64::from(row_index).checked_mul(ROW_RECORD_BYTES as u64)?;
    frame_offset
        .checked_add(FRAME_HEAD_BYTES as u64)?
        .checked_add(record_offset)
}

/// Bytes a body of `rows` rows occupies, saturated at `usize::MAX`.
#[must_use]
pub const fn body_bytes(rows: usize) -> usize {
    BODY_PREFIX_BYTES.saturating_add(rows.saturating_mul(ROW_ID_BYTES.saturating_add(VECTOR_BYTES)))
}

/// Lay out `rows` as one frame body, ready to seal.
///
/// The body is `[row count u16][row id u128 × n][vector f32 × 1024 × n]`, all
/// little-endian: every id precedes every vector, so a scan reads the ids
/// once and then walks one unbroken run of vectors.
///
/// # Errors
/// [`FrameError::TooManyRows`] when more than [`FRAME_MAX_ROWS`] are offered.
pub fn encode_body(rows: &[(u128, [f32; VECTOR_DIM])]) -> Result<Vec<u8>, FrameError> {
    if rows.len() > FRAME_MAX_ROWS {
        return Err(FrameError::TooManyRows(rows.len()));
    }
    let row_count = u16::try_from(rows.len()).map_err(|_| FrameError::TooManyRows(rows.len()))?;
    let mut out = Vec::with_capacity(body_bytes(rows.len()));
    out.extend_from_slice(&row_count.to_le_bytes());
    for (id, _) in rows {
        out.extend_from_slice(&id.to_le_bytes());
    }
    for (_, vector) in rows {
        for lane in vector {
            out.extend_from_slice(&lane.to_le_bytes());
        }
    }
    Ok(out)
}

/// Rows a body claims, and where its vector run starts.
fn parse_header(body: &[u8]) -> Result<(usize, usize), FrameError> {
    if body.len() < BODY_PREFIX_BYTES {
        return Err(FrameError::NoHeader(body.len()));
    }
    let rows = usize::from(u16::from_le_bytes([body[0], body[1]]));
    let needed = body_bytes(rows);
    if body.len() < needed {
        return Err(FrameError::Truncated {
            found: body.len(),
            rows,
            needed,
        });
    }
    Ok((
        rows,
        BODY_PREFIX_BYTES.saturating_add(rows.saturating_mul(ROW_ID_BYTES)),
    ))
}

/// Borrow the id and vector bytes of each row in a body ready for sealing.
///
/// # Errors
/// Refuses malformed bodies and counts outside the sealed frame layout.
pub fn body_rows(
    body: &[u8],
) -> Result<impl ExactSizeIterator<Item = (&[u8; ROW_ID_BYTES], &[u8; VECTOR_BYTES])>, FrameError> {
    let (rows, vectors_at) = parse_header(body)?;
    sealed_rows(sealed_frame_bytes(rows))?;
    let expected = body_bytes(rows);
    if body.len() != expected {
        return Err(FrameError::TrailingBodyBytes {
            found: body.len(),
            expected,
        });
    }
    let (ids, vectors) = body[BODY_PREFIX_BYTES..].split_at(vectors_at - BODY_PREFIX_BYTES);
    Ok(ids.as_chunks().0.iter().zip(vectors.as_chunks().0))
}

/// Build the columnar body of a sealed frame in one allocation. `write_row`
/// fills the id and vector slots for each row in order.
///
/// # Errors
/// Refuses an invalid row count or any row refused by `write_row`.
pub fn build_body<E: From<FrameError>>(
    rows: usize,
    mut write_row: impl FnMut(u16, &mut [u8; ROW_ID_BYTES], &mut [u8; VECTOR_BYTES]) -> Result<(), E>,
) -> Result<Vec<u8>, E> {
    sealed_rows(sealed_frame_bytes(rows))?;
    let count = u16::try_from(rows).map_err(|_| FrameError::TooManyRows(rows))?;
    let mut body = vec![0; body_bytes(rows)];
    let (prefix, payload) = body.split_at_mut(BODY_PREFIX_BYTES);
    prefix.copy_from_slice(&count.to_le_bytes());
    let (ids, vectors) = payload.split_at_mut(rows * ROW_ID_BYTES);
    for ((id, vector), index) in ids
        .as_chunks_mut()
        .0
        .iter_mut()
        .zip(vectors.as_chunks_mut().0)
        .zip(0..count)
    {
        write_row(index, id, vector)?;
    }
    Ok(body)
}

/// The row ids a body carries, in stored order.
///
/// # Errors
/// [`FrameError::NoHeader`] or [`FrameError::Truncated`] when the body is
/// shorter than its own header requires.
pub fn row_ids(body: &[u8]) -> Result<Vec<u128>, FrameError> {
    let (rows, _) = parse_header(body)?;
    let mut out = Vec::with_capacity(rows);
    for index in 0..rows {
        let at = BODY_PREFIX_BYTES.saturating_add(index.saturating_mul(ROW_ID_BYTES));
        let mut raw = [0u8; ROW_ID_BYTES];
        raw.copy_from_slice(&body[at..at.saturating_add(ROW_ID_BYTES)]);
        out.push(u128::from_le_bytes(raw));
    }
    Ok(out)
}

/// Every row in a body, materialised.
///
/// Callers that only need scores use [`score_body`], which reads the same
/// bytes without building one array per row.
///
/// # Errors
/// [`FrameError::NoHeader`] or [`FrameError::Truncated`] when the body is
/// shorter than its own header requires.
pub fn decode_body(body: &[u8]) -> Result<Vec<(u128, [f32; VECTOR_DIM])>, FrameError> {
    let ids = row_ids(body)?;
    let (_, vectors_at) = parse_header(body)?;
    let mut out = Vec::with_capacity(ids.len());
    for (index, id) in ids.into_iter().enumerate() {
        let at = vectors_at.saturating_add(index.saturating_mul(VECTOR_BYTES));
        let mut vector = [0f32; VECTOR_DIM];
        for (lane, slot) in body[at..at.saturating_add(VECTOR_BYTES)]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(vector.iter_mut())
        {
            *slot = f32::from_le_bytes(*lane);
        }
        out.push((id, vector));
    }
    Ok(out)
}

/// Dot-product every row in a body against `query`, in stored order.
///
/// Reads the body's vector run in place: no row is copied into an array of
/// its own, and the ids come back paired with their score so a caller ranks
/// without a second pass over the bytes.
///
/// The score is the dot product, which is cosine similarity exactly when both
/// sides are L2-normalised — every vector the dispatcher returns is, and a
/// caller passing an unnormalised query gets an unnormalised score.
///
/// # Errors
/// [`FrameError::NoHeader`] or [`FrameError::Truncated`] when the body is
/// shorter than its own header requires.
pub fn score_body(body: &[u8], query: &[f32; VECTOR_DIM]) -> Result<Vec<(u128, f32)>, FrameError> {
    let ids = row_ids(body)?;
    let (_, vectors_at) = parse_header(body)?;
    let mut out = Vec::with_capacity(ids.len());
    for (index, id) in ids.into_iter().enumerate() {
        let at = vectors_at.saturating_add(index.saturating_mul(VECTOR_BYTES));
        let mut sum = 0f32;
        for (lane, q) in body[at..at.saturating_add(VECTOR_BYTES)]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(query.iter())
        {
            sum += f32::from_le_bytes(*lane) * q;
        }
        out.push((id, sum));
    }
    Ok(out)
}

/// Append one sealed body to a segment, with the framing a reader needs to
/// find the next one.
///
/// The frame is `[nonce][sealed length u32][sealed bytes]`. The sealed bytes
/// include whatever tag the sealer appended, so the length is what was sealed
/// and not what the body held.
///
/// # Errors
/// [`FrameError::SealedTooLarge`] when the sealed length exceeds
/// [`FRAME_MAX_SEALED_BYTES`].
/// Refusal leaves the segment unchanged.
pub fn append_frame(
    segment: &mut Vec<u8>,
    nonce: &[u8; FRAME_NONCE_BYTES],
    sealed: &[u8],
) -> Result<(), FrameError> {
    let sealed_length = sealed_frame_length(sealed.len())?;
    segment.extend_from_slice(nonce);
    segment.extend_from_slice(&sealed_length.to_le_bytes());
    segment.extend_from_slice(sealed);
    Ok(())
}

/// The length prefix for a sealed body, refusing one larger than any frame.
fn sealed_frame_length(found: usize) -> Result<u32, FrameError> {
    u32::try_from(found)
        .ok()
        .filter(|_| found <= FRAME_MAX_SEALED_BYTES)
        .ok_or(FrameError::SealedTooLarge {
            found,
            maximum: FRAME_MAX_SEALED_U32,
        })
}

/// The largest sealed frame as a length prefix; it fits the prefix's width.
const FRAME_MAX_SEALED_U32: u32 = {
    assert!(FRAME_MAX_SEALED_BYTES <= u32::MAX as usize);
    FRAME_MAX_SEALED_BYTES as u32
};

/// One frame read out of a segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedFrame<'a> {
    /// The nonce this frame was sealed under.
    pub nonce: [u8; FRAME_NONCE_BYTES],
    /// The sealed bytes, tag included.
    pub sealed: &'a [u8],
    /// Offset the next frame starts at.
    pub next: usize,
}

/// Read the frame starting at `offset`.
///
/// # Errors
/// [`FrameError::FramingTruncated`] when the segment ends inside the frame
/// or the frame's offsets cannot be represented, and
/// [`FrameError::SealedLengthImpossible`] when its length prefix exceeds
/// [`FRAME_MAX_SEALED_BYTES`].
pub fn read_frame(segment: &[u8], offset: usize) -> Result<SealedFrame<'_>, FrameError> {
    let header_end = framing::header_end(offset, segment.len())?;
    let raw = segment[offset..header_end].first_chunk().unwrap();
    let header = framing::parse_header(raw, offset, header_end, segment.len())?;
    Ok(SealedFrame {
        nonce: header.nonce,
        sealed: &segment[header_end..header.next],
        next: header.next,
    })
}

/// The published watermark of a space's active segment.
///
/// Segments below `sequence` are closed and published in full. The active
/// segment's counters advance only after each frame is sealed and synced.
/// Segments append in arrival order, including backdated and restored rows.
///
/// Retiring a closed segment leaves this tip unchanged. An unreferenced active
/// replacement published before a pointer commit remains until a later
/// reclamation pass produces a replacement at a higher sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, PartialOrd, Ord)]
pub struct Tip {
    /// The segment the next append extends.
    pub sequence: u64,
    /// Published frames in that segment.
    pub frames: u64,
    /// Rows those frames hold.
    pub rows: u64,
}

/// Bytes a tip occupies on disk.
pub const TIP_BYTES: usize = 24;

impl Tip {
    /// The tip of a space that holds nothing.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            sequence: 0,
            frames: 0,
            rows: 0,
        }
    }

    /// Whether the active segment holds no published rows.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.rows == 0
    }

    /// This tip's durable form.
    #[must_use]
    pub fn to_bytes(self) -> [u8; TIP_BYTES] {
        let mut out = [0u8; TIP_BYTES];
        out[..8].copy_from_slice(&self.sequence.to_le_bytes());
        out[8..16].copy_from_slice(&self.frames.to_le_bytes());
        out[16..].copy_from_slice(&self.rows.to_le_bytes());
        out
    }

    /// Read a tip written by [`Self::to_bytes`].
    #[must_use]
    pub fn from_bytes(raw: [u8; TIP_BYTES]) -> Self {
        let mut sequence = [0u8; 8];
        let mut frames = [0u8; 8];
        let mut rows = [0u8; 8];
        sequence.copy_from_slice(&raw[..8]);
        frames.copy_from_slice(&raw[8..16]);
        rows.copy_from_slice(&raw[16..]);
        Self {
            sequence: u64::from_le_bytes(sequence),
            frames: u64::from_le_bytes(frames),
            rows: u64::from_le_bytes(rows),
        }
    }

    /// Record one sealed frame of `rows` rows in the active segment.
    #[must_use]
    pub const fn appended(self, rows: u64) -> Self {
        Self {
            sequence: self.sequence,
            frames: self.frames.saturating_add(1),
            rows: self.rows.saturating_add(rows),
        }
    }
}

#[cfg(test)]
mod tests {
    include!("tests.rs");

    #[test]
    fn a_row_extent_lies_inside_its_frame() {
        let start = 64;
        let sealed = sealed_frame_bytes(FRAME_MAX_ROWS);
        let last = u16::try_from(FRAME_MAX_ROWS - 1).unwrap();
        let frame_end = start + (FRAME_NONCE_BYTES + FRAME_LEN_BYTES + sealed) as u64;
        assert_eq!(ROW_RECORD_BYTES, 4_128);
        assert_eq!(FRAME_HEAD_BYTES, 80);
        assert_eq!(sealed_rows(sealed), Ok(FRAME_MAX_ROWS));
        assert_eq!(row_record_offset(start, 0), Some(start + 80));
        assert_eq!(row_record_offset(start, last), Some(frame_end - 4_128));
        assert_eq!(row_record_offset(u64::MAX, 0), None);
        assert_eq!(row_record_offset(u64::MAX - 80, 1), None);
        for found in [
            0,
            sealed_frame_bytes(0),
            sealed - 1,
            sealed_frame_bytes(FRAME_MAX_ROWS + 1),
        ] {
            assert_eq!(sealed_rows(found), Err(FrameError::SealedLayout { found }));
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn sealed_lengths_above_the_largest_frame_are_refused() {
        let maximum = FRAME_MAX_SEALED_BYTES;
        assert_eq!(sealed_frame_length(0), Ok(0));
        assert_eq!(
            sealed_frame_length(maximum),
            Ok(u32::try_from(maximum).unwrap())
        );
        for found in [
            maximum + 1,
            u32::MAX as usize,
            u32::MAX as usize + 1,
            usize::MAX,
        ] {
            assert_eq!(
                sealed_frame_length(found),
                Err(FrameError::SealedTooLarge {
                    found,
                    maximum: u32::try_from(maximum).unwrap()
                }),
            );
        }
    }

    #[test]
    fn a_length_prefix_above_the_largest_frame_is_corruption_even_at_the_tail() {
        let mut segment = Vec::new();
        append_frame(&mut segment, &[1; FRAME_NONCE_BYTES], b"whole").unwrap();
        let second = segment.len();
        segment.extend_from_slice(&[2; FRAME_NONCE_BYTES]);
        let claimed = FRAME_MAX_SEALED_BYTES + 1;
        segment.extend_from_slice(&u32::try_from(claimed).unwrap().to_le_bytes());
        assert_eq!(read_frame(&segment, 0).unwrap().sealed, b"whole");
        assert_eq!(
            read_frame(&segment, second),
            Err(FrameError::SealedLengthImpossible {
                offset: second,
                claimed,
                maximum: FRAME_MAX_SEALED_BYTES,
            }),
        );
    }

    #[test]
    fn appending_empty_and_nonempty_frames_returns_their_exact_bytes() {
        let nonce = [7; FRAME_NONCE_BYTES];
        let mut segment = vec![9];
        assert_eq!(append_frame(&mut segment, &nonce, b""), Ok(()));
        assert_eq!(append_frame(&mut segment, &nonce, b"sealed"), Ok(()));

        let mut expected = vec![9];
        expected.extend_from_slice(&nonce);
        expected.extend_from_slice(&0u32.to_le_bytes());
        expected.extend_from_slice(&nonce);
        expected.extend_from_slice(&6u32.to_le_bytes());
        expected.extend_from_slice(b"sealed");
        assert_eq!(segment, expected);

        let empty = read_frame(&segment, 1).unwrap();
        assert_eq!(empty.nonce, nonce);
        assert_eq!(empty.sealed, b"");
        let sealed = read_frame(&segment, empty.next).unwrap();
        assert_eq!(sealed.nonce, nonce);
        assert_eq!(sealed.sealed, b"sealed");
        assert_eq!(sealed.next, segment.len());
    }

    #[test]
    fn offsets_near_usize_max_are_refused_without_indexing_the_segment() {
        let segment = [0; 64];
        for offset in [
            usize::MAX,
            usize::MAX.saturating_sub(FRAME_NONCE_BYTES),
            usize::MAX.saturating_sub(FRAME_NONCE_BYTES.saturating_add(FRAME_LEN_BYTES)),
        ] {
            assert_eq!(
                read_frame(&segment, offset),
                Err(FrameError::FramingTruncated {
                    offset,
                    claimed: 0,
                    available: 0
                }),
            );
        }
    }
}
