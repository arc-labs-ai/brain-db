//! The framing after a vector segment's header: `[nonce][sealed length u32
//! LE][sealed bytes]`, repeated, and the one walk over it.
//!
//! A frame is whole when its header and every sealed byte it claims lie within
//! the scanned length. A frame that is not whole is what an append in progress,
//! or a crash during one, leaves at the tail; [`TailPolicy`] says what that
//! tail means to the caller. A length prefix that no writer can produce is
//! corruption wherever it sits and is refused under either policy.

use std::fs::File;
use std::ops::ControlFlow;
use std::os::unix::fs::FileExt;

use super::format::SEGMENT_HEADER_BYTES;
use super::segment::SegmentError;
use super::{FrameError, FRAME_LEN_BYTES, FRAME_MAX_SEALED_BYTES, FRAME_NONCE_BYTES};

/// Bytes of a frame's nonce and length prefix, before its sealed bytes.
pub const FRAME_HEADER_BYTES: usize = FRAME_NONCE_BYTES + FRAME_LEN_BYTES;

/// What a frame that is not whole at the end of the scanned length means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailPolicy {
    /// The caller owns the whole file: appends and recovery. A frame that is
    /// not whole is refused with [`FrameError::FramingTruncated`].
    Refuse,
    /// The caller reads while a writer may be appending. A frame that is not
    /// whole ends the walk; the whole frames before it stand.
    StopAtIncomplete,
}

/// One frame's header, whose sealed bytes lie wholly within the scanned length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub nonce: [u8; FRAME_NONCE_BYTES],
    pub sealed_length: usize,
    /// Where the next frame starts.
    pub next: usize,
}

impl FrameHeader {
    /// Where this frame's sealed bytes start.
    #[must_use]
    pub fn sealed_start(&self) -> usize {
        self.next - self.sealed_length
    }
}

/// A frame's zero-based index in arrival order and its byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramePosition {
    pub index: u64,
    pub offset: usize,
}

/// Where a frame header starting at `offset` ends, refusing a header that
/// does not lie wholly within `length`.
pub fn header_end(offset: usize, length: usize) -> Result<usize, FrameError> {
    offset
        .checked_add(FRAME_HEADER_BYTES)
        .filter(|end| *end <= length)
        .ok_or(FrameError::FramingTruncated {
            offset,
            claimed: 0,
            available: length.saturating_sub(offset),
        })
}

/// Interpret a whole frame header read at `offset`, whose header ends at
/// `header_end` within `length`.
///
/// A length prefix above [`FRAME_MAX_SEALED_BYTES`] is corruption and is
/// refused before the sealed bytes are measured; a prefix claiming more bytes
/// than remain is [`FrameError::FramingTruncated`].
pub fn parse_header(
    raw: &[u8; FRAME_HEADER_BYTES],
    offset: usize,
    header_end: usize,
    length: usize,
) -> Result<FrameHeader, FrameError> {
    let (nonce, prefix) = raw.split_first_chunk::<FRAME_NONCE_BYTES>().unwrap();
    let claimed = u32::from_le_bytes(prefix.try_into().unwrap()) as usize;
    if claimed > FRAME_MAX_SEALED_BYTES {
        return Err(FrameError::SealedLengthImpossible {
            offset,
            claimed,
            maximum: FRAME_MAX_SEALED_BYTES,
        });
    }
    let available = length.saturating_sub(header_end);
    if claimed > available {
        return Err(FrameError::FramingTruncated {
            offset,
            claimed,
            available,
        });
    }
    Ok(FrameHeader {
        nonce: *nonce,
        sealed_length: claimed,
        next: header_end + claimed,
    })
}

/// Read and interpret the frame header at `offset`, requiring the whole frame
/// to lie within `length`.
pub fn read_header(file: &File, offset: usize, length: usize) -> Result<FrameHeader, SegmentError> {
    let end = header_end(offset, length)?;
    let mut raw = [0; FRAME_HEADER_BYTES];
    file.read_exact_at(&mut raw, offset as u64)?;
    Ok(parse_header(&raw, offset, end, length)?)
}

/// Visit each whole frame from `from` in arrival order, up to `length`.
///
/// Answers where the walk ended: the position after the last visited frame,
/// or the position of the frame at which `visit` broke. A frame that is not
/// whole at the tail is refused or ends the walk as `tail` says. I/O errors,
/// impossible length prefixes and frame-count overflow are refused under
/// either policy.
pub fn walk(
    file: &File,
    from: FramePosition,
    length: usize,
    tail: TailPolicy,
    mut visit: impl FnMut(FramePosition, &FrameHeader) -> Result<ControlFlow<()>, SegmentError>,
) -> Result<FramePosition, SegmentError> {
    let mut at = from;
    while at.offset < length {
        let frame = match read_header(file, at.offset, length) {
            Ok(frame) => frame,
            Err(SegmentError::Frame(FrameError::FramingTruncated { .. }))
                if tail == TailPolicy::StopAtIncomplete =>
            {
                break;
            }
            Err(error) => return Err(error),
        };
        if visit(at, &frame)?.is_break() {
            return Ok(at);
        }
        at = FramePosition {
            index: at
                .index
                .checked_add(1)
                .ok_or(SegmentError::FrameCountOverflow { frames: at.index })?,
            offset: frame.next,
        };
    }
    Ok(at)
}

/// The zero-based index of the frame starting at `frame_offset`, walking
/// whole frames from the segment's first frame up to `length` under `tail`.
///
/// Only a frame start the walk reaches is an index; an interior offset, or
/// one at or past where the walk ends, is [`SegmentError::NotFrameBoundary`].
pub fn index_at(
    file: &File,
    length: usize,
    tail: TailPolicy,
    frame_offset: u64,
) -> Result<u64, SegmentError> {
    let first = FramePosition {
        index: 0,
        offset: SEGMENT_HEADER_BYTES,
    };
    let mut found = None;
    walk(file, first, length, tail, |at, _| {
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

#[cfg(test)]
mod tests {
    use std::ops::ControlFlow;

    use super::*;

    const START: FramePosition = FramePosition {
        index: 0,
        offset: 0,
    };

    fn frame(nonce: u8, sealed: &[u8]) -> Vec<u8> {
        let mut bytes = vec![nonce; FRAME_NONCE_BYTES];
        bytes.extend_from_slice(&u32::try_from(sealed.len()).unwrap().to_le_bytes());
        bytes.extend_from_slice(sealed);
        bytes
    }

    fn file_of(bytes: &[u8]) -> File {
        let mut file = tempfile::tempfile().unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        file
    }

    /// Walk `bytes` under `tail`, answering the visited frames and the end.
    fn walk_all(
        bytes: &[u8],
        tail: TailPolicy,
    ) -> Result<(Vec<(FramePosition, FrameHeader)>, FramePosition), SegmentError> {
        let file = file_of(bytes);
        let mut visited = Vec::new();
        let end = walk(&file, START, bytes.len(), tail, |at, header| {
            visited.push((at, *header));
            Ok(ControlFlow::Continue(()))
        })?;
        Ok((visited, end))
    }

    fn two_whole_frames() -> (Vec<u8>, [usize; 2]) {
        let mut bytes = frame(1, b"first");
        let second = bytes.len();
        bytes.extend_from_slice(&frame(2, b"second"));
        (bytes, [0, second])
    }

    fn offsets(visited: &[(FramePosition, FrameHeader)]) -> Vec<(u64, usize)> {
        visited
            .iter()
            .map(|(at, _)| (at.index, at.offset))
            .collect()
    }

    #[test]
    fn a_clean_segment_walks_every_frame_under_both_policies() {
        let (bytes, [first, second]) = two_whole_frames();
        for tail in [TailPolicy::Refuse, TailPolicy::StopAtIncomplete] {
            let (visited, end) = walk_all(&bytes, tail).unwrap();
            assert_eq!(offsets(&visited), [(0, first), (1, second)], "{tail:?}");
            assert_eq!(visited[1].1.nonce, [2; FRAME_NONCE_BYTES]);
            assert_eq!(visited[1].1.sealed_length, b"second".len());
            assert_eq!(visited[1].1.sealed_start(), second + FRAME_HEADER_BYTES);
            assert_eq!(
                end,
                FramePosition {
                    index: 2,
                    offset: bytes.len()
                },
                "{tail:?}"
            );
        }
    }

    #[test]
    fn a_partial_last_header_is_refused_or_ends_the_walk_at_the_whole_frames() {
        let (whole, [first, second]) = two_whole_frames();
        let trailing = frame(3, b"third");
        for kept in 1..FRAME_HEADER_BYTES {
            let mut bytes = whole.clone();
            bytes.extend_from_slice(&trailing[..kept]);
            assert!(
                matches!(walk_all(&bytes, TailPolicy::Refuse),
                Err(SegmentError::Frame(found)) if found == FrameError::FramingTruncated {
                    offset: whole.len(),
                    claimed: 0,
                    available: kept,
                }),
                "kept {kept}"
            );
            let (visited, end) = walk_all(&bytes, TailPolicy::StopAtIncomplete).unwrap();
            assert_eq!(offsets(&visited), [(0, first), (1, second)], "kept {kept}");
            assert_eq!(
                end,
                FramePosition {
                    index: 2,
                    offset: whole.len()
                }
            );
        }
    }

    #[test]
    fn a_partial_last_payload_is_refused_or_ends_the_walk_at_the_whole_frames() {
        let (whole, [first, second]) = two_whole_frames();
        let trailing = frame(3, b"third");
        for kept in FRAME_HEADER_BYTES..trailing.len() {
            let mut bytes = whole.clone();
            bytes.extend_from_slice(&trailing[..kept]);
            assert!(
                matches!(walk_all(&bytes, TailPolicy::Refuse),
                Err(SegmentError::Frame(found)) if found == FrameError::FramingTruncated {
                    offset: whole.len(),
                    claimed: b"third".len(),
                    available: kept - FRAME_HEADER_BYTES,
                }),
                "kept {kept}"
            );
            let (visited, end) = walk_all(&bytes, TailPolicy::StopAtIncomplete).unwrap();
            assert_eq!(offsets(&visited), [(0, first), (1, second)], "kept {kept}");
            assert_eq!(
                end,
                FramePosition {
                    index: 2,
                    offset: whole.len()
                }
            );
        }
    }

    #[test]
    fn an_impossible_length_prefix_is_refused_under_both_policies_wherever_it_sits() {
        let claimed = FRAME_MAX_SEALED_BYTES + 1;
        let prefix = u32::try_from(claimed).unwrap().to_le_bytes();
        let (whole, [_, second]) = two_whole_frames();
        let mut in_the_middle = whole.clone();
        in_the_middle[second + FRAME_NONCE_BYTES..second + FRAME_HEADER_BYTES]
            .copy_from_slice(&prefix);
        let mut at_the_tail = whole.clone();
        at_the_tail.extend_from_slice(&[3; FRAME_NONCE_BYTES]);
        at_the_tail.extend_from_slice(&prefix);
        for (bytes, offset) in [(in_the_middle, second), (at_the_tail, whole.len())] {
            for tail in [TailPolicy::Refuse, TailPolicy::StopAtIncomplete] {
                assert!(
                    matches!(walk_all(&bytes, tail),
                    Err(SegmentError::Frame(found))
                    if found == FrameError::SealedLengthImpossible {
                        offset,
                        claimed,
                        maximum: FRAME_MAX_SEALED_BYTES,
                    }),
                    "{tail:?} at {offset}"
                );
            }
        }
    }

    #[test]
    fn the_largest_frame_walks_whole() {
        let sealed = vec![7; FRAME_MAX_SEALED_BYTES];
        let bytes = frame(1, &sealed);
        for tail in [TailPolicy::Refuse, TailPolicy::StopAtIncomplete] {
            let (visited, end) = walk_all(&bytes, tail).unwrap();
            assert_eq!(visited[0].1.sealed_length, FRAME_MAX_SEALED_BYTES);
            assert_eq!(end.offset, bytes.len());
        }
    }

    #[test]
    fn a_walk_resumes_from_a_position_and_answers_where_the_visitor_broke() {
        let (mut bytes, [_, second]) = two_whole_frames();
        let third = bytes.len();
        bytes.extend_from_slice(&frame(3, b"third"));
        let file = file_of(&bytes);
        let resumed = FramePosition {
            index: 1,
            offset: second,
        };
        let mut seen = Vec::new();
        let broke = walk(&file, resumed, bytes.len(), TailPolicy::Refuse, |at, _| {
            seen.push(at.offset);
            Ok(if at.offset == third {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })
        .unwrap();
        assert_eq!(seen, [second, third]);
        assert_eq!(
            broke,
            FramePosition {
                index: 2,
                offset: third
            }
        );
        let refused = walk(&file, START, bytes.len(), TailPolicy::Refuse, |at, _| {
            Err(SegmentError::NotFrameBoundary {
                offset: at.offset as u64,
            })
        });
        assert!(matches!(
            refused,
            Err(SegmentError::NotFrameBoundary { offset: 0 })
        ));
    }
}
