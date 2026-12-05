//! Versioned vector segment headers. The first frame begins at byte 64.

use brain_core::VECTOR_DIM;

/// Magic at the head of a vector segment.
pub const VECTOR_SEGMENT_MAGIC: [u8; 8] = *b"BRNVSEG\0";

/// The frame body layout this build writes and reads.
///
/// Bodies store a `u16` row count, `u128` row ids, then `f32` vector lanes.
/// Bumped when the row-count width, id width, lane type, or order of the id
/// and vector runs changes. Every other version is refused.
pub const VECTOR_SEGMENT_FORMAT_VERSION: u16 = 2;

/// Bytes before the first frame in every vector segment.
pub const SEGMENT_HEADER_BYTES: usize = 64;

const CRC_START: usize = 47;
const CRC_END: usize = 51;
#[cfg(test)]
const RESERVED_BYTES: usize = 13;
const LANE_BYTES: u8 = core::mem::size_of::<f32>() as u8;

/// Fixed-size header at offset zero of every `.vec` file.
///
/// Fields are little-endian and packed in declaration order, followed by
/// thirteen zero reserved bytes. The CRC covers all 64 bytes with its own
/// field zeroed. A reader refuses an unsupported layout or another space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentHeader {
    pub magic: [u8; 8],
    pub format_version: u16,
    pub vector_dim: u32,
    pub lane_bytes: u8,
    /// The space whose vectors this segment holds.
    pub space: [u8; 16],
    pub sequence: u64,
    pub created_at_unix_nanos: u64,
    pub header_crc32c: u32,
}

/// Why a segment cannot be read by this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FormatError {
    #[error("not a vector segment: magic was {found:?}")]
    NotASegment { found: [u8; 8] },
    #[error("segment format version {found} is not the version {expected} this build writes")]
    Version { found: u16, expected: u16 },
    #[error("segment holds {found}-dimensional vectors; this build reads {expected}")]
    Dim { found: u32, expected: u32 },
    #[error("segment lane width {found} bytes; this build reads {expected}")]
    LaneWidth { found: u8, expected: u8 },
    #[error("segment belongs to another space")]
    ForeignSpace,
    #[error("segment header checksum failed")]
    HeaderChecksum,
}

impl SegmentHeader {
    /// Stamp a segment for this build and space, including its checksum.
    #[must_use]
    pub fn new(space: [u8; 16], sequence: u64, created_at_unix_nanos: u64) -> Self {
        let mut header = Self {
            magic: VECTOR_SEGMENT_MAGIC,
            format_version: VECTOR_SEGMENT_FORMAT_VERSION,
            vector_dim: VECTOR_DIM as u32,
            lane_bytes: LANE_BYTES,
            space,
            sequence,
            created_at_unix_nanos,
            header_crc32c: 0,
        };
        header.header_crc32c = checksum(header.to_bytes());
        header
    }

    /// Encode the stored fields without repairing their checksum.
    #[must_use]
    pub fn to_bytes(self) -> [u8; SEGMENT_HEADER_BYTES] {
        let mut raw = [0; SEGMENT_HEADER_BYTES];
        raw[..8].copy_from_slice(&self.magic);
        raw[8..10].copy_from_slice(&self.format_version.to_le_bytes());
        raw[10..14].copy_from_slice(&self.vector_dim.to_le_bytes());
        raw[14] = self.lane_bytes;
        raw[15..31].copy_from_slice(&self.space);
        raw[31..39].copy_from_slice(&self.sequence.to_le_bytes());
        raw[39..47].copy_from_slice(&self.created_at_unix_nanos.to_le_bytes());
        raw[CRC_START..CRC_END].copy_from_slice(&self.header_crc32c.to_le_bytes());
        raw
    }

    /// Parse and refuse corrupt or unsupported headers.
    ///
    /// The caller must also call [`Self::accept`] with the destination space
    /// before reading frames. Reserved bytes must be zero in this format.
    pub fn from_bytes(raw: &[u8; SEGMENT_HEADER_BYTES]) -> Result<Self, FormatError> {
        let mut magic = [0; 8];
        magic.copy_from_slice(&raw[..8]);
        if magic != VECTOR_SEGMENT_MAGIC {
            return Err(FormatError::NotASegment { found: magic });
        }

        let mut crc = [0; 4];
        crc.copy_from_slice(&raw[CRC_START..CRC_END]);
        let header_crc32c = u32::from_le_bytes(crc);
        if header_crc32c != checksum(*raw) || raw[CRC_END..].iter().any(|&byte| byte != 0) {
            return Err(FormatError::HeaderChecksum);
        }

        let mut version = [0; 2];
        version.copy_from_slice(&raw[8..10]);
        let mut dim = [0; 4];
        dim.copy_from_slice(&raw[10..14]);
        let mut space = [0; 16];
        space.copy_from_slice(&raw[15..31]);
        let mut sequence = [0; 8];
        sequence.copy_from_slice(&raw[31..39]);
        let mut created_at = [0; 8];
        created_at.copy_from_slice(&raw[39..47]);

        let header = Self {
            magic,
            format_version: u16::from_le_bytes(version),
            vector_dim: u32::from_le_bytes(dim),
            lane_bytes: raw[14],
            space,
            sequence: u64::from_le_bytes(sequence),
            created_at_unix_nanos: u64::from_le_bytes(created_at),
            header_crc32c,
        };
        header.accept_layout(space)?;
        Ok(header)
    }

    /// Refuse a header this build must not read.
    ///
    /// Checks magic, checksum, version, dimension, lane width, then space.
    pub fn accept(&self, space: [u8; 16]) -> Result<(), FormatError> {
        if self.magic != VECTOR_SEGMENT_MAGIC {
            return Err(FormatError::NotASegment { found: self.magic });
        }
        if self.header_crc32c != checksum(self.to_bytes()) {
            return Err(FormatError::HeaderChecksum);
        }
        self.accept_layout(space)
    }

    fn accept_layout(&self, space: [u8; 16]) -> Result<(), FormatError> {
        if self.format_version != VECTOR_SEGMENT_FORMAT_VERSION {
            return Err(FormatError::Version {
                found: self.format_version,
                expected: VECTOR_SEGMENT_FORMAT_VERSION,
            });
        }
        if self.vector_dim != VECTOR_DIM as u32 {
            return Err(FormatError::Dim {
                found: self.vector_dim,
                expected: VECTOR_DIM as u32,
            });
        }
        if self.lane_bytes != LANE_BYTES {
            return Err(FormatError::LaneWidth {
                found: self.lane_bytes,
                expected: LANE_BYTES,
            });
        }
        if self.space != space {
            return Err(FormatError::ForeignSpace);
        }
        Ok(())
    }
}

#[must_use]
fn checksum(mut raw: [u8; SEGMENT_HEADER_BYTES]) -> u32 {
    raw[CRC_START..CRC_END].fill(0);
    crc32c::crc32c(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACE: [u8; 16] = [0xA5; 16];

    fn stamp(mut header: SegmentHeader) -> SegmentHeader {
        header.header_crc32c = checksum(header.to_bytes());
        header
    }

    #[test]
    fn round_trip_preserves_every_field() {
        let header = SegmentHeader::new(SPACE, 0x0807_0605_0403_0201, 0x1817_1615_1413_1211);
        let raw = header.to_bytes();
        assert_eq!(SegmentHeader::from_bytes(&raw), Ok(header));
        assert_eq!(header.accept(SPACE), Ok(()));
        assert_eq!(header.magic, *b"BRNVSEG\0");
        assert_eq!(header.format_version, 2);
        assert_eq!(header.vector_dim, 1024);
        assert_eq!(header.lane_bytes, 4);
        assert_eq!(&raw[31..39], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&raw[39..47], &[17, 18, 19, 20, 21, 22, 23, 24]);
        assert_eq!(header.header_crc32c, checksum(raw));
    }

    #[test]
    fn encoded_width_includes_every_field_and_reserved_byte() {
        let widths = [8usize, 2, 4, 1, 16, 8, 8, 4, RESERVED_BYTES];
        let total = widths.into_iter().fold(0usize, usize::saturating_add);
        assert_eq!(SEGMENT_HEADER_BYTES, 64);
        assert_eq!(SEGMENT_HEADER_BYTES, total);
        let raw = SegmentHeader::new(SPACE, 9, 10).to_bytes();
        assert_eq!(raw.len(), total);
        assert_eq!(&raw[CRC_END..], &[0; RESERVED_BYTES]);
    }

    #[test]
    fn wrong_magic_reports_the_found_bytes() {
        let mut header = SegmentHeader::new(SPACE, 0, 0);
        header.magic = *b"NOTVSEG!";
        let error = FormatError::NotASegment {
            found: header.magic,
        };
        assert_eq!(header.accept(SPACE), Err(error));
        assert_eq!(SegmentHeader::from_bytes(&header.to_bytes()), Err(error));
    }

    #[test]
    fn checksum_covers_every_bit_in_every_field_and_reserved_byte() {
        let header = SegmentHeader::new(SPACE, 123, 456);
        let raw = header.to_bytes();
        for offset in 0..SEGMENT_HEADER_BYTES {
            for bit in 0..8 {
                let mut damaged = raw;
                damaged[offset] ^= 1u8 << bit;
                let mut stored_crc = [0; 4];
                stored_crc.copy_from_slice(&damaged[CRC_START..CRC_END]);
                assert_ne!(
                    checksum(damaged),
                    u32::from_le_bytes(stored_crc),
                    "byte {offset}, bit {bit} must be protected"
                );
                let error = if offset < 8 {
                    let mut found = [0; 8];
                    found.copy_from_slice(&damaged[..8]);
                    FormatError::NotASegment { found }
                } else {
                    FormatError::HeaderChecksum
                };
                assert_eq!(SegmentHeader::from_bytes(&damaged), Err(error));
            }
        }
    }

    #[test]
    fn both_adjacent_versions_are_refused() {
        for found in [
            VECTOR_SEGMENT_FORMAT_VERSION.saturating_sub(1),
            VECTOR_SEGMENT_FORMAT_VERSION.saturating_add(1),
        ] {
            let mut header = SegmentHeader::new(SPACE, 0, 0);
            header.format_version = found;
            let header = stamp(header);
            let error = FormatError::Version {
                found,
                expected: VECTOR_SEGMENT_FORMAT_VERSION,
            };
            assert_eq!(header.accept(SPACE), Err(error));
            assert_eq!(SegmentHeader::from_bytes(&header.to_bytes()), Err(error));
        }
    }

    #[test]
    fn segments_with_eight_byte_row_ids_are_refused() {
        let mut header = SegmentHeader::new(SPACE, 0, 0);
        header.format_version = 1;
        let header = stamp(header);
        let refusal = FormatError::Version {
            found: 1,
            expected: 2,
        };
        assert_eq!(header.accept(SPACE), Err(refusal));
        assert_eq!(SegmentHeader::from_bytes(&header.to_bytes()), Err(refusal));
    }

    #[test]
    fn another_embedding_dimension_is_refused() {
        let mut header = SegmentHeader::new(SPACE, 0, 0);
        header.vector_dim = 768;
        let header = stamp(header);
        let error = FormatError::Dim {
            found: 768,
            expected: 1024,
        };
        assert_eq!(header.accept(SPACE), Err(error));
        assert_eq!(SegmentHeader::from_bytes(&header.to_bytes()), Err(error));
    }

    #[test]
    fn half_width_lanes_are_refused() {
        let mut header = SegmentHeader::new(SPACE, 0, 0);
        header.lane_bytes = 2;
        let header = stamp(header);
        let error = FormatError::LaneWidth {
            found: 2,
            expected: 4,
        };
        assert_eq!(header.accept(SPACE), Err(error));
        assert_eq!(SegmentHeader::from_bytes(&header.to_bytes()), Err(error));
    }

    #[test]
    fn another_space_is_refused() {
        let header = SegmentHeader::new(SPACE, 0, 0);
        assert_eq!(header.accept([0x5A; 16]), Err(FormatError::ForeignSpace));
    }

    #[test]
    fn refusal_order_is_stable_when_several_fields_are_wrong() {
        let mut header = SegmentHeader::new(SPACE, 0, 0);
        header.magic = [0; 8];
        header.format_version = 3;
        header.vector_dim = 768;
        header.lane_bytes = 2;
        header = stamp(header);
        header.header_crc32c ^= 1;
        let foreign_space = [0x5A; 16];
        assert_eq!(
            header.accept(foreign_space),
            Err(FormatError::NotASegment { found: [0; 8] })
        );
        header.magic = VECTOR_SEGMENT_MAGIC;
        header = stamp(header);
        header.header_crc32c ^= 1;
        assert_eq!(
            header.accept(foreign_space),
            Err(FormatError::HeaderChecksum)
        );
        header = stamp(header);
        assert_eq!(
            header.accept(foreign_space),
            Err(FormatError::Version {
                found: 3,
                expected: 2
            })
        );
        header.format_version = VECTOR_SEGMENT_FORMAT_VERSION;
        header = stamp(header);
        assert_eq!(
            header.accept(foreign_space),
            Err(FormatError::Dim {
                found: 768,
                expected: 1024
            })
        );
        header.vector_dim = VECTOR_DIM as u32;
        header = stamp(header);
        assert_eq!(
            header.accept(foreign_space),
            Err(FormatError::LaneWidth {
                found: 2,
                expected: 4
            })
        );
        header.lane_bytes = LANE_BYTES;
        header = stamp(header);
        assert_eq!(header.accept(foreign_space), Err(FormatError::ForeignSpace));
        assert_eq!(header.accept(SPACE), Ok(()));
    }
}
