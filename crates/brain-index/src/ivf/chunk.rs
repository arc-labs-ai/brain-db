//! The byte layout of one IVF chunk: code rows of one list, at one width.
//!
//! ```text
//! bits u8 | row count u32 LE | rows
//! row = key [u8; 16] | packed levels (VECTOR_DIM * bits / 8) | residual length f32 LE | alignment f32 LE
//! ```
//!
//! Decoding refuses any byte string whose length differs from what its header
//! declares, so a truncated or overlong chunk never yields rows. Sealing and
//! integrity belong to the storage layer that writes chunks.

use crate::rabitq::{CodeBits, RabitqCode, RabitqError};

/// Header bytes: the width (`u8`) and the row count (`u32`).
pub const CHUNK_HEADER_BYTES: usize = 1 + 4;

/// Bytes of a row's key (a memory id).
pub const CHUNK_KEY_BYTES: usize = 16;

/// Bytes of a row's two `f32` factors (residual length, alignment).
const FACTOR_BYTES: usize = 2 * 4;

/// Refusals of chunk encoding and decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ChunkError {
    #[error("a chunk holds codes of one width; found {found} bits beside {bits}")]
    MixedBits { bits: u8, found: u8 },
    #[error("a chunk counts its rows in a u32")]
    TooManyRows,
    #[error("a chunk header needs {CHUNK_HEADER_BYTES} bytes, found {actual}")]
    ShortHeader { actual: usize },
    #[error("a chunk of {rows} rows is {expected} bytes, found {actual}")]
    Length {
        rows: u32,
        expected: usize,
        actual: usize,
    },
    #[error(transparent)]
    Code(#[from] RabitqError),
}

/// One code row of a chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkRow {
    pub key: [u8; CHUNK_KEY_BYTES],
    pub code: RabitqCode,
}

/// Bytes of one row at `bits` per lane.
pub fn row_bytes(bits: CodeBits) -> usize {
    CHUNK_KEY_BYTES + bits.code_bytes() + FACTOR_BYTES
}

/// The chunk holding `rows`, every code `bits` wide.
pub fn encode(bits: CodeBits, rows: &[ChunkRow]) -> Result<Vec<u8>, ChunkError> {
    let count = u32::try_from(rows.len()).map_err(|_| ChunkError::TooManyRows)?;
    let mut out = Vec::with_capacity(CHUNK_HEADER_BYTES + rows.len() * row_bytes(bits));
    out.push(bits.get());
    out.extend_from_slice(&count.to_le_bytes());
    for row in rows {
        let found = row.code.bits();
        if found != bits {
            return Err(ChunkError::MixedBits {
                bits: bits.get(),
                found: found.get(),
            });
        }
        out.extend_from_slice(&row.key);
        out.extend_from_slice(row.code.packed());
        out.extend_from_slice(&row.code.residual_length().to_le_bytes());
        out.extend_from_slice(&row.code.alignment().to_le_bytes());
    }
    Ok(out)
}

/// The rows of a chunk, refusing a length other than its header declares and
/// any row no encoder produces.
pub fn decode(bytes: &[u8]) -> Result<Vec<ChunkRow>, ChunkError> {
    let Some((header, body)) = bytes.split_at_checked(CHUNK_HEADER_BYTES) else {
        return Err(ChunkError::ShortHeader {
            actual: bytes.len(),
        });
    };
    let bits = CodeBits::new(header[0])?;
    let rows = u32::from_le_bytes([header[1], header[2], header[3], header[4]]);
    let width = row_bytes(bits);
    let expected = (rows as usize)
        .checked_mul(width)
        .and_then(|b| b.checked_add(CHUNK_HEADER_BYTES));
    if expected != Some(bytes.len()) {
        return Err(ChunkError::Length {
            rows,
            expected: expected.unwrap_or(usize::MAX),
            actual: bytes.len(),
        });
    }
    let code_bytes = bits.code_bytes();
    body.chunks_exact(width)
        .map(|row| {
            let (key, rest) = row.split_at(CHUNK_KEY_BYTES);
            let (packed, factors) = rest.split_at(code_bytes);
            let factor = |at: usize| {
                f32::from_le_bytes([
                    factors[at],
                    factors[at + 1],
                    factors[at + 2],
                    factors[at + 3],
                ])
            };
            let code = RabitqCode::from_parts(bits, packed.into(), factor(0), factor(4))?;
            let mut id = [0_u8; CHUNK_KEY_BYTES];
            id.copy_from_slice(key);
            Ok(ChunkRow { key: id, code })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::VECTOR_DIM;
    use crate::rabitq::{RabitqEncoder, Rotation};

    fn rows(bits: u8, count: u8) -> (CodeBits, Vec<ChunkRow>) {
        let width = CodeBits::new(bits).unwrap();
        let encoder = RabitqEncoder::new(Rotation::from_seed(3), width);
        let rows = (0..count)
            .map(|i| {
                let vector: [f32; VECTOR_DIM] = std::array::from_fn(|lane| {
                    ((lane * 31 + usize::from(i) * 7) % 17) as f32 - 8.0
                });
                ChunkRow {
                    key: [i; CHUNK_KEY_BYTES],
                    code: encoder.encode(&vector, &[0.0; VECTOR_DIM]).unwrap(),
                }
            })
            .collect();
        (width, rows)
    }

    #[test]
    fn a_chunk_decodes_to_the_rows_it_was_encoded_from() {
        for bits in [1, 3, CodeBits::MAX] {
            let (width, rows) = rows(bits, 4);
            let bytes = encode(width, &rows).unwrap();
            assert_eq!(bytes.len(), CHUNK_HEADER_BYTES + 4 * row_bytes(width));
            assert_eq!(decode(&bytes).unwrap(), rows);
        }
        let (width, _) = rows(1, 0);
        assert_eq!(decode(&encode(width, &[]).unwrap()).unwrap(), Vec::new());
    }

    #[test]
    fn a_one_bit_row_is_152_bytes() {
        // 16 B key + 1024 bits + two f32 factors, the design's code row.
        assert_eq!(row_bytes(CodeBits::new(1).unwrap()), 152);
    }

    #[test]
    fn every_truncation_and_every_overlong_chunk_is_refused() {
        let (width, rows) = rows(1, 2);
        let bytes = encode(width, &rows).unwrap();
        for cut in 0..bytes.len() {
            assert!(
                decode(&bytes[..cut]).is_err(),
                "a chunk cut at {cut} bytes decoded"
            );
        }
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(matches!(decode(&longer), Err(ChunkError::Length { .. })));
    }

    #[test]
    fn a_chunk_refuses_mixed_widths_and_invalid_rows() {
        let (one, mut mixed) = rows(1, 1);
        mixed.extend(rows(2, 1).1);
        assert_eq!(
            encode(one, &mixed),
            Err(ChunkError::MixedBits { bits: 1, found: 2 })
        );

        let (width, rows) = rows(1, 1);
        let mut bytes = encode(width, &rows).unwrap();
        bytes[0] = 0;
        assert!(matches!(decode(&bytes), Err(ChunkError::Code(_))));
        let mut bytes = encode(width, &rows).unwrap();
        let alignment_at = bytes.len() - 4;
        bytes[alignment_at..].copy_from_slice(&0.0_f32.to_le_bytes());
        assert_eq!(
            decode(&bytes),
            Err(ChunkError::Code(RabitqError::Alignment))
        );
    }
}
