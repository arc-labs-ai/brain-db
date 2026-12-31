//! Columnar plaintext of one IVF list chunk, at one code width.
//!
//! ```text
//! header:  bits u8 | rows u32 LE
//! keys:    rows × [u8; 16]
//! codes:   ceil(rows / BLOCK_CODES) blocks (RaBitQ block layout), last block padded with zero codes
//! factors: residual_length [f32 LE; rows] | alignment [f32 LE; rows] | xbar_rc [f32 LE; rows]
//!          | code_norm [f32 LE; rows] — present only when bits > 1 (1 bit: ‖ȳ‖ = √D/2)
//! ```
//!
//! The reader checks the length and live factors at opening and lends views
//! into its plaintext buffer. Sealing and integrity belong to the storage layer.

use crate::rabitq::{
    write_block, CodeBits, CodeBlock, CodeFactors, CodeView, RabitqCode, RabitqError, BLOCK_CODES,
};

/// Header bytes: the width (`u8`) and the row count (`u32`).
pub const CHUNK_HEADER_BYTES: usize = 1 + 4;

/// Bytes of a row's key (a memory id).
pub const CHUNK_KEY_BYTES: usize = 16;

const FACTOR_BYTES: usize = std::mem::size_of::<f32>();
/// Every width stores residual length, alignment and centroid projection.
const REQUIRED_FACTOR_COLUMNS: usize = 3;

fn row_factor_bytes(bits: CodeBits) -> usize {
    (REQUIRED_FACTOR_COLUMNS + usize::from(bits.get() > 1)) * FACTOR_BYTES
}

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

/// Bytes per row in a chunk that fills every block, excluding the header.
pub fn row_bytes(bits: CodeBits) -> usize {
    CHUNK_KEY_BYTES + bits.code_bytes() + row_factor_bytes(bits)
}

/// Plaintext length including the header and any padding in the last block.
pub fn chunk_bytes(bits: CodeBits, rows: usize) -> Option<usize> {
    u32::try_from(rows).ok()?;
    let row_columns = rows.checked_mul(CHUNK_KEY_BYTES + row_factor_bytes(bits))?;
    let code_blocks = rows.div_ceil(BLOCK_CODES).checked_mul(bits.block_bytes())?;
    CHUNK_HEADER_BYTES
        .checked_add(row_columns)?
        .checked_add(code_blocks)
}

/// The chunk holding `rows`, every code `bits` wide.
pub fn encode(bits: CodeBits, rows: &[ChunkRow]) -> Result<Vec<u8>, ChunkError> {
    let count = u32::try_from(rows.len()).map_err(|_| ChunkError::TooManyRows)?;
    let capacity = chunk_bytes(bits, rows.len()).ok_or(ChunkError::TooManyRows)?;
    for row in rows {
        let found = row.code.bits();
        if found != bits {
            return Err(ChunkError::MixedBits {
                bits: bits.get(),
                found: found.get(),
            });
        }
    }

    let mut out = Vec::with_capacity(capacity);
    out.push(bits.get());
    out.extend_from_slice(&count.to_le_bytes());
    for row in rows {
        out.extend_from_slice(&row.key);
    }
    for block in rows.chunks(BLOCK_CODES) {
        let mut codes = [&block[0].code; BLOCK_CODES];
        for (code, row) in codes.iter_mut().zip(block) {
            *code = &row.code;
        }
        write_block(bits, &codes[..block.len()], &mut out)?;
    }
    let columns: [fn(&RabitqCode) -> f32; 4] = [
        RabitqCode::residual_length,
        RabitqCode::alignment,
        RabitqCode::xbar_rc,
        RabitqCode::code_norm,
    ];
    let stored_columns = row_factor_bytes(bits) / FACTOR_BYTES;
    for factor in &columns[..stored_columns] {
        for row in rows {
            out.extend_from_slice(&factor(&row.code).to_le_bytes());
        }
    }
    Ok(out)
}

/// An opened, validated chunk. Its keys, code blocks and factors share the
/// allocation of the plaintext buffer.
#[derive(Debug)]
pub struct DecodedChunk {
    bytes: Vec<u8>,
    bits: CodeBits,
    rows: usize,
    codes_start: usize,
    factors_start: usize,
}

/// The live factors of a block from an opened chunk, in code order.
#[derive(Debug)]
pub struct BlockFactors<'a> {
    bits: CodeBits,
    columns: [&'a [[u8; FACTOR_BYTES]]; REQUIRED_FACTOR_COLUMNS],
    norm: NormColumn<'a>,
}

#[derive(Debug)]
enum NormColumn<'a> {
    Implicit(f32),
    Stored(&'a [[u8; FACTOR_BYTES]]),
}

impl BlockFactors<'_> {
    pub fn bits(&self) -> CodeBits {
        self.bits
    }

    /// Each row yields residual length, alignment, centroid projection and grid norm.
    pub fn values(&self) -> impl ExactSizeIterator<Item = [f32; 4]> + '_ {
        let [residuals, alignments, projections] = self.columns;
        residuals
            .iter()
            .zip(alignments)
            .zip(projections)
            .enumerate()
            .map(move |(slot, ((&residual, &alignment), &projection))| {
                let norm = match self.norm {
                    NormColumn::Implicit(norm) => norm,
                    NormColumn::Stored(norms) => f32::from_le_bytes(norms[slot]),
                };
                [
                    f32::from_le_bytes(residual),
                    f32::from_le_bytes(alignment),
                    f32::from_le_bytes(projection),
                    norm,
                ]
            })
    }
}

impl DecodedChunk {
    pub fn from_plaintext(bytes: Vec<u8>) -> Result<Self, ChunkError> {
        let Some(header) = bytes.first_chunk::<CHUNK_HEADER_BYTES>() else {
            return Err(ChunkError::ShortHeader {
                actual: bytes.len(),
            });
        };
        let bits = CodeBits::new(header[0])?;
        let count = u32::from_le_bytes(header[1..].try_into().unwrap());
        let rows = count as usize;
        let expected = chunk_bytes(bits, rows);
        if expected != Some(bytes.len()) {
            return Err(ChunkError::Length {
                rows: count,
                expected: expected.unwrap_or(usize::MAX),
                actual: bytes.len(),
            });
        }
        let chunk = Self {
            factors_start: bytes.len() - rows * row_factor_bytes(bits),
            bytes,
            bits,
            rows,
            codes_start: CHUNK_HEADER_BYTES + rows * CHUNK_KEY_BYTES,
        };
        for i in 0..rows {
            chunk.read_factors(i)?;
        }
        Ok(chunk)
    }

    pub fn bits(&self) -> CodeBits {
        self.bits
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    pub fn key(&self, i: usize) -> &[u8; CHUNK_KEY_BYTES] {
        assert!(i < self.rows);
        let start = CHUNK_HEADER_BYTES + i * CHUNK_KEY_BYTES;
        self.bytes[start..start + CHUNK_KEY_BYTES]
            .try_into()
            .unwrap()
    }

    pub fn code(&self, i: usize) -> CodeView<'_> {
        let factors = self.factors(i);
        self.block(i / BLOCK_CODES)
            .code(i % BLOCK_CODES, factors)
            .unwrap()
    }

    pub fn codes(&self) -> impl Iterator<Item = (&[u8; CHUNK_KEY_BYTES], CodeView<'_>)> {
        self.blocks().flat_map(move |(block, first_row)| {
            (0..block.live()).map(move |slot| {
                let i = first_row + slot;
                (self.key(i), block.code(slot, self.factors(i)).unwrap())
            })
        })
    }

    pub fn blocks(&self) -> impl Iterator<Item = (CodeBlock<'_>, usize)> {
        (0..self.rows.div_ceil(BLOCK_CODES)).map(move |i| (self.block(i), i * BLOCK_CODES))
    }

    /// Borrow the factors for a block's first row, as returned by [`Self::blocks`].
    pub fn block_factors(&self, first: usize) -> BlockFactors<'_> {
        assert!(first < self.rows && first.is_multiple_of(BLOCK_CODES));
        let live = (self.rows - first).min(BLOCK_CODES);
        let column = |index| {
            let start = self.factor_column_start(index) + first * FACTOR_BYTES;
            self.bytes[start..start + live * FACTOR_BYTES]
                .as_chunks::<FACTOR_BYTES>()
                .0
        };
        let norm = match self.bits.implicit_code_norm() {
            Some(norm) => NormColumn::Implicit(norm),
            None => NormColumn::Stored(column(REQUIRED_FACTOR_COLUMNS)),
        };
        BlockFactors {
            bits: self.bits,
            columns: std::array::from_fn(column),
            norm,
        }
    }

    pub fn factors(&self, i: usize) -> CodeFactors {
        assert!(i < self.rows);
        self.read_factors(i)
            .expect("factors are validated when the chunk opens")
    }

    fn factor_stride(&self) -> usize {
        self.rows * FACTOR_BYTES
    }

    fn factor_column_start(&self, column: usize) -> usize {
        self.factors_start + column * self.factor_stride()
    }

    fn read_factors(&self, i: usize) -> Result<CodeFactors, RabitqError> {
        let read = |column| {
            let start = self.factor_column_start(column) + i * FACTOR_BYTES;
            f32::from_le_bytes(self.bytes[start..start + FACTOR_BYTES].try_into().unwrap())
        };
        CodeFactors::new(
            read(0),
            read(1),
            read(2),
            self.bits.implicit_code_norm().unwrap_or_else(|| read(3)),
        )
    }

    fn block(&self, i: usize) -> CodeBlock<'_> {
        let size = self.bits.block_bytes();
        let start = self.codes_start + i * size;
        let live = (self.rows - i * BLOCK_CODES).min(BLOCK_CODES);
        CodeBlock::new(self.bits, &self.bytes[start..start + size], live).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::VECTOR_DIM;
    use crate::rabitq::{
        DistanceBounds, ListQuery, RabitqEncoder, RabitqQuery, RotatedCentroid, Rotation,
    };

    fn center() -> [f32; VECTOR_DIM] {
        std::array::from_fn(|lane| (lane % 13) as f32 - 6.0)
    }

    fn rotation() -> Rotation {
        Rotation::from_seed(3)
    }

    fn rows(bits: u8, count: u8) -> (CodeBits, Vec<ChunkRow>) {
        let width = CodeBits::new(bits).unwrap();
        let rotation = rotation();
        let centroid = RotatedCentroid::new(&rotation, &center()).unwrap();
        let encoder = RabitqEncoder::new(rotation, width);
        let rows = (0..count)
            .map(|i| {
                let vector: [f32; VECTOR_DIM] = std::array::from_fn(|lane| {
                    ((lane * 31 + usize::from(i) * 7) % 17) as f32 - 8.0
                });
                ChunkRow {
                    key: [i; CHUNK_KEY_BYTES],
                    code: encoder.encode(&vector, &centroid).unwrap(),
                }
            })
            .collect();
        (width, rows)
    }

    #[test]
    fn a_decoded_chunk_holds_its_codes_in_one_allocation() {
        let (bits, rows) = rows(1, 70);
        let bytes = encode(bits, &rows).unwrap();
        let base = bytes.as_ptr() as usize;
        let len = bytes.len();
        let in_buffer = |slice: &[u8]| {
            let start = slice.as_ptr() as usize;
            assert!(start >= base && start + slice.len() <= base + len);
        };
        let chunk = DecodedChunk::from_plaintext(bytes).unwrap();
        assert_eq!(chunk.bits(), bits);
        assert_eq!(chunk.rows(), rows.len());
        assert_eq!(chunk.byte_len(), len);
        assert_eq!(chunk_bytes(bits, rows.len()), Some(len));
        assert_eq!(
            chunk
                .blocks()
                .map(|(block, first)| (first, block.live()))
                .collect::<Vec<_>>(),
            [(0, 32), (32, 32), (64, 6)]
        );
        for (i, row) in rows.iter().enumerate() {
            in_buffer(chunk.key(i));
            in_buffer(chunk.code(i).block_bytes());
            assert_eq!(chunk.key(i), &row.key);
            let factors = chunk.factors(i);
            assert_eq!(
                factors.residual_length().to_bits(),
                row.code.residual_length().to_bits()
            );
            assert_eq!(
                factors.alignment().to_bits(),
                row.code.alignment().to_bits()
            );
            assert_eq!(factors.xbar_rc().to_bits(), row.code.xbar_rc().to_bits());
            assert_eq!(
                factors.code_norm().to_bits(),
                row.code.code_norm().to_bits()
            );
        }
        assert!(chunk
            .codes()
            .map(|(key, _)| key)
            .eq(rows.iter().map(|row| &row.key)));
        assert_eq!(row_bytes(bits), 156);
        let full = DecodedChunk::from_plaintext(encode(bits, &rows[..64]).unwrap()).unwrap();
        assert_eq!(full.byte_len() - CHUNK_HEADER_BYTES, 64 * 156);
    }

    fn distance_bits(bounds: DistanceBounds) -> [u32; 3] {
        [
            bounds.estimate.to_bits(),
            bounds.lower.to_bits(),
            bounds.upper.to_bits(),
        ]
    }

    #[test]
    fn a_decoded_chunk_scores_like_the_codes_it_was_encoded_from() {
        let rotation = rotation();
        let centroid = RotatedCentroid::new(&rotation, &center()).unwrap();
        let query = std::array::from_fn(|i| ((i * 37) % 19) as f32 - 9.0);
        let query = RabitqQuery::new(&query, &rotation).unwrap();
        let list = ListQuery::new(&query, &centroid).unwrap();
        for width in [1, 3, CodeBits::MAX] {
            let (bits, rows) = rows(width, (BLOCK_CODES + 2) as u8);
            let chunk = DecodedChunk::from_plaintext(encode(bits, &rows).unwrap()).unwrap();
            for (block, first) in chunk.blocks() {
                let factors = chunk.block_factors(first);
                assert_eq!(factors.bits(), bits);
                assert_eq!(factors.values().len(), block.live());
                for (slot, values) in factors.values().enumerate() {
                    let code = &rows[first + slot].code;
                    assert_eq!(
                        values.map(f32::to_bits),
                        [
                            code.residual_length(),
                            code.alignment(),
                            code.xbar_rc(),
                            code.code_norm()
                        ]
                        .map(f32::to_bits),
                    );
                }
            }
            let mut single = Vec::with_capacity(bits.block_bytes());
            for (i, row) in rows.iter().enumerate() {
                let code = &row.code;
                let factors = CodeFactors::new(
                    code.residual_length(),
                    code.alignment(),
                    code.xbar_rc(),
                    code.code_norm(),
                )
                .unwrap();
                single.clear();
                write_block(bits, &[code], &mut single).unwrap();
                let block = CodeBlock::new(bits, &single, 1).unwrap();
                let view = block.code(0, factors).unwrap();
                assert_eq!(
                    distance_bits(list.score(&chunk.code(i))),
                    distance_bits(list.score(&view)),
                    "{width} bits, row {i}",
                );
            }
        }
    }

    #[test]
    fn an_empty_chunk_has_only_its_header_and_no_views() {
        let bits = CodeBits::new(1).unwrap();
        let chunk = DecodedChunk::from_plaintext(encode(bits, &[]).unwrap()).unwrap();
        assert_eq!(chunk.rows(), 0);
        assert_eq!(chunk.byte_len(), CHUNK_HEADER_BYTES);
        assert!(chunk.codes().next().is_none());
        assert!(chunk.blocks().next().is_none());
        assert_eq!(chunk_bytes(bits, usize::MAX), None);
    }

    #[test]
    fn every_truncation_and_every_overlong_chunk_is_refused() {
        let (width, rows) = rows(1, 2);
        let bytes = encode(width, &rows).unwrap();
        for cut in 0..bytes.len() {
            let err = DecodedChunk::from_plaintext(bytes[..cut].to_vec()).unwrap_err();
            if cut < CHUNK_HEADER_BYTES {
                assert_eq!(err, ChunkError::ShortHeader { actual: cut });
            } else {
                assert_eq!(
                    err,
                    ChunkError::Length {
                        rows: 2,
                        expected: bytes.len(),
                        actual: cut
                    }
                );
            }
        }
        let mut longer = bytes;
        longer.push(0);
        assert!(matches!(
            DecodedChunk::from_plaintext(longer),
            Err(ChunkError::Length { .. })
        ));
    }

    #[test]
    fn a_chunk_refuses_mixed_widths_and_invalid_rows() {
        let (one, mut mixed) = rows(1, 1);
        mixed.extend(rows(2, 1).1);
        assert_eq!(
            encode(one, &mixed),
            Err(ChunkError::MixedBits { bits: 1, found: 2 })
        );

        let (width, rows) = rows(3, 2);
        let bytes = encode(width, &rows).unwrap();
        let mut invalid = bytes.clone();
        invalid[0] = 0;
        assert_eq!(
            DecodedChunk::from_plaintext(invalid).unwrap_err(),
            ChunkError::Code(RabitqError::BitsOutOfRange { bits: 0 })
        );
        let factor_start = bytes.len() - rows.len() * row_factor_bytes(width);
        let float_bytes = std::mem::size_of::<f32>();
        for (column, (value, error)) in [
            (-1.0_f32, RabitqError::ResidualLength),
            (0.0, RabitqError::Alignment),
            (f32::NAN, RabitqError::Factor),
            (0.0, RabitqError::Factor),
        ]
        .into_iter()
        .enumerate()
        {
            let mut invalid = bytes.clone();
            let at = factor_start + (column * rows.len() + rows.len() - 1) * float_bytes;
            invalid[at..at + float_bytes].copy_from_slice(&value.to_le_bytes());
            assert_eq!(
                DecodedChunk::from_plaintext(invalid).unwrap_err(),
                ChunkError::Code(error)
            );
        }
    }
}
