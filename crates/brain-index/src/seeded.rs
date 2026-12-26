//! A reproducible stream of random bits drawn from a seed.
//!
//! Every value is read from the BLAKE3 extendable output of the seed under a
//! caller-named derivation context, so two streams with the same context and
//! seed yield the same bits on every machine, and streams with different
//! contexts are independent.

/// Reproducible random bits for one (context, seed) pair.
pub struct SeededStream {
    reader: blake3::OutputReader,
}

impl SeededStream {
    /// The stream of `seed` under `context`, a fixed string naming its use.
    pub fn new(context: &str, seed: u64) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key(context);
        hasher.update(&seed.to_le_bytes());
        Self {
            reader: hasher.finalize_xof(),
        }
    }

    /// Fill `out` with the stream's next bytes.
    pub fn fill(&mut self, out: &mut [u8]) {
        self.reader.fill(out);
    }

    /// The stream's next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        let mut bytes = [0_u8; 8];
        self.reader.fill(&mut bytes);
        u64::from_le_bytes(bytes)
    }

    /// A uniform value in `[0, 1)` with the 53 bits an `f64` mantissa holds.
    pub fn next_unit(&mut self) -> f64 {
        // An f64 carries 53 significant bits (IEEE 754 binary64), so the top 53
        // bits of a draw, scaled by 2^-53, are exactly uniform on [0, 1).
        let mantissa = self.next_u64() >> (u64::BITS - f64::MANTISSA_DIGITS);
        // Exact: the mantissa fits in 53 bits, and EPSILON / 2 is 2^-53.
        mantissa as f64 * (f64::EPSILON / 2.0)
    }

    /// A uniform index in `0..len`, for `len > 0`.
    pub fn next_index(&mut self, len: usize) -> usize {
        // Lemire's multiply-shift reduction of a 64-bit draw onto 0..len; its
        // bias is at most len / 2^64.
        let wide = u128::from(self.next_u64()) * (len as u128);
        usize::try_from(wide >> u64::BITS).unwrap_or(0)
    }
}
