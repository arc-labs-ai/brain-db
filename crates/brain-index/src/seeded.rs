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
}
