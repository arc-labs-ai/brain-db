use brain_protocol::envelope::ServerRequestId;

#[derive(Clone, Copy, Debug)]
pub struct Sampler {
    sample_ppm: u32,
    slow_threshold_us: u32,
}

impl Sampler {
    #[must_use]
    pub fn new(sample_ppm: u32, slow_threshold_us: u32) -> Self {
        Self {
            sample_ppm: sample_ppm.min(1_000_000),
            slow_threshold_us,
        }
    }

    #[must_use]
    pub fn keeps(
        self,
        id: ServerRequestId,
        parent_sampled: bool,
        refused: bool,
        total_us: u64,
    ) -> bool {
        parent_sampled || refused || total_us >= u64::from(self.slow_threshold_us) || {
            let hash = blake3::hash(&id.0.to_be_bytes());
            let (first, _) = hash
                .as_bytes()
                .split_first_chunk::<8>()
                .expect("hash is 32 bytes");
            u64::from_be_bytes(*first) % 1_000_000 < u64::from(self.sample_ppm)
        }
    }
}
