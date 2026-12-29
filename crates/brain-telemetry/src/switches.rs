use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

/// Process-wide runtime controls shared by shard recorders and exporters.
pub struct TelemetrySwitches {
    counters: AtomicBool,
    tracing: AtomicBool,
    sample_ppm: AtomicU32,
    slow_threshold_us: AtomicU32,
}

impl TelemetrySwitches {
    #[must_use]
    pub fn new(counters: bool, tracing: bool, sample_ppm: u32, slow_threshold_us: u32) -> Self {
        Self {
            counters: AtomicBool::new(counters),
            tracing: AtomicBool::new(tracing),
            sample_ppm: AtomicU32::new(sample_ppm.min(1_000_000)),
            slow_threshold_us: AtomicU32::new(slow_threshold_us),
        }
    }

    #[must_use]
    pub fn counters_enabled(&self) -> bool {
        cfg!(feature = "telemetry") && self.counters.load(Relaxed)
    }

    #[must_use]
    pub fn tracing_enabled(&self) -> bool {
        cfg!(feature = "telemetry") && self.tracing.load(Relaxed)
    }

    #[must_use]
    pub fn sampler(&self) -> crate::Sampler {
        crate::Sampler::new(
            self.sample_ppm.load(Relaxed),
            self.slow_threshold_us.load(Relaxed),
        )
    }

    pub fn set_counters(&self, enabled: bool) {
        self.counters.store(enabled, Relaxed);
    }

    pub fn set_tracing(&self, enabled: bool) {
        self.tracing.store(enabled, Relaxed);
    }

    pub fn set_sample_ppm(&self, sample_ppm: u32) {
        self.sample_ppm.store(sample_ppm.min(1_000_000), Relaxed);
    }

    pub fn set_slow_threshold_us(&self, threshold: u32) {
        self.slow_threshold_us.store(threshold, Relaxed);
    }
}
