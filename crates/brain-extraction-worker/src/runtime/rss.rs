use std::io;

use crate::protocol::Failure;

pub struct MemoryBudget {
    limit: u64,
    page_size: u64,
    metrics: Option<super::AdmissionMetrics>,
    activations: std::sync::OnceLock<u64>,
}

impl MemoryBudget {
    pub fn new(megabytes: usize) -> io::Result<Self> {
        // SAFETY: sysconf reads the platform page size and takes no pointers.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_size <= 0 {
            return Err(io::Error::last_os_error());
        }
        let limit = (megabytes as u64)
            .checked_mul(1024 * 1024)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "RSS limit overflows"))?;
        Ok(Self {
            limit,
            page_size: page_size as u64,
            metrics: None,
            activations: std::sync::OnceLock::new(),
        })
    }

    pub fn with_metrics(mut self, metrics: super::AdmissionMetrics) -> Self {
        self.metrics = Some(metrics);
        self
    }

    pub fn metrics(&self) -> Option<&super::AdmissionMetrics> {
        self.metrics.as_ref()
    }

    pub fn check(&self) -> Result<(), Failure> {
        self.admit(self.sample()?)
    }

    pub fn check_after_wave(&self) -> Result<(), Failure> {
        let rss = self.sample()?;
        self.admit(rss)?;
        #[cfg(target_env = "gnu")]
        if self
            .activations
            .get()
            .is_some_and(|available| rss > self.limit - available)
        {
            // SAFETY: glibc trims free allocator pages. Every worker forward has joined.
            let released = unsafe { libc::malloc_trim(0) };
            if released != 0 {
                tracing::debug!(
                    resident_bytes = rss,
                    "released free extraction allocator pages"
                );
            }
        }
        Ok(())
    }

    fn sample(&self) -> Result<u64, Failure> {
        self.resident_bytes().map_err(|error| {
            tracing::warn!(%error, "worker RSS unavailable");
            Failure::internal()
        })
    }

    fn admit(&self, rss: u64) -> Result<(), Failure> {
        if rss > self.limit {
            return Err(Failure::memory_limit());
        }
        Ok(())
    }

    pub fn activation_bytes(&self) -> Result<u64, Failure> {
        if let Some(&available) = self.activations.get() {
            return Ok(available);
        }
        const HEADROOM: u64 = 32 * 1024 * 1024;
        let resident = self.sample()?;
        let available = self.limit.saturating_sub(resident).saturating_sub(HEADROOM);
        tracing::debug!(
            resident_bytes = resident,
            activation_bytes = available,
            "extraction worker activation budget"
        );
        Ok(*self.activations.get_or_init(|| available))
    }

    fn resident_bytes(&self) -> io::Result<u64> {
        let usage = std::fs::read_to_string("/proc/self/statm")?;
        usage
            .split_whitespace()
            .nth(1)
            .and_then(|pages| pages.parse::<u64>().ok())
            .and_then(|pages| pages.checked_mul(self.page_size))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid resident page count")
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_limit_refusal() {
        let budget = MemoryBudget::new(1).expect("page size");
        assert!(budget.admit(1024 * 1024).is_ok());
        let error = budget.admit(1024 * 1024 + 1).expect_err("above RSS limit");
        let response = crate::protocol::Response::new(42, Err(error));
        let value = serde_json::to_value(response).expect("serialize response");
        assert_eq!(value["err"]["code"], "memory_limit");
        assert_eq!(value["err"]["retryable"], true);
    }
}
