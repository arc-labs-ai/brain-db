use std::io;

use crate::protocol::Failure;

pub struct MemoryBudget {
    limit: u64,
    page_size: u64,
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
        })
    }

    pub fn check(&self) -> Result<(), Failure> {
        let rss = self.resident_bytes().map_err(|error| {
            tracing::warn!(%error, "worker RSS unavailable");
            Failure::internal()
        })?;
        self.admit(rss)
    }

    fn admit(&self, rss: u64) -> Result<(), Failure> {
        if rss > self.limit {
            return Err(Failure::memory_limit());
        }
        Ok(())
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
