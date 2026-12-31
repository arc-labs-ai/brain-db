//! The widening delay between a failed extraction attempt and its retry.

use std::time::Duration;

/// How long a failed attempt waits before its retry: `base` after the first
/// failure, doubling with each further failure, never longer than `cap`.
///
/// It paces the extraction worker's in-memory retry ladders: apply and gate
/// infrastructure retries, classifier progress retries, exact-space attempts
/// (detection catch-up included) and pending abandonments. It does not pace
/// the durable transient-extraction ladder on a memory's audit row, which
/// follows `brain_metadata::retry_backoff_nanos`. A retry it paces is never
/// due sooner than `base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetryBackoff {
    base_nanos: u64,
    cap_nanos: u64,
}

/// A backoff whose first delay is zero or longer than its cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum RetryBackoffInvalid {
    #[error("retry backoff base must be positive")]
    ZeroBase,
    #[error("retry backoff base {base_nanos} ns exceeds its cap {cap_nanos} ns")]
    BaseAboveCap { base_nanos: u64, cap_nanos: u64 },
}

impl RetryBackoff {
    pub fn new(base: Duration, cap: Duration) -> Result<Self, RetryBackoffInvalid> {
        let base_nanos = u64::try_from(base.as_nanos()).unwrap_or(u64::MAX);
        let cap_nanos = u64::try_from(cap.as_nanos()).unwrap_or(u64::MAX);
        if base_nanos == 0 {
            return Err(RetryBackoffInvalid::ZeroBase);
        }
        if base_nanos > cap_nanos {
            return Err(RetryBackoffInvalid::BaseAboveCap {
                base_nanos,
                cap_nanos,
            });
        }
        Ok(Self {
            base_nanos,
            cap_nanos,
        })
    }

    /// The delay after the `attempts`-th failure: `min(cap, base << (attempts - 1))`.
    pub fn delay_nanos(self, attempts: u32) -> u64 {
        let shift = attempts.saturating_sub(1).min(63);
        self.base_nanos
            .saturating_mul(1u64 << shift)
            .min(self.cap_nanos)
    }

    pub fn base_nanos(self) -> u64 {
        self.base_nanos
    }

    pub fn cap_nanos(self) -> u64 {
        self.cap_nanos
    }
}

impl Default for RetryBackoff {
    /// Policy: the first retry follows a transient fault after five seconds,
    /// and the one-minute cap holds a write that keeps failing to about one
    /// attempt a minute until its attempt budget is spent.
    fn default() -> Self {
        Self {
            base_nanos: 5_000_000_000,
            cap_nanos: 60_000_000_000,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{RetryBackoff, RetryBackoffInvalid};
    use std::time::Duration;

    #[test]
    fn delays_double_from_the_base_up_to_the_cap() {
        let backoff = RetryBackoff::new(Duration::from_secs(2), Duration::from_secs(9)).unwrap();
        let delays: Vec<_> = (0..=5).map(|n| backoff.delay_nanos(n)).collect();
        let second = 1_000_000_000;
        assert_eq!(
            delays,
            [
                2 * second,
                2 * second,
                4 * second,
                8 * second,
                9 * second,
                9 * second
            ]
        );
        assert_eq!(backoff.delay_nanos(u32::MAX), 9 * second);
    }

    #[test]
    fn a_backoff_refuses_a_zero_base_or_a_base_above_its_cap() {
        assert_eq!(
            RetryBackoff::new(Duration::ZERO, Duration::from_secs(1)),
            Err(RetryBackoffInvalid::ZeroBase)
        );
        assert!(matches!(
            RetryBackoff::new(Duration::from_secs(2), Duration::from_secs(1)),
            Err(RetryBackoffInvalid::BaseAboveCap { .. })
        ));
    }
}
