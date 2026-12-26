//! Record timestamps and transaction time sources.
//!
//! Handlers and the writer stamp records with Unix nanoseconds. Transaction
//! idle expiry and replay retention use a separate monotonic clock.

use std::time::{SystemTime, UNIX_EPOCH};

/// Current wall-clock as unix-nanoseconds, saturating at 0 on a
/// pre-epoch clock (never panics).
#[must_use]
pub fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Time source for transaction idle deadlines, replay retention and response stamps.
/// Monotonic samples must never move backwards for the lifetime of a store.
pub trait TxnClock: Send + Sync {
    fn monotonic_now(&self) -> std::time::Instant;
    fn unix_nanos(&self) -> u64;
}

/// System time adapter for transaction stores.
#[derive(Default)]
pub struct SystemTxnClock;

impl TxnClock for SystemTxnClock {
    fn monotonic_now(&self) -> std::time::Instant {
        std::time::Instant::now()
    }

    fn unix_nanos(&self) -> u64 {
        now_unix_nanos()
    }
}
