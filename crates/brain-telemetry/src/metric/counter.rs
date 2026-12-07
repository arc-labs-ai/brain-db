#[cfg(feature = "enabled")]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// Relaxed suffices for independent metric values whose cross-cell snapshots may be torn.

/// Multi-writer unsigned counter with allocation-free, wrapping updates.
#[derive(Debug, Default)]
pub struct Counter {
    #[cfg(feature = "enabled")]
    value: AtomicU64,
}

impl Counter {
    /// Creates a zero counter without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "enabled")]
            value: AtomicU64::new(0),
        }
    }

    /// Adds an amount with one relaxed atomic update when enabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn add(&self, amount: u64) {
        #[cfg(feature = "enabled")]
        self.value.fetch_add(amount, Relaxed);
        #[cfg(not(feature = "enabled"))]
        let _ = amount;
    }

    /// Adds one with the cost of [Self::add].
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn inc(&self) {
        self.add(1);
    }

    /// Reads the count with one relaxed load, or returns zero when disabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn get(&self) -> u64 {
        #[cfg(feature = "enabled")]
        return self.value.load(Relaxed);
        #[cfg(not(feature = "enabled"))]
        0
    }
}

/// Unsigned counter for a `per_thread!` slot, initialized to zero by [Default].
///
/// Only the slot's owning thread may write. Scrapers may read concurrently.
/// Updates wrap and take one relaxed load and store without allocating.
#[derive(Debug, Default)]
pub struct LocalCounter {
    #[cfg(feature = "enabled")]
    value: AtomicU64,
}

impl LocalCounter {
    /// Adds an amount from the owning thread with a relaxed load and store when enabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn add(&self, amount: u64) {
        #[cfg(feature = "enabled")]
        self.value
            .store(self.value.load(Relaxed).wrapping_add(amount), Relaxed);
        #[cfg(not(feature = "enabled"))]
        let _ = amount;
    }

    /// Adds one from the owning thread with the cost of [Self::add].
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn inc(&self) {
        self.add(1);
    }

    /// Reads the count with one relaxed load, or returns zero when disabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn get(&self) -> u64 {
        #[cfg(feature = "enabled")]
        return self.value.load(Relaxed);
        #[cfg(not(feature = "enabled"))]
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ENABLED;
    use std::mem::size_of;

    #[test]
    fn counter_adds() {
        let counter = Counter::new();
        assert_eq!(counter.get(), 0);
        counter.add(4);
        counter.inc();
        assert_eq!(counter.get(), if ENABLED { 5 } else { 0 });
        if !ENABLED {
            assert_eq!(size_of::<Counter>(), 0);
        }
    }

    #[test]
    fn local_counter_adds() {
        let counter = LocalCounter::default();
        assert_eq!(counter.get(), 0);
        counter.add(u64::MAX);
        assert_eq!(counter.get(), if ENABLED { u64::MAX } else { 0 });
        counter.inc();
        assert_eq!(counter.get(), 0);
        if !ENABLED {
            assert_eq!(size_of::<LocalCounter>(), 0);
        }
    }
}
