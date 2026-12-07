#[cfg(feature = "enabled")]
use std::sync::atomic::{AtomicI64, Ordering::Relaxed};

// Relaxed suffices for independent metric values whose cross-cell snapshots may be torn.

/// Multi-writer signed gauge with allocation-free updates.
#[derive(Debug, Default)]
pub struct Gauge {
    #[cfg(feature = "enabled")]
    value: AtomicI64,
}

impl Gauge {
    /// Creates a zero gauge without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "enabled")]
            value: AtomicI64::new(0),
        }
    }

    /// Replaces the value with one relaxed store when enabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn set(&self, value: i64) {
        #[cfg(feature = "enabled")]
        self.value.store(value, Relaxed);
        #[cfg(not(feature = "enabled"))]
        let _ = value;
    }

    /// Adds a signed amount with one relaxed, wrapping atomic update when enabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn add(&self, amount: i64) {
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

    /// Subtracts one with the cost of [Self::add].
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn dec(&self) {
        self.add(-1);
    }

    /// Reads the value with one relaxed load, or returns zero when disabled.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn get(&self) -> i64 {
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
    fn gauge_moves_both_ways() {
        let gauge = Gauge::new();
        assert_eq!(gauge.get(), 0);
        gauge.set(-3);
        gauge.add(5);
        gauge.inc();
        assert_eq!(gauge.get(), if ENABLED { 3 } else { 0 });
        gauge.dec();
        gauge.add(-4);
        assert_eq!(gauge.get(), if ENABLED { -2 } else { 0 });
        if !ENABLED {
            assert_eq!(size_of::<Gauge>(), 0);
        }
    }
}
