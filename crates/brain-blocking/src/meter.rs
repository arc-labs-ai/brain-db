//! What a pool has measured about its jobs and about the process.

use std::time::{Duration, Instant};

use crate::clock;

/// A job's smoothed wall time and CPU time.
///
/// Each new job moves the estimate an eighth of the way to its own figure: the
/// gain RFC 6298 §2 gives a smoothed round-trip time, which follows a sustained
/// change within a few dozen samples without one outlier swinging it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Meter {
    service_ns: u64,
    busy_ns: u64,
    measured: bool,
}

impl Meter {
    /// Fold in one job that took `service` of wall time and ran `busy` of
    /// CPU time.
    pub fn record(&mut self, service: Duration, busy: Duration) {
        let service = nanos(service);
        let busy = nanos(busy);
        if self.measured {
            self.service_ns = smooth(self.service_ns, service);
            self.busy_ns = smooth(self.busy_ns, busy);
        } else {
            self.service_ns = service;
            self.busy_ns = busy;
            self.measured = true;
        }
    }

    /// The wall time a job takes once a lane has it.
    #[must_use]
    pub fn service(&self) -> Duration {
        Duration::from_nanos(self.service_ns)
    }

    /// The CPU time a job runs.
    #[must_use]
    pub fn busy(&self) -> Duration {
        Duration::from_nanos(self.busy_ns)
    }
}

/// The process's recent CPU use, read at most once per window.
#[derive(Debug)]
pub struct ProcessLoad {
    at: Instant,
    cpu: Duration,
    used: Duration,
    over: Duration,
}

impl ProcessLoad {
    /// Start measuring from now.
    #[must_use]
    pub fn new() -> Self {
        Self {
            at: Instant::now(),
            cpu: clock::process_cpu(),
            used: Duration::ZERO,
            over: Duration::ZERO,
        }
    }

    /// Whether the process has CPU left on `cores` cores for one more job
    /// running `busy` of every `service`. The reading is refreshed when
    /// `window` has passed since the last one; until a window has passed the
    /// process counts as idle.
    pub fn has_room(
        &mut self,
        now: Instant,
        window: Duration,
        cores: usize,
        busy: Duration,
        service: Duration,
    ) -> bool {
        let elapsed = now.saturating_duration_since(self.at);
        if elapsed >= window && !elapsed.is_zero() {
            let cpu = clock::process_cpu();
            self.used = cpu.saturating_sub(self.cpu);
            self.over = elapsed;
            self.cpu = cpu;
            self.at = now;
        }
        if self.over.is_zero() || service.is_zero() {
            return true;
        }
        // used/over + busy/service <= cores, without division.
        let (used, over) = (self.used.as_nanos(), self.over.as_nanos());
        let (busy, service) = (busy.min(service).as_nanos(), service.as_nanos());
        used * service + busy * over <= cores as u128 * over * service
    }
}

impl Default for ProcessLoad {
    fn default() -> Self {
        Self::new()
    }
}

fn smooth(estimate: u64, sample: u64) -> u64 {
    let estimate = u128::from(estimate);
    u64::try_from((estimate * 7 + u128::from(sample)) / 8).unwrap_or(u64::MAX)
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_estimate_moves_an_eighth_of_the_way_to_each_job() {
        let mut meter = Meter::default();
        meter.record(Duration::from_millis(8), Duration::from_millis(8));
        assert_eq!(meter.service(), Duration::from_millis(8));
        meter.record(Duration::from_millis(16), Duration::ZERO);
        assert_eq!(meter.service(), Duration::from_millis(9));
        assert_eq!(meter.busy(), Duration::from_millis(7));
    }

    #[test]
    fn a_process_using_every_core_has_no_room() {
        let mut load = ProcessLoad::new();
        let start = load.at;
        load.used = Duration::from_secs(4);
        load.over = Duration::from_secs(1);
        let ms = Duration::from_millis;
        // The window has not passed, so the reading stands.
        assert!(!load.has_room(start, Duration::from_secs(60), 4, ms(1), ms(10)));
        assert!(load.has_room(start, Duration::from_secs(60), 5, ms(10), ms(10)));
        assert!(load.has_room(start, Duration::from_secs(60), 4, ms(0), ms(10)));
    }
}
