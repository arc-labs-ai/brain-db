//! How many log bytes a shard may append before it checkpoints.
//!
//! A restart replays every log byte appended since the last checkpoint began.
//! The operator bounds how long that replay may take, the boot replay budget.
//! This module turns a measured replay throughput and that budget into the
//! largest number of log bytes a shard may append before it checkpoints, and
//! the cadence at which the checkpoint worker compares the two.

use std::time::Duration;

/// The boot replay budget a deployment gets when its `[server]` config names
/// none: a restart replays the log for at most 5 s. This is the operator's
/// availability target (approved 2026-12-24), not a property of the machine.
pub const DEFAULT_BOOT_REPLAY_BUDGET: Duration = Duration::from_secs(5);

/// Replay throughput measured over the boots of one shard, in log bytes per
/// second.
///
/// Each boot that read log bytes contributes one sample: the bytes recovery
/// read divided by the wall time recovery took. Samples are weighted by that
/// time, so the mean is the aggregate throughput (all bytes over all seconds)
/// and a short boot dominated by fixed costs moves it little.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayRate {
    samples: u64,
    seconds: f64,
    mean: f64,
    weighted_square_deviation: f64,
    slowest: f64,
}

/// The persisted form of a [`ReplayRate`]. [`ReplayRate::from_parts`] refuses
/// a set of parts no sequence of samples could produce.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayRateParts {
    pub samples: u64,
    pub seconds: f64,
    pub mean: f64,
    pub weighted_square_deviation: f64,
    pub slowest: f64,
}

impl ReplayRate {
    /// The rate of one boot that read `bytes` of log in `elapsed`. `None` when
    /// the boot read nothing or took no measurable time: such a boot says
    /// nothing about throughput.
    #[must_use]
    pub fn measured(bytes: u64, elapsed: Duration) -> Option<Self> {
        let (rate, seconds) = sample(bytes, elapsed)?;
        Some(Self {
            samples: 1,
            seconds,
            mean: rate,
            weighted_square_deviation: 0.0,
            slowest: rate,
        })
    }

    /// This rate with one more boot folded in. A boot that read nothing leaves
    /// it unchanged.
    ///
    /// The time-weighted mean and squared deviation are updated incrementally
    /// (West, "Updating mean and variance estimates", CACM 22(9), 1979).
    #[must_use]
    pub fn with_sample(self, bytes: u64, elapsed: Duration) -> Self {
        let Some((rate, seconds)) = sample(bytes, elapsed) else {
            return self;
        };
        let total = self.seconds + seconds;
        let delta = rate - self.mean;
        let mean = self.mean + delta * seconds / total;
        Self {
            samples: self.samples.saturating_add(1),
            seconds: total,
            mean,
            weighted_square_deviation: self.weighted_square_deviation
                + seconds * delta * (rate - mean),
            slowest: self.slowest.min(rate),
        }
    }

    /// Rebuilds a persisted rate. `None` when the parts are not finite, not
    /// positive where a measured rate must be, or count no sample.
    #[must_use]
    pub fn from_parts(parts: ReplayRateParts) -> Option<Self> {
        let finite = [
            parts.seconds,
            parts.mean,
            parts.weighted_square_deviation,
            parts.slowest,
        ]
        .iter()
        .all(|v| v.is_finite());
        let valid = finite
            && parts.samples > 0
            && parts.seconds > 0.0
            && parts.slowest > 0.0
            && parts.mean > 0.0
            && parts.weighted_square_deviation >= 0.0;
        valid.then_some(Self {
            samples: parts.samples,
            seconds: parts.seconds,
            mean: parts.mean,
            weighted_square_deviation: parts.weighted_square_deviation,
            slowest: parts.slowest,
        })
    }

    #[must_use]
    pub fn parts(&self) -> ReplayRateParts {
        ReplayRateParts {
            samples: self.samples,
            seconds: self.seconds,
            mean: self.mean,
            weighted_square_deviation: self.weighted_square_deviation,
            slowest: self.slowest,
        }
    }

    #[must_use]
    pub fn samples(&self) -> u64 {
        self.samples
    }

    /// Aggregate throughput: all bytes replayed over all seconds spent.
    #[must_use]
    pub fn mean_bytes_per_sec(&self) -> f64 {
        self.mean
    }

    /// Time-weighted standard deviation of the per-boot rates.
    #[must_use]
    pub fn std_dev_bytes_per_sec(&self) -> f64 {
        (self.weighted_square_deviation / self.seconds).sqrt()
    }

    /// The throughput a checkpoint interval may assume: the mean less a margin
    /// of `sqrt(n - 1)` standard deviations, `n` the number of boots measured.
    ///
    /// With that margin, Cantelli's inequality bounds the share of measured
    /// replay time that ran slower than the floor by `1 / (1 + (n - 1)) = 1/n`,
    /// and when every boot took equal time Samuelson's inequality places every
    /// measured boot at or above it. One boot has no spread and the floor is
    /// that boot's rate. A spread wide enough to put the floor at or below zero
    /// falls back to the slowest boot measured.
    #[must_use]
    pub fn floor_bytes_per_sec(&self) -> f64 {
        let margin = ((self.samples.saturating_sub(1)) as f64).sqrt();
        let floor = self.mean - margin * self.std_dev_bytes_per_sec();
        if floor > 0.0 {
            floor
        } else {
            self.slowest
        }
    }
}

fn sample(bytes: u64, elapsed: Duration) -> Option<(f64, f64)> {
    let seconds = elapsed.as_secs_f64();
    (bytes > 0 && seconds > 0.0).then(|| (bytes as f64 / seconds, seconds))
}

/// When the checkpoint worker looks at the log, and how many bytes since the
/// last checkpoint make one due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointInterval {
    wal_bytes: u64,
    poll: Duration,
}

impl CheckpointInterval {
    /// Log bytes appended since the last checkpoint began at which the next
    /// checkpoint is due.
    #[must_use]
    pub fn wal_bytes(&self) -> u64 {
        self.wal_bytes
    }

    /// How often the checkpoint worker compares the log against
    /// [`Self::wal_bytes`].
    #[must_use]
    pub fn poll(&self) -> Duration {
        self.poll
    }

    /// Whether `since_checkpoint` log bytes make a checkpoint due. A log that
    /// gained nothing since the last checkpoint has nothing to bound.
    #[must_use]
    pub fn is_due(&self, since_checkpoint: u64) -> bool {
        since_checkpoint > 0 && since_checkpoint >= self.wal_bytes
    }
}

/// The checkpoint interval that keeps a restart's replay within `budget` when
/// replay runs at no less than `replay_bytes_per_sec`.
///
/// A restart replays the bytes the threshold admits plus whatever the shard
/// appended between the poll that last found the log under the threshold and
/// the crash. The second share replays within one poll period because a shard
/// cannot append faster than it replays: replaying a record applies the same
/// state change its write applied, without the client round trip or the sync
/// wait. So the threshold covers `budget - poll` at the floor rate, and the
/// overshoot covers `poll`.
///
/// The poll period is half the budget. A saturated shard checkpoints once per
/// `budget - poll` and polls once per `poll`, and `1/poll + 1/(budget - poll)`
/// is smallest at `poll = budget / 2`.
#[must_use]
pub fn checkpoint_interval(replay_bytes_per_sec: f64, budget: Duration) -> CheckpointInterval {
    let poll = budget / 2;
    let threshold_share = budget.saturating_sub(poll).as_secs_f64();
    let wal_bytes = if replay_bytes_per_sec.is_finite() && replay_bytes_per_sec > 0.0 {
        // `as` saturates at u64::MAX and truncates toward zero, which keeps the
        // threshold at or under the bytes the share replays.
        (replay_bytes_per_sec * threshold_share) as u64
    } else {
        0
    };
    CheckpointInterval { wal_bytes, poll }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn rate_of(samples: &[(u64, Duration)]) -> Option<ReplayRate> {
        let (first, rest) = samples.split_first()?;
        let start = ReplayRate::measured(first.0, first.1)?;
        Some(rest.iter().fold(start, |rate, (bytes, elapsed)| {
            rate.with_sample(*bytes, *elapsed)
        }))
    }

    #[test]
    fn a_boot_that_read_nothing_is_not_a_measurement() {
        assert_eq!(ReplayRate::measured(0, Duration::from_secs(1)), None);
        assert_eq!(ReplayRate::measured(1, Duration::ZERO), None);
        let rate = ReplayRate::measured(1_000, Duration::from_secs(1)).unwrap();
        assert_eq!(rate.with_sample(0, Duration::from_secs(9)), rate);
    }

    #[test]
    fn the_mean_is_all_bytes_over_all_seconds() {
        let rate = rate_of(&[
            (4_000, Duration::from_secs(1)),
            (2_000, Duration::from_secs(3)),
        ])
        .unwrap();
        assert!((rate.mean_bytes_per_sec() - 1_500.0).abs() < 1e-9);
    }

    #[test]
    fn persisted_parts_round_trip_and_impossible_parts_are_refused() {
        let rate = rate_of(&[
            (4_000, Duration::from_secs(1)),
            (2_000, Duration::from_secs(3)),
        ])
        .unwrap();
        assert_eq!(ReplayRate::from_parts(rate.parts()), Some(rate));
        let mut parts = rate.parts();
        parts.seconds = -1.0;
        assert_eq!(ReplayRate::from_parts(parts), None);
        let mut parts = rate.parts();
        parts.samples = 0;
        assert_eq!(ReplayRate::from_parts(parts), None);
        let mut parts = rate.parts();
        parts.mean = f64::NAN;
        assert_eq!(ReplayRate::from_parts(parts), None);
    }

    #[test]
    fn an_unmeasured_rate_admits_no_bytes() {
        let interval = checkpoint_interval(0.0, DEFAULT_BOOT_REPLAY_BUDGET);
        assert_eq!(interval.wal_bytes(), 0);
        assert!(interval.is_due(1));
        assert!(!interval.is_due(0), "an unchanged log needs no checkpoint");
    }

    proptest! {
        /// For any measured boots and any budget, the threshold replays at the
        /// floor within `budget - poll`, the poll overshoot within `poll`, and
        /// the floor's variance margin holds: at most `1/n` of the measured
        /// replay time ran slower than it.
        #[test]
        fn threshold_replays_within_the_budget_at_the_variance_floor(
            boots in proptest::collection::vec((1u64..=1u64 << 40, 1u64..=600_000u64), 1..32),
            budget_ms in 1u64..=600_000u64,
        ) {
            let samples: Vec<(u64, Duration)> = boots
                .iter()
                .map(|(bytes, ms)| (*bytes, Duration::from_millis(*ms)))
                .collect();
            let rate = rate_of(&samples).unwrap();
            let floor = rate.floor_bytes_per_sec();
            prop_assert!(floor > 0.0);

            let budget = Duration::from_millis(budget_ms);
            let interval = checkpoint_interval(floor, budget);
            let threshold_secs = interval.wal_bytes() as f64 / floor;
            let share = budget.saturating_sub(interval.poll()).as_secs_f64();
            prop_assert!(threshold_secs <= share * (1.0 + 1e-12));
            // The overshoot appended within one poll replays within one poll.
            prop_assert!(threshold_secs + interval.poll().as_secs_f64()
                <= budget.as_secs_f64() * (1.0 + 1e-12));

            let total: f64 = samples.iter().map(|(_, e)| e.as_secs_f64()).sum();
            let slower: f64 = samples
                .iter()
                .filter(|(bytes, e)| (*bytes as f64 / e.as_secs_f64()) < floor * (1.0 - 1e-9))
                .map(|(_, e)| e.as_secs_f64())
                .sum();
            prop_assert!(slower / total <= 1.0 / samples.len() as f64 + 1e-9);
        }

        /// Boots of equal duration never measured slower than the floor.
        #[test]
        fn equal_length_boots_all_replay_at_or_above_the_floor(
            bytes in proptest::collection::vec(1u64..=1u64 << 40, 1..32),
            ms in 1u64..=600_000u64,
        ) {
            let elapsed = Duration::from_millis(ms);
            let samples: Vec<(u64, Duration)> = bytes.iter().map(|b| (*b, elapsed)).collect();
            let floor = rate_of(&samples).unwrap().floor_bytes_per_sec();
            for (b, e) in &samples {
                prop_assert!(*b as f64 / e.as_secs_f64() >= floor * (1.0 - 1e-9));
            }
        }
    }
}
