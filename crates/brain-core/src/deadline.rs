//! Request deadlines: the one bound on every wait a request causes.
//!
//! A request's deadline is the client's own when the request carries one,
//! else the service default resolved once from configuration. Each stage of
//! the request waits for its share of the time that remains, the share being
//! its measured cost against the measured cost of every stage still to run,
//! so no stage waits past the deadline and a shorter deadline shortens every
//! stage's wait in proportion. A retry is sent only when the remaining
//! deadline still fits the wait the provider asked for plus one attempt.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// The deadline a request gets when its client sends none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceDeadline(Duration);

impl ServiceDeadline {
    /// The shipped `[server] request_deadline_ms`. Brain's callers are
    /// brain-edge, whose HTTP request timeout defaults to 30 s, and native
    /// clients, whose connection read timeout is 30 s: work past the caller's
    /// own timeout produces an answer nobody reads.
    pub const DEFAULT: Self = Self(Duration::from_secs(30));

    /// A service deadline of `duration`; none for zero, which no request
    /// could meet.
    #[must_use]
    pub fn new(duration: Duration) -> Option<Self> {
        (!duration.is_zero()).then_some(Self(duration))
    }

    #[must_use]
    pub fn duration(self) -> Duration {
        self.0
    }
}

static SERVICE: OnceLock<ServiceDeadline> = OnceLock::new();

/// Install the configured service deadline for the life of the process.
/// Returns false when one was already installed; the first stays.
pub fn install(deadline: ServiceDeadline) -> bool {
    SERVICE.set(deadline).is_ok()
}

/// The service deadline in force: the installed one, or
/// [`ServiceDeadline::DEFAULT`] in a process that never installed one (a
/// test, a benchmark, an offline tool).
#[must_use]
pub fn service() -> ServiceDeadline {
    *SERVICE.get_or_init(|| ServiceDeadline::DEFAULT)
}

/// The instant by which a request must be answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestDeadline {
    expires_at: Instant,
}

impl RequestDeadline {
    /// The deadline of a request received at `now`: `client` from then when
    /// the client sent one, else `service` from then. A budget beyond the
    /// clock range is capped at the longest representable stage budget.
    #[must_use]
    pub fn resolve(now: Instant, client: Option<Duration>, service: ServiceDeadline) -> Self {
        let budget = client.unwrap_or(service.duration());
        Self {
            expires_at: now
                .checked_add(budget)
                .unwrap_or_else(|| stage_budget_ceiling(now)),
        }
    }

    /// The service deadline from `now`, for work no client waits on directly.
    #[must_use]
    pub fn from_service(now: Instant) -> Self {
        Self::resolve(now, None, service())
    }

    /// A deadline at `expires_at`.
    #[must_use]
    pub fn at(expires_at: Instant) -> Self {
        Self { expires_at }
    }

    #[must_use]
    pub fn expires_at(&self) -> Instant {
        self.expires_at
    }

    #[must_use]
    pub fn remaining(&self, now: Instant) -> Duration {
        self.expires_at.saturating_duration_since(now)
    }

    /// Refuses with the stage that ran out once the deadline has passed.
    pub fn check(&self, now: Instant, stage: DeadlineStage) -> Result<(), DeadlineExceeded> {
        if now >= self.expires_at {
            return Err(DeadlineExceeded { stage });
        }
        Ok(())
    }

    /// The instant a stage starting at `now` must finish by: its `share` of
    /// the time that remains. Never past the deadline.
    #[must_use]
    pub fn stage_until(&self, now: Instant, share: StageShare) -> Instant {
        let remaining = self.remaining(now);
        now.checked_add(share.of(remaining))
            .unwrap_or(self.expires_at)
            .min(self.expires_at)
    }

    /// Whether an attempt sent after waiting `wait` from `now`, taking
    /// `attempt`, would end by the deadline.
    #[must_use]
    pub fn admits_attempt(&self, now: Instant, wait: Duration, attempt: Duration) -> bool {
        now.checked_add(wait)
            .and_then(|sent| sent.checked_add(attempt))
            .is_some_and(|ends| ends <= self.expires_at)
    }
}

fn stage_budget_ceiling(now: Instant) -> Instant {
    let mut upper = Duration::from_nanos(u64::MAX);
    if let Some(instant) = now.checked_add(upper) {
        return instant;
    }
    let mut lower = Duration::ZERO;
    let mut latest = now;
    while upper - lower > Duration::from_nanos(1) {
        let midpoint = lower + (upper - lower) / 2;
        if let Some(instant) = now.checked_add(midpoint) {
            lower = midpoint;
            latest = instant;
        } else {
            upper = midpoint;
        }
    }
    latest
}

/// A stage's part of the time that remains: everything the stages still
/// after it are not measured to need, and never less than its cost against
/// its own cost plus the cost of every stage still after it. A stage whose
/// measured cost is small is therefore not refused by a short burst of
/// contention while most of the deadline remains for the stages after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageShare {
    cost: u128,
    total: u128,
    /// The measured cost of every stage after this one; `None` while any of
    /// them is unmeasured.
    later: Option<u128>,
}

impl StageShare {
    /// The share of the first of `costs`, the measured costs of this stage
    /// and every stage after it, in order. While any of them is unmeasured,
    /// or all measured zero, the stages split the remainder equally.
    #[must_use]
    pub fn of_costs(costs: &[Option<Duration>]) -> Self {
        let measured: Option<Vec<u128>> = costs
            .iter()
            .map(|cost| cost.map(|cost| cost.as_nanos()))
            .collect();
        match measured {
            Some(nanos) if nanos.iter().sum::<u128>() > 0 => Self {
                cost: nanos[0],
                total: nanos.iter().sum(),
                later: Some(nanos[1..].iter().sum()),
            },
            _ => Self::equal(NonZeroUsize::new(costs.len()).unwrap_or(NonZeroUsize::MIN)),
        }
    }

    /// One of `stages` equal-cost stages still to run, this one included.
    #[must_use]
    pub fn equal(stages: NonZeroUsize) -> Self {
        Self {
            cost: 1,
            total: stages.get() as u128,
            later: None,
        }
    }

    /// The whole remainder: the last stage.
    #[must_use]
    pub fn rest() -> Self {
        Self {
            cost: 1,
            total: 1,
            later: Some(0),
        }
    }

    /// This share of `remaining`; never more than `remaining`.
    #[must_use]
    pub fn of(self, remaining: Duration) -> Duration {
        let remaining_nanos = remaining.as_nanos();
        let proportional = remaining_nanos * self.cost / self.total.max(1);
        let unreserved = self
            .later
            .map_or(0, |later| remaining_nanos.saturating_sub(later));
        let nanos = proportional.max(unreserved);
        Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX)).min(remaining)
    }
}

/// The running mean of one stage's observed duration.
#[derive(Debug, Default)]
pub struct MeasuredCost {
    total_nanos: AtomicU64,
    count: AtomicU64,
}

impl MeasuredCost {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total_nanos: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    pub fn record(&self, took: Duration) {
        let nanos = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        let _ = self
            .total_nanos
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |total| {
                Some(total.saturating_add(nanos))
            });
        let _ = self
            .count
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                Some(count.saturating_add(1))
            });
    }

    /// The mean observed duration; none before the first observation.
    #[must_use]
    pub fn mean(&self) -> Option<Duration> {
        let count = self.count.load(Ordering::Relaxed);
        (count > 0).then(|| Duration::from_nanos(self.total_nanos.load(Ordering::Relaxed) / count))
    }
}

/// The stage of a request that its deadline ran out in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeadlineStage {
    /// Preparing the cue: parsing it and embedding it.
    CueEmbed,
    /// Waiting for the space to be resident and admit the read.
    Residency,
    /// Waiting for the space's resident statement vectors.
    StatementVectors,
    /// Executing the plan over the pinned snapshot.
    Execute,
}

impl DeadlineStage {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CueEmbed => "cue_embed",
            Self::Residency => "residency",
            Self::StatementVectors => "statement_vectors",
            Self::Execute => "execute",
        }
    }
}

impl std::fmt::Display for DeadlineStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A request's deadline passed during `stage`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("request deadline elapsed during {stage}")]
pub struct DeadlineExceeded {
    pub stage: DeadlineStage,
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn costs() -> impl Strategy<Value = Vec<Option<Duration>>> {
        prop::collection::vec(
            prop::option::weighted(0.9, (0u64..10_000_000_000).prop_map(Duration::from_nanos)),
            1..8,
        )
    }

    /// The waits of `costs`' stages run in order, each taking its whole
    /// share, under a deadline `remaining` from `now`.
    fn waits(now: Instant, remaining: Duration, costs: &[Option<Duration>]) -> Vec<Duration> {
        let deadline = RequestDeadline::resolve(now, Some(remaining), ServiceDeadline::DEFAULT);
        let mut at = now;
        (0..costs.len())
            .map(|stage| {
                let until = deadline.stage_until(at, StageShare::of_costs(&costs[stage..]));
                let wait = until - at;
                at = until;
                wait
            })
            .collect()
    }

    proptest! {
        #[test]
        fn no_stage_waits_past_the_request_deadline(
            costs in costs(),
            remaining_ms in 0u64..600_000,
            elapsed_ms in 0u64..600_000,
        ) {
            let now = Instant::now();
            let deadline = RequestDeadline::resolve(
                now,
                Some(Duration::from_millis(remaining_ms)),
                ServiceDeadline::DEFAULT,
            );
            let later = now + Duration::from_millis(elapsed_ms);
            for stage in 0..costs.len() {
                let until = deadline.stage_until(later, StageShare::of_costs(&costs[stage..]));
                prop_assert!(until <= deadline.expires_at().max(later));
            }
            let total: Duration = waits(now, Duration::from_millis(remaining_ms), &costs)
                .into_iter()
                .sum();
            prop_assert!(total <= Duration::from_millis(remaining_ms));
        }

        #[test]
        fn a_stage_waits_at_least_its_cost_share_and_leaves_later_stages_their_measured_cost(
            costs in costs(),
            remaining_ms in 0u64..600_000,
        ) {
            let remaining = Duration::from_millis(remaining_ms);
            let wait = StageShare::of_costs(&costs).of(remaining);
            prop_assert!(wait <= remaining);
            let Some(measured) = costs.iter().copied().collect::<Option<Vec<Duration>>>() else {
                return Ok(());
            };
            let total: u128 = measured.iter().map(Duration::as_nanos).sum();
            if total == 0 {
                return Ok(());
            }
            let proportional = remaining.as_nanos() * measured[0].as_nanos() / total;
            let later: u128 = measured[1..].iter().map(Duration::as_nanos).sum();
            prop_assert!(wait.as_nanos() >= proportional);
            prop_assert!(wait.as_nanos() >= remaining.as_nanos().saturating_sub(later));
            let left = remaining.as_nanos() - wait.as_nanos();
            prop_assert!(
                left >= later.min(remaining.as_nanos() - proportional),
                "waited {wait:?} of {remaining:?}, later stages need {later} ns"
            );
        }

        #[test]
        fn retries_stop_when_the_deadline_cannot_fit_another_attempt(
            remaining_ms in 0u64..60_000,
            attempt_ms in 1u64..10_000,
            waits_ms in prop::collection::vec(0u64..10_000, 1..32),
        ) {
            let start = Instant::now();
            let deadline = RequestDeadline::resolve(
                start,
                Some(Duration::from_millis(remaining_ms)),
                ServiceDeadline::DEFAULT,
            );
            let attempt = Duration::from_millis(attempt_ms);
            let mut now = start;
            let mut sent = 0;
            for wait in waits_ms.iter().map(|ms| Duration::from_millis(*ms)) {
                if !deadline.admits_attempt(now, wait, attempt) {
                    prop_assert!(now + wait + attempt > deadline.expires_at());
                    break;
                }
                now += wait + attempt;
                sent += 1;
                prop_assert!(now <= deadline.expires_at());
            }
            prop_assert!(sent as u64 <= remaining_ms / attempt_ms);
        }
    }

    #[test]
    fn a_client_deadline_wins_over_the_service_default() {
        let now = Instant::now();
        let client = RequestDeadline::resolve(
            now,
            Some(Duration::from_millis(250)),
            ServiceDeadline::DEFAULT,
        );
        assert_eq!(client.expires_at(), now + Duration::from_millis(250));
        let service = RequestDeadline::resolve(now, None, ServiceDeadline::DEFAULT);
        assert_eq!(
            service.expires_at(),
            now + ServiceDeadline::DEFAULT.duration()
        );
    }

    #[test]
    fn unmeasured_stages_split_the_remainder_equally() {
        let now = Instant::now();
        let deadline =
            RequestDeadline::resolve(now, Some(Duration::from_secs(3)), ServiceDeadline::DEFAULT);
        let until = deadline.stage_until(
            now,
            StageShare::of_costs(&[Some(Duration::from_millis(5)), None, None]),
        );
        assert_eq!(until - now, Duration::from_secs(1));
    }

    /// A cheap stage ahead of an expensive one may run until only the
    /// expensive stage's measured cost remains, not just its cost share.
    #[test]
    fn a_cheap_stage_may_use_the_time_later_stages_are_not_measured_to_need() {
        let now = Instant::now();
        let deadline = RequestDeadline::resolve(
            now,
            Some(Duration::from_millis(300)),
            ServiceDeadline::DEFAULT,
        );
        let costs = [
            Some(Duration::from_micros(500)),
            Some(Duration::from_micros(100)),
            Some(Duration::from_millis(50)),
        ];
        let until = deadline.stage_until(now, StageShare::of_costs(&costs));
        assert_eq!(until - now, Duration::from_micros(249_900));
        // Later stages measured to need more than remains: the cost share stands.
        let costs = [
            Some(Duration::from_millis(100)),
            Some(Duration::from_millis(900)),
        ];
        let until = deadline.stage_until(now, StageShare::of_costs(&costs));
        assert_eq!(until - now, Duration::from_millis(30));
    }

    #[test]
    fn an_expired_deadline_names_the_stage_it_ran_out_in() {
        let now = Instant::now();
        let deadline = RequestDeadline::at(now);
        let refused = deadline
            .check(now, DeadlineStage::Residency)
            .expect_err("expired");
        assert_eq!(refused.stage, DeadlineStage::Residency);
        assert_eq!(
            refused.to_string(),
            "request deadline elapsed during residency"
        );
    }

    #[test]
    fn the_measured_cost_is_the_mean_observation() {
        let cost = MeasuredCost::new();
        assert_eq!(cost.mean(), None);
        cost.record(Duration::from_millis(10));
        cost.record(Duration::from_millis(30));
        assert_eq!(cost.mean(), Some(Duration::from_millis(20)));
    }
}
