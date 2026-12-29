//! The background probe that settles the embedder gate.
//!
//! Started at the beginning of boot and never awaited by it. Each attempt
//! asks the operator's endpoint for the frozen probe inputs and decides:
//!
//! | record | the endpoint's rows | gate |
//! |---|---|---|
//! | none | measured, statement prefix agrees | record written, `Verified` |
//! | present | the recorded space by cosine, prefix agrees | `Verified` |
//! | present | another space | `Mismatch`, naming both |
//! | any | no answer, refused, prefix disagrees, record unwritable | `Unavailable`, retried |
//!
//! `Verified` and `Mismatch` end the task. `Unavailable` is retried after a
//! bounded, doubling backoff, whatever its cause: an exhausted quota is
//! served again once billing changes, without a restart.
//!
//! Each attempt logs one line, its level decided by [`ProbeLogEvent`]: a WARN
//! when the endpoint becomes unavailable and when the typed
//! [`UnavailableCause`] changes, an INFO when it recovers, DEBUG for a retry
//! that ends where the last one did, and a bounded WARN reminder while the
//! backoff sits at its ceiling.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_embed::{EmbedderGate, GateState};
use brain_llm::{EmbedTransport, OpenAiEmbeddings, VectorSpaceIdentity};

use super::record::VectorSpaceRecord;

/// How long an unavailable endpoint waits before it is probed again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeBackoff {
    first: Duration,
    cap: Duration,
}

impl ProbeBackoff {
    /// One second, doubling, never more than a minute: a probe is three small
    /// billed requests, and an endpoint that recovers is found within a
    /// minute of recovering.
    pub const DEFAULT: Self = Self {
        first: Duration::from_secs(1),
        cap: Duration::from_secs(60),
    };

    /// `first`, doubling per failed attempt up to `cap`.
    #[must_use]
    pub fn new(first: Duration, cap: Duration) -> Self {
        Self {
            first,
            cap: cap.max(first),
        }
    }

    /// The wait after `failures` consecutive unavailable attempts (1-based).
    #[must_use]
    pub fn after(&self, failures: u32) -> Duration {
        let doublings = failures.saturating_sub(1).min(MAX_DOUBLINGS);
        self.first.saturating_mul(1u32 << doublings).min(self.cap)
    }

    /// Whether `wait` is the longest this backoff waits.
    fn is_ceiling(&self, wait: Duration) -> bool {
        wait >= self.cap
    }

    /// The failed attempts it takes for the wait to reach its ceiling: the
    /// length of one climb, counting the attempt that first waits the cap.
    fn climb(&self) -> u32 {
        (1..=MAX_DOUBLINGS + 1)
            .find(|&failures| self.is_ceiling(self.after(failures)))
            .unwrap_or(MAX_DOUBLINGS + 1)
    }
}

/// Doublings past which the wait stops growing even below its cap, so the
/// shift in [`ProbeBackoff::after`] stays inside a `u32`.
const MAX_DOUBLINGS: u32 = 16;

/// Why an attempt left the vector space unverified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnavailableCause {
    /// The endpoint refused the credential, or answered something no retry
    /// changes for this declaration.
    Refused,
    /// The provider's structured error code says the account is not served
    /// until its quota, credit or billing changes.
    QuotaExhausted,
    /// The endpoint was unreachable, throttled, or faulted upstream.
    Inconclusive,
    /// The statement-width embedding disagrees with the full row's prefix.
    StatementPrefix,
    /// The measured space could not be recorded in the data directory.
    RecordWrite,
}

impl UnavailableCause {
    /// The cause's name as logs carry it.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Refused => "refused",
            Self::QuotaExhausted => "quota_exhausted",
            Self::Inconclusive => "inconclusive",
            Self::StatementPrefix => "statement_prefix",
            Self::RecordWrite => "record_write",
        }
    }
}

/// What one attempt established.
#[derive(Clone, Debug, PartialEq)]
pub struct Settlement {
    state: GateState,
    /// Why the rows were judged another space; set for `Mismatch`.
    agreement: Option<String>,
    /// The statement prefix's cosine against the full row, once measured.
    statement_prefix_cosine: Option<f64>,
    /// Why the space is unverified; set for `Unavailable`.
    cause: Option<UnavailableCause>,
}

impl Settlement {
    #[must_use]
    pub fn state(&self) -> &GateState {
        &self.state
    }

    /// Why the space is unverified, for an `Unavailable` settlement.
    #[must_use]
    pub fn cause(&self) -> Option<UnavailableCause> {
        self.cause
    }

    fn unavailable(cause: UnavailableCause, detail: String) -> Self {
        Self {
            state: GateState::Unavailable { cause: detail },
            agreement: None,
            statement_prefix_cosine: None,
            cause: Some(cause),
        }
    }
}

/// What one attempt's log line reports, decided from the attempts before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProbeLogEvent {
    /// The gate reached a final state without having been unavailable.
    Settled,
    /// The gate reached a final state after `attempts` unavailable attempts.
    Recovered { attempts: u32 },
    /// The endpoint is unavailable after being pending or settled.
    BecameUnavailable,
    /// The endpoint is still unavailable, for another cause than before.
    CauseChanged { previous: UnavailableCause },
    /// The endpoint is still unavailable for the cause already reported.
    StillUnavailable { attempts: u32 },
    /// As `StillUnavailable`, and due a reminder at WARN.
    Reminder { attempts: u32 },
}

impl ProbeLogEvent {
    /// The level the event is logged at; a mismatch is rendered at ERROR
    /// whatever its event.
    fn level(self) -> tracing::Level {
        match self {
            Self::Settled | Self::Recovered { .. } => tracing::Level::INFO,
            Self::BecameUnavailable | Self::CauseChanged { .. } | Self::Reminder { .. } => {
                tracing::Level::WARN
            }
            Self::StillUnavailable { .. } => tracing::Level::DEBUG,
        }
    }
}

/// Decides each attempt's [`ProbeLogEvent`] from the attempts before it.
///
/// While the backoff waits its ceiling, a reminder is due once per
/// [`ProbeBackoff::climb`] ceiling waits: the steady state warns no more
/// densely than the climb did, one WARN per climb's worth of attempts.
struct ProbeLogPolicy {
    backoff: ProbeBackoff,
    /// The cause last reported, while the endpoint is unavailable.
    cause: Option<UnavailableCause>,
    /// Consecutive unavailable attempts.
    attempts: u32,
    /// Ceiling waits since the last WARN.
    ceiling_waits: u32,
}

impl ProbeLogPolicy {
    fn new(backoff: ProbeBackoff) -> Self {
        Self {
            backoff,
            cause: None,
            attempts: 0,
            ceiling_waits: 0,
        }
    }

    /// The event for an attempt that settled `cause` (`None` once the space
    /// is verified or mismatched) and waits `retry_in` before the next.
    fn observe(
        &mut self,
        cause: Option<UnavailableCause>,
        retry_in: Option<Duration>,
    ) -> ProbeLogEvent {
        let Some(cause) = cause else {
            let attempts = std::mem::take(&mut self.attempts);
            self.ceiling_waits = 0;
            return match self.cause.take() {
                Some(_) => ProbeLogEvent::Recovered { attempts },
                None => ProbeLogEvent::Settled,
            };
        };
        self.attempts = self.attempts.saturating_add(1);
        let previous = self.cause.replace(cause);
        let event = match previous {
            None => ProbeLogEvent::BecameUnavailable,
            Some(previous) if previous != cause => ProbeLogEvent::CauseChanged { previous },
            Some(_) => {
                let at_ceiling = retry_in.is_some_and(|wait| self.backoff.is_ceiling(wait));
                if at_ceiling {
                    self.ceiling_waits += 1;
                }
                if self.ceiling_waits >= self.backoff.climb() {
                    ProbeLogEvent::Reminder {
                        attempts: self.attempts,
                    }
                } else {
                    ProbeLogEvent::StillUnavailable {
                        attempts: self.attempts,
                    }
                }
            }
        };
        if event.level() == tracing::Level::WARN {
            self.ceiling_waits = 0;
        }
        event
    }
}

/// The operator endpoint, the deployment's space, and the gate they settle.
pub struct VectorSpaceProbe {
    provider: OpenAiEmbeddings,
    transport: Arc<dyn EmbedTransport>,
    data_dir: PathBuf,
    bound: VectorSpaceIdentity,
    recorded: Option<VectorSpaceRecord>,
    statement_width: u16,
    gate: Arc<EmbedderGate>,
    backoff: ProbeBackoff,
}

/// One settled attempt, as the log renders it.
struct ProbeSummary<'a> {
    probe: &'a VectorSpaceProbe,
    settlement: &'a Settlement,
    first_boot: bool,
    attempt: u32,
    probe_ms: u64,
    retry_in_ms: Option<u64>,
    /// Since the first of the current run of unavailable attempts.
    unavailable_ms: Option<u64>,
}

impl ProbeSummary<'_> {
    /// One line at the level of `event`; a mismatch at ERROR.
    fn log(&self, event: ProbeLogEvent) {
        let endpoint = self.probe.provider.endpoint();
        let provider = endpoint.name();
        let model = endpoint.model();
        let dimensions = endpoint.dimensions();
        let state = self.settlement.state.label();
        let cause = self.settlement.cause.map(UnavailableCause::label);
        let (first_boot, attempt, probe_ms) = (self.first_boot, self.attempt, self.probe_ms);
        let (retry_in_ms, unavailable_ms) = (self.retry_in_ms, self.unavailable_ms);
        match (&self.settlement.state, event) {
            (GateState::Pending, _) => {}
            (GateState::Verified { space }, ProbeLogEvent::Recovered { attempts }) => {
                tracing::info!(
                    provider,
                    model,
                    dimensions,
                    state,
                    vector_space = %space,
                    statement_prefix_cosine = self.settlement.statement_prefix_cosine,
                    first_boot,
                    attempt,
                    probe_ms,
                    unavailable_attempts = attempts,
                    unavailable_ms,
                    "embedder recovered: the vector space is verified; queued work embeds",
                );
            }
            (GateState::Verified { space }, _) => tracing::info!(
                provider,
                model,
                dimensions,
                state,
                vector_space = %space,
                statement_prefix_cosine = self.settlement.statement_prefix_cosine,
                first_boot,
                attempt,
                probe_ms,
                "embedder settled",
            ),
            (GateState::Mismatch { bound, measured }, _) => tracing::error!(
                provider,
                model,
                dimensions,
                state,
                vector_space = %bound,
                measured_vector_space = %measured,
                agreement = self.settlement.agreement.as_deref(),
                first_boot,
                attempt,
                probe_ms,
                "embedder settled: the endpoint serves another vector space; embedding is \
                 refused until it serves this deployment's space again, and queued work waits",
            ),
            (
                GateState::Unavailable { cause: detail },
                ProbeLogEvent::StillUnavailable { attempts },
            ) => {
                tracing::debug!(
                    provider,
                    model,
                    state,
                    cause,
                    %detail,
                    attempt,
                    unavailable_attempts = attempts,
                    unavailable_ms,
                    probe_ms,
                    retry_in_ms,
                    "embedder probe retried",
                );
            }
            (GateState::Unavailable { cause: detail }, ProbeLogEvent::Reminder { attempts }) => {
                tracing::warn!(
                    provider,
                    model,
                    state,
                    cause,
                    %detail,
                    attempt,
                    unavailable_attempts = attempts,
                    unavailable_ms,
                    retry_in_ms,
                    "embedder still unavailable; writes are queued and recall runs without the \
                     semantic lane until the endpoint answers",
                );
            }
            (
                GateState::Unavailable { cause: detail },
                ProbeLogEvent::CauseChanged { previous },
            ) => {
                tracing::warn!(
                    provider,
                    model,
                    state,
                    cause,
                    previous_cause = previous.label(),
                    %detail,
                    attempt,
                    unavailable_ms,
                    retry_in_ms,
                    "embedder still unavailable, for another cause",
                );
            }
            (GateState::Unavailable { cause: detail }, _) => tracing::warn!(
                provider,
                model,
                dimensions,
                state,
                vector_space = %self.probe.bound,
                cause,
                %detail,
                first_boot,
                attempt,
                probe_ms,
                retry_in_ms,
                "embedder settled: the vector space is unverified; writes are accepted and \
                 queued, recall runs without the semantic lane",
            ),
        }
    }
}

impl VectorSpaceProbe {
    /// A probe of `provider` over `transport` for the space named `bound`,
    /// held to `recorded` when a record exists.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider: OpenAiEmbeddings,
        transport: Arc<dyn EmbedTransport>,
        data_dir: PathBuf,
        bound: VectorSpaceIdentity,
        recorded: Option<VectorSpaceRecord>,
        statement_width: u16,
        gate: Arc<EmbedderGate>,
        backoff: ProbeBackoff,
    ) -> Self {
        Self {
            provider,
            transport,
            data_dir,
            bound,
            recorded,
            statement_width,
            gate,
            backoff,
        }
    }

    /// The gate this probe settles.
    #[must_use]
    pub fn gate(&self) -> &Arc<EmbedderGate> {
        &self.gate
    }

    /// Probe until the gate is final. Runs on the connection runtime.
    pub async fn run(mut self) {
        let first_boot = self.recorded.is_none();
        let mut failures = 0u32;
        let mut unavailable_since: Option<Instant> = None;
        let mut policy = ProbeLogPolicy::new(self.backoff);
        let millis = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        for attempt in 1u32.. {
            let started = Instant::now();
            let settlement = self.settle_once().await;
            let probe_ms = millis(started.elapsed());
            let retry_in = match settlement.state {
                GateState::Unavailable { .. } => {
                    failures += 1;
                    unavailable_since.get_or_insert(started);
                    Some(self.backoff.after(failures))
                }
                _ => None,
            };
            let event = policy.observe(settlement.cause, retry_in);
            let unavailable_ms = unavailable_since.map(|since| millis(since.elapsed()));
            if retry_in.is_none() {
                unavailable_since = None;
            }
            ProbeSummary {
                probe: &self,
                settlement: &settlement,
                first_boot,
                attempt,
                probe_ms,
                retry_in_ms: retry_in.map(millis),
                unavailable_ms,
            }
            .log(event);
            let finished = settlement.state.is_final();
            if let Err(error) = self.gate.settle(settlement.state) {
                tracing::error!(%error, "embedder gate refused the probe's settlement");
                return;
            }
            match retry_in {
                Some(wait) if !finished => tokio::time::sleep(wait).await,
                _ => return,
            }
        }
    }

    /// One attempt: probe, compare or record, and say what the gate becomes.
    pub async fn settle_once(&mut self) -> Settlement {
        let caps = match brain_llm::probe_endpoint(&self.provider, self.transport.as_ref()).await {
            brain_llm::KeyCheck::Ok(caps) => caps,
            brain_llm::KeyCheck::Rejected(detail) => {
                return Settlement::unavailable(
                    UnavailableCause::Refused,
                    format!("the endpoint refused the probe: {detail}"),
                )
            }
            brain_llm::KeyCheck::QuotaExhausted(detail) => {
                return Settlement::unavailable(
                    UnavailableCause::QuotaExhausted,
                    format!("the endpoint's account is out of quota: {detail}"),
                )
            }
            brain_llm::KeyCheck::Inconclusive(detail) => {
                return Settlement::unavailable(
                    UnavailableCause::Inconclusive,
                    format!("the endpoint did not answer the probe: {detail}"),
                )
            }
        };
        if let Some(record) = &self.recorded {
            let agreement = record.reference().compare(&caps.vector_space);
            if !agreement.is_same() {
                return Settlement {
                    state: GateState::Mismatch {
                        bound: record.identity().to_string(),
                        measured: caps.vector_space.identity().to_string(),
                    },
                    agreement: Some(agreement.to_string()),
                    statement_prefix_cosine: None,
                    cause: None,
                };
            }
        }
        let prefix = match brain_llm::embedding::probe_statement_prefix(
            &self.provider,
            self.transport.as_ref(),
            &caps.vector_space,
            self.statement_width,
        )
        .await
        {
            Ok(prefix) => prefix.cosine(),
            Err(error) => {
                return Settlement::unavailable(
                    UnavailableCause::StatementPrefix,
                    error.to_string(),
                )
            }
        };
        if self.recorded.is_none() {
            let endpoint = self.provider.endpoint();
            let record = VectorSpaceRecord::new(
                endpoint.name(),
                endpoint.model(),
                endpoint.dimensions(),
                self.bound.clone(),
                caps.vector_space,
            );
            let data_dir = self.data_dir.clone();
            let written =
                tokio::task::spawn_blocking(move || record.write(&data_dir).map(|()| record)).await;
            match written {
                Ok(Ok(record)) => self.recorded = Some(record),
                Ok(Err(error)) => {
                    return Settlement::unavailable(
                        UnavailableCause::RecordWrite,
                        error.to_string(),
                    )
                }
                Err(error) => {
                    return Settlement::unavailable(
                        UnavailableCause::RecordWrite,
                        format!("the vector space record write did not finish: {error}"),
                    )
                }
            }
        }
        Settlement {
            state: GateState::Verified {
                space: self.bound.to_string(),
            },
            agreement: None,
            statement_prefix_cosine: Some(prefix),
            cause: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_backoff_doubles_from_its_first_wait_to_its_cap() {
        let backoff = ProbeBackoff::new(Duration::from_secs(1), Duration::from_secs(60));
        let waits: Vec<u64> = (1..=9).map(|n| backoff.after(n).as_secs()).collect();
        assert_eq!(waits, vec![1, 2, 4, 8, 16, 32, 60, 60, 60]);
        assert_eq!(backoff.after(u32::MAX), Duration::from_secs(60));
        assert_eq!(ProbeBackoff::DEFAULT.after(1), Duration::from_secs(1));
    }

    #[test]
    fn the_backoff_climb_counts_the_attempts_until_the_wait_reaches_its_cap() {
        assert_eq!(ProbeBackoff::DEFAULT.climb(), 7);
        let flat = ProbeBackoff::new(Duration::from_secs(5), Duration::from_secs(5));
        assert_eq!(flat.climb(), 1);
        let unreachable = ProbeBackoff::new(Duration::from_millis(1), Duration::from_secs(3600));
        assert_eq!(unreachable.climb(), MAX_DOUBLINGS + 1);
    }

    /// Feeds the policy one attempt per cause, each waiting what the backoff
    /// waits after that many consecutive failures, and returns the levels.
    fn levels(
        policy: &mut ProbeLogPolicy,
        failures: &mut u32,
        causes: &[Option<UnavailableCause>],
    ) -> Vec<(ProbeLogEvent, tracing::Level)> {
        causes
            .iter()
            .map(|&cause| {
                let retry_in = cause.map(|_| {
                    *failures += 1;
                    policy.backoff.after(*failures)
                });
                if cause.is_none() {
                    *failures = 0;
                }
                let event = policy.observe(cause, retry_in);
                (event, event.level())
            })
            .collect()
    }

    /// One WARN when the endpoint becomes unavailable and one when the cause
    /// changes; repeats at DEBUG, with one WARN reminder per climb of ceiling
    /// waits; one INFO when it recovers.
    #[test]
    fn an_unavailable_embedder_warns_on_each_change_and_a_bounded_reminder_only() {
        use tracing::Level;
        use UnavailableCause::{Inconclusive, QuotaExhausted};
        let backoff = ProbeBackoff::new(Duration::from_millis(1), Duration::from_millis(4));
        assert_eq!(backoff.climb(), 3, "waits 1, 2, 4");
        let mut policy = ProbeLogPolicy::new(backoff);
        let mut failures = 0;
        let seen = levels(
            &mut policy,
            &mut failures,
            &[
                Some(Inconclusive),
                Some(Inconclusive),
                Some(QuotaExhausted),
                Some(QuotaExhausted),
                Some(QuotaExhausted),
                Some(QuotaExhausted),
                Some(QuotaExhausted),
                Some(QuotaExhausted),
                Some(QuotaExhausted),
                None,
            ],
        );
        assert_eq!(
            seen,
            vec![
                (ProbeLogEvent::BecameUnavailable, Level::WARN),
                (
                    ProbeLogEvent::StillUnavailable { attempts: 2 },
                    Level::DEBUG
                ),
                (
                    ProbeLogEvent::CauseChanged {
                        previous: Inconclusive
                    },
                    Level::WARN
                ),
                (
                    ProbeLogEvent::StillUnavailable { attempts: 4 },
                    Level::DEBUG
                ),
                (
                    ProbeLogEvent::StillUnavailable { attempts: 5 },
                    Level::DEBUG
                ),
                (ProbeLogEvent::Reminder { attempts: 6 }, Level::WARN),
                (
                    ProbeLogEvent::StillUnavailable { attempts: 7 },
                    Level::DEBUG
                ),
                (
                    ProbeLogEvent::StillUnavailable { attempts: 8 },
                    Level::DEBUG
                ),
                (ProbeLogEvent::Reminder { attempts: 9 }, Level::WARN),
                (ProbeLogEvent::Recovered { attempts: 9 }, Level::INFO),
            ]
        );

        let again = levels(&mut policy, &mut failures, &[Some(QuotaExhausted)]);
        assert_eq!(
            again,
            vec![(ProbeLogEvent::BecameUnavailable, Level::WARN)],
            "a recovered embedder that fails again warns again"
        );
    }

    #[test]
    fn a_first_attempt_that_settles_logs_settled_at_info() {
        let mut policy = ProbeLogPolicy::new(ProbeBackoff::DEFAULT);
        let event = policy.observe(None, None);
        assert_eq!(event, ProbeLogEvent::Settled);
        assert_eq!(event.level(), tracing::Level::INFO);
    }
}
