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
//! bounded, doubling backoff. Every change of state logs one summary line;
//! a retry that ends where the last one did logs at DEBUG.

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
        let doublings = failures.saturating_sub(1).min(16);
        self.first.saturating_mul(1u32 << doublings).min(self.cap)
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
}

impl Settlement {
    #[must_use]
    pub fn state(&self) -> &GateState {
        &self.state
    }

    fn unavailable(cause: String) -> Self {
        Self {
            state: GateState::Unavailable { cause },
            agreement: None,
            statement_prefix_cosine: None,
        }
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
}

impl ProbeSummary<'_> {
    /// INFO for a verified space, ERROR for a mismatch, WARN for an
    /// unavailable endpoint; DEBUG when the state is the one already logged.
    fn log(&self, repeated: bool) {
        let endpoint = self.probe.provider.endpoint();
        let provider = endpoint.name();
        let model = endpoint.model();
        let dimensions = endpoint.dimensions();
        let state = self.settlement.state.label();
        let (first_boot, attempt, probe_ms) = (self.first_boot, self.attempt, self.probe_ms);
        match &self.settlement.state {
            GateState::Pending => {}
            GateState::Verified { space } => tracing::info!(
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
            GateState::Mismatch { bound, measured } => tracing::error!(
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
            GateState::Unavailable { cause } if repeated => tracing::debug!(
                provider,
                model,
                state,
                %cause,
                attempt,
                probe_ms,
                retry_in_ms = self.retry_in_ms,
                "embedder probe retried",
            ),
            GateState::Unavailable { cause } => tracing::warn!(
                provider,
                model,
                dimensions,
                state,
                vector_space = %self.probe.bound,
                %cause,
                first_boot,
                attempt,
                probe_ms,
                retry_in_ms = self.retry_in_ms,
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
        let mut last_logged: Option<GateState> = None;
        for attempt in 1u32.. {
            let started = Instant::now();
            let settlement = self.settle_once().await;
            let probe_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            let retry_in = match settlement.state {
                GateState::Unavailable { .. } => {
                    failures += 1;
                    Some(self.backoff.after(failures))
                }
                _ => None,
            };
            let repeated = last_logged.as_ref() == Some(&settlement.state);
            ProbeSummary {
                probe: &self,
                settlement: &settlement,
                first_boot,
                attempt,
                probe_ms,
                retry_in_ms: retry_in.map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
            }
            .log(repeated);
            last_logged = Some(settlement.state.clone());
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
                return Settlement::unavailable(format!("the endpoint refused the probe: {detail}"))
            }
            brain_llm::KeyCheck::Inconclusive(detail) => {
                return Settlement::unavailable(format!(
                    "the endpoint did not answer the probe: {detail}"
                ))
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
            Err(error) => return Settlement::unavailable(error.to_string()),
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
                Ok(Err(error)) => return Settlement::unavailable(error.to_string()),
                Err(error) => {
                    return Settlement::unavailable(format!(
                        "the vector space record write did not finish: {error}"
                    ))
                }
            }
        }
        Settlement {
            state: GateState::Verified {
                space: self.bound.to_string(),
            },
            agreement: None,
            statement_prefix_cosine: Some(prefix),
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
}
