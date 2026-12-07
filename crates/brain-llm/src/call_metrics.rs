//! Process-wide hosted provider call accounting.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use brain_embed::EmbedError;

use crate::router::{PROVIDER_ANTHROPIC, PROVIDER_OPENAI};
use crate::LlmError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CallKind {
    Embed,
    Llm,
}

pub const CALL_KIND_LABELS: [&str; 2] = ["embed", "llm"];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Provider {
    OpenAi,
    Anthropic,
    Other,
}

pub const PROVIDER_LABELS: [&str; 3] = [PROVIDER_OPENAI, PROVIDER_ANTHROPIC, "other"];

impl Provider {
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name {
            PROVIDER_OPENAI => Self::OpenAi,
            PROVIDER_ANTHROPIC => Self::Anthropic,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CallOutcome {
    Ok,
    Auth,
    RateLimit,
    ProviderError,
    Timeout,
    Transport,
    Decode,
}

pub const CALL_OUTCOME_LABELS: [&str; 7] = [
    "ok",
    "auth",
    "rate_limit",
    "provider_error",
    "timeout",
    "transport",
    "decode",
];
pub const TOKEN_DIR_LABELS: [&str; 2] = ["in", "out"];
pub const BYTE_DIR_LABELS: [&str; 2] = ["sent", "received"];
pub const CALL_DURATION_BUCKETS_MS: [u64; 10] =
    [5, 10, 25, 50, 100, 250, 500, 1_000, 5_000, 30_000];

const KINDS: usize = CALL_KIND_LABELS.len();
const PROVIDERS: usize = PROVIDER_LABELS.len();
const OUTCOMES: usize = CALL_OUTCOME_LABELS.len();
const TOKENS: usize = TOKEN_DIR_LABELS.len();
const BYTES: usize = BYTE_DIR_LABELS.len();
const BUCKETS: usize = CALL_DURATION_BUCKETS_MS.len() + 1;

struct CallDuration {
    buckets: [AtomicU64; BUCKETS],
    sum_micros: AtomicU64,
}

impl CallDuration {
    const fn new() -> Self {
        Self {
            buckets: [const { AtomicU64::new(0) }; BUCKETS],
            sum_micros: AtomicU64::new(0),
        }
    }

    fn record(&self, elapsed: Duration) {
        let bucket = CALL_DURATION_BUCKETS_MS
            .partition_point(|&bound| elapsed > Duration::from_millis(bound));
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.sum_micros.fetch_add(micros, Relaxed);
        self.buckets[bucket].fetch_add(1, Relaxed);
    }

    fn snapshot(&self) -> CallDurationSnapshot {
        let mut total = 0;
        let cumulative_buckets = std::array::from_fn(|index| {
            total += self.buckets[index].load(Relaxed);
            total
        });
        CallDurationSnapshot {
            cumulative_buckets,
            sum_ms: self.sum_micros.load(Relaxed) as f64 / 1_000.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CallDurationSnapshot {
    cumulative_buckets: [u64; BUCKETS],
    sum_ms: f64,
}

impl CallDurationSnapshot {
    /// Cumulative counts in bound order, followed by the total count at +Inf.
    #[must_use]
    pub fn cumulative_buckets(&self) -> &[u64; BUCKETS] {
        &self.cumulative_buckets
    }

    #[must_use]
    pub fn sum_ms(&self) -> f64 {
        self.sum_ms
    }
}

pub struct CallMetrics {
    calls: [[[AtomicU64; OUTCOMES]; PROVIDERS]; KINDS],
    durations: [[CallDuration; PROVIDERS]; KINDS],
    tokens: [[AtomicU64; TOKENS]; KINDS],
    bytes: [[AtomicU64; BYTES]; KINDS],
}

static GLOBAL: CallMetrics = CallMetrics::new();

#[must_use]
pub fn global() -> &'static CallMetrics {
    &GLOBAL
}

impl CallMetrics {
    const fn new() -> Self {
        Self {
            calls: [const { [const { [const { AtomicU64::new(0) }; OUTCOMES] }; PROVIDERS] };
                KINDS],
            durations: [const { [const { CallDuration::new() }; PROVIDERS] }; KINDS],
            tokens: [const { [const { AtomicU64::new(0) }; TOKENS] }; KINDS],
            bytes: [const { [const { AtomicU64::new(0) }; BYTES] }; KINDS],
        }
    }

    pub fn record_call(
        &self,
        kind: CallKind,
        provider: Provider,
        outcome: CallOutcome,
        elapsed: Duration,
    ) {
        let kind = kind as usize;
        let provider = provider as usize;
        self.calls[kind][provider][outcome as usize].fetch_add(1, Relaxed);
        self.durations[kind][provider].record(elapsed);
    }

    pub fn record_tokens(&self, kind: CallKind, input: u64, output: u64) {
        let [tokens_in, tokens_out] = &self.tokens[kind as usize];
        tokens_in.fetch_add(input, Relaxed);
        tokens_out.fetch_add(output, Relaxed);
    }

    pub fn record_bytes(&self, kind: CallKind, sent: u64, received: u64) {
        let [bytes_sent, bytes_received] = &self.bytes[kind as usize];
        bytes_sent.fetch_add(sent, Relaxed);
        bytes_received.fetch_add(received, Relaxed);
    }

    /// Samples counters independently while recording can continue.
    #[must_use]
    pub fn snapshot(&self) -> CallMetricsSnapshot {
        CallMetricsSnapshot {
            calls: self.calls.each_ref().map(|providers| {
                providers
                    .each_ref()
                    .map(|outcomes| outcomes.each_ref().map(|n| n.load(Relaxed)))
            }),
            durations: self
                .durations
                .each_ref()
                .map(|providers| providers.each_ref().map(CallDuration::snapshot)),
            tokens: self
                .tokens
                .each_ref()
                .map(|directions| directions.each_ref().map(|n| n.load(Relaxed))),
            bytes: self
                .bytes
                .each_ref()
                .map(|directions| directions.each_ref().map(|n| n.load(Relaxed))),
        }
    }
}

/// Metric values indexed in the order of their label arrays.
pub struct CallMetricsSnapshot {
    calls: [[[u64; OUTCOMES]; PROVIDERS]; KINDS],
    durations: [[CallDurationSnapshot; PROVIDERS]; KINDS],
    tokens: [[u64; TOKENS]; KINDS],
    bytes: [[u64; BYTES]; KINDS],
}

impl CallMetricsSnapshot {
    #[must_use]
    pub fn calls(&self) -> &[[[u64; OUTCOMES]; PROVIDERS]; KINDS] {
        &self.calls
    }

    #[must_use]
    pub fn durations(&self) -> &[[CallDurationSnapshot; PROVIDERS]; KINDS] {
        &self.durations
    }

    #[must_use]
    pub fn tokens(&self) -> &[[u64; TOKENS]; KINDS] {
        &self.tokens
    }

    #[must_use]
    pub fn bytes(&self) -> &[[u64; BYTES]; KINDS] {
        &self.bytes
    }
}

#[must_use]
pub fn outcome_of_llm(error: &LlmError) -> CallOutcome {
    match error {
        LlmError::Auth { .. } => CallOutcome::Auth,
        LlmError::RateLimit { .. } => CallOutcome::RateLimit,
        LlmError::Timeout => CallOutcome::Timeout,
        LlmError::Transport { .. }
        | LlmError::EgressRefused { .. }
        | LlmError::ProviderRuntimeUnavailable
        | LlmError::RequestTaskFailed { .. } => CallOutcome::Transport,
        LlmError::OutputDecodeFailed { .. } | LlmError::EmptyContent { .. } => CallOutcome::Decode,
        LlmError::InvalidRequest { .. } | LlmError::ProviderError { .. } => {
            CallOutcome::ProviderError
        }
    }
}

#[must_use]
pub fn outcome_of_embed(error: &EmbedError) -> CallOutcome {
    match error {
        EmbedError::ProviderAuth { .. } => CallOutcome::Auth,
        EmbedError::ProviderRateLimit { .. } => CallOutcome::RateLimit,
        EmbedError::ProviderTimeout { .. } => CallOutcome::Timeout,
        EmbedError::ProviderTransport { .. } | EmbedError::ProviderRuntimeUnavailable { .. } => {
            CallOutcome::Transport
        }
        EmbedError::NumericFailure(_)
        | EmbedError::OutputDimMismatch { .. }
        | EmbedError::ProviderDecode { .. }
        | EmbedError::ProviderRowCountMismatch { .. } => CallOutcome::Decode,
        EmbedError::ProviderError { .. } | EmbedError::BatchFailed(_) => CallOutcome::ProviderError,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CallOutcome::{Auth, Decode, ProviderError, RateLimit, Timeout, Transport};

    #[test]
    fn provider_names_map_to_fixed_labels() {
        for (name, provider, label) in [
            (PROVIDER_OPENAI, Provider::OpenAi, "openai"),
            (PROVIDER_ANTHROPIC, Provider::Anthropic, "anthropic"),
            ("custom-provider", Provider::Other, "other"),
        ] {
            assert_eq!(Provider::from_name(name), provider);
            assert_eq!(PROVIDER_LABELS[provider as usize], label);
        }
    }

    #[test]
    fn llm_errors_map_to_outcomes() {
        let provider = PROVIDER_OPENAI;
        let source = reqwest::Client::new().get("not a url").build().unwrap_err();
        for (error, expected) in [
            (LlmError::Auth { provider }, Auth),
            (LlmError::RateLimit { retry_after_ms: 0 }, RateLimit),
            (LlmError::Timeout, Timeout),
            (LlmError::Transport { source }, Transport),
            (
                LlmError::EgressRefused {
                    provider,
                    detail: String::new(),
                },
                Transport,
            ),
            (LlmError::ProviderRuntimeUnavailable, Transport),
            (
                LlmError::RequestTaskFailed {
                    reason: String::new(),
                },
                Transport,
            ),
            (
                LlmError::OutputDecodeFailed {
                    reason: String::new(),
                },
                Decode,
            ),
            (
                LlmError::EmptyContent {
                    reason: String::new(),
                    billed: crate::LlmResponse {
                        content: String::new(),
                        tokens_in: 1,
                        tokens_out: 0,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                        cost_micro_usd: 0,
                        model_version: String::new(),
                        truncated: false,
                    },
                },
                Decode,
            ),
            (
                LlmError::InvalidRequest {
                    reason: String::new(),
                },
                ProviderError,
            ),
            (
                LlmError::ProviderError {
                    status: 503,
                    message: String::new(),
                },
                ProviderError,
            ),
        ] {
            assert_eq!(outcome_of_llm(&error), expected, "{error}");
        }
    }

    #[test]
    fn embed_errors_map_to_outcomes() {
        let provider = PROVIDER_OPENAI;
        for (error, expected) in [
            (EmbedError::ProviderAuth { provider }, Auth),
            (
                EmbedError::ProviderRateLimit {
                    provider,
                    retry_after_ms: 0,
                },
                RateLimit,
            ),
            (EmbedError::ProviderTimeout { provider }, Timeout),
            (
                EmbedError::ProviderTransport {
                    provider,
                    detail: String::new(),
                },
                Transport,
            ),
            (
                EmbedError::ProviderRuntimeUnavailable { provider },
                Transport,
            ),
            (EmbedError::NumericFailure(String::new()), Decode),
            (
                EmbedError::OutputDimMismatch {
                    expected: 1,
                    got: 2,
                },
                Decode,
            ),
            (
                EmbedError::ProviderDecode {
                    provider,
                    detail: String::new(),
                },
                Decode,
            ),
            (
                EmbedError::ProviderRowCountMismatch {
                    provider,
                    expected: 1,
                    got: 2,
                },
                Decode,
            ),
            (
                EmbedError::ProviderError {
                    provider,
                    status: 503,
                    message: String::new(),
                },
                ProviderError,
            ),
            (EmbedError::BatchFailed(String::new()), ProviderError),
        ] {
            assert_eq!(outcome_of_embed(&error), expected, "{error}");
        }
    }

    #[test]
    fn records_and_snapshots_fixed_series() {
        let meter = CallMetrics::new();
        let zero = meter.snapshot();
        assert_eq!(*zero.calls(), [[[0; OUTCOMES]; PROVIDERS]; KINDS]);
        assert_eq!(*zero.tokens(), [[0; TOKENS]; KINDS]);
        assert_eq!(*zero.bytes(), [[0; BYTES]; KINDS]);
        for histogram in zero.durations().iter().flatten() {
            assert_eq!(histogram.cumulative_buckets(), &[0; BUCKETS]);
            assert_eq!(histogram.sum_ms(), 0.0);
        }

        meter.record_call(
            CallKind::Llm,
            Provider::Anthropic,
            CallOutcome::Ok,
            Duration::from_millis(5),
        );
        meter.record_call(
            CallKind::Llm,
            Provider::Anthropic,
            RateLimit,
            Duration::from_micros(5_500),
        );
        meter.record_call(
            CallKind::Llm,
            Provider::Anthropic,
            Timeout,
            Duration::from_secs(31),
        );
        meter.record_call(
            CallKind::Embed,
            Provider::Other,
            Decode,
            Duration::from_millis(10),
        );
        meter.record_tokens(CallKind::Llm, 20, 3);
        meter.record_tokens(CallKind::Llm, 10, 2);
        meter.record_bytes(CallKind::Embed, 500, 800);

        let snapshot = meter.snapshot();
        assert_eq!(
            *snapshot.calls(),
            [
                [[0; OUTCOMES], [0; OUTCOMES], [0, 0, 0, 0, 0, 0, 1]],
                [[0; OUTCOMES], [1, 0, 1, 0, 1, 0, 0], [0; OUTCOMES]],
            ]
        );
        let llm = &snapshot.durations()[CallKind::Llm as usize][Provider::Anthropic as usize];
        assert_eq!(llm.cumulative_buckets(), &[1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3]);
        assert_eq!(llm.sum_ms(), 31_010.5);
        let embed = &snapshot.durations()[CallKind::Embed as usize][Provider::Other as usize];
        assert_eq!(
            embed.cumulative_buckets(),
            &[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        );
        assert_eq!(embed.sum_ms(), 10.0);
        assert_eq!(*snapshot.tokens(), [[0, 0], [30, 5]]);
        assert_eq!(*snapshot.bytes(), [[500, 800], [0, 0]]);
    }
}
