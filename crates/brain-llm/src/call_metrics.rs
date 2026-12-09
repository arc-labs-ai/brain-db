//! Process-wide hosted provider call accounting.

use std::sync::LazyLock;
use std::time::Duration;

use brain_embed::EmbedError;
use brain_telemetry::{
    at_least, label_enum, Buckets, Counter, Histogram, HistogramSnapshot, Labels, Level, Padded,
    Unit,
};

use crate::router::{PROVIDER_ANTHROPIC, PROVIDER_OPENAI};
use crate::LlmError;

label_enum! {
    pub enum CallKind {
        Embed => "embed",
        Llm => "llm",
    }
}

label_enum! {
    pub enum Provider {
        OpenAi => "openai",
        Anthropic => "anthropic",
        Other => "other",
    }
}

impl Provider {
    /// Maps a configured name to its fixed provider label without allocating.
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name {
            PROVIDER_OPENAI => Self::OpenAi,
            PROVIDER_ANTHROPIC => Self::Anthropic,
            _ => Self::Other,
        }
    }
}

label_enum! {
    pub enum CallOutcome {
        Ok => "ok",
        Auth => "auth",
        RateLimit => "rate_limit",
        ProviderError => "provider_error",
        Timeout => "timeout",
        Transport => "transport",
        Decode => "decode",
    }
}

// The label macro supplies one name per variant in declaration order.
const fn label_names<L: Labels, const N: usize>() -> [&'static str; N] {
    *L::NAMES.first_chunk().expect("one label name per variant")
}

/// Hosted call kind labels in index order.
pub const CALL_KIND_LABELS: [&str; CallKind::ALL.len()] = label_names::<CallKind, _>();
/// Hosted provider labels in index order.
pub const PROVIDER_LABELS: [&str; Provider::ALL.len()] = label_names::<Provider, _>();
/// Hosted call outcome labels in index order.
pub const CALL_OUTCOME_LABELS: [&str; CallOutcome::ALL.len()] = label_names::<CallOutcome, _>();
/// Token direction labels in index order.
pub const TOKEN_DIR_LABELS: [&str; 2] = ["in", "out"];
/// Transfer direction labels in index order.
pub const BYTE_DIR_LABELS: [&str; 2] = ["sent", "received"];
/// Inclusive millisecond bounds for hosted call durations.
pub const CALL_DURATION_BUCKETS_MS: [f64; 10] = [
    5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1_000.0, 5_000.0, 30_000.0,
];

static CALL_DURATION_BUCKETS: Buckets = Buckets {
    le: &CALL_DURATION_BUCKETS_MS,
    unit: Unit::Millis,
};

const KINDS: usize = CallKind::ALL.len();
const PROVIDERS: usize = Provider::ALL.len();
const OUTCOMES: usize = CallOutcome::ALL.len();
const TOKENS: usize = TOKEN_DIR_LABELS.len();
const BYTES: usize = BYTE_DIR_LABELS.len();

/// One fixed set of counters and duration buckets for the hosted-call labels.
pub struct CallMetrics {
    calls: [[[Counter; OUTCOMES]; PROVIDERS]; KINDS],
    durations: [[Histogram; PROVIDERS]; KINDS],
    tokens: [[Counter; TOKENS]; KINDS],
    bytes: [[Counter; BYTES]; KINDS],
}

static GLOBAL: LazyLock<Padded<CallMetrics>> = LazyLock::new(|| Padded::new(CallMetrics::new()));

/// Returns the process meter, constructing its fixed duration buckets on first access.
#[must_use]
#[inline]
pub fn global() -> &'static CallMetrics {
    &GLOBAL
}

impl CallMetrics {
    fn new() -> Self {
        Self {
            calls: [const { [const { [const { Counter::new() }; OUTCOMES] }; PROVIDERS] }; KINDS],
            durations: std::array::from_fn(|_| {
                std::array::from_fn(|_| Histogram::new(&CALL_DURATION_BUCKETS))
            }),
            tokens: [const { [const { Counter::new() }; TOKENS] }; KINDS],
            bytes: [const { [const { Counter::new() }; BYTES] }; KINDS],
        }
    }

    /// Counts a call and records its duration at the Timers tier without allocating.
    #[inline]
    pub fn record_call(
        &self,
        kind: CallKind,
        provider: Provider,
        outcome: CallOutcome,
        elapsed: Duration,
    ) {
        self.record_outcome(kind, provider, outcome);
        self.observe_duration(kind, provider, elapsed);
    }

    /// Counts one outcome at the Counters tier.
    #[inline]
    pub fn record_outcome(&self, kind: CallKind, provider: Provider, outcome: CallOutcome) {
        self.calls[kind as usize][provider as usize][outcome as usize].inc();
    }

    /// Observes one exchange duration at the Timers tier.
    #[inline]
    pub fn observe_duration(&self, kind: CallKind, provider: Provider, elapsed: Duration) {
        if at_least(Level::Timers) {
            self.durations[kind as usize][provider as usize].observe_duration(elapsed);
        }
    }

    /// Adds token counts without allocating.
    #[inline]
    pub fn record_tokens(&self, kind: CallKind, input: u64, output: u64) {
        let [tokens_in, tokens_out] = &self.tokens[kind as usize];
        tokens_in.add(input);
        tokens_out.add(output);
    }

    /// Adds transfer sizes without allocating.
    #[inline]
    pub fn record_bytes(&self, kind: CallKind, sent: u64, received: u64) {
        let [bytes_sent, bytes_received] = &self.bytes[kind as usize];
        bytes_sent.add(sent);
        bytes_received.add(received);
    }

    /// Samples counters independently and allocates cumulative buckets for each enabled histogram.
    #[must_use]
    pub fn snapshot(&self) -> CallMetricsSnapshot {
        CallMetricsSnapshot {
            calls: self.calls.each_ref().map(|providers| {
                providers
                    .each_ref()
                    .map(|outcomes| outcomes.each_ref().map(Counter::get))
            }),
            durations: self
                .durations
                .each_ref()
                .map(|providers| providers.each_ref().map(Histogram::snapshot)),
            tokens: self
                .tokens
                .each_ref()
                .map(|directions| directions.each_ref().map(Counter::get)),
            bytes: self
                .bytes
                .each_ref()
                .map(|directions| directions.each_ref().map(Counter::get)),
        }
    }
}

/// Metric values indexed in the order of their label arrays.
pub struct CallMetricsSnapshot {
    calls: [[[u64; OUTCOMES]; PROVIDERS]; KINDS],
    durations: [[HistogramSnapshot; PROVIDERS]; KINDS],
    tokens: [[u64; TOKENS]; KINDS],
    bytes: [[u64; BYTES]; KINDS],
}

impl CallMetricsSnapshot {
    /// Borrows the call counts in label order without allocating.
    #[must_use]
    pub fn calls(&self) -> &[[[u64; OUTCOMES]; PROVIDERS]; KINDS] {
        &self.calls
    }

    /// Borrows the duration histograms in label order without allocating.
    #[must_use]
    pub fn durations(&self) -> &[[HistogramSnapshot; PROVIDERS]; KINDS] {
        &self.durations
    }

    /// Borrows the token counts in label order without allocating.
    #[must_use]
    pub fn tokens(&self) -> &[[u64; TOKENS]; KINDS] {
        &self.tokens
    }

    /// Borrows the transfer sizes in label order without allocating.
    #[must_use]
    pub fn bytes(&self) -> &[[u64; BYTES]; KINDS] {
        &self.bytes
    }
}

/// Classifies an LLM error for call accounting without allocating.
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

/// Counts one embedding exchange outcome.
#[inline]
pub fn record_embed_outcome(provider: &str, outcome: CallOutcome) {
    if brain_telemetry::ENABLED {
        global().record_outcome(CallKind::Embed, Provider::from_name(provider), outcome);
    }
}

#[cfg(test)]
pub mod test_support {
    /// Runs a metric fixture alone so concurrent tests cannot change its counters.
    pub fn in_isolated_process() -> bool {
        const CHILD: &str = "BRAIN_TEST_EMBED_EXCHANGE_METRICS_CHILD";
        if std::env::var_os(CHILD).is_some() {
            return true;
        }
        let thread = std::thread::current();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .args(["--exact", thread.name().unwrap()])
            .status()
            .unwrap();
        assert!(status.success());
        false
    }
}

/// Classifies an embedding error for call accounting without allocating.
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
            if brain_telemetry::ENABLED {
                assert_eq!(histogram.le, &CALL_DURATION_BUCKETS_MS);
                assert_eq!(histogram.unit, Unit::Millis);
                assert_eq!(histogram.cumulative, [0; CALL_DURATION_BUCKETS_MS.len()]);
            } else {
                assert!(histogram.le.is_empty());
                assert!(histogram.cumulative.is_empty());
            }
            assert_eq!(histogram.count, 0);
            assert_eq!(histogram.sum, 0.0);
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
        if !brain_telemetry::ENABLED {
            assert_eq!(snapshot.calls(), zero.calls());
            assert_eq!(snapshot.tokens(), zero.tokens());
            assert_eq!(snapshot.bytes(), zero.bytes());
            for histogram in snapshot.durations().iter().flatten() {
                assert!(histogram.cumulative.is_empty());
                assert_eq!(histogram.count, 0);
                assert_eq!(histogram.sum, 0.0);
            }
            return;
        }

        assert_eq!(
            *snapshot.calls(),
            [
                [[0; OUTCOMES], [0; OUTCOMES], [0, 0, 0, 0, 0, 0, 1]],
                [[0; OUTCOMES], [1, 0, 1, 0, 1, 0, 0], [0; OUTCOMES]],
            ]
        );
        let llm = &snapshot.durations()[CallKind::Llm as usize][Provider::Anthropic as usize];
        assert_eq!(llm.cumulative, [1, 2, 2, 2, 2, 2, 2, 2, 2, 2]);
        assert_eq!(llm.count, 3);
        assert_eq!(llm.sum, 31_010.5);
        let embed = &snapshot.durations()[CallKind::Embed as usize][Provider::Other as usize];
        assert_eq!(embed.cumulative, [0, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(embed.count, 1);
        assert_eq!(embed.sum, 10.0);
        assert_eq!(*snapshot.tokens(), [[0, 0], [30, 5]]);
        assert_eq!(*snapshot.bytes(), [[500, 800], [0, 0]]);
    }
}
