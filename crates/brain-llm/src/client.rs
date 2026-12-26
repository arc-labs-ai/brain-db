//! `LlmClient` trait.
//!
//! Object-safe (no `async fn` in the trait itself; concrete impls
//! return `Pin<Box<dyn Future + Send + 'a>>`) so multiple
//! provider implementations can co-exist behind `Arc<dyn LlmClient>`.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::error::LlmError;
use crate::types::{LlmRequest, LlmResponse};

/// Future returned by [`LlmClient::complete`].
pub type LlmFuture<'a> = Pin<Box<dyn Future<Output = Result<LlmResponse, LlmError>> + Send + 'a>>;

/// Diagnostics for the latest HTTP attempt of one completion. Fields are
/// optional because a deadline can expire before a request or response exists.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct ProviderCallDetail {
    http_status: Option<u16>,
    provider_error_code: Option<String>,
    provider_error_type: Option<String>,
    provider_error_message: Option<String>,
    request_body_bytes: Option<usize>,
    response_format_schema_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attempts: Vec<ProviderAttempt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    repairs: Vec<ProviderRepair>,
}

#[derive(Clone, Debug, serde::Serialize)]
struct ProviderRepair {
    path: String,
    kind: &'static str,
}

#[derive(Clone, Debug, serde::Serialize)]
struct ProviderAttempt {
    kind: &'static str,
    http_status: Option<u16>,
    outcome: Option<&'static str>,
    retry_in_ms: Option<u64>,
}

/// A caller-owned observation of one completion, including cancelled calls.
#[derive(Clone)]
pub struct ProviderCallDiagnostics(Arc<ProviderCallObservation>);

struct ProviderCallObservation {
    detail: Mutex<ProviderCallDetail>,
    sensitive_text: Option<Box<str>>,
    started: OnceLock<Instant>,
    first_byte: OnceLock<Duration>,
    usage: [AtomicU64; 4],
    /// Micro-USD the provider billed across the observed calls.
    cost_micro_usd: AtomicU64,
}

impl ProviderCallDiagnostics {
    #[must_use]
    pub fn new(sensitive_text: &str) -> Self {
        Self(Arc::new(ProviderCallObservation {
            detail: Mutex::default(),
            sensitive_text: Some(sensitive_text.into()),
            started: OnceLock::new(),
            first_byte: OnceLock::new(),
            usage: Default::default(),
            cost_micro_usd: AtomicU64::new(0),
        }))
    }

    /// A derivation keeps one observation across all primary compose windows.
    #[must_use]
    pub fn timing_only() -> Self {
        Self(Arc::new(ProviderCallObservation {
            detail: Mutex::default(),
            sensitive_text: None,
            started: OnceLock::new(),
            first_byte: OnceLock::new(),
            usage: Default::default(),
            cost_micro_usd: AtomicU64::new(0),
        }))
    }

    pub fn is_detailed(&self) -> bool {
        self.0.sensitive_text.is_some()
    }

    pub fn start_timing(&self) {
        self.0.started.get_or_init(Instant::now);
    }

    pub fn observe_body_bytes(&self, bytes: usize) {
        if let Some(started) = self.0.started.get().filter(|_| bytes != 0) {
            self.0.first_byte.get_or_init(|| started.elapsed());
        }
    }

    pub fn first_byte(&self) -> Option<Duration> {
        self.0.first_byte.get().copied()
    }

    pub fn add_usage(&self, response: &LlmResponse) {
        for (slot, tokens) in self.0.usage.iter().zip([
            response
                .tokens_in
                .saturating_add(response.cache_read_input_tokens)
                .saturating_add(response.cache_creation_input_tokens),
            response.cache_read_input_tokens,
            response.tokens_out,
        ]) {
            slot.fetch_add(tokens, Relaxed);
        }
        self.0
            .cost_micro_usd
            .fetch_add(response.cost_micro_usd, Relaxed);
    }

    /// Micro-USD (1e-6 USD) the provider billed across every call this
    /// observation saw, priced from each response's reported usage.
    pub fn cost_micro_usd(&self) -> u64 {
        self.0.cost_micro_usd.load(Relaxed)
    }

    pub fn usage(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.0.usage[i].load(Relaxed))
    }

    #[must_use]
    pub fn snapshot(&self) -> ProviderCallDetail {
        self.0.detail.lock().unwrap().clone()
    }

    pub fn start_attempt(&self, request_body_bytes: usize, schema_bytes: usize) {
        if !self.is_detailed() {
            return;
        }
        *self.0.detail.lock().unwrap() = ProviderCallDetail {
            request_body_bytes: Some(request_body_bytes),
            response_format_schema_bytes: Some(schema_bytes),
            ..ProviderCallDetail::default()
        };
    }

    pub fn response_status(&self, status: u16) {
        if !self.is_detailed() {
            return;
        }
        self.0.detail.lock().unwrap().http_status = Some(status);
    }

    pub fn start_provider_attempt(&self, kind: &'static str, bytes: usize, schema_bytes: usize) {
        if !self.is_detailed() {
            return;
        }
        let mut detail = self.0.detail.lock().unwrap();
        detail.request_body_bytes = Some(bytes);
        detail.response_format_schema_bytes = Some(schema_bytes);
        detail.http_status = None;
        detail.provider_error_code = None;
        detail.provider_error_type = None;
        detail.provider_error_message = None;
        detail.attempts.push(ProviderAttempt {
            kind,
            http_status: None,
            outcome: None,
            retry_in_ms: None,
        });
    }

    pub fn provider_attempt_status(&self, status: u16) {
        if !self.is_detailed() {
            return;
        }
        let mut detail = self.0.detail.lock().unwrap();
        detail.http_status = Some(status);
        if let Some(attempt) = detail.attempts.last_mut() {
            attempt.http_status = Some(status);
        }
    }

    pub fn finish_provider_attempt(&self, outcome: &'static str, wait_ms: Option<u64>) {
        if !self.is_detailed() {
            return;
        }
        if let Some(attempt) = self.0.detail.lock().unwrap().attempts.last_mut() {
            attempt.outcome = Some(outcome);
            attempt.retry_in_ms = wait_ms;
        }
    }

    pub fn provider_usage(&self, stop_reason: Option<&'static str>, thinking_tokens: Option<u64>) {
        if let Some(tokens) = thinking_tokens {
            self.0.usage[3].fetch_add(tokens, Relaxed);
        }
        if !self.is_detailed() {
            return;
        }
        let mut detail = self.0.detail.lock().unwrap();
        detail.stop_reason = stop_reason;
        detail.thinking_tokens = thinking_tokens;
    }

    pub fn record_repairs(&self, receipts: Vec<(String, &'static str)>) {
        if !self.is_detailed() {
            return;
        }
        self.0.detail.lock().unwrap().repairs = receipts
            .into_iter()
            .map(|(path, kind)| ProviderRepair { path, kind })
            .collect();
    }

    pub fn provider_error(
        &self,
        code: Option<String>,
        kind: Option<String>,
        message: Option<String>,
    ) {
        let Some(sensitive) = self.0.sensitive_text.as_deref() else {
            return;
        };
        let bounded = |value: Option<String>, max_chars: usize| {
            value.map(|value| {
                let safe = if !sensitive.is_empty() && value.contains(sensitive) {
                    value.replace(sensitive, "[redacted]")
                } else {
                    value
                };
                safe.chars().take(max_chars).collect()
            })
        };
        let code = bounded(code, 96);
        let kind = bounded(kind, 96);
        let message = bounded(message, 300);
        let mut detail = self.0.detail.lock().unwrap();
        detail.provider_error_code = code;
        detail.provider_error_type = kind;
        detail.provider_error_message = message;
    }
}

pub trait LlmClient: Send + Sync {
    /// Send the request to the provider and return the
    /// normalised response. Errors map to.
    fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a>;

    /// Complete with optional transport diagnostics when supported by the client.
    fn complete_observed(
        &self,
        request: LlmRequest,
        _diagnostics: ProviderCallDiagnostics,
    ) -> LlmFuture<'_> {
        self.complete(request)
    }

    /// Model identifier this client serves (e.g.,
    /// `"anthropic/claude-haiku-4-5"`). The provider router uses
    /// this for routing diagnostics; the LLM extractor uses
    /// [`Self::model_id_hash`] for the cache key.
    fn model(&self) -> &str;

    /// 64-bit BLAKE3-low of [`Self::model`]. Cache key component
    /// 4.
    fn model_id_hash(&self) -> u64;

    /// Provider dialect used by completion requests.
    fn provider(&self) -> crate::router::Provider {
        crate::router::Provider::classify(self.model())
    }

    /// How many calls this client's provider key may hold right now, and how
    /// many it holds, across every tenant and shard on that key. The window
    /// moves as the provider answers, so a scheduler reads it per decision.
    /// `None` for a client that is not held to a provider key's window.
    fn call_window(&self) -> Option<crate::providers::limiter::CallWindow> {
        None
    }
}

/// Compute the cache-key model_id hash from a model identifier.
/// Centralised so providers + the cache lookup agree.
#[must_use]
pub fn model_id_hash(model: &str) -> u64 {
    let h = blake3::hash(model.as_bytes());
    let b = h.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[cfg(test)]
mod tests {
    use super::*;

    // We can't use blake3 here directly without adding the dep.
    // Add it to the crate so model_id_hash compiles. Test it.
    #[test]
    fn model_id_hash_is_stable() {
        let a = model_id_hash("claude-haiku-4-5");
        let b = model_id_hash("claude-haiku-4-5");
        assert_eq!(a, b);
        let c = model_id_hash("claude-sonnet-4-6");
        assert_ne!(a, c);
    }

    fn billed(cost_micro_usd: u64) -> LlmResponse {
        LlmResponse {
            content: String::new(),
            tokens_in: 100,
            tokens_out: 20,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 50,
            cost_micro_usd,
            model_version: "scenario-chat".to_owned(),
            truncated: false,
        }
    }

    #[test]
    fn an_observation_sums_the_spend_of_every_billed_call() {
        let observed = ProviderCallDiagnostics::timing_only();
        assert_eq!(observed.cost_micro_usd(), 0);
        observed.add_usage(&billed(1_200));
        observed.clone().add_usage(&billed(35));
        assert_eq!(observed.cost_micro_usd(), 1_235);
        assert_eq!(observed.usage()[0], 300, "input tokens include cache reads");
    }
}
