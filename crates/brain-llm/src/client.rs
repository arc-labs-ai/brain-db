//! `LlmClient` trait.
//!
//! Object-safe (no `async fn` in the trait itself; concrete impls
//! return `Pin<Box<dyn Future + Send + 'a>>`) so multiple
//! provider implementations can co-exist behind `Arc<dyn LlmClient>`.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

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
    sensitive_text: Box<str>,
}

impl ProviderCallDiagnostics {
    #[must_use]
    pub fn new(sensitive_text: &str) -> Self {
        Self(Arc::new(ProviderCallObservation {
            detail: Mutex::default(),
            sensitive_text: sensitive_text.into(),
        }))
    }

    #[must_use]
    pub fn snapshot(&self) -> ProviderCallDetail {
        self.0.detail.lock().unwrap().clone()
    }

    pub fn start_attempt(&self, request_body_bytes: usize, schema_bytes: usize) {
        *self.0.detail.lock().unwrap() = ProviderCallDetail {
            request_body_bytes: Some(request_body_bytes),
            response_format_schema_bytes: Some(schema_bytes),
            ..ProviderCallDetail::default()
        };
    }

    pub fn response_status(&self, status: u16) {
        self.0.detail.lock().unwrap().http_status = Some(status);
    }

    pub fn start_provider_attempt(&self, kind: &'static str, bytes: usize, schema_bytes: usize) {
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
        let mut detail = self.0.detail.lock().unwrap();
        detail.http_status = Some(status);
        if let Some(attempt) = detail.attempts.last_mut() {
            attempt.http_status = Some(status);
        }
    }

    pub fn finish_provider_attempt(&self, outcome: &'static str, wait_ms: Option<u64>) {
        if let Some(attempt) = self.0.detail.lock().unwrap().attempts.last_mut() {
            attempt.outcome = Some(outcome);
            attempt.retry_in_ms = wait_ms;
        }
    }

    pub fn provider_usage(&self, stop_reason: Option<&'static str>, thinking_tokens: Option<u64>) {
        let mut detail = self.0.detail.lock().unwrap();
        detail.stop_reason = stop_reason;
        detail.thinking_tokens = thinking_tokens;
    }

    pub fn record_repairs(&self, receipts: Vec<(String, &'static str)>) {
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
        let sensitive = &*self.0.sensitive_text;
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
}
