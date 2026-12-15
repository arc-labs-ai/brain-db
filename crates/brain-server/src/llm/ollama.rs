//! Ollama `/api/generate` Summarizer adapter.
//!
//! Ollama runs locally (typical `http://localhost:11434`) and
//! doesn't require auth. We use the non-streaming `/api/generate`
//! shape: send a single combined prompt, wait for the full response
//! body, return `response.response` as the summary.

#![cfg(feature = "summarizer-ollama")]

use std::future::Future;
use std::pin::Pin;

use brain_workers::{Summarizer, SummarizerError};
use serde::Serialize;
use tracing::warn;

use crate::consolidation_prompt::combined_prompt;
use crate::llm::bridge::{BridgePayload, SummarizerBridge};

pub struct OllamaSummarizer {
    base_url: String,
    model: String,
    temperature: f32,
    bridge: SummarizerBridge,
}

impl OllamaSummarizer {
    pub fn new(
        base_url: String,
        model: String,
        temperature: f32,
        bridge: SummarizerBridge,
    ) -> Self {
        Self {
            base_url,
            model,
            temperature,
            bridge,
        }
    }
}

impl Summarizer for OllamaSummarizer {
    fn enabled(&self) -> bool {
        true
    }

    /// `namespace` is accepted and ignored: a locally-hosted model has no
    /// credential to resolve and bills no one, so there is nothing to
    /// attribute the call to.
    fn summarize<'a>(
        &'a self,
        _namespace: &'a str,
        memories: &'a [&'a str],
    ) -> Pin<Box<dyn Future<Output = Result<String, SummarizerError>> + 'a>> {
        let bridge = self.bridge.clone();
        let url = format!("{}/api/generate", self.base_url.trim_end_matches('/'));
        let model = self.model.clone();
        let temperature = self.temperature;
        Box::pin(async move {
            if memories.is_empty() {
                // Worker startup probe — see OpenAI adapter for the
                // same rationale.
                return Ok(String::new());
            }
            let prompt = combined_prompt(memories);
            let req = OllamaRequest {
                url,
                body: OllamaBody {
                    model,
                    prompt,
                    stream: false,
                    options: OllamaOptions { temperature },
                },
            };
            bridge.request(BridgePayload::Ollama(req)).await
        })
    }
}

pub struct OllamaRequest {
    pub url: String,
    pub body: OllamaBody,
}

#[derive(Serialize)]
pub struct OllamaBody {
    pub model: String,
    pub prompt: String,
    pub stream: bool,
    pub options: OllamaOptions,
}

#[derive(Serialize)]
pub struct OllamaOptions {
    pub temperature: f32,
}

/// Abandons the whole round trip past `timeout`; the client bounds only how
/// long a connection may take to establish.
pub async fn execute(
    client: &reqwest::Client,
    req: OllamaRequest,
    timeout: std::time::Duration,
) -> Result<String, SummarizerError> {
    let OllamaRequest { url, body } = req;
    let endpoint = brain_llm::egress::global()
        .parse_url(&url)
        .map_err(|error| SummarizerError::Failed(error.to_string()))?;
    let deadline = tokio::time::Instant::now() + timeout;
    let _origin = tokio::time::timeout_at(deadline, brain_llm::egress::reserve_origin(&endpoint))
        .await
        .map_err(|_| SummarizerError::Failed("ollama provider origin wait expired".into()))?;
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    let resp = match client
        .post(endpoint)
        .timeout(remaining)
        .json(&body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return Err(SummarizerError::Failed(format!("ollama POST {url}: {e}")));
        }
    };
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        let truncated: String = body.chars().take(256).collect();
        warn!(url, status = status.as_u16(), "ollama non-success response",);
        return Err(SummarizerError::Failed(format!(
            "ollama {status}: {truncated}"
        )));
    }
    let parsed: OllamaResponseBody = match resp.json().await {
        Ok(v) => v,
        Err(e) => {
            return Err(SummarizerError::Failed(format!(
                "ollama response JSON parse: {e}"
            )));
        }
    };
    Ok(parsed.response)
}

#[derive(serde::Deserialize)]
struct OllamaResponseBody {
    response: String,
}
