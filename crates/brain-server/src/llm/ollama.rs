//! Ollama `/api/generate` Summarizer adapter.
//!
//! Ollama runs locally (typical `http://localhost:11434`) and
//! doesn't require auth. We use the non-streaming `/api/generate`
//! shape: send a single combined prompt, wait for the full response
//! body, return `response.response` as the summary.

#![cfg(feature = "summarizer-ollama")]

use std::future::Future;
use std::pin::Pin;

use brain_llm::embedding::provider_message;
use brain_llm::providers::negotiation::{
    error_body, JSON_STRING_ESCAPE_MAX_EXPANSION, MAX_ERROR_BODY_BYTES,
};
use brain_planner::MAX_TEXT_BYTES;
use brain_workers::{Summarizer, SummarizerError};
use serde::Serialize;
use tracing::warn;

use crate::consolidation_prompt::combined_prompt;
use crate::llm::bridge::{BridgePayload, SummarizerBridge};

/// Bytes one `context` entry takes in the response JSON: a token id is a
/// llama.cpp `llama_token`, an `int32_t`
/// (<https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h>), so
/// its decimal form is at most ten digits, plus the separating comma.
const CONTEXT_ENTRY_MAX_BYTES: usize = 11;

/// The response's fixed members besides `response`, `context` and the echoed
/// model: `created_at` (RFC 3339), `done`, `done_reason` and the token counts
/// and nanosecond durations, each a Go `int64` of at most twenty digits
/// (<https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-completion>).
/// The API documents fewer than sixteen such members and none, key and value
/// together, reaches sixty-four bytes; sixteen of sixty-four bytes bounds them.
const FIXED_MEMBERS_MAX_BYTES: usize = 16 * 64;

/// The most bytes a successful `/api/generate` answer to `body` can occupy.
///
/// The summary becomes memory text, so an answer longer than
/// [`MAX_TEXT_BYTES`] (wire spec, ENCODE `text`) is one Brain could never
/// store; as a JSON string it occupies at most that times
/// [`JSON_STRING_ESCAPE_MAX_EXPANSION`]. The `context` array holds one token
/// id per token of prompt and answer, and every token encodes at least one
/// byte, so it holds at most one entry per byte of both. The echoed model name
/// is escaped like any string, and the remaining members are fixed.
fn response_body_cap(body: &OllamaBody) -> usize {
    let summary = MAX_TEXT_BYTES * JSON_STRING_ESCAPE_MAX_EXPANSION;
    let context = (body.prompt.len() + MAX_TEXT_BYTES) * CONTEXT_ENTRY_MAX_BYTES;
    let model = body.model.len() * JSON_STRING_ESCAPE_MAX_EXPANSION;
    summary + context + model + FIXED_MEMBERS_MAX_BYTES
}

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
            let req = OllamaRequest::new(url, model, temperature, memories);
            bridge.request(BridgePayload::Ollama(req)).await
        })
    }
}

pub struct OllamaRequest {
    url: String,
    body: OllamaBody,
    memories: Vec<String>,
}

impl OllamaRequest {
    fn new(url: String, model: String, temperature: f32, memories: &[&str]) -> Self {
        Self {
            url,
            body: OllamaBody {
                model,
                prompt: combined_prompt(memories),
                stream: false,
                options: OllamaOptions { temperature },
            },
            memories: memories.iter().map(|text| text.trim().to_owned()).collect(),
        }
    }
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
    let OllamaRequest {
        url,
        body,
        memories,
    } = req;
    let cap = response_body_cap(&body);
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
        let error = error_body(resp, MAX_ERROR_BODY_BYTES, |_| {}).await;
        let mut inputs = Vec::with_capacity(memories.len() + 1);
        inputs.push(body.prompt.as_str());
        inputs.extend(memories.iter().map(String::as_str));
        let message = provider_message(error.as_bytes(), "", &inputs);
        warn!(url, status = status.as_u16(), "ollama non-success response",);
        return Err(SummarizerError::Failed(format!(
            "ollama {status}: {message}"
        )));
    }
    success_body(resp, cap)
        .await
        .map_err(|error| SummarizerError::Failed(error.to_string()))
}

#[derive(Debug, thiserror::Error)]
enum OllamaResponseError {
    #[error("ollama response body exceeds {0} bytes")]
    TooLarge(usize),
    #[error("ollama response body read: {0}")]
    Read(#[from] reqwest::Error),
    #[error("ollama response JSON parse: {0}")]
    Json(#[from] serde_json::Error),
}

async fn success_body(
    mut response: reqwest::Response,
    cap: usize,
) -> Result<String, OllamaResponseError> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > cap - body.len() {
            return Err(OllamaResponseError::TooLarge(cap));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(serde_json::from_slice::<OllamaResponseBody>(&body)?.response)
}

#[derive(serde::Deserialize)]
struct OllamaResponseBody {
    response: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    /// The body `execute_against` sends when it is given no memories.
    fn test_body() -> OllamaBody {
        OllamaRequest::new(String::new(), "test".into(), 0.0, &[]).body
    }

    async fn execute_against(
        status: &str,
        total: usize,
        prefix: &[u8],
        memories: &[&str],
    ) -> Result<String, SummarizerError> {
        brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let request = OllamaRequest::new(
            format!("http://{}/api/generate", listener.local_addr().unwrap()),
            "test".into(),
            0.0,
            memories,
        );
        let serve = async {
            let (stream, _) = listener.accept().await.unwrap();
            let mut stream = BufReader::new(stream);
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            assert_eq!(line, "POST /api/generate HTTP/1.1\r\n");
            let mut content_length = None;
            loop {
                line.clear();
                assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    if name.eq_ignore_ascii_case("content-length") {
                        content_length = Some(value.trim().parse::<usize>().unwrap());
                    }
                }
            }
            let mut body = vec![0; content_length.expect("POST body length")];
            stream.read_exact(&mut body).await.unwrap();
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body).unwrap()["model"],
                "test"
            );

            let headers = format!("HTTP/1.1 {status}\r\nContent-Length: {total}\r\n\r\n");
            let mut stream = stream.into_inner();
            stream.write_all(headers.as_bytes()).await.unwrap();
            stream.write_all(prefix).await.unwrap();
            stream
        };
        // Keep the connection open while execute handles the response.
        let (_stream, result) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(serve, execute(&client, request, Duration::from_secs(30)))
        })
        .await
        .expect("execute must finish without waiting for the rest of the body");
        result
    }

    /// The success cap follows the request: each prompt byte may add one
    /// `context` entry, and the summary allowance is the memory text cap,
    /// fully escaped.
    #[test]
    fn the_ollama_response_cap_is_derived_from_the_memory_text_cap_and_the_prompt() {
        let body = test_body();
        let mut longer = test_body();
        longer.prompt.push_str(&"x".repeat(100));
        assert_eq!(
            response_body_cap(&longer) - response_body_cap(&body),
            100 * CONTEXT_ENTRY_MAX_BYTES
        );
        assert_eq!(
            response_body_cap(&body),
            MAX_TEXT_BYTES * JSON_STRING_ESCAPE_MAX_EXPANSION
                + (body.prompt.len() + MAX_TEXT_BYTES) * CONTEXT_ENTRY_MAX_BYTES
                + body.model.len() * JSON_STRING_ESCAPE_MAX_EXPANSION
                + FIXED_MEMBERS_MAX_BYTES
        );
        assert_eq!(
            i32::MAX.to_string().len() + ",".len(),
            CONTEXT_ENTRY_MAX_BYTES
        );
    }

    #[tokio::test]
    async fn an_oversized_ollama_body_is_refused() {
        let cap = response_body_cap(&test_body());
        let prefix = vec![b' '; cap + 1];
        for total in [prefix.len() + 1, prefix.len() * 2] {
            let result = execute_against("200 OK", total, &prefix, &[]).await;
            assert!(matches!(
                result,
                Err(SummarizerError::Failed(message))
                    if message == format!("ollama response body exceeds {cap} bytes")
            ));
        }
    }

    /// A summary at the memory text cap, written entirely in escapes, with a
    /// `context` entry per byte of prompt and summary, is one Brain can store,
    /// so its answer is read.
    #[tokio::test]
    async fn an_ollama_answer_carrying_a_storable_summary_is_read() {
        let summary = "\\u0001".repeat(MAX_TEXT_BYTES);
        let context =
            vec![i32::MAX.to_string(); test_body().prompt.len() + MAX_TEXT_BYTES].join(",");
        let body = format!(
            r#"{{"model":"test","created_at":"2023-08-04T19:22:45.499127Z","response":"{summary}","done":true,"context":[{context}],"total_duration":1,"eval_count":1}}"#
        );
        assert!(body.len() <= response_body_cap(&test_body()));
        let result = execute_against("200 OK", body.len(), body.as_bytes(), &[]).await;
        assert_eq!(result.unwrap(), "\u{1}".repeat(MAX_TEXT_BYTES));
    }

    #[tokio::test]
    async fn an_oversized_ollama_error_body_is_refused_unread() {
        let prefix = vec![b'x'; MAX_ERROR_BODY_BYTES + 1];
        for total in [prefix.len() + 1, prefix.len() * 2] {
            let result = execute_against("500 Internal Server Error", total, &prefix, &[]).await;
            assert!(matches!(
                result,
                Err(SummarizerError::Failed(message))
                    if message == "ollama 500 Internal Server Error: provider returned an empty error body"
            ));
        }
    }

    #[tokio::test]
    async fn an_ollama_error_never_relays_the_prompt() {
        let third_memory = "tenant third secret";
        let padded_memory = format!("  {third_memory}\n");
        let memories = [
            "tenant first\nsecret",
            "tenant second secret",
            padded_memory.as_str(),
        ];
        let prompt = combined_prompt(&memories);
        for (body, expected) in [
            (
                format!("bad input: {}", memories[0]),
                "bad input: [redacted]",
            ),
            (
                serde_json::json!({"error": format!("bad input: {}", memories[0])}).to_string(),
                "bad input: [redacted]",
            ),
            (
                format!("bad input: {}", memories[1]),
                "bad input: [redacted]",
            ),
            (
                format!("bad input: {third_memory}"),
                "bad input: [redacted]",
            ),
            (
                serde_json::json!({"error": format!("bad input: {third_memory}")}).to_string(),
                "bad input: [redacted]",
            ),
            (
                serde_json::json!({"error": format!("bad input: {prompt}")}).to_string(),
                "bad input: [redacted]",
            ),
            (
                r#"{"error":"model not found"}"#.to_owned(),
                "model not found",
            ),
        ] {
            let result = execute_against(
                "500 Internal Server Error",
                body.len(),
                body.as_bytes(),
                &memories,
            )
            .await;
            let Err(SummarizerError::Failed(message)) = result else {
                panic!("expected an Ollama provider failure, got {result:?}");
            };
            assert_eq!(
                message,
                format!("ollama 500 Internal Server Error: {expected}")
            );
        }
    }

    #[tokio::test]
    async fn an_ollama_answer_within_the_cap_returns_its_response() {
        let body = br#"{"response":"summary"}"#;
        let result = execute_against("200 OK", body.len(), body, &[]).await;
        assert_eq!(result.unwrap(), "summary");
    }
}
