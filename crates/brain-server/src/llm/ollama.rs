//! Ollama `/api/generate` Summarizer adapter.
//!
//! Ollama runs locally (typical `http://localhost:11434`) and
//! doesn't require auth. We use the non-streaming `/api/generate`
//! shape: send a single combined prompt, wait for the full response
//! body, return `response.response` as the summary.

#![cfg(feature = "summarizer-ollama")]

use std::future::Future;
use std::pin::Pin;

use brain_llm::providers::negotiation::{error_body, MAX_ERROR_BODY_BYTES};
use brain_workers::{Summarizer, SummarizerError};
use serde::Serialize;
use tracing::warn;

use crate::consolidation_prompt::combined_prompt;
use crate::llm::bridge::{BridgePayload, SummarizerBridge};

const MAX_RESPONSE_BODY_BYTES: usize = 2 * 1024 * 1024;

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
        let body = error_body(resp, MAX_ERROR_BODY_BYTES, |_| {}).await;
        let truncated: String = body.chars().take(256).collect();
        warn!(url, status = status.as_u16(), "ollama non-success response",);
        return Err(SummarizerError::Failed(format!(
            "ollama {status}: {truncated}"
        )));
    }
    success_body(resp)
        .await
        .map_err(|error| SummarizerError::Failed(error.to_string()))
}

#[derive(Debug, thiserror::Error)]
enum OllamaResponseError {
    #[error("ollama response body exceeds {MAX_RESPONSE_BODY_BYTES} bytes")]
    TooLarge,
    #[error("ollama response body read: {0}")]
    Read(#[from] reqwest::Error),
    #[error("ollama response JSON parse: {0}")]
    Json(#[from] serde_json::Error),
}

async fn success_body(mut response: reqwest::Response) -> Result<String, OllamaResponseError> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if chunk.len() > MAX_RESPONSE_BODY_BYTES - body.len() {
            return Err(OllamaResponseError::TooLarge);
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

    async fn execute_against(
        status: &str,
        total: usize,
        prefix: &[u8],
    ) -> Result<String, SummarizerError> {
        brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let request = OllamaRequest {
            url: format!("http://{}/api/generate", listener.local_addr().unwrap()),
            body: OllamaBody {
                model: "test".into(),
                prompt: "summarize".into(),
                stream: false,
                options: OllamaOptions { temperature: 0.0 },
            },
        };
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

    #[tokio::test]
    async fn an_oversized_ollama_body_is_refused() {
        let prefix = vec![b' '; MAX_RESPONSE_BODY_BYTES + 1];
        for total in [prefix.len() + 1, prefix.len() * 2] {
            let result = execute_against("200 OK", total, &prefix).await;
            assert!(matches!(
                result,
                Err(SummarizerError::Failed(message))
                    if message == format!("ollama response body exceeds {MAX_RESPONSE_BODY_BYTES} bytes")
            ));
        }
    }

    #[tokio::test]
    async fn an_oversized_ollama_error_body_is_refused_unread() {
        let prefix = vec![b'x'; MAX_ERROR_BODY_BYTES + 1];
        for total in [prefix.len() + 1, prefix.len() * 2] {
            let result = execute_against("500 Internal Server Error", total, &prefix).await;
            assert!(matches!(
                result,
                Err(SummarizerError::Failed(message))
                    if message == "ollama 500 Internal Server Error: "
            ));
        }
    }

    #[tokio::test]
    async fn an_ollama_answer_within_the_cap_returns_its_response() {
        let body = br#"{"response":"summary"}"#;
        let result = execute_against("200 OK", body.len(), body).await;
        assert_eq!(result.unwrap(), "summary");
    }
}
