use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tracing::Instrument;

mod payload;
use payload::extraction;
pub use payload::{QUESTION, TURN};

pub const INPUT_TOKENS: usize = 137;
pub const OUTPUT_TOKENS: usize = 89;

pub struct Provider {
    pub base_url: String,
    completions: Arc<AtomicUsize>,
    calls: Arc<AtomicUsize>,
    listener: tokio::task::JoinHandle<()>,
}

impl Provider {
    pub async fn start(malformed: bool, organized: bool) -> Self {
        Self::scripted(move |request| {
            request
                .to_string()
                .contains(TURN)
                .then(|| extraction(malformed, organized))
        })
        .await
    }

    pub async fn scripted(script: impl Fn(&Value) -> Option<Value> + Send + 'static) -> Self {
        Self::scripted_with_delay(Duration::ZERO, script).await
    }

    pub async fn scripted_with_delay(
        delay: Duration,
        script: impl Fn(&Value) -> Option<Value> + Send + 'static,
    ) -> Self {
        brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fixture provider");
        let base_url = format!(
            "http://{}/v1",
            listener.local_addr().expect("provider address")
        );
        let completions = Arc::new(AtomicUsize::new(0));
        let counted_turn = completions.clone();
        let calls = Arc::new(AtomicUsize::new(0));
        let requests = calls.clone();
        let listener = tokio::spawn(async move {
            loop {
                let (mut stream, _) = listener.accept().await.expect("accept fixture call");
                let request = read_request(&mut stream).await;
                requests.fetch_add(1, Ordering::Relaxed);
                let content = if let Some(content) = script(&request) {
                    counted_turn.fetch_add(1, Ordering::Relaxed);
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    content
                } else {
                    json!({"version": 1, "records": [], "entities": [], "statements": [], "relations": [], "questions": [], "hyde_questions": []})
                };
                let body = json!({
                    "model": "fixture-chat",
                    "choices": [{
                        "message": {"role": "assistant", "content": content.to_string()},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": INPUT_TOKENS, "completion_tokens": OUTPUT_TOKENS}
                })
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream
                    .write_all(response.as_bytes())
                    .await
                    .expect("write fixture reply");
            }
        }.in_current_span());
        Self {
            base_url,
            completions,
            calls,
            listener,
        }
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    pub fn completions(&self) -> usize {
        self.completions.load(Ordering::Relaxed)
    }
}

impl Drop for Provider {
    fn drop(&mut self) {
        self.listener.abort();
    }
}

async fn read_request(stream: &mut TcpStream) -> Value {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .await
        .expect("read request line");
    assert!(line.starts_with("POST "));
    let mut length = None;
    loop {
        line.clear();
        assert_ne!(reader.read_line(&mut line).await.expect("read header"), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = Some(
                    value
                        .trim()
                        .parse::<usize>()
                        .expect("numeric content length"),
                );
            }
        }
    }
    let mut body = vec![0; length.expect("request content length")];
    reader
        .read_exact(&mut body)
        .await
        .expect("read provider payload");
    serde_json::from_slice(&body).expect("provider JSON")
}
