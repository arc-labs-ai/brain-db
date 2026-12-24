//! What the hosted providers guarantee when a provider answers badly.
//!
//! Every case drives the public client surface (`ClientPool` / `OpenAIClient`,
//! `ApiDispatcher` + `OpenAiEmbeddings` + `ReqwestTransport`,
//! `TenantEmbedders`, `probe_chat_credential`) against a stub HTTP server on
//! 127.0.0.1 that writes raw HTTP/1.1 bytes, so a test controls framing, pauses
//! and connection cuts byte by byte. No case reaches a real provider, and every
//! deadline is a few seconds at most.
//!
//! The guarantees, by section:
//!
//! - `embed_shape`: an embeddings response is stored against the text it was
//!   made for, or refused: a duplicate, a gap or an extra row never reaches
//!   storage, a split batch that fails part-way returns nothing, and a cut
//!   body is a refusal.
//! - `embed_errors`: an embed failure is bounded and quotes neither the key
//!   nor the tenant's text; a throttle keeps the wait the provider asked for; a
//!   spend-capped key is permanent; one embed ends within one deadline.
//! - `chat_errors`: a completion's body is bounded on every path; each status
//!   maps to its class with the request count it deserves; a throttle never
//!   resends past the call's deadline.
//! - `chat_stream`: a compose stream assembles the same reply whatever its
//!   TCP framing, line endings or comments; a non-streaming proxy is read as a
//!   plain reply; a stream cut before `[DONE]` is interrupted.
//! - `chat_budget`: an empty reply that spent its budget is a billed,
//!   permanent failure sent once, streamed or not.
//! - `credentials`: a credential probe reports what the provider said, never
//!   follows a redirect, and sends nothing for a key that cannot be a header.
//! - `tenant_scope`: an operator embed is counted against the tenant it is
//!   made for only while that tenant's future is polled.
//!
//! Every error a test sees is checked for the API key in its `Display` and
//! `Debug` output.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_embed::{BatchLimits, Dispatcher, EmbedError, VECTOR_DIM};
use brain_llm::providers::limiter::{LimitBounds, LimiterLabel, ProviderLimiter};
use brain_llm::{
    ApiDispatcher, ClientPool, CredentialScope, EgressPolicy, EmbedEndpoint, LlmClient, LlmError,
    LlmRequest, OpenAiEmbeddings, Provider, ReqwestTransport, VectorSpaceIdentity,
    VectorSpaceReference, IDENTITY_PROBE_INPUTS, OPENAI_REQUEST_LIMITS,
};

/// The service deadline every embed in this binary runs under.
const DEADLINE: Duration = Duration::from_secs(3);
/// The per-call timeout every completion in this binary runs under.
const CALL_TIMEOUT: Duration = Duration::from_secs(3);
const CHAT_MODEL: &str = "gpt-4.1-mini";
const EMBED_MODEL: &str = "stub-embed";
/// Random characters only: no eight-character window of it is an English
/// word that an ordinary error message could contain.
const KEY: &str = "sk-q7XvK2mWp9RtL4nB8cJ0yHf3dGs6aQeZ";
const CHAT_COMPLETION: &str = r#"{"model":"gpt-4.1-mini","choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2}}"#;

/// Loopback endpoints are development destinations; every embed runs under a
/// short service deadline.
fn setup() {
    brain_llm::egress::configure(EgressPolicy::Development);
    brain_core::deadline::install(
        brain_core::deadline::ServiceDeadline::new(DEADLINE).expect("a non-zero deadline"),
    );
}

/// The key, and every substring of it eight characters long, are absent from
/// the error's `Display` and `Debug`.
fn assert_no_secret(rendered_for: &str, display: &str, debug: &str) {
    for text in [display, debug] {
        assert!(
            !text.contains(KEY),
            "{rendered_for}: the API key reached an error: {text}"
        );
        for start in 0..=KEY.len() - 8 {
            let piece = &KEY[start..start + 8];
            assert!(
                !text.contains(piece),
                "{rendered_for}: part of the API key ({piece}) reached an error: {text}"
            );
        }
    }
}

fn assert_llm_error_clean(error: &LlmError) {
    assert_no_secret("llm error", &error.to_string(), &format!("{error:?}"));
}

fn assert_embed_error_clean(error: &EmbedError) {
    assert_no_secret("embed error", &error.to_string(), &format!("{error:?}"));
}

/// A loopback HTTP/1.1 server that answers each request with scripted raw
/// bytes, pauses between writes, and closes the connection after each
/// answer.
mod stub {
    use std::sync::Arc;
    use std::time::Duration;

    use parking_lot::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    /// One request the stub received.
    #[derive(Clone, Debug)]
    pub struct Seen {
        pub method: String,
        pub path: String,
        pub headers: Vec<(String, String)>,
        pub body: Vec<u8>,
    }

    impl Seen {
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }

        pub fn json(&self) -> serde_json::Value {
            serde_json::from_slice(&self.body).expect("the request body is JSON")
        }
    }

    /// One step of an answer.
    pub enum Step {
        /// Write these bytes and flush them as their own segment.
        Write(Vec<u8>),
        /// Wait before the next step.
        Pause(Duration),
    }

    type Script = dyn Fn(usize, &Seen) -> Vec<Step> + Send + Sync;

    pub struct Stub {
        pub base: String,
        seen: Arc<Mutex<Vec<Seen>>>,
        listener: tokio::task::JoinHandle<()>,
    }

    impl Drop for Stub {
        fn drop(&mut self) {
            self.listener.abort();
        }
    }

    impl Stub {
        pub fn requests(&self) -> usize {
            self.seen.lock().len()
        }

        pub fn seen(&self) -> Vec<Seen> {
            self.seen.lock().clone()
        }
    }

    /// Serve every request with what `script` answers for it, given how many
    /// requests came before it.
    pub async fn serve(script: impl Fn(usize, &Seen) -> Vec<Step> + Send + Sync + 'static) -> Stub {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
        let base = format!("http://{}", listener.local_addr().expect("stub address"));
        let seen: Arc<Mutex<Vec<Seen>>> = Arc::new(Mutex::new(Vec::new()));
        let script: Arc<Script> = Arc::new(script);
        let log = Arc::clone(&seen);
        let listener = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let log = Arc::clone(&log);
                let script = Arc::clone(&script);
                tokio::spawn(async move {
                    answer(stream, &log, &*script).await;
                });
            }
        });
        Stub {
            base,
            seen,
            listener,
        }
    }

    async fn answer(mut stream: TcpStream, log: &Mutex<Vec<Seen>>, script: &Script) {
        let _ = stream.set_nodelay(true);
        let Some(request) = read_request(&mut stream).await else {
            return;
        };
        let steps = {
            let mut log = log.lock();
            let index = log.len();
            log.push(request.clone());
            script(index, &request)
        };
        for step in steps {
            match step {
                Step::Write(bytes) => {
                    if stream.write_all(&bytes).await.is_err() || stream.flush().await.is_err() {
                        return;
                    }
                }
                Step::Pause(wait) => tokio::time::sleep(wait).await,
            }
        }
        let _ = stream.shutdown().await;
    }

    async fn read_request(stream: &mut TcpStream) -> Option<Seen> {
        let mut buffer = Vec::new();
        let mut chunk = [0_u8; 16 * 1024];
        let head_end = loop {
            if let Some(at) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
                break at;
            }
            let read = stream.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            buffer.extend_from_slice(&chunk[..read]);
        };
        let head = String::from_utf8_lossy(&buffer[..head_end]).into_owned();
        let mut lines = head.split("\r\n");
        let mut request_line = lines.next()?.split(' ');
        let method = request_line.next()?.to_owned();
        let path = request_line.next()?.to_owned();
        let headers: Vec<(String, String)> = lines
            .filter_map(|line| line.split_once(':'))
            .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_owned()))
            .collect();
        let length = headers
            .iter()
            .find(|(name, _)| name == "content-length")
            .and_then(|(_, value)| value.parse::<usize>().ok())
            .unwrap_or(0);
        let mut body = buffer[head_end + 4..].to_vec();
        while body.len() < length {
            let read = stream.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            body.extend_from_slice(&chunk[..read]);
        }
        body.truncate(length);
        Some(Seen {
            method,
            path,
            headers,
            body,
        })
    }

    /// A complete response with a `content-length`.
    pub fn response(status: u16, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut head = format!(
            "HTTP/1.1 {status} Stub\r\ncontent-length: {}\r\nconnection: close\r\n",
            body.len()
        );
        for (name, value) in headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        let mut bytes = head.into_bytes();
        bytes.extend_from_slice(body);
        bytes
    }

    /// A JSON response, written in one step.
    pub fn json(status: u16, headers: &[(&str, &str)], body: &str) -> Vec<Step> {
        let mut all = vec![("content-type", "application/json")];
        all.extend_from_slice(headers);
        vec![Step::Write(response(status, &all, body.as_bytes()))]
    }

    /// The head of a server-sent-event stream; its body runs to the close.
    pub fn sse_head() -> Vec<u8> {
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n".to_vec()
    }
}

use stub::{json, Step};

// ---------------------------------------------------------------------------
// Embedding fixtures.
// ---------------------------------------------------------------------------

/// A row whose only lane is `lane`.
fn unit(lane: usize) -> Vec<f32> {
    let mut row = vec![0.0_f32; VECTOR_DIM];
    row[lane] = 1.0;
    row
}

/// The lane a stored unit row points along.
fn lane_of(vector: &[f32; VECTOR_DIM]) -> usize {
    vector
        .iter()
        .position(|lane| *lane > 0.5)
        .expect("a unit row has one lane set")
}

/// An embeddings response whose rows are `(index, lane)` in the order given.
fn embeddings_body(rows: &[(usize, usize)]) -> String {
    let data: Vec<serde_json::Value> = rows
        .iter()
        .map(|(index, lane)| {
            serde_json::json!({"object": "embedding", "index": index, "embedding": unit(*lane)})
        })
        .collect();
    serde_json::json!({
        "object": "list",
        "data": data,
        "model": EMBED_MODEL,
        "usage": {"prompt_tokens": 3, "total_tokens": 3},
    })
    .to_string()
}

fn identity() -> VectorSpaceIdentity {
    let rows: Vec<Vec<f32>> = (0..IDENTITY_PROBE_INPUTS.len()).map(unit).collect();
    VectorSpaceReference::measure(&rows)
        .expect("a measurable space")
        .identity()
}

fn embedder_with(base: &str, limits: BatchLimits) -> ApiDispatcher<OpenAiEmbeddings> {
    let width = u32::try_from(VECTOR_DIM).expect("the stored width fits a u32");
    let endpoint = EmbedEndpoint::new("stub-openai", &format!("{base}/v1"), EMBED_MODEL, width)
        .expect("a loopback development endpoint");
    let provider = OpenAiEmbeddings::new(endpoint, KEY)
        .expect("a non-empty key")
        .with_request_limits(limits);
    ApiDispatcher::with_transport(
        provider,
        Arc::new(ReqwestTransport::new("openai", OpenAiEmbeddings::AUTH)),
        &identity(),
    )
}

fn embedder(base: &str) -> ApiDispatcher<OpenAiEmbeddings> {
    embedder_with(base, OPENAI_REQUEST_LIMITS)
}

fn embed_window(calls: usize) -> Arc<ProviderLimiter> {
    Arc::new(ProviderLimiter::new(
        LimiterLabel {
            provider: "openai",
            model: Arc::from(EMBED_MODEL),
        },
        LimitBounds::new(1, calls, calls),
    ))
}

// ---------------------------------------------------------------------------
// Chat fixtures.
// ---------------------------------------------------------------------------

fn chat_pool() -> ClientPool {
    ClientPool::new(8, 64, 4, 1 << 30, Duration::from_secs(300)).with_call_ceiling(16)
}

fn chat_client(pool: &ClientPool, base: &str) -> Arc<dyn LlmClient> {
    pool.client_for(
        Provider::OpenAi,
        base,
        CHAT_MODEL,
        KEY,
        CredentialScope::from_identifier("deep-providers-tenant"),
    )
    .expect("a client")
}

fn chat_request() -> LlmRequest {
    let mut request = LlmRequest::new(CHAT_MODEL, "hello");
    request.max_tokens = 16;
    request.timeout = CALL_TIMEOUT;
    request
}

/// A compose request: it carries cached user context, so it is streamed.
fn compose_request() -> LlmRequest {
    let mut request = chat_request();
    request.messages.push(brain_llm::LlmMessage {
        role: brain_llm::LlmRole::CachedUserContext,
        content: "the memory being composed".into(),
    });
    request
}

/// A completion body padded with an ignored field to `bytes` past its
/// payload.
fn padded_completion(bytes: usize) -> String {
    let pad = "a".repeat(bytes);
    format!(
        r#"{{"model":"gpt-4.1-mini","choices":[{{"message":{{"role":"assistant","content":"ok"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":10,"completion_tokens":2}},"pad":"{pad}"}}"#
    )
}

const MIB: usize = 1024 * 1024;

mod embed_shape {
    use super::*;

    async fn embed_three(rows: &[(usize, usize)]) -> Result<Vec<[f32; VECTOR_DIM]>, EmbedError> {
        setup();
        let body = embeddings_body(rows);
        let stub = stub::serve(move |_, _| json(200, &[], &body)).await;
        let embedder = embedder(&stub.base);
        let texts = ["first", "second", "third"];
        let result = embedder.embed_batch(&texts).await;
        assert_eq!(stub.requests(), 1, "three texts are one request");
        result
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_duplicate_row_index_is_refused_not_stored_against_the_neighbouring_text() {
        for rows in [[(0, 0), (0, 1), (2, 2)], [(0, 0), (2, 1), (2, 2)]] {
            let error = embed_three(&rows)
                .await
                .expect_err("a response naming one index twice is not one row per input");
            assert!(
                matches!(error, EmbedError::ProviderDecode { .. }),
                "a duplicate index is a decode refusal: {error}"
            );
            assert_embed_error_clean(&error);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_row_index_outside_the_inputs_is_refused() {
        let error = embed_three(&[(1, 0), (2, 1), (3, 2)])
            .await
            .expect_err("index 3 names no input of three");
        assert!(
            matches!(error, EmbedError::ProviderDecode { .. }),
            "an index past the inputs is a decode refusal: {error}"
        );
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn rows_served_out_of_order_come_back_in_input_order() {
        let rows = embed_three(&[(2, 12), (0, 10), (1, 11)])
            .await
            .expect("a permutation of the indices is a full answer");
        let lanes: Vec<usize> = rows.iter().map(lane_of).collect();
        assert_eq!(
            lanes,
            vec![10, 11, 12],
            "row i is the vector for text i whatever order the provider wrote them in"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_response_with_more_rows_than_inputs_fails_the_whole_request() {
        setup();
        let body = embeddings_body(&[(0, 0), (1, 1), (2, 2)]);
        let stub = stub::serve(move |_, _| json(200, &[], &body)).await;
        let embedder = embedder(&stub.base);
        let error = embedder
            .embed_batch(&["first", "second"])
            .await
            .expect_err("three rows for two texts");
        assert!(
            matches!(
                error,
                EmbedError::ProviderRowCountMismatch {
                    expected: 2,
                    got: 3,
                    ..
                }
            ),
            "{error}"
        );
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_split_batch_whose_second_run_fails_returns_no_rows() {
        setup();
        let first = embeddings_body(&[(0, 0), (1, 1)]);
        let stub = stub::serve(move |index, _| match index {
            0 => json(200, &[], &first),
            _ => json(500, &[], r#"{"error":{"message":"boom"}}"#),
        })
        .await;
        let two_per_request = BatchLimits::new(
            std::num::NonZeroUsize::new(2).expect("two"),
            std::num::NonZeroU64::MAX,
        );
        let embedder = embedder_with(&stub.base, two_per_request);
        let error = embedder
            .embed_batch(&["a", "b", "c", "d"])
            .await
            .expect_err("the second request failed");
        assert!(
            matches!(error, EmbedError::ProviderError { status: 500, .. }),
            "the batch fails with the second run's fault, and no row of the first is returned: {error}"
        );
        assert_eq!(stub.requests(), 2, "four texts at two per request");
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_complete_body_cut_mid_json_is_a_permanent_decode_refusal() {
        setup();
        let full = embeddings_body(&[(0, 0)]);
        let cut = full[..full.len() / 2].to_owned();
        let stub = stub::serve(move |_, _| json(200, &[], &cut)).await;
        let error = embedder(&stub.base)
            .embed("text")
            .await
            .expect_err("half a JSON document");
        assert!(
            matches!(error, EmbedError::ProviderDecode { .. }),
            "{error}"
        );
        assert!(
            error.is_permanent(),
            "a body that arrived whole but does not decode is a provider fault that repeats"
        );
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_connection_cut_before_the_declared_length_is_a_transient_transport_failure() {
        setup();
        let full = embeddings_body(&[(0, 0)]);
        let stub = stub::serve(move |_, _| {
            let head = stub::response(
                200,
                &[("content-type", "application/json")],
                full.as_bytes(),
            );
            let cut = head.len() - full.len() / 2;
            vec![Step::Write(head[..cut].to_vec())]
        })
        .await;
        let error = embedder(&stub.base)
            .embed("text")
            .await
            .expect_err("the body stopped at half its length");
        assert!(
            matches!(error, EmbedError::ProviderTransport { .. }),
            "{error}"
        );
        assert!(
            !error.is_permanent(),
            "a connection cut is a blip, not a fault of the input"
        );
        assert_embed_error_clean(&error);
    }
}

mod embed_errors {
    use super::*;

    use brain_llm::embedding::transport::{
        EmbedHttpRequest, EmbedHttpResponse, EmbedTransport, ResponseCap,
    };

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_batch_answer_is_read_up_to_its_own_requests_cap() {
        setup();
        let inputs = ["text"; 64];
        let rows: Vec<_> = (0..inputs.len()).map(|index| (index, index)).collect();
        let stub = stub::serve(move |_, seen| {
            let width = seen.json()["dimensions"]
                .as_u64()
                .expect("the provider's requested width");
            let width = usize::try_from(width).expect("the requested width fits usize");
            let cap = ResponseCap::for_rows(rows.len(), width).bytes();
            let mut body = embeddings_body(&rows);
            body.extend(std::iter::repeat_n(' ', cap - body.len()));
            json(200, &[], &body)
        })
        .await;
        let dispatcher = embedder_with(&stub.base, BatchLimits::UNBOUNDED);

        let rows = dispatcher
            .embed_batch(&inputs)
            .await
            .expect("a batch answer at its request cap fits");
        assert_eq!(rows.len(), inputs.len());
        assert_eq!(stub.requests(), 1);
    }

    async fn post_embeddings(
        stub: &stub::Stub,
        rows: usize,
        width: usize,
    ) -> Result<EmbedHttpResponse, EmbedError> {
        ReqwestTransport::new("openai", OpenAiEmbeddings::AUTH)
            .post(EmbedHttpRequest {
                url: format!("{}/v1/embeddings", stub.base),
                api_key: KEY.into(),
                body: serde_json::json!({
                    "model": EMBED_MODEL,
                    "input": vec!["text"; rows],
                    "dimensions": width,
                    "encoding_format": "float",
                })
                .to_string()
                .into_bytes(),
                timeout: Duration::from_secs(15),
                response_cap: ResponseCap::for_rows(rows, width),
            })
            .await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_full_2048_by_2048_decimal_response_is_read_whole() {
        use std::fmt::Write as _;

        setup();
        const ROWS: usize = 2048;
        const WIDTH: usize = 2048;
        let lane = "\n        -1.2345678901234567e-18";
        let mut row = format!("{lane},").repeat(WIDTH - 1);
        row.push_str(lane);
        let mut body = String::from(r#"{"model":"stub-embed","data":["#);
        for index in 0..ROWS {
            if index > 0 {
                body.push(',');
            }
            write!(body, r#"{{"index":{index},"embedding":[{row}]}}"#).expect("write a row");
        }
        body.push_str(r#"],"usage":{"prompt_tokens":2048,"total_tokens":2048}}"#);
        let size = body.len();
        let stub = stub::serve(move |_, _| json(200, &[], &body)).await;
        let response = post_embeddings(&stub, ROWS, WIDTH)
            .await
            .expect("the full decimal response fits the request");
        assert_eq!(response.status, 200);
        assert_eq!(response.body.len(), size);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_response_cap_includes_its_last_byte_and_refuses_the_next() {
        setup();
        let size = ResponseCap::for_rows(1, 1).bytes();
        let stub = stub::serve(move |index, _| {
            let mut body = String::from(r#"{"data":[{"index":0,"embedding":[0.0]}]}"#);
            body.push_str(&" ".repeat(size + index - body.len()));
            json(200, &[], &body)
        })
        .await;
        let response = post_embeddings(&stub, 1, 1)
            .await
            .expect("a response at the cap fits");
        assert_eq!(response.body.len(), size);
        let error = post_embeddings(&stub, 1, 1)
            .await
            .expect_err("one byte over the cap is refused");
        assert!(
            matches!(error, EmbedError::ProviderDecode { .. }),
            "{error}"
        );
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_throttle_uses_fractional_seconds_unless_milliseconds_request_no_wait() {
        setup();
        let stub = stub::serve(|index, _| {
            let mut headers = vec![("retry-after", "2.5")];
            if index == 1 {
                headers.push(("retry-after-ms", "0"));
            }
            json(429, &headers, r#"{"error":{"code":"rate_limit_exceeded"}}"#)
        })
        .await;
        for expected in [Some(Duration::from_millis(2500)), None] {
            let response = post_embeddings(&stub, 1, 1)
                .await
                .expect("the throttle response");
            assert_eq!(response.status, 429);
            assert_eq!(response.signal().retry_after(), expected);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_oversized_embeddings_body_is_refused_at_the_request_cap() {
        setup();
        // A valid one-row response with padding beyond its request's cap.
        let mut padded: serde_json::Value =
            serde_json::from_str(&embeddings_body(&[(0, 0)])).expect("a JSON body");
        padded["pad"] = serde_json::Value::String("a".repeat(64 * MIB));
        let body = padded.to_string();
        let stub = stub::serve(move |_, _| json(200, &[], &body)).await;
        let error = embedder(&stub.base)
            .embed("text")
            .await
            .expect_err("a 64 MiB body is refused, not buffered");
        assert!(
            matches!(
                error,
                EmbedError::ProviderDecode { .. } | EmbedError::ProviderTransport { .. }
            ),
            "refused at the cap, not by the deadline: {error}"
        );
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_error_body_never_carries_the_key_or_the_input_into_the_error() {
        setup();
        let input = "the tenant's private memory text";
        for status in [500_u16, 400] {
            let stub = stub::serve(move |_, seen| {
                let echoed = seen.header("authorization").unwrap_or_default().to_owned();
                let body = serde_json::json!({
                    "error": {
                        "message": format!("bad request {echoed}: {input}"),
                        "pad": "x".repeat(MIB),
                    }
                })
                .to_string();
                json(status, &[], &body)
            })
            .await;
            let error = embedder(&stub.base)
                .embed(input)
                .await
                .expect_err("the provider refused");
            assert!(
                matches!(error, EmbedError::ProviderError { status: s, .. } if s == status),
                "{error}"
            );
            assert_embed_error_clean(&error);
            let display = error.to_string();
            assert!(
                !display.contains(input),
                "the tenant's text reached the error: {display}"
            );
            assert!(
                display.len() <= 16 * 1024,
                "an error is bounded, not the provider's whole body: {} bytes",
                display.len()
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_rejected_key_is_an_auth_failure_that_never_quotes_it() {
        setup();
        for status in [401_u16, 403] {
            let stub = stub::serve(move |_, seen| {
                let echoed = seen.header("authorization").unwrap_or_default().to_owned();
                json(
                    status,
                    &[],
                    &format!(r#"{{"error":{{"message":"{echoed}"}}}}"#),
                )
            })
            .await;
            let error = embedder(&stub.base)
                .embed("text")
                .await
                .expect_err("the key was refused");
            assert!(matches!(error, EmbedError::ProviderAuth { .. }), "{error}");
            assert_embed_error_clean(&error);
            assert_eq!(
                stub.seen()[0].header("authorization"),
                Some(format!("Bearer {KEY}").as_str()),
                "the key goes as a bearer token to the declared endpoint"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_throttle_carrying_retry_after_seconds_keeps_its_wait() {
        setup();
        let stub = stub::serve(|_, _| {
            json(
                429,
                &[("retry-after", "3")],
                r#"{"error":{"code":"rate_limit_exceeded"}}"#,
            )
        })
        .await;
        let error = embedder(&stub.base)
            .embed("text")
            .await
            .expect_err("throttled");
        assert!(
            matches!(
                error,
                EmbedError::ProviderRateLimit {
                    retry_after_ms: 3_000,
                    ..
                }
            ),
            "{error}"
        );
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_throttle_carrying_only_retry_after_ms_keeps_its_wait() {
        setup();
        let stub = stub::serve(|_, _| {
            json(
                429,
                &[("retry-after-ms", "2500")],
                r#"{"error":{"code":"rate_limit_exceeded"}}"#,
            )
        })
        .await;
        let error = embedder(&stub.base)
            .embed("text")
            .await
            .expect_err("throttled");
        assert!(
            matches!(
                error,
                EmbedError::ProviderRateLimit {
                    retry_after_ms: 2_500,
                    ..
                }
            ),
            "the wait the provider asked for reaches the caller: {error}"
        );
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_spend_capped_embedding_key_is_a_permanent_failure() {
        setup();
        let stub = stub::serve(|_, _| {
            json(
                429,
                &[],
                r#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#,
            )
        })
        .await;
        let window = embed_window(4);
        let embedder = embedder(&stub.base).with_admission(
            Arc::clone(&window),
            CredentialScope::from_identifier("capped"),
        );

        let first = embedder.embed("text").await.expect_err("spend capped");
        assert_embed_error_clean(&first);
        assert!(
            first.is_permanent() && !matches!(first, EmbedError::ProviderRateLimit { .. }),
            "a spend cap is not a rate limit: retrying it cannot succeed: {first}"
        );

        let second = embedder.embed("text").await.expect_err("the key is capped");
        assert_eq!(stub.requests(), 1, "a capped key sends nothing more");
        assert_embed_error_clean(&second);
        assert!(
            second.is_permanent() && !matches!(second, EmbedError::ProviderRateLimit { .. }),
            "the admission refusal of a capped key is as permanent as the provider's: {second}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn admission_wait_leaves_only_the_remaining_transport_timeout() {
        setup();
        let body = embeddings_body(&[(0, 0)]);
        let stub = stub::serve(move |_, _| {
            let mut steps = vec![Step::Pause(DEADLINE * 4 / 5)];
            steps.extend(json(200, &[], &body));
            steps
        })
        .await;
        let window = embed_window(1);
        let tenant = CredentialScope::from_identifier("deadline");
        let held = window
            .acquire(tenant, 1, None)
            .await
            .expect("hold the slot");
        let embedder = embedder(&stub.base).with_admission(window, tenant);

        let release = async move {
            tokio::time::sleep(DEADLINE / 2).await;
            drop(held);
        };
        let (result, ()) = tokio::join!(embedder.embed("text"), release);
        let error = result.expect_err("the delayed response misses the admission deadline");
        assert!(
            matches!(error, EmbedError::ProviderTimeout { .. }),
            "{error}"
        );
        assert_eq!(stub.requests(), 1, "admission granted before timing out");
        assert_embed_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn admission_and_the_round_trip_end_within_one_service_deadline() {
        setup();
        let serve_time = DEADLINE * 4 / 5;
        let body = embeddings_body(&[(0, 0)]);
        let stub = stub::serve(move |_, _| {
            let mut steps = vec![Step::Pause(serve_time)];
            steps.extend(json(200, &[], &body));
            steps
        })
        .await;
        let embedder = embedder(&stub.base)
            .with_admission(embed_window(1), CredentialScope::from_identifier("one"));
        let started = Instant::now();
        let first = async {
            let _ = embedder.embed("first").await;
            started.elapsed()
        };
        let second = async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let result = embedder.embed("second").await;
            if let Err(error) = &result {
                assert_embed_error_clean(error);
            }
            started.elapsed()
        };
        let (first, second) = tokio::join!(first, second);
        let bound = DEADLINE + Duration::from_millis(500);
        assert!(first <= bound, "the first embed took {first:?}");
        assert!(
            second <= bound + Duration::from_millis(50),
            "an embed waiting for a slot still ends by its deadline: {second:?} past {DEADLINE:?}"
        );
    }
}

mod chat_errors {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_plain_completion_body_over_the_limit_is_refused() {
        setup();
        let body = padded_completion(17 * MIB);
        let stub = stub::serve(move |_, _| json(200, &[], &body)).await;
        let pool = chat_pool();
        let error = chat_client(&pool, &stub.base)
            .complete(chat_request())
            .await
            .expect_err("a 17 MiB completion is past the body limit");
        assert!(
            matches!(&error, LlmError::OutputDecodeFailed { reason } if reason.contains("exceeded the body limit")),
            "{error}"
        );
        assert_llm_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_observed_completion_body_over_the_limit_is_refused() {
        setup();
        let body = padded_completion(17 * MIB);
        let stub = stub::serve(move |_, _| json(200, &[], &body)).await;
        let pool = chat_pool();
        let error = chat_client(&pool, &stub.base)
            .complete_observed(
                chat_request(),
                brain_llm::client::ProviderCallDiagnostics::timing_only(),
            )
            .await
            .expect_err("a 17 MiB completion is past the body limit");
        assert!(
            matches!(&error, LlmError::OutputDecodeFailed { reason } if reason.contains("exceeded the body limit")),
            "{error}"
        );
        assert_llm_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_completion_whose_body_stalls_fails_by_the_calls_deadline() {
        setup();
        let stub = stub::serve(|_, _| {
            // Declare a body, send a tenth of it, and go quiet.
            let head = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                         content-length: 100\r\nconnection: close\r\n\r\n{\"model\":"
                .to_vec();
            vec![Step::Write(head), Step::Pause(Duration::from_secs(30))]
        })
        .await;
        let pool = chat_pool();
        let mut request = chat_request();
        request.timeout = Duration::from_secs(1);
        let started = Instant::now();
        let error = chat_client(&pool, &stub.base)
            .complete(request)
            .await
            .expect_err("the body never finishes");
        assert!(matches!(error, LlmError::Timeout), "{error}");
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "a stalled body is cut at the call's own deadline: {:?}",
            started.elapsed()
        );
        assert_llm_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_spend_cap_fails_the_call_once_and_the_key_stops_sending() {
        setup();
        let stub = stub::serve(|_, _| {
            json(
                429,
                &[("retry-after", "1")],
                r#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#,
            )
        })
        .await;
        let pool = chat_pool();
        let client = chat_client(&pool, &stub.base);
        let error = client.complete(chat_request()).await.expect_err("capped");
        assert!(matches!(error, LlmError::QuotaExhausted), "{error}");
        assert_eq!(
            error.failure_class(),
            brain_llm::FailureClass::Permanent,
            "a spend cap is not a transient throttle"
        );
        assert_eq!(stub.requests(), 1, "a spend cap is never resent in-call");
        assert_llm_error_clean(&error);

        let again = client.complete(chat_request()).await.expect_err("capped");
        assert!(matches!(again, LlmError::QuotaExhausted), "{again}");
        assert_eq!(
            stub.requests(),
            1,
            "the next call on a capped key is refused before it is sent"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_resend_the_deadline_cannot_fit_is_never_sent() {
        setup();
        let stub = stub::serve(|_, _| {
            json(
                429,
                &[("retry-after", "30")],
                r#"{"error":{"message":"rate","type":"requests","code":"rate_limit_exceeded"}}"#,
            )
        })
        .await;
        let pool = chat_pool();
        let started = Instant::now();
        let error = chat_client(&pool, &stub.base)
            .complete(chat_request())
            .await
            .expect_err("throttled for longer than the call has");
        assert!(
            matches!(error, LlmError::RateLimit { retry_after_ms } if retry_after_ms > 0),
            "the refusal names the wait: {error}"
        );
        assert_eq!(stub.requests(), 1, "a resend that cannot fit is not sent");
        assert!(
            started.elapsed() < CALL_TIMEOUT,
            "the call returns at once rather than waiting out its deadline"
        );
        assert_llm_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn endless_throttles_stop_by_the_deadline_with_a_capacity_refusal() {
        setup();
        let stub = stub::serve(|_, _| {
            json(
                429,
                &[("retry-after-ms", "1")],
                r#"{"error":{"message":"rate","type":"requests","code":"rate_limit_exceeded"}}"#,
            )
        })
        .await;
        let pool = chat_pool();
        let mut request = chat_request();
        request.timeout = Duration::from_secs(2);
        let started = Instant::now();
        let error = chat_client(&pool, &stub.base)
            .complete(request)
            .await
            .expect_err("every attempt is throttled");
        assert!(
            matches!(
                error,
                LlmError::RateLimit { .. } | LlmError::Overloaded { .. }
            ),
            "an endless throttle ends as a capacity refusal, not a cut-off: {error}"
        );
        assert_eq!(error.failure_class(), brain_llm::FailureClass::Transient);
        assert!(
            started.elapsed() <= Duration::from_millis(2_500),
            "resends stop by the call's deadline: {:?}",
            started.elapsed()
        );
        assert!(
            stub.requests() >= 1 && stub.requests() < 20_000,
            "a bounded number of requests: {}",
            stub.requests()
        );
        assert_llm_error_clean(&error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn auth_refusals_are_permanent_and_sent_once() {
        setup();
        for status in [401_u16, 403] {
            let stub = stub::serve(move |_, seen| {
                let echoed = seen.header("authorization").unwrap_or_default().to_owned();
                json(
                    status,
                    &[],
                    &format!(r#"{{"error":{{"message":"{echoed}"}}}}"#),
                )
            })
            .await;
            let pool = chat_pool();
            let error = chat_client(&pool, &stub.base)
                .complete(chat_request())
                .await
                .expect_err("the key was refused");
            assert!(matches!(error, LlmError::Auth { .. }), "{status}: {error}");
            assert_eq!(error.failure_class(), brain_llm::FailureClass::Permanent);
            assert_eq!(stub.requests(), 1, "{status} is never resent");
            assert_llm_error_clean(&error);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn server_faults_are_transient_and_sent_once() {
        setup();
        for status in [500_u16, 502] {
            let stub =
                stub::serve(move |_, _| json(status, &[], r#"{"error":{"message":"oops"}}"#)).await;
            let pool = chat_pool();
            let error = chat_client(&pool, &stub.base)
                .complete(chat_request())
                .await
                .expect_err("the provider failed");
            assert!(
                matches!(error, LlmError::ProviderError { status: s, .. } if s == status),
                "{status}: {error}"
            );
            assert_eq!(error.failure_class(), brain_llm::FailureClass::Transient);
            assert_eq!(
                stub.requests(),
                1,
                "OpenAI does no in-call resend of {status}; the caller retries"
            );
            assert_llm_error_clean(&error);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_503_is_a_transient_provider_error_that_shrinks_the_window() {
        setup();
        let stub = stub::serve(|index, _| match index {
            0 => json(200, &[], CHAT_COMPLETION),
            _ => json(503, &[], r#"{"error":{"message":"overloaded"}}"#),
        })
        .await;
        let pool = chat_pool();
        let client = chat_client(&pool, &stub.base);
        client
            .complete(chat_request())
            .await
            .expect("the first call answers");
        let before = pool.limiter_summaries().remove(0).limit;
        let error = client
            .complete(chat_request())
            .await
            .expect_err("overloaded");
        assert!(
            matches!(error, LlmError::ProviderError { status: 503, .. }),
            "{error}"
        );
        assert_eq!(error.failure_class(), brain_llm::FailureClass::Transient);
        assert_eq!(stub.requests(), 2, "a 503 is not resent in-call");
        let after = pool.limiter_summaries().remove(0).limit;
        assert!(
            after.throttles.iter().sum::<u64>() > before.throttles.iter().sum::<u64>(),
            "a 503 is a capacity refusal the key's window counts"
        );
        assert!(
            after.window <= before.window,
            "a 503 never grows the window: {} > {}",
            after.window,
            before.window
        );
        assert_llm_error_clean(&error);
    }
}

mod chat_stream {
    use super::*;

    /// A compose stream: a comment, a content delta, a delta split across two
    /// `data:` lines, a second comment, the finish, usage in a final empty
    /// `choices` chunk, and `[DONE]`.
    fn events(line_end: &str) -> Vec<u8> {
        let lines = [
            ": keepalive",
            r#"data: {"model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":"Grüße, "}}]}"#,
            "",
            r#"data: {"model":"gpt-4.1-mini","choices":[{"index":0,"#,
            r#"data: "delta":{"content":"日本語のテキスト"}}]}"#,
            "",
            ": keepalive",
            "",
            r#"data: {"model":"gpt-4.1-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}"#,
            "",
            r#"data: {"model":"gpt-4.1-mini","choices":[],"usage":{"prompt_tokens":11,"completion_tokens":5}}"#,
            "",
            "data: [DONE]",
            "",
        ];
        let mut out = String::new();
        for line in lines {
            out.push_str(line);
            out.push_str(line_end);
        }
        out.into_bytes()
    }

    /// The head, then `body` in `piece`-byte writes with a pause between.
    fn trickled(body: Vec<u8>, piece: usize) -> Vec<Step> {
        let mut steps = vec![Step::Write(stub::sse_head())];
        for chunk in body.chunks(piece) {
            steps.push(Step::Write(chunk.to_vec()));
            steps.push(Step::Pause(Duration::from_millis(3)));
        }
        steps
    }

    async fn compose(
        script: impl Fn(usize, &stub::Seen) -> Vec<Step> + Send + Sync + 'static,
    ) -> brain_llm::LlmResponse {
        setup();
        let stub = stub::serve(script).await;
        let pool = chat_pool();
        let response = chat_client(&pool, &stub.base)
            .complete(compose_request())
            .await
            .expect("a complete stream");
        let sent = stub.seen();
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].json()["stream"], true, "a compose request streams");
        response
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_split_mid_line_and_mid_codepoint_assembles_like_one_chunk() {
        let whole = compose(|_, _| {
            let mut bytes = stub::sse_head();
            bytes.extend(events("\n"));
            vec![Step::Write(bytes)]
        })
        .await;
        // Seven-byte writes split every line, the JSON inside it and the
        // three-byte CJK codepoints.
        let split = compose(|_, _| trickled(events("\n"), 7)).await;
        assert_eq!(whole.content, "Grüße, 日本語のテキスト");
        assert_eq!(
            split.content, whole.content,
            "framing never changes the text"
        );
        assert_eq!(
            (split.tokens_in, split.tokens_out),
            (whole.tokens_in, whole.tokens_out)
        );
        assert_eq!((whole.tokens_in, whole.tokens_out), (11, 5));
        assert_eq!(split.model_version, whole.model_version);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn crlf_line_ends_and_comments_assemble_like_lf() {
        let lf = compose(|_, _| trickled(events("\n"), 64)).await;
        let crlf = compose(|_, _| trickled(events("\r\n"), 5)).await;
        assert_eq!(crlf.content, lf.content, "a CR before each LF is not text");
        assert_eq!(
            (crlf.tokens_in, crlf.tokens_out),
            (lf.tokens_in, lf.tokens_out)
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_request_answered_as_json_decodes_as_a_plain_reply() {
        let response = compose(|_, _| json(200, &[], CHAT_COMPLETION)).await;
        assert_eq!(
            response.content, "ok",
            "a proxy that ignores `stream` still answers the call"
        );
        assert_eq!((response.tokens_in, response.tokens_out), (10, 2));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stream_cut_after_its_finish_before_done_is_interrupted() {
        setup();
        let stub = stub::serve(|_, _| {
            let all = String::from_utf8(events("\n")).expect("utf-8 events");
            let cut = all.find("data: [DONE]").expect("a done marker");
            let mut bytes = stub::sse_head();
            bytes.extend_from_slice(&all.as_bytes()[..cut]);
            vec![Step::Write(bytes)]
        })
        .await;
        let pool = chat_pool();
        let error = chat_client(&pool, &stub.base)
            .complete(compose_request())
            .await
            .expect_err("no [DONE]");
        assert!(
            matches!(error, LlmError::StreamInterrupted),
            "a stream that closes before [DONE] is not accepted as complete: {error}"
        );
        assert_eq!(error.failure_class(), brain_llm::FailureClass::Transient);
        assert_llm_error_clean(&error);
    }
}

mod chat_budget {
    use super::*;

    const SPENT: &str = r#"{"model":"gpt-4.1-mini","choices":[{"message":{"role":"assistant","content":""},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":64,"completion_tokens_details":{"reasoning_tokens":64}}}"#;

    fn assert_spent(error: &LlmError) {
        match error {
            LlmError::BudgetExhausted {
                output_tokens,
                thinking_tokens,
                billed,
            } => {
                assert_eq!((*output_tokens, *thinking_tokens), (64, 64));
                assert_eq!(billed.tokens_out, 64, "the billed output travels");
                assert_eq!(billed.tokens_in, 10, "the billed input travels");
                assert!(billed.content.is_empty());
            }
            other => panic!("an empty length stop is a spent budget: {other}"),
        }
        assert_eq!(
            error.failure_class(),
            brain_llm::FailureClass::Permanent,
            "the same prompt on the same budget returns the same nothing"
        );
        assert!(error.billed_usage().is_some(), "the spend is recorded");
        assert_llm_error_clean(error);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_empty_length_stop_is_a_billed_budget_exhaustion_sent_once() {
        setup();
        let stub = stub::serve(|_, _| json(200, &[], SPENT)).await;
        let pool = chat_pool();
        let error = chat_client(&pool, &stub.base)
            .complete(chat_request())
            .await
            .expect_err("nothing usable");
        assert_spent(&error);
        assert_eq!(stub.requests(), 1, "no negotiation resend, no retry");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_streamed_empty_length_stop_is_a_billed_budget_exhaustion_sent_once() {
        setup();
        let stub = stub::serve(|_, _| {
            let events = [
                r#"data: {"model":"gpt-4.1-mini","choices":[{"index":0,"delta":{"content":""},"finish_reason":"length"}]}"#,
                r#"data: {"model":"gpt-4.1-mini","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":64,"completion_tokens_details":{"reasoning_tokens":64}}}"#,
                "data: [DONE]",
            ];
            let mut bytes = stub::sse_head();
            for event in events {
                bytes.extend_from_slice(event.as_bytes());
                bytes.extend_from_slice(b"\n\n");
            }
            vec![Step::Write(bytes)]
        })
        .await;
        let pool = chat_pool();
        let error = chat_client(&pool, &stub.base)
            .complete(compose_request())
            .await
            .expect_err("nothing usable");
        assert_spent(&error);
        assert_eq!(stub.requests(), 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_implicit_budget_sends_no_max_completion_tokens() {
        setup();
        let stub = stub::serve(|_, _| json(200, &[], CHAT_COMPLETION)).await;
        let pool = chat_pool();
        let client = chat_client(&pool, &stub.base);
        let mut implicit = chat_request();
        implicit.max_tokens = 0;
        client.complete(implicit).await.expect("an answer");
        client.complete(chat_request()).await.expect("an answer");
        let sent = stub.seen();
        let implicit = sent[0].json();
        assert!(
            implicit.get("max_completion_tokens").is_none() && implicit.get("max_tokens").is_none(),
            "a zero budget leaves the model's own limit in force: {implicit}"
        );
        assert_eq!(sent[1].json()["max_completion_tokens"], 16);
    }
}

mod credentials {
    use super::*;
    use brain_llm::{
        probe_chat_credential, ChatProbeDialect, CheckedBaseUrl, CredentialProbeOutcome,
    };

    async fn probe(stub: &stub::Stub, key: &str) -> CredentialProbeOutcome {
        let base = CheckedBaseUrl::new("openai", &format!("{}/v1", stub.base))
            .expect("a loopback development endpoint");
        probe_chat_credential(base, ChatProbeDialect::OpenAi, "gpt-wanted".into(), key).await
    }

    /// `/v1/models` answers `models`; the fallback completion answers
    /// `completion`.
    async fn routes(models: u16, completion: u16) -> stub::Stub {
        stub::serve(move |_, seen| match seen.path.as_str() {
            "/v1/models" => json(models, &[], r#"{"data":[{"id":"some-other-model"}]}"#),
            _ => json(completion, &[], r#"{"error":{"message":"no"}}"#),
        })
        .await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_models_list_without_the_model_is_not_reported_ok() {
        setup();
        let stub = routes(200, 200).await;
        let outcome = probe(&stub, KEY).await;
        assert_eq!(
            outcome,
            CredentialProbeOutcome::NotFound,
            "a model the endpoint does not list cannot serve the tenant's writes"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_completion_refused_as_a_bad_request_is_not_reported_unreachable() {
        setup();
        let stub = routes(404, 400).await;
        let outcome = probe(&stub, KEY).await;
        assert_eq!(stub.requests(), 2, "models, then the fallback completion");
        assert_ne!(
            outcome,
            CredentialProbeOutcome::Unreachable,
            "the endpoint answered; a 400 is not a connectivity fault"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn models_bad_request_can_be_followed_by_successful_completion() {
        setup();
        let stub = routes(400, 200).await;
        assert_eq!(probe(&stub, KEY).await, CredentialProbeOutcome::Ok);
        let sent = stub.seen();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[1].path, "/v1/chat/completions");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn models_bad_request_leaves_completion_bad_request_to_decide() {
        setup();
        let stub = routes(400, 400).await;
        assert_eq!(probe(&stub, KEY).await, CredentialProbeOutcome::NotFound);
        let sent = stub.seen();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[1].path, "/v1/chat/completions");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn oversized_models_list_falls_back_to_completion() {
        setup();
        let mut list = String::from(r#"{"data":[{"id":"gpt-wanted"}]}"#);
        list.push_str(&" ".repeat(1024 * 1024 + 1 - list.len()));
        let stub = stub::serve(move |_, seen| match seen.path.as_str() {
            "/v1/models" => json(200, &[], &list),
            _ => json(401, &[], r#"{"error":{"message":"unauthorized"}}"#),
        })
        .await;
        assert_eq!(
            probe(&stub, KEY).await,
            CredentialProbeOutcome::Unauthorized
        );
        let sent = stub.seen();
        assert_eq!(sent.len(), 2);
        assert_eq!(sent[1].path, "/v1/chat/completions");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn each_status_maps_to_its_outcome() {
        setup();
        for (models, completion, expected, requests) in [
            (200, 200, CredentialProbeOutcome::NotFound, 1),
            (401, 200, CredentialProbeOutcome::Unauthorized, 1),
            (403, 200, CredentialProbeOutcome::Unauthorized, 1),
            (429, 200, CredentialProbeOutcome::RateLimited, 1),
            (404, 200, CredentialProbeOutcome::Ok, 2),
            (405, 401, CredentialProbeOutcome::Unauthorized, 2),
            (404, 404, CredentialProbeOutcome::NotFound, 2),
            (404, 504, CredentialProbeOutcome::Timeout, 2),
            (404, 500, CredentialProbeOutcome::Unreachable, 2),
        ] {
            let stub = routes(models, completion).await;
            let outcome = probe(&stub, KEY).await;
            assert_eq!(
                outcome, expected,
                "/models {models}, completion {completion}"
            );
            assert_eq!(
                stub.requests(),
                requests,
                "/models {models}, completion {completion}"
            );
            let sent = stub.seen();
            assert_eq!(sent[0].method, "GET");
            if requests == 2 {
                assert_eq!(sent[1].path, "/v1/chat/completions");
                assert_eq!(sent[1].json()["max_completion_tokens"], 16);
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_models_redirect_is_refused_and_not_followed() {
        setup();
        let stub = stub::serve(|_, seen| match seen.path.as_str() {
            "/v1/models" => vec![Step::Write(stub::response(
                302,
                &[("location", "/elsewhere/models")],
                b"",
            ))],
            _ => json(200, &[], "{}"),
        })
        .await;
        let outcome = probe(&stub, KEY).await;
        assert_eq!(outcome, CredentialProbeOutcome::RefusedByPolicy);
        assert_eq!(
            stub.requests(),
            1,
            "the key is never re-sent to the host a Location names"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_key_that_cannot_be_a_header_sends_nothing() {
        setup();
        let stub = routes(200, 200).await;
        let outcome = probe(&stub, "sk-line\nbreak").await;
        assert_eq!(outcome, CredentialProbeOutcome::Unauthorized);
        assert_eq!(stub.requests(), 0, "an unsendable key makes no request");
    }
}

mod tenant_scope {
    use super::*;
    use brain_llm::embedding::TenantEmbedders;
    use futures_lite::future::{block_on, poll_once};

    /// The window every tenant-scope case shares: twelve calls, so the share
    /// of a tenant among `n` active tenants is `ceil(12 / n)`.
    const WINDOW: usize = 12;

    /// An operator embedder admitted against whichever tenant is in force,
    /// pointed at a port nothing listens on: these cases never get past
    /// admission.
    fn operator(window: &Arc<ProviderLimiter>) -> Arc<dyn Dispatcher> {
        Arc::new(embedder("http://127.0.0.1:9").with_shared_admission(Arc::clone(window)))
    }

    /// Admission runs on the provider runtime after the first poll; give it
    /// time to record the tenant.
    fn settle() {
        std::thread::sleep(Duration::from_millis(300));
    }

    #[test]
    fn a_pending_tenant_poll_leaves_no_tenant_in_force_for_the_next_operator_embed() {
        setup();
        let window = embed_window(WINDOW);
        let inner = operator(&window);
        let views = TenantEmbedders::new();
        let tenant = CredentialScope::from_identifier("tenant-a");
        let view = views.for_tenant(&inner, tenant);

        let mut viewed = view.embed("through the view");
        assert!(
            block_on(poll_once(&mut viewed)).is_none(),
            "waits in admission"
        );
        let mut house = inner.embed("outside any view");
        assert!(block_on(poll_once(&mut house)).is_none());
        settle();

        assert_eq!(window.in_flight(), 2);
        let bystander = CredentialScope::from_identifier("bystander");
        assert_eq!(
            window.share_of(bystander),
            WINDOW.div_ceil(3),
            "two tenants hold calls (tenant-a and the house), so a third gets a third; \
             a leaked tenant would leave one active tenant and a share of a half"
        );

        drop((viewed, house));
        settle();
        assert_eq!(window.in_flight(), 0, "a dropped embed holds no slot");
    }

    /// A dispatcher whose embed panics when polled.
    struct Panics;

    impl Dispatcher for Panics {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async { panic!("a provider bug") })
        }
        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async { panic!("a provider bug") })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [3; 16]
        }
    }

    #[test]
    fn a_panicking_poll_restores_the_house_share() {
        setup();
        let window = embed_window(WINDOW);
        let inner = operator(&window);
        let views = TenantEmbedders::new();
        let panics: Arc<dyn Dispatcher> = Arc::new(Panics);
        let view = views.for_tenant(&panics, CredentialScope::from_identifier("tenant-p"));

        let mut doomed = view.embed("panics");
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            block_on(poll_once(&mut doomed))
        }));
        assert!(caught.is_err(), "the inner embed panicked");
        drop(doomed);

        let mut house = inner.embed("outside any view");
        assert!(block_on(poll_once(&mut house)).is_none());
        settle();
        assert_eq!(
            window.share_of(CredentialScope::HOUSE),
            WINDOW,
            "only the house holds a call; a tenant left in force by the panic would \
             have been charged instead and the house would get half"
        );
        drop(house);
    }

    #[test]
    fn the_view_map_stays_within_twice_the_live_views() {
        setup();
        let window = embed_window(WINDOW);
        let inner = operator(&window);
        let views = TenantEmbedders::new();
        let held: Vec<Arc<dyn Dispatcher>> = (0..2)
            .map(|n| {
                views.for_tenant(
                    &inner,
                    CredentialScope::from_identifier(&format!("held-{n}")),
                )
            })
            .collect();
        for n in 0..50 {
            let transient = views.for_tenant(
                &inner,
                CredentialScope::from_identifier(&format!("gone-{n}")),
            );
            drop(transient);
            assert!(
                views.len() <= 2 * (held.len() + 1),
                "after {n} dropped views the map holds {} entries for {} live",
                views.len(),
                held.len()
            );
        }
        let again = views.for_tenant(&inner, CredentialScope::from_identifier("held-0"));
        assert!(
            Arc::ptr_eq(&again, &held[0]),
            "a held view is the same allocation for every call"
        );
    }
}
