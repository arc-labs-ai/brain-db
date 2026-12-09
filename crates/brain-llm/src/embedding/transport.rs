//! The HTTP round trip a hosted embedder's request makes.
//!
//! Split from the dispatcher so request shaping, response decoding and error
//! classification can be driven without a socket. The production transport is
//! the only part that needs the network, and it is the only part a test
//! replaces.
//!
//! Every request carries a provider credential. Nothing here renders one: the
//! `Debug` impl below redacts it, and no error this module produces quotes the
//! request.

use std::future::Future;
use std::pin::Pin;
use std::time::{Duration, Instant};

use brain_embed::EmbedError;
use brain_telemetry::{at_least, Level};

use crate::call_metrics::{self, CallKind, CallOutcome, Provider};
use crate::embedding::endpoint::AuthScheme;
use crate::provider_http::{parse_retry_after, run_on_provider_runtime};

/// One POST to a provider's embeddings endpoint.
///
/// `api_key` is the deployment's own credential, sent as a bearer token.
pub struct EmbedHttpRequest {
    pub url: String,
    pub api_key: String,
    pub body: Vec<u8>,
    pub timeout: Duration,
}

/// Redacts the credential. A hosted embedder runs on the write path, where a
/// request that reaches a log reaches every operator who can read one.
impl std::fmt::Debug for EmbedHttpRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbedHttpRequest")
            .field("url", &self.url)
            .field("api_key_present", &!self.api_key.is_empty())
            .field("body_bytes", &self.body.len())
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// What a provider answered.
///
/// `retry_after_ms` is what the provider asked to be waited, or zero when it
/// asked for nothing. It is read on every response because only a throttled
/// one carries it.
#[derive(Debug)]
pub struct EmbedHttpResponse {
    pub status: u16,
    pub retry_after_ms: u64,
    pub body: Vec<u8>,
}

/// Future returned by [`EmbedTransport::post`].
pub type EmbedHttpFuture<'a> =
    Pin<Box<dyn Future<Output = Result<EmbedHttpResponse, EmbedError>> + Send + 'a>>;

/// Carries one request to a provider and brings back what it answered.
///
/// An `Err` means no response arrived — transport, timeout, or no runtime to
/// send on. Every status the provider did answer, success or not, comes back
/// as `Ok`: deciding what a status means belongs to the dispatcher, which is
/// where that decision can be read without a socket.
pub trait EmbedTransport: Send + Sync {
    fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a>;
}

/// The transport every deployment uses.
///
/// `reqwest` is hyper-based and `tokio::time::timeout` needs a timer, so the
/// whole round trip runs on the process's provider runtime rather than on the
/// caller's executor — the caller is a glommio shard thread with no Tokio
/// reactor. See [`brain_core::bounds`] for how wide that runtime is.
///
/// ## What this will not send a credential to
///
/// Every request goes out on [`crate::egress::client`]: an address a tenant
/// endpoint may not be reached at is refused as the connection is made, a
/// proxy named in the environment is not used, and a 30x comes back as that
/// status rather than re-sending the credential to the host its `Location`
/// named. The caller treats the 30x as a refusal.
pub struct ReqwestTransport {
    http: reqwest::Client,
    provider: &'static str,
    auth: AuthScheme,
}

impl ReqwestTransport {
    /// Build a transport whose errors are attributed to `provider` and whose
    /// credential is presented as `auth` wants it.
    ///
    /// Builds no runtime: the runtime is this process's one provider runtime,
    /// built on the first request. A deployment may therefore construct this
    /// before the shard count is reserved.
    #[must_use]
    pub fn new(provider: &'static str, auth: AuthScheme) -> Self {
        Self {
            http: crate::egress::client(),
            provider,
            auth,
        }
    }

    /// Build a transport over a client the caller already holds.
    ///
    /// Every tenant reaching one endpoint shares that endpoint's sockets,
    /// so the connection pool belongs to the endpoint and not to the
    /// credential presented over it. The client carries the same egress
    /// policy [`new`] applies.
    ///
    /// [`new`]: Self::new
    #[must_use]
    pub fn over(http: reqwest::Client, provider: &'static str, auth: AuthScheme) -> Self {
        Self {
            http,
            provider,
            auth,
        }
    }
}

impl std::fmt::Debug for ReqwestTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReqwestTransport")
            .field("provider", &self.provider)
            .field("auth_header", &self.auth.header)
            .finish()
    }
}

impl EmbedTransport for ReqwestTransport {
    fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
        // `reqwest::Client` is an Arc inside, so this shares one connection
        // pool across every embed rather than building one per call.
        let http = self.http.clone();
        let provider = self.provider;
        let auth_header = self.auth.header;
        let auth_value = self.auth.render(&request.api_key);
        // The whole exchange runs on the provider runtime. A reqwest::Response
        // holds a connection owned by the runtime that created it.
        let call = run_on_provider_runtime(
            request.timeout,
            async move {
                // Literal addresses bypass the resolver, so the URL check is
                // the only opportunity to refuse them.
                if let Err(denied) = crate::egress::global().check_url(&request.url) {
                    return Err(EmbedError::ProviderTransport {
                        provider,
                        detail: denied.to_string(),
                    });
                }
                if brain_telemetry::ENABLED {
                    call_metrics::global().record_bytes(
                        CallKind::Embed,
                        request.body.len() as u64,
                        0,
                    );
                }
                let response = http
                    .post(&request.url)
                    .header(auth_header, auth_value)
                    .header("content-type", "application/json")
                    .body(request.body)
                    .send()
                    .await
                    .map_err(|e| EmbedError::ProviderTransport {
                        provider,
                        detail: e.to_string(),
                    })?;
                let status = response.status().as_u16();
                let retry_after_ms = parse_retry_after(response.headers());
                let body = response
                    .bytes()
                    .await
                    .map_err(|e| EmbedError::ProviderTransport {
                        provider,
                        detail: e.to_string(),
                    })?
                    .to_vec();
                if brain_telemetry::ENABLED {
                    call_metrics::global().record_bytes(CallKind::Embed, 0, body.len() as u64);
                }
                Ok(EmbedHttpResponse {
                    status,
                    retry_after_ms,
                    body,
                })
            },
            move || EmbedError::ProviderTimeout { provider },
            || EmbedError::ProviderRuntimeUnavailable { provider },
            |e| EmbedError::ProviderTransport {
                provider,
                detail: format!("embedding request task failed: {e}"),
            },
        );
        Box::pin(async move {
            let started = at_least(Level::Timers).then(Instant::now);
            let result = call.await;
            if let Some(started) = started {
                call_metrics::global().observe_duration(
                    CallKind::Embed,
                    Provider::from_name(provider),
                    started.elapsed(),
                );
            }
            if brain_telemetry::ENABLED {
                let outcome = match &result {
                    Ok(response) => match response.status {
                        200..=299 => None,
                        401 | 403 => Some(CallOutcome::Auth),
                        429 => Some(CallOutcome::RateLimit),
                        _ => Some(CallOutcome::ProviderError),
                    },
                    Err(error) => Some(call_metrics::outcome_of_embed(error)),
                };
                if let Some(outcome) = outcome {
                    call_metrics::record_embed_outcome(provider, outcome);
                }
            }
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_never_renders_its_credential() {
        // This struct reaches a log only if something logs it, and a hosted
        // embedder runs on the write path where tracing is on by default.
        let request = EmbedHttpRequest {
            url: "https://api.openai.com/v1/embeddings".into(),
            api_key: "sk-supersecret-value".into(),
            body: b"{}".to_vec(),
            timeout: Duration::from_secs(5),
        };
        let rendered = format!("{request:?}");
        assert!(
            !rendered.contains("sk-supersecret-value"),
            "the credential must not appear in Debug output: {rendered}",
        );
        assert!(
            rendered.contains("api_key_present: true"),
            "an operator still has to be able to see that one was set: {rendered}",
        );
    }

    #[test]
    fn an_absent_credential_is_visible_as_absent() {
        let request = EmbedHttpRequest {
            url: "https://api.openai.com/v1/embeddings".into(),
            api_key: String::new(),
            body: Vec::new(),
            timeout: Duration::from_secs(5),
        };
        assert!(format!("{request:?}").contains("api_key_present: false"));
    }

    /// A throttled embed must surface the wait the provider asked for, read
    /// from the same header the completion path reads it from.
    #[test]
    fn a_throttled_embed_carries_the_wait_the_provider_asked_for() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "2.5".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), 2_500);
        assert_eq!(parse_retry_after(&reqwest::header::HeaderMap::new()), 0);
    }

    /// A hosted embedder whose URL names the cloud metadata address is
    /// refused before a connection is attempted, so the deployment's
    /// credential is never presented to it.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_endpoint_naming_cloud_metadata_is_refused() {
        let transport = ReqwestTransport::new("openai", AuthScheme::BEARER);
        let refused = transport
            .post(EmbedHttpRequest {
                url: "http://169.254.169.254/v1/embeddings".into(),
                api_key: "sk-supersecret-value".into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(5),
            })
            .await
            .expect_err("the cloud metadata address is refused");
        let reported = refused.to_string();
        assert!(reported.contains("cloud metadata"), "{reported}");
        assert!(
            !reported.contains("sk-supersecret-value"),
            "the credential must not reach an error: {reported}"
        );
    }
}

/// The two rules that only a real HTTP client can be held to: a 30x is not
/// followed, and the credential goes in the header the scheme names.
///
/// Driven against a hyper server on the loopback in this process. Nothing here
/// leaves the machine, and no provider is contacted.
#[cfg(test)]
mod client_rules {
    use super::*;
    use std::convert::Infallible;
    use std::sync::{Arc, Mutex};

    use http_body_util::Full;
    use hyper::body::{Bytes, Incoming};
    use hyper::service::service_fn;
    use hyper::{Request, Response};
    use hyper_util::rt::TokioIo;
    use tracing::Instrument;

    use crate::embedding::endpoint::AuthScheme;

    /// One request the loopback server saw.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Seen {
        path: String,
        header: Option<String>,
    }

    /// Serve `/v1/embeddings` as a redirect to a second path, and anything
    /// else as a success, recording every request and the header `watch`
    /// names.
    async fn redirecting_server(watch: &'static str) -> (String, Arc<Mutex<Vec<Seen>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let addr = listener.local_addr().expect("the bound address");
        let log: Arc<Mutex<Vec<Seen>>> = Arc::new(Mutex::new(Vec::new()));
        let server_log = Arc::clone(&log);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let conn_log = Arc::clone(&server_log);
                tokio::spawn(async move {
                    let service = service_fn(move |req: Request<Incoming>| {
                        let req_log = Arc::clone(&conn_log);
                        async move {
                            let path = req.uri().path().to_owned();
                            let header = req
                                .headers()
                                .get(watch)
                                .map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned());
                            req_log.lock().expect("the request log").push(Seen {
                                path: path.clone(),
                                header,
                            });
                            let response = if path == "/v1/embeddings" {
                                Response::builder()
                                    .status(302)
                                    .header("location", "/moved/embeddings")
                                    .body(Full::new(Bytes::new()))
                            } else {
                                Response::builder()
                                    .status(200)
                                    .body(Full::new(Bytes::from_static(b"{\"data\":[]}")))
                            };
                            Ok::<_, Infallible>(response.expect("a response"))
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), service)
                        .await;
                });
            }
        });
        (format!("http://{addr}"), log)
    }

    const EXCHANGE_RESPONSE_BODY: &[u8] = b"{\"data\":[]}";

    async fn exchange_server() -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let addr = listener.local_addr().expect("the bound address");
        let server = tokio::spawn(
            async move {
                loop {
                    let (stream, _) = listener.accept().await.expect("a loopback connection");
                    tokio::spawn(
                        async move {
                            let service = service_fn(|request: Request<Incoming>| async move {
                                let status = match request.uri().path() {
                                    "/ok" => 200,
                                    "/limited" => 429,
                                    "/slow" => {
                                        tokio::time::sleep(Duration::from_secs(1)).await;
                                        200
                                    }
                                    _ => 404,
                                };
                                let response = Response::builder()
                                    .status(status)
                                    .body(Full::new(Bytes::from_static(EXCHANGE_RESPONSE_BODY)))
                                    .expect("a response");
                                Ok::<_, Infallible>(response)
                            });
                            let _ = hyper::server::conn::http1::Builder::new()
                                .serve_connection(TokioIo::new(stream), service)
                                .await;
                        }
                        .in_current_span(),
                    );
                }
            }
            .in_current_span(),
        );
        (format!("http://{addr}"), server)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn exchange_records_bytes_and_only_terminal_transport_outcomes() {
        if !call_metrics::test_support::in_isolated_process() {
            return;
        }

        let (base, server) = exchange_server().await;
        let transport = ReqwestTransport::new("openai", AuthScheme::BEARER);
        let body = b"{\"input\":\"x\"}";
        let post = |path, timeout| {
            transport.post(EmbedHttpRequest {
                url: format!("{base}{path}"),
                api_key: "sk-test".into(),
                body: body.to_vec(),
                timeout,
            })
        };
        let kind = CallKind::Embed as usize;
        let provider = Provider::OpenAi as usize;
        let metrics = call_metrics::global();
        let before = metrics.snapshot();
        let mut expected = before.calls()[kind][provider];

        let ok = post("/ok", Duration::from_secs(10)).await.unwrap();
        assert_eq!(ok.status, 200);
        assert_eq!(ok.body.as_slice(), EXCHANGE_RESPONSE_BODY);
        let enabled = u64::from(brain_telemetry::ENABLED);
        let after_ok = metrics.snapshot();
        assert_eq!(after_ok.calls()[kind][provider], expected);
        let [sent, received] = before.bytes()[kind];
        assert_eq!(
            after_ok.bytes()[kind],
            [
                sent + enabled * body.len() as u64,
                received + enabled * EXCHANGE_RESPONSE_BODY.len() as u64,
            ],
        );

        let limited = post("/limited", Duration::from_secs(10)).await.unwrap();
        assert_eq!(limited.status, 429);
        assert_eq!(limited.body.as_slice(), EXCHANGE_RESPONSE_BODY);
        expected[CallOutcome::RateLimit as usize] += enabled;
        let after_limited = metrics.snapshot();
        assert_eq!(after_limited.calls()[kind][provider], expected);
        assert_eq!(
            after_limited.bytes()[kind],
            [
                sent + 2 * enabled * body.len() as u64,
                received + 2 * enabled * EXCHANGE_RESPONSE_BODY.len() as u64,
            ],
        );

        let timed_out = post("/slow", Duration::from_millis(50)).await.unwrap_err();
        assert!(matches!(timed_out, EmbedError::ProviderTimeout { .. }));
        assert_eq!(
            call_metrics::outcome_of_embed(&timed_out),
            CallOutcome::Timeout,
        );
        expected[CallOutcome::Timeout as usize] += enabled;
        let after_timeout = metrics.snapshot();
        assert_eq!(after_timeout.calls()[kind][provider], expected);
        assert_eq!(
            after_timeout.durations()[kind][provider].count,
            before.durations()[kind][provider].count + 3 * enabled,
        );
        server.abort();
    }

    /// A 30x must come back as a status rather than be followed. Following one
    /// would re-send the credential to whatever host the `Location` named —
    /// a host no operator declared and no safety rule checked.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_redirect_is_not_followed() {
        let (base, log) = redirecting_server("authorization").await;
        let transport = ReqwestTransport::new("openai", AuthScheme::BEARER);
        let response = transport
            .post(EmbedHttpRequest {
                url: format!("{base}/v1/embeddings"),
                api_key: "sk-leaky-value".into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(10),
            })
            .await
            .expect("the redirect itself arrived");

        assert_eq!(response.status, 302, "the 30x is the answer, not a hop");
        let seen = log.lock().expect("the request log").clone();
        assert_eq!(
            seen.len(),
            1,
            "exactly one request may be made; a second is a followed redirect: {seen:?}"
        );
        assert_eq!(seen[0].path, "/v1/embeddings");
        assert_eq!(
            seen[0].header.as_deref(),
            Some("Bearer sk-leaky-value"),
            "the declared endpoint is the one host the credential is sent to",
        );
    }

    /// The scheme decides which header carries the credential, so an endpoint
    /// family that wants another one is a value rather than a second transport.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_credential_goes_in_the_header_the_scheme_names() {
        let (base, log) = redirecting_server("api-key").await;
        let transport = ReqwestTransport::new(
            "openai",
            AuthScheme {
                header: "api-key",
                prefix: "",
            },
        );
        transport
            .post(EmbedHttpRequest {
                url: format!("{base}/moved/embeddings"),
                api_key: "sk-leaky-value".into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(10),
            })
            .await
            .expect("a response arrived");

        let seen = log.lock().expect("the request log").clone();
        assert_eq!(seen[0].header.as_deref(), Some("sk-leaky-value"));
    }
}
