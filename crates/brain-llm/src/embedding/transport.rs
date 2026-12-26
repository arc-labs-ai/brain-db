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
use std::time::Duration;

use brain_embed::EmbedError;

use crate::embedding::endpoint::AuthScheme;
use crate::provider_http::{run_on_provider_runtime, ReadIdle, PROVIDER_READ_IDLE};
use crate::providers::limiter::RateSignal;
use crate::LlmError;

/// Maximum response body size for one embeddings request, in bytes.
#[derive(Clone, Copy, Debug)]
pub struct ResponseCap(usize);

impl ResponseCap {
    /// Allow 36 bytes per decimal lane for a sign, 17 significant digits,
    /// decimal point, signed three-digit exponent, separator, newline and
    /// up to 10 spaces of indentation.
    /// Allow 128 bytes per row for its object, index and array framing.
    /// Allow 2 MiB for the response envelope, including usage and model
    /// metadata or a provider error body with MiB-scale diagnostics.
    #[must_use]
    pub fn for_rows(rows: usize, width: usize) -> Self {
        const DECIMAL_LANE: usize = 36;
        const ROW_ENVELOPE: usize = 128;
        const RESPONSE_ENVELOPE: usize = 2 * 1024 * 1024;

        let row_bytes = width
            .saturating_mul(DECIMAL_LANE)
            .saturating_add(ROW_ENVELOPE);
        Self(
            rows.saturating_mul(row_bytes)
                .saturating_add(RESPONSE_ENVELOPE),
        )
    }

    #[must_use]
    pub fn bytes(self) -> usize {
        self.0
    }
}

/// One POST to a provider's embeddings endpoint.
///
/// `api_key` is the deployment's own credential, sent as a bearer token.
pub struct EmbedHttpRequest {
    pub url: String,
    pub api_key: String,
    pub body: Vec<u8>,
    pub timeout: Duration,
    pub response_cap: ResponseCap,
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
/// Its rate signal carries the published budgets and the requested wait.
/// A `retry-after-ms: 0` header requests no wait.
#[derive(Debug)]
pub struct EmbedHttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
    rate: RateSignal,
}

impl EmbedHttpResponse {
    /// A response with a supplied wait in milliseconds. Zero requests no wait.
    #[must_use]
    pub fn new(status: u16, retry_after_ms: u64, body: Vec<u8>) -> Self {
        let wait = (retry_after_ms > 0).then(|| Duration::from_millis(retry_after_ms));
        Self {
            status,
            body,
            rate: RateSignal::new(None, None, wait, false),
        }
    }

    /// What the response says of the key's capacity: its published budgets
    /// and the wait it asked for.
    #[must_use]
    pub fn signal(&self) -> RateSignal {
        self.rate
    }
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
        Box::pin(run_on_provider_runtime(
            request.timeout,
            async move {
                let endpoint =
                    crate::egress::global()
                        .parse_url(&request.url)
                        .map_err(|denied| EmbedError::ProviderTransport {
                            provider,
                            detail: denied.to_string(),
                        })?;
                let _origin = crate::egress::reserve_origin(&endpoint).await;
                let response = http
                    .post(endpoint)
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
                // Embeddings are framed in OpenAI's shape, and so are the
                // rate-limit headers of the endpoints that serve them.
                let rate = RateSignal::openai(response.headers(), std::time::SystemTime::now());
                let body = ReadIdle::new(PROVIDER_READ_IDLE)
                    .body(response, request.response_cap.bytes())
                    .await
                    .map_err(|error| match error {
                        LlmError::Timeout => EmbedError::ProviderTimeout { provider },
                        LlmError::OutputDecodeFailed { reason } => EmbedError::ProviderDecode {
                            provider,
                            detail: reason,
                        },
                        error => EmbedError::ProviderTransport {
                            provider,
                            detail: error.to_string(),
                        },
                    })?;
                Ok(EmbedHttpResponse { status, body, rate })
            },
            move || EmbedError::ProviderTimeout { provider },
            || EmbedError::ProviderRuntimeUnavailable { provider },
            |e| EmbedError::ProviderTransport {
                provider,
                detail: format!("embedding request task failed: {e}"),
            },
        ))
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
            response_cap: ResponseCap::for_rows(1, 1),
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
            response_cap: ResponseCap::for_rows(1, 1),
        };
        assert!(format!("{request:?}").contains("api_key_present: false"));
    }

    /// A hosted embedder whose URL names the cloud metadata address is
    /// refused before a connection is attempted, so the deployment's
    /// credential is never presented to it.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_endpoint_naming_cloud_metadata_is_refused() {
        let transport = ReqwestTransport::new("openai", AuthScheme::BEARER);
        let refused = transport
            .post(EmbedHttpRequest {
                url: "https://169.254.169.254/v1/embeddings".into(),
                api_key: "sk-supersecret-value".into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(5),
                response_cap: ResponseCap::for_rows(1, 1),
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
    ///
    /// A loopback HTTP endpoint is a development destination, so the process
    /// runs under the development egress policy.
    async fn redirecting_server(
        watch: &'static str,
        success_body: Bytes,
    ) -> (String, Arc<Mutex<Vec<Seen>>>) {
        crate::egress::enable_test_development();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let addr = listener.local_addr().expect("the bound address");
        let log: Arc<Mutex<Vec<Seen>>> = Arc::new(Mutex::new(Vec::new()));
        let server_log = Arc::clone(&log);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let conn_log = Arc::clone(&server_log);
                let success_body = success_body.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |req: Request<Incoming>| {
                        let req_log = Arc::clone(&conn_log);
                        let success_body = success_body.clone();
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
                                    .body(Full::new(success_body))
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

    /// A 30x must come back as a status rather than be followed. Following one
    /// would re-send the credential to whatever host the `Location` named —
    /// a host no operator declared and no safety rule checked.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_redirect_is_not_followed() {
        let (base, log) =
            redirecting_server("authorization", Bytes::from_static(b"{\"data\":[]}")).await;
        let transport = ReqwestTransport::new("openai", AuthScheme::BEARER);
        let response = transport
            .post(EmbedHttpRequest {
                url: format!("{base}/v1/embeddings"),
                api_key: "sk-leaky-value".into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(10),
                response_cap: ResponseCap::for_rows(1, 1),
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
        let (base, log) = redirecting_server("api-key", Bytes::from_static(b"{\"data\":[]}")).await;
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
                response_cap: ResponseCap::for_rows(1, 1),
            })
            .await
            .expect("a response arrived");

        let seen = log.lock().expect("the request log").clone();
        assert_eq!(seen[0].header.as_deref(), Some("sk-leaky-value"));
    }

    async fn post_with_response_size(
        size: usize,
        response_cap: ResponseCap,
        api_key: &str,
    ) -> Result<EmbedHttpResponse, EmbedError> {
        let (base, _) = redirecting_server("authorization", Bytes::from(vec![b'x'; size])).await;
        ReqwestTransport::new("openai", AuthScheme::BEARER)
            .post(EmbedHttpRequest {
                url: format!("{base}/moved/embeddings"),
                api_key: api_key.into(),
                body: b"{}".to_vec(),
                timeout: Duration::from_secs(10),
                response_cap,
            })
            .await
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_full_batch_answer_above_the_chat_cap_is_read_whole() {
        let size = 24 * 1024 * 1024;
        let cap = ResponseCap::for_rows(2048, 1024);
        let response = post_with_response_size(size, cap, "sk-loopback-only")
            .await
            .expect("the full embeddings body is accepted");
        assert_eq!(response.status, 200);
        assert_eq!(response.body.len(), size);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_answer_past_the_embeddings_cap_is_refused() {
        let api_key = "sk-loopback-only";
        let cap = ResponseCap::for_rows(1, 1);
        let refused_size = cap.bytes() + 1;
        let Err(error) = post_with_response_size(refused_size, cap, api_key).await else {
            panic!("the oversized embeddings body was accepted");
        };
        assert!(matches!(error, EmbedError::ProviderDecode { .. }));
        assert!(!error.to_string().contains(api_key));
    }
}
