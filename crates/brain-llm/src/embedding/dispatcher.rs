//! A [`brain_embed::Dispatcher`] whose model is served over an API.
//!
//! The provider supplies the wire shape — endpoint, request body, response
//! decode — and this module supplies everything that is the same whoever
//! serves the model: how a status becomes an error, how many inputs one
//! request may carry, and the numeric contract a stored vector has to satisfy.
//!
//! ## What a returned row must satisfy
//!
//! Brain stores unit-length vectors of exactly [`VECTOR_DIM`] lanes, and
//! `ENCODE_VECTOR_DIRECT` refuses a vector whose L2 norm is further than 1e-3
//! from one. A provider's rows are therefore checked and normalised here
//! rather than trusted: a row of the wrong width is refused, a row carrying
//! NaN or Inf is refused, a row whose magnitude is nowhere near one is refused
//! as a decode failure, and every row that passes is L2-normalised before it
//! leaves. That makes the fingerprint's `normalize = true` true of the vectors
//! as stored, whatever the provider does.
//!
//! ## What this does not do
//!
//! It does not retry. A provider fault is classified and returned, and the
//! caller decides: a write's embed is on the critical path before the ack, so
//! a retry here would hold the ack open for the provider's backoff rather than
//! telling the client what happened.
//!
//! ## Admission
//!
//! A dispatcher built [`ApiDispatcher::with_admission`] sends each request
//! only once it holds a slot in its provider key's adaptive window
//! ([`ProviderLimiter`]): the window grows while requests succeed and
//! callers wait, and shrinks on the provider's capacity refusals. A request
//! that cannot be admitted before its timeout is refused as rate limited.
//! The admission wait and the provider round trip share the request's timeout.
//!
//! It does not draw on [`crate::admission`]. That budget governs what
//! *derivation* holds, and it is backed by the durable extraction queue, so
//! parking there defers work rather than losing it. An embed has no such queue
//! behind it: it is the write's own critical path, and parking it on
//! derivation's budget would make a derivation backlog stall every ack.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_embed::{
    compute_api_fingerprint, BatchLimits, Dispatcher, EmbedBatchFuture, EmbedError, EmbedFuture,
    VECTOR_DIM,
};

use crate::embedding::identity::VectorSpaceIdentity;
use crate::embedding::transport::{EmbedHttpRequest, EmbedTransport, ResponseCap};
use crate::error::LlmError;
use crate::provider_http::run_on_provider_runtime;
use crate::providers::limiter::{LimitPermit, ProviderLimiter, Throttle};
use crate::resolver::CredentialScope;

use super::provider_message::provider_message;

/// Largest magnitude a correctly decoded embedding row may have before
/// normalisation, and the reciprocal of the smallest.
///
/// A provider's rows are around unit length whether or not it promises so.
/// This band exists to catch a row that decoded into the wrong numbers rather
/// than to check the provider's arithmetic: a four-byte float read in the
/// wrong byte order lands in the denormal range or around 1e38, never near
/// one. Without the band those rows normalise to unit length like any other
/// and are stored as plausible nonsense.
const PLAUSIBLE_NORM_LIMIT: f32 = 1e3;

/// A model Brain reaches over HTTP.
///
/// One implementation per provider. Everything here is read on the request
/// path and must not block.
pub trait EmbeddingProvider: Send + Sync {
    /// Canonical provider name. Part of the model fingerprint, so it is the
    /// same spelling a stored credential uses.
    fn provider(&self) -> &'static str;

    /// Model id asked for, as the provider spells it.
    fn model(&self) -> &str;

    /// Lanes this provider is asked to answer in.
    fn dimensions(&self) -> u32;

    /// The deployment credential, sent as a bearer token.
    fn api_key(&self) -> &str;

    /// Absolute URL of the embeddings endpoint.
    fn url(&self) -> String;

    /// How long one request may take before it is abandoned.
    fn timeout(&self) -> std::time::Duration;

    /// What one request may carry: inputs, and tokens summed across them.
    fn request_limits(&self) -> BatchLimits;

    /// Serialise a request body for `texts`.
    fn body(&self, texts: &[&str]) -> Result<Vec<u8>, EmbedError>;

    /// Decode a successful body into one row per input, in input order.
    ///
    /// Rows are returned as the provider gave them. Width, finiteness and
    /// magnitude are checked by the dispatcher, which is the one place that
    /// knows what Brain's storage accepts.
    fn decode(&self, body: &[u8]) -> Result<Vec<Vec<f32>>, EmbedError>;

    /// [`Self::decode`], plus the input tokens the provider reported for the
    /// whole request, when it reported any.
    fn decode_metered(&self, body: &[u8]) -> Result<(Vec<Vec<f32>>, Option<u64>), EmbedError> {
        self.decode(body).map(|rows| (rows, None))
    }

    /// What this provider wants in front of a retrieval query, or the empty
    /// string when it wants nothing.
    fn query_prefix(&self) -> &str;

    /// Whether this provider answers one vector for a query and a passage of
    /// the same text. False unless the provider states otherwise.
    fn query_is_symmetric(&self) -> bool {
        false
    }
}

/// Dispatches embeds to a hosted model.
///
/// Generic over the provider so its wire shape inlines, and held behind the
/// one `Arc<dyn Dispatcher>` a shard owns.
pub struct ApiDispatcher<P: EmbeddingProvider> {
    provider: P,
    /// The model id usage is reported under, shared by every record.
    model: Arc<str>,
    transport: Arc<dyn EmbedTransport>,
    fingerprint: [u8; 16],
    max_concurrent_passes: usize,
    admission: Option<EmbedAdmission>,
}

/// A request's way into its provider key's adaptive window.
#[derive(Clone)]
struct EmbedAdmission {
    limiter: Arc<ProviderLimiter>,
    tenant: AdmittedAs,
}

/// Whose share of the window a request is counted against.
#[derive(Clone, Copy)]
enum AdmittedAs {
    /// The one tenant whose key this dispatcher embeds on.
    Tenant(CredentialScope),
    /// The tenant the embed is made for ([`crate::embedding::TenantEmbedders`]),
    /// or the house share when none was named.
    Caller,
}

impl AdmittedAs {
    fn tenant(self) -> CredentialScope {
        match self {
            Self::Tenant(tenant) => tenant,
            Self::Caller => super::tenant::caller().unwrap_or(CredentialScope::HOUSE),
        }
    }
}

impl EmbedAdmission {
    /// Wait on the provider runtime, where the window's timers run, until a
    /// request of `bytes` may be sent; give up at `timeout`.
    async fn enter(
        &self,
        provider: &'static str,
        bytes: usize,
        timeout: Duration,
    ) -> Result<(LimitPermit, Instant), EmbedError> {
        let limiter = Arc::clone(&self.limiter);
        let tenant = self.tenant.tenant();
        let tokens = u64::try_from(bytes).unwrap_or(u64::MAX).div_ceil(4);
        // A timeout with no representable deadline is refused before sending.
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or(EmbedError::ProviderTimeout { provider })?;
        run_on_provider_runtime(
            deadline.saturating_duration_since(Instant::now()),
            async move {
                limiter
                    .acquire(tenant, tokens, Some(deadline))
                    .await
                    .map(|permit| (permit, deadline))
                    .map_err(|error| admission_refused(provider, &error))
            },
            move || EmbedError::ProviderTimeout { provider },
            || EmbedError::ProviderRuntimeUnavailable { provider },
            |error| EmbedError::ProviderTransport {
                provider,
                detail: format!("embedding admission task failed: {error}"),
            },
        )
        .await
    }
}

/// Map admission refusals to the same classes as provider refusals.
fn admission_refused(provider: &'static str, error: &LlmError) -> EmbedError {
    match error {
        LlmError::Overloaded { retry_after_ms } | LlmError::RateLimit { retry_after_ms } => {
            EmbedError::ProviderRateLimit {
                provider,
                retry_after_ms: *retry_after_ms,
            }
        }
        LlmError::QuotaExhausted => spend_cap(provider, "provider spend quota exhausted".into()),
        other => EmbedError::ProviderTransport {
            provider,
            detail: format!("embedding admission: {other}"),
        },
    }
}

/// A spend cap lasts until an operator acts or the billing period turns.
/// Report it as a permanent provider error (HTTP 402) for any upstream status.
fn spend_cap(provider: &'static str, message: String) -> EmbedError {
    EmbedError::ProviderError {
        provider,
        status: 402,
        message,
    }
}

/// Split `texts` into consecutive runs each within `limits`; a text alone
/// over the token limit is a run of its own, refused by the provider.
fn request_runs<'a, 'b>(texts: &'b [&'a str], limits: BatchLimits) -> Vec<&'b [&'a str]> {
    let mut runs = Vec::new();
    let mut start = 0;
    let mut bytes = 0_u64;
    for (index, text) in texts.iter().enumerate() {
        let len = u64::try_from(text.len()).unwrap_or(u64::MAX);
        if index > start && !limits.admits(index - start, bytes, 1, len) {
            runs.push(&texts[start..index]);
            start = index;
            bytes = 0;
        }
        bytes = bytes.saturating_add(len);
    }
    if start < texts.len() {
        runs.push(&texts[start..]);
    }
    runs
}

impl<P: EmbeddingProvider> ApiDispatcher<P> {
    /// Build a dispatcher over a supplied transport, for the vector space
    /// `identity` names.
    ///
    /// The identity is the deployment's bound space, measured from the
    /// endpoint's own rows before this dispatcher was built. It is the
    /// argument and never a property of the provider: a provider knows what it
    /// asked for, not which space the arena is bound to.
    ///
    /// The transport is always the caller's: the deployment that selected this
    /// provider has already used one to probe the endpoint, and a dispatcher
    /// that built its own would hold a second connection pool and a second set
    /// of client rules. A test supplies a scripted one so request shaping and
    /// response handling can be driven without a socket.
    #[must_use]
    pub fn with_transport(
        provider: P,
        transport: Arc<dyn EmbedTransport>,
        identity: &VectorSpaceIdentity,
    ) -> Self {
        let fingerprint = compute_api_fingerprint(identity.as_str(), provider.dimensions(), true);
        Self {
            fingerprint,
            // Settled once, at construction: every request on this dispatcher
            // is admitted against the same bound, and construction happens at
            // startup after the sizing table is installed.
            max_concurrent_passes: hosted_passes(
                brain_core::bounds::active().provider_worker_threads,
            ),
            model: Arc::from(provider.model()),
            provider,
            transport,
            admission: None,
        }
    }

    /// Send each request only once it holds a slot of `limiter`'s window,
    /// counted against `tenant`'s share of it.
    #[must_use]
    pub fn with_admission(
        mut self,
        limiter: Arc<ProviderLimiter>,
        tenant: CredentialScope,
    ) -> Self {
        self.admission = Some(EmbedAdmission {
            limiter,
            tenant: AdmittedAs::Tenant(tenant),
        });
        self
    }

    /// Send each request only once it holds a slot of `limiter`'s window,
    /// counted against the share of the tenant the embed is made for: an
    /// operator's embedder, shared by every namespace without a key of its
    /// own, handed out per namespace by [`crate::embedding::TenantEmbedders`].
    #[must_use]
    pub fn with_shared_admission(mut self, limiter: Arc<ProviderLimiter>) -> Self {
        self.admission = Some(EmbedAdmission {
            limiter,
            tenant: AdmittedAs::Caller,
        });
        self
    }

    /// The provider this dispatcher serves.
    pub fn provider(&self) -> &P {
        &self.provider
    }

    /// One request: shape it, send it, and turn what came back into rows.
    async fn round_trip(&self, texts: &[&str]) -> Result<Vec<[f32; VECTOR_DIM]>, EmbedError> {
        let name = self.provider.provider();
        let mut request = EmbedHttpRequest {
            url: self.provider.url(),
            api_key: self.provider.api_key().to_owned(),
            body: self.provider.body(texts)?,
            timeout: self.provider.timeout(),
            response_cap: ResponseCap::for_rows(texts.len(), self.provider.dimensions() as usize),
        };
        if request.api_key.is_empty() {
            return Err(EmbedError::ProviderAuth { provider: name });
        }
        let permit = match &self.admission {
            Some(admission) => {
                let (permit, deadline) = admission
                    .enter(name, request.body.len(), request.timeout)
                    .await?;
                request.timeout = deadline.saturating_duration_since(Instant::now());
                if request.timeout.is_zero() {
                    return Err(EmbedError::ProviderTimeout { provider: name });
                }
                Some(permit)
            }
            None => None,
        };
        let response = self.transport.post(request).await?;
        let signal = response.signal();
        let throttle = Throttle::classify(response.status, &signal, &response.body);
        if let Some(permit) = &permit {
            match throttle {
                Some(throttle) => {
                    // The caller decides whether and when to resend.
                    let _resend_at = permit.throttled(throttle, &signal);
                }
                None if (200..=299).contains(&response.status) => permit.succeeded(&signal),
                None => {}
            }
        }
        drop(permit);
        if throttle == Some(Throttle::SpendCap) {
            return Err(spend_cap(
                name,
                provider_message(&response.body, self.provider.api_key(), texts),
            ));
        }
        match response.status {
            200..=299 => {}
            401 | 403 => return Err(EmbedError::ProviderAuth { provider: name }),
            429 => {
                return Err(EmbedError::ProviderRateLimit {
                    provider: name,
                    retry_after_ms: signal.retry_after().map_or(0, |wait| {
                        u64::try_from(wait.as_millis()).unwrap_or(u64::MAX)
                    }),
                })
            }
            status => {
                return Err(EmbedError::ProviderError {
                    provider: name,
                    status,
                    message: provider_message(&response.body, self.provider.api_key(), texts),
                })
            }
        }
        let (rows, prompt_tokens) = self.provider.decode_metered(&response.body)?;
        brain_embed::usage::record_round_trip(&self.model, prompt_tokens);
        if rows.len() != texts.len() {
            return Err(EmbedError::ProviderRowCountMismatch {
                provider: name,
                expected: texts.len(),
                got: rows.len(),
            });
        }
        rows.into_iter().map(|row| self.store_ready(row)).collect()
    }

    /// Turn one provider row into a vector Brain's storage accepts.
    fn store_ready(&self, row: Vec<f32>) -> Result<[f32; VECTOR_DIM], EmbedError> {
        if row.len() != VECTOR_DIM {
            return Err(EmbedError::OutputDimMismatch {
                expected: VECTOR_DIM,
                got: row.len(),
            });
        }
        let mut vector = [0.0_f32; VECTOR_DIM];
        vector.copy_from_slice(&row);
        if let Some(bad) = vector.iter().find(|v| !v.is_finite()) {
            return Err(EmbedError::NumericFailure(format!(
                "{} returned a non-finite lane: {bad}",
                self.provider.provider()
            )));
        }
        let pre_norm = brain_embed::l2_normalize_in_place(&mut vector);
        if !(pre_norm > 1.0 / PLAUSIBLE_NORM_LIMIT && pre_norm < PLAUSIBLE_NORM_LIMIT) {
            return Err(EmbedError::ProviderDecode {
                provider: self.provider.provider(),
                detail: format!(
                    "a row decoded to magnitude {pre_norm}, which no embedding has; the \
                     response was not the numbers this decode expects"
                ),
            });
        }
        Ok(vector)
    }
}

/// Passes one shard may have open against a hosted model at once.
///
/// Not a thread count. A hosted embed parks on a socket, so a second one open
/// beside the first costs a task and the bytes of a request rather than a
/// core, and there is nothing to amortise by making a caller wait for a batch:
/// one request of ten rows and ten of one row cost the provider the same
/// tokens, while the waiting caller pays the whole round trip.
///
/// What binds it is how many round trips are worth holding open before the
/// provider throttles, and no provider publishes that as a number Brain could
/// read. The figure here is the width of the runtime those requests already
/// run on, which this process sized against the cores the shard tier left —
/// floored at one, because a shard that may open no request can never embed,
/// and ceilinged by that runtime's own cap, because a request admitted beyond
/// it waits on the runtime instead of on the provider and the bound stops
/// describing anything.
fn hosted_passes(runtime_threads: usize) -> usize {
    runtime_threads.clamp(1, brain_core::bounds::MAX_PROVIDER_WORKER_THREADS)
}

impl<P: EmbeddingProvider> Dispatcher for ApiDispatcher<P> {
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
        Box::pin(async move {
            let mut rows = self.round_trip(&[text]).await?;
            rows.pop().ok_or(EmbedError::ProviderRowCountMismatch {
                provider: self.provider.provider(),
                expected: 1,
                got: 0,
            })
        })
    }

    /// One request per run of inputs within
    /// [`EmbeddingProvider::request_limits`], in input
    /// order. A batch wider than the provider accepts is split rather than
    /// refused: the caller's rows are already durable work, and the width a
    /// provider accepts is not something the caller can be expected to know.
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for slice in request_runs(texts, self.provider.request_limits()) {
                out.extend(self.round_trip(slice).await?);
            }
            Ok(out)
        })
    }

    fn query_prefix(&self) -> &str {
        self.provider.query_prefix()
    }

    fn query_is_symmetric(&self) -> bool {
        self.provider.query_is_symmetric()
    }

    fn max_concurrent_passes(&self) -> usize {
        self.max_concurrent_passes
    }

    fn batch_limits(&self) -> BatchLimits {
        self.provider.request_limits()
    }

    /// A hosted pass is a round trip, not work: the request is written, the
    /// task parks on the socket, and the thread that polled it is free until
    /// the response arrives. A caller awaits this on its own reactor and
    /// occupies no blocking lane for it.
    fn occupies_calling_thread(&self) -> bool {
        false
    }

    fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }
}

impl<P: EmbeddingProvider> std::fmt::Debug for ApiDispatcher<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiDispatcher")
            .field("provider", &self.provider.provider())
            .field("model", &self.provider.model())
            .field("dimensions", &self.provider.dimensions())
            .field("api_key_present", &!self.provider.api_key().is_empty())
            .field("max_concurrent_passes", &self.max_concurrent_passes)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::transport::{EmbedHttpFuture, EmbedHttpResponse};
    use base64::Engine as _;
    use std::sync::Mutex;

    /// A provider whose wire shape is whatever the test needs, over a
    /// transport that answers from a script.
    struct FakeProvider {
        key: String,
        dimensions: u32,
        max_inputs: usize,
    }

    impl FakeProvider {
        fn new() -> Self {
            Self {
                key: "sk-test".into(),
                dimensions: u32::try_from(VECTOR_DIM).expect("the stored width fits a u32"),
                max_inputs: 2048,
            }
        }
    }

    impl EmbeddingProvider for FakeProvider {
        fn provider(&self) -> &'static str {
            "fake"
        }
        fn model(&self) -> &str {
            "fake-embed-1"
        }
        fn dimensions(&self) -> u32 {
            self.dimensions
        }
        fn api_key(&self) -> &str {
            &self.key
        }
        fn url(&self) -> String {
            "https://example.invalid/v1/embeddings".into()
        }
        fn timeout(&self) -> std::time::Duration {
            std::time::Duration::from_secs(5)
        }
        fn request_limits(&self) -> BatchLimits {
            BatchLimits::new(
                std::num::NonZeroUsize::new(self.max_inputs).expect("a fake accepts an input"),
                std::num::NonZeroU64::MAX,
            )
        }
        fn body(&self, texts: &[&str]) -> Result<Vec<u8>, EmbedError> {
            Ok(serde_json::to_vec(&texts).expect("texts serialise"))
        }
        /// Rows arrive as base64 of their raw little-endian floats, as a real
        /// provider's do. Decimal JSON would turn a NaN lane into `null` and
        /// the fixture could not express the rows this dispatcher has to
        /// refuse.
        fn decode(&self, body: &[u8]) -> Result<Vec<Vec<f32>>, EmbedError> {
            let encoded: Vec<String> =
                serde_json::from_slice(body).map_err(|e| EmbedError::ProviderDecode {
                    provider: "fake",
                    detail: e.to_string(),
                })?;
            Ok(encoded
                .iter()
                .map(|row| {
                    base64::engine::general_purpose::STANDARD
                        .decode(row)
                        .expect("a fixture row is base64")
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes)
                        .collect()
                })
                .collect())
        }
        fn query_prefix(&self) -> &str {
            ""
        }
    }

    /// The identity a test's dispatcher is bound to.
    fn identity(seed: u64) -> VectorSpaceIdentity {
        let rows: Vec<Vec<f32>> = (0..crate::embedding::identity::IDENTITY_PROBE_INPUTS.len())
            .map(|i| {
                let mut row = vec![0.0f32; VECTOR_DIM];
                row[(seed as usize + i) % VECTOR_DIM] = 1.0;
                row
            })
            .collect();
        crate::embedding::identity::VectorSpaceReference::measure(&rows)
            .expect("a space")
            .identity()
    }

    /// Answers each request from a queue of scripted responses and records
    /// every body it was asked to send.
    struct ScriptedTransport {
        answers: Mutex<std::collections::VecDeque<EmbedHttpResponse>>,
        sent: Mutex<Vec<Vec<u8>>>,
    }

    impl ScriptedTransport {
        fn new(answers: Vec<EmbedHttpResponse>) -> Arc<Self> {
            Arc::new(Self {
                answers: Mutex::new(answers.into()),
                sent: Mutex::new(Vec::new()),
            })
        }

        fn ok(rows: &[Vec<f32>]) -> EmbedHttpResponse {
            let encoded: Vec<String> = rows
                .iter()
                .map(|row| {
                    let mut raw = Vec::with_capacity(row.len() * 4);
                    for lane in row {
                        raw.extend_from_slice(&lane.to_le_bytes());
                    }
                    base64::engine::general_purpose::STANDARD.encode(raw)
                })
                .collect();
            EmbedHttpResponse::new(
                200,
                0,
                serde_json::to_vec(&encoded).expect("rows serialise"),
            )
        }

        fn status(status: u16, retry_after_ms: u64, body: &str) -> EmbedHttpResponse {
            EmbedHttpResponse::new(status, retry_after_ms, body.as_bytes().to_vec())
        }

        fn requests(&self) -> Vec<Vec<u8>> {
            self.sent.lock().expect("sent log").clone()
        }
    }

    impl EmbedTransport for ScriptedTransport {
        fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            Box::pin(async move {
                self.sent.lock().expect("sent log").push(request.body);
                self.answers
                    .lock()
                    .expect("scripted answers")
                    .pop_front()
                    .ok_or(EmbedError::ProviderTransport {
                        provider: "fake",
                        detail: "the script ran out of answers".into(),
                    })
            })
        }
    }

    fn unit_row(first: f32) -> Vec<f32> {
        let mut row = vec![0.0_f32; VECTOR_DIM];
        row[0] = first;
        row
    }

    fn dispatcher(
        provider: FakeProvider,
        answers: Vec<EmbedHttpResponse>,
    ) -> (ApiDispatcher<FakeProvider>, Arc<ScriptedTransport>) {
        let transport = ScriptedTransport::new(answers);
        let dispatcher = ApiDispatcher::with_transport(
            provider,
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity(1),
        );
        (dispatcher, transport)
    }

    fn block_on<F: std::future::Future>(fut: F) -> F::Output {
        futures_lite::future::block_on(fut)
    }

    /// An admitted embed holds a slot of its key's window only while it is
    /// in flight, and a capacity refusal shrinks the window it was sent in.
    #[test]
    fn an_admitted_embed_holds_its_keys_window_and_a_refusal_shrinks_it() {
        use crate::providers::limiter::{LimitBounds, LimiterLabel};

        let window = Arc::new(ProviderLimiter::new(
            LimiterLabel {
                provider: "fake",
                model: Arc::from("fake-embed-1"),
            },
            LimitBounds::new(1, 8, 64),
        ));
        let (d, _t) = dispatcher(
            FakeProvider::new(),
            vec![
                ScriptedTransport::ok(&[unit_row(1.0)]),
                ScriptedTransport::status(429, 0, "slow down"),
            ],
        );
        let d = d.with_admission(Arc::clone(&window), CredentialScope::HOUSE);
        block_on(d.embed("x")).expect("admitted and answered");
        assert_eq!(window.in_flight(), 0, "a finished embed holds no slot");
        let before = window.window();
        let err = block_on(d.embed("y")).expect_err("throttled");
        assert!(matches!(err, EmbedError::ProviderRateLimit { .. }), "{err}");
        assert_eq!(window.in_flight(), 0);
        assert!(window.window() < before, "{} !< {before}", window.window());
    }

    /// Holds every request until the test releases one, and records whose
    /// embed each request was sent for.
    struct ParkedTransport {
        sent_for: Mutex<Vec<Option<CredentialScope>>>,
        release: tokio::sync::Semaphore,
    }

    impl EmbedTransport for ParkedTransport {
        fn post<'a>(&'a self, _request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            self.sent_for
                .lock()
                .expect("sent log")
                .push(super::super::tenant::caller());
            Box::pin(async move {
                self.release
                    .acquire()
                    .await
                    .expect("the release gate stays open")
                    .forget();
                Ok(ScriptedTransport::ok(&[unit_row(1.0)]))
            })
        }
    }

    /// The operator's embedder is shared by every namespace without a key of
    /// its own. A namespace filling the embedding window holds at most its
    /// fair share once another namespace embeds: the next free slot goes to
    /// the newcomer, not to the first namespace's queued embed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn operator_embeds_are_split_fairly_between_two_tenants() {
        use crate::providers::limiter::{LimitBounds, LimiterLabel};

        let window = Arc::new(ProviderLimiter::new(
            LimiterLabel {
                provider: "fake",
                model: Arc::from("fake-embed-1"),
            },
            LimitBounds::fixed(4),
        ));
        let transport = Arc::new(ParkedTransport {
            sent_for: Mutex::new(Vec::new()),
            release: tokio::sync::Semaphore::new(0),
        });
        let operator: Arc<dyn Dispatcher> = Arc::new(
            ApiDispatcher::with_transport(
                FakeProvider::new(),
                Arc::clone(&transport) as Arc<dyn EmbedTransport>,
                &identity(1),
            )
            .with_shared_admission(Arc::clone(&window)),
        );
        let first = CredentialScope::from_identifier("tenant-a");
        let second = CredentialScope::from_identifier("tenant-b");
        let sent = |n: usize| {
            let transport = Arc::clone(&transport);
            async move {
                while transport.sent_for.lock().expect("sent log").len() < n {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
        };
        let views = crate::embedding::TenantEmbedders::new();
        assert!(Arc::ptr_eq(
            &views.for_tenant(&operator, first),
            &views.for_tenant(&operator, first)
        ));
        let embed_for = |tenant: CredentialScope| {
            let scoped = views.for_tenant(&operator, tenant);
            tokio::spawn(async move { scoped.embed("x").await })
        };

        let mut embeds: Vec<_> = (0..5).map(|_| embed_for(first)).collect();
        tokio::time::timeout(Duration::from_secs(5), sent(4))
            .await
            .expect("a tenant alone fills the window");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(window.in_flight(), 4);
        assert_eq!(transport.sent_for.lock().expect("sent log").len(), 4);
        embeds.push(embed_for(second));
        tokio::time::sleep(Duration::from_millis(50)).await;

        transport.release.add_permits(1);
        tokio::time::timeout(Duration::from_secs(5), sent(5))
            .await
            .expect("the freed slot is handed on");
        let sent_for = transport.sent_for.lock().expect("sent log").clone();
        assert_eq!(&sent_for[..4], &[Some(first); 4]);
        assert_eq!(
            sent_for[4],
            Some(second),
            "the first tenant holds more than its half of the window, so the \
             second tenant's embed takes the freed slot before the first's queued one"
        );

        transport.release.add_permits(16);
        for embed in embeds {
            embed
                .await
                .expect("the embed task ran")
                .expect("every embed is answered");
        }
        assert_eq!(window.in_flight(), 0);
    }

    /// A batch is split into requests within both of the provider's limits.
    #[test]
    fn a_batch_is_split_within_the_providers_input_and_token_limits() {
        let limits = BatchLimits::new(
            std::num::NonZeroUsize::new(3).unwrap(),
            std::num::NonZeroU64::new(10).unwrap(),
        );
        let texts = ["aaaa", "bbbb", "ccc", "d", "e", "f", "gggggggggggg"];
        let runs: Vec<usize> = request_runs(&texts, limits)
            .iter()
            .map(|run| run.len())
            .collect();
        assert_eq!(runs, vec![2, 3, 1, 1]);
    }

    #[test]
    fn a_unit_row_comes_back_as_it_was_sent() {
        let (d, _t) = dispatcher(
            FakeProvider::new(),
            vec![ScriptedTransport::ok(&[unit_row(1.0)])],
        );
        let v = block_on(d.embed("priya works at stripe")).expect("embed");
        assert!((v[0] - 1.0).abs() < 1e-6);
    }

    /// `ENCODE_VECTOR_DIRECT` refuses a vector whose L2 norm is further than
    /// 1e-3 from one, and the endpoint reference does not say the rows it
    /// returns are unit length. A row that arrives at another magnitude is
    /// therefore normalised here, or every write would be refused downstream
    /// on one path and silently accepted on the other.
    #[test]
    fn a_row_that_is_not_unit_length_is_normalised() {
        let mut row = unit_row(3.0);
        row[1] = 4.0; // magnitude 5
        let (d, _t) = dispatcher(FakeProvider::new(), vec![ScriptedTransport::ok(&[row])]);
        let v = block_on(d.embed("x")).expect("embed");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "norm was {norm}");
        assert!((v[0] - 0.6).abs() < 1e-5);
        assert!((v[1] - 0.8).abs() < 1e-5);
    }

    /// A four-byte float read in the wrong byte order normalises to unit
    /// length like any other row and is stored as plausible nonsense. Its
    /// magnitude is what gives it away.
    #[test]
    fn a_row_whose_magnitude_no_embedding_has_is_refused() {
        for magnitude in [1e-30_f32, 1e30] {
            let (d, _t) = dispatcher(
                FakeProvider::new(),
                vec![ScriptedTransport::ok(&[unit_row(magnitude)])],
            );
            let err = block_on(d.embed("x")).expect_err("refused");
            assert!(
                matches!(err, EmbedError::ProviderDecode { .. }),
                "magnitude {magnitude} must be refused as a decode failure, got {err}",
            );
        }
    }

    #[test]
    fn a_row_carrying_a_non_finite_lane_is_refused() {
        for bad in [f32::NAN, f32::INFINITY] {
            let (d, _t) = dispatcher(
                FakeProvider::new(),
                vec![ScriptedTransport::ok(&[unit_row(bad)])],
            );
            let err = block_on(d.embed("x")).expect_err("refused");
            assert!(matches!(err, EmbedError::NumericFailure(_)), "got {err}",);
        }
    }

    #[test]
    fn a_row_of_the_wrong_width_is_refused() {
        let (d, _t) = dispatcher(
            FakeProvider::new(),
            vec![ScriptedTransport::ok(&[vec![1.0_f32; 1536]])],
        );
        let err = block_on(d.embed("x")).expect_err("refused");
        assert!(
            matches!(
                err,
                EmbedError::OutputDimMismatch {
                    expected: VECTOR_DIM,
                    got: 1536
                }
            ),
            "got {err}",
        );
    }

    /// Pairing rows to texts by position when the counts disagree is the
    /// silent corruption this path must never produce: every memory would
    /// store a plausible vector belonging to another memory's text.
    #[test]
    fn a_short_response_fails_the_whole_batch() {
        let (d, _t) = dispatcher(
            FakeProvider::new(),
            vec![ScriptedTransport::ok(&[unit_row(1.0)])],
        );
        let err = block_on(d.embed_batch(&["a", "b", "c"])).expect_err("refused");
        assert!(
            matches!(
                err,
                EmbedError::ProviderRowCountMismatch {
                    expected: 3,
                    got: 1,
                    ..
                }
            ),
            "got {err}",
        );
    }

    #[test]
    fn a_rejected_credential_is_an_auth_failure() {
        for status in [401_u16, 403] {
            let (d, _t) = dispatcher(
                FakeProvider::new(),
                vec![ScriptedTransport::status(status, 0, "nope")],
            );
            let err = block_on(d.embed("x")).expect_err("refused");
            assert!(matches!(err, EmbedError::ProviderAuth { .. }), "got {err}");
        }
    }

    /// A deployment with no credential must not spend a round trip finding
    /// out, and must not send a request with an empty bearer token.
    #[test]
    fn an_absent_credential_never_reaches_the_provider() {
        let mut provider = FakeProvider::new();
        provider.key = String::new();
        let (d, t) = dispatcher(provider, vec![]);
        let err = block_on(d.embed("x")).expect_err("refused");
        assert!(matches!(err, EmbedError::ProviderAuth { .. }), "got {err}");
        assert!(t.requests().is_empty(), "no request may be sent");
    }

    #[test]
    fn a_throttled_call_carries_the_wait_the_provider_asked_for() {
        let (d, _t) = dispatcher(
            FakeProvider::new(),
            vec![ScriptedTransport::status(429, 2_500, "slow down")],
        );
        let err = block_on(d.embed("x")).expect_err("refused");
        assert!(
            matches!(
                err,
                EmbedError::ProviderRateLimit {
                    retry_after_ms: 2_500,
                    ..
                }
            ),
            "got {err}",
        );
    }

    #[test]
    fn another_status_keeps_the_status_and_returns_a_safe_message() {
        let (d, _t) = dispatcher(
            FakeProvider::new(),
            vec![ScriptedTransport::status(
                500,
                0,
                r#"{"error":{"message":"upstream exploded"}}"#,
            )],
        );
        let err = block_on(d.embed("tenant text")).expect_err("refused");
        match err {
            EmbedError::ProviderError {
                status, message, ..
            } => {
                assert_eq!(status, 500);
                assert_eq!(message, "upstream exploded");
            }
            other => panic!("got {other}"),
        }
    }

    #[test]
    fn an_upstream_unavailable_status_with_a_spend_cap_is_permanent() {
        for status in [503, 529] {
            let (d, _t) = dispatcher(
                FakeProvider::new(),
                vec![ScriptedTransport::status(
                    status,
                    0,
                    r#"{"error":{"code":"billing_not_active"}}"#,
                )],
            );
            let err = block_on(d.embed("x")).expect_err("spend capped");
            assert!(err.is_permanent(), "HTTP {status}: {err}");
            assert!(matches!(err, EmbedError::ProviderError { status: 402, .. }));
        }
    }

    /// A batch wider than the provider accepts is split, and the rows come
    /// back in the order the caller asked for them — not the order the
    /// requests happened to return in.
    #[test]
    fn a_batch_wider_than_the_provider_accepts_is_split_in_input_order() {
        let mut provider = FakeProvider::new();
        provider.max_inputs = 2;
        let (d, t) = dispatcher(
            provider,
            vec![
                ScriptedTransport::ok(&[unit_row(1.0), unit_row(2.0)]),
                ScriptedTransport::ok(&[unit_row(3.0), unit_row(4.0)]),
                ScriptedTransport::ok(&[unit_row(5.0)]),
            ],
        );
        let rows = block_on(d.embed_batch(&["a", "b", "c", "d", "e"])).expect("batch");
        assert_eq!(rows.len(), 5);
        let sent: Vec<Vec<String>> = t
            .requests()
            .iter()
            .map(|body| serde_json::from_slice(body).expect("a request body"))
            .collect();
        assert_eq!(
            sent,
            vec![
                vec!["a".to_string(), "b".to_string()],
                vec!["c".to_string(), "d".to_string()],
                vec!["e".to_string()],
            ],
            "five inputs are three requests, each carrying its own slice in order",
        );
    }

    /// The dispatcher is what a shard holds, and what it reports decides how
    /// many requests that shard may have open. A hosted provider's bound is
    /// not the blocking-pool width, because its requests occupy no lane.
    #[test]
    fn a_hosted_provider_states_its_own_pass_bound() {
        let (d, _t) = dispatcher(FakeProvider::new(), vec![]);
        assert_eq!(
            d.max_concurrent_passes(),
            hosted_passes(brain_core::bounds::active().provider_worker_threads),
        );
    }

    /// What a shard does with an embed future follows from this answer, and a
    /// hosted request occupies the thread that polls it only long enough to
    /// write itself. Reported `true`, every one of this dispatcher's requests
    /// would be sent to a blocking lane and the shard would hold no more of
    /// them open at once than it has lanes.
    #[test]
    fn a_hosted_pass_does_not_occupy_the_thread_that_polls_it() {
        let (d, _t) = dispatcher(FakeProvider::new(), vec![]);
        assert!(!d.occupies_calling_thread());
    }

    /// A shard that may open no request can never embed, and Tokio's own
    /// `worker_threads` floors at one for the same reason.
    #[test]
    fn a_machine_with_no_headroom_still_opens_one_request() {
        assert_eq!(hosted_passes(0), 1);
    }

    /// Past the runtime's own cap a request waits on the runtime rather than
    /// on the provider, and the bound stops describing anything.
    #[test]
    fn the_bound_is_capped_by_the_runtime_the_requests_run_on() {
        let cap = brain_core::bounds::MAX_PROVIDER_WORKER_THREADS;
        assert_eq!(hosted_passes(cap), cap);
        assert_eq!(hosted_passes(cap + 1), cap);
        assert_eq!(hosted_passes(1024), cap);
    }

    /// Between the floor and the cap the bound is the headroom the shard tier
    /// left, not a figure compiled in here.
    #[test]
    fn between_them_the_bound_is_the_runtimes_width() {
        for threads in 1..=brain_core::bounds::MAX_PROVIDER_WORKER_THREADS {
            assert_eq!(hosted_passes(threads), threads);
        }
    }

    /// The arena's sixteen bytes are the bound space's name and the stored
    /// width, and nothing about the host or the model id.
    #[test]
    fn the_fingerprint_is_the_bound_identity_and_the_width() {
        let (d, _t) = dispatcher(FakeProvider::new(), vec![]);
        assert_eq!(
            d.fingerprint(),
            compute_api_fingerprint(
                identity(1).as_str(),
                u32::try_from(VECTOR_DIM).expect("the stored width fits a u32"),
                true,
            ),
        );
    }

    /// A width change is a different vector space, and an arena bound to the
    /// old one must refuse the new one rather than mix them.
    #[test]
    fn asking_for_a_different_width_changes_the_fingerprint() {
        let (narrow, _a) = dispatcher(FakeProvider::new(), vec![]);
        let mut wide_provider = FakeProvider::new();
        wide_provider.dimensions = 1536;
        let (wide, _b) = dispatcher(wide_provider, vec![]);
        assert_ne!(narrow.fingerprint(), wide.fingerprint());
    }

    #[test]
    fn a_dispatcher_never_renders_its_credential() {
        let (d, _t) = dispatcher(FakeProvider::new(), vec![]);
        let rendered = format!("{d:?}");
        assert!(!rendered.contains("sk-test"), "{rendered}");
        assert!(rendered.contains("api_key_present: true"), "{rendered}");
    }

    /// Two endpoints measured into one space carry one fingerprint, whatever
    /// host serves them and whatever each calls the model. This is what lets
    /// a deployment move behind a proxy without re-embedding a vector it
    /// already owns.
    #[test]
    fn two_endpoints_bound_to_one_identity_share_a_fingerprint() {
        let transport = ScriptedTransport::new(vec![]);
        let a = ApiDispatcher::with_transport(
            FakeProvider::new(),
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity(1),
        );
        let b = ApiDispatcher::with_transport(
            FakeProvider::new(),
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity(1),
        );
        assert_eq!(a.fingerprint(), b.fingerprint());
    }

    /// Two endpoints measured into two spaces carry two fingerprints, and an
    /// arena bound to one refuses the other.
    #[test]
    fn two_endpoints_bound_to_two_identities_get_two_fingerprints() {
        let transport = ScriptedTransport::new(vec![]);
        let a = ApiDispatcher::with_transport(
            FakeProvider::new(),
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity(1),
        );
        let b = ApiDispatcher::with_transport(
            FakeProvider::new(),
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity(7),
        );
        assert_ne!(a.fingerprint(), b.fingerprint());
    }

    /// The identity decides the fingerprint. Nothing a provider reports —
    /// its name, its model id, its own idea of what it serves — reaches the
    /// sixteen bytes the arena records.
    #[test]
    fn the_provider_contributes_nothing_but_its_width() {
        let transport = ScriptedTransport::new(vec![]);
        let mut other = FakeProvider::new();
        other.max_inputs = 7;
        let a = ApiDispatcher::with_transport(
            FakeProvider::new(),
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity(3),
        );
        let b = ApiDispatcher::with_transport(
            other,
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity(3),
        );
        assert_eq!(a.fingerprint(), b.fingerprint());
    }
}
