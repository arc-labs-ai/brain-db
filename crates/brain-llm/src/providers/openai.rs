//! OpenAI Chat Completions client.
//!
//! POST `<base_url>/chat/completions`, with the credential the caller's
//! namespace registered. `base_url` is the prefix every request path is
//! appended to and carries the version segment — `https://api.openai.com/v1`
//! for the public endpoint.
//!
//! ## Wire shape (request)
//!
//! ```json
//! {
//!   "model": "gpt-6-luna",
//!   "messages": [
//!     {"role": "system",  "content": "..."},   // optional
//!     {"role": "user",    "content": "..."}
//!   ],
//!   "max_completion_tokens": 1024,
//!   "reasoning_effort": "low",                  // configurable for extraction
//!   "response_format": {                       // optional
//!     "type": "json_schema",
//!     "json_schema": {
//!       "name": "brain_extractor_output",
//!       "strict": true,
//!       "schema": { ... }
//!     }
//!   }
//! }
//! ```
//!
//! ## Wire shape (response)
//!
//! ```json
//! {
//!   "id": "chatcmpl-...",
//!   "model": "gpt-6-luna",
//!   "choices": [
//!     {
//!       "index": 0,
//!       "message": {"role": "assistant", "content": "..."},
//!       "finish_reason": "stop"
//!     }
//!   ],
//!   "usage": {
//!     "prompt_tokens": 123,
//!     "completion_tokens": 456,
//!     "total_tokens": 579
//!   }
//! }
//! ```

use std::num::NonZeroU32;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::client::{model_id_hash, LlmClient, LlmFuture, ProviderCallDiagnostics};
use crate::error::LlmError;
use crate::pricing::ModelPricing;
use crate::provider_http::{run_on_provider_runtime, ReadIdle, PROVIDER_READ_IDLE};
use crate::providers::limiter::{
    estimated_tokens, CallAdmission, CallWindow, RateSignal, Throttle,
};
use crate::providers::negotiation::{
    self, Feature, Features, Negotiable, Negotiator, RefusalMemo, SendFuture,
};
use crate::providers::pool::TenantGate;
use crate::types::{LlmRequest, LlmResponse, LlmRole};

/// Structured-output schema name pinned for all brain LLM
/// extractor calls. OpenAI requires a non-empty name when
/// `response_format = json_schema`.
const STRUCTURED_OUTPUT_NAME: &str = "brain_extractor_output";
const MAX_ERROR_BODY_BYTES: usize = 16 * 1024;
/// Resends of one completion the provider refused for rate; a refusal past
/// them reaches the caller, whose queue defers the work.
const MAX_THROTTLE_RETRIES: usize = 3;
const RESPONSE_LIMIT: usize = 16 * 1024 * 1024;
const READ_IDLE: ReadIdle = ReadIdle::new(PROVIDER_READ_IDLE);

mod stream;

/// Reasoning effort sent on an OpenAI extraction call.
///
/// Extraction defaults to `Low`. Reasoning tokens are billed as output and are
/// generated before the first content byte, so a higher effort is an explicit
/// per-model override.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OpenAiReasoningEffort {
    None,
    Minimal,
    #[default]
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl OpenAiReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// Probe-only choice of provider-side JSON enforcement.
#[derive(Clone, Copy, Default)]
pub enum OpenAIProbeFormat {
    #[default]
    Strict,
    JsonObject,
}

/// Response events for one probe completion. Chunks count body bytes delivered by HTTP.
pub enum OpenAIProbeEvent<'a> {
    Request,
    Headers(u16),
    Chunk(usize),
    Body(&'a [u8]),
    Error,
}

type ProbeObserver = Box<dyn Fn(OpenAIProbeEvent<'_>) + Send + Sync>;

struct Probe {
    format: OpenAIProbeFormat,
    observer: ProbeObserver,
}

#[derive(Clone)]
struct ReasoningSettings {
    effort: OpenAiReasoningEffort,
    refusals: Arc<RefusalMemo>,
}

pub struct OpenAIClient {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    model_id_hash: u64,
    admission: CallAdmission,
    negotiate_features: bool,
    reasoning: Option<ReasoningSettings>,
}

impl std::fmt::Debug for OpenAIClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAIClient")
            .field("model", &self.model)
            .field("api_key_present", &!self.api_key.is_empty())
            .finish_non_exhaustive()
    }
}

impl OpenAIClient {
    /// Build over a transport the caller owns, so every tenant reaching this
    /// endpoint sends on one connection pool, holding every call to its
    /// tenant's ceiling and its key's window. Returns `None` for an empty key:
    /// a key that cannot sign a request is not a credential.
    pub fn over(
        http: reqwest::Client,
        admission: CallAdmission,
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Option<Self> {
        let key: String = api_key.into();
        if key.is_empty() {
            return None;
        }
        let model_s = model.into();
        let hash = model_id_hash(&model_s);
        Some(Self {
            http,
            base_url: base_url.into(),
            api_key: key,
            model_id_hash: hash,
            model: model_s,
            admission,
            negotiate_features: true,
            reasoning: None,
        })
    }

    /// Construct with an explicit endpoint (mock-server tests), holding every
    /// call to `gate` and a window of its own no wider than the gate's calls.
    pub fn with_endpoint(
        gate: Arc<TenantGate>,
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let model_s = model.into();
        let hash = model_id_hash(&model_s);
        Self {
            http: crate::egress::client(),
            base_url: base_url.into(),
            api_key: api_key.into(),
            model_id_hash: hash,
            admission: CallAdmission::standalone(gate, crate::router::PROVIDER_OPENAI, &model_s),
            model: model_s,
            negotiate_features: true,
            reasoning: None,
        }
    }

    /// Sample the OpenAI transport while keeping Brain's completion and compose decoders.
    pub fn complete_for_probe(
        &self,
        request: LlmRequest,
        diagnostics: Option<ProviderCallDiagnostics>,
        format: OpenAIProbeFormat,
        observer: impl Fn(OpenAIProbeEvent<'_>) + Send + Sync + 'static,
    ) -> LlmFuture<'_> {
        self.complete_inner(
            request,
            diagnostics,
            Some(Probe {
                format,
                observer: Box::new(observer),
            }),
        )
    }

    /// Send the requested feature set in one POST for diagnostics.
    #[must_use]
    pub fn without_feature_negotiation(mut self) -> Self {
        self.negotiate_features = false;
        self
    }

    #[must_use]
    pub fn with_reasoning_effort(
        mut self,
        effort: OpenAiReasoningEffort,
        refusals: Arc<RefusalMemo>,
    ) -> Self {
        self.reasoning = Some(ReasoningSettings { effort, refusals });
        self
    }

    /// The endpoint one completion is sent to.
    ///
    /// `base_url` carries the version segment the registered row named, so
    /// only the request path is appended here.
    #[cfg(test)]
    fn chat_url(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    fn complete_inner(
        &self,
        request: LlmRequest,
        diagnostics: Option<ProviderCallDiagnostics>,
        probe: Option<Probe>,
    ) -> LlmFuture<'_> {
        // Owned clones so the task is `'static`. `reqwest::Client` is an Arc
        // inside, so this shares one connection pool rather than building one
        // per completion.
        let http = self.http.clone();
        let api_key = self.api_key.clone();
        let endpoint = crate::CheckedBaseUrl::new("openai", &self.base_url)
            .map(|base| format!("{}/chat/completions", base.as_str()));
        let admission = self.admission.clone();
        let negotiate_features = self.negotiate_features;
        let reasoning = self.reasoning.clone();

        Box::pin(run_on_provider_runtime(
            request.timeout,
            async move {
                if api_key.is_empty() {
                    return Err(LlmError::Auth {
                        provider: crate::router::PROVIDER_OPENAI,
                    });
                }
                let url = endpoint.map_err(|denied| LlmError::EgressRefused {
                    provider: crate::router::PROVIDER_OPENAI,
                    detail: denied.to_string(),
                })?;
                let endpoint = reqwest::Url::parse(&url).map_err(|_| LlmError::InvalidRequest {
                    reason: "invalid OpenAI request URL".into(),
                })?;
                let weight = crate::inflight::request_bytes(&request);
                // Take the tenant ceiling and the key's window first. A call
                // waiting for either holds none of the process-wide budget.
                // OpenAI counts `max_tokens` against its token limits.
                let admitted = admission
                    .enter(&request, weight, estimated_tokens(&request, weight, true))
                    .await?;
                // Admission charges bytes against the machine's budget
                // independently of call count. Parking applies backpressure:
                // the durable queue retains deferred work. The request
                // deadline bounds both the tenant wait and the byte wait.
                let _origin = crate::egress::reserve_origin(&endpoint).await;
                let _admitted = crate::admission::global().admit_bytes(weight).await;
                let call = ChatCall {
                    http,
                    url,
                    api_key,
                    diagnostics,
                    probe,
                };
                let mut body = OpenAIRequestBody::from(&request);
                if call.probe.is_some() {
                    body.stream = false;
                    body.stream_options = None;
                }
                if let Some(settings) = &reasoning {
                    body.reasoning_effort = Some(settings.effort);
                }
                if matches!(
                    call.probe.as_ref().map(|probe| probe.format),
                    Some(OpenAIProbeFormat::JsonObject)
                ) {
                    body.response_format = Some(OpenAIResponseFormat::JsonObject);
                }
                let mut retries = 0;
                let (mut resp, relaxed) = loop {
                    // Ask for every feature the model has yet to refuse and
                    // drop only the features it refuses on this call. Pass any
                    // other 400 response through unchanged.
                    let (resp, relaxed) =
                        if negotiate_features && !request.has_cached_user_context() {
                            let memo = match &reasoning {
                                Some(settings) => &settings.refusals,
                                None => negotiation::memo(),
                            };
                            let outcome = negotiation::negotiate(memo, &call, &mut body).await?;
                            (outcome.response, outcome.relaxed)
                        } else {
                            (call.send(&body).await?, Features::none())
                        };
                    let status = resp.status().as_u16();
                    let signal = RateSignal::openai(resp.headers(), std::time::SystemTime::now());
                    if resp.status().is_success() {
                        admitted.succeeded(&signal);
                        break (resp, relaxed);
                    }
                    let capacity = matches!(status, 429 | 503 | 529);
                    let envelope = if capacity
                        || call
                            .diagnostics
                            .as_ref()
                            .is_some_and(ProviderCallDiagnostics::is_detailed)
                    {
                        negotiation::error_body(resp, MAX_ERROR_BODY_BYTES, |bytes| {
                            call.observe_error_chunk(bytes);
                        })
                        .await
                    } else {
                        String::new()
                    };
                    call.record_error(&envelope, &body);
                    let throttle = Throttle::classify(status, &signal, envelope.as_bytes());
                    let retry_at =
                        throttle.and_then(|throttle| admitted.throttled(throttle, &signal));
                    let now = std::time::Instant::now();
                    let retry_after_ms = retry_at.map_or(0, |at| {
                        u64::try_from(at.saturating_duration_since(now).as_micros().div_ceil(1000))
                            .unwrap_or(u64::MAX)
                    });
                    match throttle {
                        Some(Throttle::SpendCap | Throttle::Refused) => {
                            return Err(LlmError::QuotaExhausted);
                        }
                        Some(Throttle::Rate | Throttle::Ramp) => {
                            // The resend is admitted again, so it waits out the
                            // key's pause and fits the window the refusal shrank.
                            let resend = retry_at
                                .filter(|at| retries < MAX_THROTTLE_RETRIES && admitted.fits(*at));
                            if resend.is_none() {
                                return Err(LlmError::RateLimit { retry_after_ms });
                            }
                            retries += 1;
                            admitted.readmit().await?;
                        }
                        Some(Throttle::Overloaded) | None => {
                            return Err(match status {
                                401 | 403 => LlmError::Auth {
                                    provider: crate::router::PROVIDER_OPENAI,
                                },
                                status => rejected_request(status),
                            });
                        }
                    }
                };
                if body.stream
                    && resp
                        .headers()
                        .get(reqwest::header::CONTENT_TYPE)
                        .and_then(|header| header.to_str().ok())
                        .is_some_and(|mime| mime.starts_with("text/event-stream"))
                {
                    let payload = stream::read(resp, |bytes| call.observe_chunk(bytes)).await?;
                    if let Some(diagnostics) = &call.diagnostics {
                        let stop = payload.choices.first().and_then(|choice| {
                            match choice.finish_reason.as_deref() {
                                // protocol-token: OpenAI API finish_reason or error param value
                                Some("stop") => Some("stop"),
                                // protocol-token: OpenAI API finish_reason or error param value
                                Some("length") => Some("length"),
                                Some("content_filter") => Some("content_filter"),
                                Some("tool_calls") => Some("tool_calls"),
                                Some(_) => Some("unknown"),
                                None => None,
                            }
                        });
                        let thinking = payload
                            .usage
                            .completion_tokens_details
                            .as_ref()
                            .map(|details| details.reasoning_tokens);
                        diagnostics.provider_usage(stop, thinking);
                    }
                    return decode_openai_response(payload, &request, relaxed);
                }

                let observed = if let Some(probe) = &call.probe {
                    let mut body = Vec::new();
                    while let Some(chunk) = resp.chunk().await.map_err(LlmError::from)? {
                        call.observe_chunk(chunk.len());
                        if chunk.len() > (2 * 1024 * 1024usize).saturating_sub(body.len()) {
                            return Err(LlmError::OutputDecodeFailed {
                                reason: "openai diagnostic response exceeds 2 MiB".into(),
                            });
                        }
                        body.extend_from_slice(&chunk);
                    }
                    (probe.observer)(OpenAIProbeEvent::Body(&body));
                    Some(body)
                } else {
                    None
                };
                let payload: OpenAIResponseBody = match observed {
                    Some(body) => decode_probe_envelope(&body).map_err(|e| e.to_string()),
                    None if call.diagnostics.is_some() => {
                        let bytes = READ_IDLE
                            .observed_body(resp, RESPONSE_LIMIT, call.diagnostics.as_ref())
                            .await?;
                        serde_json::from_slice(&bytes).map_err(|e| e.to_string())
                    }
                    None => resp.json().await.map_err(|e| e.to_string()),
                }
                .map_err(|e| LlmError::OutputDecodeFailed {
                    reason: format!("openai response JSON decode: {e}"),
                })?;

                if let Some(diagnostics) = &call.diagnostics {
                    diagnostics.provider_usage(
                        None,
                        payload
                            .usage
                            .completion_tokens_details
                            .as_ref()
                            .map(|details| details.reasoning_tokens),
                    );
                }
                decode_openai_response(payload, &request, relaxed)
            },
            || LlmError::Timeout,
            || LlmError::ProviderRuntimeUnavailable,
            |e| LlmError::RequestTaskFailed {
                reason: format!("openai completion task failed: {e}"),
            },
        ))
    }
}

impl LlmClient for OpenAIClient {
    fn complete(&self, request: LlmRequest) -> LlmFuture<'_> {
        self.complete_inner(request, None, None)
    }

    fn complete_observed(
        &self,
        request: LlmRequest,
        diagnostics: ProviderCallDiagnostics,
    ) -> LlmFuture<'_> {
        self.complete_inner(request, Some(diagnostics), None)
    }

    fn provider(&self) -> crate::router::Provider {
        crate::router::Provider::OpenAi
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn model_id_hash(&self) -> u64 {
        self.model_id_hash
    }

    fn call_window(&self) -> Option<CallWindow> {
        Some(self.admission.window())
    }
}

/// One POST to the chat-completions endpoint, with the credential and the
/// endpoint every attempt of one completion shares.
struct ChatCall {
    http: reqwest::Client,
    url: String,
    api_key: String,
    diagnostics: Option<ProviderCallDiagnostics>,
    probe: Option<Probe>,
}

impl ChatCall {
    fn observe_chunk(&self, bytes: usize) {
        if let Some(diagnostics) = &self.diagnostics {
            diagnostics.observe_body_bytes(bytes);
        }
        if let Some(probe) = &self.probe {
            if bytes != 0 {
                (probe.observer)(OpenAIProbeEvent::Chunk(bytes));
            }
        }
    }

    fn record_error(&self, envelope: &str, request: &OpenAIRequestBody) {
        if let Some(probe) = &self.probe {
            (probe.observer)(OpenAIProbeEvent::Error);
        }
        let Some(diagnostics) = self
            .diagnostics
            .as_ref()
            .filter(|diagnostics| diagnostics.is_detailed())
        else {
            return;
        };
        let Ok(payload) = serde_json::from_str::<serde_json::Value>(envelope) else {
            return;
        };
        let error = &payload["error"];
        if !error.is_object() {
            return;
        }
        let safe = |value: &serde_json::Value| {
            value.as_str().map(|text| {
                let base_url = self
                    .url
                    .strip_suffix("/chat/completions")
                    .unwrap_or(&self.url);
                let mut safe = text
                    .replace(&self.api_key, "[redacted]")
                    .replace(base_url, "[redacted]");
                for message in &request.messages {
                    if !message.content.is_empty() && safe.contains(&message.content) {
                        safe = safe.replace(&message.content, "[redacted]");
                    }
                }
                safe
            })
        };
        let input_error = error["param"].as_str().is_some_and(|param| {
            matches!(
                param.split(['.', '[']).next(),
                Some("messages" | "input" | "prompt")
            )
        });
        diagnostics.provider_error(
            safe(&error["code"]),
            safe(&error["type"]),
            if input_error {
                None
            } else {
                safe(&error["message"])
            },
        );
    }
}

fn rejected_request(status: u16) -> LlmError {
    LlmError::ProviderError {
        status,
        message: "OpenAI rejected the completion request".into(),
    }
}

impl Negotiator for ChatCall {
    type Body = OpenAIRequestBody;

    fn provider(&self) -> &'static str {
        crate::router::PROVIDER_OPENAI
    }

    fn endpoint(&self) -> &str {
        &self.url
    }

    fn send<'a>(&'a self, body: &'a OpenAIRequestBody) -> SendFuture<'a> {
        Box::pin(async move {
            let request = self
                .http
                .post(&self.url)
                .bearer_auth(&self.api_key)
                .header("content-type", "application/json")
                .json(body)
                .build()?;
            if let Some(diagnostics) = self
                .diagnostics
                .as_ref()
                .filter(|diagnostics| diagnostics.is_detailed())
            {
                let request_bytes = request
                    .body()
                    .and_then(reqwest::Body::as_bytes)
                    .map_or(0, <[u8]>::len);
                let schema_bytes = body
                    .response_format
                    .as_ref()
                    .map_or(0, |format| match format {
                        OpenAIResponseFormat::JsonSchema { json_schema } => {
                            json_schema.schema.to_string().len()
                        }
                        OpenAIResponseFormat::JsonObject => 0,
                    });
                diagnostics.start_attempt(request_bytes, schema_bytes);
            }
            if let Some(probe) = &self.probe {
                (probe.observer)(OpenAIProbeEvent::Request);
            }
            let response = self.http.execute(request).await?;
            if response.status().as_u16() == 429 {
                brain_core::derivation_timing::provider_throttle();
            }
            if let Some(diagnostics) = &self.diagnostics {
                diagnostics.response_status(response.status().as_u16());
            }
            if let Some(probe) = &self.probe {
                (probe.observer)(OpenAIProbeEvent::Headers(response.status().as_u16()));
            }
            Ok(response)
        })
    }

    fn refusals(&self, body: &str) -> Features {
        refused_features(body)
    }

    fn bad_request_body_limit(&self) -> Option<usize> {
        Some(MAX_ERROR_BODY_BYTES)
    }

    fn observe_error_chunk(&self, bytes: usize) {
        self.observe_chunk(bytes);
    }

    fn bad_request(&self, body: &OpenAIRequestBody, message: String) -> LlmError {
        self.record_error(&message, body);
        rejected_request(400)
    }
}

/// Which request features this 400 says the model refuses.
///
/// Matched on the error's own `param` / `code` fields; the message is read
/// only for the parameter name an endpoint left out of `param` (see
/// [`refused_param`]). Narrow on purpose: a 400 that merely
/// mentions a field somewhere else is a different fault and keeps its own
/// error rather than silently losing part of the call.
fn refused_features(body: &str) -> Features {
    let Ok(payload) = serde_json::from_str::<serde_json::Value>(body) else {
        return Features::none();
    };
    let error = &payload["error"];
    let param = refused_param(error);
    let mut features = Features::none();
    // protocol-token: OpenAI API finish_reason or error param value
    if param == Some("temperature") && error["code"] == "unsupported_value" {
        features = features.with(Feature::ExplicitTemperature);
    }
    if param == Some("reasoning_effort")
        && matches!(
            error["code"].as_str(),
            Some("unsupported_parameter" | "unsupported_value")
        )
    {
        features = features.with(Feature::ReasoningEffort);
    }
    // A refusal arrives with no code; a schema the model was shown and found
    // malformed arrives under `invalid_json_schema`. The first says the model
    // cannot enforce schemas, the second says this schema is bad, and only the
    // first is a fact about the model worth remembering.
    if param == Some("response_format") && error["code"] != "invalid_json_schema" {
        features = features.with(Feature::SchemaEnforcement);
    }
    features
}

/// The parameter a `400` names: its `param` field, or, when an
/// OpenAI-compatible endpoint sends `param: null` with an
/// `unsupported_value` / `unsupported_parameter` code, the quoted name that
/// opens the message (`Unsupported value: 'temperature' does not …`). Any
/// other message names nothing.
fn refused_param(error: &serde_json::Value) -> Option<&str> {
    if let Some(param) = error["param"].as_str() {
        return Some(param);
    }
    if !matches!(
        error["code"].as_str(),
        Some("unsupported_value" | "unsupported_parameter")
    ) {
        return None;
    }
    let message = error["message"].as_str()?;
    let rest = message
        .strip_prefix("Unsupported value: '")
        .or_else(|| message.strip_prefix("Unsupported parameter: '"))?;
    let (name, _) = rest.split_once('\'')?;
    (!name.is_empty()).then_some(name)
}

// ---------------------------------------------------------------------------
// Wire-shape types — kept private.
// ---------------------------------------------------------------------------

#[derive(Serialize, Debug)]
struct OpenAIRequestBody {
    model: String,
    messages: Vec<OpenAIMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_key: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "is_zero_f32")]
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<OpenAiReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<NonZeroU32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<OpenAIResponseFormat>,
}

#[derive(Serialize, Debug)]
struct StreamOptions {
    include_usage: bool,
}

fn is_false(value: &bool) -> bool {
    !value
}

#[derive(Serialize, Debug)]
struct OpenAIMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAIResponseFormat {
    JsonSchema { json_schema: OpenAIJsonSchema },
    JsonObject,
}

#[derive(Serialize, Debug)]
struct OpenAIJsonSchema {
    name: &'static str,
    strict: bool,
    schema: serde_json::Value,
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

impl Negotiable for OpenAIRequestBody {
    fn model(&self) -> &str {
        &self.model
    }

    fn requested(&self) -> Features {
        let mut features = Features::none();
        if self.temperature != 0.0 {
            features = features.with(Feature::ExplicitTemperature);
        }
        if matches!(
            self.response_format,
            Some(OpenAIResponseFormat::JsonSchema { .. })
        ) {
            features = features.with(Feature::SchemaEnforcement);
        }
        if self.reasoning_effort.is_some() {
            features = features.with(Feature::ReasoningEffort);
        }
        features
    }

    fn relax(&mut self, features: Features) {
        if features.contains(Feature::ExplicitTemperature) {
            // Omitted when zero, so the model's own default applies.
            self.temperature = 0.0;
        }
        if features.contains(Feature::SchemaEnforcement) {
            // The reply is no longer constrained to the schema at all, so the
            // caller's own validation is what holds it to one.
            self.response_format = None;
        }
        if features.contains(Feature::ReasoningEffort) {
            self.reasoning_effort = None;
        }
    }
}

impl From<&LlmRequest> for OpenAIRequestBody {
    fn from(req: &LlmRequest) -> Self {
        // OpenAI puts the system prompt as the first message with
        // role="system". For o-series models the role becomes
        // "developer"; we stick with "system" — OpenAI accepts
        // both transparently. Anthropic-style prompt caching has no
        // direct equivalent on the Chat Completions API, so cached
        // and live blocks both fold into a single concatenated system
        // message here; the cache flag is ignored on this provider.
        let extra = if req.system_blocks.is_empty() { 0 } else { 1 };
        let mut messages: Vec<OpenAIMessage> = Vec::with_capacity(req.messages.len() + extra);
        if !req.system_blocks.is_empty() {
            let mut combined = String::new();
            for b in &req.system_blocks {
                if !combined.is_empty() {
                    combined.push_str("\n\n");
                }
                combined.push_str(&b.text);
            }
            messages.push(OpenAIMessage {
                role: "system",
                content: combined,
            });
        }
        for m in &req.messages {
            messages.push(OpenAIMessage {
                role: match m.role {
                    LlmRole::User | LlmRole::CachedUserContext => "user",
                    LlmRole::Assistant => "assistant",
                },
                content: m.content.clone(),
            });
        }

        let response_format =
            req.response_schema
                .as_ref()
                .map(|schema| OpenAIResponseFormat::JsonSchema {
                    json_schema: OpenAIJsonSchema {
                        name: STRUCTURED_OUTPUT_NAME,
                        strict: true,
                        schema: schema.clone(),
                    },
                });

        // The key names the prefix every compose call shares — system text and
        // response schema — so calls for different memories route to the same
        // provider cache. The memory and the task follow that prefix and are
        // never part of the key.
        let prompt_cache_key = req.has_cached_user_context().then(|| {
            let mut hash = blake3::Hasher::new();
            let mut add = |bytes: &[u8]| {
                hash.update(&(bytes.len() as u64).to_le_bytes());
                hash.update(bytes);
            };
            for block in &req.system_blocks {
                add(block.text.as_bytes());
            }
            if let Some(schema) = &req.response_schema {
                add(schema.to_string().as_bytes());
            }
            hash.finalize().to_hex().to_string()
        });
        let stream = req.has_cached_user_context();
        Self {
            prompt_cache_key,
            stream,
            stream_options: stream.then_some(StreamOptions {
                include_usage: true,
            }),
            model: req.model.clone(),
            messages,
            temperature: req.temperature,
            reasoning_effort: (req.model == "gpt-6-luna").then_some(OpenAiReasoningEffort::None),
            max_completion_tokens: NonZeroU32::new(req.max_tokens),
            response_format,
        }
    }
}

// Missing usage is allowed for probe replies. The observer receives the original envelope.
fn decode_probe_envelope(body: &[u8]) -> serde_json::Result<OpenAIResponseBody> {
    let mut payload: serde_json::Value = serde_json::from_slice(body)?;
    if let Some(object) = payload.as_object_mut() {
        let usage = object.entry("usage").or_insert(serde_json::Value::Null);
        if usage.is_null() {
            *usage = serde_json::json!({});
        }
        if let Some(usage) = usage.as_object_mut() {
            for field in ["prompt_tokens", "completion_tokens"] {
                usage.entry(field).or_insert(serde_json::Value::from(0));
            }
        }
    }
    serde_json::from_value(payload)
}

#[derive(Deserialize, Debug)]
struct OpenAIResponseBody {
    model: String,
    choices: Vec<OpenAIChoice>,
    usage: OpenAIUsage,
}

#[derive(Deserialize, Debug)]
struct OpenAIChoice {
    message: OpenAIChoiceMessage,
    /// `"stop"` on a clean finish, `"length"` when the output hit
    /// `max_tokens`. Absent on some proxies, so it defaults to `None`
    /// and an unknown reason is treated as NOT truncated — a false
    /// "truncated" would mask a real schema failure.
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize, Debug)]
struct OpenAIChoiceMessage {
    #[serde(default)]
    content: Option<String>,
}

#[derive(Deserialize, Debug)]
struct OpenAIUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
    #[serde(default)]
    prompt_tokens_details: OpenAIPromptTokensDetails,
    completion_tokens_details: Option<OpenAICompletionTokensDetails>,
}

#[derive(Deserialize, Debug)]
struct OpenAICompletionTokensDetails {
    #[serde(default)]
    reasoning_tokens: u64,
}

#[derive(Deserialize, Debug, Default)]
struct OpenAIPromptTokensDetails {
    #[serde(default)]
    cached_tokens: u64,
    #[serde(default)]
    cache_write_tokens: u64,
}

/// `relaxed` names what the model refused, so this reply was not produced
/// under those features.
fn decode_openai_response(
    payload: OpenAIResponseBody,
    request: &LlmRequest,
    relaxed: Features,
) -> Result<LlmResponse, LlmError> {
    let first_choice = payload.choices.first();
    let finish_reason = first_choice.and_then(|c| c.finish_reason.as_deref());
    // protocol-token: OpenAI API finish_reason or error param value
    let truncated = finish_reason == Some("length");
    let (mut content, content_was_null, choice_was_absent) = match first_choice {
        Some(choice) => match choice.message.content.clone() {
            Some(content) => (content, false, false),
            None => (String::new(), true, false),
        },
        None => (String::new(), false, true),
    };
    // A model that refused the schema response format answers as free text,
    // and a reply that is one fenced JSON document is the packaging that
    // format would have forbidden. Anything else is passed on byte for byte,
    // so whatever the model actually wrote reaches the caller's schema
    // validation.
    if relaxed.contains(Feature::SchemaEnforcement) && request.response_schema.is_some() {
        let unfenced = negotiation::unfence_json(&content).map(str::to_owned);
        if let Some(json_text) = unfenced {
            content = json_text;
        } else if serde_json::from_str::<serde_json::Value>(&content).is_err() {
            tracing::warn!(
                target: "brain_llm::openai",
                model = %request.model,
                "this model refuses a schema response format and answered outside the response schema",
            );
        }
    }
    let model = if payload.model.is_empty() {
        request.model.clone()
    } else {
        payload.model.clone()
    };
    let cached = payload
        .usage
        .prompt_tokens_details
        .cached_tokens
        .min(payload.usage.prompt_tokens);
    let uncached = payload.usage.prompt_tokens - cached;
    let written = payload
        .usage
        .prompt_tokens_details
        .cache_write_tokens
        .min(uncached);
    let live_in = uncached - written;
    let cost_micro_usd = match ModelPricing::for_model(&model) {
        Some(pricing) => {
            pricing.cost_micro_usd(live_in, payload.usage.completion_tokens, written, cached)
        }
        // Zero with a warning is deliberate: an invented rate silently corrupts every downstream total.
        None => {
            tracing::warn!(target: "brain_llm::pricing", model = %model, tokens_in = live_in, tokens_out = payload.usage.completion_tokens, "no published pricing for this model; token counts are recorded but its cost is reported as zero — add it to brain_llm::pricing::ModelPricing");
            0
        }
    };
    let resp = LlmResponse {
        content,
        tokens_in: live_in,
        tokens_out: payload.usage.completion_tokens,
        // The prompt total includes cache reads and writes. Each class is
        // billed separately from live input.
        cache_creation_input_tokens: written,
        cache_read_input_tokens: cached,
        cost_micro_usd,
        model_version: payload.model,
        truncated,
    };
    if request.has_cached_user_context() && finish_reason == Some("content_filter") {
        return Err(LlmError::Refused {
            category: None,
            billed: Box::new(resp),
        });
    }
    if resp.content.is_empty() {
        // The priced response travels with the error because the call cost real money and this
        // is the only record of that spend. The finish reasons stay distinct because their
        // remedies differ: a spent completion budget, provider-side filtering, a tool-call-only
        // reply and a response carrying no choices each call for a different operator action.
        if truncated {
            return Err(LlmError::BudgetExhausted {
                output_tokens: resp.tokens_out,
                thinking_tokens: payload
                    .usage
                    .completion_tokens_details
                    .map_or(0, |details| details.reasoning_tokens),
                billed: Box::new(resp),
            });
        }
        let reason = if choice_was_absent {
            "openai response carried no choices".into()
        } else if content_was_null {
            match finish_reason {
                Some("content_filter") => {
                    "openai stopped on its content filter and returned no text".into()
                }
                Some("tool_calls" | "function_call") => {
                    "openai reply carried only tool calls and no text content".into()
                }
                Some(reason) => format!(
                    "openai response choices[0].message.content was null (finish_reason={reason})"
                ),
                None => {
                    "openai response choices[0].message.content was null (finish_reason absent)"
                        .into()
                }
            }
        } else {
            "openai response content was empty".into()
        };
        return Err(LlmError::EmptyContent {
            reason,
            billed: resp,
        });
    }
    Ok(resp)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// Admission for a client a test builds outside the pool: one call at a
/// time.
#[cfg(test)]
fn test_admission() -> CallAdmission {
    CallAdmission::standalone(
        Arc::new(TenantGate::new(1, 1 << 20)),
        crate::router::PROVIDER_OPENAI,
        "gpt-4.1-mini",
    )
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;
    use std::time::Duration;

    use http_body_util::{BodyExt, Full};
    use hyper::body::{Bytes, Incoming};
    use hyper::service::service_fn;
    use hyper::{Request, Response};
    use hyper_util::rt::TokioIo;
    use parking_lot::Mutex;
    use serde_json::{json, Value};
    use tracing::Instrument;

    use super::*;
    use crate::types::{LlmMessage, LlmRole};

    /// Decode a reply to a request the model accepted whole, which is every
    /// case where nothing was negotiated away.
    fn decode_openai_response_at_defaults(
        payload: OpenAIResponseBody,
        request: &LlmRequest,
    ) -> Result<LlmResponse, LlmError> {
        decode_openai_response(payload, request, Features::none())
    }

    #[test]
    fn an_implicit_budget_leaves_openai_to_apply_the_model_limit() {
        let req = LlmRequest::new("gpt-4o-mini", "hello");
        let body = OpenAIRequestBody::from(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"model\":\"gpt-4o-mini\""));
        assert!(!json.contains("\"max_completion_tokens\""));
        assert!(json.contains("\"role\":\"user\""));
        assert!(!json.contains("\"temperature\"")); // 0.0 skipped
        assert!(!json.contains("\"reasoning_effort\""));
        assert!(!json.contains("\"response_format\"")); // None skipped
    }

    #[test]
    fn request_body_prepends_system_message() {
        let req = LlmRequest::new("gpt-4o-mini", "user-body").with_system("sys-instr");
        let body = OpenAIRequestBody::from(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"role\":\"system\",\"content\":\"sys-instr\""));
        // System message comes before the user message.
        let sys_idx = json.find("\"role\":\"system\"").unwrap();
        let user_idx = json.find("\"role\":\"user\"").unwrap();
        assert!(sys_idx < user_idx);
    }

    #[test]
    fn request_body_concatenates_multiple_system_blocks() {
        use crate::types::SystemBlock;
        let mut req = LlmRequest::new("gpt-4o-mini", "u");
        req.system_blocks = vec![
            SystemBlock::cached("role-text"),
            SystemBlock::cached("schema-text"),
        ];
        let body = OpenAIRequestBody::from(&req);
        let json = serde_json::to_string(&body).unwrap();
        // OpenAI has no prompt cache directive in the same shape — both
        // cached blocks fold into one system message, blank-line joined.
        assert!(json.contains("\"role\":\"system\""));
        assert!(json.contains("role-text"));
        assert!(json.contains("schema-text"));
        // Exactly one system message — the cache flag is ignored here.
        assert_eq!(json.matches("\"role\":\"system\"").count(), 1);
    }

    #[test]
    fn request_body_includes_temperature_when_nonzero() {
        let mut req = LlmRequest::new("m", "x");
        req.temperature = 0.7;
        let body = OpenAIRequestBody::from(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"temperature\":0.7"));
    }

    #[test]
    fn request_body_includes_response_format_when_schema_set() {
        let mut req = LlmRequest::new("gpt-4o-mini", "x");
        req.response_schema = Some(serde_json::json!({
            "type": "object",
            "properties": { "name": { "type": "string" } },
            "required": ["name"]
        }));
        let body = OpenAIRequestBody::from(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"response_format\""));
        assert!(json.contains("\"type\":\"json_schema\""));
        assert!(json.contains("\"strict\":true"));
        assert!(json.contains("\"name\":\"brain_extractor_output\""));
    }

    #[test]
    fn gpt_6_requests_keep_the_model_schema_and_completion_budget() {
        let schema = serde_json::json!({"type": "object", "additionalProperties": false});
        for (model, effort) in [("gpt-6-luna", Some("none")), ("gpt-6.2-sol", None)] {
            let mut req = LlmRequest::new(model, "x");
            req.max_tokens = 128;
            req.response_schema = Some(schema.clone());
            let json = serde_json::to_value(OpenAIRequestBody::from(&req)).unwrap();
            assert_eq!(json["model"], model);
            assert_eq!(json["max_completion_tokens"], 128);
            assert_eq!(
                json.get("reasoning_effort"),
                effort.map(serde_json::Value::from).as_ref()
            );
            assert_eq!(json["response_format"]["type"], "json_schema");
            assert_eq!(json["response_format"]["json_schema"]["strict"], true);
            assert_eq!(json["response_format"]["json_schema"]["schema"], schema);
        }
    }

    async fn reasoning_refusal_endpoint(
        case: &str,
        refusal: String,
    ) -> (String, Arc<Mutex<Vec<Value>>>, tokio::task::JoinHandle<()>) {
        const ANSWER: &str = r#"{"model":"gpt-6-luna","choices":[{"message":{"content":"{\"entities\":[]}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let server_seen = Arc::clone(&seen);
        let refusal = Bytes::from(refusal);
        let server = tokio::spawn(
            async move {
                loop {
                    let (stream, _) = listener.accept().await.unwrap();
                    let seen = Arc::clone(&server_seen);
                    let refusal = refusal.clone();
                    let service = service_fn(move |request: Request<Incoming>| {
                        let seen = Arc::clone(&seen);
                        let refusal = refusal.clone();
                        async move {
                            let bytes = request.into_body().collect().await.unwrap().to_bytes();
                            let body: Value = serde_json::from_slice(&bytes).unwrap();
                            let mut seen = seen.lock();
                            seen.push(body);
                            let (status, body) = if seen.len() == 1 {
                                (400, refusal)
                            } else {
                                (200, Bytes::from_static(ANSWER.as_bytes()))
                            };
                            Ok::<_, Infallible>(
                                Response::builder()
                                    .status(status)
                                    .header("content-type", "application/json")
                                    .body(Full::new(body))
                                    .unwrap(),
                            )
                        }
                    });
                    hyper::server::conn::http1::Builder::new()
                        .keep_alive(false)
                        .serve_connection(TokioIo::new(stream), service)
                        .await
                        .unwrap();
                }
            }
            .in_current_span(),
        );
        (format!("http://{addr}/{case}"), seen, server)
    }

    fn reasoning_error(code: &str) -> String {
        json!({"error": {
            "message": "Rejected reasoning effort",
            "param": "reasoning_effort",
            "code": code,
        }})
        .to_string()
    }

    #[tokio::test]
    async fn explicit_reasoning_refusals_relax_only_effort_and_are_memoized() {
        for (code, schema) in [
            ("unsupported_parameter", None),
            (
                "unsupported_value",
                Some(json!({
                    "type": "object",
                    "properties": {"entities": {"type": "array", "items": {"type": "string"}}},
                    "required": ["entities"],
                    "additionalProperties": false,
                })),
            ),
        ] {
            let (base, seen, server) =
                reasoning_refusal_endpoint(code, reasoning_error(code)).await;
            let model = "gpt-6-luna";
            crate::egress::enable_test_development();
            let client = OpenAIClient::with_endpoint(
                Arc::new(TenantGate::new(1, 1 << 20)),
                model,
                "sk-test",
                base,
            );
            let mut request = LlmRequest::new(model, "extract this");
            request.response_schema = schema;
            request.temperature = 0.3;
            request.max_tokens = 128;
            request.timeout = Duration::from_secs(5);

            let expected = serde_json::from_slice::<Value>(
                &serde_json::to_vec(&OpenAIRequestBody::from(&request)).unwrap(),
            )
            .unwrap();
            assert_eq!(expected["reasoning_effort"], "none");
            let mut relaxed = expected.clone();
            relaxed.as_object_mut().unwrap().remove("reasoning_effort");

            let reply = client.complete(request.clone()).await.unwrap();
            assert_eq!(reply.content, r#"{"entities":[]}"#);
            assert_eq!(&*seen.lock(), &[expected, relaxed.clone()]);

            let reply = client.complete(request).await.unwrap();
            assert_eq!(reply.content, r#"{"entities":[]}"#);
            let seen = seen.lock();
            assert_eq!(seen.len(), 3);
            assert_eq!(seen[2], relaxed);
            server.abort();
        }
    }

    #[tokio::test]
    async fn a_refused_general_effort_does_not_suppress_configured_extraction_effort() {
        use crate::providers::pool::CompletionPurpose;
        use crate::{ClientPool, CredentialScope, Provider};

        let (base, seen, server) =
            reasoning_refusal_endpoint("effort-scope", reasoning_error("unsupported_value")).await;
        let model = "gpt-6-luna";
        let pool = ClientPool::new(1, 1, 1, 1 << 20, Duration::from_secs(60));
        let client = |purpose| {
            pool.completion_client_for(
                Provider::OpenAi,
                &base,
                model,
                "fake-key",
                CredentialScope::HOUSE,
                purpose,
            )
            .unwrap()
        };
        let request = LlmRequest::new(model, "extract this");
        client(CompletionPurpose::General)
            .complete(request.clone())
            .await
            .unwrap();
        client(CompletionPurpose::Extraction)
            .complete(request)
            .await
            .unwrap();

        let seen = seen.lock();
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[0]["reasoning_effort"], "none");
        assert!(seen[1].get("reasoning_effort").is_none());
        assert_eq!(seen[2]["reasoning_effort"], "low");
        server.abort();
    }

    /// An OpenAI-compatible proxy that refuses an explicit temperature with
    /// `param: null` still has the temperature negotiated away, so the call
    /// succeeds at the model's default.
    #[tokio::test]
    async fn a_param_less_temperature_refusal_is_negotiated_away() {
        let refusal = json!({"error": {
            "message": "Unsupported value: 'temperature' does not support 0.3 with this model. Only the default (1) value is supported.",
            "type": "invalid_request_error",
            "param": null,
            "code": "unsupported_value",
        }})
        .to_string();
        let (base, seen, server) =
            reasoning_refusal_endpoint("param-less-temperature", refusal).await;
        crate::egress::enable_test_development();
        let client = OpenAIClient::with_endpoint(
            Arc::new(TenantGate::new(1, 1 << 20)),
            "gpt-4.1-mini",
            "sk-test",
            base,
        );
        let mut request = LlmRequest::new("gpt-4.1-mini", "summarise this");
        request.temperature = 0.3;
        request.timeout = Duration::from_secs(5);

        client.complete(request).await.unwrap();

        let seen = seen.lock();
        assert_eq!(seen.len(), 2);
        assert!(seen[0].get("temperature").is_some(), "{}", seen[0]);
        assert!(seen[1].get("temperature").is_none(), "{}", seen[1]);
        server.abort();
    }

    #[tokio::test]
    async fn malformed_or_unrequested_reasoning_effort_is_terminal() {
        for (model, code, expected_effort) in [
            ("gpt-6-luna", "invalid_type", Some(json!("none"))),
            ("gpt-6.2-sol", "unsupported_value", None),
        ] {
            let refusal = reasoning_error(code);
            let case = format!("terminal-{model}-{code}");
            let (base, seen, server) = reasoning_refusal_endpoint(&case, refusal.clone()).await;
            crate::egress::enable_test_development();
            let client = OpenAIClient::with_endpoint(
                Arc::new(TenantGate::new(1, 1 << 20)),
                model,
                "sk-test",
                base,
            );
            let mut request = LlmRequest::new(model, "extract this");
            request.timeout = Duration::from_secs(5);

            let error = client.complete(request).await.unwrap_err();
            assert!(
                matches!(&error, LlmError::ProviderError { status: 400, .. }),
                "{error:?}",
            );
            let seen = seen.lock();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0]["model"], model);
            assert_eq!(seen[0].get("reasoning_effort"), expected_effort.as_ref());
            server.abort();
        }
    }

    #[test]
    fn request_body_translates_message_roles() {
        let req = LlmRequest {
            model: "m".into(),
            system_blocks: Vec::new(),
            messages: vec![
                LlmMessage {
                    role: LlmRole::User,
                    content: "u1".into(),
                },
                LlmMessage {
                    role: LlmRole::Assistant,
                    content: "a1".into(),
                },
                LlmMessage {
                    role: LlmRole::User,
                    content: "u2".into(),
                },
            ],
            response_schema: None,
            temperature: 0.0,
            max_tokens: 256,
            timeout: std::time::Duration::from_secs(5),
        };
        let body = OpenAIRequestBody::from(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert_eq!(json.matches("\"role\":\"user\"").count(), 2);
        assert_eq!(json.matches("\"role\":\"assistant\"").count(), 1);
    }

    #[test]
    fn decode_response_extracts_first_choice_content_and_cost() {
        let payload = OpenAIResponseBody {
            model: "gpt-4o-mini-2024-07-18".into(),
            choices: vec![OpenAIChoice {
                finish_reason: None,
                message: OpenAIChoiceMessage {
                    content: Some("the answer".into()),
                },
            }],
            usage: OpenAIUsage {
                prompt_tokens: 100,
                completion_tokens: 50,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        };
        let resp =
            decode_openai_response_at_defaults(payload, &LlmRequest::new("gpt-4o-mini", "x"))
                .unwrap();
        assert_eq!(resp.content, "the answer");
        assert_eq!(resp.tokens_in, 100);
        assert_eq!(resp.tokens_out, 50);
        // (100 * 150 + 50 * 600) nano / 1000 = 45 micro-USD.
        assert_eq!(resp.cost_micro_usd, 45);
        assert_eq!(resp.model_version, "gpt-4o-mini-2024-07-18");
    }

    /// A successful response with no choices is billed and retains its priced usage.
    #[test]
    fn decode_response_errors_when_choices_empty() {
        let payload = OpenAIResponseBody {
            model: "gpt-4.1-mini".into(),
            choices: vec![],
            usage: OpenAIUsage {
                prompt_tokens: 1000,
                completion_tokens: 0,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        };
        let err =
            decode_openai_response_at_defaults(payload, &LlmRequest::new("gpt-4.1-mini", "x"))
                .unwrap_err();
        match err {
            LlmError::EmptyContent { billed, reason } => {
                assert!(reason.contains("no choices"));
                assert!(billed.cost_micro_usd > 0);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// A null message content is billed and preserves its provider provenance.
    #[test]
    fn decode_response_errors_when_content_missing() {
        let payload = OpenAIResponseBody {
            model: "gpt-4.1-mini".into(),
            choices: vec![OpenAIChoice {
                finish_reason: None,
                message: OpenAIChoiceMessage { content: None },
            }],
            usage: OpenAIUsage {
                prompt_tokens: 1000,
                completion_tokens: 0,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        };
        let err =
            decode_openai_response_at_defaults(payload, &LlmRequest::new("gpt-4.1-mini", "x"))
                .unwrap_err();
        match err {
            LlmError::EmptyContent { billed, reason } => {
                assert!(reason.contains("was null"));
                assert!(billed.cost_micro_usd > 0);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    fn null_content_error(finish_reason: Option<&str>) -> LlmError {
        decode_openai_response_at_defaults(
            OpenAIResponseBody {
                model: "gpt-4.1-mini".into(),
                choices: vec![OpenAIChoice {
                    finish_reason: finish_reason.map(str::to_string),
                    message: OpenAIChoiceMessage { content: None },
                }],
                usage: OpenAIUsage {
                    prompt_tokens: 1000,
                    completion_tokens: 0,
                    prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                    completion_tokens_details: None,
                },
            },
            &LlmRequest::new("gpt-4.1-mini", "x"),
        )
        .unwrap_err()
    }

    /// Tool-only replies retain billed usage and identify the operator remedy.
    #[test]
    fn null_content_tool_calls_is_billed_empty_content() {
        match null_content_error(Some("tool_calls")) {
            LlmError::EmptyContent { billed, reason } => {
                assert!(reason.contains("tool calls"));
                assert!(billed.cost_micro_usd > 0);
                assert_eq!(
                    LlmError::EmptyContent { reason, billed }.failure_class(),
                    crate::FailureClass::Permanent
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// Content-filtered null replies retain billed usage and identify the provider filter.
    #[test]
    fn null_content_filter_is_billed_empty_content() {
        match null_content_error(Some("content_filter")) {
            LlmError::EmptyContent { billed, reason } => {
                assert!(reason.contains("content filter"));
                assert!(billed.cost_micro_usd > 0);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// Truncated null replies retain the actionable reasoning-budget diagnostic.
    #[test]
    fn null_content_length_is_budget_exhausted() {
        match null_content_error(Some("length")) {
            LlmError::BudgetExhausted { billed, .. } => assert!(billed.truncated),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// A null reply without a finish reason identifies null content and its billed usage.
    #[test]
    fn null_content_without_finish_reason_is_distinct() {
        match null_content_error(None) {
            LlmError::EmptyContent { billed, reason } => {
                assert!(reason.contains("was null"));
                assert!(reason.contains("finish_reason absent"));
                assert!(billed.cost_micro_usd > 0);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// An empty choice list retains billed usage as an empty completion.
    #[test]
    fn empty_choices_with_usage_are_billed_empty_content() {
        let payload = OpenAIResponseBody {
            model: "gpt-4.1-mini".into(),
            choices: vec![],
            usage: OpenAIUsage {
                prompt_tokens: 1000,
                completion_tokens: 0,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        };
        match decode_openai_response_at_defaults(payload, &LlmRequest::new("gpt-4.1-mini", "x"))
            .unwrap_err()
        {
            LlmError::EmptyContent { billed, .. } => assert!(billed.cost_micro_usd > 0),
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn decode_response_errors_when_content_empty_string() {
        let payload = OpenAIResponseBody {
            model: "m".into(),
            choices: vec![OpenAIChoice {
                finish_reason: None,
                message: OpenAIChoiceMessage {
                    content: Some(String::new()),
                },
            }],
            usage: OpenAIUsage {
                prompt_tokens: 0,
                completion_tokens: 0,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        };
        let err =
            decode_openai_response_at_defaults(payload, &LlmRequest::new("m", "x")).unwrap_err();
        assert!(matches!(
            err,
            LlmError::EmptyContent { ref reason, .. } if reason.contains("empty")
        ));
    }

    /// A billed empty completion retains its usage and cost for accounting.
    #[test]
    fn empty_completion_carries_billed_cost() {
        let payload = OpenAIResponseBody {
            model: "gpt-4.1-mini".into(),
            choices: vec![OpenAIChoice {
                finish_reason: None,
                message: OpenAIChoiceMessage {
                    content: Some(String::new()),
                },
            }],
            usage: OpenAIUsage {
                prompt_tokens: 1000,
                completion_tokens: 0,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        };
        let err =
            decode_openai_response_at_defaults(payload, &LlmRequest::new("gpt-4.1-mini", "x"))
                .unwrap_err();
        match err {
            LlmError::EmptyContent { billed, .. } => {
                assert_eq!(billed.tokens_in, 1000);
                // The provider billed the call, so the error carries that cost.
                assert_eq!(billed.cost_micro_usd, 400); // 1000 * 400 nano / 1000 = 400 micro-USD.
                assert!(billed.cost_micro_usd > 0);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// Cached OpenAI prompt tokens are excluded from live input and billed at the cache rate.
    #[test]
    fn cached_prompt_tokens_are_recorded_and_priced() {
        let payload = OpenAIResponseBody {
            model: "gpt-4.1-mini".into(),
            choices: vec![OpenAIChoice {
                finish_reason: Some("stop".into()),
                message: OpenAIChoiceMessage {
                    content: Some("ok".into()),
                },
            }],
            usage: OpenAIUsage {
                prompt_tokens: 1000,
                completion_tokens: 0,
                prompt_tokens_details: OpenAIPromptTokensDetails {
                    cached_tokens: 800,
                    ..Default::default()
                },
                completion_tokens_details: None,
            },
        };
        let resp =
            decode_openai_response_at_defaults(payload, &LlmRequest::new("gpt-4.1-mini", "x"))
                .unwrap();
        assert_eq!(resp.tokens_in, 200);
        assert_eq!(resp.cache_read_input_tokens, 800);
        assert_eq!(resp.cost_micro_usd, 160); // (200*400 + 800*100) nano / 1000 = 160 micro-USD.
    }

    #[test]
    fn luna_prices_openai_cache_writes_separately_from_live_input() {
        let payload = serde_json::from_value(serde_json::json!({
            "model": "gpt-6-luna",
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 2000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 500, "cache_write_tokens": 1000}
            }
        }))
        .unwrap();
        let response =
            decode_openai_response_at_defaults(payload, &LlmRequest::new("gpt-6-luna", "x"))
                .unwrap();
        assert_eq!(response.tokens_in, 500);
        assert_eq!(response.cache_read_input_tokens, 500);
        assert_eq!(response.cache_creation_input_tokens, 1000);
        assert_eq!(response.cost_micro_usd, 230);
    }

    // ── truncation detection ────────────────────────────────────────────

    fn body_with_finish(reason: Option<&str>) -> OpenAIResponseBody {
        OpenAIResponseBody {
            model: "gpt-4o-mini".into(),
            choices: vec![OpenAIChoice {
                message: OpenAIChoiceMessage {
                    content: Some("{\"a\":1}".into()),
                },
                finish_reason: reason.map(str::to_string),
            }],
            usage: OpenAIUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        }
    }

    #[test]
    fn finish_reason_length_marks_the_response_truncated() {
        // The signal that tells a budget problem from a schema problem.
        // Without it, output cut mid-JSON is indistinguishable from a
        // model that cannot follow the schema, and the caller burns a
        // second identical call to learn nothing.
        let r = decode_openai_response_at_defaults(
            body_with_finish(Some("length")),
            &LlmRequest::new("gpt-4o-mini", "x"),
        )
        .unwrap();
        assert!(r.truncated);
    }

    #[test]
    fn an_empty_truncated_reply_reports_the_exhausted_budget_and_reasoning_usage() {
        let mut body = body_with_finish(Some("length"));
        body.choices[0].message.content = Some(String::new());
        body.usage.completion_tokens = 4096;
        body.usage.completion_tokens_details = Some(OpenAICompletionTokensDetails {
            reasoning_tokens: 4096,
        });
        let error = decode_openai_response_at_defaults(body, &LlmRequest::new("gpt-4o-mini", "x"))
            .expect_err("empty output at the budget is an error");
        let LlmError::BudgetExhausted {
            output_tokens,
            thinking_tokens,
            billed,
        } = error
        else {
            panic!("expected budget exhaustion, got {error}");
        };
        assert_eq!((output_tokens, thinking_tokens), (4096, 4096));
        assert!(billed.cost_micro_usd > 0);
        assert!(billed.truncated);
    }

    /// An empty reply that was NOT truncated is a different fault and must
    /// not be mislabelled as a budget problem.
    #[test]
    fn an_empty_reply_that_finished_cleanly_is_not_blamed_on_the_budget() {
        let mut body = body_with_finish(Some("stop"));
        body.choices[0].message.content = Some(String::new());

        let msg = decode_openai_response_at_defaults(body, &LlmRequest::new("gpt-4o-mini", "x"))
            .expect_err("empty content is an error")
            .to_string();
        assert!(msg.contains("content was empty"), "{msg}");
        assert!(!msg.contains("max_tokens"), "{msg}");
    }

    #[test]
    fn a_clean_stop_is_not_truncated() {
        let r = decode_openai_response_at_defaults(
            body_with_finish(Some("stop")),
            &LlmRequest::new("gpt-4o-mini", "x"),
        )
        .unwrap();
        assert!(!r.truncated);
    }

    #[test]
    fn an_absent_or_unknown_finish_reason_is_not_truncated() {
        // Fail toward "not truncated": a false positive would swallow a
        // real schema failure behind a misleading budget message, and some
        // proxies omit the field entirely.
        for reason in [None, Some("content_filter"), Some("tool_calls")] {
            let r = decode_openai_response_at_defaults(
                body_with_finish(reason),
                &LlmRequest::new("gpt-4o-mini", "x"),
            )
            .unwrap();
            assert!(!r.truncated, "{reason:?} must not read as truncated");
        }
    }

    /// Drive a future to completion with no reactor of any kind.
    ///
    /// As far as Tokio is concerned this is the shape of a glommio shard
    /// executor: a thread polling futures with nothing registered to service
    /// I/O. Hand-rolled rather than pulled from a crate so the test cannot
    /// accidentally acquire the very runtime it is meant to do without.
    fn block_on_without_reactor<F: std::future::Future>(fut: F) -> F::Output {
        use std::sync::Arc;
        use std::task::{Context, Poll, Wake, Waker};

        struct Unparker(std::thread::Thread);
        impl Wake for Unparker {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }

        let waker = Waker::from(Arc::new(Unparker(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut fut = Box::pin(fut);
        loop {
            match fut.as_mut().poll(&mut cx) {
                Poll::Ready(v) => return v,
                Poll::Pending => std::thread::park(),
            }
        }
    }

    #[test]
    fn completing_without_a_tokio_reactor_does_not_panic() {
        // Every other provider test is `#[tokio::test]`, which hands the
        // client a reactor that production does NOT have:
        // `complete` is awaited from the extractor tier and the HyPE generator
        // on a glommio shard executor.
        //
        // The suite stayed green through that gap because no write could reach
        // this call: resolution returned `Missing` for every namespace, so the
        // write degraded before a client was built. The first namespace with a
        // registered credential aborted the shard (SIGABRT) on its first write.
        //
        // Port 1 refuses immediately, so this exercises the connect path — the
        // one that panicked — without needing a server.
        crate::egress::enable_test_development();
        let client = OpenAIClient::with_endpoint(
            Arc::new(TenantGate::new(1, 1 << 20)),
            "gpt-4o-mini",
            "sk-test",
            "http://127.0.0.1:1",
        );
        let out = block_on_without_reactor(client.complete(LlmRequest::new("gpt-4o-mini", "hi")));
        assert!(
            out.is_err(),
            "an unreachable provider is an error, not a panic"
        );
    }

    /// A call waits for a slot in its key's window before it is sent, so a
    /// key at its window reaches no endpoint, and a call that cannot be
    /// admitted before its deadline is refused as overloaded, not cut off.
    #[tokio::test]
    async fn a_call_at_a_full_window_is_refused_as_overloaded_at_its_deadline() {
        crate::egress::enable_test_development();
        let client = OpenAIClient::with_endpoint(
            Arc::new(TenantGate::new(1, 1 << 20)),
            "gpt-4o-mini",
            "sk-test",
            "http://127.0.0.1:1",
        );
        let _held = client
            .admission
            .limiter()
            .acquire(crate::CredentialScope::HOUSE, 1, None)
            .await
            .expect("the window's only slot");
        let mut request = LlmRequest::new("gpt-4o-mini", "hi");
        request.timeout = Duration::from_millis(200);
        let error = client.complete(request).await.unwrap_err();
        assert!(
            matches!(error, LlmError::Overloaded { retry_after_ms } if retry_after_ms > 0),
            "{error:?}"
        );
    }

    /// The shape the provider actually sent when a model refused an explicit
    /// temperature, trimmed to the fields matched on.
    const TEMPERATURE_REFUSAL: &str = r#"{
      "error": {
        "message": "Unsupported value: 'temperature' does not support 0.3 with this model. Only the default (1) value is supported.",
        "type": "invalid_request_error",
        "param": "temperature",
        "code": "unsupported_value"
      }
    }"#;

    /// The refusals an OpenAI-compatible proxy sent with `param: null`,
    /// naming the parameter only in the message.
    #[test]
    fn a_refusal_naming_its_parameter_only_in_the_message_is_recognised() {
        let temperature = r#"{"error":{"message":"Unsupported value: 'temperature' does not support 0.3 with this model. Only the default (1) value is supported.","type":"invalid_request_error","param":null,"code":"unsupported_value"}}"#;
        let effort = r#"{"error":{"message":"Unsupported value: 'reasoning_effort' does not support 'none' with this model. Supported values are: 'low', 'medium', 'high', and 'xhigh'.","type":"invalid_request_error","param":null,"code":"unsupported_value"}}"#;
        assert_eq!(
            refused_features(temperature),
            Features::of(Feature::ExplicitTemperature)
        );
        assert_eq!(
            refused_features(effort),
            Features::of(Feature::ReasoningEffort)
        );
    }

    /// A message is read for the parameter name only under a refusal code
    /// and only at its opening.
    #[test]
    fn a_param_less_message_names_nothing_without_a_refusal_code() {
        for body in [
            r#"{"error":{"message":"Unsupported value: 'temperature' does not support 0.3","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#,
            r#"{"error":{"message":"Bad request. Unsupported value: 'temperature'","type":"invalid_request_error","param":null,"code":"unsupported_value"}}"#,
            r#"{"error":{"message":"Unsupported value: '' is empty","type":"invalid_request_error","param":null,"code":"unsupported_value"}}"#,
        ] {
            assert!(refused_features(body).is_empty(), "{body}");
        }
    }

    #[test]
    fn a_temperature_refusal_is_recognised() {
        let refused = refused_features(TEMPERATURE_REFUSAL);
        assert!(refused.contains(Feature::ExplicitTemperature));
        assert!(!refused.contains(Feature::SchemaEnforcement));
    }

    /// Structured outputs are not universal: a model that does not serve them
    /// refuses the parameter by name. Without the degradation every schema'd
    /// write to such a model fails outright.
    #[test]
    fn a_response_format_refusal_is_recognised() {
        let refused = refused_features(
            r#"{"error":{"message":"Invalid parameter: 'response_format' of type 'json_schema' is not supported with this model.","type":"invalid_request_error","param":"response_format","code":null}}"#,
        );
        assert!(refused.contains(Feature::SchemaEnforcement));
        assert!(!refused.contains(Feature::ExplicitTemperature));
    }

    /// The retry must not swallow unrelated 400s. A model that does not exist,
    /// or a malformed request, has to keep its own error — otherwise the
    /// second attempt fails the same way and the caller sees a confusing
    /// duplicate instead of the real cause.
    #[test]
    fn other_four_hundreds_are_not_temperature_refusals() {
        for body in [
            r#"{"error":{"message":"The model `nope` does not exist","type":"invalid_request_error","param":null,"code":"model_not_found"}}"#,
            // Mentions temperature in prose, but is not a refusal OF it.
            r#"{"error":{"message":"temperature must be a number","type":"invalid_request_error","param":"max_tokens","code":"unsupported_value"}}"#,
            // Right param, different code.
            r#"{"error":{"message":"x","type":"invalid_request_error","param":"temperature","code":"invalid_type"}}"#,
            // The right param, but this schema is malformed: a fact about the
            // schema, not about the model.
            r#"{"error":{"message":"Invalid schema for response_format 'x': bad","type":"invalid_request_error","param":"response_format","code":"invalid_json_schema"}}"#,
            // Names the schema in prose, but refuses a different parameter.
            r#"{"error":{"message":"response_format requires a json schema","type":"invalid_request_error","param":"messages","code":null}}"#,
            "not json at all",
            "",
        ] {
            assert!(
                refused_features(body).is_empty(),
                "must not treat this as a refusal: {body}"
            );
        }
    }

    /// A schemaless request at the default temperature asks for nothing a
    /// model can refuse, so a 400 on one is never negotiated away.
    #[test]
    fn a_schemaless_default_request_asks_for_nothing_negotiable() {
        let body = OpenAIRequestBody::from(&LlmRequest::new("gpt-4.1-mini", "hello"));
        assert!(body.requested().is_empty());
    }

    /// Dropping the schema response format leaves the model free to answer in
    /// prose; nothing else about the request changes.
    #[test]
    fn relaxing_schema_enforcement_drops_the_response_format() {
        let mut request = LlmRequest::new("gpt-4.1-mini", "x");
        request.response_schema = Some(serde_json::json!({"type": "object"}));
        request.temperature = 0.7;
        let mut body = OpenAIRequestBody::from(&request);
        assert!(body.requested().contains(Feature::SchemaEnforcement));

        body.relax(Features::of(Feature::SchemaEnforcement));

        assert!(!body.requested().contains(Feature::SchemaEnforcement));
        let wire = serde_json::to_string(&body).unwrap();
        assert!(!wire.contains("response_format"), "got {wire}");
        assert!(
            wire.contains("\"temperature\":0.7"),
            "only the refused feature may be given up: {wire}",
        );
    }

    /// Dropping an explicit temperature omits the field, which is what makes
    /// the model's own default apply.
    #[test]
    fn relaxing_the_temperature_omits_the_field() {
        let mut request = LlmRequest::new("gpt-4.1-mini", "x");
        request.temperature = 0.3;
        let mut body = OpenAIRequestBody::from(&request);
        assert!(body.requested().contains(Feature::ExplicitTemperature));

        body.relax(Features::of(Feature::ExplicitTemperature));

        assert!(!body.requested().contains(Feature::ExplicitTemperature));
        let wire = serde_json::to_value(&body).unwrap();
        assert!(wire.get("temperature").is_none(), "got {wire}");
    }

    fn schema_request() -> LlmRequest {
        let mut request = LlmRequest::new("gpt-4.1-mini", "x");
        request.response_schema = Some(serde_json::json!({"type": "object"}));
        request
    }

    fn text_reply(text: &str) -> OpenAIResponseBody {
        OpenAIResponseBody {
            model: "gpt-4.1-mini".into(),
            choices: vec![OpenAIChoice {
                finish_reason: Some("stop".into()),
                message: OpenAIChoiceMessage {
                    content: Some(text.into()),
                },
            }],
            usage: OpenAIUsage {
                prompt_tokens: 10,
                completion_tokens: 10,
                prompt_tokens_details: OpenAIPromptTokensDetails::default(),
                completion_tokens_details: None,
            },
        }
    }

    /// A model answering a schema it was not held to commonly fences the
    /// document, and the fence comes off.
    #[test]
    fn a_degraded_reply_that_is_fenced_json_is_unwrapped() {
        let resp = decode_openai_response(
            text_reply("```json\n{\"entities\":[\"Caroline\"]}\n```"),
            &schema_request(),
            Features::of(Feature::SchemaEnforcement),
        )
        .expect("decodes");
        let parsed: serde_json::Value =
            serde_json::from_str(&resp.content).expect("content must be valid JSON");
        assert_eq!(parsed["entities"][0], "Caroline");
    }

    /// Prose on the degraded path reaches the caller exactly as the model
    /// wrote it, so its schema validation reports the real bytes rather than
    /// an empty extraction.
    #[test]
    fn a_degraded_reply_that_is_prose_is_passed_through_unchanged() {
        let resp = decode_openai_response(
            text_reply("I'm sorry, I can't help with that."),
            &schema_request(),
            Features::of(Feature::SchemaEnforcement),
        )
        .expect("decodes");
        assert_eq!(resp.content, "I'm sorry, I can't help with that.");
    }

    /// A fence in a reply the provider DID hold to the schema is content, not
    /// packaging: nothing was given up, so nothing is rewritten.
    #[test]
    fn an_undegraded_reply_is_never_rewritten() {
        let resp = decode_openai_response(
            text_reply("```json\n{\"a\":1}\n```"),
            &schema_request(),
            Features::none(),
        )
        .expect("decodes");
        assert_eq!(resp.content, "```json\n{\"a\":1}\n```");
    }

    /// An empty reply stays empty whether or not the schema was enforced, and
    /// an empty billed call stays an error carrying its cost.
    #[test]
    fn a_degraded_reply_with_nothing_in_it_is_still_an_error() {
        let err = decode_openai_response(
            text_reply(""),
            &schema_request(),
            Features::of(Feature::SchemaEnforcement),
        )
        .unwrap_err();
        assert!(matches!(err, LlmError::EmptyContent { .. }), "{err:?}");
    }

    /// A namespace whose registered endpoint names the cloud metadata address
    /// is refused before a connection is attempted, and the call is terminal:
    /// the same endpoint is named on every retry.
    #[tokio::test]
    async fn an_endpoint_naming_cloud_metadata_is_refused() {
        crate::egress::enable_test_development();
        let client = OpenAIClient::with_endpoint(
            Arc::new(TenantGate::new(1, 1 << 20)),
            "gpt-4.1-mini",
            "sk-supersecret-value",
            "https://169.254.169.254",
        );
        let request = LlmRequest {
            model: "gpt-4.1-mini".into(),
            system_blocks: Vec::new(),
            messages: vec![LlmMessage {
                role: LlmRole::User,
                content: "u".into(),
            }],
            response_schema: None,
            temperature: 0.0,
            max_tokens: 256,
            timeout: std::time::Duration::from_secs(5),
        };
        let refused = client
            .complete(request)
            .await
            .expect_err("the cloud metadata address is refused");
        assert!(
            matches!(refused, LlmError::EgressRefused { .. }),
            "{refused}"
        );
        assert_eq!(
            refused.failure_class(),
            crate::error::FailureClass::Permanent
        );
        let reported = refused.to_string();
        assert!(reported.contains("cloud metadata"), "{reported}");
        assert!(
            !reported.contains("sk-supersecret-value"),
            "the credential must not reach an error: {reported}"
        );
    }
    /// A client built over a caller-owned transport carries that transport, so
    /// the sockets it keeps warm are the pool's and not its own.
    #[test]
    fn a_client_built_over_a_transport_refuses_an_empty_key() {
        let http = crate::egress::pooled_client(4);
        assert!(
            OpenAIClient::over(
                http.clone(),
                test_admission(),
                "gpt-4.1-mini",
                "",
                "https://acme.example/v1"
            )
            .is_none(),
            "an empty key is not a credential"
        );
        let admission = test_admission();
        let gate = Arc::clone(admission.gate());
        let built = OpenAIClient::over(
            http,
            admission,
            "gpt-4.1-mini",
            "sk-tenant",
            "https://acme.example/v1",
        )
        .expect("a non-empty key builds");
        assert_eq!(built.model(), "gpt-4.1-mini");
        assert!(
            Arc::ptr_eq(built.admission.gate(), &gate),
            "a pooled client holds every call to the tenant's gate"
        );
    }
}

#[cfg(test)]
mod endpoint_tests {
    use super::*;

    /// A tenant's row names the host. This build holds no default one, so a
    /// registered credential is reached at exactly the endpoint it carries.
    #[test]
    fn a_registered_credential_is_reached_at_the_host_it_names() {
        let client = OpenAIClient::over(
            crate::egress::pooled_client(4),
            test_admission(),
            "gpt-4.1-mini",
            "sk-tenant",
            "https://acme-eu.openai.azure.example/openai/v1",
        )
        .expect("a non-empty key");
        assert_eq!(
            client.base_url,
            "https://acme-eu.openai.azure.example/openai/v1"
        );
        assert!(
            !client.base_url.contains("api.openai.com"),
            "no vendor host may be substituted for the one the row names"
        );
    }

    #[test]
    fn an_empty_key_yields_no_client_whatever_host_it_names() {
        assert!(OpenAIClient::over(
            crate::egress::pooled_client(4),
            test_admission(),
            "gpt-4.1-mini",
            "",
            "https://acme.example/v1"
        )
        .is_none());
    }

    /// A row naming the public endpoint is reached one version segment deep.
    /// The registered `base_url` already carries `/v1`, so a second one would
    /// be a 404 reported back to the tenant as a model problem.
    #[test]
    fn a_versioned_base_is_reached_one_version_deep() {
        let client = OpenAIClient::over(
            crate::egress::pooled_client(4),
            test_admission(),
            "gpt-4.1-mini",
            "sk-tenant",
            "https://api.openai.com/v1",
        )
        .expect("a non-empty key");
        assert_eq!(
            client.chat_url(),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            client.chat_url().matches("/v1").count(),
            1,
            "the version segment belongs to the row, not to this client"
        );
    }

    /// A deployment prefix is appended to whole: the row names every path
    /// component before the request path, and no vendor layout is assumed.
    #[test]
    fn a_deployment_prefix_is_kept_whole() {
        let client = OpenAIClient::over(
            crate::egress::pooled_client(4),
            test_admission(),
            "gpt-4.1-mini",
            "sk-tenant",
            "https://acme-eu.openai.azure.example/openai/v1",
        )
        .expect("a non-empty key");
        assert_eq!(
            client.chat_url(),
            "https://acme-eu.openai.azure.example/openai/v1/chat/completions"
        );
    }
}
