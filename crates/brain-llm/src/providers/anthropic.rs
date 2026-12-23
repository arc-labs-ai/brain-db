//! Anthropic Messages and Models API adapter.

mod schema;
mod stream;
#[cfg(test)]
mod tests;

use std::collections::{hash_map::RandomState, HashMap};
use std::num::NonZeroU32;
use std::sync::Arc;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::OnceCell;

use crate::client::{model_id_hash, LlmClient, LlmFuture, ProviderCallDiagnostics};
use crate::error::LlmError;
use crate::pricing::ModelPricing;
use crate::provider_http::{
    parse_retry_after, retry_delay, run_on_provider_runtime, run_schema_work,
    transient_http_status, ReadIdle, PROVIDER_READ_IDLE,
};
use crate::providers::limiter::{
    estimated_tokens, AdmittedCall, CallAdmission, CallWindow, RateSignal, Throttle,
};
use crate::providers::{negotiation, pool::TenantGate};
use crate::router::PROVIDER_ANTHROPIC;
use crate::types::{LlmRequest, LlmResponse, LlmRole};

const API_VERSION: &str = "2023-06-01";
const STREAM_THRESHOLD: u32 = 16_000;
const RESPONSE_LIMIT: usize = 16 * 1024 * 1024;
const ERROR_LIMIT: usize = 64 * 1024;
const CACHE_BREAKPOINTS: usize = 4;
const READ_IDLE: ReadIdle = ReadIdle::new(PROVIDER_READ_IDLE);
const TOOL_NAME: &str = "emit_result";

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum AnthropicEffort {
    Low,
    Medium,
    #[default]
    High,
    Xhigh,
    Max,
}

impl AnthropicEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// Settings resolved for a model when the provider client is constructed.
///
/// Extraction defaults to `High`. Use `None` for models without configurable
/// effort. When `max_tokens` is omitted, the Models API supplies the default
/// budget. An explicit request budget takes precedence over the config value.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnthropicConfig {
    pub effort: Option<AnthropicEffort>,
    pub max_tokens: Option<NonZeroU32>,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            effort: Some(AnthropicEffort::default()),
            max_tokens: None,
        }
    }
}

impl AnthropicConfig {
    pub fn for_model(model: &str) -> Self {
        // These model families predate configurable effort.
        let model = model.strip_prefix("anthropic/").unwrap_or(model);
        if [
            "claude-haiku-4",
            "claude-sonnet-4-5",
            "claude-sonnet-4-0",
            "claude-3",
            "claude-2",
        ]
        .iter()
        .any(|family| model.starts_with(family))
        {
            return Self {
                effort: None,
                ..Self::default()
            };
        }
        Self::default()
    }
}

/// Tenant credentials, ceiling and key window over a shared provider
/// transport.
pub struct AnthropicClient {
    http: reqwest::Client,
    base_url: Arc<str>,
    api_key: Arc<str>,
    model: String,
    model_id_hash: u64,
    admission: CallAdmission,
    config: AnthropicConfig,
    model_caps: Arc<ModelCaps>,
}

impl std::fmt::Debug for AnthropicClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicClient")
            .field("model", &self.model)
            .field("api_key_present", &!self.api_key.is_empty())
            .finish_non_exhaustive()
    }
}

impl AnthropicClient {
    pub fn over(
        http: reqwest::Client,
        admission: CallAdmission,
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Option<Self> {
        let model = model.into();
        let config = AnthropicConfig::for_model(&model);
        Self::over_with_config(http, admission, model, api_key, base_url, config)
    }

    pub fn over_with_config(
        http: reqwest::Client,
        admission: CallAdmission,
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        config: AnthropicConfig,
    ) -> Option<Self> {
        Self::over_with_model_caps(
            http,
            admission,
            model,
            api_key,
            base_url,
            config,
            Arc::default(),
        )
    }

    pub fn over_with_model_caps(
        http: reqwest::Client,
        admission: CallAdmission,
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
        config: AnthropicConfig,
        model_caps: Arc<ModelCaps>,
    ) -> Option<Self> {
        let api_key = api_key.into();
        if api_key.is_empty() {
            return None;
        }
        Some(Self::new(
            http,
            admission,
            model.into(),
            api_key,
            base_url.into(),
            config,
            model_caps,
        ))
    }

    pub fn with_endpoint(
        gate: Arc<TenantGate>,
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Self {
        let model = model.into();
        let config = AnthropicConfig::for_model(&model);
        let admission = CallAdmission::standalone(gate, PROVIDER_ANTHROPIC, &model);
        Self::new(
            crate::egress::client(),
            admission,
            model,
            api_key.into(),
            base_url.into(),
            config,
            Arc::default(),
        )
    }

    fn new(
        http: reqwest::Client,
        admission: CallAdmission,
        model: String,
        api_key: String,
        base_url: String,
        config: AnthropicConfig,
        model_caps: Arc<ModelCaps>,
    ) -> Self {
        Self {
            http,
            base_url: base_url.into(),
            api_key: api_key.into(),
            model_id_hash: model_id_hash(&model),
            model,
            admission,
            config,
            model_caps,
        }
    }

    fn run(
        &self,
        request: LlmRequest,
        diagnostics: Option<ProviderCallDiagnostics>,
    ) -> LlmFuture<'_> {
        let mut call = Call {
            http: self.http.clone(),
            base_url: Arc::clone(&self.base_url),
            api_key: Arc::clone(&self.api_key),
            diagnostics,
            read: READ_IDLE,
            admitted: None,
        };
        let admission = self.admission.clone();
        let config = self.config;
        let model_caps = Arc::clone(&self.model_caps);
        Box::pin(run_on_provider_runtime(
            request.timeout,
            async move {
                if call.api_key.is_empty() {
                    return Err(LlmError::Auth {
                        provider: PROVIDER_ANTHROPIC,
                    });
                }
                let base =
                    crate::CheckedBaseUrl::new("anthropic", &call.base_url).map_err(|denied| {
                        LlmError::EgressRefused {
                            provider: PROVIDER_ANTHROPIC,
                            detail: denied.to_string(),
                        }
                    })?;
                let mut url =
                    reqwest::Url::parse(base.as_str()).map_err(|_| LlmError::InvalidRequest {
                        reason: "invalid Anthropic request URL".into(),
                    })?;
                let weight = crate::inflight::request_bytes(&request);
                // Anthropic counts generated tokens as they are produced, so
                // `max_tokens` is not reserved against its limits.
                call.admitted = Some(
                    admission
                        .enter(&request, weight, estimated_tokens(&request, weight, false))
                        .await?,
                );
                let _origin = crate::egress::reserve_origin(&url).await;
                let _admitted = crate::admission::global().admit_bytes(weight).await;
                let mut retries = Retries::new();
                let max_tokens = match NonZeroU32::new(request.max_tokens).or(config.max_tokens) {
                    Some(tokens) => tokens,
                    None => {
                        call.model_cap(&model_caps, &mut retries, url.clone(), &request.model)
                            .await?
                    }
                };
                append_path(&mut url, &["messages"])?;
                call.complete(&mut retries, url, request, config.effort, max_tokens.get())
                    .await
            },
            || LlmError::Timeout,
            || LlmError::ProviderRuntimeUnavailable,
            |e| LlmError::RequestTaskFailed {
                reason: format!("anthropic completion task failed: {e}"),
            },
        ))
    }
}

impl LlmClient for AnthropicClient {
    fn complete(&self, request: LlmRequest) -> LlmFuture<'_> {
        self.run(request, None)
    }

    fn complete_observed(
        &self,
        request: LlmRequest,
        diagnostics: ProviderCallDiagnostics,
    ) -> LlmFuture<'_> {
        self.run(request, Some(diagnostics))
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn model_id_hash(&self) -> u64 {
        self.model_id_hash
    }

    fn provider(&self) -> crate::router::Provider {
        crate::router::Provider::Anthropic
    }

    fn call_window(&self) -> Option<CallWindow> {
        Some(self.admission.window())
    }
}

fn append_path(url: &mut reqwest::Url, segments: &[&str]) -> Result<(), LlmError> {
    url.path_segments_mut()
        .map_err(|_| LlmError::InvalidRequest {
            reason: "invalid Anthropic base URL path".into(),
        })?
        .pop_if_empty()
        .extend(segments.iter().copied());
    Ok(())
}

type ModelCap = Arc<OnceCell<NonZeroU32>>;

/// Caps belong to the endpoint and model ID, independent of credentials.
#[derive(Default)]
pub struct ModelCaps(Mutex<HashMap<reqwest::Url, ModelCap>>);

impl ModelCaps {
    fn cell(&self, url: &reqwest::Url) -> ModelCap {
        const MAX_CACHED_MODELS: usize = 1024;
        let mut caps = self.0.lock();
        if let Some(cell) = caps.get(url) {
            return Arc::clone(cell);
        }
        if caps.len() == MAX_CACHED_MODELS {
            // Failed lookups must leave room for a later credential or model.
            caps.retain(|_, cell| cell.initialized() || Arc::strong_count(cell) > 1);
        }
        let cell = Arc::new(OnceCell::new());
        if caps.len() < MAX_CACHED_MODELS {
            caps.insert(url.clone(), Arc::clone(&cell));
        }
        cell
    }
}

struct Call {
    http: reqwest::Client,
    base_url: Arc<str>,
    api_key: Arc<str>,
    diagnostics: Option<ProviderCallDiagnostics>,
    read: ReadIdle,
    /// The tenant bytes and key slot the call holds; taken before the first
    /// attempt.
    admitted: Option<AdmittedCall>,
}

impl Call {
    /// Record the provider's capacity refusal against the key and say when the
    /// call may be resent, if ever.
    fn throttled(&self, throttle: Throttle, signal: &RateSignal) -> Option<u64> {
        let retry_at = match &self.admitted {
            Some(admitted) => admitted.throttled(throttle, signal),
            None => throttle.is_retryable().then(std::time::Instant::now),
        }?;
        let wait = retry_at.saturating_duration_since(std::time::Instant::now());
        Some(u64::try_from(wait.as_micros().div_ceil(1000)).unwrap_or(u64::MAX))
    }

    /// Whether a resend after `wait` still ends by the call's deadline.
    fn resend_fits(&self, wait: std::time::Duration) -> bool {
        self.admitted
            .as_ref()
            .is_none_or(|admitted| admitted.fits(std::time::Instant::now() + wait))
    }

    /// The key's measured call latency; zero before the call is admitted.
    fn expected_latency(&self) -> std::time::Duration {
        self.admitted
            .as_ref()
            .map_or(std::time::Duration::ZERO, AdmittedCall::expected_latency)
    }

    /// Give a refused call's key slot back and wait for a new one.
    async fn readmit(&self) -> Result<(), LlmError> {
        match &self.admitted {
            Some(admitted) => admitted.readmit().await,
            None => Ok(()),
        }
    }

    async fn model_cap(
        &self,
        model_caps: &ModelCaps,
        retries: &mut Retries,
        mut url: reqwest::Url,
        model: &str,
    ) -> Result<NonZeroU32, LlmError> {
        append_path(&mut url, &["models", model])?;
        let cell = model_caps.cell(&url);
        let tokens = cell
            .get_or_try_init(|| async {
                #[derive(Deserialize)]
                struct Model {
                    max_tokens: NonZeroU32,
                }
                let result = retries.send(self, &url, WireCall::Model).await?;
                let WireResponse::Model(bytes) = result else {
                    unreachable!("Models API lookup")
                };
                serde_json::from_slice::<Model>(&bytes)
                    .map(|model| model.max_tokens)
                    .map_err(|_| {
                        decode_error("Models API response must contain a positive max_tokens")
                    })
            })
            .await?;
        Ok(*tokens)
    }

    async fn complete(
        &self,
        retries: &mut Retries,
        url: reqwest::Url,
        request: LlmRequest,
        effort: Option<AnthropicEffort>,
        max_tokens: u32,
    ) -> Result<LlmResponse, LlmError> {
        let compose = request.has_cached_user_context();
        let (request, prepared) = if request.response_schema.is_some() {
            run_schema_work(move || {
                let prepared = request
                    .response_schema
                    .as_ref()
                    .map(|schema| PreparedSchema::new(schema, !compose))
                    .transpose()?;
                Ok((request, prepared))
            })
            .await?
        } else {
            (request, None)
        };
        let (schema_name, validator, format) = match prepared {
            Some(schema) => (Some(schema.name), schema.validator, Some(schema.format)),
            None => (None, None, None),
        };
        let mut body = RequestBody::new(&request, effort, max_tokens);
        let mut mode = OutputMode::Text;
        if let Some(format) = format {
            body.output_config.format = Some(format);
            mode = OutputMode::Structured;
        }
        let first = self
            .messages(retries, &url, &body, mode, schema_name.as_deref())
            .await;
        let payload = match first {
            Err(LlmError::SchemaTooLarge { .. }) if mode == OutputMode::Structured && !compose => {
                body.output_config.format = None;
                body.tools = Some([Tool {
                    name: TOOL_NAME,
                    description: "Submit the structured result as arguments to this tool.",
                    input_schema: request
                        .response_schema
                        .as_ref()
                        .expect("structured mode has a schema"),
                }]);
                body.tool_choice = Some(ToolChoice { kind: "auto" });
                mode = OutputMode::Tool;
                self.messages(retries, &url, &body, mode, schema_name.as_deref())
                    .await?
            }
            result => result?,
        };
        let model = request.model;
        let diagnostics = self.diagnostics.clone();
        if let Some(validator) = validator {
            run_schema_work(move || {
                decode(
                    payload,
                    &model,
                    mode,
                    Some(&validator),
                    diagnostics.as_ref(),
                )
            })
            .await
        } else {
            decode(payload, &model, mode, None, diagnostics.as_ref())
        }
    }

    async fn messages(
        &self,
        retries: &mut Retries,
        url: &reqwest::Url,
        body: &RequestBody<'_>,
        mode: OutputMode,
        schema: Option<&str>,
    ) -> Result<Message, LlmError> {
        let schema_bytes = if self
            .diagnostics
            .as_ref()
            .is_some_and(ProviderCallDiagnostics::is_detailed)
        {
            match (&body.output_config.format, &body.tools) {
                (Some(format), _) => format.schema.to_string().len(),
                (_, Some([tool])) => tool.input_schema.to_string().len(),
                _ => 0,
            }
        } else {
            0
        };
        let bytes = serde_json::to_vec(body).map_err(|_| LlmError::InvalidRequest {
            reason: "Anthropic request could not be encoded".into(),
        })?;
        let result = retries
            .send(
                self,
                url,
                WireCall::Messages {
                    mode,
                    body: bytes.into(),
                    stream: body.stream,
                    schema,
                    schema_bytes,
                },
            )
            .await?;
        let WireResponse::Message(message) = result else {
            unreachable!("Messages API response")
        };
        Ok(message)
    }

    async fn attempt(
        &self,
        url: &reqwest::Url,
        request: &WireCall<'_>,
    ) -> Result<WireResponse, AttemptError> {
        let builder = match request {
            WireCall::Model => self.http.get(url.clone()),
            WireCall::Messages { body, .. } => self
                .http
                .post(url.clone())
                .header("content-type", "application/json")
                .body(body.clone()),
        };
        let response = self
            .read
            .read(
                builder
                    .header("x-api-key", &*self.api_key)
                    .header("anthropic-version", API_VERSION)
                    .send(),
            )
            .await?;
        let status = response.status().as_u16();
        if status == 429 {
            brain_core::derivation_timing::provider_throttle();
        }
        let wait = parse_retry_after(response.headers());
        let signal = RateSignal::anthropic(response.headers(), std::time::SystemTime::now());
        if let Some(diagnostics) = &self.diagnostics {
            diagnostics.provider_attempt_status(status);
        }
        if response.status().is_success() {
            if let Some(admitted) = &self.admitted {
                admitted.succeeded(&signal);
            }
        } else {
            if matches!(status, 429 | 503 | 529) {
                let bytes = self
                    .read
                    .body(response, ERROR_LIMIT)
                    .await
                    .unwrap_or_default();
                let fault = serde_json::from_slice::<ErrorEnvelope>(&bytes)
                    .ok()
                    .map(|envelope| envelope.error);
                let throttle = Throttle::classify(status, &signal, &bytes)
                    .expect("invariant: 429, 503 and 529 are capacity refusals");
                if let (Some(diagnostics), Some(fault)) = (&self.diagnostics, &fault) {
                    diagnostics.provider_error(
                        None,
                        Some(fault.kind.replace(&*self.api_key, "[redacted]")),
                        Some(fault.message.replace(&*self.api_key, "[redacted]")),
                    );
                }
                return Err(AttemptError::throttled(
                    status,
                    throttle,
                    self.throttled(throttle, &signal),
                ));
            }
            if transient_http_status(status) || matches!(status, 401 | 403) {
                return Err(AttemptError::http(status, wait));
            }
            let bytes = self
                .read
                .body(response, ERROR_LIMIT)
                .await
                .map_err(|_| AttemptError::http(status, wait))?;
            let envelope: Option<ErrorEnvelope> = serde_json::from_slice(&bytes).ok();
            let fault = envelope.map(|envelope| envelope.error);
            return Err(self.classify(status, fault.as_ref(), request.schema()));
        }
        match request {
            WireCall::Model => Ok(WireResponse::Model(
                self.read.body(response, ERROR_LIMIT).await?,
            )),
            WireCall::Messages { stream: true, .. } => {
                match stream::read(response, self.read, |bytes| {
                    if let Some(diagnostics) = &self.diagnostics {
                        diagnostics.observe_body_bytes(bytes);
                    }
                })
                .await?
                {
                    stream::Outcome::Message(message) => Ok(WireResponse::Message(message)),
                    stream::Outcome::Error(fault) => {
                        if fault.status() == 429 {
                            brain_core::derivation_timing::provider_throttle();
                        }
                        if let Some(throttle) =
                            Throttle::from_codes(fault.status(), &signal, fault.error_code())
                        {
                            return Err(AttemptError::throttled(
                                fault.status(),
                                throttle,
                                self.throttled(throttle, &signal),
                            ));
                        }
                        let mut failed =
                            self.classify(fault.status(), Some(&fault), request.schema());
                        failed.retry_after_ms = failed.retry_after_ms.map(|delay| delay.max(wait));
                        Err(failed)
                    }
                }
            }
            WireCall::Messages { .. } => {
                let bytes = self
                    .read
                    .observed_body(response, RESPONSE_LIMIT, self.diagnostics.as_ref())
                    .await?;
                let message = serde_json::from_slice(&bytes)
                    .map_err(|_| decode_error("invalid Anthropic message envelope"))?;
                Ok(WireResponse::Message(message))
            }
        }
    }

    fn classify(
        &self,
        status: u16,
        fault: Option<&ProviderFault>,
        schema: Option<&str>,
    ) -> AttemptError {
        if let (Some(diagnostics), Some(fault)) = (&self.diagnostics, fault) {
            diagnostics.provider_error(
                None,
                Some(fault.kind.replace(&*self.api_key, "[redacted]")),
                Some(fault.message.replace(&*self.api_key, "[redacted]")),
            );
        }
        if let Some(fault) =
            fault.filter(|fault| status == 400 && fault.kind == "invalid_request_error")
        {
            if fault
                .message
                // protocol-token: Anthropic API error message text
                .contains("You have reached your specified API usage limits")
            {
                return LlmError::QuotaExhausted.into();
            }
            if let Some(schema) =
                // protocol-token: Anthropic API error message text
                schema.filter(|_| fault.message.contains("compiled grammar is too large"))
            {
                return LlmError::SchemaTooLarge {
                    schema: schema.into(),
                }
                .into();
            }
        }
        AttemptError::http(status, 0)
    }
}

enum WireCall<'a> {
    Model,
    Messages {
        mode: OutputMode,
        body: bytes::Bytes,
        stream: bool,
        schema: Option<&'a str>,
        schema_bytes: usize,
    },
}

impl WireCall<'_> {
    fn schema(&self) -> Option<&str> {
        match self {
            Self::Model => None,
            Self::Messages { schema, .. } => *schema,
        }
    }

    fn observe(&self, diagnostics: &ProviderCallDiagnostics) {
        match self {
            Self::Model => diagnostics.start_provider_attempt("models_api", 0, 0),
            Self::Messages {
                mode,
                body,
                schema_bytes,
                ..
            } => {
                diagnostics.start_provider_attempt(mode.name(), body.len(), *schema_bytes);
            }
        }
    }
}

enum WireResponse {
    Model(Vec<u8>),
    Message(Message),
}

struct AttemptError {
    error: Box<LlmError>,
    retry_after_ms: Option<u64>,
    /// A rate or ramp refusal: the resend is admitted to the key again rather
    /// than backed off while holding its slot.
    readmit: bool,
}

impl From<LlmError> for AttemptError {
    fn from(error: LlmError) -> Self {
        let retryable = match &error {
            LlmError::Timeout | LlmError::StreamInterrupted => true,
            LlmError::Transport { source } => {
                source.is_connect()
                    || source.is_body()
                    || source.is_request() && !source.is_builder()
            }
            _ => false,
        };
        Self {
            error: Box::new(error),
            retry_after_ms: retryable.then_some(0),
            readmit: false,
        }
    }
}

impl AttemptError {
    /// A capacity refusal: a spend cap or a refused retry fails the call as
    /// exhausted; anything else is resent after `retry_after_ms` when given.
    fn throttled(status: u16, throttle: Throttle, retry_after_ms: Option<u64>) -> Self {
        match throttle {
            Throttle::SpendCap | Throttle::Refused => Self {
                error: Box::new(LlmError::QuotaExhausted),
                retry_after_ms: None,
                readmit: false,
            },
            Throttle::Rate | Throttle::Ramp | Throttle::Overloaded => {
                let mut failed = Self::http(status, retry_after_ms.unwrap_or(0));
                failed.retry_after_ms = retry_after_ms;
                failed.readmit = matches!(throttle, Throttle::Rate | Throttle::Ramp);
                failed
            }
        }
    }

    fn http(status: u16, wait: u64) -> Self {
        Self {
            error: Box::new(match status {
                401 | 403 => LlmError::Auth {
                    provider: PROVIDER_ANTHROPIC,
                },
                429 => LlmError::RateLimit {
                    retry_after_ms: wait,
                },
                _ => LlmError::ProviderError {
                    status,
                    message: "Anthropic API request failed".into(),
                },
            }),
            retry_after_ms: transient_http_status(status).then_some(wait),
            readmit: false,
        }
    }

    fn outcome(&self) -> &'static str {
        match self.error.as_ref() {
            LlmError::QuotaExhausted => "quota_exhausted",
            LlmError::SchemaTooLarge { .. } => "schema_too_large",
            LlmError::Timeout => "read_timeout",
            LlmError::StreamInterrupted => "stream_interrupted",
            LlmError::Transport { .. } => "transport_error",
            LlmError::OutputDecodeFailed { .. } => "invalid_envelope",
            _ => "provider_error",
        }
    }
}

/// The resends of one request: each is sent only while the call's deadline
/// still fits the wait before it and one more attempt.
struct Retries {
    used: u32,
    jitter: RandomState,
}

impl Retries {
    fn new() -> Self {
        Self {
            used: 0,
            jitter: RandomState::new(),
        }
    }

    async fn send(
        &mut self,
        call: &Call,
        url: &reqwest::Url,
        request: WireCall<'_>,
    ) -> Result<WireResponse, LlmError> {
        loop {
            if let Some(diagnostics) = &call.diagnostics {
                request.observe(diagnostics);
            }
            let started = std::time::Instant::now();
            match call.attempt(url, &request).await {
                Ok(response) => {
                    if let Some(diagnostics) = &call.diagnostics {
                        diagnostics.finish_provider_attempt("completed", None);
                    }
                    return Ok(response);
                }
                Err(failed) if failed.readmit => {
                    let resend = failed
                        .retry_after_ms
                        .filter(|delay| call.resend_fits(std::time::Duration::from_millis(*delay)));
                    if let Some(diagnostics) = &call.diagnostics {
                        diagnostics.finish_provider_attempt(failed.outcome(), resend);
                    }
                    if resend.is_none() {
                        return Err(*failed.error);
                    }
                    self.used += 1;
                    call.readmit().await?;
                }
                Err(failed) => {
                    let base = call.expected_latency().max(started.elapsed());
                    let wait = failed
                        .retry_after_ms
                        .map(|delay| retry_delay(self.used, delay, base, &self.jitter))
                        .filter(|wait| call.resend_fits(*wait));
                    if let Some(diagnostics) = &call.diagnostics {
                        diagnostics.finish_provider_attempt(
                            failed.outcome(),
                            wait.map(|duration| duration.as_millis() as u64),
                        );
                    }
                    let Some(wait) = wait else {
                        return Err(*failed.error);
                    };
                    self.used += 1;
                    tokio::time::sleep(wait).await;
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Text,
    Structured,
    Tool,
}

impl OutputMode {
    fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Structured => "json_schema",
            Self::Tool => "tool_auto",
        }
    }
}

#[derive(Serialize)]
struct RequestBody<'a> {
    model: &'a str,
    max_tokens: u32,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Thinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<MessageContent<'a>>,
    messages: Vec<MessageWire<'a>>,
    #[serde(skip_serializing_if = "is_zero")]
    temperature: f32,
    #[serde(skip_serializing_if = "OutputConfig::is_empty")]
    output_config: OutputConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<[Tool<'a>; 1]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<ToolChoice>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Thinking {
    Adaptive,
}

fn is_zero(temperature: &f32) -> bool {
    *temperature == 0.0
}

impl<'a> RequestBody<'a> {
    fn new(request: &'a LlmRequest, effort: Option<AnthropicEffort>, max_tokens: u32) -> Self {
        let mut breakpoints = 0;
        let cached_user = request
            .messages
            .iter()
            .any(|message| message.role == LlmRole::CachedUserContext);
        let system_limit = CACHE_BREAKPOINTS - usize::from(cached_user);
        let system = match request.system_blocks.as_slice() {
            [] => None,
            [block] if !block.cache => Some(MessageContent::Text(&block.text)),
            blocks => Some(MessageContent::Blocks(
                blocks
                    .iter()
                    .map(|block| {
                        TextBlock::new(&block.text, block.cache, &mut breakpoints, system_limit)
                    })
                    .collect(),
            )),
        };
        let mut messages = Vec::with_capacity(request.messages.len());
        let mut context = Vec::new();
        for message in &request.messages {
            match message.role {
                LlmRole::CachedUserContext => {
                    context.push(TextBlock::new(
                        &message.content,
                        true,
                        &mut breakpoints,
                        CACHE_BREAKPOINTS,
                    ));
                }
                LlmRole::User if !context.is_empty() => {
                    context.push(TextBlock::new(
                        &message.content,
                        false,
                        &mut breakpoints,
                        CACHE_BREAKPOINTS,
                    ));
                    messages.push(MessageWire {
                        role: LlmRole::User,
                        content: MessageContent::Blocks(std::mem::take(&mut context)),
                    });
                }
                role => {
                    if !context.is_empty() {
                        messages.push(MessageWire {
                            role: LlmRole::User,
                            content: MessageContent::Blocks(std::mem::take(&mut context)),
                        });
                    }
                    messages.push(MessageWire {
                        role,
                        content: MessageContent::Text(&message.content),
                    });
                }
            }
        }
        if !context.is_empty() {
            messages.push(MessageWire {
                role: LlmRole::User,
                content: MessageContent::Blocks(context),
            });
        }
        Self {
            model: &request.model,
            max_tokens,
            stream: cached_user || max_tokens > STREAM_THRESHOLD,
            thinking: cached_user.then_some(Thinking::Adaptive),
            system,
            messages,
            temperature: request.temperature,
            output_config: OutputConfig {
                effort,
                format: None,
            },
            tools: None,
            tool_choice: None,
        }
    }
}

#[derive(Serialize)]
struct TextBlock<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControl>,
}

impl<'a> TextBlock<'a> {
    fn new(text: &'a str, cache: bool, breakpoints: &mut usize, limit: usize) -> Self {
        let cache = cache && *breakpoints < limit;
        *breakpoints += usize::from(cache);
        Self {
            kind: "text",
            text,
            cache_control: cache.then_some(CacheControl { kind: "ephemeral" }),
        }
    }
}

#[derive(Serialize)]
struct CacheControl {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Serialize)]
struct MessageWire<'a> {
    role: LlmRole,
    content: MessageContent<'a>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum MessageContent<'a> {
    Text(&'a str),
    Blocks(Vec<TextBlock<'a>>),
}

#[derive(Serialize)]
struct OutputConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<AnthropicEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<JsonFormat>,
}

impl OutputConfig {
    fn is_empty(&self) -> bool {
        self.effort.is_none() && self.format.is_none()
    }
}

#[derive(Serialize)]
struct JsonFormat {
    #[serde(rename = "type")]
    kind: &'static str,
    schema: Value,
}

struct PreparedSchema {
    name: String,
    format: JsonFormat,
    validator: Option<jsonschema::JSONSchema>,
}

impl PreparedSchema {
    fn new(schema: &Value, validate_reply: bool) -> Result<Self, LlmError> {
        let sanitized = schema::sanitize(schema)?;
        let validator = validate_reply
            .then(|| schema::compile(schema))
            .transpose()?;
        let name = schema
            .get("title")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .map_or_else(
                || format!("schema-{}", model_id_hash(&schema.to_string())),
                |name| name.chars().take(96).collect(),
            );
        Ok(Self {
            name,
            format: JsonFormat {
                kind: "json_schema",
                schema: sanitized,
            },
            validator,
        })
    }
}

#[derive(Serialize)]
struct Tool<'a> {
    name: &'static str,
    description: &'static str,
    input_schema: &'a Value,
}

#[derive(Serialize)]
struct ToolChoice {
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Deserialize)]
struct Message {
    model: String,
    content: Vec<Content>,
    usage: Usage,
    stop_reason: Option<StopReason>,
    stop_details: Option<StopDetails>,
}

#[derive(Deserialize)]
struct Content {
    #[serde(rename = "type")]
    kind: BlockKind,
    #[serde(default)]
    text: String,
    name: Option<String>,
    input: Option<Value>,
}

#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum BlockKind {
    Text,
    ToolUse,
    #[serde(other)]
    Other,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum StopReason {
    EndTurn,
    MaxTokens,
    ToolUse,
    Refusal,
    PauseTurn,
    StopSequence,
    #[serde(other)]
    Other,
}

impl StopReason {
    fn name(self) -> &'static str {
        match self {
            Self::EndTurn => "end_turn",
            Self::MaxTokens => "max_tokens",
            Self::ToolUse => "tool_use",
            Self::Refusal => "refusal",
            Self::PauseTurn => "pause_turn",
            Self::StopSequence => "stop_sequence",
            Self::Other => "other",
        }
    }
}

#[derive(Deserialize)]
struct StopDetails {
    category: Option<String>,
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    error: ProviderFault,
}

#[derive(Deserialize)]
struct ProviderFault {
    #[serde(rename = "type")]
    kind: String,
    message: String,
    #[serde(default)]
    details: Option<FaultDetails>,
}

#[derive(Debug, Default, Deserialize)]
struct FaultDetails {
    #[serde(default)]
    error_code: Option<String>,
}

impl ProviderFault {
    /// The codes that tell a capacity refusal's kind apart.
    fn error_code(&self) -> impl Iterator<Item = &str> {
        self.details
            .as_ref()
            .and_then(|details| details.error_code.as_deref())
            .into_iter()
    }

    fn status(&self) -> u16 {
        match self.kind.as_str() {
            "invalid_request_error" => 400,
            "authentication_error" => 401,
            "permission_error" => 403,
            "rate_limit_error" => 429,
            "api_error" => 500,
            "overloaded_error" => 529,
            _ => 520,
        }
    }
}

#[derive(Default, Deserialize)]
struct Usage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    output_tokens_details: Option<OutputTokens>,
}

#[derive(Deserialize)]
struct OutputTokens {
    thinking_tokens: Option<u64>,
}

impl Usage {
    fn update(&mut self, delta: Self) {
        self.input_tokens = delta.input_tokens.or(self.input_tokens);
        self.output_tokens = delta.output_tokens.or(self.output_tokens);
        self.cache_creation_input_tokens = delta
            .cache_creation_input_tokens
            .or(self.cache_creation_input_tokens);
        self.cache_read_input_tokens = delta
            .cache_read_input_tokens
            .or(self.cache_read_input_tokens);
        if let Some(thinking_tokens) = delta.thinking_tokens() {
            self.output_tokens_details = Some(OutputTokens {
                thinking_tokens: Some(thinking_tokens),
            });
        }
    }

    fn thinking_tokens(&self) -> Option<u64> {
        self.output_tokens_details.as_ref()?.thinking_tokens
    }
}

fn decode_error(reason: &'static str) -> LlmError {
    LlmError::OutputDecodeFailed {
        reason: reason.into(),
    }
}

fn decode(
    payload: Message,
    model: &str,
    mode: OutputMode,
    validator: Option<&jsonschema::JSONSchema>,
    diagnostics: Option<&ProviderCallDiagnostics>,
) -> Result<LlmResponse, LlmError> {
    let mut response = LlmResponse {
        content: String::new(),
        tokens_in: payload.usage.input_tokens.unwrap_or_default(),
        tokens_out: payload.usage.output_tokens.unwrap_or_default(),
        cache_creation_input_tokens: payload
            .usage
            .cache_creation_input_tokens
            .unwrap_or_default(),
        cache_read_input_tokens: payload.usage.cache_read_input_tokens.unwrap_or_default(),
        cost_micro_usd: 0,
        model_version: payload.model,
        truncated: payload.stop_reason == Some(StopReason::MaxTokens),
    };
    let billing_model = if response.model_version.is_empty() {
        model
    } else {
        &response.model_version
    };
    if let Some(pricing) = ModelPricing::for_model(billing_model) {
        response.cost_micro_usd = pricing.cost_micro_usd(
            response.tokens_in,
            response.tokens_out,
            response.cache_creation_input_tokens,
            response.cache_read_input_tokens,
        );
    }
    let thinking = payload.usage.thinking_tokens();
    let stop = payload.stop_reason.map(StopReason::name);
    if let Some(diagnostics) = diagnostics {
        diagnostics.provider_usage(stop, thinking);
    }
    tracing::debug!(
        target: "brain_llm::anthropic",
        model,
        stop_reason = stop.unwrap_or(""),
        input_tokens = response.tokens_in,
        output_tokens = response.tokens_out,
        thinking_tokens = thinking,
        cache_creation = response.cache_creation_input_tokens,
        cache_read = response.cache_read_input_tokens,
        cache_hit_ratio = cache_hit_ratio(&response),
        "anthropic call completed",
    );
    match payload.stop_reason {
        Some(StopReason::MaxTokens) => {
            return Err(LlmError::BudgetExhausted {
                output_tokens: response.tokens_out,
                thinking_tokens: thinking.unwrap_or_default(),
                billed: Box::new(response),
            });
        }
        Some(StopReason::Refusal) => {
            return Err(LlmError::Refused {
                category: payload.stop_details.and_then(|details| details.category),
                billed: Box::new(response),
            });
        }
        Some(StopReason::PauseTurn) => {
            return Err(LlmError::PausedTurn {
                billed: Box::new(response),
            });
        }
        _ => {}
    }
    let content = decode_content(payload.content, mode, validator, diagnostics);
    response.content = match content {
        Ok(content) => content,
        Err(error) => {
            return Err(LlmError::ValidationFailed {
                path: error.path,
                reason: error.reason,
                billed: Box::new(response),
            })
        }
    };
    if response.content.trim().is_empty() {
        return Err(LlmError::EmptyContent {
            reason: "Anthropic returned no usable content".into(),
            billed: response,
        });
    }
    Ok(response)
}

fn decode_content(
    blocks: Vec<Content>,
    mode: OutputMode,
    validator: Option<&jsonschema::JSONSchema>,
    diagnostics: Option<&ProviderCallDiagnostics>,
) -> Result<String, schema::Violation> {
    let mut text = String::new();
    let mut result = None;
    for block in blocks {
        if block.kind == BlockKind::Text {
            text.push_str(&block.text);
        } else if block.kind == BlockKind::ToolUse && mode == OutputMode::Tool {
            if block.name.as_deref() != Some(TOOL_NAME) {
                return Err(schema::Violation::root("unexpected tool name"));
            }
            let input = block.input.ok_or_else(|| {
                schema::Violation::root("tool arguments are missing or malformed")
            })?;
            match &mut result {
                Some(result) => schema::merge(result, input, &mut String::new())?,
                None => result = Some(input),
            }
        }
    }
    let Some(validator) = validator else {
        return Ok(text);
    };
    let mut document = match result {
        Some(result) => result,
        None => {
            let json_text = if mode == OutputMode::Tool {
                negotiation::unfence_json(&text).unwrap_or(&text)
            } else {
                &text
            };
            serde_json::from_str(json_text)
                .map_err(|_| schema::Violation::root("response is not a JSON document"))?
        }
    };
    schema::validate(
        validator,
        &mut document,
        mode == OutputMode::Structured,
        diagnostics,
    )?;
    Ok(document.to_string())
}

#[must_use]
pub fn cache_hit_ratio(resp: &LlmResponse) -> f64 {
    let total = resp.tokens_in as f64
        + resp.cache_creation_input_tokens as f64
        + resp.cache_read_input_tokens as f64;
    if total == 0.0 {
        return 0.0;
    }
    resp.cache_read_input_tokens as f64 / total
}
