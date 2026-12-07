//! Anthropic Messages API client.
//!
//! POST `<base_url>/messages`, with the credential the caller's namespace
//! registered. `base_url` is the prefix every request path is appended to and
//! carries the version segment — `https://api.anthropic.com/v1` for the
//! public endpoint. Deployments without the key produce a `None` client that
//! the registry materializer routes through degraded extractors.
//!
//! ## Wire shape
//!
//! Request body (with prompt caching):
//! ```json
//! {
//!   "model": "claude-haiku-4-5",
//!   "max_tokens": 1024,
//!   "system": [
//!     {"type": "text", "text": "...role block...",   "cache_control": {"type": "ephemeral"}},
//!     {"type": "text", "text": "...schema block...", "cache_control": {"type": "ephemeral"}}
//!   ],
//!   "messages": [{"role": "user", "content": "...per-call body..."}]
//! }
//! ```
//!
//! A single uncached system block goes out in the string-style
//! `"system": "..."` shape instead of the array; no system blocks at all
//! omits the field. `temperature` is omitted when it is zero, which is
//! the default.
//!
//! A request carrying a `response_schema` is sent as a FORCED TOOL CALL —
//! a one-entry `tools` array holding the schema plus a `tool_choice`
//! naming it — because that is Anthropic's structured-output mechanism.
//! The reply then arrives in a `tool_use` block rather than as text.
//!
//! Not every model takes a forced choice, and not every model takes an
//! explicit `temperature`. Either refusal arrives as a 400 naming the field;
//! [`crate::providers::negotiation`] drops that one field and sends the call
//! again, and remembers the refusal so the model is not asked twice.
//!
//! Response body:
//! ```json
//! {
//!   "id": "msg_...",
//!   "model": "claude-haiku-4-5-<snapshot>",
//!   "content": [{"type": "text", "text": "..."}],
//!   "usage": {
//!     "input_tokens": 100,
//!     "cache_creation_input_tokens": 1500,
//!     "cache_read_input_tokens": 0,
//!     "output_tokens": 50
//!   },
//!   "stop_reason": "end_turn"
//! }
//! ```

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::call_metrics::{self, CallKind, CallOutcome, Provider};
use crate::client::{model_id_hash, LlmClient, LlmFuture};
use crate::error::LlmError;
use crate::pricing::ModelPricing;
use crate::providers::negotiation::{self, Feature, Features, Negotiable, Negotiator, SendFuture};
use crate::providers::pool::TenantGate;
use crate::providers::runtime::run_on_provider_runtime;
use crate::types::{LlmRequest, LlmResponse, LlmRole, SystemBlock};

const API_VERSION: &str = "2023-06-01";

/// Anthropic client. Built over a pooled transport by
/// [`crate::providers::pool`]; [`Self::with_endpoint`] builds one against a
/// mock server.
pub struct AnthropicClient {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    model_id_hash: u64,
    tenant_gate: Option<Arc<TenantGate>>,
}

impl std::fmt::Debug for AnthropicClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnthropicClient")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key_present", &!self.api_key.is_empty())
            .finish()
    }
}

impl AnthropicClient {
    /// Build over a transport the caller owns, so every tenant reaching this
    /// endpoint sends on one connection pool. Returns `None` for an empty key:
    /// a key that cannot sign a request is not a credential.
    pub fn over(
        http: reqwest::Client,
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
            tenant_gate: None,
        })
    }

    /// Construct with an explicit endpoint (for tests against
    /// mock servers).
    pub fn with_endpoint(
        model: impl Into<String>,
        api_key: impl Into<String>,
        base_url: impl Into<String>,
    ) -> Self {
        Self::new(model, api_key.into(), base_url)
    }

    fn new(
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
            model: model_s,
            tenant_gate: None,
        }
    }

    pub(super) fn with_tenant_gate(mut self, gate: Arc<TenantGate>) -> Self {
        self.tenant_gate = Some(gate);
        self
    }

    /// The endpoint one completion is sent to.
    ///
    /// `base_url` carries the version segment the registered row named, so
    /// only the request path is appended here.
    fn messages_url(&self) -> String {
        format!("{}/messages", self.base_url)
    }
}

/// One POST to the messages endpoint, with the credential and the endpoint
/// every attempt of one completion shares.
struct MessagesCall {
    http: reqwest::Client,
    url: String,
    api_key: String,
}

impl Negotiator for MessagesCall {
    type Body = AnthropicRequestBody;

    fn provider(&self) -> &'static str {
        crate::router::PROVIDER_ANTHROPIC
    }

    fn endpoint(&self) -> &str {
        &self.url
    }

    fn send<'a>(&'a self, body: &'a AnthropicRequestBody) -> SendFuture<'a> {
        Box::pin(async move {
            self.http
                .post(&self.url)
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", API_VERSION)
                .header("content-type", "application/json")
                .json(body)
                .send()
                .await
                .map_err(LlmError::from)
        })
    }

    fn refusals(&self, body: &str) -> Features {
        refused_features(body)
    }
}

/// Which request features this 400 says the model refuses.
///
/// Anthropic reports a refusal as an `invalid_request_error` naming the field
/// in prose; there is no machine-readable parameter code to key on, so the
/// message is matched. Narrow on purpose: a 400 naming no field Brain can
/// drop must stay an error rather than silently losing part of the call.
fn refused_features(body: &str) -> Features {
    let Ok(payload) = serde_json::from_str::<Value>(body) else {
        return Features::none();
    };
    let error = &payload["error"];
    if error["type"] != "invalid_request_error" {
        return Features::none();
    }
    let Some(message) = error["message"].as_str() else {
        return Features::none();
    };
    // A fault in the tool's own schema is never a refusal of a request
    // feature, even when a property of that schema is named `temperature`.
    if message.contains("input_schema") {
        return Features::none();
    }
    let mut features = Features::none();
    if message.contains("temperature") {
        features = features.with(Feature::ExplicitTemperature);
    }
    if message.contains("tool_choice") {
        features = features.with(Feature::SchemaEnforcement);
    }
    features
}

impl LlmClient for AnthropicClient {
    fn complete<'a>(&'a self, request: LlmRequest) -> LlmFuture<'a> {
        // Owned clones so the task is `'static`. `reqwest::Client` is an Arc
        // inside, so this shares one connection pool rather than building one
        // per completion.
        let http = self.http.clone();
        let api_key = self.api_key.clone();
        let model = self.model.clone();
        let url = self.messages_url();
        let tenant_gate = self.tenant_gate.clone();

        let metrics = call_metrics::global();
        let call = run_on_provider_runtime(
            request.timeout,
            async move {
                if api_key.is_empty() {
                    return Err(LlmError::Auth {
                        provider: crate::router::PROVIDER_ANTHROPIC,
                    });
                }
                // Literal addresses bypass the resolver, so the URL check is
                // the only opportunity to refuse them.
                if let Err(denied) = crate::egress::global().check_url(&url) {
                    return Err(LlmError::EgressRefused {
                        provider: crate::router::PROVIDER_ANTHROPIC,
                        detail: denied.to_string(),
                    });
                }

                let weight = crate::inflight::request_bytes(&request);
                // Take the tenant ceiling first. A call waiting for its
                // tenant's capacity holds none of the process-wide budget.
                let _tenant_slot = match tenant_gate {
                    Some(gate) => Some(gate.enter_call(weight).await),
                    None => None,
                };
                // Admission charges bytes against the machine's budget
                // independently of call count. Parking applies backpressure:
                // the durable queue retains deferred work. The request
                // deadline bounds both the tenant wait and the byte wait.
                let _admitted = crate::admission::global().admit_bytes(weight).await;
                let call = MessagesCall { http, url, api_key };
                metrics.record_bytes(CallKind::Llm, weight, 0);
                let mut body = build_request_body(&request);
                // Ask for every feature the model has yet to refuse and drop
                // only the features it refuses on this call. Pass any other
                // 400 response through unchanged.
                let negotiated =
                    negotiation::negotiate(negotiation::memo(), &call, &mut body).await?;
                let resp = negotiated.response;
                if let Some(received) = resp.content_length() {
                    metrics.record_bytes(CallKind::Llm, 0, received);
                }

                let status = resp.status();
                if status == 401 || status == 403 {
                    return Err(LlmError::Auth {
                        provider: crate::router::PROVIDER_ANTHROPIC,
                    });
                }
                if status == 429 {
                    let retry_after_ms = parse_retry_after(resp.headers());
                    return Err(LlmError::RateLimit { retry_after_ms });
                }
                if !status.is_success() {
                    let message = resp.text().await.unwrap_or_default();
                    return Err(LlmError::ProviderError {
                        status: status.as_u16(),
                        message,
                    });
                }

                let payload: AnthropicResponseBody =
                    resp.json()
                        .await
                        .map_err(|e| LlmError::OutputDecodeFailed {
                            reason: format!("anthropic response JSON decode: {e}"),
                        })?;

                let response = decode_anthropic_response(payload, &request, negotiated.relaxed)?;
                log_call(&model, &response);
                Ok(response)
            },
            || LlmError::Timeout,
            || LlmError::ProviderRuntimeUnavailable,
            |e| LlmError::RequestTaskFailed {
                reason: format!("anthropic completion task failed: {e}"),
            },
        );
        Box::pin(async move {
            let started = Instant::now();
            let result = call.await;
            metrics.record_call(
                CallKind::Llm,
                Provider::Anthropic,
                result
                    .as_ref()
                    .err()
                    .map_or(CallOutcome::Ok, call_metrics::outcome_of_llm),
                started.elapsed(),
            );
            if let Ok(response)
            | Err(LlmError::EmptyContent {
                billed: response, ..
            }) = &result
            {
                metrics.record_tokens(CallKind::Llm, response.tokens_in, response.tokens_out);
            }
            result
        })
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn model_id_hash(&self) -> u64 {
        self.model_id_hash
    }
}

// ---------------------------------------------------------------------------
// Request serialisation.
// ---------------------------------------------------------------------------

/// Build the wire-shape body struct for an `LlmRequest`. We
/// serialise through a `#[derive(Serialize)]` struct so f32 values
/// (like `temperature`) round-trip via Serde's ryu-based number
/// formatter ("0.7", not "0.699999988079071"). Reqwest's
/// `.json(&body)` serialises directly to bytes via the same ryu
/// path, so the struct goes on the wire without intermediate f64
/// quantisation through `serde_json::Value`.
fn build_request_body(req: &LlmRequest) -> AnthropicRequestBody {
    let messages: Vec<AnthropicMessageWire> = req
        .messages
        .iter()
        .map(|m| AnthropicMessageWire {
            role: match m.role {
                LlmRole::User => "user",
                LlmRole::Assistant => "assistant",
            },
            content: m.content.clone(),
        })
        .collect();

    // A schema'd request goes out as a FORCED TOOL CALL, which is
    // Anthropic's structured-output mechanism: the model fills the schema
    // instead of writing prose about it, and the provider validates those
    // arguments before they are sent. With no schema on the wire the only
    // thing asking for JSON is a sentence in the prompt, and a reply opening
    // with a preamble or a fence has no JSON value at its first byte.
    let (tools, tool_choice) = match &req.response_schema {
        Some(schema) => (
            Some(vec![AnthropicToolWire {
                name: STRUCTURED_OUTPUT_TOOL,
                description: "Return the result as arguments to this tool.",
                input_schema: schema.clone(),
            }]),
            Some(AnthropicToolChoice::Tool {
                name: STRUCTURED_OUTPUT_TOOL,
            }),
        ),
        None => (None, None),
    };

    AnthropicRequestBody {
        model: req.model.clone(),
        max_tokens: req.max_tokens,
        system: build_system_field(&req.system_blocks),
        messages,
        temperature: req.temperature,
        tools,
        tool_choice,
    }
}

/// The tool name a schema'd request is forced into. Arbitrary, but it
/// has to be stable: the response is matched on `type == "tool_use"`,
/// not on this, so it only ever shows up in the request.
const STRUCTURED_OUTPUT_TOOL: &str = "emit_result";

#[derive(Serialize, Debug)]
struct AnthropicRequestBody {
    model: String,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<Value>,
    messages: Vec<AnthropicMessageWire>,
    #[serde(skip_serializing_if = "is_zero_f32")]
    temperature: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicToolWire>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<AnthropicToolChoice>,
}

/// How hard the request presses for the structured-output tool.
#[derive(Serialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "lowercase")]
enum AnthropicToolChoice {
    /// The model must answer by calling the named tool, so the reply is the
    /// schema and nothing else.
    Tool { name: &'static str },
    /// The tool and its schema stay on the request and the model decides
    /// whether to call it. A model that refuses a forced choice accepts this,
    /// and may answer in prose instead.
    Auto,
}

impl Negotiable for AnthropicRequestBody {
    fn model(&self) -> &str {
        &self.model
    }

    fn requested(&self) -> Features {
        let mut features = Features::none();
        if self.temperature != 0.0 {
            features = features.with(Feature::ExplicitTemperature);
        }
        if matches!(self.tool_choice, Some(AnthropicToolChoice::Tool { .. })) {
            features = features.with(Feature::SchemaEnforcement);
        }
        features
    }

    fn relax(&mut self, features: Features) {
        if features.contains(Feature::ExplicitTemperature) {
            // Omitted when zero, so the model's own default applies.
            self.temperature = 0.0;
        }
        if features.contains(Feature::SchemaEnforcement) {
            // The tool and its schema stay on the request; only the
            // requirement to call it is dropped.
            self.tool_choice = Some(AnthropicToolChoice::Auto);
        }
    }
}

#[derive(Serialize, Debug)]
struct AnthropicToolWire {
    name: &'static str,
    description: &'static str,
    input_schema: Value,
}

#[derive(Serialize, Debug)]
struct AnthropicMessageWire {
    role: &'static str,
    content: String,
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

/// Build the `system` field. Returns `None` when there are no
/// system blocks (omit the field entirely). Returns a JSON string
/// when there is exactly one block and it isn't marked for caching
/// — that's the simple shape and keeps non-extractor callers off
/// the array path. Otherwise returns a JSON array of typed text
/// blocks with `cache_control: ephemeral` set on the cached ones.
fn build_system_field(blocks: &[SystemBlock]) -> Option<Value> {
    match blocks {
        [] => None,
        [single] if !single.cache => Some(Value::String(single.text.clone())),
        _ => Some(build_system_array(blocks)),
    }
}

/// Serialise `blocks` to the Anthropic system-array shape. Each
/// block becomes `{"type": "text", "text": ...}`; cached blocks
/// additionally carry `"cache_control": {"type": "ephemeral"}`.
/// Anthropic permits up to 4 cache breakpoints per request — the
/// caller is responsible for staying under that limit (debug
/// assertion in dev builds).
fn build_system_array(blocks: &[SystemBlock]) -> Value {
    debug_assert!(
        blocks.iter().filter(|b| b.cache).count() <= 4,
        "anthropic prompt caching allows at most 4 cache_control breakpoints per request",
    );
    let arr: Vec<Value> = blocks
        .iter()
        .map(|b| {
            let mut obj = serde_json::Map::new();
            obj.insert("type".into(), Value::String("text".into()));
            obj.insert("text".into(), Value::String(b.text.clone()));
            if b.cache {
                obj.insert("cache_control".into(), json!({"type": "ephemeral"}));
            }
            Value::Object(obj)
        })
        .collect();
    Value::Array(arr)
}

// ---------------------------------------------------------------------------
// Response deserialisation.
// ---------------------------------------------------------------------------

#[derive(Deserialize, Debug)]
struct AnthropicResponseBody {
    model: String,
    content: Vec<AnthropicContent>,
    usage: AnthropicUsage,
    /// `"end_turn"` on a clean finish, `"max_tokens"` when the output
    /// hit the ceiling. Optional so an unexpected/absent value reads as
    /// NOT truncated rather than masking a real schema failure.
    #[serde(default)]
    stop_reason: Option<String>,
}

#[derive(Deserialize, Debug)]
struct AnthropicContent {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: String,
    /// The arguments of a `tool_use` block, which is how a schema'd
    /// request comes back. Anthropic has already parsed and validated
    /// this against `input_schema`, so it is a JSON value rather than a
    /// string that might not be one.
    #[serde(default)]
    input: Option<Value>,
}

#[derive(Deserialize, Debug, Default)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    /// Tokens billed at the cache-write rate. Present when a
    /// cache_control breakpoint was newly populated on this call.
    #[serde(default)]
    cache_creation_input_tokens: u64,
    /// Tokens served from a previously-populated cache breakpoint.
    /// Present on subsequent calls that hit the cache within its
    /// 5-minute TTL.
    #[serde(default)]
    cache_read_input_tokens: u64,
}

/// `relaxed` names what the model refused, so this reply was not produced
/// under those features.
fn decode_anthropic_response(
    payload: AnthropicResponseBody,
    request: &LlmRequest,
    relaxed: Features,
) -> Result<LlmResponse, LlmError> {
    // A SCHEMA'D REQUEST ANSWERS IN A `tool_use` BLOCK, and that block
    // wins over any prose beside it. Anthropic validated those arguments
    // against `input_schema` before sending them, so re-serialising the
    // value is the one path that cannot hand the caller a non-JSON first
    // byte.
    //
    // Thinking blocks stay ignored either way.
    let tool_payload = payload
        .content
        .iter()
        .find(|b| b.kind == "tool_use")
        .and_then(|b| b.input.as_ref())
        .map(|v| v.to_string());

    let mut content = String::new();
    if let Some(json_text) = tool_payload {
        content = json_text;
    } else {
        for block in &payload.content {
            if block.kind == "text" {
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&block.text);
            }
        }
        // A model that refused the forced call was free to answer in text,
        // and the tool it declined to use is what would have stripped the
        // packaging. A reply that is one fenced JSON document is unwrapped
        // here; anything else is passed on byte for byte, so whatever the
        // model actually wrote reaches the caller's schema validation.
        if relaxed.contains(Feature::SchemaEnforcement) && request.response_schema.is_some() {
            let unfenced = negotiation::unfence_json(&content).map(str::to_owned);
            if let Some(json_text) = unfenced {
                content = json_text;
            } else if serde_json::from_str::<Value>(&content).is_err() {
                tracing::warn!(
                    target: "brain_llm::anthropic",
                    model = %request.model,
                    "this model refuses a forced tool call and answered outside the response schema",
                );
            }
        }
    }
    let truncated = payload.stop_reason.as_deref() == Some("max_tokens");
    let model = if payload.model.is_empty() {
        request.model.clone()
    } else {
        payload.model.clone()
    };
    let resp = LlmResponse {
        content,
        tokens_in: payload.usage.input_tokens,
        tokens_out: payload.usage.output_tokens,
        cache_creation_input_tokens: payload.usage.cache_creation_input_tokens,
        cache_read_input_tokens: payload.usage.cache_read_input_tokens,
        cost_micro_usd: match ModelPricing::for_model(&model) {
            Some(pricing) => pricing.cost_micro_usd(
                payload.usage.input_tokens,
                payload.usage.output_tokens,
                payload.usage.cache_creation_input_tokens,
                payload.usage.cache_read_input_tokens,
            ),
            None => {
                tracing::warn!(target: "brain_llm::pricing", model = %model, tokens_in = payload.usage.input_tokens, tokens_out = payload.usage.output_tokens, "no published pricing for this model; token counts are recorded but its cost is reported as zero — add it to brain_llm::pricing::ModelPricing");
                0
            }
        },
        model_version: payload.model,
        truncated,
    };
    if resp.content.is_empty() {
        return Err(LlmError::EmptyContent {
            reason: "anthropic response had no tool_use arguments and no text-kind content blocks"
                .into(),
            billed: resp,
        });
    }
    Ok(resp)
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> u64 {
    headers
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .map(|secs| secs * 1000)
        .unwrap_or(0)
}

/// Cache hit ratio of an Anthropic response: cached reads divided by
/// total input tokens routed through the call (live + write + read).
/// Returns 0.0 when no input was billed at all (degenerate empty call).
/// Reported on every call's `log_call` line.
#[must_use]
pub fn cache_hit_ratio(resp: &LlmResponse) -> f64 {
    let total = resp.tokens_in + resp.cache_creation_input_tokens + resp.cache_read_input_tokens;
    if total == 0 {
        return 0.0;
    }
    resp.cache_read_input_tokens as f64 / total as f64
}

fn log_call(model: &str, resp: &LlmResponse) {
    tracing::info!(
        target: "brain_llm::anthropic",
        model = %model,
        input_tokens = resp.tokens_in,
        output_tokens = resp.tokens_out,
        cache_creation = resp.cache_creation_input_tokens,
        cache_read = resp.cache_read_input_tokens,
        cache_hit_ratio = cache_hit_ratio(resp),
        "anthropic call",
    );
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {

    /// A request with no schema must look exactly as it always did —
    /// no `tools`, no `tool_choice`. Most calls (judging, synthesis,
    /// free-form extraction) are schemaless and a stray tool field
    /// would change every one of them.
    #[test]
    fn a_schemaless_request_carries_no_tool_fields() {
        let req = LlmRequest::new("claude-haiku-4-5", "hello");
        let body = build_request_body(&req);
        assert!(body.tools.is_none());
        assert!(body.tool_choice.is_none());
        let wire = serde_json::to_value(&body).unwrap();
        assert!(
            wire.get("tools").is_none(),
            "tools must be omitted, got {wire}"
        );
        assert!(wire.get("tool_choice").is_none());
    }

    /// The whole point: a schema'd request must FORCE the tool, which
    /// is Anthropic's structured-output mechanism. Dropping the schema
    /// here is what left extraction relying on a sentence in the prompt.
    #[test]
    fn a_schema_is_sent_as_a_forced_tool() {
        let mut req = LlmRequest::new("claude-haiku-4-5", "hello");
        req.response_schema = Some(json!({
            "type": "object",
            "properties": { "entities": { "type": "array" } },
            "required": ["entities"],
        }));
        let wire = serde_json::to_value(build_request_body(&req)).unwrap();

        let tools = wire["tools"].as_array().expect("tools array");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], STRUCTURED_OUTPUT_TOOL);
        // The schema goes through verbatim; a rewritten schema would
        // validate something other than what the caller asked for.
        assert_eq!(
            tools[0]["input_schema"],
            *req.response_schema.as_ref().unwrap()
        );
        // `auto` would let the model answer in prose instead.
        assert_eq!(wire["tool_choice"]["type"], "tool");
        assert_eq!(wire["tool_choice"]["name"], STRUCTURED_OUTPUT_TOOL);
    }

    /// Anthropic validated the arguments against `input_schema` before
    /// sending them, so re-serialising that value is the only reading
    /// that cannot produce a non-JSON first byte.
    #[test]
    fn tool_use_arguments_become_the_response_content() {
        let payload = AnthropicResponseBody {
            model: "claude-haiku-4-5".into(),
            content: vec![AnthropicContent {
                kind: "tool_use".into(),
                text: String::new(),
                input: Some(json!({ "entities": ["Caroline"] })),
            }],
            usage: AnthropicUsage::default(),
            stop_reason: None,
        };
        let req = LlmRequest::new("claude-haiku-4-5", "x");
        let resp = decode_anthropic_response(payload, &req, Features::none()).expect("decodes");
        let parsed: serde_json::Value =
            serde_json::from_str(&resp.content).expect("content must be valid JSON");
        assert_eq!(parsed["entities"][0], "Caroline");
    }

    /// The failure this whole change exists to stop: a model that
    /// narrates around its answer. With a forced tool the prose arrives
    /// as a separate text block, and taking the text would hand serde a
    /// `H` at offset 0 — `expected value at line 1 column 1`.
    #[test]
    fn tool_arguments_win_over_prose_in_the_same_reply() {
        let payload = AnthropicResponseBody {
            model: "claude-haiku-4-5".into(),
            content: vec![
                AnthropicContent {
                    kind: "text".into(),
                    text: "Here is the extracted graph:".into(),
                    input: None,
                },
                AnthropicContent {
                    kind: "tool_use".into(),
                    text: String::new(),
                    input: Some(json!({ "entities": [] })),
                },
            ],
            usage: AnthropicUsage::default(),
            stop_reason: None,
        };
        let req = LlmRequest::new("claude-haiku-4-5", "x");
        let resp = decode_anthropic_response(payload, &req, Features::none()).expect("decodes");
        assert!(
            !resp.content.starts_with("Here is"),
            "prose must not win over tool arguments, got {}",
            resp.content
        );
        serde_json::from_str::<serde_json::Value>(&resp.content).expect("valid JSON");
    }
    use super::*;
    use crate::types::{LlmMessage, LlmRole};

    #[test]
    fn request_body_minimal_shape_no_system() {
        let req = LlmRequest::new("claude-haiku-4-5", "hello");
        let body = build_request_body(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"model\":\"claude-haiku-4-5\""));
        assert!(json.contains("\"max_tokens\":1024"));
        assert!(json.contains("\"role\":\"user\""));
        // No system blocks => field omitted entirely.
        assert!(!json.contains("\"system\""));
        // temperature 0.0 is skipped.
        assert!(!json.contains("\"temperature\""));
    }

    /// A 400 naming `temperature` is the one the retry exists for. Claude 5
    /// models answer exactly this when an explicit value is sent, and HyPE
    /// sends 0.3, so without the retry every HyPE generation on those models
    /// is lost and the memory is stored with no hypothetical questions.
    #[test]
    fn a_temperature_rejection_is_recognised() {
        let body = r#"{"type":"error","error":{"type":"invalid_request_error",
            "message":"`temperature` is deprecated for this model."}}"#;
        assert!(refused_features(body).contains(Feature::ExplicitTemperature));
        assert!(!refused_features(body).contains(Feature::SchemaEnforcement));
    }

    /// The refusal a reasoning model answers a forced tool call with, word for
    /// word. Without it the LLM extraction tier fails on every write, so a
    /// tenant on such a model gets entities and no statements or relations at
    /// all.
    #[test]
    fn a_forced_tool_choice_refusal_is_recognised() {
        let body = r#"{"type":"error","error":{"type":"invalid_request_error",
            "message":"tool_choice: type \"tool\" and \"any\" are not supported for this model."}}"#;
        assert!(refused_features(body).contains(Feature::SchemaEnforcement));
        assert!(!refused_features(body).contains(Feature::ExplicitTemperature));
    }

    /// Narrow on purpose: any other 400 must stay an error. Treating every
    /// invalid_request_error as a refusal would silently drop part of the
    /// caller's request and retry one that was wrong for another reason.
    #[test]
    fn an_unrelated_400_is_not_a_temperature_rejection() {
        for body in [
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: must be >= 1"}}"#,
            r#"{"type":"error","error":{"type":"not_found_error","message":"model: claude-nope"}}"#,
            // A fault in the tool's own schema that names a property
            // `temperature` is about the schema, not about the model.
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"tools.0.custom.input_schema.properties.temperature: invalid type"}}"#,
            r#"not json at all"#,
            r#"{}"#,
        ] {
            assert!(refused_features(body).is_empty(), "wrongly matched: {body}");
        }
    }

    #[test]
    fn request_body_includes_temperature_when_nonzero() {
        let mut req = LlmRequest::new("m", "u");
        req.temperature = 0.7;
        let body = build_request_body(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.contains("\"temperature\":0.7"));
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
        let body = build_request_body(&req);
        let json = serde_json::to_string(&body).unwrap();
        assert!(json.matches("\"role\":\"user\"").count() == 2);
        assert!(json.matches("\"role\":\"assistant\"").count() == 1);
    }

    #[test]
    fn build_system_array_marks_cached_blocks() {
        let blocks = vec![
            SystemBlock::cached("ROLE BLOCK"),
            SystemBlock::cached("SCHEMA BLOCK"),
            SystemBlock::live("PER-CALL BLOCK"),
        ];
        let arr = build_system_array(&blocks);
        let arr = arr.as_array().expect("array shape");
        assert_eq!(arr.len(), 3);
        // First two cached.
        for (i, expected_text) in [(0, "ROLE BLOCK"), (1, "SCHEMA BLOCK")] {
            assert_eq!(arr[i]["type"], "text");
            assert_eq!(arr[i]["text"], expected_text);
            assert_eq!(
                arr[i]["cache_control"]["type"], "ephemeral",
                "block {i} must declare ephemeral cache_control",
            );
        }
        // Third is live — no cache_control key at all.
        assert_eq!(arr[2]["type"], "text");
        assert_eq!(arr[2]["text"], "PER-CALL BLOCK");
        assert!(
            arr[2].get("cache_control").is_none(),
            "live block must not carry cache_control",
        );
    }

    #[test]
    fn build_system_array_single_block_uncached_falls_back_to_string() {
        let blocks = vec![SystemBlock::live("just a string")];
        let v = build_system_field(&blocks).expect("Some");
        // Single uncached block uses the clean string shape.
        assert_eq!(v, Value::String("just a string".into()));
    }

    #[test]
    fn build_system_field_returns_none_for_empty_blocks() {
        assert!(build_system_field(&[]).is_none());
    }

    #[test]
    fn build_system_field_single_cached_block_uses_array_form() {
        // A single block that wants caching MUST go through the array
        // form, otherwise the cache_control directive is unreachable.
        let v = build_system_field(&[SystemBlock::cached("role")]).expect("Some");
        let arr = v.as_array().expect("array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn request_body_emits_system_array_for_cached_blocks() {
        let req = LlmRequest {
            model: "claude-haiku-4-5".into(),
            system_blocks: vec![SystemBlock::cached("role"), SystemBlock::cached("schema")],
            messages: vec![LlmMessage {
                role: LlmRole::User,
                content: "u".into(),
            }],
            response_schema: None,
            temperature: 0.0,
            max_tokens: 256,
            timeout: std::time::Duration::from_secs(5),
        };
        let body = build_request_body(&req);
        // Serialise + reparse so we can inspect the system field
        // structurally (round-tripping via serde_json::Value here is
        // fine — there are no floats in this scope to lose precision
        // on).
        let v: Value = serde_json::from_str(&serde_json::to_string(&body).unwrap()).unwrap();
        let system = &v["system"];
        assert!(system.is_array(), "cached blocks => system must be array");
        assert_eq!(system.as_array().unwrap().len(), 2);
    }

    #[test]
    fn decode_response_joins_text_blocks_and_computes_cost() {
        let payload = AnthropicResponseBody {
            stop_reason: None,
            model: "claude-haiku-4-5-20240307".into(),
            content: vec![
                AnthropicContent {
                    kind: "text".into(),
                    text: "first line".into(),
                    input: None,
                },
                AnthropicContent {
                    kind: "text".into(),
                    text: "second line".into(),
                    input: None,
                },
            ],
            usage: AnthropicUsage {
                input_tokens: 100,
                output_tokens: 50,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            },
        };
        let req = LlmRequest::new("claude-haiku-4-5", "x");
        let resp = decode_anthropic_response(payload, &req, Features::none()).unwrap();
        assert_eq!(resp.content, "first line\nsecond line");
        assert_eq!(resp.tokens_in, 100);
        assert_eq!(resp.tokens_out, 50);
        assert_eq!(resp.cache_creation_input_tokens, 0);
        assert_eq!(resp.cache_read_input_tokens, 0);
        // (100 * 1000 + 50 * 5000) nano / 1000 = 350 micro-USD.
        assert_eq!(resp.cost_micro_usd, 350);
        assert_eq!(resp.model_version, "claude-haiku-4-5-20240307");
    }

    #[test]
    fn parse_response_extracts_cache_token_counts() {
        // First-call shape: cache_creation populated, cache_read zero.
        let raw = r#"{
            "model": "claude-haiku-4-5-20240307",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_creation_input_tokens": 1500,
                "cache_read_input_tokens": 0
            }
        }"#;
        let payload: AnthropicResponseBody = serde_json::from_str(raw).unwrap();
        let req = LlmRequest::new("claude-haiku-4-5", "x");
        let resp = decode_anthropic_response(payload, &req, Features::none()).unwrap();
        assert_eq!(resp.cache_creation_input_tokens, 1500);
        assert_eq!(resp.cache_read_input_tokens, 0);
        // (100*1000 + 50*5000 + 1500*1250) nano
        //  = 100_000 + 250_000 + 1_875_000 = 2_225_000 nano = 2225 micro-USD.
        assert_eq!(resp.cost_micro_usd, 2225);

        // Subsequent-call shape: cache_read populated, no creation.
        let raw2 = r#"{
            "model": "claude-haiku-4-5-20240307",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 1500
            }
        }"#;
        let payload2: AnthropicResponseBody = serde_json::from_str(raw2).unwrap();
        let resp2 = decode_anthropic_response(payload2, &req, Features::none()).unwrap();
        assert_eq!(resp2.cache_creation_input_tokens, 0);
        assert_eq!(resp2.cache_read_input_tokens, 1500);
        // (100*1000 + 50*5000 + 1500*100) nano
        //  = 100_000 + 250_000 + 150_000 = 500_000 nano = 500 micro-USD. A cache
        //  read costs a tenth of the live input rate, so the same 1500 tokens
        //  that cost 1875 micro-USD to write cost 150 to read back.
        assert_eq!(resp2.cost_micro_usd, 500);
    }

    #[test]
    fn parse_response_defaults_cache_counts_when_field_missing() {
        // Older models / non-cached calls omit the cache fields.
        let raw = r#"{
            "model": "m",
            "content": [{"type": "text", "text": "hi"}],
            "usage": {"input_tokens": 1, "output_tokens": 1}
        }"#;
        let payload: AnthropicResponseBody = serde_json::from_str(raw).unwrap();
        let req = LlmRequest::new("m", "x");
        let resp = decode_anthropic_response(payload, &req, Features::none()).unwrap();
        assert_eq!(resp.cache_creation_input_tokens, 0);
        assert_eq!(resp.cache_read_input_tokens, 0);
    }

    #[test]
    fn decode_response_skips_non_text_blocks() {
        let payload = AnthropicResponseBody {
            stop_reason: None,
            model: "m".into(),
            content: vec![
                AnthropicContent {
                    kind: "tool_use".into(),
                    text: String::new(),
                    input: None,
                },
                AnthropicContent {
                    kind: "text".into(),
                    text: "real content".into(),
                    input: None,
                },
            ],
            usage: AnthropicUsage {
                input_tokens: 1,
                output_tokens: 1,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            },
        };
        let req = LlmRequest::new("m", "x");
        let resp = decode_anthropic_response(payload, &req, Features::none()).unwrap();
        assert_eq!(resp.content, "real content");
    }

    #[test]
    fn decode_response_errors_when_no_text_blocks() {
        let payload = AnthropicResponseBody {
            stop_reason: None,
            model: "m".into(),
            content: vec![AnthropicContent {
                kind: "tool_use".into(),
                text: String::new(),
                input: None,
            }],
            usage: AnthropicUsage::default(),
        };
        let req = LlmRequest::new("m", "x");
        let err = decode_anthropic_response(payload, &req, Features::none()).unwrap_err();
        match err {
            LlmError::EmptyContent { billed, .. } => {
                assert_eq!(billed.cost_micro_usd, 0);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    /// A non-text-only response carries the provider usage for spend recording.
    #[test]
    fn non_text_only_response_carries_billed_cost() {
        let payload = AnthropicResponseBody {
            stop_reason: None,
            model: "claude-haiku-4-5".into(),
            content: vec![AnthropicContent {
                kind: "thinking".into(),
                text: String::new(),
                input: None,
            }],
            usage: AnthropicUsage {
                input_tokens: 100,
                output_tokens: 10,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            },
        };
        let err = decode_anthropic_response(
            payload,
            &LlmRequest::new("claude-haiku-4-5", "x"),
            Features::none(),
        )
        .unwrap_err();
        match err {
            LlmError::EmptyContent { billed, .. } => assert_eq!(billed.cost_micro_usd, 150), // (100*1000 + 10*5000) / 1000 = 150 micro-USD.
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn cache_hit_ratio_handles_zero_total() {
        let mut r = LlmResponse {
            truncated: false,
            content: "x".into(),
            tokens_in: 0,
            tokens_out: 0,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: 0,
            cost_micro_usd: 0,
            model_version: "m".into(),
        };
        assert_eq!(cache_hit_ratio(&r), 0.0);

        r.cache_read_input_tokens = 700;
        r.cache_creation_input_tokens = 200;
        r.tokens_in = 100;
        // 700 / (100 + 200 + 700) = 0.7
        assert!((cache_hit_ratio(&r) - 0.7).abs() < 1e-9);
    }

    #[test]
    fn parse_retry_after_returns_zero_when_absent() {
        let headers = reqwest::header::HeaderMap::new();
        assert_eq!(parse_retry_after(&headers), 0);
    }

    #[test]
    fn parse_retry_after_converts_seconds_to_ms() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "5".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), 5_000);
    }

    #[test]
    fn parse_retry_after_zero_on_unparseable_value() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "retry-after",
            "Wed, 21 Oct 2026 07:28:00 GMT".parse().unwrap(),
        );
        assert_eq!(parse_retry_after(&headers), 0);
    }

    /// A namespace whose registered endpoint names the cloud metadata address
    /// is refused before a connection is attempted, and the call is terminal:
    /// the same endpoint is named on every retry.
    #[tokio::test]
    async fn an_endpoint_naming_cloud_metadata_is_refused() {
        let client = AnthropicClient::with_endpoint(
            "claude-haiku-4-5",
            "sk-supersecret-value",
            "http://169.254.169.254",
        );
        let request = LlmRequest {
            model: "claude-haiku-4-5".into(),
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
    /// A schemaless request at the default temperature asks for nothing a
    /// model can refuse, so a 400 on one is never negotiated away.
    #[test]
    fn a_schemaless_default_request_asks_for_nothing_negotiable() {
        let body = build_request_body(&LlmRequest::new("claude-haiku-4-5", "hello"));
        assert!(body.requested().is_empty());
    }

    /// Dropping a forced tool choice leaves the tool and its schema on the
    /// request and removes only the requirement to call it, so the model is
    /// still shown exactly what to fill in.
    #[test]
    fn relaxing_schema_enforcement_keeps_the_tool_and_its_schema() {
        let mut req = LlmRequest::new("claude-haiku-4-5", "hello");
        req.response_schema = Some(json!({"type": "object"}));
        let mut body = build_request_body(&req);
        assert!(body.requested().contains(Feature::SchemaEnforcement));

        body.relax(Features::of(Feature::SchemaEnforcement));

        assert!(
            !body.requested().contains(Feature::SchemaEnforcement),
            "a relaxed body must not ask for the feature again",
        );
        let wire = serde_json::to_value(&body).unwrap();
        assert_eq!(wire["tool_choice"]["type"], "auto");
        assert!(wire["tool_choice"].get("name").is_none());
        assert_eq!(
            wire["tools"][0]["input_schema"],
            *req.response_schema.as_ref().unwrap(),
            "the schema must survive the degradation",
        );
    }

    /// Dropping an explicit temperature omits the field, which is what makes
    /// the model's own default apply.
    #[test]
    fn relaxing_the_temperature_omits_the_field() {
        let mut req = LlmRequest::new("claude-haiku-4-5", "hello");
        req.temperature = 0.3;
        let mut body = build_request_body(&req);
        assert!(body.requested().contains(Feature::ExplicitTemperature));

        body.relax(Features::of(Feature::ExplicitTemperature));

        assert!(!body.requested().contains(Feature::ExplicitTemperature));
        let wire = serde_json::to_value(&body).unwrap();
        assert!(wire.get("temperature").is_none(), "got {wire}");
    }

    fn text_reply(text: &str) -> AnthropicResponseBody {
        AnthropicResponseBody {
            model: "claude-haiku-4-5".into(),
            content: vec![AnthropicContent {
                kind: "text".into(),
                text: text.into(),
                input: None,
            }],
            usage: AnthropicUsage::default(),
            stop_reason: None,
        }
    }

    fn schema_request() -> LlmRequest {
        let mut req = LlmRequest::new("claude-haiku-4-5", "x");
        req.response_schema = Some(json!({"type": "object"}));
        req
    }

    /// A model that was not required to call the tool answers in text, and a
    /// fenced JSON document is the packaging the tool itself would have taken
    /// off.
    #[test]
    fn a_degraded_reply_that_is_fenced_json_is_unwrapped() {
        let resp = decode_anthropic_response(
            text_reply("```json\n{\"entities\":[\"Caroline\"]}\n```"),
            &schema_request(),
            Features::of(Feature::SchemaEnforcement),
        )
        .expect("decodes");
        let parsed: Value =
            serde_json::from_str(&resp.content).expect("content must be valid JSON");
        assert_eq!(parsed["entities"][0], "Caroline");
    }

    /// Prose on the degraded path reaches the caller exactly as the model
    /// wrote it. Every schema'd reply is validated by its caller, so an
    /// unusable answer fails there against the real bytes rather than being
    /// turned into an empty extraction here.
    #[test]
    fn a_degraded_reply_that_is_prose_is_passed_through_unchanged() {
        let resp = decode_anthropic_response(
            text_reply("I'm sorry, I can't help with that."),
            &schema_request(),
            Features::of(Feature::SchemaEnforcement),
        )
        .expect("decodes");
        assert_eq!(resp.content, "I'm sorry, I can't help with that.");
    }

    /// A reply holding neither tool arguments nor text is empty whether or not
    /// the forced call was dropped, and an empty billed call stays an error
    /// carrying its cost.
    #[test]
    fn a_degraded_reply_with_nothing_in_it_is_still_an_error() {
        let payload = AnthropicResponseBody {
            model: "claude-haiku-4-5".into(),
            content: vec![AnthropicContent {
                kind: "thinking".into(),
                text: String::new(),
                input: None,
            }],
            usage: AnthropicUsage::default(),
            stop_reason: None,
        };
        let err = decode_anthropic_response(
            payload,
            &schema_request(),
            Features::of(Feature::SchemaEnforcement),
        )
        .unwrap_err();
        assert!(matches!(err, LlmError::EmptyContent { .. }), "{err:?}");
    }

    /// The tool stays on a degraded request, so a model that calls it anyway
    /// is answered from its arguments.
    #[test]
    fn a_degraded_reply_that_still_calls_the_tool_uses_its_arguments() {
        let payload = AnthropicResponseBody {
            model: "claude-haiku-4-5".into(),
            content: vec![AnthropicContent {
                kind: "tool_use".into(),
                text: String::new(),
                input: Some(json!({ "entities": [] })),
            }],
            usage: AnthropicUsage::default(),
            stop_reason: None,
        };
        let resp = decode_anthropic_response(
            payload,
            &schema_request(),
            Features::of(Feature::SchemaEnforcement),
        )
        .expect("decodes");
        assert_eq!(resp.content, "{\"entities\":[]}");
    }

    /// A fence in a reply the provider DID hold to the schema is content, not
    /// packaging: nothing was given up, so nothing is rewritten.
    #[test]
    fn an_undegraded_text_reply_is_never_rewritten() {
        let resp = decode_anthropic_response(
            text_reply("```json\n{\"a\":1}\n```"),
            &schema_request(),
            Features::none(),
        )
        .expect("decodes");
        assert_eq!(resp.content, "```json\n{\"a\":1}\n```");
    }

    /// A client built over a caller-owned transport carries that transport, so
    /// the sockets it keeps warm are the pool's and not its own.
    #[test]
    fn a_client_built_over_a_transport_refuses_an_empty_key() {
        let http = crate::egress::pooled_client(4);
        assert!(
            AnthropicClient::over(
                http.clone(),
                "claude-haiku-4-5",
                "",
                "https://llm.acme.example/v1"
            )
            .is_none(),
            "an empty key is not a credential"
        );
        let built = AnthropicClient::over(
            http,
            "claude-haiku-4-5",
            "sk-tenant",
            "https://llm.acme.example/v1",
        )
        .expect("a non-empty key builds");
        assert_eq!(built.model(), "claude-haiku-4-5");
    }
}

/// Negotiation driven end to end against a messages endpoint on the loopback
/// that refuses a forced tool choice the way the provider does. Nothing here
/// leaves the machine and no provider is contacted.
#[cfg(test)]
mod negotiation_over_the_wire {
    use super::*;
    use std::convert::Infallible;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use http_body_util::{BodyExt, Full, StreamBody};
    use hyper::body::{Bytes, Frame, Incoming};
    use hyper::service::service_fn;
    use hyper::{Request, Response};
    use hyper_util::rt::TokioIo;

    /// Word for word what a reasoning model answers a forced tool choice with.
    const REFUSAL: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"tool_choice: type \"tool\" and \"any\" are not supported for this model."}}"#;

    /// The degraded answer: a text block holding the schema in a fence, which
    /// is what a model free to answer in prose typically sends.
    const ANSWER: &str = r#"{"model":"m","content":[{"type":"text","text":"```json\n{\"entities\":[]}\n```"}],"usage":{"input_tokens":1,"output_tokens":1},"stop_reason":"end_turn"}"#;

    /// Refuses any request that forces the tool and answers everything else,
    /// recording each request body it was sent.
    async fn a_model_that_refuses_forced_tool_calls(
        attempt_delay: Duration,
        body_delay: Duration,
    ) -> (String, Arc<Mutex<Vec<Value>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let addr = listener.local_addr().expect("the bound address");
        let seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let server_seen = Arc::clone(&seen);
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let conn_seen = Arc::clone(&server_seen);
                tokio::spawn(async move {
                    let service = service_fn(move |request: Request<Incoming>| {
                        let request_seen = Arc::clone(&conn_seen);
                        async move {
                            let bytes = request
                                .into_body()
                                .collect()
                                .await
                                .expect("a request body")
                                .to_bytes();
                            let body: Value =
                                serde_json::from_slice(&bytes).expect("a JSON request body");
                            let forced = body["tool_choice"]["type"] == "tool";
                            request_seen.lock().expect("the request log").push(body);
                            if !attempt_delay.is_zero() {
                                tokio::time::sleep(attempt_delay).await;
                            }
                            let response = if forced {
                                let body = Full::new(Bytes::from_static(REFUSAL.as_bytes()));
                                Response::builder().status(400).body(body.boxed_unsync())
                            } else if body_delay.is_zero() {
                                let body = Full::new(Bytes::from_static(ANSWER.as_bytes()));
                                Response::builder().status(200).body(body.boxed_unsync())
                            } else {
                                let chunks =
                                    futures_lite::stream::unfold(0, move |chunk| async move {
                                        let bytes = match chunk {
                                            0 => &ANSWER.as_bytes()[..1],
                                            1 => {
                                                tokio::time::sleep(body_delay).await;
                                                &ANSWER.as_bytes()[1..]
                                            }
                                            _ => return None,
                                        };
                                        let frame = Frame::data(Bytes::from_static(bytes));
                                        Some((Ok::<_, Infallible>(frame), chunk + 1))
                                    });
                                Response::builder()
                                    .status(200)
                                    .body(StreamBody::new(chunks).boxed_unsync())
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
        (format!("http://{addr}"), seen)
    }

    fn extraction_request(model: &str) -> LlmRequest {
        let mut request = LlmRequest::new(model, "extract this");
        request.response_schema = Some(json!({
            "type": "object",
            "properties": { "entities": { "type": "array" } },
            "required": ["entities"],
        }));
        request
    }

    #[tokio::test]
    async fn a_stalled_response_body_times_out() {
        let (base, seen) =
            a_model_that_refuses_forced_tool_calls(Duration::ZERO, Duration::from_secs(3)).await;
        let model = "claude-stalls-body";
        let client = AnthropicClient::with_endpoint(model, "sk-test", base);
        let mut request = LlmRequest::new(model, "hello");
        let budget = Duration::from_millis(500);
        request.timeout = budget;

        let started = Instant::now();
        let result = client.complete(request).await;

        assert!(matches!(result, Err(LlmError::Timeout)), "{result:?}");
        assert!(started.elapsed() < budget + Duration::from_millis(500));
        assert_eq!(seen.lock().expect("the request log").len(), 1);
    }

    #[tokio::test]
    async fn a_negotiation_resend_shares_the_original_deadline() {
        let (base, seen) =
            a_model_that_refuses_forced_tool_calls(Duration::from_millis(400), Duration::ZERO)
                .await;
        let model = "claude-slow-negotiation";
        let client = AnthropicClient::with_endpoint(model, "sk-test", base);
        let mut request = extraction_request(model);
        let budget = Duration::from_millis(700);
        request.timeout = budget;

        let started = Instant::now();
        let result = client.complete(request).await;

        assert!(matches!(result, Err(LlmError::Timeout)), "{result:?}");
        assert!(started.elapsed() < budget + Duration::from_millis(500));
        let requests = seen.lock().expect("the request log");
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0]["tool_choice"]["type"], "tool");
        assert_eq!(requests[1]["tool_choice"]["type"], "auto");
    }

    /// The failure this exists to end: a model that refuses a forced tool call
    /// used to fail every schema'd write outright, leaving a tenant with
    /// entities and no statements or relations at all.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_model_refusing_a_forced_tool_call_still_answers_the_schema() {
        let (base, seen) =
            a_model_that_refuses_forced_tool_calls(Duration::ZERO, Duration::ZERO).await;
        let model = "claude-refuses-forced-tools-a";
        let client = AnthropicClient::with_endpoint(model, "sk-test", base);

        let resp = client
            .complete(extraction_request(model))
            .await
            .expect("the degraded call answered");

        assert_eq!(resp.content, "{\"entities\":[]}");
        let requests = seen.lock().expect("the request log").clone();
        assert_eq!(requests.len(), 2, "one refusal, one answer: {requests:?}");
        assert_eq!(requests[0]["tool_choice"]["type"], "tool");
        assert_eq!(requests[1]["tool_choice"]["type"], "auto");
        assert_eq!(
            requests[1]["tools"][0]["name"], STRUCTURED_OUTPUT_TOOL,
            "the schema must still be on the degraded request",
        );
    }

    /// Extraction is the heaviest LLM caller here, so a refusal that cost a
    /// round trip on every write would double the write path's provider
    /// traffic. It is bought once for the life of the process.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_remembered_refusal_costs_the_next_write_nothing() {
        let (base, seen) =
            a_model_that_refuses_forced_tool_calls(Duration::ZERO, Duration::ZERO).await;
        let model = "claude-refuses-forced-tools-b";
        let client = AnthropicClient::with_endpoint(model, "sk-test", base);

        client
            .complete(extraction_request(model))
            .await
            .expect("the first write answered");
        client
            .complete(extraction_request(model))
            .await
            .expect("the second write answered");

        let requests = seen.lock().expect("the request log").clone();
        assert_eq!(
            requests.len(),
            3,
            "the refusal is paid once, not per call: {requests:?}",
        );
        assert_eq!(
            requests[2]["tool_choice"]["type"], "auto",
            "the second write must not re-ask for what the model refused",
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
        let client = AnthropicClient::over(
            crate::egress::pooled_client(4),
            "claude-haiku-4-5",
            "sk-tenant",
            "https://llm.acme.example/v1",
        )
        .expect("a non-empty key");
        assert_eq!(client.base_url, "https://llm.acme.example/v1");
        assert!(
            !client.base_url.contains("api.anthropic.com"),
            "no vendor host may be substituted for the one the row names"
        );
    }

    #[test]
    fn an_empty_key_yields_no_client_whatever_host_it_names() {
        assert!(AnthropicClient::over(
            crate::egress::pooled_client(4),
            "claude-haiku-4-5",
            "",
            "https://llm.acme.example/v1",
        )
        .is_none());
    }

    /// A row naming the public endpoint is reached one version segment deep.
    /// The registered `base_url` already carries `/v1`, so a second one would
    /// be a 404 reported back to the tenant as a model problem.
    #[test]
    fn a_versioned_base_is_reached_one_version_deep() {
        let client = AnthropicClient::over(
            crate::egress::pooled_client(4),
            "claude-haiku-4-5",
            "sk-tenant",
            "https://api.anthropic.com/v1",
        )
        .expect("a non-empty key");
        assert_eq!(
            client.messages_url(),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            client.messages_url().matches("/v1").count(),
            1,
            "the version segment belongs to the row, not to this client"
        );
    }

    /// A deployment prefix is appended to whole: the row names every path
    /// component before the request path, and no vendor layout is assumed.
    #[test]
    fn a_deployment_prefix_is_kept_whole() {
        let client = AnthropicClient::over(
            crate::egress::pooled_client(4),
            "claude-haiku-4-5",
            "sk-tenant",
            "https://gateway.acme.example/anthropic/v1",
        )
        .expect("a non-empty key");
        assert_eq!(
            client.messages_url(),
            "https://gateway.acme.example/anthropic/v1/messages"
        );
    }
}
