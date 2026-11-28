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

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::client::{model_id_hash, LlmClient, LlmFuture};
use crate::error::LlmError;
use crate::pricing::ModelPricing;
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
        }
    }

    /// The endpoint one completion is sent to.
    ///
    /// `base_url` carries the version segment the registered row named, so
    /// only the request path is appended here.
    fn messages_url(&self) -> String {
        format!("{}/messages", self.base_url)
    }
}

/// One POST to the messages endpoint. Separate so the temperature retry in
/// `complete` sends a request identical to the first but for that field.
async fn send_messages(
    http: &reqwest::Client,
    url: &str,
    api_key: &str,
    body: &AnthropicRequestBody,
    timeout: std::time::Duration,
) -> Result<reqwest::Response, LlmError> {
    tokio::time::timeout(
        timeout,
        http.post(url)
            .header("x-api-key", api_key)
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .json(body)
            .send(),
    )
    .await
    .map_err(|_| LlmError::Timeout)?
    .map_err(LlmError::from)
}

/// Does this 400 say the model refuses an explicit `temperature`?
///
/// Anthropic reports it as an `invalid_request_error` naming the field in
/// prose; there is no machine-readable parameter code to key on, so the
/// message is matched. Narrow on purpose: a 400 that is not about temperature
/// must stay an error rather than silently losing the caller's setting.
fn rejects_temperature(body: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(body).is_ok_and(|v| {
        let err = &v["error"];
        err["type"] == "invalid_request_error"
            && err["message"]
                .as_str()
                .is_some_and(|m| m.contains("temperature"))
    })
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
        // Weighed before the request is consumed below; the guard lives
        // inside the async block so occupancy spans the whole round trip
        // and is released even if the call is cancelled.
        let weight = crate::inflight::request_bytes(&request);
        let body = build_request_body(&request);
        let timeout = request.timeout;

        Box::pin(async move {
            // Admitted by BYTES against the machine's budget, not by a count.
            // Parking here is what backpressure looks like: the durable queue
            // keeps the work, so this defers a call rather than losing it.
            let _admitted = crate::admission::global().admit_bytes(weight).await;
            if api_key.is_empty() {
                return Err(LlmError::Auth {
                    provider: crate::router::PROVIDER_ANTHROPIC,
                });
            }

            // An endpoint written as a literal address never reaches a
            // resolver, so the URL carries the only chance to refuse one.
            if let Err(denied) = crate::egress::global().check_url(&url) {
                return Err(LlmError::EgressRefused {
                    provider: crate::router::PROVIDER_ANTHROPIC,
                    detail: denied.to_string(),
                });
            }

            // Every line below runs on the provider runtime, not on the
            // caller's executor, which is a glommio shard thread with no Tokio
            // reactor. See `providers::runtime`.
            run_on_provider_runtime(
                async move {
                    let mut body = body;
                    let mut resp = send_messages(&http, &url, &api_key, &body, timeout).await?;

                    // Newer models accept only their default temperature and
                    // reject an explicit one with a 400. Retry once without the
                    // field rather than fail the call: the caller's temperature
                    // is a preference, and for HyPE -- which is mandatory and
                    // always-on -- losing the whole generation over a sampling
                    // nudge is the wrong trade.
                    //
                    // Dropping it is expressible because `temperature` is
                    // skipped when zero, which is also why every caller that
                    // leaves it at the default already works on these models.
                    if resp.status() == 400 && body.temperature != 0.0 {
                        let detail = resp.text().await.unwrap_or_default();
                        if rejects_temperature(&detail) {
                            tracing::debug!(
                                target: "brain_llm::anthropic",
                                model = %body.model,
                                "model rejected an explicit temperature; retrying with its default",
                            );
                            body.temperature = 0.0;
                            resp = send_messages(&http, &url, &api_key, &body, timeout).await?;
                        } else {
                            return Err(LlmError::ProviderError {
                                status: 400,
                                message: detail,
                            });
                        }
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

                    let response = decode_anthropic_response(payload, &request)?;
                    log_call(&model, &response);
                    Ok(response)
                },
                || LlmError::ProviderRuntimeUnavailable,
                |e| LlmError::RequestTaskFailed {
                    reason: format!("anthropic completion task failed: {e}"),
                },
            )
            .await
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
    // Anthropic's structured-output mechanism.
    //
    // This field used to be dropped on the floor here while the OpenAI
    // client honoured it (`response_format: json_schema, strict: true`),
    // so `LlmRequest::response_schema` meant "guaranteed JSON" on one
    // provider and "nothing at all" on the other — and its doc comment
    // promised the former for both. The visible cost was extraction
    // failing with `expected value at line 1 column 1`: with no schema on
    // the wire, the only thing asking for JSON was a sentence in the
    // prompt, and a model that answered with a preamble or a fence
    // produced a reply whose first byte could not start a JSON value.
    // `tool_choice` makes the model fill the schema instead of writing
    // prose about it.
    let (tools, tool_choice) = match &req.response_schema {
        Some(schema) => (
            Some(vec![AnthropicToolWire {
                name: STRUCTURED_OUTPUT_TOOL,
                description: "Return the result as arguments to this tool.",
                input_schema: schema.clone(),
            }]),
            Some(json!({ "type": "tool", "name": STRUCTURED_OUTPUT_TOOL })),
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
    tool_choice: Option<Value>,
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

fn decode_anthropic_response(
    payload: AnthropicResponseBody,
    request: &LlmRequest,
) -> Result<LlmResponse, LlmError> {
    // A SCHEMA'D REQUEST ANSWERS IN A `tool_use` BLOCK, and that block
    // wins over any prose beside it. Anthropic validated those arguments
    // against `input_schema` before sending them, so re-serialising the
    // value is the one path that cannot hand the caller a non-JSON first
    // byte. Ignoring it — which is what this did — was why a schema'd
    // call still had to hope the model wrote bare JSON in a text block.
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
        let resp = decode_anthropic_response(payload, &req).expect("decodes");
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
        let resp = decode_anthropic_response(payload, &req).expect("decodes");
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
        assert!(rejects_temperature(body));
    }

    /// Narrow on purpose: any other 400 must stay an error. Treating every
    /// invalid_request_error as a temperature problem would silently drop the
    /// caller's setting and retry a request that was wrong for another reason.
    #[test]
    fn an_unrelated_400_is_not_a_temperature_rejection() {
        for body in [
            r#"{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: must be >= 1"}}"#,
            r#"{"type":"error","error":{"type":"not_found_error","message":"model: claude-nope"}}"#,
            r#"not json at all"#,
            r#"{}"#,
        ] {
            assert!(!rejects_temperature(body), "wrongly matched: {body}");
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
        let resp = decode_anthropic_response(payload, &req).unwrap();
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
        let resp = decode_anthropic_response(payload, &req).unwrap();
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
        let resp2 = decode_anthropic_response(payload2, &req).unwrap();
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
        let resp = decode_anthropic_response(payload, &req).unwrap();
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
        let resp = decode_anthropic_response(payload, &req).unwrap();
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
        let err = decode_anthropic_response(payload, &req).unwrap_err();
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
        let err = decode_anthropic_response(payload, &LlmRequest::new("claude-haiku-4-5", "x"))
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
