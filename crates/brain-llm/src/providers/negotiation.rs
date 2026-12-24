//! What a model will accept, learned from what it refuses.
//!
//! A completion goes out in the best shape Brain can use: the caller's
//! sampling temperature, and the provider holding the reply to the caller's
//! response schema. A model is free to refuse either outright, and answers
//! `400` naming the one it will not take. That feature alone is then dropped
//! and the call is sent again — every other part of the request is unchanged,
//! so a refusal costs a round trip and never the call.
//!
//! A refusal is remembered against the endpoint and the model id for the life
//! of the process. Later calls to that model ask only for what it has not
//! already refused, so the write path pays the wasted round trip once rather
//! than on every memory.
//!
//! A `400` naming nothing the request asked for is not a refusal. It is
//! returned to the caller as a provider error carrying the provider's own
//! body, so a malformed request keeps its real diagnosis.
//!
//! Nothing here knows one provider from another: a provider supplies how its
//! body is sent, how its body stops asking for a feature, and which features
//! one of its `400` bodies names.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::OnceLock;

use brain_core::wire_field_caps::FREE_FORM_TEXT_MAX_BYTES;
use parking_lot::RwLock;

use crate::error::LlmError;

/// The most bytes one source byte occupies inside a JSON string: a control
/// character must be written as the six-byte escape `\u00XX` (RFC 8259 §7,
/// <https://www.rfc-editor.org/rfc/rfc8259#section-7>). Every other escape,
/// and a code point written as `\uXXXX` or a surrogate pair, takes at most six
/// bytes per byte of its UTF-8 form.
pub const JSON_STRING_ESCAPE_MAX_EXPANSION: usize = 6;

/// Maximum bytes read from a provider error envelope by default.
///
/// What Brain takes from an error envelope is its diagnostic, relayed to the
/// caller under the wire spec's free-form text cap (§16.9.1,
/// [`FREE_FORM_TEXT_MAX_BYTES`]). The envelope carries that message as a JSON
/// string, so the message alone may occupy the cap times
/// [`JSON_STRING_ESCAPE_MAX_EXPANSION`]. The envelope's other members are
/// machine identifiers (an error `type`, `code` or `param`) and its structure,
/// budgeted together at one more free-form text cap. A body larger than this
/// cannot be an envelope Brain would relay in full, and is not read.
pub const MAX_ERROR_BODY_BYTES: usize =
    FREE_FORM_TEXT_MAX_BYTES * (JSON_STRING_ESCAPE_MAX_EXPANSION + 1);

/// A request feature a model may refuse.
///
/// Each is something the request asks the provider to do that a model can
/// reject outright and that Brain can proceed without. Dropping one changes
/// what the provider guarantees about the answer, never what was asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Feature {
    /// An explicit sampling `temperature`. A model that refuses it serves
    /// only its own default, and the call runs at that default with the
    /// field omitted.
    ExplicitTemperature,
    /// The provider holding the reply to the request's response schema —
    /// OpenAI's `json_schema` response format.
    /// A model that refuses it still answers, and is still shown the schema
    /// where the provider carries one, but is free to answer in prose: the
    /// caller's own validation is then the only thing holding the reply to
    /// its shape.
    SchemaEnforcement,
    /// An explicit reasoning effort. When refused, the provider uses its own
    /// default effort.
    ReasoningEffort,
}

impl Feature {
    /// Every negotiable feature. Its length also bounds how many refusals one
    /// call will absorb before the next `400` is reported as it stands.
    pub const ALL: [Self; 3] = [
        Self::ExplicitTemperature,
        Self::SchemaEnforcement,
        Self::ReasoningEffort,
    ];

    const fn bit(self) -> u8 {
        match self {
            Self::ExplicitTemperature => 1,
            Self::SchemaEnforcement => 2,
            Self::ReasoningEffort => 4,
        }
    }

    /// Name this feature is reported under in logs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ExplicitTemperature => "explicit_temperature",
            Self::SchemaEnforcement => "schema_enforcement",
            Self::ReasoningEffort => "reasoning_effort",
        }
    }
}

/// A set of [`Feature`]s — what a request asks for, what a model refused, or
/// what one call gave up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Features(u8);

impl Features {
    /// The empty set: a request asking for nothing negotiable, or a refusal
    /// naming nothing.
    #[must_use]
    pub const fn none() -> Self {
        Self(0)
    }

    /// The set holding exactly `feature`.
    #[must_use]
    pub const fn of(feature: Feature) -> Self {
        Self(feature.bit())
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn contains(self, feature: Feature) -> bool {
        self.0 & feature.bit() != 0
    }

    /// This set with `feature` added.
    #[must_use]
    pub const fn with(self, feature: Feature) -> Self {
        Self(self.0 | feature.bit())
    }

    /// Everything in either set.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Everything in both sets. A refusal is acted on only where it names
    /// something the request actually asked for.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}

impl fmt::Display for Features {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }
        let mut first = true;
        for feature in Feature::ALL {
            if self.contains(feature) {
                if !first {
                    f.write_str("+")?;
                }
                f.write_str(feature.name())?;
                first = false;
            }
        }
        Ok(())
    }
}

/// Features a model has refused, keyed by the endpoint it was asked at and the
/// model id.
///
/// A refusal holds for the life of the process: a model that will not take a
/// forced tool call will not take one on the next write either. A bounded
/// memo keeps existing entries and stops recording new models at capacity.
///
/// The endpoint is part of the key because a model id names no one model: two
/// tenants can register different servers that answer to `gpt-4.1-mini`, and
/// what one server refuses says nothing about the other.
#[derive(Debug)]
pub struct RefusalMemo {
    refused: RwLock<RefusedModels>,
    capacity: usize,
}

#[derive(Debug, Default)]
struct RefusedModels {
    by_endpoint: HashMap<String, HashMap<String, Features>>,
    count: usize,
}

impl Default for RefusalMemo {
    fn default() -> Self {
        Self::bounded(usize::MAX)
    }
}

impl RefusalMemo {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn bounded(capacity: usize) -> Self {
        Self {
            refused: RwLock::default(),
            capacity,
        }
    }

    /// What this model has already refused. Empty for a model never called,
    /// which is the optimistic case: everything is asked for.
    #[must_use]
    pub fn refused(&self, endpoint: &str, model: &str) -> Features {
        self.refused
            .read()
            .by_endpoint
            .get(endpoint)
            .and_then(|models| models.get(model))
            .copied()
            .unwrap_or_default()
    }

    /// Record that this model refused `features`, in addition to whatever it
    /// had already refused.
    pub fn record(&self, endpoint: &str, model: &str, features: Features) {
        if features.is_empty() {
            return;
        }
        let mut refused = self.refused.write();
        if let Some(entry) = refused
            .by_endpoint
            .get_mut(endpoint)
            .and_then(|models| models.get_mut(model))
        {
            *entry = entry.union(features);
            return;
        }
        if refused.count == self.capacity {
            return;
        }
        refused
            .by_endpoint
            .entry(endpoint.to_owned())
            .or_default()
            .insert(model.to_owned(), features);
        refused.count += 1;
    }
}

static MEMO: OnceLock<RefusalMemo> = OnceLock::new();

/// The refusals this process has learned, shared by every client.
///
/// A model's limits are the server's, not the caller's, so one tenant's wasted
/// round trip spares every other call to the same endpoint and model. It never
/// reaches a different endpoint.
pub fn memo() -> &'static RefusalMemo {
    MEMO.get_or_init(RefusalMemo::new)
}

/// A provider request body that can be reduced to what a model accepts.
pub trait Negotiable {
    /// The model this body names. Refusals are remembered against it.
    fn model(&self) -> &str;

    /// The negotiable features this body currently asks the model for. A
    /// refusal naming anything outside this set is a different fault and is
    /// not acted on.
    fn requested(&self) -> Features;

    /// Stop asking for `features`. Everything else in the body is left as it
    /// stands, so the next attempt differs only in what was refused. After
    /// this call [`Self::requested`] holds none of them.
    fn relax(&mut self, features: Features);
}

/// Future of one provider round trip.
pub type SendFuture<'a> =
    Pin<Box<dyn Future<Output = Result<reqwest::Response, LlmError>> + Send + 'a>>;

/// One provider's half of a negotiation: how its body reaches the provider,
/// and what that provider's refusals look like.
pub trait Negotiator: Sync {
    type Body: Negotiable + Send + Sync;

    /// Canonical provider name, as logs report it.
    fn provider(&self) -> &'static str;

    /// The URL this negotiator sends to. With the model id it keys the memo,
    /// so a refusal is only ever applied to the server that gave it.
    fn endpoint(&self) -> &str;

    /// Send `body` and hand back the provider's response whatever its status.
    fn send<'a>(&'a self, body: &'a Self::Body) -> SendFuture<'a>;

    /// The features this provider's `400` body says the model refuses. Empty
    /// for a `400` that is about anything else, which keeps an unrelated bad
    /// request an error rather than silently losing part of the call.
    fn refusals(&self, body: &str) -> Features;

    /// Every HTTP 400 body is read through [`error_body`] under this limit.
    /// Adapters may lower or raise the shared default.
    fn bad_request_body_limit(&self) -> usize {
        MAX_ERROR_BODY_BYTES
    }

    fn observe_error_chunk(&self, _bytes: usize) {}

    fn bad_request(&self, _body: &Self::Body, message: String) -> LlmError {
        LlmError::ProviderError {
            status: 400,
            message,
        }
    }
}

/// Read a bounded error envelope. An incomplete body has no trustworthy fields.
pub async fn error_body(
    mut response: reqwest::Response,
    limit: usize,
    observe_chunk: impl Fn(usize),
) -> String {
    let mut body = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                observe_chunk(chunk.len());
                if chunk.len() > limit - body.len() {
                    return String::new();
                }
                body.extend_from_slice(&chunk);
            }
            Ok(None) => return String::from_utf8(body).unwrap_or_default(),
            Err(_) => return String::new(),
        }
    }
}

/// The response a negotiation settled on, and what it gave up to get it.
#[derive(Debug)]
pub struct Outcome {
    /// The provider's response. It is not a refusal of anything the request
    /// asked for, so its status is the call's real outcome.
    pub response: reqwest::Response,
    /// Features the model refused, and which this response was therefore NOT
    /// produced under. A caller that relied on one has to make up for it.
    pub relaxed: Features,
}

/// Send `body`, dropping whatever this model refuses, and return the first
/// response that is not such a refusal.
///
/// What the model refused before is dropped before the first send, so a
/// refusal is paid for once per process rather than once per call. A `400`
/// naming no feature the body asked for is returned as a provider error
/// classified by the provider adapter. The caller's deadline covers every
/// attempt, including refusal bodies and the returned response body.
pub async fn negotiate<N: Negotiator>(
    memo: &RefusalMemo,
    negotiator: &N,
    body: &mut N::Body,
) -> Result<Outcome, LlmError> {
    let provider = negotiator.provider();
    let endpoint = negotiator.endpoint();
    let known = memo
        .refused(endpoint, body.model())
        .intersection(body.requested());
    if !known.is_empty() {
        body.relax(known);
    }
    let mut relaxed = known;

    let mut learned = 0usize;
    loop {
        let response = negotiator.send(&*body).await?;
        if response.status() != 400 {
            return Ok(Outcome { response, relaxed });
        }
        let limit = negotiator.bad_request_body_limit();
        let detail = error_body(response, limit, |bytes| {
            negotiator.observe_error_chunk(bytes);
        })
        .await;
        let refused = if learned < Feature::ALL.len() {
            negotiator.refusals(&detail).intersection(body.requested())
        } else {
            Features::none()
        };
        if refused.is_empty() {
            return Err(negotiator.bad_request(body, detail));
        }
        tracing::debug!(
            target: "brain_llm::negotiation",
            provider,
            model = %body.model(),
            refused = %refused,
            "model refused a request feature; retrying without it",
        );
        memo.record(endpoint, body.model(), refused);
        body.relax(refused);
        relaxed = relaxed.union(refused);
        learned += 1;
    }
}

/// The JSON inside a reply that is one Markdown-fenced block, if that is what
/// the reply is and the block holds a JSON value.
///
/// A model answering a schema it was not held to commonly wraps the document
/// in a fence. The fence comes off only when the whole reply is one fenced
/// block and what it encloses parses as JSON; every other reply yields `None`
/// and is passed on exactly as the model sent it, so the caller's validation
/// reports the real bytes.
#[must_use]
pub fn unfence_json(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    let after_open = trimmed.strip_prefix("```")?;
    let (language, rest) = after_open.split_once('\n')?;
    if !language.trim().chars().all(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    let inner = rest.trim_end().strip_suffix("```")?.trim();
    serde_json::from_str::<serde_json::Value>(inner)
        .is_ok()
        .then_some(inner)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const PROVIDER: &str = "test-provider";

    /// A body that asks for both features and records every relaxation, so a
    /// negotiation can be driven without a provider.
    #[derive(Debug)]
    struct Body {
        model: String,
        temperature: f32,
        enforce_schema: bool,
    }

    impl Body {
        fn asking_for_everything(model: &str) -> Self {
            Self {
                model: model.into(),
                temperature: 0.3,
                enforce_schema: true,
            }
        }
    }

    impl Negotiable for Body {
        fn model(&self) -> &str {
            &self.model
        }

        fn requested(&self) -> Features {
            let mut features = Features::none();
            if self.temperature != 0.0 {
                features = features.with(Feature::ExplicitTemperature);
            }
            if self.enforce_schema {
                features = features.with(Feature::SchemaEnforcement);
            }
            features
        }

        fn relax(&mut self, features: Features) {
            if features.contains(Feature::ExplicitTemperature) {
                self.temperature = 0.0;
            }
            if features.contains(Feature::SchemaEnforcement) {
                self.enforce_schema = false;
            }
        }
    }

    /// A refusal is a set of features; a request is refused until it stops
    /// asking for anything in it.
    #[test]
    fn a_feature_set_holds_exactly_what_was_put_in_it() {
        let both = Features::of(Feature::ExplicitTemperature).with(Feature::SchemaEnforcement);
        assert!(both.contains(Feature::ExplicitTemperature));
        assert!(both.contains(Feature::SchemaEnforcement));
        assert!(Features::none().is_empty());
        assert!(!both.is_empty());
        assert_eq!(
            both.intersection(Features::of(Feature::SchemaEnforcement)),
            Features::of(Feature::SchemaEnforcement),
        );
        assert_eq!(
            Features::of(Feature::ExplicitTemperature)
                .union(Features::of(Feature::SchemaEnforcement)),
            both,
        );
    }

    /// A model never called has refused nothing, so its first call asks for
    /// everything.
    #[test]
    fn an_unseen_model_has_refused_nothing() {
        let memo = RefusalMemo::new();
        assert!(memo.refused(PROVIDER, "unseen").is_empty());
    }

    /// Refusals accumulate per model and never leak between models or
    /// providers: one model's limits say nothing about another's.
    #[test]
    fn refusals_accumulate_against_one_model_only() {
        let memo = RefusalMemo::new();
        memo.record(PROVIDER, "m1", Features::of(Feature::ExplicitTemperature));
        memo.record(PROVIDER, "m1", Features::of(Feature::SchemaEnforcement));
        let refused = memo.refused(PROVIDER, "m1");
        assert!(refused.contains(Feature::ExplicitTemperature));
        assert!(refused.contains(Feature::SchemaEnforcement));
        assert!(memo.refused(PROVIDER, "m2").is_empty());
        assert!(memo.refused("other-endpoint", "m1").is_empty());
    }

    #[test]
    fn a_full_refusal_memo_keeps_learning_for_known_models_only() {
        let memo = RefusalMemo::bounded(1);
        let effort = Features::of(Feature::ReasoningEffort);
        let schema = Features::of(Feature::SchemaEnforcement);
        memo.record("endpoint", "first", effort);
        memo.record("endpoint", "second", effort);
        memo.record("elsewhere", "first", effort);
        memo.record("endpoint", "first", schema);
        assert_eq!(memo.refused("endpoint", "first"), effort.union(schema));
        assert!(memo.refused("endpoint", "second").is_empty());
        assert!(memo.refused("elsewhere", "first").is_empty());
    }

    /// Features report by name so an operator reading a log can tell which
    /// one a model turned down.
    #[test]
    fn a_feature_set_reports_its_members_by_name() {
        assert_eq!(Features::none().to_string(), "none");
        assert_eq!(
            Features::of(Feature::ExplicitTemperature).to_string(),
            "explicit_temperature"
        );
        assert_eq!(
            Features::of(Feature::ExplicitTemperature)
                .with(Feature::SchemaEnforcement)
                .with(Feature::ReasoningEffort)
                .to_string(),
            "explicit_temperature+schema_enforcement+reasoning_effort"
        );
    }

    /// One fenced JSON block is the packaging a model adds when nothing on
    /// the wire required a bare document, and it comes off.
    #[test]
    fn a_fenced_json_document_is_unwrapped() {
        assert_eq!(
            unfence_json("```json\n{\"entities\":[]}\n```"),
            Some("{\"entities\":[]}")
        );
        // The language tag is optional.
        assert_eq!(unfence_json("```\n[1,2]\n```"), Some("[1,2]"));
        // Leading and trailing whitespace around the whole reply is ignored.
        assert_eq!(unfence_json("\n\n```json\n{}\n```\n"), Some("{}"));
    }

    /// Anything that is not exactly one fenced JSON block is passed through
    /// untouched, so a refusal or a half-answer reaches the caller's
    /// validation as the model wrote it.
    #[test]
    fn anything_but_one_fenced_json_block_is_left_alone() {
        for text in [
            "I cannot help with that.",
            "{\"entities\":[]}",
            "Here you go:\n```json\n{}\n```",
            "```json\nnot json at all\n```",
            "```json\n{\"a\":1}\n```\nand some trailing prose",
            "```json{}```",
        ] {
            assert_eq!(unfence_json(text), None, "wrongly unwrapped: {text}");
        }
    }

    /// A negotiator over a scripted sequence of statuses and bodies, counting
    /// what each attempt asked for.
    struct Scripted {
        replies: parking_lot::Mutex<Vec<(u16, String)>>,
        asked: parking_lot::Mutex<Vec<Features>>,
        endpoint: &'static str,
    }

    impl Scripted {
        fn new(replies: Vec<(u16, &str)>) -> Self {
            Self::at(PROVIDER, replies)
        }

        fn at(endpoint: &'static str, replies: Vec<(u16, &str)>) -> Self {
            Self {
                endpoint,
                replies: parking_lot::Mutex::new(
                    replies
                        .into_iter()
                        .rev()
                        .map(|(s, b)| (s, b.to_owned()))
                        .collect(),
                ),
                asked: parking_lot::Mutex::new(Vec::new()),
            }
        }

        fn attempts(&self) -> Vec<Features> {
            self.asked.lock().clone()
        }
    }

    impl Negotiator for Scripted {
        type Body = Body;

        fn provider(&self) -> &'static str {
            PROVIDER
        }

        fn endpoint(&self) -> &str {
            self.endpoint
        }

        fn send<'a>(&'a self, body: &'a Body) -> SendFuture<'a> {
            self.asked.lock().push(body.requested());
            let (status, text) = self.replies.lock().pop().expect("a scripted reply");
            Box::pin(async move {
                Ok(http::Response::builder()
                    .status(status)
                    .body(text)
                    .expect("a response")
                    .into())
            })
        }

        fn refusals(&self, body: &str) -> Features {
            let mut features = Features::none();
            if body.contains("temperature") {
                features = features.with(Feature::ExplicitTemperature);
            }
            if body.contains("tool_choice") {
                features = features.with(Feature::SchemaEnforcement);
            }
            features
        }
    }

    #[tokio::test]
    async fn a_refusal_body_past_the_default_cap_is_not_read() {
        let memo = RefusalMemo::new();
        let refusal = format!(
            "tool_choice is not supported{}",
            ".".repeat(MAX_ERROR_BODY_BYTES)
        );
        let scripted = Scripted::new(vec![(400, &refusal), (200, "ok")]);
        let mut body = Body::asking_for_everything("m");

        let error = negotiate(&memo, &scripted, &mut body)
            .await
            .expect_err("the oversized refusal must not trigger a retry");
        assert!(matches!(
            error,
            LlmError::ProviderError { status: 400, message } if !message.contains("tool_choice")
        ));
        assert_eq!(scripted.attempts().len(), 1);
    }

    /// The error-body cap is the escaped relayed diagnostic plus one more
    /// free-form cap for the rest of the envelope, so moving the spec's
    /// free-form cap moves it.
    #[test]
    fn the_error_body_cap_is_the_escaped_free_form_diagnostic_plus_its_envelope() {
        assert_eq!(
            MAX_ERROR_BODY_BYTES,
            FREE_FORM_TEXT_MAX_BYTES * JSON_STRING_ESCAPE_MAX_EXPANSION + FREE_FORM_TEXT_MAX_BYTES
        );
        assert_eq!(
            "\u{1}".len() * JSON_STRING_ESCAPE_MAX_EXPANSION,
            serde_json::to_string("\u{1}").unwrap().len() - 2,
            "a control character is the worst-case JSON string escape"
        );
    }

    /// A refusal envelope whose message is a full relayed diagnostic written
    /// entirely in escapes is still read, so its refusal is still negotiated.
    #[tokio::test]
    async fn a_refusal_envelope_carrying_a_fully_escaped_diagnostic_is_read() {
        let memo = RefusalMemo::new();
        let head = "tool_choice is not supported";
        let message = format!(
            "{head}{}",
            "\u{1}".repeat(FREE_FORM_TEXT_MAX_BYTES - head.len())
        );
        assert_eq!(message.len(), FREE_FORM_TEXT_MAX_BYTES);
        let refusal = serde_json::json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": "tool_choice",
                "code": "unsupported_parameter",
            }
        })
        .to_string();
        assert!(
            refusal.len()
                > (FREE_FORM_TEXT_MAX_BYTES - head.len()) * JSON_STRING_ESCAPE_MAX_EXPANSION
        );
        let scripted = Scripted::new(vec![(400, &refusal), (200, "ok")]);
        let mut body = Body::asking_for_everything("m");

        let outcome = negotiate(&memo, &scripted, &mut body)
            .await
            .expect("the refusal is read and the call retried");

        assert_eq!(outcome.response.status(), 200);
        assert!(outcome.relaxed.contains(Feature::SchemaEnforcement));
    }

    /// The whole point: a model that refuses a feature is asked again without
    /// it, and the answer is served rather than the refusal.
    #[tokio::test]
    async fn a_refused_feature_is_dropped_and_the_call_retried() {
        let memo = RefusalMemo::new();
        let scripted = Scripted::new(vec![(400, "tool_choice is not supported"), (200, "ok")]);
        let mut body = Body::asking_for_everything("m");

        let outcome = negotiate(&memo, &scripted, &mut body)
            .await
            .expect("the retry answered");

        assert_eq!(outcome.response.status(), 200);
        assert!(outcome.relaxed.contains(Feature::SchemaEnforcement));
        assert!(!outcome.relaxed.contains(Feature::ExplicitTemperature));
        let attempts = scripted.attempts();
        assert_eq!(attempts.len(), 2);
        assert!(attempts[0].contains(Feature::SchemaEnforcement));
        assert!(!attempts[1].contains(Feature::SchemaEnforcement));
        // Only the refused feature is given up; the rest of the call stands.
        assert!(attempts[1].contains(Feature::ExplicitTemperature));
    }

    /// One call absorbs several refusals: a provider names one offending
    /// field at a time, so the second refusal is negotiated like the first.
    #[tokio::test]
    async fn several_refusals_are_absorbed_by_one_call() {
        let memo = RefusalMemo::new();
        let scripted = Scripted::new(vec![
            (400, "tool_choice is not supported for this model"),
            (400, "`temperature` is deprecated for this model"),
            (200, "ok"),
        ]);
        let mut body = Body::asking_for_everything("m");

        let outcome = negotiate(&memo, &scripted, &mut body)
            .await
            .expect("the second retry answered");

        assert_eq!(outcome.response.status(), 200);
        assert!(outcome.relaxed.contains(Feature::SchemaEnforcement));
        assert!(outcome.relaxed.contains(Feature::ExplicitTemperature));
        assert_eq!(scripted.attempts().len(), 3);
        assert!(scripted.attempts()[2].is_empty());
    }

    /// Two servers can answer to one model id. What one refuses is not
    /// learned about the other: a tenant's own endpoint naming a popular model
    /// must not change what the real provider is asked for.
    #[tokio::test]
    async fn a_refusal_at_one_endpoint_is_not_applied_to_another() {
        let memo = RefusalMemo::new();

        let tenant = Scripted::at(
            "https://tenant.example/v1",
            vec![(400, "tool_choice is not supported"), (200, "ok")],
        );
        let mut body = Body::asking_for_everything("gpt-4.1-mini");
        negotiate(&memo, &tenant, &mut body)
            .await
            .expect("answered");

        let real = Scripted::at("https://real.example/v1", vec![(200, "ok")]);
        let mut body = Body::asking_for_everything("gpt-4.1-mini");
        negotiate(&memo, &real, &mut body).await.expect("answered");

        assert!(
            real.attempts()[0].contains(Feature::SchemaEnforcement),
            "the other endpoint must still be asked for schema enforcement",
        );
    }

    /// The memo is what keeps the write path from buying the same refusal
    /// twice: the second call asks for nothing the first learned was refused.
    #[tokio::test]
    async fn the_memo_stops_the_next_call_re_asking_for_a_refused_feature() {
        let memo = RefusalMemo::new();

        let first = Scripted::new(vec![(400, "tool_choice is not supported"), (200, "ok")]);
        let mut body = Body::asking_for_everything("remembered");
        negotiate(&memo, &first, &mut body).await.expect("answered");
        assert_eq!(first.attempts().len(), 2, "the refusal is bought once");

        let second = Scripted::new(vec![(200, "ok")]);
        let mut body = Body::asking_for_everything("remembered");
        let outcome = negotiate(&memo, &second, &mut body)
            .await
            .expect("answered");

        let attempts = second.attempts();
        assert_eq!(
            attempts.len(),
            1,
            "a remembered refusal costs no round trip"
        );
        assert!(
            !attempts[0].contains(Feature::SchemaEnforcement),
            "the second call must not re-ask for what the model refused",
        );
        assert!(
            attempts[0].contains(Feature::ExplicitTemperature),
            "only the refused feature is withheld",
        );
        assert!(outcome.relaxed.contains(Feature::SchemaEnforcement));
    }

    /// A refusal is learned per model, so another model on the same provider
    /// still gets the optimistic request.
    #[tokio::test]
    async fn a_refusal_learned_for_one_model_does_not_bind_another() {
        let memo = RefusalMemo::new();
        memo.record(
            PROVIDER,
            "refuser",
            Features::of(Feature::SchemaEnforcement),
        );

        let scripted = Scripted::new(vec![(200, "ok")]);
        let mut body = Body::asking_for_everything("accepter");
        negotiate(&memo, &scripted, &mut body)
            .await
            .expect("answered");

        assert!(scripted.attempts()[0].contains(Feature::SchemaEnforcement));
    }

    /// A 400 about something else is the caller's bug and keeps its own
    /// error: nothing is dropped from the request and nothing is retried.
    #[tokio::test]
    async fn a_four_hundred_naming_no_feature_is_returned_as_it_stands() {
        let memo = RefusalMemo::new();
        let scripted = Scripted::new(vec![(400, "max_tokens: must be >= 1")]);
        let mut body = Body::asking_for_everything("m");

        let err = negotiate(&memo, &scripted, &mut body)
            .await
            .expect_err("an unrelated 400 is an error");

        match err {
            LlmError::ProviderError { status, message } => {
                assert_eq!(status, 400);
                assert!(message.contains("max_tokens"), "{message}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert_eq!(scripted.attempts().len(), 1, "nothing is retried");
        assert!(memo.refused(PROVIDER, "m").is_empty());
    }

    /// A refusal naming a feature the request never asked for is not a
    /// refusal of this request, so it keeps its own error.
    #[tokio::test]
    async fn a_refusal_of_something_unasked_is_not_negotiated() {
        let memo = RefusalMemo::new();
        let scripted = Scripted::new(vec![(400, "tool_choice is not supported")]);
        let mut body = Body::asking_for_everything("m");
        body.enforce_schema = false;

        let err = negotiate(&memo, &scripted, &mut body)
            .await
            .expect_err("a feature this call never asked for cannot be dropped");

        assert!(matches!(err, LlmError::ProviderError { status: 400, .. }));
        assert_eq!(scripted.attempts().len(), 1);
    }

    /// A provider that answers 400 to everything ends as an error rather than
    /// a loop, and the last body it sent is the one reported.
    #[tokio::test]
    async fn a_provider_that_refuses_everything_terminates() {
        let memo = RefusalMemo::new();
        let scripted = Scripted::new(vec![
            (400, "tool_choice and temperature are not supported"),
            (400, "tool_choice and temperature are not supported"),
            (400, "tool_choice and temperature are not supported"),
        ]);
        let mut body = Body::asking_for_everything("m");

        let err = negotiate(&memo, &scripted, &mut body)
            .await
            .expect_err("a request with nothing left to drop is an error");

        assert!(matches!(err, LlmError::ProviderError { status: 400, .. }));
        assert!(scripted.attempts().len() <= Feature::ALL.len() + 1);
    }
}
