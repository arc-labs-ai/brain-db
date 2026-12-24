//! What a declared endpoint actually does, measured at startup.
//!
//! Five things about a hosted embedder cannot be read from its configuration:
//! which vector space its rows live in, whether it honours the `dimensions`
//! it is asked for, whether its rows are already unit length, whether its
//! base64 rows are the byte order this crate decodes, and how long a round
//! trip to it takes. Against a single vendor those would be properties of
//! that vendor. Against an operator-named host they are properties of *that
//! host*, and a deployment that assumed them would discover it was wrong as
//! corrupted vectors rather than as a refusal.
//!
//! So the endpoint is asked to embed a frozen set of inputs twice before the
//! dispatcher is built, and what comes back decides whether this deployment
//! starts.
//!
//! ## The verdict
//!
//! Four outcomes: the call worked, the credential was refused, the account
//! is refused service until its quota or billing changes, or nothing was
//! learned. A throttle or an upstream fault leaves the credential and
//! endpoint capabilities unverified. A quota refusal is read from the
//! provider's structured error code (see
//! [`crate::providers::limiter::Throttle::SpendCap`]), never from message
//! text.
//!
//! A 200 that cannot be the response this declaration asked for — the wrong
//! lane count, or a magnitude no embedding has — is a refusal rather than a
//! transient. It is the endpoint's own answer, it will not change on a retry,
//! and starting anyway writes plausible nonsense into the index.
//!
//! ## The vector space is measured, never declared
//!
//! A tenant's endpoint must serve the vector space the arena is bound to, and
//! equal width does not establish that: two 384-lane models answer the same
//! request with unrelated vectors and mixing them corrupts one HNSW for every
//! co-tenant. The rows themselves establish it, stored and compared by cosine
//! — see [`crate::embedding::identity`].
//!
//! Two probes must compare as one space. An endpoint that fails to is refused,
//! naming both measured sets: there is no space to assume on its behalf.

use std::time::{Duration, Instant};

use crate::embedding::dispatcher::EmbeddingProvider;
use crate::embedding::identity::{
    row_cosine, SpaceAgreement, VectorSpaceReference, IDENTITY_PROBE_INPUTS,
};
use crate::embedding::openai::OpenAiEmbeddings;
use crate::embedding::transport::{EmbedHttpRequest, EmbedTransport, ResponseCap};
use crate::providers::limiter::Throttle;

use super::provider_message::provider_message;

/// Largest magnitude a correctly decoded row may have, and the reciprocal of
/// the smallest.
///
/// A four-byte float read in the wrong byte order lands in the denormal range
/// or around 1e38, never near one, and normalising it afterwards produces a
/// unit-length row of plausible nonsense. The band is what distinguishes the
/// two before anything is stored.
const PLAUSIBLE_NORM_LIMIT: f32 = 1e3;

/// How far from one a row may be and still count as already normalised. The
/// same tolerance `ENCODE_VECTOR_DIRECT` applies to a stored vector.
const UNIT_TOLERANCE: f32 = 1e-3;

/// What one live call established about an endpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbedCapabilities {
    /// Lanes the endpoint answered with. Equal to the width asked for, or the
    /// probe would have refused.
    pub lanes: usize,
    /// Whether the rows arrived unit length. The dispatcher normalises either
    /// way; this says whether it had to.
    pub already_normalised: bool,
    /// The round trip, `R_p`. What a write pays before its ack.
    pub round_trip: Duration,
    /// The measured rows of the space this endpoint serves. Two endpoints
    /// whose sets compare `Same` serve one space; the arena binds a set and
    /// refuses any other.
    pub vector_space: VectorSpaceReference,
}

/// How a declared endpoint and its credential fared against one live call.
#[derive(Clone, Debug, PartialEq)]
pub enum KeyCheck {
    /// The endpoint answered, and its answer satisfies what this deployment
    /// stores.
    Ok(ProbedCapabilities),
    /// The endpoint refused the credential, or answered something it cannot
    /// have served for this declaration. Either way a retry does not change
    /// it, and the deployment must not start.
    Rejected(String),
    /// The provider refused to serve the credential's account until its
    /// quota, credit or billing changes, as its structured error code states.
    /// No retry succeeds before an operator acts or the billing period turns,
    /// and the credential itself is neither confirmed nor condemned.
    QuotaExhausted(String),
    /// Nothing was learned. The endpoint was unreachable, throttled, or
    /// faulted upstream, leaving the credential and capabilities unverified.
    Inconclusive(String),
}

/// One probe's answer: the rows, and what the round trip cost.
struct Answer {
    rows: Vec<Vec<f32>>,
    round_trip: Duration,
}

enum AnswerFailure {
    Rejected(String),
    QuotaExhausted(String),
    Inconclusive(String),
}

impl AnswerFailure {
    fn into_verdict(self) -> KeyCheck {
        match self {
            Self::Rejected(detail) => KeyCheck::Rejected(detail),
            Self::QuotaExhausted(detail) => KeyCheck::QuotaExhausted(detail),
            Self::Inconclusive(detail) => KeyCheck::Inconclusive(detail),
        }
    }

    fn into_detail(self) -> String {
        match self {
            Self::Rejected(detail) | Self::QuotaExhausted(detail) | Self::Inconclusive(detail) => {
                detail
            }
        }
    }
}

/// Embed the probe inputs once and validate the shape of the answer.
async fn one_answer<P: EmbeddingProvider>(
    provider: &P,
    transport: &dyn EmbedTransport,
    inputs: &[&str],
    asked: usize,
    body: Result<Vec<u8>, brain_embed::EmbedError>,
) -> Result<Answer, AnswerFailure> {
    let name = provider.provider();
    let body = match body {
        Ok(body) => body,
        Err(e) => {
            return Err(AnswerFailure::Inconclusive(format!(
                "the probe request could not be built: {e}"
            )));
        }
    };
    let request = EmbedHttpRequest {
        url: provider.url(),
        api_key: provider.api_key().to_owned(),
        body,
        timeout: provider.timeout(),
        response_cap: ResponseCap::for_rows(inputs.len(), asked),
    };

    let started = Instant::now();
    let response = match transport.post(request).await {
        Ok(response) => response,
        Err(e) => {
            return Err(AnswerFailure::Inconclusive(format!(
                "`{name}` could not be reached, so its credential is unverified: {e}"
            )));
        }
    };
    let round_trip = started.elapsed();

    if Throttle::classify(response.status, &response.signal(), &response.body)
        == Some(Throttle::SpendCap)
    {
        return Err(AnswerFailure::QuotaExhausted(format!(
            "`{name}` refused the probe with HTTP {} and a quota or spend-cap error code: the \
             account is served again only once its quota, credit or billing changes",
            response.status
        )));
    }

    match response.status {
        200..=299 => {}
        401 | 403 => {
            return Err(AnswerFailure::Rejected(format!(
                "`{name}` rejected this deployment's embedding credential with HTTP \
                 {}; the configured key source holds a key this endpoint does not accept",
                response.status
            )));
        }
        429 => {
            return Err(AnswerFailure::Inconclusive(format!(
                "`{name}` throttled the probe with HTTP 429, which says nothing about the \
                 credential"
            )));
        }
        300..=399 => {
            return Err(AnswerFailure::Rejected(format!(
                "`{name}` answered HTTP {} — a redirect, which is not followed. Following one \
                 would re-send this deployment's credential to whatever host the `Location` \
                 named, a host no operator declared. Configure that host as the `base_url`.",
                response.status
            )));
        }
        500..=599 => {
            return Err(AnswerFailure::Inconclusive(format!(
                "`{name}` answered HTTP {} to the probe, which says nothing about the \
                 credential",
                response.status
            )));
        }
        status => {
            return Err(AnswerFailure::Rejected(format!(
                "`{name}` answered HTTP {status} to an embeddings request for model `{}`: {}",
                provider.model(),
                provider_message(&response.body, provider.api_key(), inputs)
            )));
        }
    }

    let rows = match provider.decode(&response.body) {
        Ok(rows) => rows,
        Err(e) => {
            return Err(AnswerFailure::Rejected(format!(
                "`{name}` answered HTTP {} but not the embeddings shape this decode reads: {e}",
                response.status
            )));
        }
    };
    if rows.len() != inputs.len() {
        return Err(AnswerFailure::Rejected(format!(
            "`{name}` answered {} rows to a {}-input embeddings request; a response whose \
             rows do not match its inputs would store every memory's vector against another \
             memory's text",
            rows.len(),
            inputs.len()
        )));
    }

    for row in &rows {
        if row.len() != asked {
            return Err(AnswerFailure::Rejected(format!(
                "`{name}` was asked for {asked} lanes and answered {}; this endpoint does not \
                 honour `dimensions`, and every row it returns would be refused by the arena",
                row.len()
            )));
        }
        if let Some(bad) = row.iter().find(|v| !v.is_finite()) {
            return Err(AnswerFailure::Rejected(format!(
                "`{name}` returned a non-finite lane ({bad}) in the probe row"
            )));
        }
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !(norm > 1.0 / PLAUSIBLE_NORM_LIMIT && norm < PLAUSIBLE_NORM_LIMIT) {
            return Err(AnswerFailure::Rejected(format!(
                "`{name}` returned a row of magnitude {norm}, which no embedding has; the rows \
                 this endpoint serves are not the byte order this decode reads, and normalising \
                 them would store plausible nonsense"
            )));
        }
    }

    Ok(Answer { rows, round_trip })
}

/// Embed the frozen probe set twice and report what the endpoint did with it.
///
/// Reads the credential from `provider` and sends it to `provider`'s own URL,
/// so an endpoint that passed [`crate::embedding::endpoint::EmbedEndpoint`]'s
/// checks is the only one reachable here. No message this function produces
/// quotes the credential or the request.
///
/// Two requests, not one: an endpoint that answers a fixed input differently
/// each time has no vector space, and the second call is what establishes
/// that. A first call that establishes nothing — a throttle, a timeout, an
/// upstream fault — returns without making the second.
pub async fn probe_endpoint<P: EmbeddingProvider>(
    provider: &P,
    transport: &dyn EmbedTransport,
) -> KeyCheck {
    let name = provider.provider();
    if provider.api_key().is_empty() {
        return KeyCheck::Rejected(format!(
            "`{name}` resolved no embedding credential, so no request was sent"
        ));
    }
    let inputs = &IDENTITY_PROBE_INPUTS;
    let asked = provider.dimensions() as usize;
    let first = match one_answer(provider, transport, inputs, asked, provider.body(inputs)).await {
        Ok(answer) => answer,
        Err(failure) => return failure.into_verdict(),
    };
    let second = match one_answer(provider, transport, inputs, asked, provider.body(inputs)).await {
        Ok(answer) => answer,
        Err(failure) => return failure.into_verdict(),
    };

    let first_space = match VectorSpaceReference::measure(&first.rows) {
        Ok(space) => space,
        Err(e) => {
            return KeyCheck::Rejected(format!(
                "`{name}` answered rows that reduce to no vector space: {e}"
            ));
        }
    };
    let second_space = match VectorSpaceReference::measure(&second.rows) {
        Ok(space) => space,
        Err(e) => {
            return KeyCheck::Rejected(format!(
                "`{name}` answered rows that reduce to no vector space: {e}"
            ));
        }
    };
    let agreement: SpaceAgreement = first_space.compare(&second_space);
    if !agreement.is_same() {
        return KeyCheck::Rejected(format!(
            "`{name}` answered two vector spaces to one probe, `{first_identity}` then \
             `{second_identity}`: {agreement}. An endpoint whose answer to a fixed input is \
             not stable has no vector space to bind, and no space is assumed on its behalf",
            first_identity = first_space.identity(),
            second_identity = second_space.identity(),
        ));
    }

    let lanes = second.rows[0].len();
    let already_normalised = second
        .rows
        .iter()
        .all(|row| (row.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.0).abs() < UNIT_TOLERANCE);

    KeyCheck::Ok(ProbedCapabilities {
        lanes,
        already_normalised,
        round_trip: second.round_trip,
        vector_space: second_space,
    })
}

/// Minimum cosine at which the retained prefix and direct short embedding
/// represent the same direction.
const STATEMENT_PREFIX_COSINE_FLOOR: f64 = 0.999;

/// A measured statement prefix that agrees with the direct short embedding.
pub struct StatementPrefixAgreement {
    cosine: f64,
}

impl StatementPrefixAgreement {
    #[must_use]
    pub fn cosine(&self) -> f64 {
        self.cosine
    }
}

#[derive(Debug, thiserror::Error)]
pub enum StatementPrefixProbeError {
    #[error("model `{model}` could not verify its {full_width}-wide embedding at statement width {statement_width}: {detail}")]
    Unavailable {
        model: String,
        full_width: usize,
        statement_width: u16,
        detail: String,
    },
    #[error("model `{model}` disagrees at statement width {statement_width} with the prefix of its {full_width}-wide embedding: cosine {cosine:.9}, required at least {STATEMENT_PREFIX_COSINE_FLOOR}")]
    Mismatch {
        model: String,
        full_width: usize,
        statement_width: u16,
        cosine: f64,
    },
}

/// Verify one fixed input from the full-width startup probe at statement width.
pub async fn probe_statement_prefix(
    provider: &OpenAiEmbeddings,
    transport: &dyn EmbedTransport,
    full: &VectorSpaceReference,
    statement_width: u16,
) -> Result<StatementPrefixAgreement, StatementPrefixProbeError> {
    let unavailable = |detail| StatementPrefixProbeError::Unavailable {
        model: provider.model().to_owned(),
        full_width: full.lanes(),
        statement_width,
        detail,
    };
    let width = usize::from(statement_width);
    let prefix = full.rows()[0]
        .get(..width)
        .ok_or_else(|| unavailable("statement width exceeds full width".to_owned()))?;
    let inputs = &IDENTITY_PROBE_INPUTS[..1];
    let short = one_answer(
        provider,
        transport,
        inputs,
        width,
        provider.body_at_width(inputs, u32::from(statement_width)),
    )
    .await
    .map_err(|failure| unavailable(failure.into_detail()))?;
    let cosine = row_cosine(prefix, &short.rows[0]);
    if cosine.is_finite() && cosine >= STATEMENT_PREFIX_COSINE_FLOOR {
        return Ok(StatementPrefixAgreement { cosine });
    }
    Err(StatementPrefixProbeError::Mismatch {
        model: provider.model().to_owned(),
        full_width: full.lanes(),
        statement_width,
        cosine,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::transport::{EmbedHttpFuture, EmbedHttpResponse};
    use base64::Engine as _;
    use brain_embed::EmbedError;
    use serde::{Deserialize, Serialize};
    use std::sync::Mutex;

    /// An OpenAI-shaped endpoint whose model, width and credential the test
    /// chooses. Decodes the wire shape a real endpoint answers, so a row of
    /// the wrong byte order can be expressed.
    struct TestProvider {
        key: String,
        dimensions: u32,
    }

    impl EmbeddingProvider for TestProvider {
        fn provider(&self) -> &'static str {
            "openai"
        }
        fn model(&self) -> &str {
            "text-embedding-3-small"
        }
        fn dimensions(&self) -> u32 {
            self.dimensions
        }
        fn api_key(&self) -> &str {
            &self.key
        }
        fn url(&self) -> String {
            "https://api.example.invalid/v1/embeddings".into()
        }
        fn timeout(&self) -> Duration {
            Duration::from_secs(5)
        }
        fn request_limits(&self) -> brain_embed::BatchLimits {
            brain_embed::BatchLimits::UNBOUNDED
        }
        fn body(&self, texts: &[&str]) -> Result<Vec<u8>, EmbedError> {
            Ok(serde_json::to_vec(&Sent {
                input: texts.iter().map(|t| (*t).to_owned()).collect(),
            })
            .expect("a body"))
        }
        fn decode(&self, body: &[u8]) -> Result<Vec<Vec<f32>>, EmbedError> {
            let rows: Vec<String> =
                serde_json::from_slice(body).map_err(|e| EmbedError::ProviderDecode {
                    provider: "openai",
                    detail: e.to_string(),
                })?;
            rows.iter()
                .map(|row| {
                    let raw = base64::engine::general_purpose::STANDARD
                        .decode(row)
                        .map_err(|e| EmbedError::ProviderDecode {
                            provider: "openai",
                            detail: e.to_string(),
                        })?;
                    Ok(raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(f32::from_le_bytes)
                        .collect())
                })
                .collect()
        }
        fn query_prefix(&self) -> &str {
            ""
        }
    }

    #[derive(Serialize, Deserialize)]
    struct Sent {
        input: Vec<String>,
    }

    struct ScriptedTransport {
        answers: Mutex<std::collections::VecDeque<Result<EmbedHttpResponse, EmbedError>>>,
        sent: Mutex<Vec<EmbedHttpRequest>>,
    }

    impl ScriptedTransport {
        fn new(answers: Vec<Result<EmbedHttpResponse, EmbedError>>) -> Self {
            Self {
                answers: Mutex::new(answers.into()),
                sent: Mutex::new(Vec::new()),
            }
        }

        fn ok(rows: &[Vec<f32>]) -> Result<EmbedHttpResponse, EmbedError> {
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
            Ok(EmbedHttpResponse::new(
                200,
                0,
                serde_json::to_vec(&encoded).expect("rows serialise"),
            ))
        }

        fn status(status: u16, body: &str) -> Result<EmbedHttpResponse, EmbedError> {
            Ok(EmbedHttpResponse::new(status, 0, body.as_bytes().to_vec()))
        }
    }

    impl EmbedTransport for ScriptedTransport {
        fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            Box::pin(async move {
                self.sent.lock().expect("sent log").push(request);
                self.answers
                    .lock()
                    .expect("the script")
                    .pop_front()
                    .expect("one probe, one answer")
            })
        }
    }

    /// One distinct unit row per probe input, which is the shape a working
    /// endpoint answers with.
    fn probe_rows(dimensions: usize) -> Vec<Vec<f32>> {
        (0..IDENTITY_PROBE_INPUTS.len())
            .map(|i| {
                let mut row = vec![0.0_f32; dimensions];
                row[i] = 1.0;
                row
            })
            .collect()
    }

    fn check_answers(
        dimensions: u32,
        answers: Vec<Result<EmbedHttpResponse, EmbedError>>,
    ) -> (KeyCheck, ScriptedTransport) {
        let provider = TestProvider {
            key: "sk-leaky-value".into(),
            dimensions,
        };
        let transport = ScriptedTransport::new(answers);
        let verdict = futures_lite::future::block_on(probe_endpoint(&provider, &transport));
        (verdict, transport)
    }

    /// Both probes get the same answer, which is what a stable endpoint does.
    fn check<F>(dimensions: u32, answer: F) -> (KeyCheck, ScriptedTransport)
    where
        F: Fn() -> Result<EmbedHttpResponse, EmbedError>,
    {
        check_answers(dimensions, vec![answer(), answer()])
    }

    #[test]
    fn each_probe_answer_is_bounded_by_its_request_shape() {
        let width = 384;
        let (verdict, transport) =
            check(width, || ScriptedTransport::ok(&probe_rows(width as usize)));
        assert!(matches!(verdict, KeyCheck::Ok(_)), "{verdict:?}");

        let sent = transport.sent.lock().expect("sent log");
        assert_eq!(sent.len(), 2);
        for request in sent.iter() {
            let body: Sent = serde_json::from_slice(&request.body).expect("the probe body");
            assert_eq!(
                request.response_cap.bytes(),
                ResponseCap::for_rows(body.input.len(), width as usize).bytes()
            );
        }
    }

    #[test]
    fn a_working_endpoint_reports_what_it_served() {
        let (verdict, transport) = check(384, || ScriptedTransport::ok(&probe_rows(384)));
        match verdict {
            KeyCheck::Ok(caps) => {
                assert_eq!(caps.lanes, 384);
                assert!(caps.already_normalised, "a unit row arrived unit length");
                assert!(
                    caps.vector_space
                        .compare(&VectorSpaceReference::measure(&probe_rows(384)).expect("a space"))
                        .is_same(),
                    "the reported space is the one the rows measure",
                );
            }
            other => panic!("got {other:?}"),
        }
        let sent = transport.sent.lock().expect("sent log");
        assert_eq!(sent.len(), 2, "the identity rests on two probes");
        for request in sent.iter() {
            let body: Sent = serde_json::from_slice(&request.body).expect("the probe body");
            assert_eq!(
                body.input,
                IDENTITY_PROBE_INPUTS.map(str::to_owned).to_vec()
            );
        }
    }

    /// Whether the rows arrive normalised is a property of this endpoint, not
    /// of the vendor whose wire shape it copies.
    #[test]
    fn an_endpoint_serving_unnormalised_rows_is_accepted_and_recorded_as_such() {
        let (verdict, _t) = check(384, || {
            let mut rows = probe_rows(384);
            rows[0][0] = 3.0;
            rows[0][1] = 4.0; // magnitude 5
            ScriptedTransport::ok(&rows)
        });
        match verdict {
            KeyCheck::Ok(caps) => assert!(
                !caps.already_normalised,
                "a magnitude-5 row is not already normalised"
            ),
            other => panic!("got {other:?}"),
        }
    }

    /// The reason the probe exists. An endpoint that ignores `dimensions` must
    /// be caught here and not after ten million writes, and the refusal has to
    /// name both numbers or an operator cannot tell which side is wrong.
    #[test]
    fn a_lane_count_that_disagrees_with_dimensions_is_refused_naming_both() {
        let (verdict, _t) = check(384, || ScriptedTransport::ok(&probe_rows(1536)));
        match verdict {
            KeyCheck::Rejected(detail) => {
                assert!(detail.contains("384"), "{detail}");
                assert!(detail.contains("1536"), "{detail}");
            }
            other => panic!("got {other:?}"),
        }
    }

    /// A row read in the wrong byte order normalises to unit length like any
    /// other and is stored as plausible nonsense. Its magnitude is the only
    /// thing that gives it away.
    #[test]
    fn a_magnitude_no_embedding_has_is_refused() {
        for magnitude in [1e-30_f32, 1e30] {
            let (verdict, _t) = check(384, || {
                let mut rows = probe_rows(384);
                rows[0][0] = magnitude;
                ScriptedTransport::ok(&rows)
            });
            match verdict {
                KeyCheck::Rejected(detail) => assert!(
                    detail.contains("byte order"),
                    "magnitude {magnitude}: {detail}"
                ),
                other => panic!("magnitude {magnitude} gave {other:?}"),
            }
        }
    }

    #[test]
    fn a_non_finite_lane_is_refused() {
        for bad in [f32::NAN, f32::INFINITY] {
            let (verdict, _t) = check(384, || {
                let mut rows = probe_rows(384);
                rows[0][0] = bad;
                ScriptedTransport::ok(&rows)
            });
            assert!(
                matches!(verdict, KeyCheck::Rejected(_)),
                "{bad} gave {verdict:?}"
            );
        }
    }

    /// A response with fewer rows than inputs cannot be attributed to a text,
    /// and the refusal has to name both counts or an operator cannot tell
    /// which side is wrong.
    #[test]
    fn a_response_whose_rows_do_not_match_its_inputs_is_refused_naming_both() {
        for rows in [1_usize, 2] {
            let (verdict, _t) = check(384, || ScriptedTransport::ok(&probe_rows(384)[..rows]));
            match verdict {
                KeyCheck::Rejected(detail) => {
                    assert!(detail.contains(&rows.to_string()), "{detail}");
                    assert!(
                        detail.contains(&IDENTITY_PROBE_INPUTS.len().to_string()),
                        "{detail}"
                    );
                    assert!(detail.contains("another"), "{detail}");
                }
                other => panic!("{rows} rows gave {other:?}"),
            }
        }
    }

    #[test]
    fn a_rejected_credential_is_refused() {
        for status in [401_u16, 403] {
            let (verdict, _t) = check(384, || ScriptedTransport::status(status, "nope"));
            match verdict {
                KeyCheck::Rejected(detail) => {
                    assert!(detail.contains(&status.to_string()), "{detail}");
                }
                other => panic!("{status} gave {other:?}"),
            }
        }
    }

    /// A provider's bad minute must not condemn a working key: the verdict
    /// says nothing was learned, and the deployment starts.
    #[test]
    fn a_throttle_does_not_condemn_the_credential() {
        let (verdict, _t) = check(384, || ScriptedTransport::status(429, "slow down"));
        match verdict {
            KeyCheck::Inconclusive(detail) => assert!(detail.contains("429"), "{detail}"),
            other => panic!("got {other:?}"),
        }
    }

    /// A 429 whose structured error code says the account's quota is spent
    /// is a quota refusal, not a throttle; a 429 with a rate-limit code or no
    /// structured body stays a throttle.
    #[test]
    fn a_quota_exhausted_429_is_told_apart_from_a_throttle() {
        let openai_error = |field: &str, value: &str| {
            format!(r#"{{"error":{{"message":"m","type":"t","param":null,"{field}":"{value}"}}}}"#)
        };
        for body in [
            openai_error("code", "insufficient_quota"),
            r#"{"error":{"message":"m","type":"insufficient_quota","code":null}}"#.to_owned(),
        ] {
            let (verdict, _t) = check(384, || ScriptedTransport::status(429, &body));
            match verdict {
                KeyCheck::QuotaExhausted(detail) => {
                    assert!(detail.contains("429"), "{detail}");
                }
                other => panic!("{body} gave {other:?}"),
            }
        }
        for body in [
            openai_error("code", "rate_limit_exceeded"),
            "not json".to_owned(),
        ] {
            let (verdict, _t) = check(384, || ScriptedTransport::status(429, &body));
            assert!(
                matches!(verdict, KeyCheck::Inconclusive(_)),
                "{body} gave {verdict:?}"
            );
        }
    }

    #[test]
    fn an_upstream_fault_does_not_condemn_the_credential() {
        for status in [500_u16, 502, 503, 504] {
            let (verdict, _t) = check(384, || ScriptedTransport::status(status, "upstream"));
            assert!(
                matches!(verdict, KeyCheck::Inconclusive(_)),
                "{status} gave {verdict:?}"
            );
        }
    }

    #[test]
    fn an_unreachable_endpoint_does_not_condemn_the_credential() {
        let (verdict, _t) = check(384, || {
            Err(EmbedError::ProviderTimeout { provider: "openai" })
        });
        assert!(
            matches!(verdict, KeyCheck::Inconclusive(_)),
            "got {verdict:?}"
        );
    }

    /// A redirect reaches the probe as a status, because the transport does not
    /// follow one. Answering it with the credential attached is what following
    /// it would do.
    #[test]
    fn a_redirect_is_refused() {
        for status in [301_u16, 302, 307, 308] {
            let (verdict, _t) = check(384, || {
                ScriptedTransport::status(status, "Location: elsewhere")
            });
            match verdict {
                KeyCheck::Rejected(detail) => {
                    assert!(detail.contains(&status.to_string()), "{detail}");
                    assert!(
                        detail.contains("redirect") && detail.contains("not followed"),
                        "a 30x must be refused as a redirect, not as a malformed body: {detail}",
                    );
                }
                other => panic!("{status} gave {other:?}"),
            }
        }
    }

    /// A 404 or a 400 is the endpoint saying it will not serve this model at
    /// this path. It will say the same on the next boot.
    #[test]
    fn an_endpoint_that_will_not_serve_this_model_is_refused() {
        for status in [400_u16, 404] {
            let (verdict, _t) = check(384, || ScriptedTransport::status(status, "no such model"));
            match verdict {
                KeyCheck::Rejected(detail) => {
                    assert!(detail.contains("text-embedding-3-small"), "{detail}");
                }
                other => panic!("{status} gave {other:?}"),
            }
        }
    }

    #[test]
    fn a_body_that_is_not_the_embeddings_shape_is_refused() {
        let (verdict, _t) = check(384, || ScriptedTransport::status(200, "{\"oops\": true}"));
        assert!(matches!(verdict, KeyCheck::Rejected(_)), "got {verdict:?}");
    }

    #[test]
    fn an_absent_credential_never_reaches_the_endpoint() {
        let provider = TestProvider {
            key: String::new(),
            dimensions: 384,
        };
        let transport = ScriptedTransport::new(vec![ScriptedTransport::ok(&probe_rows(384))]);
        let verdict = futures_lite::future::block_on(probe_endpoint(&provider, &transport));
        assert!(matches!(verdict, KeyCheck::Rejected(_)), "got {verdict:?}");
        assert!(
            transport.sent.lock().expect("sent log").is_empty(),
            "no request may be sent without a credential"
        );
    }

    /// Every verdict reaches a log on the boot path. The credential is in the
    /// request this function built, and must be in none of its words — the
    /// rejection for a refused credential is the one that has it to hand, and
    /// the one scripted here echoes it back.
    #[test]
    fn a_verdict_never_quotes_the_credential_it_sent() {
        fn never_quotes_it(answer: impl Fn() -> Result<EmbedHttpResponse, EmbedError>) {
            let (verdict, _t) = check(384, answer);
            let rendered = format!("{verdict:?}");
            assert!(
                !rendered.contains("sk-leaky-value"),
                "a verdict must not quote the credential: {rendered}",
            );
        }

        never_quotes_it(|| ScriptedTransport::ok(&probe_rows(1536)));
        never_quotes_it(|| ScriptedTransport::status(401, "key sk-leaky-value is not valid"));
        never_quotes_it(|| ScriptedTransport::status(429, "slow down"));
        never_quotes_it(|| ScriptedTransport::status(404, "no such model"));
        never_quotes_it(|| Err(EmbedError::ProviderTimeout { provider: "openai" }));
    }

    /// The reason the probe runs twice. An endpoint that answers a fixed
    /// input differently has no vector space, and must be refused rather than
    /// given one.
    #[test]
    fn an_endpoint_that_answers_two_vector_spaces_is_refused_naming_both() {
        let mut other = probe_rows(384);
        other[0][0] = 0.0;
        other[0][200] = 1.0;
        let (verdict, transport) = check_answers(
            384,
            vec![
                ScriptedTransport::ok(&probe_rows(384)),
                ScriptedTransport::ok(&other),
            ],
        );
        let first = VectorSpaceReference::measure(&probe_rows(384)).expect("a space");
        let second = VectorSpaceReference::measure(&other).expect("a space");
        assert!(
            !first.compare(&second).is_same(),
            "the two answers must be two spaces"
        );
        match verdict {
            KeyCheck::Rejected(detail) => {
                assert!(detail.contains(first.identity().as_str()), "{detail}");
                assert!(detail.contains(second.identity().as_str()), "{detail}");
            }
            other => panic!("an unstable endpoint must be refused, got {other:?}"),
        }
        assert_eq!(transport.sent.lock().expect("sent log").len(), 2);
    }

    /// An endpoint whose fixed-input answers differ only in low bits serves one
    /// space.
    #[test]
    fn two_answers_differing_in_their_low_bits_are_one_space() {
        let mut second = probe_rows(384);
        for row in &mut second {
            for lane in row.iter_mut() {
                *lane += 1e-7;
            }
        }
        let (verdict, _t) = check_answers(
            384,
            vec![
                ScriptedTransport::ok(&probe_rows(384)),
                ScriptedTransport::ok(&second),
            ],
        );
        match verdict {
            KeyCheck::Ok(caps) => assert!(caps
                .vector_space
                .compare(&VectorSpaceReference::measure(&probe_rows(384)).expect("a space"))
                .is_same(),),
            other => panic!("got {other:?}"),
        }
    }

    /// A first call that establishes nothing costs one request, not two.
    #[test]
    fn a_first_answer_that_establishes_nothing_does_not_make_the_second_call() {
        let (verdict, transport) = check_answers(384, vec![ScriptedTransport::status(429, "slow")]);
        assert!(
            matches!(verdict, KeyCheck::Inconclusive(_)),
            "got {verdict:?}"
        );
        assert_eq!(transport.sent.lock().expect("sent log").len(), 1);
    }

    /// A refused probe carries no vector space at all. Nothing downstream may
    /// read one off a host, a model name or a width.
    #[test]
    fn a_refusal_carries_no_vector_space() {
        let (verdict, _t) = check(384, || ScriptedTransport::ok(&probe_rows(1536)));
        assert!(
            !matches!(verdict, KeyCheck::Ok(_)),
            "a wrong width must not reach a measured space: {verdict:?}"
        );
    }
}
