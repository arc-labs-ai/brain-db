//! An OpenAI-shaped embeddings client.
//!
//! POST `<base_url>/embeddings`, with the deployment's own credential. The
//! host is whichever one the selected [`EmbedEndpoint`] names: OpenAI
//! itself, a forwarding or rate-limiting proxy in front of it, a gateway, or a
//! vLLM or Ollama process. All of them answer the wire shape below, which is
//! what this client is bound to; the host is not.
//!
//! There is one key per deployment, not one per namespace: a namespace's
//! stored credential is keyed on `(namespace, space)` with no purpose, so it
//! cannot distinguish a completion key from an embedding one.
//!
//! ## Wire shape (request)
//!
//! ```json
//! {
//!   "model": "text-embedding-3-small",
//!   "input": ["first text", "second text"],
//!   "dimensions": 1024,
//!   "encoding_format": "base64"
//! }
//! ```
//!
//! `dimensions` is supported on `text-embedding-3` and later models, and
//! truncates the model's native width — 1536 on `-small`, 3072 on `-large` —
//! to the width asked for. 1024 is what Brain stores, so every layer below the
//! dispatcher is untouched: the arena slot, `memory_vectors`, the HNSW graph,
//! the PQ codebook, the WAL record and the `ENCODE_VECTOR_DIRECT` wire
//! contract all keep the width they have.
//!
//! `encoding_format: "base64"` asks for each row as base64 of its raw
//! four-byte floats rather than as decimal text. At 1024 lanes that is 4096
//! raw bytes, which base64 encodes to 5464 characters per row against roughly
//! 12.3 KB of decimal, so a 2048-row response is about 11 MB rather than
//! 25 MB, and the decode is a byte copy rather than 2 097 152 float parses.
//! That matters because the decode runs on the provider runtime, which this
//! process may have sized at a single thread.
//!
//! Which encoding an endpoint answers in is the endpoint's own decision: one
//! that serves the compact rows serves them, and one that serves decimal rows
//! whatever was asked for is served from the same request. Both are read.
//!
//! ## Wire shape (response)
//!
//! ```json
//! {
//!   "object": "list",
//!   "data": [
//!     {"object": "embedding", "index": 0, "embedding": "<base64>"},
//!     {"object": "embedding", "index": 1, "embedding": [0.1, 0.2]}
//!   ],
//!   "model": "text-embedding-3-small",
//!   "usage": {"prompt_tokens": 8, "total_tokens": 8}
//! }
//! ```
//!
//! A row's lanes arrive as base64 of their raw four-byte little-endian floats
//! or as a decimal JSON array, and either is read. A row in neither shape is
//! refused as a decode failure rather than read as an empty vector.
//!
//! Rows are ordered by `index`, which the decode sorts on rather than
//! assuming: the caller's row `i` is the vector for the caller's text `i`, and
//! a response that arrived in another order would otherwise store each
//! memory's vector against its neighbour.
//!
//! The lanes are returned as served. The width a deployment stores is refused
//! by the caller, which names the width asked for and the width answered: at
//! startup as a refusal to boot, and on the write path as a dimension
//! mismatch. No row is truncated to fit and no row is padded out.
//!
//! ## Input length
//!
//! Each input may carry 8192 tokens, and the whole text is sent. Nothing here
//! truncates: how a text divides into tokens is the endpoint's own business,
//! so a cap applied on this side would be a guess at another tokenizer's
//! arithmetic, and a text trimmed to fit it would be embedded as a different
//! text without the caller being told. A memory beyond 8192 tokens is refused
//! by the provider with a 400.

use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use brain_embed::EmbedError;

use crate::call_metrics::{self, CallKind};
use crate::embedding::dispatcher::EmbeddingProvider;
use crate::embedding::endpoint::{AuthScheme, EmbedEndpoint};
use crate::router::PROVIDER_OPENAI;

/// Inputs one request may carry. The provider's own array limit.
const MAX_INPUTS: usize = 2048;

/// How long one embeddings round trip may take.
///
/// An embed is on the write path ahead of the ack, so this is what a client
/// waits before being told the write failed rather than a background budget.
const REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Bytes one lane occupies in a base64-encoded row.
const BYTES_PER_LANE: usize = 4;

/// An OpenAI-shaped endpoint, bound to one host, one model and one width.
pub struct OpenAiEmbeddings {
    endpoint: EmbedEndpoint,
    api_key: String,
}

impl OpenAiEmbeddings {
    /// How an OpenAI-shaped endpoint wants its credential presented.
    pub const AUTH: AuthScheme = AuthScheme::BEARER;

    /// Build a client for `endpoint`.
    ///
    /// Returns `None` for an empty credential, so a deployment that resolved
    /// no key fails at startup rather than on its first write. The endpoint has
    /// already been checked — there is no path from a raw string to a URL this
    /// client will send a credential to.
    #[must_use]
    pub fn new(endpoint: EmbedEndpoint, api_key: impl Into<String>) -> Option<Self> {
        let api_key = api_key.into();
        if api_key.is_empty() {
            return None;
        }
        Some(Self { endpoint, api_key })
    }

    /// The endpoint this client serves.
    #[must_use]
    pub fn endpoint(&self) -> &EmbedEndpoint {
        &self.endpoint
    }
}

impl std::fmt::Debug for OpenAiEmbeddings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiEmbeddings")
            .field("provider", &self.endpoint.name())
            .field("base_url", &self.endpoint.base_url())
            .field("model", &self.endpoint.model())
            .field("dimensions", &self.endpoint.dimensions())
            .field("api_key_present", &!self.api_key.is_empty())
            .finish()
    }
}

impl EmbeddingProvider for OpenAiEmbeddings {
    fn provider(&self) -> &'static str {
        PROVIDER_OPENAI
    }

    fn model(&self) -> &str {
        self.endpoint.model()
    }

    fn dimensions(&self) -> u32 {
        self.endpoint.dimensions()
    }

    fn api_key(&self) -> &str {
        &self.api_key
    }

    fn url(&self) -> String {
        self.endpoint.embeddings_url()
    }

    fn timeout(&self) -> std::time::Duration {
        REQUEST_TIMEOUT
    }

    fn max_inputs(&self) -> usize {
        MAX_INPUTS
    }

    fn body(&self, texts: &[&str]) -> Result<Vec<u8>, EmbedError> {
        serde_json::to_vec(&EmbeddingsRequest {
            model: self.endpoint.model(),
            input: texts,
            dimensions: self.endpoint.dimensions(),
            encoding_format: "base64",
        })
        .map_err(|e| EmbedError::ProviderDecode {
            provider: PROVIDER_OPENAI,
            detail: format!("embeddings request serialise: {e}"),
        })
    }

    /// One row per `data` entry, ordered by the endpoint's own `index`, with
    /// the lanes exactly as served in either encoding. A payload this client
    /// cannot read is a refusal, never an empty or partial row.
    fn decode(&self, body: &[u8]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let metered = if brain_telemetry::ENABLED {
            serde_json::from_slice::<MeteredResponse>(body).ok()
        } else {
            None
        };
        let mut data = match metered {
            Some(response) => {
                if let Some(tokens) = response.prompt_tokens {
                    call_metrics::global().record_tokens(CallKind::Embed, tokens, 0);
                }
                response.data
            }
            None => {
                let payload: EmbeddingsResponse =
                    serde_json::from_slice(body).map_err(|e| EmbedError::ProviderDecode {
                        provider: PROVIDER_OPENAI,
                        detail: format!("embeddings response JSON decode: {e}"),
                    })?;
                payload.data
            }
        };
        data.sort_unstable_by_key(|row| row.index);
        data.into_iter()
            .map(|row| match row.embedding {
                RowPayload::Packed(encoded) => decode_base64_row(&encoded),
                RowPayload::Lanes(lanes) => Ok(lanes),
            })
            .collect()
    }

    /// OpenAI's embedding models are symmetric: the query side carries no
    /// prefix and no request field of its own, so a query and a passage for
    /// one surface text are the same vector. The cache still keeps them in
    /// separate rows, which costs one entry and keeps the key's meaning the
    /// same across providers.
    fn query_prefix(&self) -> &str {
        ""
    }

    fn query_is_symmetric(&self) -> bool {
        true
    }
}

/// Decode one base64 row into its lanes.
///
/// The payload is the row's raw four-byte floats, little-endian. A payload
/// whose byte count is not a whole number of lanes is refused.
fn decode_base64_row(encoded: &str) -> Result<Vec<f32>, EmbedError> {
    use base64::Engine as _;
    let raw = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|e| EmbedError::ProviderDecode {
            provider: PROVIDER_OPENAI,
            detail: format!("an embedding row is not valid base64: {e}"),
        })?;
    if raw.len() % BYTES_PER_LANE != 0 {
        return Err(EmbedError::ProviderDecode {
            provider: PROVIDER_OPENAI,
            detail: format!(
                "an embedding row decoded to {} bytes, which is not a whole number of \
                 {BYTES_PER_LANE}-byte lanes",
                raw.len(),
            ),
        });
    }
    Ok(raw
        .as_chunks::<BYTES_PER_LANE>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

#[derive(Serialize, Debug)]
struct EmbeddingsRequest<'a> {
    model: &'a str,
    input: &'a [&'a str],
    dimensions: u32,
    encoding_format: &'static str,
}

#[derive(Deserialize, Debug)]
struct EmbeddingsResponse {
    data: Vec<EmbeddingRow>,
}

/// A response object with exactly one data field and optional prompt token accounting.
struct MeteredResponse {
    data: Vec<EmbeddingRow>,
    prompt_tokens: Option<u64>,
}

impl<'de> Deserialize<'de> for MeteredResponse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ResponseVisitor;

        impl<'de> Visitor<'de> for ResponseVisitor {
            type Value = MeteredResponse;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an embeddings response object")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut data = None;
                let mut prompt_tokens = None;
                while let Some(field) = map.next_key()? {
                    match field {
                        ResponseField::Data => {
                            if data.is_some() {
                                return Err(de::Error::duplicate_field("data"));
                            }
                            data = Some(map.next_value()?);
                        }
                        ResponseField::Usage if prompt_tokens.is_none() => {
                            prompt_tokens = map.next_value_seed(LenientUsage)?;
                        }
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(MeteredResponse {
                    data: data.ok_or_else(|| de::Error::missing_field("data"))?,
                    prompt_tokens,
                })
            }
        }

        deserializer.deserialize_map(ResponseVisitor)
    }
}

/// Field names used for row decoding and prompt token accounting.
#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum ResponseField {
    Data,
    Usage,
    PromptTokens,
    #[serde(other)]
    Other,
}

/// Reads the first unsigned prompt token count in a usage object.
struct LenientUsage;

/// Accepts any JSON value and counts only an unsigned integer.
struct PromptTokens;

impl<'de> DeserializeSeed<'de> for LenientUsage {
    type Value = Option<u64>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for LenientUsage {
    type Value = Option<u64>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value with optional prompt token usage")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut tokens = None;
        while let Some(field) = map.next_key()? {
            match field {
                ResponseField::PromptTokens if tokens.is_none() => {
                    tokens = map.next_value_seed(PromptTokens)?;
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(tokens)
    }

    fn visit_seq<S: SeqAccess<'de>>(self, seq: S) -> Result<Self::Value, S::Error> {
        PromptTokens.visit_seq(seq)
    }

    fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
}

impl<'de> DeserializeSeed<'de> for PromptTokens {
    type Value = Option<u64>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for PromptTokens {
    type Value = Option<u64>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value with an optional unsigned token count")
    }

    fn visit_u64<E: de::Error>(self, tokens: u64) -> Result<Self::Value, E> {
        Ok(Some(tokens))
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<Self::Value, S::Error> {
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(None)
    }

    fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
}

#[derive(Deserialize, Debug)]
struct EmbeddingRow {
    index: usize,
    embedding: RowPayload,
}

/// How one row's lanes arrived.
#[derive(Deserialize, Debug)]
#[serde(untagged)]
enum RowPayload {
    /// Base64 of the row's raw four-byte little-endian floats.
    Packed(String),
    /// The row's lanes as decimal JSON.
    Lanes(Vec<f32>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn endpoint(name: &str, base_url: &str) -> EmbedEndpoint {
        EmbedEndpoint::new(name, base_url, "text-embedding-3-small", 384)
            .expect("a well-formed endpoint")
    }

    fn client() -> OpenAiEmbeddings {
        OpenAiEmbeddings::new(endpoint("openai", "https://api.openai.com/v1"), "sk-test")
            .expect("a key")
    }

    fn encode_row(lanes: &[f32]) -> String {
        let mut raw = Vec::with_capacity(lanes.len() * BYTES_PER_LANE);
        for lane in lanes {
            raw.extend_from_slice(&lane.to_le_bytes());
        }
        base64::engine::general_purpose::STANDARD.encode(raw)
    }

    fn response(rows: &[(usize, Vec<f32>)]) -> Vec<u8> {
        let data: Vec<serde_json::Value> = rows
            .iter()
            .map(|(index, lanes)| {
                serde_json::json!({
                    "object": "embedding",
                    "index": index,
                    "embedding": encode_row(lanes),
                })
            })
            .collect();
        serde_json::to_vec(&serde_json::json!({
            "object": "list",
            "data": data,
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 8, "total_tokens": 8},
        }))
        .expect("a response body")
    }

    #[test]
    fn embeddings_record_prompt_tokens_when_usage_is_available() {
        // The counters are process-wide and other embedding fixtures decode usage.
        const CHILD: &str = "BRAIN_TEST_EMBEDDING_USAGE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = std::thread::current();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD, "1")
                .args(["--exact", name.name().unwrap()])
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }

        let client = client();
        let baseline = br#"{"data":[{"index":0,"embedding":"AACAPg=="}]}"#;
        let rows = client.decode(baseline).unwrap();
        assert_eq!(rows, vec![vec![0.25]]);

        let metrics = call_metrics::global();
        let kind = CallKind::Embed as usize;
        let enabled = u64::from(brain_telemetry::ENABLED);
        let duplicate_usage = br#","usage":{"prompt_tokens":8},"usage":{"prompt_tokens":5}"#;
        let cases: &[(&[u8], u64)] = &[
            (br#","usage":{"prompt_tokens":8,"total_tokens":8}"#, 8),
            (b"", 0),
            (br#","usage":{"prompt_tokens":"unavailable"}"#, 0),
            (br#","usage":7"#, 0),
            (br#","usage":null"#, 0),
            (br#","usage":[1,2]"#, 0),
            (br#","usage":{"prompt_tokens":-1}"#, 0),
            (br#","usage":{"prompt_tokens":1e400}"#, 0),
            (br#","usage":{"prompt_tokens":{"nested":[1,2]}}"#, 0),
            (br#","usage":{"prompt_tokens":[1,2]}"#, 0),
            (duplicate_usage, 8),
            (br#","usage":"x","usage":{"prompt_tokens":8}"#, 8),
        ];
        for &(usage, tokens) in cases {
            let body = [&baseline[..baseline.len() - 1], usage, b"}"].concat();
            let [input, output] = metrics.snapshot().tokens()[kind];
            assert_eq!(client.decode(&body).unwrap(), rows, "{body:?}");
            assert_eq!(
                metrics.snapshot().tokens()[kind],
                [input + tokens * enabled, output],
                "{body:?}"
            );
        }

        let before = metrics.snapshot().tokens()[kind];
        let sequence = br#"[[{"index":0,"embedding":"AACAPg=="}]]"#;
        assert_eq!(client.decode(sequence).unwrap(), rows);
        assert_eq!(metrics.snapshot().tokens()[kind], before);

        let invalid: &[&[u8]] = &[
            br#"{"usage":{"prompt_tokens":8},"data":[],"data":[]}"#,
            br#"{"usage":{"prompt_tokens":8}}"#,
            br#"{"usage":{"prompt_tokens":8},"data":[{"index":0.5,"embedding":"AACAPg=="}]}"#,
        ];
        for &body in invalid {
            let reference = serde_json::from_slice::<EmbeddingsResponse>(body).unwrap_err();
            let expected = format!("embeddings response JSON decode: {reference}");
            match client.decode(body).unwrap_err() {
                EmbedError::ProviderDecode { detail, .. } => {
                    assert_eq!(detail, expected);
                }
                other => panic!("got {other}"),
            }
            assert_eq!(metrics.snapshot().tokens()[kind], before);
        }
    }

    /// The width asked for is what preserves every layer below the
    /// dispatcher, so it has to be on the wire. Without it the model answers
    /// its native 1536 and the arena refuses the row.
    #[test]
    fn the_request_asks_for_the_width_brain_stores() {
        let body = client().body(&["alpha", "beta"]).expect("a body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("valid JSON");
        assert_eq!(json["dimensions"], 384);
        assert_eq!(json["model"], "text-embedding-3-small");
        assert_eq!(json["input"][0], "alpha");
        assert_eq!(json["input"][1], "beta");
    }

    /// Decimal text for a full response is roughly four times the bytes and
    /// 786 432 float parses, on a runtime this process may have sized at one
    /// thread.
    #[test]
    fn the_request_asks_for_the_compact_encoding() {
        let body = client().body(&["alpha"]).expect("a body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("valid JSON");
        assert_eq!(json["encoding_format"], "base64");
    }

    #[test]
    fn a_row_round_trips_through_the_base64_decode() {
        let lanes: Vec<f32> = (0..384).map(|i| (i as f32) / 384.0 - 0.5).collect();
        let rows = client()
            .decode(&response(&[(0, lanes.clone())]))
            .expect("decode");
        assert_eq!(rows.len(), 1);
        for (got, want) in rows[0].iter().zip(lanes.iter()) {
            assert!((got - want).abs() < f32::EPSILON, "{got} != {want}");
        }
    }

    /// The caller's row `i` is the vector for the caller's text `i`. A
    /// response that arrived out of order and was taken as it came would
    /// store every memory's vector against its neighbour, which nothing
    /// downstream could detect.
    #[test]
    fn rows_are_returned_in_the_order_the_inputs_were_sent() {
        let first = vec![1.0_f32; 384];
        let second = vec![2.0_f32; 384];
        let third = vec![3.0_f32; 384];
        let rows = client()
            .decode(&response(&[
                (2, third.clone()),
                (0, first.clone()),
                (1, second.clone()),
            ]))
            .expect("decode");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0][0], 1.0);
        assert_eq!(rows[1][0], 2.0);
        assert_eq!(rows[2][0], 3.0);
    }

    /// A packed payload that is not a whole number of lanes is not this
    /// model's rows at any width. Taken as it came, the lanes would be a
    /// reinterpretation of someone else's numbers.
    #[test]
    fn a_packed_row_that_is_not_whole_lanes_is_refused() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{"index": 0, "embedding": "AQI="}],
        }))
        .expect("a body");
        let err = client().decode(&body).expect_err("refused");
        match err {
            EmbedError::ProviderDecode { detail, .. } => {
                assert!(detail.contains("2 bytes"), "{detail}");
                assert!(
                    detail.contains(&format!("{BYTES_PER_LANE}-byte lanes")),
                    "{detail}"
                );
            }
            other => panic!("got {other}"),
        }
    }

    /// An endpoint serving decimal lanes and one serving packed lanes serve
    /// the same row.
    #[test]
    fn a_float_array_row_decodes_to_the_same_lanes_as_a_packed_one() {
        let lanes: Vec<f32> = (0..384).map(|i| (i as f32) / 384.0 - 0.5).collect();
        let packed = client()
            .decode(&response(&[(0, lanes.clone())]))
            .expect("packed decode");
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{"index": 0, "embedding": lanes}],
        }))
        .expect("a body");
        let decimal = client().decode(&body).expect("array decode");
        assert_eq!(decimal, packed);
    }

    /// The lanes are returned as served. The width a deployment can store is
    /// the caller's refusal, which is where both widths are known and named.
    #[test]
    fn a_row_of_another_width_is_returned_for_the_caller_to_refuse() {
        let rows = client()
            .decode(&response(&[(0, vec![1.0_f32; 192])]))
            .expect("decode");
        assert_eq!(rows[0].len(), 192);
    }

    /// An endpoint asked for an output it cannot serve answers HTTP 200 with
    /// an empty row. That is no lanes rather than a vector, and the caller's
    /// width refusal is what reports it.
    #[test]
    fn an_empty_lane_array_is_no_lanes() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{"index": 0, "embedding": []}],
        }))
        .expect("a body");
        let rows = client().decode(&body).expect("decode");
        assert_eq!(rows[0].len(), 0);
    }

    /// A row that is neither encoding is refused rather than read as an empty
    /// vector.
    #[test]
    fn a_row_that_is_neither_shape_is_refused() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{"index": 0, "embedding": 7}],
        }))
        .expect("a body");
        let err = client().decode(&body).expect_err("refused");
        assert!(
            matches!(err, EmbedError::ProviderDecode { .. }),
            "got {err}"
        );
    }

    #[test]
    fn a_row_that_is_not_base64_is_refused() {
        let body = serde_json::to_vec(&serde_json::json!({
            "data": [{"object": "embedding", "index": 0, "embedding": "not base64 !!"}],
        }))
        .expect("a body");
        let err = client().decode(&body).expect_err("refused");
        assert!(
            matches!(err, EmbedError::ProviderDecode { .. }),
            "got {err}",
        );
    }

    #[test]
    fn a_body_that_is_not_the_documented_shape_is_refused() {
        let err = client().decode(b"{\"oops\": true}").expect_err("refused");
        assert!(
            matches!(err, EmbedError::ProviderDecode { .. }),
            "got {err}",
        );
    }

    /// The provider name is the one spelling a stored credential and the
    /// model fingerprint use; a second spelling would be a decrypt failure at
    /// runtime rather than a compile error.
    #[test]
    fn the_provider_name_is_the_canonical_one() {
        assert_eq!(client().provider(), PROVIDER_OPENAI);
    }

    /// OpenAI's embedding models are symmetric. A prefix meant for a
    /// BGE-family model would be embedded as content here.
    #[test]
    fn the_query_side_carries_no_prefix() {
        assert_eq!(client().query_prefix(), "");
    }

    /// Both sides of one text are the same vector here, which is what lets a
    /// caller holding the passage vector use it as the query vector instead
    /// of asking for a second one.
    #[test]
    fn the_query_side_is_symmetric() {
        assert!(client().query_is_symmetric());
    }

    #[test]
    fn an_empty_credential_builds_no_client() {
        assert!(
            OpenAiEmbeddings::new(endpoint("openai", "https://api.openai.com/v1"), "").is_none()
        );
    }

    #[test]
    fn a_client_never_renders_its_credential() {
        let rendered = format!("{:?}", client());
        assert!(!rendered.contains("sk-test"), "{rendered}");
        assert!(rendered.contains("api_key_present: true"), "{rendered}");
    }

    /// The path is appended to whatever prefix the operator declared, so an
    /// endpoint that serves embeddings under its own path — a proxy, a
    /// gateway, a local engine — is reachable without a change here.
    #[test]
    fn the_request_goes_to_the_declared_host_under_its_own_prefix() {
        assert_eq!(client().url(), "https://api.openai.com/v1/embeddings");
        let proxied = OpenAiEmbeddings::new(
            endpoint(
                "betterrate",
                "https://api.betterrate.staging.scalerailabs.com/v1",
            ),
            "sk-test",
        )
        .expect("a key");
        assert_eq!(
            proxied.url(),
            "https://api.betterrate.staging.scalerailabs.com/v1/embeddings"
        );
    }

    /// The width asked for is the endpoint's, not a constant here: a registry
    /// entry is the only thing that decides it.
    #[test]
    fn the_request_asks_for_the_width_the_entry_declared() {
        let narrow = OpenAiEmbeddings::new(
            EmbedEndpoint::new("p", "https://h.example/v1", "m", 256).expect("an endpoint"),
            "sk-test",
        )
        .expect("a key");
        let body = narrow.body(&["alpha"]).expect("a body");
        let json: serde_json::Value = serde_json::from_slice(&body).expect("valid JSON");
        assert_eq!(json["dimensions"], 256);
        assert_eq!(json["model"], "m");
    }

    /// An OpenAI-shaped endpoint takes a bearer token. Named here rather than
    /// compiled into the transport so a family that wants another header is a
    /// value on the endpoint and not a second transport.
    #[test]
    fn an_openai_shaped_endpoint_presents_a_bearer_token() {
        assert_eq!(OpenAiEmbeddings::AUTH, AuthScheme::BEARER);
    }

    /// The registry name reaches `Debug` so an operator can tell which entry
    /// is serving, and the credential does not.
    #[test]
    fn debug_names_the_entry_and_no_credential() {
        let rendered = format!("{:?}", client());
        assert!(rendered.contains("openai"), "{rendered}");
        assert!(!rendered.contains("sk-test"), "{rendered}");
    }
}

/// What a first boot against a hosted endpoint has to tell apart, driven
/// through this client over a scripted transport. No provider is contacted and
/// no socket is opened.
#[cfg(test)]
mod boot_surfaces {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    use base64::Engine as _;
    use brain_embed::{Dispatcher, EmbedError, VECTOR_DIM};

    use crate::embedding::dispatcher::ApiDispatcher;
    use crate::embedding::identity::{VectorSpaceReference, IDENTITY_PROBE_INPUTS};
    use crate::embedding::probe::{probe_endpoint, KeyCheck};
    use crate::embedding::transport::{
        EmbedHttpFuture, EmbedHttpRequest, EmbedHttpResponse, EmbedTransport,
    };

    /// Answers each request from a queue and records every body it was asked
    /// to send.
    struct ScriptedTransport {
        answers: Mutex<VecDeque<Result<EmbedHttpResponse, EmbedError>>>,
        requests: Mutex<Vec<Vec<u8>>>,
    }

    impl ScriptedTransport {
        fn new(answers: Vec<Result<EmbedHttpResponse, EmbedError>>) -> Self {
            Self {
                answers: Mutex::new(answers.into()),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn requests(&self) -> Vec<Vec<u8>> {
            self.requests.lock().expect("the request log").clone()
        }
    }

    impl EmbedTransport for ScriptedTransport {
        fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            Box::pin(async move {
                self.requests
                    .lock()
                    .expect("the request log")
                    .push(request.body);
                self.answers
                    .lock()
                    .expect("the response script")
                    .pop_front()
                    .expect("one request, one scripted answer")
            })
        }
    }

    fn encode_row(lanes: &[f32]) -> String {
        let mut raw = Vec::with_capacity(lanes.len() * BYTES_PER_LANE);
        for lane in lanes {
            raw.extend_from_slice(&lane.to_le_bytes());
        }
        base64::engine::general_purpose::STANDARD.encode(raw)
    }

    /// A 200 carrying `rows`, served in whichever encoding the endpoint under
    /// test answers in.
    fn response(rows: &[Vec<f32>], packed: bool) -> EmbedHttpResponse {
        let data: Vec<serde_json::Value> = rows
            .iter()
            .enumerate()
            .map(|(index, lanes)| {
                let embedding = if packed {
                    serde_json::json!(encode_row(lanes))
                } else {
                    serde_json::json!(lanes)
                };
                serde_json::json!({
                    "object": "embedding",
                    "index": index,
                    "embedding": embedding,
                })
            })
            .collect();
        let body = serde_json::json!({
            "object": "list",
            "data": data,
            "model": "text-embedding-v4",
            "usage": {"prompt_tokens": 8, "total_tokens": 8},
        });
        EmbedHttpResponse {
            status: 200,
            retry_after_ms: 0,
            body: serde_json::to_vec(&body).expect("a response body"),
        }
    }

    fn status(status: u16, retry_after_ms: u64, body: &[u8]) -> EmbedHttpResponse {
        EmbedHttpResponse {
            status,
            retry_after_ms,
            body: body.to_vec(),
        }
    }

    /// One distinct unit row per probe input, which is what a working endpoint
    /// answers the probe set with.
    fn unit_rows(width: usize) -> Vec<Vec<f32>> {
        (0..IDENTITY_PROBE_INPUTS.len())
            .map(|index| {
                let mut row = vec![0.0_f32; width];
                row[index] = 1.0;
                row
            })
            .collect()
    }

    fn one_unit_row(width: usize) -> Vec<Vec<f32>> {
        let mut row = vec![0.0_f32; width];
        row[0] = 1.0;
        vec![row]
    }

    /// The client a deployment configured against the hosted model, at the
    /// width this build stores.
    fn client() -> OpenAiEmbeddings {
        OpenAiEmbeddings::new(
            EmbedEndpoint::new(
                "betterrate",
                "https://host.example/v1",
                "text-embedding-v4",
                u32::try_from(VECTOR_DIM).expect("the stored width fits a u32"),
            )
            .expect("a well-formed endpoint"),
            "sk-test",
        )
        .expect("a key")
    }

    fn dispatcher(
        answers: Vec<Result<EmbedHttpResponse, EmbedError>>,
    ) -> (ApiDispatcher<OpenAiEmbeddings>, Arc<ScriptedTransport>) {
        let identity = VectorSpaceReference::measure(&unit_rows(VECTOR_DIM))
            .expect("a space")
            .identity();
        let transport = Arc::new(ScriptedTransport::new(answers));
        let dispatcher = ApiDispatcher::with_transport(
            client(),
            Arc::clone(&transport) as Arc<dyn EmbedTransport>,
            &identity,
        );
        (dispatcher, transport)
    }

    fn one_embed_error(response: EmbedHttpResponse) -> EmbedError {
        let (dispatcher, _transport) = dispatcher(vec![Ok(response)]);
        futures_lite::future::block_on(dispatcher.embed("boot")).expect_err("refused")
    }

    /// The width the arena is bound to is on the wire, so the endpoint answers
    /// in it rather than in whatever its model defaults to.
    #[test]
    fn the_request_carries_the_configured_width() {
        let (dispatcher, transport) =
            dispatcher(vec![Ok(response(&one_unit_row(VECTOR_DIM), true))]);
        futures_lite::future::block_on(dispatcher.embed("boot")).expect("embed");
        let sent = transport.requests();
        assert_eq!(sent.len(), 1, "one embed is one request");
        let json: serde_json::Value = serde_json::from_slice(&sent[0]).expect("a request body");
        assert_eq!(json["dimensions"], VECTOR_DIM);
        assert_eq!(json["encoding_format"], "base64");
        assert_eq!(json["model"], "text-embedding-v4");
        assert_eq!(json["input"][0], "boot");
    }

    /// An endpoint answering decimal lanes serves this deployment: the rows it
    /// returns reach storage as vectors.
    #[test]
    fn a_float_array_response_embeds() {
        let (dispatcher, _transport) =
            dispatcher(vec![Ok(response(&one_unit_row(VECTOR_DIM), false))]);
        let vector = futures_lite::future::block_on(dispatcher.embed("boot")).expect("embed");
        assert_eq!(vector[0], 1.0);
        assert!(vector[1..].iter().all(|lane| *lane == 0.0));
    }

    /// An endpoint answering packed lanes serves the same vector as one
    /// answering decimal lanes for the same row.
    #[test]
    fn a_base64_response_embeds() {
        let (dispatcher, _transport) =
            dispatcher(vec![Ok(response(&one_unit_row(VECTOR_DIM), true))]);
        let vector = futures_lite::future::block_on(dispatcher.embed("boot")).expect("embed");
        assert_eq!(vector[0], 1.0);
        assert!(vector[1..].iter().all(|lane| *lane == 0.0));
    }

    /// A row of any other width is refused naming the width the arena stores
    /// and the width that arrived, in either encoding. Nothing is truncated to
    /// fit and nothing is padded out.
    #[test]
    fn a_response_of_another_width_is_refused_naming_both_widths() {
        for packed in [false, true] {
            let err = one_embed_error(response(&one_unit_row(VECTOR_DIM + 4), packed));
            match &err {
                EmbedError::OutputDimMismatch { expected, got } => {
                    assert_eq!(*expected, VECTOR_DIM);
                    assert_eq!(*got, VECTOR_DIM + 4);
                }
                other => panic!("got {other}"),
            }
            let rendered = err.to_string();
            assert!(rendered.contains(&VECTOR_DIM.to_string()), "{rendered}");
            assert!(
                rendered.contains(&(VECTOR_DIM + 4).to_string()),
                "{rendered}"
            );
        }
    }

    /// A throttle is a throttle, and carries the wait the endpoint asked for.
    #[test]
    fn a_throttle_is_a_rate_limit() {
        let err = one_embed_error(status(429, 2_500, b"throttled"));
        assert!(
            matches!(
                err,
                EmbedError::ProviderRateLimit {
                    retry_after_ms: 2_500,
                    ..
                }
            ),
            "got {err}"
        );
    }

    /// A refused credential is an auth failure, which no retry resolves.
    #[test]
    fn a_refused_credential_is_an_auth_failure() {
        let err = one_embed_error(status(401, 0, b"unauthorised"));
        assert!(matches!(err, EmbedError::ProviderAuth { .. }), "got {err}");
    }

    /// A 200 that is not an embeddings response is a decode failure, not a
    /// width failure and not a vector.
    #[test]
    fn a_malformed_body_is_a_decode_failure() {
        let err = one_embed_error(status(200, 0, br#"{"oops":true}"#));
        assert!(
            matches!(err, EmbedError::ProviderDecode { .. }),
            "got {err}"
        );
    }

    /// A boot that refuses to start says which of the four happened: a width
    /// the arena cannot store, a throttle, a refused credential and an
    /// unreadable body are four errors and never one.
    #[test]
    fn the_four_boot_surfaces_are_four_different_errors() {
        let width = one_embed_error(response(&one_unit_row(VECTOR_DIM + 4), false));
        let throttle = one_embed_error(status(429, 2_500, b"throttled"));
        let auth = one_embed_error(status(401, 0, b"unauthorised"));
        let decode = one_embed_error(status(200, 0, br#"{"oops":true}"#));
        assert!(
            matches!(width, EmbedError::OutputDimMismatch { .. }),
            "{width}"
        );
        assert!(
            matches!(throttle, EmbedError::ProviderRateLimit { .. }),
            "{throttle}"
        );
        assert!(matches!(auth, EmbedError::ProviderAuth { .. }), "{auth}");
        assert!(
            matches!(decode, EmbedError::ProviderDecode { .. }),
            "{decode}"
        );
        let kinds = [
            std::mem::discriminant(&width),
            std::mem::discriminant(&throttle),
            std::mem::discriminant(&auth),
            std::mem::discriminant(&decode),
        ];
        for (i, left) in kinds.iter().enumerate() {
            for right in &kinds[i + 1..] {
                assert_ne!(left, right, "two boot surfaces collapsed into one error");
            }
        }
    }

    /// A first boot against an endpoint that answers another width is refused,
    /// naming the width asked for and the width served.
    #[test]
    fn a_first_boot_against_a_wrong_width_endpoint_names_both_widths() {
        let rows = unit_rows(VECTOR_DIM + 4);
        let transport =
            ScriptedTransport::new(vec![Ok(response(&rows, true)), Ok(response(&rows, true))]);
        let verdict = futures_lite::future::block_on(probe_endpoint(&client(), &transport));
        match verdict {
            KeyCheck::Rejected(detail) => {
                assert!(detail.contains(&VECTOR_DIM.to_string()), "{detail}");
                assert!(detail.contains(&(VECTOR_DIM + 4).to_string()), "{detail}");
                assert!(detail.contains("dimensions"), "{detail}");
            }
            other => panic!("got {other:?}"),
        }
    }

    /// A throttled probe says nothing about the credential, so the verdict is
    /// that nothing was learned rather than a refusal.
    #[test]
    fn a_first_boot_that_was_throttled_is_inconclusive() {
        let transport = ScriptedTransport::new(vec![Ok(status(429, 2_500, b"throttled"))]);
        let verdict = futures_lite::future::block_on(probe_endpoint(&client(), &transport));
        assert!(
            matches!(verdict, KeyCheck::Inconclusive(_)),
            "got {verdict:?}"
        );
    }

    /// A probe whose credential was refused is terminal: the same credential
    /// is presented on every later call.
    #[test]
    fn a_first_boot_whose_credential_was_refused_is_rejected() {
        let transport = ScriptedTransport::new(vec![Ok(status(401, 0, b"unauthorised"))]);
        let verdict = futures_lite::future::block_on(probe_endpoint(&client(), &transport));
        assert!(matches!(verdict, KeyCheck::Rejected(_)), "got {verdict:?}");
    }

    /// An endpoint that answers decimal lanes binds a vector space on a first
    /// boot, at the width it was asked for.
    #[test]
    fn a_first_boot_against_a_float_array_endpoint_binds_a_space() {
        let rows = unit_rows(VECTOR_DIM);
        let transport =
            ScriptedTransport::new(vec![Ok(response(&rows, false)), Ok(response(&rows, false))]);
        let verdict = futures_lite::future::block_on(probe_endpoint(&client(), &transport));
        match verdict {
            KeyCheck::Ok(caps) => assert_eq!(caps.lanes, VECTOR_DIM),
            other => panic!("got {other:?}"),
        }
    }

    /// An endpoint that answers packed lanes binds the same vector space as
    /// one answering decimal lanes, because the lanes are the space.
    #[test]
    fn both_encodings_bind_one_vector_space() {
        let rows = unit_rows(VECTOR_DIM);
        let packed =
            ScriptedTransport::new(vec![Ok(response(&rows, true)), Ok(response(&rows, true))]);
        let decimal =
            ScriptedTransport::new(vec![Ok(response(&rows, false)), Ok(response(&rows, false))]);
        let from_packed = futures_lite::future::block_on(probe_endpoint(&client(), &packed));
        let from_decimal = futures_lite::future::block_on(probe_endpoint(&client(), &decimal));
        match (from_packed, from_decimal) {
            (KeyCheck::Ok(a), KeyCheck::Ok(b)) => assert!(
                a.vector_space.compare(&b.vector_space).is_same(),
                "one set of lanes is one space whichever encoding carried it",
            ),
            other => panic!("got {other:?}"),
        }
    }
}
