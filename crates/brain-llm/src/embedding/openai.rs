//! An OpenAI-shaped embeddings client.
//!
//! POST `<base_url>/embeddings`, with the deployment's own credential. The
//! host is whichever one the selected
//! [`EmbedEndpoint`](crate::embedding::endpoint::EmbedEndpoint) names: OpenAI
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
//!   "dimensions": 384,
//!   "encoding_format": "base64"
//! }
//! ```
//!
//! `dimensions` is supported on `text-embedding-3` and later models, and
//! truncates the model's native width — 1536 on `-small`, 3072 on `-large` —
//! to the width asked for. 384 is what Brain stores, so every layer below the
//! dispatcher is untouched: the arena slot, `memory_vectors`, the HNSW graph,
//! the PQ codebook, the WAL record and the `ENCODE_VECTOR_DIRECT` wire
//! contract all keep the width they have.
//!
//! `encoding_format: "base64"` returns each row as base64 of its raw
//! four-byte floats rather than as decimal text. At 384 lanes that is 2048
//! characters a row against roughly 4.6 KB of decimal, so a 2048-row response
//! is about 4 MB rather than 9.4 MB, and the decode is a byte copy rather than
//! 786 432 float parses. That matters because the decode runs on the provider
//! runtime, which this process may have sized at a single thread.
//!
//! ## Wire shape (response)
//!
//! ```json
//! {
//!   "object": "list",
//!   "data": [
//!     {"object": "embedding", "index": 0, "embedding": "<base64>"}
//!   ],
//!   "model": "text-embedding-3-small",
//!   "usage": {"prompt_tokens": 8, "total_tokens": 8}
//! }
//! ```
//!
//! Rows are ordered by `index`, which the decode sorts on rather than
//! assuming: the caller's row `i` is the vector for the caller's text `i`, and
//! a response that arrived in another order would otherwise store each
//! memory's vector against its neighbour.
//!
//! ## Input length
//!
//! Each input may carry 8192 tokens, where the built-in model truncates at
//! 512. The whole text is sent: the 512-token cap is a property of
//! BGE-small's positional embeddings, not of what Brain stores, and the two
//! models answer different vectors for the same memory whatever is sent —
//! WordPiece tokens and the provider's BPE tokens do not count the same text
//! the same way, so no truncation here reproduces the local vector. A memory
//! beyond 8192 tokens is refused by the provider with a 400.

use serde::{Deserialize, Serialize};

use brain_embed::EmbedError;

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

    fn decode(&self, body: &[u8]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let payload: EmbeddingsResponse =
            serde_json::from_slice(body).map_err(|e| EmbedError::ProviderDecode {
                provider: PROVIDER_OPENAI,
                detail: format!("embeddings response JSON decode: {e}"),
            })?;
        let mut data = payload.data;
        data.sort_unstable_by_key(|row| row.index);
        data.iter()
            .map(|row| decode_base64_row(&row.embedding, self.endpoint.dimensions()))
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
}

/// Decode one base64 row into its lanes.
///
/// The payload is the row's raw four-byte floats, little-endian. A payload
/// that is not exactly `dimensions * 4` bytes is refused: that is what a
/// response of another width, or of another element size, looks like.
fn decode_base64_row(encoded: &str, dimensions: u32) -> Result<Vec<f32>, EmbedError> {
    use base64::Engine as _;
    let raw = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|e| EmbedError::ProviderDecode {
            provider: PROVIDER_OPENAI,
            detail: format!("an embedding row is not valid base64: {e}"),
        })?;
    let expected = dimensions as usize * BYTES_PER_LANE;
    if raw.len() != expected {
        return Err(EmbedError::ProviderDecode {
            provider: PROVIDER_OPENAI,
            detail: format!(
                "an embedding row decoded to {} bytes; {dimensions} lanes of \
                 {BYTES_PER_LANE} bytes is {expected}",
                raw.len()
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

#[derive(Deserialize, Debug)]
struct EmbeddingRow {
    index: usize,
    embedding: String,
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

    /// A row of another element size, or of another width, decodes to a byte
    /// count that cannot be the width asked for. Taken as it came, the lanes
    /// would be a reinterpretation of someone else's numbers.
    #[test]
    fn a_row_of_the_wrong_byte_length_is_refused() {
        let err = client()
            .decode(&response(&[(0, vec![1.0_f32; 192])]))
            .expect_err("refused");
        match err {
            EmbedError::ProviderDecode { detail, .. } => {
                assert!(detail.contains("768"), "{detail}");
                assert!(detail.contains("1536"), "{detail}");
            }
            other => panic!("got {other}"),
        }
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
