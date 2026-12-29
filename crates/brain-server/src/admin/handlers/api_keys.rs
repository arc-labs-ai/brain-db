//! Admin HTTP routes for scope-bound API keys.
//!
//! Three actions:
//!
//! - `POST /v1/api-keys` — mint a key. Body is JSON with exactly one of
//!   `space` / `space_id_hex`, plus `namespace`, `permissions` (string array
//!   or `u32` bitfield), and
//!   optional `user_id_hex` / `org_id_hex`. The user identity must be non-zero
//!   and defaults to a random UUID v4. The org audit tag defaults to zero.
//!   Minting binds the namespace name, the space and the
//!   permissions onto the key row; it does NOT intern the namespace. The
//!   interned `NamespaceId` is allocated on the key's first dispatched
//!   operation — not at mint, and not at AUTH: a connection can hand back
//!   diagnostics naming this namespace while the shard's metadata store
//!   still has no row for it. The reply carries the raw secret
//!   once — never again.
//! - `GET /v1/api-keys?space=…` — list keys for the given space.
//! - `DELETE /v1/api-keys/<hex>` — revoke a key by hex key-hash.
//!
//! All three are admin-only and intended to be reached over the
//! loopback / mTLS-fronted admin listener.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_http::body::{read_to_bytes, ResponseBody, MAX_BODY_BYTES};
use brain_metadata::api_keys::bits;
use brain_metadata::namespace::{validate_namespace_name, InvalidNamespaceName};
use bytes::Bytes;
use http::{Method, Request, Response, StatusCode};
use hyper::body::{Body, Incoming};
use serde::{Deserialize, Serialize};

use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;
use crate::auth::{hex32, AuthStore};

const API_KEY_SPACE_MAX_BYTES: usize = 256;
const API_KEY_MAY_ACT_MAX_ENTRIES: usize = 256;

/// JSON body of `POST /v1/api-keys`.
#[derive(Debug, Deserialize)]
struct MintBody {
    /// 32 hex chars; optional. Reserved audit tag, all-zero when omitted
    /// (the locked design dropped org_id as an identity dimension).
    #[serde(default)]
    org_id_hex: Option<String>,
    /// 32 hex chars; optional. Random UUID v4 when omitted. Zero is invalid.
    #[serde(default)]
    user_id_hex: Option<String>,
    /// Structured space string; mutually exclusive with `space_id_hex`.
    #[serde(default)]
    space: Option<String>,
    /// 32 hex chars = 16 bytes; mutually exclusive with `space`.
    #[serde(default)]
    space_id_hex: Option<String>,
    /// Schema namespace ("acme", "brain", …).
    namespace: String,
    /// Either a list of named permissions or a raw `u32` bitfield.
    permissions: PermissionsSpec,
    /// Allowlist of namespaces this key may act *for* under the `ACT_AS`
    /// grant. Only meaningful when the resolved permission set carries the
    /// `ACT_AS` bit; empty (the default) for every ordinary key. A single
    /// `"*"` entry grants delegation across all namespaces to an explicitly
    /// marked internal service principal.
    #[serde(default)]
    may_act: Vec<String>,
    /// Opt-in marker for an internal service principal, such as gateway or
    /// metadata. Wildcard `may_act` requires this marker. Ordinary keys
    /// enumerate the namespaces they may act for.
    #[serde(default)]
    service_principal: bool,
}

#[derive(Debug)]
enum MintBodyRefused {
    Malformed(serde_json::Error),
    Namespace(InvalidNamespaceName),
    SpaceTooLong {
        max: usize,
    },
    TooManyMayAct {
        max: usize,
    },
    MayActEntry {
        index: usize,
        cause: InvalidNamespaceName,
    },
}

impl MintBodyRefused {
    fn into_response(self) -> Response<ResponseBody> {
        let message = match self {
            Self::Malformed(cause) => format!("invalid JSON body: {cause}\n"),
            Self::Namespace(cause) => format!("{cause}\n"),
            Self::SpaceTooLong { max } => format!("space exceeds {max} bytes\n"),
            Self::TooManyMayAct { max } => format!("may_act exceeds {max} entries\n"),
            Self::MayActEntry { index, cause } => format!("may_act[{index}]: {cause}\n"),
        };
        error_response(StatusCode::BAD_REQUEST, &message)
    }
}

impl MintBody {
    fn parse(body: &[u8]) -> Result<Self, MintBodyRefused> {
        let parsed: Self = serde_json::from_slice(body).map_err(MintBodyRefused::Malformed)?;
        validate_namespace_name(&parsed.namespace).map_err(MintBodyRefused::Namespace)?;
        if parsed
            .space
            .as_ref()
            .is_some_and(|space| space.len() > API_KEY_SPACE_MAX_BYTES)
        {
            return Err(MintBodyRefused::SpaceTooLong {
                max: API_KEY_SPACE_MAX_BYTES,
            });
        }
        if parsed.may_act.len() > API_KEY_MAY_ACT_MAX_ENTRIES {
            return Err(MintBodyRefused::TooManyMayAct {
                max: API_KEY_MAY_ACT_MAX_ENTRIES,
            });
        }
        for (index, entry) in parsed.may_act.iter().enumerate() {
            if entry != "*" {
                validate_namespace_name(entry)
                    .map_err(|cause| MintBodyRefused::MayActEntry { index, cause })?;
            }
        }
        Ok(parsed)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum PermissionsSpec {
    Bits(u32),
    Names(Vec<String>),
}

impl PermissionsSpec {
    fn resolve(&self) -> Result<u32, String> {
        match self {
            Self::Bits(n) => Ok(*n),
            Self::Names(list) => {
                let mut bitset: u32 = 0;
                for name in list {
                    let bit = match name.to_ascii_uppercase().as_str() {
                        "ENCODE" => bits::ENCODE, // protocol-token: API key capability
                        "RECALL" => bits::RECALL, // protocol-token: API key capability
                        "FORGET" => bits::FORGET, // protocol-token: API key capability
                        "LINK" => bits::LINK,     // protocol-token: API key capability
                        "SCHEMA_UPLOAD" => bits::SCHEMA_UPLOAD,
                        "ADMIN" => bits::ADMIN, // protocol-token: API key capability
                        "ACT_AS" => bits::ACT_AS,
                        "LLM_CREDENTIAL" => bits::LLM_CREDENTIAL,
                        "RESOLVE" => bits::RESOLVE, // protocol-token: API key capability
                        "INTROSPECT" => bits::INTROSPECT, // protocol-token: API key capability
                        "SCHEMA_ADMIN" => bits::SCHEMA_ADMIN,
                        "MAINTENANCE" => bits::MAINTENANCE, // protocol-token: API key capability
                        "STANDARD_SPACE" => bits::STANDARD_SPACE,
                        "READ_ONLY" => bits::READ_ONLY,
                        "READ_WRITE" => bits::READ_WRITE,
                        "FULL" => bits::FULL, // protocol-token: API key capability
                        other => return Err(format!("unknown permission: {other:?}")),
                    };
                    bitset |= bit;
                }
                Ok(bitset)
            }
        }
    }
}

/// Reply shape for `POST /v1/api-keys`.
#[derive(Debug, Serialize)]
struct MintReply {
    /// `brain_<base64url>` — the secret. Never logged, never echoed
    /// back later. The caller must store this themselves.
    secret: String,
    /// Hex of `BLAKE3(secret)`. Use this to revoke later.
    key_hash_hex: String,
}

/// Single row in `GET /v1/api-keys?space=…`.
#[derive(Debug, Serialize)]
struct ApiKeyView {
    key_hash_hex: String,
    org_id_hex: String,
    user_id_hex: String,
    space_id_hex: String,
    namespace: String,
    permissions: u32,
    created_at_unix_nanos: u64,
    last_used_at_unix_nanos: u64,
    revoked: bool,
}

#[derive(Debug, Serialize)]
struct ListReply {
    keys: Vec<ApiKeyView>,
}

/// Dispatch entry: routed at `/v1/api-keys` for POST + GET, and at
/// `/v1/api-keys/` prefix for DELETE.
pub async fn handle(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    match req.method().clone() {
        Method::POST => mint(req.into_body(), &state.auth_store).await,
        Method::GET => list(req, state).await,
        Method::DELETE => revoke(req, state).await,
        _ => Ok(brain_http::problem::method_not_allowed("DELETE, GET, POST")),
    }
}

/// Mint a key with a space of at most 256 bytes and at most 256
/// may_act entries. Each entry must be a namespace name or "*", the
/// wildcard reserved for internal service principals. Invalid values return 400.
async fn mint<B>(body: B, auth_store: &AuthStore) -> brain_http::Result<Response<ResponseBody>>
where
    B: Body<Data = Bytes>,
    B::Error: Into<brain_http::Error>,
{
    // Bounded read: an unbounded `collect()` here would let a malicious
    // multi-GB body OOM-kill the whole process (shards + admin share it).
    let body = match read_bounded_body(body).await {
        Ok(b) => b,
        Err(e) => return Ok(map_body_error(e)),
    };
    let parsed = match MintBody::parse(&body) {
        Ok(b) => b,
        Err(failure) => return Ok(failure.into_response()),
    };
    let org_id = match parsed.org_id_hex.as_deref() {
        Some(s) => match parse_16(s) {
            Ok(b) => b,
            Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &msg)),
        },
        None => [0u8; 16],
    };
    let user_id = match parsed.user_id_hex.as_deref() {
        Some(s) => match parse_16(s) {
            Ok(b) => b,
            Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &msg)),
        },
        None => *uuid::Uuid::new_v4().as_bytes(),
    };
    if user_id == [0; 16] {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "user_id must not be all zero",
        ));
    }
    let space_id = match resolve_space_id(
        &parsed.namespace,
        parsed.space.as_deref(),
        parsed.space_id_hex.as_deref(),
    ) {
        Ok(b) => b,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &msg)),
    };
    let permissions = match parsed.permissions.resolve() {
        Ok(b) => b,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let space_name = parsed.space.clone();
    // `may_act` is only meaningful under the ACT_AS grant. Reject the two
    // incoherent shapes: a `may_act` list without ACT_AS (the allowlist
    // would never be consulted), and an ACT_AS grant with an empty
    // allowlist (the key could never act for anyone — a useless, and
    // likely mistaken, grant).
    let has_act_as = permissions & bits::ACT_AS != 0;
    if !parsed.may_act.is_empty() && !has_act_as {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "may_act is only valid together with the ACT_AS permission\n",
        ));
    }
    if has_act_as && parsed.may_act.is_empty() {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "ACT_AS grant requires a non-empty may_act allowlist\n",
        ));
    }
    // Cross-namespace wildcard delegation requires an explicit internal
    // service-principal mint.
    if parsed.may_act.iter().any(|ns| ns == "*") && !parsed.service_principal {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "wildcard may_act = [\"*\"] requires service_principal=true for an internal \
             service principal. Customer keys must enumerate their namespaces.\n",
        ));
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    let minted = match auth_store.mint_with_space_name(
        org_id,
        user_id,
        parsed.namespace,
        space_id,
        space_name,
        permissions,
        parsed.may_act,
        now,
    ) {
        Ok(m) => m,
        Err(e) => {
            return Ok(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("mint failed: {e}\n"),
            ))
        }
    };
    let reply = MintReply {
        secret: minted.formatted(),
        key_hash_hex: hex32(&minted.key_hash),
    };
    let body = serde_json::to_string(&reply).unwrap_or_else(|_| "{}".into());
    Ok(json_response(StatusCode::CREATED, body))
}

async fn list(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let query = req.uri().query().unwrap_or("");
    let space_hex = query
        .split('&')
        .find_map(|kv| kv.strip_prefix("space="))
        .unwrap_or("");
    if space_hex.is_empty() {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "missing ?space=<32-hex-space-id>\n",
        ));
    }
    let space_id = match parse_16(space_hex) {
        Ok(b) => b,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &msg)),
    };
    let rows = match state.auth_store.list_for_space(&space_id) {
        Ok(r) => r,
        Err(e) => {
            return Ok(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("list failed: {e}\n"),
            ))
        }
    };
    let keys = rows
        .into_iter()
        .map(|r| ApiKeyView {
            key_hash_hex: hex32(&r.key_hash),
            org_id_hex: hex16(&r.org_id),
            user_id_hex: hex16(&r.user_id),
            space_id_hex: hex16(&r.space_id),
            namespace: r.namespace,
            permissions: r.permissions,
            created_at_unix_nanos: r.created_at_unix_nanos,
            last_used_at_unix_nanos: r.last_used_at_unix_nanos,
            revoked: r.revoked,
        })
        .collect();
    let body = serde_json::to_string(&ListReply { keys }).unwrap_or_else(|_| "{}".into());
    Ok(json_response(StatusCode::OK, body))
}

async fn revoke(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    let path = req.uri().path();
    let key_hash_hex = path.trim_start_matches("/v1/api-keys/");
    if key_hash_hex.is_empty() {
        return Ok(error_response(
            StatusCode::BAD_REQUEST,
            "missing key hash in path\n",
        ));
    }
    let key_hash = match parse_32(key_hash_hex) {
        Ok(b) => b,
        Err(msg) => return Ok(error_response(StatusCode::BAD_REQUEST, &msg)),
    };
    match state.auth_store.revoke(&key_hash) {
        Ok(true) => Ok(error_response(StatusCode::NO_CONTENT, "")),
        Ok(false) => Ok(error_response(StatusCode::NOT_FOUND, "key not found\n")),
        Err(e) => Ok(error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("revoke failed: {e}\n"),
        )),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Read a request body into memory, bounded by [`MAX_BODY_BYTES`]. Routing
/// every body-reading admin handler through this guard keeps an unbounded
/// `collect()` from OOM-killing the shared process. Map the error to a
/// client response with [`map_body_error`].
async fn read_bounded_body<B>(body: B) -> brain_http::Result<Bytes>
where
    B: Body<Data = Bytes>,
    B::Error: Into<brain_http::Error>,
{
    read_to_bytes(body, MAX_BODY_BYTES).await
}

fn map_body_error(e: brain_http::Error) -> Response<ResponseBody> {
    match e {
        brain_http::Error::BodyTooLarge { limit, .. } => error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("request body exceeds {limit} bytes\n"),
        ),
        _ => error_response(StatusCode::BAD_REQUEST, "failed to read request body\n"),
    }
}

fn parse_16(s: &str) -> Result<[u8; 16], String> {
    decode_hex_bytes::<16>(s).map_err(|msg| msg + "\n")
}

fn resolve_space_id(
    namespace: &str,
    space: Option<&str>,
    space_id_hex: Option<&str>,
) -> Result<[u8; 16], String> {
    let space_id =
        match (space, space_id_hex) {
            (Some(_), Some(_)) => return Err(
                "space and space_id_hex conflict: exactly one must be present (both provided)\n"
                    .into(),
            ),
            (None, None) => return Err(
                "space and space_id_hex conflict: exactly one must be present (neither provided)\n"
                    .into(),
            ),
            (Some(space), None) => brain_core::SpaceId::derive_from_string(namespace, space).into(),
            (None, Some(space_id_hex)) => parse_16(space_id_hex)?,
        };
    if space_id == [0u8; 16] {
        return Err("nil space id is reserved and a key must name a real space\n".into());
    }
    Ok(space_id)
}

fn parse_32(s: &str) -> Result<[u8; 32], String> {
    decode_hex_bytes::<32>(s).map_err(|msg| msg + "\n")
}

fn decode_hex_bytes<const N: usize>(s: &str) -> Result<[u8; N], String> {
    if s.len() != N * 2 {
        return Err(format!("expected {} hex chars, got {}", N * 2, s.len()));
    }
    let mut out = [0u8; N];
    for (i, byte) in out.iter_mut().enumerate() {
        let hi = hex_nibble(s.as_bytes()[i * 2])?;
        let lo = hex_nibble(s.as_bytes()[i * 2 + 1])?;
        *byte = (hi << 4) | lo;
    }
    Ok(out)
}

fn hex_nibble(c: u8) -> Result<u8, String> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        other => Err(format!("invalid hex character: {:?}", other as char)),
    }
}

fn hex16(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use hyper::body::{Frame, SizeHint};

    #[tokio::test]
    async fn mint_without_user_id_stores_a_fresh_uuid_v4() {
        let dir = tempfile::tempdir().unwrap();
        let store = AuthStore::open(dir.path().join("api_keys.redb")).unwrap();
        let body = Bytes::from_static(
            br#"{"namespace":"acme","permissions":["ENCODE"],"space_id_hex":"11111111111111111111111111111111"}"#,
        );
        for _ in 0..2 {
            let response = mint(http_body_util::Full::new(body.clone()), &store)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::CREATED);
        }

        let rows = store.list_for_space(&[0x11; 16]).unwrap();
        assert_eq!(rows.len(), 2);
        assert_ne!(rows[0].user_id, rows[1].user_id);
        for row in rows {
            let id = uuid::Uuid::from_bytes(row.user_id);
            assert_eq!(id.get_version_num(), 4);
            assert_eq!(
                row.space_name(),
                None,
                "opaque space IDs have no display name"
            );
        }
    }

    #[tokio::test]
    async fn api_keys_mint_structured_space_persists_its_exact_name() {
        let dir = tempfile::tempdir().unwrap();
        let store = AuthStore::open(dir.path().join("api_keys.redb")).unwrap();
        let space_name = "acme:worker";
        let space_id: [u8; 16] = brain_core::SpaceId::derive_from_string("acme", space_name).into();
        let body = serde_json::to_vec(&serde_json::json!({
            "namespace": "acme",
            "permissions": ["ENCODE"],
            "space": space_name,
        }))
        .unwrap();
        let response = mint(http_body_util::Full::new(Bytes::from(body)), &store)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::CREATED);

        let rows = store.list_for_space(&space_id).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].space_name(), Some(space_name));
    }

    #[tokio::test]
    async fn mint_with_zero_user_id_returns_400_without_storing_a_key() {
        let dir = tempfile::tempdir().unwrap();
        let store = AuthStore::open(dir.path().join("api_keys.redb")).unwrap();
        let body = Bytes::from_static(
            br#"{"namespace":"acme","permissions":["ENCODE"],"space_id_hex":"11111111111111111111111111111111","user_id_hex":"00000000000000000000000000000000"}"#,
        );
        let response = mint(http_body_util::Full::new(body), &store).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = read_to_bytes(response.into_body(), MAX_BODY_BYTES)
            .await
            .unwrap();
        let problem: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(problem["detail"], "user_id must not be all zero");
        assert!(store.list_for_space(&[0x11; 16]).unwrap().is_empty());
    }

    #[test]
    fn mint_space_limit_is_measured_in_bytes() {
        let space = format!("{}a\0", "é".repeat(127));
        let mut body = serde_json::json!({
            "namespace": "acme",
            "permissions": ["RECALL"],
            "space": &space,
        });
        assert!(MintBody::parse(body.to_string().as_bytes()).is_ok());

        body["space"] = format!("{space}a").into();
        let err = MintBody::parse(body.to_string().as_bytes()).unwrap_err();
        assert!(matches!(err, MintBodyRefused::SpaceTooLong { max: 256 }));
    }

    #[test]
    fn mint_may_act_limit_is_measured_in_entries() {
        let mut body = serde_json::json!({
            "namespace": "acme",
            "permissions": ["ACT_AS"],
            "space": "support",
            "may_act": vec!["acme"; 256],
        });
        assert!(MintBody::parse(body.to_string().as_bytes()).is_ok());

        body["may_act"] = serde_json::json!(vec!["acme"; 257]);
        let err = MintBody::parse(body.to_string().as_bytes()).unwrap_err();
        assert!(matches!(err, MintBodyRefused::TooManyMayAct { max: 256 }));
    }

    #[test]
    fn mint_may_act_rejects_an_invalid_namespace_at_its_index() {
        let body = serde_json::json!({
            "namespace": "acme",
            "permissions": ["ACT_AS"],
            "space": "support",
            "may_act": ["acme", "invalid.name"],
        });
        let err = MintBody::parse(body.to_string().as_bytes()).unwrap_err();
        assert!(matches!(
            err,
            MintBodyRefused::MayActEntry {
                index: 1,
                cause: InvalidNamespaceName::Shape,
            }
        ));
    }

    #[test]
    fn mint_body_rejects_malformed_json_and_invalid_namespace() {
        assert!(matches!(
            MintBody::parse(b"{"),
            Err(MintBodyRefused::Malformed(cause)) if cause.is_eof()
        ));
        assert!(matches!(
            MintBody::parse(br#"{"namespace":"","permissions":["RECALL"]}"#),
            Err(MintBodyRefused::Namespace(InvalidNamespaceName::Empty))
        ));
    }

    #[tokio::test]
    async fn mint_body_refused_renders_400_with_same_text() {
        let malformed = serde_json::from_slice::<MintBody>(b"{").unwrap_err();
        let cases = [
            (
                MintBodyRefused::Malformed(malformed),
                "invalid JSON body: EOF while parsing an object at line 1 column 1",
            ),
            (
                MintBodyRefused::Namespace(InvalidNamespaceName::Empty),
                "a namespace name must not be empty",
            ),
            (
                MintBodyRefused::SpaceTooLong { max: 256 },
                "space exceeds 256 bytes",
            ),
            (
                MintBodyRefused::TooManyMayAct { max: 256 },
                "may_act exceeds 256 entries",
            ),
            (
                MintBodyRefused::MayActEntry {
                    index: 1,
                    cause: InvalidNamespaceName::Shape,
                },
                "may_act[1]: a namespace name must match [a-z0-9][a-z0-9_-]*",
            ),
        ];
        for (failure, expected) in cases {
            let response = failure.into_response();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let body = read_to_bytes(response.into_body(), MAX_BODY_BYTES)
                .await
                .unwrap();
            let expected_body = format!(
                "{{\"type\":\"about:blank\",\"title\":\"Bad Request\",\"status\":400,\
                 \"detail\":\"{expected}\"}}\n"
            );
            assert_eq!(body.as_ref(), expected_body.as_bytes());
        }
    }

    /// A body that lies about being enormous but yields no data. Proves the
    /// bounded reader rejects on the size-hint cheap path — before buffering
    /// a single byte — so a hostile `Content-Length` can't OOM the process.
    struct HugeBody;

    impl Body for HugeBody {
        type Data = Bytes;
        type Error = brain_http::Error;

        fn poll_frame(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
            // Must never be polled: rejection happens before any read.
            panic!("invariant: oversize body must be rejected before buffering");
        }

        fn size_hint(&self) -> SizeHint {
            let mut sh = SizeHint::new();
            sh.set_upper(u64::MAX);
            sh
        }
    }

    #[tokio::test]
    async fn oversize_body_rejected_without_buffering() {
        let err = read_bounded_body(HugeBody)
            .await
            .expect_err("oversize body must be rejected");
        // Rejected via the size-hint cheap path — HugeBody::poll_frame would
        // have panicked had the reader tried to buffer.
        assert!(matches!(err, brain_http::Error::BodyTooLarge { .. }));
        // And the client-facing mapping is a 413.
        assert_eq!(map_body_error(err).status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn body_at_limit_is_accepted() {
        use http_body_util::Full;
        let body = Full::new(Bytes::from(vec![0u8; 64]));
        let bytes = read_bounded_body(body).await.expect("small body accepted");
        assert_eq!(bytes.len(), 64);
    }

    // -----------------------------------------------------------------
    // The permission-name table
    // -----------------------------------------------------------------

    /// Every single-bit permission, paired with the name the mint must accept.
    ///
    /// Adding a bit to `brain_metadata::api_keys::bits` without adding it here
    /// makes the bit unreachable through the documented mint route — it can
    /// then only be granted by `FULL` (which also grants `ADMIN`) or by the
    /// undocumented raw-`u32` form. `LLM_CREDENTIAL` shipped in exactly that
    /// state, so the pairing is asserted rather than assumed.
    const NAMED_BITS: &[(&str, u32)] = &[
        ("ENCODE", bits::ENCODE),
        ("RECALL", bits::RECALL),
        ("FORGET", bits::FORGET),
        ("LINK", bits::LINK),
        ("SCHEMA_UPLOAD", bits::SCHEMA_UPLOAD),
        ("ADMIN", bits::ADMIN),
        ("ACT_AS", bits::ACT_AS),
        ("LLM_CREDENTIAL", bits::LLM_CREDENTIAL),
        ("RESOLVE", bits::RESOLVE),
        ("INTROSPECT", bits::INTROSPECT),
        ("SCHEMA_ADMIN", bits::SCHEMA_ADMIN),
        ("MAINTENANCE", bits::MAINTENANCE),
    ];

    #[test]
    fn every_named_permission_resolves_to_its_bit() {
        for (name, bit) in NAMED_BITS {
            let spec = PermissionsSpec::Names(vec![(*name).to_string()]);
            assert_eq!(
                spec.resolve().ok(),
                Some(*bit),
                "`{name}` must mint to {bit:#x}"
            );
        }
    }

    #[test]
    fn every_permission_bit_is_reachable_by_name() {
        // Walks the bit space rather than a hand-kept list: a bit added to
        // `bits` but not to the mint cannot hide behind this test.
        let named: u32 = NAMED_BITS.iter().fold(0, |acc, (_, b)| acc | b);
        // Every bit the engine defines, not a hand-kept union of bundles: the
        // stale duplicate `FULL | ACT_AS | LLM_CREDENTIAL` is exactly why
        // `RESOLVE` could be added to `bits` and stay unreachable through the
        // documented mint route without this test noticing.
        let unreachable = bits::ALL & !named;
        assert_eq!(
            unreachable, 0,
            "permission bits in no bundle and reachable by no name: {unreachable:#x}. \
             Add the name to `PermissionsSpec::resolve` and to NAMED_BITS."
        );
    }

    #[test]
    fn an_unknown_permission_name_is_refused() {
        let spec = PermissionsSpec::Names(vec!["TELEPORT".to_string()]);
        let err = spec.resolve().expect_err("unknown names must not mint");
        assert!(err.contains("TELEPORT"), "{err}");
    }

    #[test]
    fn nil_space_id_is_refused_at_mint() {
        let err = resolve_space_id("acme", None, Some("00000000000000000000000000000000"))
            .expect_err("the nil space id is reserved");
        assert!(
            err.contains("nil space id is reserved") && err.contains("real space"),
            "{err}"
        );
    }

    #[test]
    fn space_and_space_id_hex_cannot_both_be_present() {
        let err = resolve_space_id(
            "acme",
            Some("support"),
            Some("01010101010101010101010101010101"),
        )
        .expect_err("the two space forms conflict");
        assert!(err.contains("space and space_id_hex conflict"), "{err}");
        assert!(err.contains("both provided"), "{err}");
    }

    #[test]
    fn one_space_form_is_required() {
        let err = resolve_space_id("acme", None, None).expect_err("a key must name a space");
        assert!(err.contains("space and space_id_hex conflict"), "{err}");
        assert!(err.contains("neither provided"), "{err}");
    }

    #[test]
    fn space_string_derives_the_same_id_as_space_id() {
        let namespace = "acme";
        let space = "support";
        let expected: [u8; 16] = brain_core::SpaceId::derive_from_string(namespace, space).into();
        let actual = resolve_space_id(namespace, Some(space), None).expect("space derives");
        assert_eq!(actual, expected);
    }

    #[test]
    fn a_namespace_the_request_surfaces_cannot_carry_is_refused_at_mint() {
        use brain_metadata::namespace::validate_namespace_name;
        for bad in ["Acme", "a.b", "../x", "", "-a", "é"] {
            assert!(
                validate_namespace_name(bad).is_err(),
                "{bad:?} must not mint"
            );
        }
        assert!(validate_namespace_name("acme-2_eu").is_ok());
    }

    #[test]
    fn the_credential_bit_is_grantable_without_admin() {
        // The separation the whole permission exists for: a tenant running
        // their own extraction budget must not need operator powers.
        let spec = PermissionsSpec::Names(vec![
            "STANDARD_SPACE".to_string(),
            "LLM_CREDENTIAL".to_string(),
        ]);
        let resolved = spec.resolve().expect("mints");
        assert_ne!(resolved & bits::LLM_CREDENTIAL, 0);
        assert_eq!(resolved & bits::ADMIN, 0, "must not drag in ADMIN");
    }
}
