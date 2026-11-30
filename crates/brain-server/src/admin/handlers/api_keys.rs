//! Admin HTTP routes for scope-bound API keys.
//!
//! Three actions:
//!
//! - `POST /v1/api-keys` — mint a key. Body is JSON with exactly one of
//!   `space` / `space_id_hex`, plus `namespace`, `permissions` (string array
//!   or `u32` bitfield), and
//!   optional `user_id` / `org_id` (both reserved audit tags, default
//!   all-zero). Minting binds the namespace name, the space and the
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
use bytes::Bytes;
use http::{Method, Request, Response, StatusCode};
use hyper::body::{Body, Incoming};
use serde::{Deserialize, Serialize};

use crate::admin::util::{json_response, text_response};
use crate::admin::AdminState;
use crate::auth::hex32;

/// JSON body of `POST /v1/api-keys`.
#[derive(Debug, Deserialize)]
struct MintBody {
    /// 32 hex chars; optional. Reserved audit tag, all-zero when omitted
    /// (the locked design dropped org_id as an identity dimension).
    #[serde(default)]
    org_id_hex: Option<String>,
    /// 32 hex chars; optional. All-zero when omitted.
    #[serde(default)]
    user_id_hex: Option<String>,
    /// Structured space string; mutually exclusive with `space_id_hex`.
    #[serde(default)]
    space: Option<String>,
    /// 32 hex chars = 16 bytes; mutually exclusive with `space`.
    #[serde(default)]
    space_id_hex: Option<String>,
    /// Bind the key to the namespace knowledge base (§1) instead of a space.
    /// Exclusive with `space` / `space_id_hex`. With `KB_WRITE` it is the
    /// curator's key and writes `Curated`; without it, it reads the KB.
    #[serde(default)]
    kb: bool,
    /// Schema namespace ("acme", "brain", …).
    namespace: String,
    /// Either a list of named permissions or a raw `u32` bitfield.
    permissions: PermissionsSpec,
    /// Allowlist of namespaces this key may act *for* under the `ACT_AS`
    /// grant. Only meaningful when the resolved permission set carries the
    /// `ACT_AS` bit; empty (the default) for every ordinary key. A single
    /// `"*"` entry is the wildcard grant — the key may act as *any*
    /// namespace, the trusted-front-door case for a gateway/edge that fronts
    /// every tenant and can't enumerate an allowlist that grows per tenant.
    #[serde(default)]
    may_act: Vec<String>,
    /// Opt-in marker for minting the internal gateway service principal.
    /// The wildcard `may_act = ["*"]` grant is reserved for that principal;
    /// an ordinary (customer-tier) mint MUST NOT carry it, since a wildcard
    /// customer key is a cross-tenant hole. Defaults to `false`, so the
    /// customer-facing path rejects wildcard unless the operator explicitly
    /// asks for the service principal.
    #[serde(default)]
    service_principal: bool,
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
                        "ENCODE" => bits::ENCODE,
                        "RECALL" => bits::RECALL,
                        "FORGET" => bits::FORGET,
                        "LINK" => bits::LINK,
                        "SCHEMA_UPLOAD" => bits::SCHEMA_UPLOAD,
                        "ADMIN" => bits::ADMIN,
                        "ACT_AS" => bits::ACT_AS,
                        "LLM_CREDENTIAL" => bits::LLM_CREDENTIAL,
                        "RESOLVE" => bits::RESOLVE,
                        "KB_WRITE" => bits::KB_WRITE,
                        "STANDARD_SPACE" => bits::STANDARD_SPACE,
                        "READ_ONLY" => bits::READ_ONLY,
                        "READ_WRITE" => bits::READ_WRITE,
                        "FULL" => bits::FULL,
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
        Method::POST => mint(req, state).await,
        Method::GET => list(req, state).await,
        Method::DELETE => revoke(req, state).await,
        _ => Ok(text_response(
            StatusCode::METHOD_NOT_ALLOWED,
            "method not allowed\n",
        )),
    }
}

async fn mint(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    // Bounded read: an unbounded `collect()` here would let a malicious
    // multi-GB body OOM-kill the whole process (shards + admin share it).
    let body = match read_bounded_body(req.into_body()).await {
        Ok(b) => b,
        Err(e) => return Ok(map_body_error(e)),
    };
    let parsed: MintBody = match serde_json::from_slice(&body) {
        Ok(b) => b,
        Err(e) => {
            return Ok(text_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid JSON body: {e}\n"),
            ))
        }
    };
    let org_id = match parsed.org_id_hex.as_deref() {
        Some(s) => match parse_16(s) {
            Ok(b) => b,
            Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &msg)),
        },
        None => [0u8; 16],
    };
    let user_id = match parsed.user_id_hex.as_deref() {
        Some(s) => match parse_16(s) {
            Ok(b) => b,
            Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &msg)),
        },
        None => [0u8; 16],
    };
    let permissions = match parsed.permissions.resolve() {
        Ok(b) => b,
        Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &format!("{msg}\n"))),
    };
    let space_id = match key_space(&parsed, permissions) {
        Ok(b) => b,
        Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &msg)),
    };
    // `may_act` is only meaningful under the ACT_AS grant. Reject the two
    // incoherent shapes: a `may_act` list without ACT_AS (the allowlist
    // would never be consulted), and an ACT_AS grant with an empty
    // allowlist (the key could never act for anyone — a useless, and
    // likely mistaken, grant).
    let has_act_as = permissions & bits::ACT_AS != 0;
    if !parsed.may_act.is_empty() && !has_act_as {
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "may_act is only valid together with the ACT_AS permission\n",
        ));
    }
    if has_act_as && parsed.may_act.is_empty() {
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "ACT_AS grant requires a non-empty may_act allowlist\n",
        ));
    }
    // Wildcard `may_act = ["*"]` is reserved for the internal gateway service
    // principal. A customer-tier mint carrying it would be a cross-tenant
    // hole (the key could act for every namespace), so reject it unless the
    // operator explicitly asked for the service principal.
    if parsed.may_act.iter().any(|ns| ns == "*") && !parsed.service_principal {
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "wildcard may_act = [\"*\"] is reserved for the internal gateway service \
             principal; a customer-tier key must enumerate its namespaces \
             (set service_principal=true only for the gateway bootstrap)\n",
        ));
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    let minted = match state.auth_store.mint(
        org_id,
        user_id,
        parsed.namespace,
        space_id,
        permissions,
        parsed.may_act,
        now,
    ) {
        Ok(m) => m,
        Err(e) => {
            return Ok(text_response(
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
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "missing ?space=<32-hex-space-id>\n",
        ));
    }
    let space_id = match parse_16(space_hex) {
        Ok(b) => b,
        Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &msg)),
    };
    let rows = match state.auth_store.list_for_space(&space_id) {
        Ok(r) => r,
        Err(e) => {
            return Ok(text_response(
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
        return Ok(text_response(
            StatusCode::BAD_REQUEST,
            "missing key hash in path\n",
        ));
    }
    let key_hash = match parse_32(key_hash_hex) {
        Ok(b) => b,
        Err(msg) => return Ok(text_response(StatusCode::BAD_REQUEST, &msg)),
    };
    match state.auth_store.revoke(&key_hash) {
        Ok(true) => Ok(text_response(StatusCode::NO_CONTENT, "")),
        Ok(false) => Ok(text_response(StatusCode::NOT_FOUND, "key not found\n")),
        Err(e) => Ok(text_response(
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
        brain_http::Error::BodyTooLarge { limit, .. } => text_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            &format!("request body exceeds {limit} bytes\n"),
        ),
        _ => text_response(StatusCode::BAD_REQUEST, "failed to read request body\n"),
    }
}

fn parse_16(s: &str) -> Result<[u8; 16], String> {
    decode_hex_bytes::<16>(s).map_err(|msg| msg + "\n")
}

/// The space a minted key is bound to: a named space, or — with `kb` — the
/// namespace knowledge base (§1). `KB_WRITE` writes the KB, so only a key
/// bound to it may hold it.
fn key_space(parsed: &MintBody, permissions: u32) -> Result<[u8; 16], String> {
    if !parsed.kb {
        if permissions & bits::KB_WRITE != 0 {
            return Err(
                "KB_WRITE is granted only to a key bound to the knowledge base (kb: true)\n".into(),
            );
        }
        return resolve_space_id(
            &parsed.namespace,
            parsed.space.as_deref(),
            parsed.space_id_hex.as_deref(),
        );
    }
    if parsed.space.is_some() || parsed.space_id_hex.is_some() {
        return Err(
            "kb conflicts with space / space_id_hex: a key names one or the other\n".into(),
        );
    }
    Ok(brain_core::SpaceId::KB.into())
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
        ("KB_WRITE", bits::KB_WRITE),
    ];

    fn mint(json: &str) -> MintBody {
        serde_json::from_str(json).expect("mint body")
    }

    /// `kb: true` binds a key to the knowledge base; `KB_WRITE` needs it, and
    /// naming a space beside it is refused.
    #[test]
    fn a_kb_key_binds_to_the_knowledge_base_and_only_it_holds_kb_write() {
        let kb = mint(r#"{"namespace":"acme","permissions":["KB_WRITE"],"kb":true}"#);
        assert_eq!(key_space(&kb, bits::KB_WRITE), Ok([0u8; 16]));
        let stray = mint(r#"{"namespace":"acme","space":"s1","permissions":["KB_WRITE"]}"#);
        assert!(key_space(&stray, bits::KB_WRITE).is_err());
        let both = mint(r#"{"namespace":"acme","space":"s1","permissions":["RECALL"],"kb":true}"#);
        assert!(key_space(&both, bits::RECALL).is_err());
        let plain = mint(r#"{"namespace":"acme","space":"s1","permissions":["RECALL"]}"#);
        assert_ne!(key_space(&plain, bits::RECALL), Ok([0u8; 16]));
    }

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
