//! Handshake codec — `HELLO`, `WELCOME`, `AUTH`, `AUTH_OK`.
//!
//! All four payloads encode as CBOR like the rest of `brain-protocol`. The
//! four message structs are surfaced through `RequestBody` (HELLO, AUTH —
//! server-bound) and `ResponseBody` (WELCOME, AUTH_OK — client-bound) so
//! Frame dispatch is uniform.
//!
//! HELLO validates the protocol number and intersects capabilities.

use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
use crate::envelope::request::WireUuid;
use crate::error::ProtocolError;

pub const PROTOCOL_VERSION: u8 = 1;

const CLIENT_ID_MAX_BYTES: usize = 256;

// ---------------------------------------------------------------------------
// Shared helper types.
// ---------------------------------------------------------------------------

/// — feature flags exchanged during handshake. The same
/// shape appears in HELLO (client-supported) and WELCOME (mutually-
/// supported after intersection).
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelloCapabilities {
    /// Streaming support.
    pub streaming: bool,
}

/// — server-declared parameters carried in WELCOME.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerFeatures {
    /// Server's max accepted payload (spec default 16 MiB).
    pub max_payload_size: u32,
    /// Per-connection concurrent stream limit (spec default 1024).
    ///
    /// A budget a client may rely on for any stream it opens, whether a
    /// request or a subscription. A server enforcing a different cap per kind
    /// advertises the smaller of them here, so a stream the handshake promised
    /// is never refused.
    pub max_concurrent_streams: u32,
    /// Idle window before the server emits `SERVER_PING` (spec default 300 s).
    pub idle_timeout_seconds: u32,
    /// Auth methods the server accepts. Client picks one from this list
    /// for the subsequent `AUTH` frame.
    pub auth_methods: Vec<AuthMethod>,
}

/// — supported authentication method.
///
/// Numeric repr is stable wire-side: `Token = 0`, `Mtls = 1`. Auth is
/// mandatory.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde_repr::Serialize_repr, serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum AuthMethod {
    /// Bearer token (opaque to the protocol; backend-validated).
    Token = 0,
    /// Mutual-TLS — the cert was presented during the TLS handshake.
    Mtls = 1,
}

/// — credentials carried in the AUTH frame.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum AuthCredentials {
    /// Opaque bearer token bytes.
    Token(Vec<u8>),
    /// mTLS-presented certificate claim.
    Mtls(MtlsClaim),
}

/// — mTLS claim accompanying an mTLS auth.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MtlsClaim {
    /// SHA-256 of the client's certificate.
    #[serde(with = "serde_bytes")]
    pub cert_fingerprint: [u8; 32],
    /// Subject the client claims (typically Subject Alternative Name or CN).
    pub asserted_subject: String,
}

/// — the space's permitted operations after AUTH_OK.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpacePermissions {
    pub can_encode: bool,
    pub can_recall: bool,
    pub can_plan: bool,
    pub can_reason: bool,
    pub can_forget: bool,
    /// Typically `false` for normal spaces; required for any `ADMIN_*` op.
    pub can_admin: bool,
    /// Authorizes the connection to run an op *on behalf of another
    /// identity* via the per-request `act_as` field. Distinct from the
    /// other bits: it does not widen what the connection's own space may
    /// do. Held only by a trusted service principal (an edge/gateway);
    /// a normal space's key never carries it. Backed by the minted-key
    /// bit `ACT_AS = 1 << 6`.
    pub can_act_as: bool,
    /// Authorizes the four operations that move a claim's currency —
    /// `resolve_conflict`, `retract`, retroactive invalidation and
    /// `re-tier`. Insufficient on its own: each also requires the acting
    /// identity's trust tier to be at least the highest tier present in the
    /// contest. Backed by the minted-key bit `RESOLVE = 1 << 8`.
    pub can_resolve: bool,
}

// ---------------------------------------------------------------------------
// HELLO (0x01) — client → server.
// ---------------------------------------------------------------------------

/// — first frame after TCP/TLS establishment.
///
/// The server intersects the client capabilities with its own.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HelloPayload {
    /// Free-form client identifier (≤ 256 bytes).
    pub client_id: String,
    /// Protocol number accepted by the server.
    pub protocol_version: u8,
    pub capabilities: HelloCapabilities,
}

// ---------------------------------------------------------------------------
// WELCOME (0x81) — server → client.
// ---------------------------------------------------------------------------

/// The server accepts HELLO and assigns a connection identifier.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WelcomePayload {
    /// Free-form server identifier (≤ 256 bytes).
    pub server_id: String,
    /// 16 cryptographically-random bytes; per-connection identifier
    #[serde(with = "crate::cbor::byte_array16")]
    pub connection_id: [u8; 16],
    /// Mutually-supported feature flags (intersection of client and
    /// server `HelloCapabilities`).
    pub capabilities: HelloCapabilities,
    pub server_features: ServerFeatures,
}

// ---------------------------------------------------------------------------
// AUTH (0x02) — client → server.
// ---------------------------------------------------------------------------

/// — credentials for the space claiming identity.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthPayload {
    /// Auth method. MUST be one of the methods declared in
    /// `WelcomePayload.server_features.auth_methods` (validated at the
    /// AUTH-frame handler in the connection layer, not by [`accept_hello`]).
    pub method: AuthMethod,
    /// The credential. Identity `(namespace, space, permissions)` is derived
    /// entirely from this by the server — the client does NOT claim an space.
    pub credentials: AuthCredentials,
}

// ---------------------------------------------------------------------------
// AUTH_OK (0x82) — server → client.
// ---------------------------------------------------------------------------

/// — server's acknowledgment of successful authentication.
/// After this frame, the connection is in the "established" state and
/// operations can flow.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthOkPayload {
    /// Server-assigned space_id. The client learns its identity here — it is
    /// derived from the presented credential, never claimed by the client.
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: WireUuid,
    /// The name the key binds its space by: the string `space_id` derives
    /// from in `namespace`, and the same string a delegated request names as
    /// `act_as.space` for that space. `None` for a key minted by storage id,
    /// whose space has no name.
    pub space_name: Option<String>,
    /// Runtime shard ID this space is bound to.
    pub bound_shard_id: u16,
    pub permissions: SpacePermissions,
    /// Owning tenant the connection resolved to (server-derived from auth:
    /// the API key's namespace). The client never sends this — it only
    /// surfaces what the server bound the connection to.
    pub namespace: String,
    /// Server's current time, for the client to detect clock skew
    pub server_time_unix_nanos: u64,
}

// ---------------------------------------------------------------------------
// Handshake admission.
// ---------------------------------------------------------------------------

/// Server-side inputs to the handshake.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ServerCapabilities {
    /// Server-side feature flags. The intersection with the client's
    /// `HelloCapabilities` ends up in `WelcomePayload.capabilities`.
    pub capabilities: HelloCapabilities,
    pub server_features: ServerFeatures,
    pub server_id: String,
}

impl ServerCapabilities {
    /// Enables streaming with 16 MiB max payload, 1024
    /// concurrent streams, 5 min idle timeout. Convenient for tests.
    #[must_use]
    pub fn streaming_only(server_id: impl Into<String>, auth_methods: Vec<AuthMethod>) -> Self {
        Self {
            capabilities: HelloCapabilities { streaming: true },
            server_features: ServerFeatures {
                max_payload_size: crate::MAX_PAYLOAD_BYTES as u32,
                max_concurrent_streams: 1024,
                idle_timeout_seconds: 300,
                auth_methods,
            },
            server_id: server_id.into(),
        }
    }
}

/// Validate the HELLO and intersect capabilities.
pub fn accept_hello(
    client: &HelloPayload,
    server: &ServerCapabilities,
) -> Result<HelloCapabilities, ProtocolError> {
    if client.client_id.len() > CLIENT_ID_MAX_BYTES {
        return Err(ProtocolError::MalformedPayload(format!(
            "HELLO client_id exceeds {CLIENT_ID_MAX_BYTES} bytes"
        )));
    }

    if client.protocol_version != PROTOCOL_VERSION {
        return Err(ProtocolError::MalformedPayload(format!(
            "HELLO protocol_version must be {PROTOCOL_VERSION}"
        )));
    }

    Ok(HelloCapabilities {
        streaming: client.capabilities.streaming && server.capabilities.streaming,
    })
}

// ---------------------------------------------------------------------------
// Public encode / decode helpers.
// ---------------------------------------------------------------------------

impl HelloPayload {
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        to_cbor_bytes(self)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        from_cbor_bytes::<Self>(bytes)
    }
}

impl WelcomePayload {
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        to_cbor_bytes(self)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        from_cbor_bytes::<Self>(bytes)
    }
}

impl AuthPayload {
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        to_cbor_bytes(self)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        from_cbor_bytes::<Self>(bytes)
    }
}

impl AuthOkPayload {
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        to_cbor_bytes(self)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        from_cbor_bytes::<Self>(bytes)
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use ciborium::Value;

    use super::*;

    fn sample_uuid(seed: u8) -> WireUuid {
        let mut u = [0u8; 16];
        for (i, b) in u.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
        u
    }

    fn sample_session_id(seed: u8) -> [u8; 16] {
        sample_uuid(seed)
    }

    fn sample_token(seed: u8) -> [u8; 32] {
        let mut t = [0u8; 32];
        for (i, b) in t.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
        t
    }

    fn streaming_caps() -> HelloCapabilities {
        HelloCapabilities { streaming: true }
    }

    // ---- HELLO -------------------------------------------------------------

    #[test]
    fn hello_payload_round_trips() {
        let original = HelloPayload {
            client_id: "example-client/1.0".into(),
            protocol_version: PROTOCOL_VERSION,
            capabilities: streaming_caps(),
        };
        let bytes = original.encode();
        let decoded = HelloPayload::decode(&bytes).expect("hello round-trip");
        assert_eq!(decoded, original);
    }

    // ---- WELCOME -----------------------------------------------------------

    fn welcome_fixture() -> WelcomePayload {
        WelcomePayload {
            server_id: "brain-server/0.5.0".into(),
            connection_id: sample_session_id(2),
            capabilities: streaming_caps(),
            server_features: ServerFeatures {
                max_payload_size: crate::MAX_PAYLOAD_BYTES as u32,
                max_concurrent_streams: 1024,
                idle_timeout_seconds: 300,
                auth_methods: vec![AuthMethod::Token, AuthMethod::Mtls],
            },
        }
    }

    #[test]
    fn welcome_payload_round_trips() {
        let original = welcome_fixture();
        let bytes = original.encode();
        let decoded = WelcomePayload::decode(&bytes).expect("welcome round-trip");
        assert_eq!(decoded, original);
    }

    // ---- AUTH (each method) ------------------------------------------------

    #[test]
    fn auth_payload_round_trips_token() {
        let original = AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(b"opaque-token-bytes".to_vec()),
        };
        assert_eq!(AuthPayload::decode(&original.encode()).unwrap(), original);
    }

    #[test]
    fn auth_payload_round_trips_mtls() {
        let original = AuthPayload {
            method: AuthMethod::Mtls,
            credentials: AuthCredentials::Mtls(MtlsClaim {
                cert_fingerprint: sample_token(5),
                asserted_subject: "CN=client.example.com".into(),
            }),
        };
        assert_eq!(AuthPayload::decode(&original.encode()).unwrap(), original);
    }

    // ---- AUTH_OK -----------------------------------------------------------

    fn auth_ok_fixture() -> AuthOkPayload {
        AuthOkPayload {
            space_id: sample_uuid(7),
            space_name: Some("01a26961-64f5-7c00-bb01-0def32cfc36b".to_string()),
            bound_shard_id: 3,
            permissions: SpacePermissions {
                can_encode: true,
                can_recall: true,
                can_plan: true,
                can_reason: true,
                can_forget: true,
                can_admin: false,
                can_act_as: false,
                can_resolve: false,
            },
            namespace: "acme".to_string(),
            server_time_unix_nanos: 1_700_000_000_000_000_000,
        }
    }

    #[test]
    fn auth_ok_payload_round_trips() {
        let original = auth_ok_fixture();
        assert_eq!(AuthOkPayload::decode(&original.encode()).unwrap(), original);
    }

    #[test]
    fn handshake_response_ids_require_exactly_16_bytes() {
        let welcome = welcome_fixture();
        assert_strict_response_id(
            "connection_id",
            welcome.encode(),
            WelcomePayload::decode,
            WelcomePayload::encode,
        );
        let auth_ok = auth_ok_fixture();
        assert_strict_response_id(
            "space_id",
            auth_ok.encode(),
            AuthOkPayload::decode,
            AuthOkPayload::encode,
        );
    }

    fn assert_strict_response_id<T: std::fmt::Debug>(
        field: &str,
        bytes: Vec<u8>,
        decode: fn(&[u8]) -> Result<T, ProtocolError>,
        encode: fn(&T) -> Vec<u8>,
    ) {
        let decoded = decode(&bytes)
            .unwrap_or_else(|err| panic!("{field}: valid body failed to decode: {err}"));
        assert_eq!(encode(&decoded), bytes, "{field}: round-trip changed bytes");

        for (case, replacement) in [
            (
                "integer array",
                Value::Array(vec![Value::Integer(1.into()); 16]),
            ),
            ("15-byte string", Value::Bytes(vec![1; 15])),
            ("17-byte string", Value::Bytes(vec![1; 17])),
        ] {
            let mut body: Value = ciborium::from_reader(bytes.as_slice())
                .unwrap_or_else(|err| panic!("{field}: invalid CBOR fixture: {err}"));
            let Value::Map(entries) = &mut body else {
                panic!("{field}: expected a CBOR map");
            };
            let (_, value) = entries
                .iter_mut()
                .find(|(key, _)| key.as_text() == Some(field))
                .unwrap_or_else(|| panic!("{field}: missing from CBOR map"));
            *value = replacement;
            let altered = to_cbor_bytes(&body);
            let result = decode(&altered);
            assert!(
                matches!(result, Err(ProtocolError::MalformedPayload(_))),
                "{field}: expected MalformedPayload for {case}, got {result:?}"
            );
        }
    }

    #[test]
    fn accept_hello_refuses_client_id_over_256_bytes() {
        let client = HelloPayload {
            client_id: format!("{}x", "é".repeat(128)),
            protocol_version: PROTOCOL_VERSION,
            capabilities: streaming_caps(),
        };
        let server = ServerCapabilities::streaming_only("s", vec![AuthMethod::Token]);
        assert!(matches!(
            accept_hello(&client, &server),
            Err(ProtocolError::MalformedPayload(_))
        ));
    }

    #[test]
    fn accept_hello_accepts_client_id_of_256_bytes() {
        let client = HelloPayload {
            client_id: "é".repeat(128),
            protocol_version: PROTOCOL_VERSION,
            capabilities: streaming_caps(),
        };
        let server = ServerCapabilities::streaming_only("s", vec![AuthMethod::Token]);
        assert!(accept_hello(&client, &server).is_ok());
    }

    // ---- Capabilities intersection ----------------------------

    #[test]
    fn accept_hello_preserves_streaming() {
        let client = HelloPayload {
            client_id: "c".into(),
            protocol_version: PROTOCOL_VERSION,
            capabilities: streaming_caps(),
        };
        let server = ServerCapabilities::streaming_only("s", vec![AuthMethod::Token]);
        let session = accept_hello(&client, &server).expect("happy path");
        assert!(session.streaming);
    }
}
