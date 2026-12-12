//! Handshake codec — `HELLO`, `WELCOME`, `AUTH`, `AUTH_OK`.
//!
//! All four payloads encode as CBOR like the rest of `brain-protocol`. The
//! four message structs are surfaced through `RequestBody` (HELLO, AUTH —
//! server-bound) and `ResponseBody` (WELCOME, AUTH_OK — client-bound) so
//! Frame dispatch is uniform.
//!
//! [`negotiate`] picks the highest mutually-supported wire-protocol version
//! that the frame codec decodes and intersects the
//! [`HelloCapabilities`] flags. Auth-method intersection is *not* part of
//! negotiation — that check happens when the server validates the AUTH frame
//! against the methods it advertised in WELCOME, owned by the connection-layer
//! AUTH handler.

use crate::cbor::{from_cbor_bytes, to_cbor_bytes};
use crate::codec::header::{SUPPORTED_VERSIONS, VERSION};
use crate::envelope::request::WireUuid;
use crate::error::ProtocolError;

const CLIENT_ID_MAX_BYTES: usize = 256;

// ---------------------------------------------------------------------------
// Shared helper types.
// ---------------------------------------------------------------------------

/// — feature flags exchanged during handshake. The same
/// shape appears in HELLO (client-supported) and WELCOME (mutually-
/// supported after intersection).
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HelloCapabilities {
    /// Streaming support. Always `true` in v1.
    pub streaming: bool,
    /// zstd payload compression. Reserved; not used in v1.
    pub compression_zstd: bool,
    /// Server-pushed events. Reserved; not used in v1.
    pub server_push: bool,
}

/// — server-declared parameters carried in WELCOME.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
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
/// mandatory — there is no anonymous method. Adding a new method requires
/// a wire-version bump.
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
pub struct MtlsClaim {
    /// SHA-256 of the client's certificate.
    #[serde(with = "serde_bytes")]
    pub cert_fingerprint: [u8; 32],
    /// Subject the client claims (typically Subject Alternative Name or CN).
    pub asserted_subject: String,
}

/// — the space's permitted operations after AUTH_OK.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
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
/// `client_id` and `supported_versions` are the negotiation inputs; the
/// server intersects against its own capabilities and replies with
/// `WelcomePayload`. `client_connection_token` is reserved for future
/// connection-resumption (not used in v1).
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HelloPayload {
    /// Free-form client identifier (≤ 256 bytes).
    pub client_id: String,
    /// Wire-protocol versions the client can speak.
    pub supported_versions: Vec<u8>,
    pub capabilities: HelloCapabilities,
    /// Reserved for v2 connection-resumption.
    #[serde(with = "serde_bytes")]
    pub client_connection_token: Option<[u8; 32]>,
}

// ---------------------------------------------------------------------------
// WELCOME (0x81) — server → client.
// ---------------------------------------------------------------------------

/// — server's response to `HELLO`. The connection is bound
/// to `chosen_version` and `connection_id` once this frame is received.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WelcomePayload {
    /// Free-form server identifier (≤ 256 bytes).
    pub server_id: String,
    /// Negotiated wire-protocol version. Highest mutual; fail-closed
    /// otherwise.
    pub chosen_version: u8,
    /// 16 cryptographically-random bytes; per-connection identifier
    #[serde(with = "serde_bytes")]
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
pub struct AuthPayload {
    /// Auth method. MUST be one of the methods declared in
    /// `WelcomePayload.server_features.auth_methods` (validated at the
    /// AUTH-frame handler in the connection layer, not by [`negotiate`]).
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
pub struct AuthOkPayload {
    /// Server-assigned space_id. The client learns its identity here — it is
    /// derived from the presented credential, never claimed by the client.
    #[serde(with = "serde_bytes")]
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
// Negotiation.
// ---------------------------------------------------------------------------

/// The server's local view of what it supports — input to [`negotiate`].
///
/// Held by the connection-layer handler when a `HELLO` arrives; combined
/// with the inbound `HelloPayload` to produce a [`NegotiatedSession`] (or
/// `BadVersion` if no version overlaps).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ServerCapabilities {
    /// Wire-protocol versions the server supports.
    pub supported_versions: Vec<u8>,
    /// Server-side feature flags. The intersection with the client's
    /// `HelloCapabilities` ends up in `WelcomePayload.capabilities`.
    pub capabilities: HelloCapabilities,
    pub server_features: ServerFeatures,
    pub server_id: String,
}

impl ServerCapabilities {
    /// A reasonable default: supports only the current wire `VERSION`,
    /// streaming only, no compression / push. 16 MiB max payload, 1024
    /// concurrent streams, 5 min idle timeout. Convenient for tests.
    #[must_use]
    pub fn v1_default(server_id: impl Into<String>, auth_methods: Vec<AuthMethod>) -> Self {
        Self {
            supported_versions: vec![VERSION],
            capabilities: HelloCapabilities {
                streaming: true,
                compression_zstd: false,
                server_push: false,
            },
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

/// Result of a successful version + capability handshake. The server
/// uses this to populate `WelcomePayload`; the connection layer uses it
/// to bind the session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NegotiatedSession {
    /// Highest mutually-supported wire-protocol version.
    pub chosen_version: u8,
    /// AND-intersection of client and server [`HelloCapabilities`].
    pub capabilities: HelloCapabilities,
}

/// Pick the highest mutually-supported wire-protocol version that the codec
/// decodes and intersect the capability flags. The negotiated version is
/// bounded by the codec's decodable versions, so a server that advertises
/// more versions than this build implements still settles on a decodable one,
/// or fails the handshake outright.
///
/// Returns [`ProtocolError::MalformedPayload`] if the client identifier
/// exceeds 256 bytes, or [`ProtocolError::BadVersion`] if no version overlaps. The
/// over-the-wire failure path emits an `ERROR` frame with code
/// `VersionNotSupported`; mapping `BadVersion` → that code is the
/// connection layer's responsibility.
///
/// Auth-method intersection is **not** performed here — that's checked
/// when the AUTH frame arrives, not at handshake-negotiation time.
pub fn negotiate(
    client: &HelloPayload,
    server: &ServerCapabilities,
) -> Result<NegotiatedSession, ProtocolError> {
    if client.client_id.len() > CLIENT_ID_MAX_BYTES {
        return Err(ProtocolError::MalformedPayload(format!(
            "HELLO client_id exceeds {CLIENT_ID_MAX_BYTES} bytes"
        )));
    }

    let chosen_version = client
        .supported_versions
        .iter()
        .filter(|v| server.supported_versions.contains(v) && SUPPORTED_VERSIONS.contains(v))
        .copied()
        .max()
        .ok_or_else(|| {
            // Surface the client's highest claim and the codec's highest
            // decodable version so the resulting ERROR frame names the
            // version the server can actually accept.
            let client_max = client.supported_versions.iter().copied().max().unwrap_or(0);
            ProtocolError::BadVersion {
                got: client_max,
                expected: SUPPORTED_VERSIONS.iter().copied().max().unwrap_or(0),
            }
        })?;

    let capabilities = HelloCapabilities {
        // Streaming is always true in v1; the AND below
        // produces `true` whenever both sides set it, which they always
        // should. If a client somehow sends `streaming=false`, the
        // intersection still falls back to false and the server can
        // reject at a higher layer.
        streaming: client.capabilities.streaming && server.capabilities.streaming,
        compression_zstd: client.capabilities.compression_zstd
            && server.capabilities.compression_zstd,
        server_push: client.capabilities.server_push && server.capabilities.server_push,
    };

    Ok(NegotiatedSession {
        chosen_version,
        capabilities,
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

    fn full_caps() -> HelloCapabilities {
        HelloCapabilities {
            streaming: true,
            compression_zstd: true,
            server_push: true,
        }
    }

    fn v1_caps() -> HelloCapabilities {
        HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        }
    }

    // ---- HELLO -------------------------------------------------------------

    #[test]
    fn hello_payload_round_trips() {
        let original = HelloPayload {
            client_id: "example-client/1.0".into(),
            supported_versions: vec![1, 2],
            capabilities: full_caps(),
            client_connection_token: Some(sample_token(1)),
        };
        let bytes = original.encode();
        let decoded = HelloPayload::decode(&bytes).expect("hello round-trip");
        assert_eq!(decoded, original);
    }

    #[test]
    fn hello_payload_round_trips_without_session_token() {
        let original = HelloPayload {
            client_id: "client".into(),
            supported_versions: vec![crate::VERSION],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        assert_eq!(HelloPayload::decode(&original.encode()).unwrap(), original);
    }

    // ---- WELCOME -----------------------------------------------------------

    #[test]
    fn welcome_payload_round_trips() {
        let original = WelcomePayload {
            server_id: "brain-server/0.5.0".into(),
            chosen_version: 1,
            connection_id: sample_session_id(2),
            capabilities: v1_caps(),
            server_features: ServerFeatures {
                max_payload_size: crate::MAX_PAYLOAD_BYTES as u32,
                max_concurrent_streams: 1024,
                idle_timeout_seconds: 300,
                auth_methods: vec![AuthMethod::Token, AuthMethod::Mtls],
            },
        };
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

    #[test]
    fn auth_ok_payload_round_trips() {
        let original = AuthOkPayload {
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
        };
        assert_eq!(AuthOkPayload::decode(&original.encode()).unwrap(), original);
    }

    // ---- Negotiation: version intersection ---------------------------------

    /// The mutual set is bounded by codec-decodable versions, so advertising
    /// more does not select a version the next frame would reject.
    #[test]
    fn negotiate_bounds_the_mutual_set_by_codec_versions() {
        let client = HelloPayload {
            client_id: "c".into(),
            supported_versions: vec![1, 2, 3],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        let mut server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        server.supported_versions = vec![1, 2];
        let session = negotiate(&client, &server).expect("overlap on 1, 2");
        assert_eq!(session.chosen_version, crate::VERSION);
    }

    #[test]
    fn negotiate_refuses_client_id_over_256_bytes() {
        let client = HelloPayload {
            client_id: format!("{}x", "é".repeat(128)),
            supported_versions: vec![crate::VERSION],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        let server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        assert!(matches!(
            negotiate(&client, &server),
            Err(ProtocolError::MalformedPayload(_))
        ));
    }

    #[test]
    fn negotiate_accepts_client_id_of_256_bytes() {
        let client = HelloPayload {
            client_id: "é".repeat(128),
            supported_versions: vec![crate::VERSION],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        let server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        assert!(negotiate(&client, &server).is_ok());
    }

    #[test]
    fn negotiate_one_overlap() {
        let client = HelloPayload {
            client_id: "c".into(),
            supported_versions: vec![crate::VERSION],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        let mut server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        server.supported_versions = vec![1, 2];
        // Client only speaks the current wire version; server speaks
        // both 1 and the current. Negotiation must pick the current,
        // not the older. Pinning the assert to `crate::VERSION` keeps
        // the test honest across future bumps.
        let session = negotiate(&client, &server).expect("overlap on current version");
        assert_eq!(session.chosen_version, crate::VERSION);
    }

    #[test]
    fn negotiate_no_overlap_fails() {
        let client = HelloPayload {
            client_id: "c".into(),
            supported_versions: vec![3, 4],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        let mut server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        server.supported_versions = vec![1, 2];
        let err = negotiate(&client, &server).expect_err("no overlap");
        assert!(matches!(
            err,
            ProtocolError::BadVersion {
                got: 4,
                expected: 1
            }
        ));
    }

    /// A handshake can never hand back a version the next frame would reject.
    #[test]
    fn negotiated_versions_are_accepted_by_the_codec() {
        let combinations = [
            (vec![1, 2, 3], vec![1, 2]),
            (vec![1], vec![1, 4]),
            (vec![7, 1], vec![9, 1]),
        ];
        for (client_versions, server_versions) in combinations {
            let client = HelloPayload {
                client_id: "c".into(),
                supported_versions: client_versions,
                capabilities: v1_caps(),
                client_connection_token: None,
            };
            let mut server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
            server.supported_versions = server_versions;
            let session =
                negotiate(&client, &server).expect("the lists overlap on a codec version");
            let mut header = crate::codec::header::Header::new(0, 0, 0, 0);
            header.version = session.chosen_version;
            header.seal();
            assert!(
                header.validate().is_ok(),
                "a negotiated version the header rejects would strand the connection"
            );
        }
    }

    /// An overlap outside the codec's versions must fail rather than establish
    /// a connection that cannot carry a frame.
    #[test]
    fn negotiate_rejects_overlap_outside_codec_versions() {
        let client = HelloPayload {
            client_id: "c".into(),
            supported_versions: vec![2, 3],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        let mut server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        server.supported_versions = vec![2, 3];
        assert!(
            matches!(
                negotiate(&client, &server),
                Err(ProtocolError::BadVersion { .. })
            ),
            "a version both peers claim but neither can frame is not a usable connection"
        );
    }

    // ---- Negotiation: capabilities intersection ----------------------------

    #[test]
    fn negotiate_intersects_capabilities() {
        let client = HelloPayload {
            client_id: "c".into(),
            supported_versions: vec![VERSION],
            capabilities: HelloCapabilities {
                streaming: true,
                compression_zstd: true, // client supports
                server_push: true,
            },
            client_connection_token: None,
        };
        let mut server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        server.capabilities = HelloCapabilities {
            streaming: true,
            compression_zstd: false, // server doesn't
            server_push: true,
        };
        let session = negotiate(&client, &server).expect("overlap");
        assert!(session.capabilities.streaming);
        assert!(
            !session.capabilities.compression_zstd,
            "AND-intersect should drop"
        );
        assert!(session.capabilities.server_push);
    }

    #[test]
    fn negotiate_streaming_always_true_in_v1() {
        let client = HelloPayload {
            client_id: "c".into(),
            supported_versions: vec![VERSION],
            capabilities: v1_caps(),
            client_connection_token: None,
        };
        let server = ServerCapabilities::v1_default("s", vec![AuthMethod::Token]);
        let session = negotiate(&client, &server).expect("happy path");
        assert!(session.capabilities.streaming);
    }
}
