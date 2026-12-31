//! SESSION_CREATE / SESSION_LIST / SESSION_GET / SESSION_DELETE — session registry ops.
//!
//! Non-admin, scoped to the caller's `(namespace, space)`. A session is a
//! conversation/run grouping within a space — soft grouping, never an
//! isolation boundary. `session_id` is the client's opaque `u64`. LIST
//! pages one space's sessions newest-first (by last_active).

use crate::envelope::request::{WireSessionId, WireUuid};
use crate::ops::memory::ActAs;

/// One session row in a [`SessionListResponse`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SessionView {
    pub session_id: WireSessionId,
    pub created_at_unix_nanos: u64,
    pub last_active_unix_nanos: u64,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub title: Option<String>,
    pub memory_count: u32,
}

// ============================================================
// SESSION_CREATE
// ============================================================

/// `SESSION_CREATE_REQ`. Provisions a session under the caller's effective
/// space explicitly; idempotent. `session_id = 0` names no session and is
/// refused.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionCreateRequest {
    pub session_id: WireSessionId,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SessionCreateResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: WireUuid,
    pub session_id: WireSessionId,
    /// `false` on an idempotent replay of an existing session.
    pub created: bool,
    pub created_at_unix_nanos: u64,
    pub last_active_unix_nanos: u64,
    pub memory_count: u32,
}

// ============================================================
// SESSION_LIST
// ============================================================

/// Most sessions one `SESSION_LIST` page returns.
pub const SESSION_LIST_MAX_LIMIT: u32 = 1000;

/// `SESSION_LIST_REQ`. One page of one `(namespace, space)`'s sessions,
/// most recently active first (ties by session id, highest first).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionListRequest {
    /// Page size, validated server-side to `1..=SESSION_LIST_MAX_LIMIT`.
    pub limit: u32,
    /// Empty on the first page; otherwise the opaque `next_cursor`.
    pub cursor: Vec<u8>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SessionListResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: WireUuid,
    pub sessions: Vec<SessionView>,
    /// Empty when the listing is exhausted; otherwise resume from it.
    pub next_cursor: Vec<u8>,
}

/// `SESSION_GET_REQ`. Reads one session in the effective space.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionGetRequest {
    pub session_id: WireSessionId,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

// ============================================================
// SESSION_DELETE
// ============================================================

/// `SESSION_DELETE_REQ`. Removes a session's memories + graph rows. Defaults
/// to soft (7-day grace); `hard = true` zeroes immediately. `session_id = 0`
/// names no session and is refused.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionDeleteRequest {
    pub session_id: WireSessionId,
    /// `true` ⇒ hard tombstone (immediate); `false` (default) ⇒ soft.
    #[serde(default)]
    pub hard: bool,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SessionDeleteResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub space_id: WireUuid,
    pub session_id: WireSessionId,
    /// `false` when the session had no registry row.
    pub existed: bool,
    /// Number of memories tombstoned by the cascade.
    pub memories_forgotten: u64,
}

#[cfg(test)]
mod tests {
    use ciborium::Value;

    use super::*;
    use crate::cbor::to_cbor_bytes;
    use crate::{ProtocolError, ResponseBody};

    #[test]
    fn session_response_space_ids_require_exactly_16_bytes() {
        for (field, response) in [
            (
                "SessionCreateResponse.space_id",
                ResponseBody::SessionCreate(SessionCreateResponse {
                    space_id: [1; 16],
                    session_id: 1,
                    created: true,
                    created_at_unix_nanos: 1,
                    last_active_unix_nanos: 1,
                    memory_count: 0,
                }),
            ),
            (
                "SessionListResponse.space_id",
                ResponseBody::SessionList(SessionListResponse {
                    space_id: [1; 16],
                    sessions: Vec::new(),
                    next_cursor: Vec::new(),
                }),
            ),
            (
                "SessionDeleteResponse.space_id",
                ResponseBody::SessionDelete(SessionDeleteResponse {
                    space_id: [1; 16],
                    session_id: 1,
                    existed: true,
                    memories_forgotten: 0,
                }),
            ),
        ] {
            let opcode = response.opcode();
            let bytes = response.encode();
            let decoded = ResponseBody::decode(opcode, &bytes)
                .unwrap_or_else(|err| panic!("{field}: valid body failed to decode: {err}"));
            assert_eq!(decoded.encode(), bytes, "{field}: round-trip changed bytes");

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
                    .find(|(key, _)| key.as_text() == Some("space_id"))
                    .unwrap_or_else(|| panic!("{field}: missing from CBOR map"));
                *value = replacement;
                let altered = to_cbor_bytes(&body);
                let result = ResponseBody::decode(opcode, &altered);
                assert!(
                    matches!(result, Err(ProtocolError::MalformedPayload(_))),
                    "{field}: expected MalformedPayload for {case}, got {result:?}"
                );
            }
        }
    }
}
