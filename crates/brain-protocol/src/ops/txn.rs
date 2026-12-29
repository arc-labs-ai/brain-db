//! TXN_BEGIN / TXN_COMMIT / TXN_ABORT requests.

use crate::envelope::request::WireUuid;
use crate::ops::memory::ActAs;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TxnBeginRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub txn_id: WireUuid,
    pub timeout_seconds: u32,
    /// Delegation is fixed at begin for the lifetime of the transaction.
    /// Commit and abort may restate the selector and must name the same identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TxnCommitRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub txn_id: WireUuid,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TxnAbortRequest {
    #[serde(with = "crate::cbor::byte_array16")]
    pub txn_id: WireUuid,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

// ============================================================
// Response payloads
// ============================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TxnBeginResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub txn_id: WireUuid,
    pub timeout_seconds: u32,
    pub started_at_unix_nanos: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TxnCommitResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub txn_id: WireUuid,
    pub committed_at_unix_nanos: u64,
    pub operations_applied: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TxnAbortResponse {
    #[serde(with = "crate::cbor::byte_array16")]
    pub txn_id: WireUuid,
    pub operations_discarded: u32,
}
