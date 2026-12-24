//! Lookup of the original receipt within the effective space.

use serde::{Deserialize, Serialize};

use crate::{envelope::ServerRequestId, ops::memory::ActAs, receipt::Receipt};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptLookupRequest {
    pub by: ReceiptLookupBy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", try_from = "LookupKeys")]
pub enum ReceiptLookupBy {
    IdempotencyKey(#[serde(with = "crate::cbor::byte_array16")] [u8; 16]),
    ServerRequestId(ServerRequestId),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LookupKeys {
    #[serde(default, with = "crate::cbor::opt_strict_byte_array16")]
    idempotency_key: Option<[u8; 16]>,
    #[serde(default, deserialize_with = "decode_id")]
    server_request_id: Option<ServerRequestId>,
}

fn decode_id<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ServerRequestId>, D::Error> {
    ServerRequestId::deserialize(deserializer).map(Some)
}

impl TryFrom<LookupKeys> for ReceiptLookupBy {
    type Error = &'static str;

    fn try_from(keys: LookupKeys) -> Result<Self, Self::Error> {
        match (keys.idempotency_key, keys.server_request_id) {
            (Some(key), None) => Ok(Self::IdempotencyKey(key)),
            (None, Some(id)) => Ok(Self::ServerRequestId(id)),
            _ => Err("receipt lookup requires exactly one selector"),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ReceiptLookupResponse {
    Found { receipt: Box<Receipt> },
    InFlight,
    NotFound,
}
