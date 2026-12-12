//! Exact space statistics or the reason they cannot be reported.

use serde::{Deserialize, Serialize};

use crate::ops::memory::ActAs;

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStateRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStateResponse {
    pub counts: Known<SpaceCounts>,
    pub stored_bytes: Known<StoreClassBytes>,
    pub stats_epoch: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Known<T> {
    Exact { value: T },
    Unknown { reason: UnknownReason },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnknownReason {
    Rebuilding,
    Unavailable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceCounts {
    pub memories: u64,
    pub entities: u64,
    pub relations: u64,
    pub sessions: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StoreClassBytes {
    pub records: u64,
    pub vectors: u64,
    pub lexical: u64,
    pub graph: u64,
}
