//! Exact-space statistics and settlement status.

use serde::{Deserialize, Serialize};

use crate::ops::memory::ActAs;
use crate::shared::enums::{LifecycleFailureCause, LifecycleStage};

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

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStatusRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStatusResponse {
    pub accepted_write_lsn: u64,
    pub settled_through_lsn: u64,
    pub settled: bool,
    pub extraction_pending: u64,
    pub entity_resolution_pending: u64,
    pub statement_indexing_pending: u64,
    pub lexical_publication_pending: u64,
    pub statement_vectors_queued: u64,
    pub statement_vectors_in_flight: u64,
    pub auto_edges_pending: u64,
    pub temporal_edges_pending: u64,
    pub failed_writes: u64,
    pub first_failure: Option<SpaceStatusFailure>,
    pub latest_failure: Option<SpaceStatusFailure>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStatusFailure {
    pub write_lsn: u64,
    pub member: u32,
    pub stage: LifecycleStage,
    pub cause: LifecycleFailureCause,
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
