//! Exact-space statistics and settlement status.

use serde::{Deserialize, Serialize};

use crate::ops::memory::ActAs;
use crate::ops::space::ExtractionMode;
use crate::shared::enums::{LifecycleFailureCause, LifecycleStage};

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStateRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStateResponse {
    pub counts: Known<SpaceCounts>,
    pub by_kind: Known<MemoryKindCounts>,
    pub stored_bytes: Known<StoreClassBytes>,
    pub stats_epoch: u64,
    /// The configured extraction mode, including while statistics rebuild.
    pub extraction: ExtractionMode,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_unix_nanos: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_id: Option<u128>,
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
    pub memories: Count,
    pub entities: Count,
    pub relations: Count,
    pub sessions: Count,
    pub statements: Count,
    /// Soft-forgotten memories whose restore deadline has not passed.
    pub forgotten: Count,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MemoryKindCounts {
    pub episodic: Count,
    pub semantic: Count,
    pub consolidated: Count,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Count {
    Exact { value: u64 },
    Unindexed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StoreClassBytes {
    pub records: u64,
    pub vectors: u64,
    pub lexical: u64,
    pub graph: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memories_space_state_census_and_exactness() {
        let fixture = serde_json::json!({
            "counts": {"state": "exact", "value": {
                "memories": {"state": "exact", "value": 12},
                "entities": {"state": "exact", "value": 0},
                "relations": {"state": "exact", "value": 0},
                "sessions": {"state": "exact", "value": 1},
                "statements": {"state": "exact", "value": 3},
                "forgotten": {"state": "unindexed"}
            }},
            "by_kind": {"state": "exact", "value": {
                "episodic": {"state": "exact", "value": 12},
                "semantic": {"state": "exact", "value": 0},
                "consolidated": {"state": "exact", "value": 0}
            }},
            "stored_bytes": {"state": "exact", "value": {
                "records": 512, "vectors": 4096, "lexical": 256, "graph": 0
            }},
            "stats_epoch": 9,
            "extraction": "enabled"
        });
        let state: SpaceStateResponse = serde_json::from_value(fixture.clone()).unwrap();
        let mut encoded = Vec::new();
        ciborium::into_writer(&state, &mut encoded).unwrap();
        let decoded: SpaceStateResponse = ciborium::from_reader(encoded.as_slice()).unwrap();
        assert_eq!(decoded, state);
        assert_eq!(serde_json::to_value(decoded).unwrap(), fixture);
    }
}
