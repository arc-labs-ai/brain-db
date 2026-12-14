//! Exact-space statistics and settlement status.

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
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
    pub schema_rederivation: SchemaRederivationStatus,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStatusFailure {
    pub write_lsn: u64,
    pub member: u32,
    pub stage: LifecycleStage,
    pub cause: LifecycleFailureCause,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaRederivationState {
    Idle,
    Running,
    Complete,
    Failed,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SchemaRederivationStatusFields")]
pub struct SchemaRederivationStatus {
    #[serde(serialize_with = "schema_generation_id::serialize")]
    schema_generation_id: SchemaGenerationId,
    state: SchemaRederivationState,
    scan_complete: bool,
    examined: u64,
    replaced: u64,
    skipped: u64,
    pending: u64,
    failed: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SchemaRederivationStatusError {
    #[error("schema re-derivation outcomes and pending tickets exceed examined candidates")]
    InvalidCounters,
    #[error("schema re-derivation state conflicts with scan progress or counters")]
    InvalidState,
}

impl SchemaRederivationStatus {
    /// The initial schema baseline has no scan and no examined candidates.
    #[must_use]
    pub const fn idle(schema_generation_id: SchemaGenerationId) -> Self {
        Self {
            schema_generation_id,
            state: SchemaRederivationState::Idle,
            scan_complete: false,
            examined: 0,
            replaced: 0,
            skipped: 0,
            pending: 0,
            failed: 0,
        }
    }

    /// A rebuild reaches a terminal state when the scan and all tickets finish.
    pub fn new(
        schema_generation_id: SchemaGenerationId,
        scan_complete: bool,
        examined: u64,
        replaced: u64,
        skipped: u64,
        pending: u64,
        failed: u64,
    ) -> Result<Self, SchemaRederivationStatusError> {
        let accounted = replaced
            .checked_add(skipped)
            .and_then(|count| count.checked_add(pending))
            .and_then(|count| count.checked_add(failed))
            .ok_or(SchemaRederivationStatusError::InvalidCounters)?;
        if accounted > examined {
            return Err(SchemaRederivationStatusError::InvalidCounters);
        }

        let state = match (scan_complete, pending, failed) {
            (true, 0, 0) => SchemaRederivationState::Complete,
            (true, 0, _) => SchemaRederivationState::Failed,
            _ => SchemaRederivationState::Running,
        };
        Ok(Self {
            schema_generation_id,
            state,
            scan_complete,
            examined,
            replaced,
            skipped,
            pending,
            failed,
        })
    }

    #[must_use]
    pub const fn schema_generation_id(&self) -> SchemaGenerationId {
        self.schema_generation_id
    }

    #[must_use]
    pub const fn state(&self) -> SchemaRederivationState {
        self.state
    }

    #[must_use]
    pub const fn scan_complete(&self) -> bool {
        self.scan_complete
    }

    #[must_use]
    pub const fn examined(&self) -> u64 {
        self.examined
    }

    #[must_use]
    pub const fn replaced(&self) -> u64 {
        self.replaced
    }

    #[must_use]
    pub const fn skipped(&self) -> u64 {
        self.skipped
    }

    #[must_use]
    pub const fn pending(&self) -> u64 {
        self.pending
    }

    #[must_use]
    pub const fn failed(&self) -> u64 {
        self.failed
    }
}

#[derive(Deserialize)]
struct SchemaRederivationStatusFields {
    #[serde(deserialize_with = "schema_generation_id::deserialize")]
    schema_generation_id: SchemaGenerationId,
    state: SchemaRederivationState,
    scan_complete: bool,
    examined: u64,
    replaced: u64,
    skipped: u64,
    pending: u64,
    failed: u64,
}

impl TryFrom<SchemaRederivationStatusFields> for SchemaRederivationStatus {
    type Error = SchemaRederivationStatusError;

    fn try_from(fields: SchemaRederivationStatusFields) -> Result<Self, Self::Error> {
        let status = Self::new(
            fields.schema_generation_id,
            fields.scan_complete,
            fields.examined,
            fields.replaced,
            fields.skipped,
            fields.pending,
            fields.failed,
        )?;
        match fields.state {
            SchemaRederivationState::Idle if !status.scan_complete && status.examined == 0 => {
                Ok(Self::idle(fields.schema_generation_id))
            }
            state if state == status.state => Ok(status),
            _ => Err(SchemaRederivationStatusError::InvalidState),
        }
    }
}

mod schema_generation_id {
    use std::fmt;

    use brain_core::nodes::assertion_derivation::SchemaGenerationId;
    use serde::de::{Error, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        id: &SchemaGenerationId,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(id.as_bytes())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SchemaGenerationId, D::Error> {
        struct IdVisitor;

        impl Visitor<'_> for IdVisitor {
            type Value = SchemaGenerationId;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a 32-byte CBOR byte string")
            }

            fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
                let id = bytes
                    .try_into()
                    .map_err(|_| E::invalid_length(bytes.len(), &self))?;
                Ok(SchemaGenerationId::from_bytes(id))
            }
        }

        deserializer.deserialize_bytes(IdVisitor)
    }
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
