//! Exact-space statistics and settlement status.

use brain_core::nodes::assertion_derivation::SchemaGenerationId;
use serde::{Deserialize, Serialize};

use crate::ops::memory::ActAs;
use crate::ops::space::ExtractionMode;
use crate::shared::enums::{LifecycleFailureCause, LifecycleStage};

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
#[serde(deny_unknown_fields)]
pub struct SpaceStatusRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpaceStatusResponse {
    pub accepted_write_lsn: u64,
    /// Every write at or below this LSN has no outstanding work: it finished
    /// processing or ended in a terminal failure reported below.
    pub settled_through_lsn: u64,
    /// No write has outstanding work; terminal failures do not hold it false.
    pub settled: bool,
    /// Every write is settled and no derivation stage has work queued or in
    /// flight: embedding, extraction, entity resolution, statement indexing,
    /// lexical publication, statement vectors, links, auto and temporal
    /// edges, consolidation and schema re-derivation. Only background work
    /// started by a later write or schema change makes it false again.
    pub quiescent: bool,
    /// Writes whose memory still waits for its embedding.
    pub embedding_pending: u64,
    pub extraction_pending: u64,
    pub entity_resolution_pending: u64,
    pub statement_indexing_pending: u64,
    /// Lexical changes the statement index has yet to publish, whether or not
    /// a write waits on them, and never fewer than the writes waiting on one.
    pub lexical_publication_pending: u64,
    pub statement_vectors_queued: u64,
    pub statement_vectors_in_flight: u64,
    /// Memories queued for their similarity and temporal links.
    pub links_pending: u64,
    pub auto_edges_pending: u64,
    pub temporal_edges_pending: u64,
    /// Memories queued for consolidation, including those a running pass
    /// holds until it commits.
    pub consolidation_pending: u64,
    /// Writes whose processing ended in a terminal failure.
    pub failed_writes: u64,
    /// Open entities waiting under the identity keys their referring roles
    /// carried. Each resolves whenever identity arrives for one of its keys;
    /// neither verdict waits for them.
    pub open_references: u64,
    /// Open references with a review proposal pending against the
    /// confirmed entities holding their key. Neither verdict waits for them.
    pub ambiguous_references: u64,
    /// Referring roles the space's current publications keep as their
    /// words because they carry no key any identity could resolve. They
    /// never become entities; neither verdict waits for them.
    pub unkeyed_references: u64,
    /// Facts refused when they were composed, or dropped at admission as
    /// stating nothing (`self_relation`). They are not failed writes.
    pub refused_facts: u64,
    pub first_failure: Option<SpaceStatusFailure>,
    pub latest_failure: Option<SpaceStatusFailure>,
    pub schema_rederivation: SchemaRederivationStatus,
    /// Memories queued for embedding and extraction, as the space last
    /// measured them.
    pub processing_lag: u64,
    /// The lag the space may reach before new writes wait for it to drain.
    pub processing_lag_budget: u64,
}

impl SpaceStatusResponse {
    /// This status with `quiescent` decided from its own counters: true only
    /// when every write is settled, every stage counter is zero and schema
    /// re-derivation is not running.
    #[must_use]
    pub fn with_quiescent_verdict(self) -> Self {
        let stages = [
            self.embedding_pending,
            self.extraction_pending,
            self.entity_resolution_pending,
            self.statement_indexing_pending,
            self.lexical_publication_pending,
            self.statement_vectors_queued,
            self.statement_vectors_in_flight,
            self.links_pending,
            self.auto_edges_pending,
            self.temporal_edges_pending,
            self.consolidation_pending,
            self.processing_lag,
        ];
        let quiescent = self.settled
            && stages.iter().all(|pending| *pending == 0)
            && self.schema_rederivation.state() != SchemaRederivationState::Running;
        Self { quiescent, ..self }
    }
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

    fn drained_status() -> SpaceStatusResponse {
        SpaceStatusResponse {
            accepted_write_lsn: 41,
            settled_through_lsn: 41,
            settled: true,
            quiescent: false,
            embedding_pending: 0,
            extraction_pending: 0,
            entity_resolution_pending: 0,
            statement_indexing_pending: 0,
            lexical_publication_pending: 0,
            statement_vectors_queued: 0,
            statement_vectors_in_flight: 0,
            links_pending: 0,
            auto_edges_pending: 0,
            temporal_edges_pending: 0,
            consolidation_pending: 0,
            failed_writes: 1,
            open_references: 0,
            ambiguous_references: 0,
            unkeyed_references: 0,
            refused_facts: 0,
            first_failure: None,
            latest_failure: None,
            schema_rederivation: SchemaRederivationStatus::idle(SchemaGenerationId::from_bytes(
                [7; 32],
            )),
            processing_lag: 0,
            processing_lag_budget: 1024,
        }
    }

    #[test]
    fn a_settled_space_is_quiescent_only_when_no_stage_holds_work() {
        let drained = drained_status().with_quiescent_verdict();
        assert!(drained.quiescent, "terminal failures do not hold it false");

        let backlogs: [fn(&mut SpaceStatusResponse); 12] = [
            |s| s.embedding_pending = 1,
            |s| s.extraction_pending = 1,
            |s| s.entity_resolution_pending = 1,
            |s| s.statement_indexing_pending = 1,
            |s| s.lexical_publication_pending = 1,
            |s| s.statement_vectors_queued = 1,
            |s| s.statement_vectors_in_flight = 1,
            |s| s.links_pending = 1,
            |s| s.auto_edges_pending = 1,
            |s| s.temporal_edges_pending = 1,
            |s| s.consolidation_pending = 1,
            |s| s.processing_lag = 1,
        ];
        for (stage, backlog) in backlogs.iter().enumerate() {
            let mut status = drained_status();
            backlog(&mut status);
            assert!(
                !status.with_quiescent_verdict().quiescent,
                "stage {stage} holds work"
            );
        }

        let unsettled = SpaceStatusResponse {
            settled: false,
            ..drained_status()
        };
        assert!(!unsettled.with_quiescent_verdict().quiescent);

        let rederiving = SpaceStatusResponse {
            schema_rederivation: SchemaRederivationStatus::new(
                SchemaGenerationId::from_bytes([8; 32]),
                false,
                3,
                1,
                0,
                1,
                0,
            )
            .unwrap(),
            ..drained_status()
        };
        assert!(!rederiving.with_quiescent_verdict().quiescent);
    }

    #[test]
    fn open_ambiguous_and_unkeyed_references_and_refused_facts_hold_neither_verdict() {
        let status = SpaceStatusResponse {
            open_references: 3,
            ambiguous_references: 2,
            unkeyed_references: 5,
            refused_facts: 1,
            ..drained_status()
        }
        .with_quiescent_verdict();
        assert!(status.settled);
        assert!(status.quiescent);
        assert_eq!(status.failed_writes, 1, "resolution counts never fold in");
    }

    #[test]
    fn resolution_counts_round_trip_as_unsigned_status_fields() {
        let status = SpaceStatusResponse {
            open_references: u64::MAX,
            ambiguous_references: 1 << 32,
            unkeyed_references: 1 << 33,
            refused_facts: 24,
            ..drained_status()
        };
        let mut encoded = Vec::new();
        ciborium::into_writer(&status, &mut encoded).unwrap();
        let fields: ciborium::Value = ciborium::from_reader(encoded.as_slice()).unwrap();
        let field = |name: &str| {
            fields
                .as_map()
                .unwrap()
                .iter()
                .find(|(key, _)| key.as_text() == Some(name))
                .map(|(_, value)| value.as_integer().map(i128::from))
                .unwrap_or_else(|| panic!("{name} is on the wire"))
        };
        assert_eq!(field("open_references"), Some(i128::from(u64::MAX)));
        assert_eq!(field("ambiguous_references"), Some(1 << 32));
        assert_eq!(field("unkeyed_references"), Some(1 << 33));
        assert_eq!(field("refused_facts"), Some(24));
        let decoded: SpaceStatusResponse = ciborium::from_reader(encoded.as_slice()).unwrap();
        assert_eq!(decoded, status);
    }

    #[test]
    fn a_consolidation_backlog_alone_holds_a_settled_space_busy() {
        let status = SpaceStatusResponse {
            consolidation_pending: 32,
            ..drained_status()
        }
        .with_quiescent_verdict();
        assert!(status.settled);
        assert!(!status.quiescent);
    }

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
