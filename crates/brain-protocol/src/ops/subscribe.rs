//! SUBSCRIBE / UNSUBSCRIBE plus filter sub-structs.

use crate::envelope::request::{WireMemoryId, WireSessionId, WireUuid};
use crate::ops::memory::ActAs;
use crate::shared::primitives::MemoryKindWire;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubscribeRequest {
    pub filter: SubscriptionFilter,
    /// Start at the beginning of the journal unless an explicit cursor is supplied.
    pub include_history: bool,
    /// Resume after the supplied exact-generation position.
    pub from_cursor: Option<SubscriptionCursor>,
    /// Positive upper bound on the number of journal entries read in one page.
    pub max_inflight: u32,
    /// Effective identity this subscription runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SubscriptionFilter {
    pub session_filter: Option<Vec<WireSessionId>>,
    pub kinds: Option<Vec<MemoryKindWire>>,
    pub similar_to: Option<SimilarityFilter>,
    /// The space whose events the subscriber wants, named by its resolved
    /// id. The server accepts only the caller's effective space (the
    /// `act_as` target when the subscription carries one) and refuses
    /// `None`, an empty list, or any other id: a shard is multi-tenant, so
    /// an unfiltered feed would carry other tenants' events.
    #[serde(with = "crate::cbor::opt_vec_byte_array16")]
    pub spaces: Option<Vec<WireUuid>>,
    /// Restrict ordinary business events to these memories. Journal events
    /// always cover the entire authorized space.
    pub memory_ids: Option<Vec<WireMemoryId>>,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SimilarityFilter {
    pub reference_memory_id: WireMemoryId,
    pub threshold: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UnsubscribeRequest {
    pub target_stream_id: u32,
}

// ============================================================
// Response payloads
// ============================================================

use crate::shared::enums::{
    EventType, LifecycleFailureCause, LifecycleStage, StageKind, StageOutcome, StagePayload,
};

/// Push event for a subscription.
///
/// Body carries `graph_payload`, an optional typed sidecar with
/// typed-graph event data. For cognitive events (`Encoded`,
/// `Forgotten`, `Reclaimed`, `KindChanged`) the field is `None`. For
/// typed-graph events the cognitive fields (`memory_id`, `session_id`,
/// `kind`, `salience`, `text`) are zero-filled and `graph_payload`
/// carries the data.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SubscriptionEvent {
    pub event_type: EventType,
    pub memory_id: WireMemoryId,
    pub session_id: WireSessionId,
    pub text: String,
    pub kind: MemoryKindWire,
    pub salience: f32,
    pub timestamp_unix_nanos: u64,
    pub lsn: u64,
    /// `None` for cognitive events; `Some(_)` for typed-graph events.
    pub graph_payload: Option<GraphEventPayload>,
    /// `Some(_)` when `event_type` is `EdgeAdded`, `EdgeRemoved` or
    /// `EdgeSuperseded` — unified-edge change-feed events. LINK /
    /// UNLINK, typed-relation create / supersede / tombstone all
    /// surface here. `None` for every other event.
    pub edge_payload: Option<EdgeEventPayload>,
    /// `Some(_)` when `event_type == StageCompleted` — one background
    /// stage of a write's pipeline finished. The triple
    /// `(memory_id, stage_kind, outcome)` is the wait-helper's
    /// match-key; `payload` carries the per-stage detail. `None` for
    /// every other event.
    pub stage_kind: Option<StageKind>,
    pub stage_outcome: Option<StageOutcome>,
    pub stage_payload: Option<StagePayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal: Option<Box<SubscriptionJournalEvent>>,
}

impl SubscriptionEvent {
    pub fn from_journal(journal: SubscriptionJournalEvent) -> Self {
        let event_type = match &journal {
            SubscriptionJournalEvent::Lifecycle(_) => EventType::Lifecycle,
            SubscriptionJournalEvent::Lagged(_) => EventType::Lagged,
        };
        Self {
            event_type,
            memory_id: 0,
            session_id: 0,
            text: String::new(),
            kind: MemoryKindWire::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: 0,
            lsn: 0,
            graph_payload: None,
            edge_payload: None,
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            journal: Some(Box::new(journal)),
        }
    }
}

/// An exclusive resume position in one exact space generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SubscriptionCursor {
    #[serde(with = "serde_bytes")]
    pub generation: WireUuid,
    pub position: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum SubscriptionJournalEvent {
    Lifecycle(LifecycleEvent),
    Lagged(LaggedEvent),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LifecycleEvent {
    pub cursor: SubscriptionCursor,
    pub write_lsn: u64,
    pub member: u32,
    pub attempt: u64,
    pub state: LifecycleState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum LifecycleState {
    Accepted,
    RepairStarted,
    Queued {
        obligation: LifecycleObligation,
    },
    Started {
        obligation: LifecycleObligation,
    },
    Retrying {
        obligation: LifecycleObligation,
    },
    Completed {
        obligation: LifecycleObligation,
        count: u64,
    },
    Replaced {
        obligation: LifecycleObligation,
        replacement: LifecycleObligation,
    },
    Failed {
        stage: LifecycleStage,
        cause: LifecycleFailureCause,
    },
    Settled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LifecycleObligation {
    pub stage: LifecycleStage,
    #[serde(with = "serde_bytes")]
    pub item: WireUuid,
    pub token: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LaggedEvent {
    pub cursor: SubscriptionCursor,
    pub first_missed: u64,
    pub last_missed: u64,
}

/// Side-channel payload carried on an `EdgeAdded` / `EdgeRemoved` /
/// `EdgeSuperseded` subscription event. The same shape covers
/// memory-graph edges and typed-graph relations — kind discriminator
/// and optional `relation_id` distinguish them.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EdgeEventPayload {
    /// `0` = Memory, `1` = Entity — matches the `NodeRef::tag()` byte.
    pub from_kind: u8,
    #[serde(with = "serde_bytes")]
    pub from_id: WireUuid,
    pub to_kind: u8,
    #[serde(with = "serde_bytes")]
    pub to_id: WireUuid,
    /// `0` = Builtin memory-graph kind, `1` = Mentions, `2` = Typed
    /// relation. Matches `EdgeKindRef` discriminator.
    pub edge_kind_tag: u8,
    /// Discriminator-specific payload byte:
    /// - `Builtin(EdgeKind)` → the memory-graph `EdgeKind` u8.
    /// - `Mentions` → 0.
    /// - `Typed(RelationTypeId)` → low byte; full id in
    ///   `relation_type_id`.
    pub edge_kind_byte: u8,
    /// `Some(_)` for typed-relation events (`Typed(RelationTypeId)`).
    /// `None` for memory-graph / mentions edges.
    pub relation_type_id: Option<u32>,
    /// Per-edge weight from `EdgeData`. Typed-relation rows write
    /// `1.0` (sidecar carries `confidence`).
    pub weight: f32,
    /// `Some(_)` for typed-relation events — the per-relation
    /// disambiguator id. `None` for memory-graph / mentions edges.
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub relation_id: Option<WireUuid>,
    /// Only populated for `EdgeSuperseded` — the prior relation that
    /// got replaced.
    #[serde(with = "crate::cbor::opt_byte_array16")]
    pub superseded_relation_id: Option<WireUuid>,
    /// Origin discriminator copied from
    /// `brain_metadata::tables::edge::origin::*`:
    /// `0` = `EXPLICIT` (LINK / RELATION_LINK / WAL replay of either),
    /// `1` = `AUTO_DERIVED` (worker-inferred, e.g. AutoEdgeWorker's
    /// `SimilarTo`).
    /// Spaces driving on the change feed filter by this so they can
    /// distinguish edges they wrote from edges the server inferred.
    pub origin: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct UnsubscribeResponse {
    pub target_stream_id: u32,
    pub final_cursor: Option<SubscriptionCursor>,
}

// ============================================================
// Event payloads
// ============================================================

// ---------------------------------------------------------------------------
// Top-level union.
// ---------------------------------------------------------------------------

/// Typed payload for a typed-graph SUBSCRIBE event. Discriminated by
/// the parent [`crate::ops::subscribe::SubscriptionEvent::event_type`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum GraphEventPayload {
    // Entity events.
    EntityCreated(EntityCreatedEvent),
    EntityUpdated(EntityUpdatedEvent),
    EntityRenamed(EntityRenamedEvent),
    EntityMerged(EntityMergedEvent),
    EntityUnmerged(EntityUnmergedEvent),
    EntityTombstoned(EntityTombstonedEvent),

    // Statement events.
    StatementCreated(StatementCreatedEvent),
    StatementSuperseded(StatementSupersededEvent),
    StatementTombstoned(StatementTombstonedEvent),

    // Relation events.
    RelationCreated(RelationCreatedEvent),
    RelationSuperseded(RelationSupersededEvent),
    RelationTombstoned(RelationTombstonedEvent),

    // Schema events.
    SchemaUpdated(SchemaUpdatedEvent),
}

/// Durable WAL-body counterpart to a `StageCompleted` subscribe event.
///
/// Typed-graph events (above) don't carry a real `memory_id` — they
/// zero-fill it and rely on their own typed body for identity. Stage
/// events are keyed on the real source memory, so unlike
/// [`GraphEventPayload`] this body carries `memory_id` itself rather
/// than depending on substrate fields the durable record framing
/// otherwise supplies.
///
/// CBOR-encoded and appended as an opaque-body WAL record (kind
/// `StageCompleted`, always flagged `FLAG_SUBSCRIBE_EVENT`) alongside
/// the live bus publish, mirroring how typed-graph events get a
/// durable, subscribe-replayable counterpart. There is no separate
/// "durable write record" for a stage completion the way there is for
/// typed-graph mutations — this WAL record *is* the sole durable
/// trace of the event, so recovery must still skip it via the flag
/// (it is not state to hydrate into any table).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StageCompletedEventBody {
    pub memory_id: WireMemoryId,
    pub stage_kind: StageKind,
    pub stage_outcome: StageOutcome,
    pub stage_payload: StagePayload,
}

// ---------------------------------------------------------------------------
// Entity events.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityCreatedEvent {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    pub entity_type_id: u32,
    pub canonical_name: String,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityUpdatedEvent {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    pub entity_type_id: u32,
    /// `None` when the entity renders unnamed.
    pub canonical_name: Option<String>,
    pub embedding_version_changed: bool,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityRenamedEvent {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    /// The name a read rendered before and after the rename; `None` where
    /// the entity rendered unnamed.
    pub old_canonical_name: Option<String>,
    pub new_canonical_name: Option<String>,
    pub old_moved_to_alias: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityMergedEvent {
    #[serde(with = "serde_bytes")]
    pub survivor: WireUuid,
    #[serde(with = "serde_bytes")]
    pub merged: WireUuid,
    #[serde(with = "serde_bytes")]
    pub audit_id: WireUuid,
    pub confidence: f32,
    pub statements_rerouted: u32,
    pub relations_rerouted: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityUnmergedEvent {
    #[serde(with = "serde_bytes")]
    pub restored_entity_id: WireUuid,
    #[serde(with = "serde_bytes")]
    pub from_survivor: WireUuid,
    #[serde(with = "serde_bytes")]
    pub audit_id: WireUuid,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityTombstonedEvent {
    #[serde(with = "serde_bytes")]
    pub entity_id: WireUuid,
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Statement events.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementCreatedEvent {
    #[serde(with = "serde_bytes")]
    pub statement_id: WireUuid,
    /// 1=Fact, 2=Preference, 3=Event.
    pub kind: u8,
    #[serde(with = "serde_bytes")]
    pub subject: WireUuid,
    pub predicate: String,
    pub confidence: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementSupersededEvent {
    #[serde(with = "serde_bytes")]
    pub old_statement_id: WireUuid,
    #[serde(with = "serde_bytes")]
    pub new_statement_id: WireUuid,
    #[serde(with = "serde_bytes")]
    pub chain_root: WireUuid,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementTombstonedEvent {
    #[serde(with = "serde_bytes")]
    pub statement_id: WireUuid,
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Relation events.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationCreatedEvent {
    #[serde(with = "serde_bytes")]
    pub relation_id: WireUuid,
    pub relation_type: String,
    #[serde(with = "serde_bytes")]
    pub from: WireUuid,
    #[serde(with = "serde_bytes")]
    pub to: WireUuid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RelationSupersededEvent {
    #[serde(with = "serde_bytes")]
    pub old_relation_id: WireUuid,
    #[serde(with = "serde_bytes")]
    pub new_relation_id: WireUuid,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationTombstonedEvent {
    #[serde(with = "serde_bytes")]
    pub relation_id: WireUuid,
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Schema events.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaUpdatedEvent {
    /// Namespace whose active schema changed.
    pub namespace: String,
    pub from_version: u32,
    pub to_version: u32,
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cbor::{from_cbor_bytes, to_cbor_bytes};

    fn uuid(seed: u8) -> WireUuid {
        let mut u = [0u8; 16];
        for (i, b) in u.iter_mut().enumerate() {
            *b = seed.wrapping_add(i as u8);
        }
        u
    }

    fn roundtrip(payload: GraphEventPayload) {
        let bytes = to_cbor_bytes(&payload);
        let decoded: GraphEventPayload = from_cbor_bytes(&bytes).unwrap();
        assert_eq!(decoded, payload);
    }

    #[test]
    fn entity_created_round_trip() {
        roundtrip(GraphEventPayload::EntityCreated(EntityCreatedEvent {
            entity_id: uuid(1),
            entity_type_id: 1,
            canonical_name: "Alice".into(),
        }));
    }

    #[test]
    fn entity_merged_round_trip() {
        roundtrip(GraphEventPayload::EntityMerged(EntityMergedEvent {
            survivor: uuid(2),
            merged: uuid(3),
            audit_id: uuid(4),
            confidence: 0.93,
            statements_rerouted: 0,
            relations_rerouted: 0,
        }));
    }

    #[test]
    fn entity_unmerged_round_trip() {
        roundtrip(GraphEventPayload::EntityUnmerged(EntityUnmergedEvent {
            restored_entity_id: uuid(5),
            from_survivor: uuid(6),
            audit_id: uuid(7),
        }));
    }

    #[test]
    fn entity_tombstoned_round_trip() {
        roundtrip(GraphEventPayload::EntityTombstoned(EntityTombstonedEvent {
            entity_id: uuid(8),
            reason: "obsolete".into(),
        }));
    }

    #[test]
    fn statement_event_round_trips() {
        roundtrip(GraphEventPayload::StatementCreated(StatementCreatedEvent {
            statement_id: uuid(10),
            kind: 1,
            subject: uuid(11),
            predicate: "brain:has_role".into(),
            confidence: 0.85,
        }));
    }

    #[test]
    fn relation_event_round_trips() {
        roundtrip(GraphEventPayload::RelationCreated(RelationCreatedEvent {
            relation_id: uuid(20),
            relation_type: "brain:manages".into(),
            from: uuid(21),
            to: uuid(22),
        }));
    }

    #[test]
    fn schema_event_round_trips() {
        roundtrip(GraphEventPayload::SchemaUpdated(SchemaUpdatedEvent {
            namespace: "acme".into(),
            from_version: 1,
            to_version: 2,
        }));
    }

    #[test]
    fn schema_event_refuses_foreign_fields() {
        use ciborium::value::Value;

        let event = Value::Map(vec![
            (Value::Text("namespace".into()), Value::Text("acme".into())),
            (Value::Text("from_version".into()), Value::Integer(1.into())),
            (Value::Text("to_version".into()), Value::Integer(2.into())),
            (Value::Text("unexpected".into()), Value::Bool(true)),
        ]);
        assert!(from_cbor_bytes::<SchemaUpdatedEvent>(&to_cbor_bytes(&event)).is_err());
    }
}
