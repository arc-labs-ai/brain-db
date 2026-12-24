//! SUBSCRIBE / UNSUBSCRIBE plus filter sub-structs.

use crate::envelope::request::{WireMemoryId, WireSessionId, WireUuid};
use crate::ops::memory::ActAs;
use crate::shared::primitives::{ForgetMode, MemoryKindWire};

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
#[serde(deny_unknown_fields)]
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
    /// Restrict business and memory-scoped journal events to these memories.
    /// Journal lag notifications still cover the authorized space.
    pub memory_ids: Option<Vec<WireMemoryId>>,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimilarityFilter {
    pub reference_memory_id: WireMemoryId,
    pub threshold: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnsubscribeRequest {
    pub target_stream_id: u32,
}

// ============================================================
// Response payloads
// ============================================================

use crate::shared::enums::{EventType, LifecycleFailureCause, LifecycleStage};

/// Push event for a subscription.
///
/// Body carries `graph_payload`, an optional typed sidecar with
/// typed-graph event data. For cognitive events (`Encoded`,
/// `Forgotten`, `Reclaimed`, `KindChanged`) the field is `None`. For
/// typed-graph events, `graph_payload` carries the data.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SubscriptionEvent {
    pub event_type: EventType,
    /// Omitted when the event has no associated memory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_id: Option<WireMemoryId>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub journal: Option<Box<SubscriptionJournalEvent>>,
}

impl SubscriptionEvent {
    pub fn from_journal(journal: SubscriptionJournalEvent) -> Self {
        let (event_type, memory_id) = match &journal {
            SubscriptionJournalEvent::Lifecycle(event) => (EventType::Lifecycle, event.memory_id),
            SubscriptionJournalEvent::Lagged(_) | SubscriptionJournalEvent::LiveLagged(_) => {
                (EventType::Lagged, None)
            }
            SubscriptionJournalEvent::Superseded(event) => {
                (EventType::Superseded, Some(event.memory_id))
            }
            SubscriptionJournalEvent::Forgotten(event) => {
                (EventType::Forgotten, Some(event.memory_id))
            }
            SubscriptionJournalEvent::Restored(event) => {
                (EventType::Restored, Some(event.memory_id))
            }
        };
        Self {
            event_type,
            memory_id,
            session_id: 0,
            text: String::new(),
            kind: MemoryKindWire::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: 0,
            lsn: 0,
            graph_payload: None,
            edge_payload: None,
            journal: Some(Box::new(journal)),
        }
    }
}

/// An exclusive resume position in one exact space generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubscriptionCursor {
    #[serde(with = "crate::cbor::byte_array16")]
    pub generation: WireUuid,
    pub position: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum SubscriptionJournalEvent {
    Lifecycle(LifecycleEvent),
    Lagged(LaggedEvent),
    LiveLagged(LiveLaggedEvent),
    Superseded(SupersededEvent),
    Forgotten(ForgottenEvent),
    Restored(RestoredEvent),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LifecycleEvent {
    pub cursor: SubscriptionCursor,
    /// Omitted when the journal entry has no known memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_id: Option<WireMemoryId>,
    /// WAL position of the pipeline write or history change.
    pub write_lsn: u64,
    pub member: u32,
    pub attempt: u64,
    pub state: LifecycleState,
}

/// Records a memory being superseded by another memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SupersededEvent {
    pub cursor: SubscriptionCursor,
    pub memory_id: WireMemoryId,
    /// The memory that replaces the superseded memory.
    pub superseded_by: WireMemoryId,
}

/// Records a memory being forgotten, once per committed forget.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ForgottenEvent {
    pub cursor: SubscriptionCursor,
    pub memory_id: WireMemoryId,
    /// `Soft` stays restorable within the grace window; `Hard` is final.
    pub mode: ForgetMode,
}

/// Records a forgotten memory being restored.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RestoredEvent {
    pub cursor: SubscriptionCursor,
    pub memory_id: WireMemoryId,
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
        /// What an extraction verdict derived. Present only on an extraction
        /// completion; `count` stays the obligation's own count.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        extracted: Option<ExtractionYield>,
    },
    Skipped {
        obligation: LifecycleObligation,
    },
    Replaced {
        obligation: LifecycleObligation,
        replacement: LifecycleObligation,
    },
    /// A stage failed; the write will not settle in this attempt. Independent
    /// stages may still drain.
    Failed {
        stage: LifecycleStage,
        cause: LifecycleFailureCause,
    },
    /// The attempt ended with all required work complete.
    Settled,
    /// The attempt ended with nothing outstanding and a stage failure
    /// recorded, the failure named here. Sent once per such attempt; only an
    /// operator repair (`RepairStarted`) continues the write.
    Halted {
        stage: LifecycleStage,
        cause: LifecycleFailureCause,
    },
    /// A durable history change for the memory.
    HistoryChanged {
        ordinal: u16,
    },
}

/// What one extraction verdict derived from its memory.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExtractionYield {
    pub entities: u32,
    pub statements: u32,
    pub relations: u32,
    /// Extracted statements and relations the space's schema or merges left out.
    pub dropped: u32,
    /// Model tokens the verdict's compose attempt spent. Absent when no model
    /// call was made or the provider reported no usage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<DerivationUsage>,
}

/// Model tokens one derivation attempt spent, as its provider reported them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DerivationUsage {
    /// Every input token, cached ones included.
    pub prompt_tokens: u64,
    /// The input tokens served from the provider's prompt cache.
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub reasoning_tokens: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LifecycleObligation {
    pub stage: LifecycleStage,
    /// The item the obligation covers; sixteen zero bytes once that item is a
    /// hard-forgotten memory.
    #[serde(with = "crate::cbor::byte_array16")]
    pub item: WireUuid,
    pub token: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LaggedEvent {
    pub cursor: SubscriptionCursor,
    pub first_missed: u64,
    pub last_missed: u64,
}

/// Reports live events lost at the stream's current journal position.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LiveLaggedEvent {
    pub cursor: SubscriptionCursor,
    pub missed: u64,
}

/// Side-channel payload carried on an `EdgeAdded` / `EdgeRemoved` /
/// `EdgeSuperseded` subscription event. The same shape covers
/// memory-graph edges and typed-graph relations — kind discriminator
/// and optional `relation_id` distinguish them.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EdgeEventPayload {
    /// `0` = Memory, `1` = Entity — matches the `NodeRef::tag()` byte.
    pub from_kind: u8,
    #[serde(with = "crate::cbor::byte_array16")]
    pub from_id: WireUuid,
    pub to_kind: u8,
    #[serde(with = "crate::cbor::byte_array16")]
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

// ---------------------------------------------------------------------------
// Entity events.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityCreatedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub entity_id: WireUuid,
    pub entity_type_id: u32,
    pub canonical_name: String,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityUpdatedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub entity_id: WireUuid,
    pub entity_type_id: u32,
    /// `None` when the entity renders unnamed.
    pub canonical_name: Option<String>,
    pub embedding_version_changed: bool,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityRenamedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub entity_id: WireUuid,
    /// The name a read rendered before and after the rename; `None` where
    /// the entity rendered unnamed.
    pub old_canonical_name: Option<String>,
    pub new_canonical_name: Option<String>,
    pub old_moved_to_alias: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityMergedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub survivor: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub merged: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub audit_id: WireUuid,
    pub confidence: f32,
    pub statements_rerouted: u32,
    pub relations_rerouted: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntityUnmergedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub restored_entity_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub from_survivor: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub audit_id: WireUuid,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EntityTombstonedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub entity_id: WireUuid,
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Statement events.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementCreatedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    /// 1=Fact, 2=Preference, 3=Event.
    pub kind: u8,
    #[serde(with = "crate::cbor::byte_array16")]
    pub subject: WireUuid,
    pub predicate: String,
    pub confidence: f32,
    /// Whether the source affirms the statement or denies it.
    #[serde(with = "crate::ops::assertion_read::PolarityCodec")]
    pub polarity: brain_core::nodes::Polarity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StatementSupersededEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub old_statement_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub new_statement_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub chain_root: WireUuid,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StatementTombstonedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub statement_id: WireUuid,
    pub reason: String,
}

// ---------------------------------------------------------------------------
// Relation events.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationCreatedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub relation_id: WireUuid,
    pub relation_type: String,
    #[serde(with = "crate::cbor::byte_array16")]
    pub from: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub to: WireUuid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RelationSupersededEvent {
    #[serde(with = "crate::cbor::byte_array16")]
    pub old_relation_id: WireUuid,
    #[serde(with = "crate::cbor::byte_array16")]
    pub new_relation_id: WireUuid,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RelationTombstonedEvent {
    #[serde(with = "crate::cbor::byte_array16")]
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
    use crate::error::ProtocolError;
    use ciborium::value::Value;

    #[test]
    fn live_lagged_event_round_trip() {
        use crate::{Opcode, ResponseBody};

        let journal = SubscriptionJournalEvent::LiveLagged(LiveLaggedEvent {
            cursor: SubscriptionCursor {
                generation: uuid(1),
                position: 42,
            },
            missed: 7,
        });
        let event = SubscriptionEvent::from_journal(journal);
        assert_eq!(event.event_type, EventType::Lagged);
        assert_eq!(event.memory_id, None);
        let body = ResponseBody::SubscribeEvent(event);
        let bytes = body.encode();
        assert_eq!(
            ResponseBody::decode(Opcode::SubscribeEvent, &bytes).unwrap(),
            body
        );

        let mut envelope: Value = from_cbor_bytes(&bytes).unwrap();
        let fields = envelope.as_map().expect("subscription event map");
        assert!(!fields
            .iter()
            .any(|(key, _)| key.as_text() == Some("memory_id")));

        let journal = map_field(&mut envelope, "journal");
        let tag = map_field(journal, "type");
        assert_eq!(tag.as_text(), Some("live_lagged"));
        *tag = Value::Text("lagged".into());
        assert!(matches!(
            ResponseBody::decode(Opcode::SubscribeEvent, &to_cbor_bytes(&envelope)),
            Err(ProtocolError::MalformedPayload(_))
        ));
    }

    #[test]
    fn memories_lifecycle_event() {
        let cursor = SubscriptionCursor {
            generation: uuid(1),
            position: u64::MAX,
        };
        let memory_id = u128::MAX - 1;
        let events = [
            (
                EventType::Lifecycle,
                34,
                SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                    cursor,
                    memory_id: Some(memory_id),
                    write_lsn: 1,
                    member: 0,
                    attempt: 0,
                    state: LifecycleState::HistoryChanged { ordinal: 2 },
                }),
            ),
            (
                EventType::Superseded,
                36,
                SubscriptionJournalEvent::Superseded(SupersededEvent {
                    cursor,
                    memory_id,
                    superseded_by: u128::MAX,
                }),
            ),
            (
                EventType::Restored,
                37,
                SubscriptionJournalEvent::Restored(RestoredEvent { cursor, memory_id }),
            ),
        ];
        for (event_type, code, journal) in events {
            let event = SubscriptionEvent::from_journal(journal);
            assert_eq!(event.event_type, event_type);
            assert_eq!(to_cbor_bytes(&event.event_type), [0x18, code]);
            assert_eq!(event.memory_id, Some(memory_id));
            let bytes = to_cbor_bytes(&event);
            let decoded: SubscriptionEvent = from_cbor_bytes(&bytes).unwrap();
            assert_eq!(decoded, event);

            if event_type != EventType::Lifecycle {
                assert_missing_journal_field(&event, "memory_id");
            }
            if event_type == EventType::Superseded {
                assert_missing_journal_field(&event, "superseded_by");
            }
        }
    }

    #[test]
    fn memories_lifecycle_event_omits_unknown_memory() {
        let lifecycle = LifecycleEvent {
            cursor: SubscriptionCursor {
                generation: uuid(1),
                position: 3,
            },
            memory_id: None,
            write_lsn: 1,
            member: 0,
            attempt: 0,
            state: LifecycleState::Accepted,
        };

        for memory_id in [None, Some(u128::MAX - 1)] {
            let expected = LifecycleEvent {
                memory_id,
                ..lifecycle
            };
            let bytes = to_cbor_bytes(&expected);
            let Value::Map(fields) = from_cbor_bytes(&bytes).unwrap() else {
                panic!("expected lifecycle data map");
            };
            assert_eq!(
                fields
                    .iter()
                    .any(|(key, _)| key.as_text() == Some("memory_id")),
                memory_id.is_some()
            );
            assert_eq!(from_cbor_bytes::<LifecycleEvent>(&bytes).unwrap(), expected);
            assert_subscription_memory_id(SubscriptionJournalEvent::Lifecycle(expected), memory_id);
        }
    }

    #[test]
    fn memories_lifecycle_event_lagged_omits_memory_id() {
        assert_subscription_memory_id(
            SubscriptionJournalEvent::Lagged(LaggedEvent {
                cursor: SubscriptionCursor {
                    generation: uuid(1),
                    position: 3,
                },
                first_missed: 1,
                last_missed: 2,
            }),
            None,
        );
    }

    fn assert_subscription_memory_id(
        journal: SubscriptionJournalEvent,
        memory_id: Option<WireMemoryId>,
    ) {
        let event = SubscriptionEvent::from_journal(journal);
        assert_eq!(event.memory_id, memory_id);
        let bytes = to_cbor_bytes(&event);
        let Value::Map(fields) = from_cbor_bytes(&bytes).unwrap() else {
            panic!("expected subscription event map");
        };
        assert_eq!(
            fields
                .iter()
                .any(|(key, _)| key.as_text() == Some("memory_id")),
            memory_id.is_some()
        );
        assert_eq!(from_cbor_bytes::<SubscriptionEvent>(&bytes).unwrap(), event);
    }

    fn assert_missing_journal_field(event: &SubscriptionEvent, field: &str) {
        let mut envelope: Value = from_cbor_bytes(&to_cbor_bytes(event)).unwrap();
        let journal = map_field(&mut envelope, "journal");
        let Value::Map(data) = map_field(journal, "data") else {
            panic!("expected journal event data map");
        };
        let index = data
            .iter()
            .position(|(key, _)| key.as_text() == Some(field))
            .expect("required journal field");
        data.remove(index);
        assert!(
            matches!(
                from_cbor_bytes::<SubscriptionEvent>(&to_cbor_bytes(&envelope)),
                Err(ProtocolError::MalformedPayload(_)),
            ),
            "missing {field} must be refused"
        );
    }

    fn map_field<'a>(value: &'a mut Value, name: &str) -> &'a mut Value {
        let Value::Map(fields) = value else {
            panic!("expected CBOR map");
        };
        let (_, value) = fields
            .iter_mut()
            .find(|(key, _)| key.as_text() == Some(name))
            .expect("CBOR map field");
        value
    }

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
            polarity: brain_core::nodes::Polarity::Negative,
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
