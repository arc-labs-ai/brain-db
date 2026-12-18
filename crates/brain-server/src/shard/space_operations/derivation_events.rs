//! The live subscribe events an applied derivation publishes on its space's
//! subscriptions: one typed-graph event per object it committed, in commit
//! order, each naming the source memory whose derivation committed it.
//!
//! - `EntityCreated` for an entity the derivation created.
//! - `StatementCreated` for a statement that became its own row, or
//!   `StatementSuperseded` once per claim it displaced.
//! - `StatementTombstoned` for a claim a re-derivation retired, with the
//!   reason `re-derived`.
//! - `RelationCreated` for a relation that became its own row, or
//!   `RelationSuperseded` when it replaced a relation.
//!
//! An object folded into one on record publishes nothing. The events carry
//! no WAL position (LSN 0) and are stamped with the derivation's commit time.

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId, StatementKind};
use brain_metadata::{CommittedObject, CommittedObjects};
use brain_ops::{EventBus, EventEnvelope};
use brain_protocol::envelope::response::EventType;
use brain_protocol::{
    EntityCreatedEvent, GraphEventPayload, RelationCreatedEvent, RelationSupersededEvent,
    StatementCreatedEvent, StatementSupersededEvent, StatementTombstonedEvent,
};

/// The reason a re-derivation's retired claim reports.
const REDERIVED: &str = "re-derived";

/// Publishes the events of `committed` on `bus` for `space`.
pub fn publish(bus: &EventBus, space: SpaceId, committed: &CommittedObjects) {
    let memory_id = committed.source().unwrap_or(MemoryId::NULL);
    for object in committed.objects() {
        let (event_type, payload) = event(object);
        bus.publish_prestamped(EventEnvelope {
            lsn: 0,
            event_type,
            memory_id,
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: committed.committed_at_unix_nanos(),
            text: None,
            graph_payload: Some(payload),
            edge_payload: None,
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            space_id: space,
            vector: None,
        });
    }
}

fn event(object: &CommittedObject) -> (EventType, GraphEventPayload) {
    match object {
        CommittedObject::EntityCreated {
            id,
            entity_type,
            name,
        } => (
            EventType::EntityCreated,
            GraphEventPayload::EntityCreated(EntityCreatedEvent {
                entity_id: id.to_bytes(),
                entity_type_id: entity_type.raw(),
                canonical_name: name.clone(),
            }),
        ),
        CommittedObject::StatementCreated {
            id,
            kind,
            subject,
            predicate,
            confidence,
            polarity,
        } => (
            EventType::StatementCreated,
            GraphEventPayload::StatementCreated(StatementCreatedEvent {
                statement_id: id.to_bytes(),
                kind: statement_kind_code(*kind),
                subject: subject.to_bytes(),
                predicate: predicate.clone(),
                confidence: *confidence,
                polarity: *polarity,
            }),
        ),
        CommittedObject::StatementSuperseded {
            old,
            new,
            chain_root,
        } => (
            EventType::StatementSuperseded,
            GraphEventPayload::StatementSuperseded(StatementSupersededEvent {
                old_statement_id: old.to_bytes(),
                new_statement_id: new.to_bytes(),
                chain_root: chain_root.to_bytes(),
            }),
        ),
        CommittedObject::StatementRetracted { id } => (
            EventType::StatementTombstoned,
            GraphEventPayload::StatementTombstoned(StatementTombstonedEvent {
                statement_id: id.to_bytes(),
                reason: REDERIVED.to_owned(),
            }),
        ),
        CommittedObject::RelationCreated {
            id,
            relation_type,
            from,
            to,
        } => (
            EventType::RelationCreated,
            GraphEventPayload::RelationCreated(RelationCreatedEvent {
                relation_id: id.to_bytes(),
                relation_type: relation_type.clone(),
                from: from.to_bytes(),
                to: to.to_bytes(),
            }),
        ),
        CommittedObject::RelationSuperseded { old, new } => (
            EventType::RelationSuperseded,
            GraphEventPayload::RelationSuperseded(RelationSupersededEvent {
                old_relation_id: old.to_bytes(),
                new_relation_id: new.to_bytes(),
            }),
        ),
    }
}

/// The event code of a statement kind, its storage byte plus one: 1 fact,
/// 2 preference, 3 event.
fn statement_kind_code(kind: StatementKind) -> u8 {
    kind.as_u8().saturating_add(1)
}
