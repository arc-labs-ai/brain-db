//! The subscribe event an applied space edit publishes on its space's
//! subscriptions: the event the namespace path publishes for the same
//! correction, carrying the edit's space.
//!
//! - A merge publishes `EntityMerged` and an unmerge `EntityUnmerged`, whose
//!   audit id is nil.
//! - An entity update, rename or tombstone publishes `EntityUpdated`,
//!   `EntityRenamed` or `EntityTombstoned`; the names an update or rename
//!   reports are the names a read renders before and after the edit.
//! - A relation supersede or tombstone publishes `RelationSuperseded` or
//!   `RelationTombstoned`.
//! - A claim supersede publishes `StatementSuperseded`. A claim tombstone,
//!   retract or void publishes `StatementTombstoned`, the reason of a retract
//!   prefixed `retract: ` and of a void `void: `.
//! - A conflict resolution, a re-tier and an edit that changed nothing
//!   publish nothing.
//!
//! The event carries no WAL position (LSN 0): the edit's record seals the
//! spellings and reasons the event names, so no change-feed record repeats
//! them in the clear, and a subscriber resuming from an LSN does not see it
//! again.

use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_metadata::space_edit::SpaceEditAnswer;
use brain_ops::{EventBus, EventEnvelope};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::{EventType, ResponseBody};
use brain_protocol::{
    EntityMergedEvent, EntityRenamedEvent, EntityTombstonedEvent, EntityUnmergedEvent,
    EntityUpdatedEvent, GraphEventPayload, RelationSupersededEvent, RelationTombstonedEvent,
    StatementSupersededEvent, StatementTombstonedEvent,
};

/// Where an edit's event goes, and what of its request the event names that
/// its answer does not.
pub struct EditEvents {
    bus: Arc<EventBus>,
    space: SpaceId,
    request: RequestDetail,
}

/// The request content an event names beyond the edit's answer.
#[derive(Clone, Debug, PartialEq)]
enum RequestDetail {
    /// A tombstone's, retract's or void's reason as the event reports it.
    Reason(String),
    /// A merge's confidence.
    Merge {
        confidence: f32,
    },
    /// A rename's rendered name before the edit; `None` is an unnamed render.
    Rename {
        before: Option<String>,
    },
    None,
}

impl EditEvents {
    /// The event detail `body` names, published on `bus` for `space`.
    #[must_use]
    pub fn new(bus: Arc<EventBus>, space: SpaceId, body: &RequestBody) -> Self {
        let request = match body {
            RequestBody::EntityTombstone(request) => RequestDetail::Reason(request.reason.clone()),
            RequestBody::RelationTombstone(request) => {
                RequestDetail::Reason(request.reason_message.clone())
            }
            RequestBody::StatementTombstone(request) => {
                RequestDetail::Reason(request.reason_message.clone())
            }
            RequestBody::StatementRetract(request) => {
                RequestDetail::Reason(format!("retract: {}", request.reason_message))
            }
            RequestBody::StatementVoid(request) => {
                RequestDetail::Reason(format!("void: {}", request.reason_message))
            }
            RequestBody::EntityMerge(request) => RequestDetail::Merge {
                confidence: request.confidence,
            },
            RequestBody::EntityRename(_) => RequestDetail::Rename { before: None },
            _ => RequestDetail::None,
        };
        Self {
            bus,
            space,
            request,
        }
    }

    /// Records the entity's rendered name before a rename; any other edit
    /// ignores it.
    pub fn name_before(&mut self, name: Option<String>) {
        if let RequestDetail::Rename { before } = &mut self.request {
            *before = name;
        }
    }

    /// Publishes the event of `answer`, the edit's applied answer, whose wire
    /// answer is `response`, stamped `at_unix_nanos`.
    pub fn publish(&self, answer: &SpaceEditAnswer, response: &ResponseBody, at_unix_nanos: u64) {
        let Some((event_type, payload)) = self.event(answer, response) else {
            return;
        };
        self.bus.publish_prestamped(EventEnvelope {
            lsn: 0,
            event_type,
            memory_id: MemoryId::NULL,
            session_id: SessionId::default(),
            kind: MemoryKind::Episodic,
            salience: 0.0,
            timestamp_unix_nanos: at_unix_nanos,
            text: None,
            graph_payload: Some(payload),
            edge_payload: None,
            stage_kind: None,
            stage_outcome: None,
            stage_payload: None,
            space_id: self.space,
            vector: None,
        });
    }

    fn event(
        &self,
        answer: &SpaceEditAnswer,
        response: &ResponseBody,
    ) -> Option<(EventType, GraphEventPayload)> {
        use SpaceEditAnswer as A;
        let reason = || match &self.request {
            RequestDetail::Reason(reason) => reason.clone(),
            _ => String::new(),
        };
        Some(match (*answer, response) {
            (
                A::Superseded {
                    old,
                    new,
                    chain_root,
                    ..
                },
                _,
            ) => (
                EventType::StatementSuperseded,
                GraphEventPayload::StatementSuperseded(StatementSupersededEvent {
                    old_statement_id: old.to_bytes(),
                    new_statement_id: new.to_bytes(),
                    chain_root: chain_root.to_bytes(),
                }),
            ),
            (A::Tombstoned { id, .. } | A::Retracted { id } | A::Voided { id, .. }, _) => (
                EventType::StatementTombstoned,
                GraphEventPayload::StatementTombstoned(StatementTombstonedEvent {
                    statement_id: id.to_bytes(),
                    reason: reason(),
                }),
            ),
            (A::EntityUpdated { id, .. }, ResponseBody::EntityUpdate(update)) => (
                EventType::EntityUpdated,
                GraphEventPayload::EntityUpdated(EntityUpdatedEvent {
                    entity_id: id.to_bytes(),
                    entity_type_id: update.entity.entity_type_id,
                    canonical_name: update.entity.canonical_name.clone(),
                    embedding_version_changed: update.entity.embedding_version > 0,
                }),
            ),
            (A::EntityRenamed { id }, ResponseBody::EntityRename(rename)) => (
                EventType::EntityRenamed,
                GraphEventPayload::EntityRenamed(EntityRenamedEvent {
                    entity_id: id.to_bytes(),
                    old_canonical_name: match &self.request {
                        RequestDetail::Rename { before } => before.clone(),
                        _ => None,
                    },
                    new_canonical_name: rename.entity.canonical_name.clone(),
                    old_moved_to_alias: true,
                }),
            ),
            (
                A::EntityMerged {
                    survivor,
                    merged,
                    merge_id,
                    statements_rerouted,
                    relations_rerouted,
                    ..
                },
                _,
            ) => (
                EventType::EntityMerged,
                GraphEventPayload::EntityMerged(EntityMergedEvent {
                    survivor: survivor.to_bytes(),
                    merged: merged.to_bytes(),
                    audit_id: merge_id.to_bytes(),
                    confidence: match self.request {
                        RequestDetail::Merge { confidence } => confidence,
                        _ => 0.0,
                    },
                    statements_rerouted,
                    relations_rerouted,
                }),
            ),
            (A::EntityUnmerged { restored, survivor }, _) => (
                EventType::EntityUnmerged,
                GraphEventPayload::EntityUnmerged(EntityUnmergedEvent {
                    restored_entity_id: restored.to_bytes(),
                    from_survivor: survivor.to_bytes(),
                    audit_id: [0; 16],
                }),
            ),
            (A::EntityTombstoned { id, .. }, _) => (
                EventType::EntityTombstoned,
                GraphEventPayload::EntityTombstoned(EntityTombstonedEvent {
                    entity_id: id.to_bytes(),
                    reason: reason(),
                }),
            ),
            (A::RelationSuperseded { old, new, .. }, _) => (
                EventType::RelationSuperseded,
                GraphEventPayload::RelationSuperseded(RelationSupersededEvent {
                    old_relation_id: old.to_bytes(),
                    new_relation_id: new.to_bytes(),
                }),
            ),
            (A::RelationTombstoned { id }, _) => (
                EventType::RelationTombstoned,
                GraphEventPayload::RelationTombstoned(RelationTombstonedEvent {
                    relation_id: id.to_bytes(),
                    reason: reason(),
                }),
            ),
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests;
