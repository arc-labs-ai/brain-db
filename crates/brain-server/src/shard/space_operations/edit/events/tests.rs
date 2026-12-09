use brain_core::{EntityId, MergeId, RelationId, StatementId, TombstoneReason};
use brain_protocol::{
    EntityMergeRequest, EntityRenameRequest, EntityRenameResponse, EntityTombstoneRequest,
    EntityView, StatementRetractRequest, StatementVoidRequest,
};

use super::*;

const SPACE: [u8; 16] = [0x5A; 16];
const AT: u64 = 1_700_000_000_000_000_000;

fn events(body: &RequestBody) -> (EditEvents, tokio::sync::broadcast::Receiver<EventEnvelope>) {
    let bus = Arc::new(EventBus::default());
    let receiver = bus.receiver();
    (EditEvents::new(bus, SpaceId::from(SPACE), body), receiver)
}

fn ping() -> RequestBody {
    RequestBody::Ping(brain_protocol::PingRequest {
        client_timestamp_unix_nanos: 0,
    })
}

fn view(name: Option<&str>) -> EntityView {
    EntityView {
        entity_id: [1; 16],
        entity_type_id: 3,
        canonical_name: name.map(str::to_owned),
        normalized_name: name.map(str::to_lowercase),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        mention_count: 1,
        created_at_unix_nanos: None,
        updated_at_unix_nanos: None,
        merged_into: [0; 16],
        embedding_version: 0,
        flags: 0,
    }
}

fn tombstone_response() -> ResponseBody {
    ResponseBody::EntityTombstone(brain_protocol::EntityTombstoneResponse {
        tombstoned_at_unix_nanos: AT,
    })
}

/// The one event published, which carries the edit's space, no WAL
/// position and the edit's instant.
fn published(
    receiver: &mut tokio::sync::broadcast::Receiver<EventEnvelope>,
) -> (EventType, GraphEventPayload) {
    let envelope = receiver.try_recv().expect("one event published");
    assert!(receiver.try_recv().is_err(), "exactly one event");
    assert_eq!(envelope.space_id, SpaceId::from(SPACE));
    assert_eq!(envelope.lsn, 0);
    assert_eq!(envelope.timestamp_unix_nanos, AT);
    (
        envelope.event_type,
        envelope.graph_payload.expect("graph payload"),
    )
}

#[test]
fn a_merge_publishes_its_confidence_and_audit_id() {
    let body = RequestBody::EntityMerge(EntityMergeRequest {
        survivor: [1; 16],
        merged: [2; 16],
        confidence: 0.93,
        reason: "same company".into(),
        request_id: [9; 16],
        act_as: None,
    });
    let (events, mut receiver) = events(&body);
    let answer = SpaceEditAnswer::EntityMerged {
        survivor: EntityId::from_bytes([1; 16]),
        merged: EntityId::from_bytes([2; 16]),
        merge_id: MergeId::from_bytes([7; 16]),
        statements_rerouted: 4,
        relations_rerouted: 5,
        proposals_removed: 0,
    };

    events.publish(&answer, &tombstone_response(), AT);

    assert_eq!(
        published(&mut receiver),
        (
            EventType::EntityMerged,
            GraphEventPayload::EntityMerged(EntityMergedEvent {
                survivor: [1; 16],
                merged: [2; 16],
                audit_id: [7; 16],
                confidence: 0.93,
                statements_rerouted: 4,
                relations_rerouted: 5,
            })
        )
    );
}

#[test]
fn an_entity_tombstone_publishes_its_reason() {
    let body = RequestBody::EntityTombstone(EntityTombstoneRequest {
        entity_id: [1; 16],
        reason: "duplicate".into(),
        request_id: [9; 16],
        act_as: None,
    });
    let (events, mut receiver) = events(&body);
    let answer = SpaceEditAnswer::EntityTombstoned {
        id: EntityId::from_bytes([1; 16]),
        proposals_removed: 2,
    };

    events.publish(&answer, &tombstone_response(), AT);

    assert_eq!(
        published(&mut receiver),
        (
            EventType::EntityTombstoned,
            GraphEventPayload::EntityTombstoned(EntityTombstonedEvent {
                entity_id: [1; 16],
                reason: "duplicate".into(),
            })
        )
    );
}

#[test]
fn a_retract_and_a_void_publish_a_prefixed_tombstone_reason() {
    let id = StatementId::from_bytes([4; 16]);
    let retract = RequestBody::StatementRetract(StatementRetractRequest {
        statement_id: id.to_bytes(),
        reason: TombstoneReason::Retract.as_u8(),
        reason_message: "wrong".into(),
        request_id: [9; 16],
        act_as: None,
    });
    let void = RequestBody::StatementVoid(StatementVoidRequest {
        statement_id: id.to_bytes(),
        reason_message: "never true".into(),
        request_id: [9; 16],
        act_as: None,
    });
    for (body, answer, reason) in [
        (retract, SpaceEditAnswer::Retracted { id }, "retract: wrong"),
        (
            void,
            SpaceEditAnswer::Voided {
                id,
                reverted_valid_to_count: 1,
            },
            "void: never true",
        ),
    ] {
        let (events, mut receiver) = events(&body);
        events.publish(&answer, &tombstone_response(), AT);
        assert_eq!(
            published(&mut receiver),
            (
                EventType::StatementTombstoned,
                GraphEventPayload::StatementTombstoned(StatementTombstonedEvent {
                    statement_id: id.to_bytes(),
                    reason: reason.into(),
                })
            )
        );
    }
}

#[test]
fn a_rename_publishes_the_rendered_names_before_and_after() {
    let body = RequestBody::EntityRename(EntityRenameRequest {
        entity_id: [1; 16],
        new_canonical_name: "Acme Inc".into(),
        move_to_alias: true,
        request_id: [9; 16],
        act_as: None,
    });
    let (mut events, mut receiver) = events(&body);
    events.name_before(Some("Acme Corporation".into()));
    let response = ResponseBody::EntityRename(EntityRenameResponse {
        entity: view(Some("Acme")),
    });

    events.publish(
        &SpaceEditAnswer::EntityRenamed {
            id: EntityId::from_bytes([1; 16]),
        },
        &response,
        AT,
    );

    assert_eq!(
        published(&mut receiver),
        (
            EventType::EntityRenamed,
            GraphEventPayload::EntityRenamed(EntityRenamedEvent {
                entity_id: [1; 16],
                old_canonical_name: Some("Acme Corporation".into()),
                new_canonical_name: Some("Acme".into()),
                old_moved_to_alias: true,
            })
        )
    );
}

#[test]
fn a_relation_supersede_publishes_both_relations() {
    let (events, mut receiver) = events(&ping());
    let answer = SpaceEditAnswer::RelationSuperseded {
        old: RelationId::from_bytes([1; 16]),
        new: RelationId::from_bytes([2; 16]),
        chain_root: RelationId::from_bytes([1; 16]),
        version: 2,
    };

    events.publish(&answer, &tombstone_response(), AT);

    assert_eq!(
        published(&mut receiver),
        (
            EventType::RelationSuperseded,
            GraphEventPayload::RelationSuperseded(RelationSupersededEvent {
                old_relation_id: [1; 16],
                new_relation_id: [2; 16],
            })
        )
    );
}

/// An edit that changed nothing, a conflict resolution and a re-tier
/// publish nothing, as on the namespace path.
#[test]
fn edits_without_a_namespace_event_publish_nothing() {
    let (events, mut receiver) = events(&ping());
    let statement = StatementId::from_bytes([4; 16]);
    for answer in [
        SpaceEditAnswer::EntityAlreadyTombstoned {
            id: EntityId::from_bytes([1; 16]),
        },
        SpaceEditAnswer::RelationAlreadyTombstoned {
            id: RelationId::from_bytes([1; 16]),
        },
        SpaceEditAnswer::AlreadyVoided { id: statement },
        SpaceEditAnswer::AlreadyWithdrawn {
            id: statement,
            reason: TombstoneReason::Retract,
        },
        SpaceEditAnswer::ConflictResolved {
            survivor: statement,
            superseded_count: 1,
        },
    ] {
        events.publish(&answer, &tombstone_response(), AT);
    }
    assert!(receiver.try_recv().is_err());
}
