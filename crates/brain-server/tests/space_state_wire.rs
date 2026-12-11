#![cfg(target_os = "linux")]

use std::time::Duration;

use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::ops::space_state::{Known, SpaceStateRequest, SpaceStateResponse};
use brain_protocol::{ErrorCodeWire, SpaceDeleteRequest};
use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space, POLL_INTERVAL};
use support_harness::start_with_real_keystore_drain_disabled;

const NAMESPACE: &str = "tenant_space_state";
const SPACE: Space = Space::new(NAMESPACE, "state");
const SUBJECT: &str = "state-subject";

fn state_request() -> RequestBody {
    RequestBody::SpaceState(SpaceStateRequest {
        act_as: SPACE.act_as(SUBJECT),
    })
}

async fn exact_state(client: &mut Client) -> SpaceStateResponse {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            match client.call(state_request()).await.1 {
                ResponseBody::SpaceState(state) => match (&state.counts, &state.stored_bytes) {
                    (Known::Exact { .. }, Known::Exact { .. }) => return state,
                    (Known::Unknown { .. }, Known::Unknown { .. }) => {}
                    _ => panic!("inconsistent SPACE_STATE availability: {state:?}"),
                },
                response => panic!("expected SPACE_STATE, got {response:?}"),
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("SPACE_STATE becomes exact")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn space_state_wire_drops_deleted_generation() {
    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    client.encode(SPACE, SUBJECT, "one stored memory").await;
    let before = exact_state(&mut client).await;
    assert!(matches!(before.counts, Known::Exact { value } if value.memories == 1));
    assert!(
        matches!(before.stored_bytes, Known::Exact { value } if value.vectors == brain_storage::frames::VECTOR_BYTES as u64)
    );

    let request = RequestBody::SpaceDelete(SpaceDeleteRequest {
        act_as: SPACE.act_as(SUBJECT),
    });
    let deleted = client.call(request).await.1;
    assert!(matches!(deleted, ResponseBody::SpaceDelete(value) if value.existed));
    let missing = client.call(state_request()).await.1;
    assert!(
        matches!(missing, ResponseBody::Error(error) if error.code == ErrorCodeWire::InvalidArgument as u16 && error.message.starts_with("space not found"))
    );

    client.create_space(SPACE, SUBJECT).await;
    let after = exact_state(&mut client).await;
    use brain_protocol::ops::space_state::{SpaceCounts, StoreClassBytes};
    assert_eq!(
        after.counts,
        Known::Exact {
            value: SpaceCounts {
                memories: 0,
                entities: 0,
                relations: 0,
                sessions: 0
            }
        }
    );
    assert_eq!(
        after.stored_bytes,
        Known::Exact {
            value: StoreClassBytes {
                records: 0,
                vectors: 0,
                lexical: 0,
                graph: 0
            }
        }
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn space_state_wire_matches_mixed_write_recount() {
    use brain_protocol::{
        EdgeKindWire, EvidenceRefWire, LinkRequest, RelationCreateRequest, SessionCreateRequest,
        SessionDeleteRequest, StatementCreateRequest, StatementKindWire, StatementObjectWire,
        StatementSupersedeRequest, StatementTombstoneRequest, StatementValueWire,
    };
    use support_derived::{active_records, edges_from, memory_bytes, open_copy, PERSON};

    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    exact_state(&mut client).await;
    let scratch = tempfile::tempdir().unwrap();
    let (_, records) = active_records(data.path(), SPACE, Some(scratch.path()));
    let source = client
        .encode(SPACE, SUBJECT, "a retained memory")
        .await
        .memory_id;
    let target = client
        .encode(SPACE, SUBJECT, "a forgotten memory")
        .await
        .memory_id;
    let act_as = || SPACE.act_as(SUBJECT);
    assert!(matches!(
        client
            .call(RequestBody::Link(LinkRequest {
                source,
                target,
                kind: EdgeKindWire::Supports,
                weight: 0.5,
                txn_id: None,
                act_as: act_as(),
            }))
            .await
            .1,
        ResponseBody::Link(_)
    ));
    let alice = client.create_entity(SPACE, SUBJECT, PERSON, "Alice").await;
    let bob = client.create_entity(SPACE, SUBJECT, PERSON, "Bob").await;
    let evidence = || EvidenceRefWire::Inline(vec![memory_bytes(source)]);
    let response = client
        .call(RequestBody::RelationCreate(RelationCreateRequest {
            relation_type: "brain:related_to".into(),
            from_entity: alice,
            to_entity: bob,
            properties_blob: Vec::new(),
            evidence: evidence(),
            extractor_id: 0,
            confidence: 0.9,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            session_id: 0,
            act_as: act_as(),
        }))
        .await
        .1;
    assert!(
        matches!(response, ResponseBody::RelationCreate(_)),
        "{response:?}"
    );
    let claim = |value: &str| StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject: alice,
        predicate: "facts:likes".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.into())),
        confidence: 0.8,
        evidence: evidence(),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: act_as(),
    };
    let response = client
        .call(RequestBody::StatementCreate(claim("tea")))
        .await
        .1;
    let ResponseBody::StatementCreate(created) = response else {
        panic!("{response:?}")
    };
    let Known::Exact {
        value: before_session,
    } = exact_state(&mut client).await.counts
    else {
        panic!("expected exact counts");
    };
    assert!(matches!(
        client.call(RequestBody::SessionCreate(SessionCreateRequest {
            session_id: 42, title: None, act_as: act_as(),
        })).await.1,
        ResponseBody::SessionCreate(session) if session.created
    ));
    let populated = exact_state(&mut client).await;
    assert!(matches!(populated.counts, Known::Exact { value }
        if value.memories == 2 && value.entities == 2 && value.relations == 1
            && value.sessions == before_session.sessions + 1));
    assert_recount(&records, &populated, 1);
    let snapshot = open_copy(&records, scratch.path()).expect("open linked generation");
    assert_eq!(
        edges_from(&snapshot, source, brain_core::EdgeKind::Supports),
        [target]
    );
    drop(snapshot);

    let response = client
        .call(RequestBody::StatementSupersede(StatementSupersedeRequest {
            old_statement_id: created.statement_id,
            new_statement: claim("green tea"),
            act_as: act_as(),
        }))
        .await
        .1;
    let ResponseBody::StatementSupersede(edited) = response else {
        panic!("{response:?}")
    };
    assert_recount(&records, &exact_state(&mut client).await, 1);

    let response = client
        .call(RequestBody::StatementTombstone(StatementTombstoneRequest {
            statement_id: edited.new_statement_id,
            reason: brain_core::TombstoneReason::UserRequest as u8,
            reason_message: "withdrawn".into(),
            act_as: act_as(),
        }))
        .await
        .1;
    assert!(
        matches!(response, ResponseBody::StatementTombstone(_)),
        "{response:?}"
    );
    client.forget(SPACE, SUBJECT, target).await;
    assert!(matches!(
        client.call(RequestBody::SessionDelete(SessionDeleteRequest {
            session_id: 42, hard: false, act_as: act_as(),
        })).await.1,
        ResponseBody::SessionDelete(session) if session.existed
    ));
    let final_state = exact_state(&mut client).await;
    assert!(matches!(final_state.counts, Known::Exact { value }
        if value.memories == 1 && value.sessions == before_session.sessions));
    server.stop().await;
    assert_recount(&records, &final_state, 0);
}

fn assert_recount(path: &std::path::Path, state: &SpaceStateResponse, live_statements: u64) {
    use brain_metadata::tables::{
        entity::ENTITIES_TABLE, memory::MEMORIES_TABLE, relation::RELATION_METADATA_TABLE,
        session::SESSIONS_TABLE, statement::STATEMENTS_TABLE,
        vector_pointer::MEMORY_VECTOR_POINTERS_TABLE,
    };
    use brain_protocol::ops::space_state::{SpaceCounts, StoreClassBytes};
    use redb::{ReadableTable, Value};

    let scratch = tempfile::tempdir().unwrap();
    let db = support_derived::open_copy(path, scratch.path()).expect("open generation snapshot");
    let read = db.read_txn().unwrap();
    let mut counts = SpaceCounts {
        memories: 0,
        entities: 0,
        relations: 0,
        sessions: 0,
    };
    let mut bytes = StoreClassBytes {
        records: 0,
        vectors: 0,
        lexical: 0,
        graph: 0,
    };
    for entry in read.open_table(MEMORIES_TABLE).unwrap().iter().unwrap() {
        let (_, cell) = entry.unwrap();
        let row = cell.value();
        if row.is_active() {
            counts.memories += 1;
            bytes.records += encoded_size(&row);
            bytes.lexical += u64::from(row.text_size);
        }
    }
    for entry in read.open_table(ENTITIES_TABLE).unwrap().iter().unwrap() {
        let (_, cell) = entry.unwrap();
        let row = cell.value();
        if !row.is_tombstoned() && !row.is_orphaned() && row.merged_into().is_none() {
            counts.entities += 1;
            bytes.graph += encoded_size(&row);
        }
    }
    for entry in read
        .open_table(RELATION_METADATA_TABLE)
        .unwrap()
        .iter()
        .unwrap()
    {
        let (_, cell) = entry.unwrap();
        let row = cell.value();
        if row.is_current() && !row.is_tombstoned() {
            counts.relations += 1;
            bytes.graph += encoded_size(&row);
        }
    }
    let mut statements = 0;
    for entry in read.open_table(STATEMENTS_TABLE).unwrap().iter().unwrap() {
        let (_, cell) = entry.unwrap();
        let row = cell.value();
        if row.is_current() && row.is_readable() {
            statements += 1;
            bytes.graph += encoded_size(&row);
        }
    }
    assert_eq!(statements, live_statements);
    for entry in read.open_table(SESSIONS_TABLE).unwrap().iter().unwrap() {
        let (_key, _row) = entry.expect("read session");
        counts.sessions += 1;
    }
    bytes.vectors = read
        .open_table(MEMORY_VECTOR_POINTERS_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| entry.expect("read vector pointer"))
        .fold(0, |total, _row| {
            total + brain_storage::frames::VECTOR_BYTES as u64
        });
    assert_eq!(state.counts, Known::Exact { value: counts });
    assert_eq!(state.stored_bytes, Known::Exact { value: bytes });

    fn encoded_size<T: for<'a> Value<SelfType<'a> = T>>(row: &T) -> u64 {
        T::as_bytes(row).as_ref().len() as u64
    }
}
