#![cfg(target_os = "linux")]

use std::time::Duration;

use brain_core::{MemoryId, StatementId, StatementKind};
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::ops::space_state::{
    Count, Known, MemoryKindCounts, SpaceStateRequest, SpaceStateResponse,
};
use brain_protocol::{ErrorCodeWire, ExtractionMode, SpaceCreateRequest, SpaceDeleteRequest};
use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space, POLL_INTERVAL};
use support_harness::{start_with_real_keystore_drain_disabled, Server};

const NAMESPACE: &str = "tenant_space_state";
const SPACE: Space = Space::new(NAMESPACE, "state");
const SUBJECT: &str = "state-subject";

fn exact(value: u64) -> Count {
    Count::Exact { value }
}

fn state_request() -> RequestBody {
    RequestBody::SpaceState(SpaceStateRequest {
        act_as: SPACE.act_as(SUBJECT),
    })
}

async fn exact_state(client: &mut Client) -> SpaceStateResponse {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            match client.call(state_request()).await.1 {
                ResponseBody::SpaceState(state) => {
                    match (&state.counts, &state.by_kind, &state.stored_bytes) {
                        (Known::Exact { .. }, Known::Exact { .. }, Known::Exact { .. }) => {
                            return state
                        }
                        (
                            Known::Unknown { reason },
                            Known::Unknown { reason: kind },
                            Known::Unknown { reason: bytes },
                        ) if reason == kind && reason == bytes => {}
                        _ => panic!("inconsistent SPACE_STATE availability: {state:?}"),
                    }
                }
                response => panic!("expected SPACE_STATE, got {response:?}"),
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    })
    .await
    .expect("SPACE_STATE becomes exact")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn state_reports_extraction_mode() {
    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    for (space, mode) in [
        (SPACE, ExtractionMode::default()),
        (Space::new(NAMESPACE, "disabled"), ExtractionMode::Disabled),
    ] {
        let act_as = space.act_as(SUBJECT);
        let (_, created) = client
            .call(RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: act_as.clone(),
                extraction: mode,
            }))
            .await;
        assert!(matches!(created, ResponseBody::SpaceCreate(value) if value.created));
        for index in 0..5 {
            client
                .encode(space, SUBJECT, &format!("Space health fixture {index}"))
                .await;
        }
        let (_, response) = client
            .call(RequestBody::SpaceState(SpaceStateRequest { act_as }))
            .await;
        let ResponseBody::SpaceState(state) = response else {
            panic!("expected SPACE_STATE, got {response:?}");
        };
        let expected = if space.id() == SPACE.id() {
            ExtractionMode::Enabled
        } else {
            ExtractionMode::Disabled
        };
        assert_eq!(state.extraction, expected);
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn space_state_wire_drops_deleted_generation() {
    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    client.encode(SPACE, SUBJECT, "one stored memory").await;
    // The memory's vector is stored once its embedding lands after the ack.
    client.wait_embedded(SPACE, SUBJECT).await;
    let before = exact_state(&mut client).await;
    assert!(matches!(before.counts, Known::Exact { value } if value.memories == exact(1)));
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
        matches!(missing, ResponseBody::Error(error) if error.code == ErrorCodeWire::InvalidArgument && error.message.starts_with("space not found"))
    );

    client.create_space(SPACE, SUBJECT).await;
    let after = exact_state(&mut client).await;
    use brain_protocol::ops::space_state::{SpaceCounts, StoreClassBytes};
    assert_eq!(
        after.counts,
        Known::Exact {
            value: SpaceCounts {
                memories: exact(0),
                entities: exact(0),
                relations: exact(0),
                sessions: exact(0),
                statements: exact(0),
                forgotten: exact(0),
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
    use brain_metadata::api_keys::bits;
    use brain_protocol::{
        EdgeKindWire, EvidenceRefWire, LinkRequest, RelationCreateRequest, SchemaScope,
        SchemaUploadRequest, SessionCreateRequest, SessionDeleteRequest, StatementCreateRequest,
        StatementKindWire, StatementObjectWire, StatementSupersedeRequest,
        StatementTombstoneRequest, StatementValueWire,
    };
    use support_derived::{
        active_records, declare_fixture_vocabulary, edges_from, memory_bytes, open_copy,
    };

    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let token = server.mint_with_may_act(
        "state-schema-fixture",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![NAMESPACE.into()],
    );
    let mut client = Client::connect_with_token(&server, &token).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut schema_actor = SPACE.act_as(SUBJECT).unwrap();
    schema_actor.grant |= bits::SCHEMA_UPLOAD;
    let (_, uploaded) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: format!(
                "namespace {NAMESPACE}\ndefine predicate affect {{ kind: Fact object: Value<text> }}"
            ),
            dry_run: false,
            act_as: Some(schema_actor),
            scope: SchemaScope::Space,
        }))
        .await;
    let ResponseBody::SchemaUpload(uploaded) = uploaded else {
        panic!("{uploaded:?}");
    };
    assert!(uploaded.validation_errors.is_empty(), "{uploaded:?}");
    let types = declare_fixture_vocabulary(&server, SPACE, SUBJECT).await;
    exact_state(&mut client).await;
    let scratch = tempfile::tempdir().unwrap();
    let (_, records) = active_records(data.path(), SPACE, Some(scratch.path()));
    let source = client
        .encode(SPACE, SUBJECT, "a retained memory")
        .await
        .memory_id;
    let retained_memory = MemoryId::from_raw(source);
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
    let alice = client
        .create_entity(SPACE, SUBJECT, types.person, "Alice")
        .await;
    let bob = client
        .create_entity(SPACE, SUBJECT, types.person, "Bob")
        .await;
    let evidence = || EvidenceRefWire::Inline(vec![memory_bytes(source)]);
    let response = client
        .call(RequestBody::RelationCreate(RelationCreateRequest {
            relation_type: "brain:related_to".into(),
            definition: None,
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
    let ResponseBody::RelationCreate(relation) = response else {
        panic!("{response:?}");
    };
    let claim = |value: &str| StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject: alice,
        predicate: format!("{NAMESPACE}:affect"),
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
        .call(RequestBody::StatementCreate(claim("a calmer mood")))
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
    let Count::Exact { value: sessions } = before_session.sessions else {
        panic!("expected an exact session count");
    };
    assert_eq!(sessions, 0, "sessionless writes are no session");
    let no_session = client
        .call(RequestBody::SessionGet(brain_protocol::SessionGetRequest {
            session_id: 0,
            act_as: act_as(),
        }))
        .await
        .1;
    assert!(
        matches!(&no_session, ResponseBody::Error(error) if error.code == ErrorCodeWire::MemoryNotFound),
        "{no_session:?}"
    );
    assert!(matches!(populated.counts, Known::Exact { value }
        if value.memories == exact(2) && value.entities == exact(2) && value.relations == exact(1)
            && value.sessions == exact(sessions + 1)));
    assert_recount(
        Some(&server),
        &records,
        &populated,
        retained_memory,
        relation.relation_id,
        1,
    )
    .await;
    server.checkpoint().await;
    let snapshot = open_copy(&records, scratch.path()).expect("open linked generation");
    assert_eq!(
        edges_from(&snapshot, source, brain_core::EdgeKind::Supports),
        [target]
    );
    drop(snapshot);

    let response = client
        .call(RequestBody::StatementSupersede(StatementSupersedeRequest {
            old_statement_id: created.statement_id,
            new_statement: claim("a steadier mood"),
            act_as: act_as(),
        }))
        .await
        .1;
    let ResponseBody::StatementSupersede(edited) = response else {
        panic!("{response:?}")
    };
    assert_recount(
        Some(&server),
        &records,
        &exact_state(&mut client).await,
        retained_memory,
        relation.relation_id,
        1,
    )
    .await;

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
        if value.memories == exact(1) && value.sessions == before_session.sessions));
    server.stop().await;
    assert_recount(
        None,
        &records,
        &final_state,
        retained_memory,
        relation.relation_id,
        0,
    )
    .await;
}

async fn assert_recount(
    server: Option<&Server>,
    path: &std::path::Path,
    state: &SpaceStateResponse,
    retained_memory: MemoryId,
    relation_id: [u8; 16],
    live_claims: u64,
) {
    use brain_metadata::tables::{
        entity::ENTITIES_TABLE, memory::MEMORIES_TABLE, relation::RELATION_METADATA_TABLE,
        session::SESSIONS_TABLE, statement::OpenStatementRows,
        vector_pointer::MEMORY_VECTOR_POINTERS_TABLE,
    };
    use brain_protocol::ops::space_state::{SpaceCounts, StoreClassBytes};
    use redb::{ReadableTable, Value};

    let scratch = tempfile::tempdir().unwrap();
    if let Some(server) = server {
        server.checkpoint().await;
    }
    let db = support_derived::open_copy(path, scratch.path()).expect("open generation snapshot");
    let read = db.read_txn().unwrap();
    let (mut memories, mut entities, mut relations, mut sessions, mut forgotten) = (0, 0, 0, 0, 0);
    let mut kinds = [0; 3];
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
            memories += 1;
            kinds[usize::from(row.kind)] += 1;
            bytes.records += encoded_size(&row);
            bytes.lexical += u64::from(row.text_size);
        } else if row.is_tombstoned() && !row.is_hard_forgotten() {
            forgotten += 1;
        }
    }
    for entry in read.open_table(ENTITIES_TABLE).unwrap().iter().unwrap() {
        let (_, cell) = entry.unwrap();
        let row = cell.value();
        if !row.is_tombstoned() && !row.is_orphaned() && row.merged_into().is_none() {
            entities += 1;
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
            relations += 1;
            bytes.graph += encoded_size(&row);
        }
    }
    let mut claims = 0;
    for entry in read.open_statement_rows().unwrap().iter().unwrap() {
        let (_, cell) = entry.unwrap();
        let row = cell.value();
        if row.is_current() && row.is_readable() {
            assert_eq!(row.kind(), Some(StatementKind::Fact));
            claims += 1;
            bytes.graph += encoded_size(&row);
        }
    }
    assert_eq!(claims, live_claims);
    let scope = brain_metadata::RowScope::from_bytes(retained_memory.namespace().raw(), SPACE.id());
    let mut document_id = blake3::Hasher::new_derive_key("brain:relation-search-document");
    document_id.update(&relation_id);
    document_id.update(&retained_memory.to_be_bytes());
    let mut id = [0; 16];
    document_id.finalize_xof().fill(&mut id);
    assert_eq!(
        brain_metadata::read_space_search_documents(&read, scope, retained_memory).unwrap(),
        [StatementId::from_bytes(id)]
    );
    // Relation search documents are not statement rows; the count is the live claims.
    let statements = claims;
    for entry in read.open_table(SESSIONS_TABLE).unwrap().iter().unwrap() {
        let (_key, _row) = entry.expect("read session");
        sessions += 1;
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
    let counts = SpaceCounts {
        memories: exact(memories),
        entities: exact(entities),
        relations: exact(relations),
        sessions: exact(sessions),
        statements: exact(statements),
        forgotten: exact(forgotten),
    };
    assert_eq!(state.counts, Known::Exact { value: counts });
    assert_eq!(
        state.by_kind,
        Known::Exact {
            value: MemoryKindCounts {
                episodic: exact(kinds[0]),
                semantic: exact(kinds[1]),
                consolidated: exact(kinds[2]),
            },
        }
    );
    assert_eq!(state.stored_bytes, Known::Exact { value: bytes });

    fn encoded_size<T: for<'a> Value<SelfType<'a> = T>>(row: &T) -> u64 {
        T::as_bytes(row).as_ref().len() as u64
    }
}

mod settlement {
    use super::*;
    use brain_metadata::{
        api_keys::bits, apply_transition, read_status, FailureCause, MetadataDb, Obligation,
        ProgressChange, Stage, Transition, WriteKey,
    };
    use brain_protocol::ops::space_state::{
        SchemaRederivationStatus, SpaceStatusRequest, SpaceStatusResponse,
    };
    use brain_protocol::shared::enums::{LifecycleFailureCause, LifecycleStage};
    use brain_protocol::ActAs;
    use std::path::{Path, PathBuf};
    use support_harness::{install_multi_namespace_bounds, Server};

    const OTHER: Space = Space::new(NAMESPACE, "other");
    const REMOTE: Space = Space::new("tenant_other_state", "state");

    async fn start(path: &Path) -> Server {
        install_multi_namespace_bounds();
        start_with_real_keystore_drain_disabled(path).await
    }

    async fn create_generations(path: &Path, spaces: &[Space]) -> Vec<PathBuf> {
        let server = start(path).await;
        let mut client = Client::connect(&server, &[NAMESPACE, REMOTE.namespace]).await;
        for &space in spaces {
            client.create_space(space, SUBJECT).await;
            status(&mut client, space.act_as(SUBJECT)).await;
        }
        drop(client);
        server.stop().await;
        spaces
            .iter()
            .map(|&space| support_derived::active_records(path, space, None).1)
            .collect()
    }

    fn request(act_as: Option<ActAs>) -> RequestBody {
        RequestBody::SpaceStatus(SpaceStatusRequest { act_as })
    }

    async fn status(client: &mut Client, act_as: Option<ActAs>) -> SpaceStatusResponse {
        let (opcode, body) = client.call(request(act_as)).await;
        assert_eq!(opcode, 0x00e0, "{body:?}");
        let ResponseBody::SpaceStatus(status) = body else {
            panic!("expected SPACE_STATUS, got {body:?}");
        };
        status
    }

    fn obligation(stage: Stage, id: u64) -> Obligation {
        Obligation::new(stage, u128::from(id).to_be_bytes(), id)
    }

    fn transition(txn: &redb::WriteTransaction, operation: u64, root: u64, change: ProgressChange) {
        apply_transition(
            txn,
            Transition::new(
                brain_metadata::OperationKey::wal_member(WriteKey::new(operation, 0)),
                WriteKey::new(root, 0),
                change,
            ),
        )
        .expect("apply settlement fixture transition");
    }

    /// Record the pending change of [`obligation`]`(Stage::LexicalPublication, id)`
    /// in the transaction that opens it, as a derivation commit does.
    fn track_publication(txn: &redb::WriteTransaction, id: u64) {
        brain_metadata::track_lexical_publication(
            txn,
            WriteKey::new(id, 0),
            brain_core::MemoryId::from(u128::from(id)),
            brain_metadata::OperationKey::new(id, brain_metadata::OperationKind::GraphProgress, 0),
        )
        .expect("track the fixture's pending lexical change");
    }

    fn accept(txn: &redb::WriteTransaction, root: u64, obligations: Vec<Obligation>) {
        transition(txn, root, root, ProgressChange::Accept { obligations });
    }

    fn transaction(path: &Path, apply: impl FnOnce(&redb::WriteTransaction)) {
        let db = MetadataDb::open(path).expect("open stopped space records");
        let txn = db.write_txn().expect("write space records");
        apply(&txn);
        txn.commit().expect("commit settlement fixture");
    }

    fn assert_pending(
        value: &SpaceStatusResponse,
        extraction: u64,
        lexical: u64,
        queued: u64,
        running: u64,
    ) {
        assert_eq!(
            (
                value.extraction_pending,
                value.lexical_publication_pending,
                value.statement_vectors_queued,
                value.statement_vectors_in_flight,
            ),
            (extraction, lexical, queued, running),
            "{value:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn space_status_never_settles_during_stage_handoff() {
        let data = tempfile::tempdir().unwrap();
        let records = create_generations(data.path(), &[SPACE]).await.remove(0);
        let extraction = obligation(Stage::Extraction, 1);
        let lexical = obligation(Stage::LexicalPublication, 2);
        let vector = obligation(Stage::StatementVectors, 3);
        transaction(&records, |txn| {
            accept(txn, 1, vec![extraction]);
            transition(txn, 2, 1, ProgressChange::Start(extraction));
        });

        let db = MetadataDb::open(&records).unwrap();
        for (operation, predecessor, successor) in [
            (3, extraction, Some(lexical)),
            (5, lexical, Some(vector)),
            (7, vector, None),
        ] {
            let before = db.read_txn().unwrap();
            let write = db.write_txn().unwrap();
            transition(
                &write,
                operation,
                1,
                ProgressChange::Complete {
                    obligation: predecessor,
                    count: 1,
                    extracted: None,
                    successors: successor.into_iter().collect(),
                },
            );
            assert!(!read_status(&db.read_txn().unwrap()).unwrap().settled());
            write.commit().unwrap();
            assert!(!read_status(&before).unwrap().settled());

            let after = read_status(&db.read_txn().unwrap()).unwrap();
            if let Some(next) = successor {
                assert_eq!(after.counts(next.stage().reported()).queued(), 1);
                assert!(!after.settled());
                assert_eq!(after.settled_through_lsn(), 0);
                let write = db.write_txn().unwrap();
                transition(&write, operation + 1, 1, ProgressChange::Start(next));
                write.commit().unwrap();
                let running = read_status(&db.read_txn().unwrap()).unwrap();
                assert!(!running.settled());
                assert_eq!(running.counts(next.stage().reported()).running(), 1);
            } else {
                assert!(after.settled());
                assert_eq!(after.settled_through_lsn(), 1);
            }
        }
        drop(db);

        let server = start(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        let final_status = status(&mut client, SPACE.act_as(SUBJECT)).await;
        assert!(final_status.settled);
        assert_eq!(final_status.accepted_write_lsn, 1);
        assert_eq!(final_status.settled_through_lsn, 1);
        assert_pending(&final_status, 0, 0, 0, 0);
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn space_status_counts_survive_restart() {
        let data = tempfile::tempdir().unwrap();
        let records = create_generations(data.path(), &[SPACE]).await.remove(0);
        let extraction = obligation(Stage::Extraction, 1);
        let lexical = obligation(Stage::LexicalPublication, 2);
        let vector = obligation(Stage::StatementVectors, 3);
        let failed = obligation(Stage::Extraction, 4);
        transaction(&records, |txn| {
            accept(txn, 1, vec![failed]);
            accept(txn, 2, vec![extraction, lexical, vector]);
            track_publication(txn, 2);
            transition(txn, 3, 2, ProgressChange::Start(vector));
            transition(txn, 4, 1, ProgressChange::Start(failed));
            transition(
                txn,
                5,
                1,
                ProgressChange::Fail {
                    obligation: failed,
                    cause: FailureCause::RetryExhausted,
                },
            );
        });

        let mut previous = None;
        for _ in 0..2 {
            let server = start(data.path()).await;
            let mut client = Client::connect(&server, &[NAMESPACE]).await;
            let value = status(&mut client, SPACE.act_as(SUBJECT)).await;
            assert_pending(&value, 1, 1, 0, 1);
            assert_eq!(value.accepted_write_lsn, 2);
            // Write 1 failed terminally and is settled; write 2 is pending.
            assert_eq!(value.settled_through_lsn, 1);
            assert!(!value.settled);
            assert_eq!(value.failed_writes, 1);
            assert_eq!(value.first_failure, value.latest_failure);
            let failure = value.latest_failure.as_ref().expect("durable failure");
            assert_eq!(failure.write_lsn, 1);
            assert_eq!(failure.member, 0);
            assert_eq!(failure.stage, LifecycleStage::Extraction);
            assert_eq!(failure.cause, LifecycleFailureCause::RetryExhausted);
            if let Some(previous) = previous {
                // The lag budget is measured at each boot; everything else
                // the status reports survives the restart unchanged.
                assert!(value.processing_lag_budget > 0);
                let previous = SpaceStatusResponse {
                    processing_lag_budget: value.processing_lag_budget,
                    ..previous
                };
                assert_eq!(value, previous);
            }
            previous = Some(value);
            drop(client);
            server.stop().await;
        }
        transaction(&records, |txn| {
            transition(txn, 6, 2, ProgressChange::Start(extraction));
            brain_metadata::complete_lexical_change(
                txn,
                brain_metadata::PendingLexicalChange::new(
                    brain_storage::wal::Lsn(2),
                    brain_metadata::LexicalSubject::Source(brain_core::MemoryId::from(2_u128)),
                ),
                1,
                9,
            )
            .expect("publish the fixture's pending lexical change");
            for (operation, obligation) in [(8, extraction), (10, vector)] {
                transition(
                    txn,
                    operation,
                    2,
                    ProgressChange::Complete {
                        obligation,
                        count: 1,
                        extracted: None,
                        successors: Vec::new(),
                    },
                );
            }
        });
        let server = start(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        let failed_only = status(&mut client, SPACE.act_as(SUBJECT)).await;
        assert_pending(&failed_only, 0, 0, 0, 0);
        assert_eq!(failed_only.failed_writes, 1);
        assert_eq!(failed_only.settled_through_lsn, 2);
        assert!(failed_only.settled, "failures are reported, not pending");
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn space_status_is_exact_space_and_bounds_owner_reads() {
        let data = tempfile::tempdir().unwrap();
        let records = create_generations(data.path(), &[SPACE, OTHER, REMOTE]).await;
        transaction(&records[0], |txn| {
            accept(txn, 1, vec![obligation(Stage::Extraction, 1)]);
        });
        transaction(&records[1], |txn| {
            accept(txn, 2, vec![obligation(Stage::LexicalPublication, 2)]);
            track_publication(txn, 2);
        });
        let server = start(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE, REMOTE.namespace]).await;
        let first = status(&mut client, SPACE.act_as(SUBJECT)).await;
        let second = status(&mut client, OTHER.act_as(SUBJECT)).await;
        let remote = status(&mut client, REMOTE.act_as(SUBJECT)).await;
        assert_pending(&first, 1, 0, 0, 0);
        assert_pending(&second, 0, 1, 0, 0);
        assert_pending(&remote, 0, 0, 0, 0);
        assert_eq!(first.accepted_write_lsn, 1);
        assert_eq!(second.accepted_write_lsn, 2);
        assert_eq!(remote.accepted_write_lsn, 0);
        assert!(!first.settled);
        assert!(!second.settled);
        assert!(remote.settled);
        let [first_generation, second_generation, remote_generation] = [&first, &second, &remote]
            .map(|status| {
                let progress = &status.schema_rederivation;
                let generation = progress.schema_generation_id();
                assert_eq!(progress, &SchemaRederivationStatus::idle(generation));
                generation
            });
        assert_ne!(first_generation, second_generation);
        assert_ne!(first_generation, remote_generation);
        assert_ne!(second_generation, remote_generation);
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn space_status_cost_is_independent_of_corpus_size() {
        let data = tempfile::tempdir().unwrap();
        let records = create_generations(data.path(), &[SPACE, OTHER]).await;
        for (path, roots) in records.iter().zip([4, 4096]) {
            transaction(path, |txn| {
                for root in 1..=roots {
                    accept(txn, root, vec![obligation(Stage::Extraction, root)]);
                }
            });
        }
        let server = start(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        for (space, roots) in [(SPACE, 4), (OTHER, 4096)] {
            let result = status(&mut client, space.act_as(SUBJECT)).await;
            assert_pending(&result, roots, 0, 0, 0);
            assert_eq!(result.accepted_write_lsn, roots);
            assert_eq!(result.settled_through_lsn, 0);
            assert!(!result.settled);
        }
        server.stop().await;
    }

    async fn refusal(client: &mut Client, act_as: Option<ActAs>, code: ErrorCodeWire) {
        let (_, body) = client.call(request(act_as)).await;
        assert!(
            matches!(&body, ResponseBody::Error(error) if error.code == code),
            "{body:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn space_status_requires_recall_and_refuses_unknown_space() {
        let data = tempfile::tempdir().unwrap();
        let server = start(data.path()).await;
        let mut admin = Client::connect(&server, &[NAMESPACE]).await;
        admin.create_space(SPACE, SUBJECT).await;

        let mut bound =
            Client::connect_with_token(&server, &server.mint(NAMESPACE, SPACE.id(), bits::RECALL))
                .await;
        let bound_status = status(&mut bound, None).await;
        assert!(bound_status.settled);
        let mut denied =
            Client::connect_with_token(&server, &server.mint(NAMESPACE, SPACE.id(), bits::ENCODE))
                .await;
        refusal(&mut denied, None, ErrorCodeWire::PermissionDenied).await;

        let token = server.mint_with_may_act(
            "svc",
            [0; 16],
            bits::ACT_AS | bits::RECALL | bits::ENCODE,
            vec![NAMESPACE.into()],
        );
        let mut delegated = Client::connect_with_token(&server, &token).await;
        let mut selector = SPACE.act_as(SUBJECT).unwrap();
        selector.grant = bits::RECALL;
        let delegated_status = status(&mut delegated, Some(selector.clone())).await;
        assert_eq!(delegated_status, bound_status);
        selector.grant = bits::ENCODE;
        refusal(
            &mut delegated,
            Some(selector.clone()),
            ErrorCodeWire::PermissionDenied,
        )
        .await;
        selector.grant = bits::RECALL;
        selector.space = "never-created".into();
        refusal(
            &mut delegated,
            Some(selector.clone()),
            ErrorCodeWire::InvalidArgument,
        )
        .await;
        let unbound_token = server.mint(NAMESPACE, [0; 16], bits::RECALL);
        let mut unbound = Client::connect_with_token(&server, &unbound_token).await;
        refusal(&mut unbound, None, ErrorCodeWire::SpaceRequired).await;
        server.stop().await;
    }
}
