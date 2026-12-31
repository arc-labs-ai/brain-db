//! SPACE_DELETE, SESSION_DELETE and the admin subject erasure on created
//! spaces, over the wire and the admin HTTP listener.
//!
//! A SPACE_DELETE retires the space's generation whole: every read and write
//! in it is then refused exactly as in a space that was never created, a
//! sibling space of the same namespace is untouched, a repeat finds nothing,
//! and creating the space again publishes a new, empty generation. The delete
//! needs FORGET, and a legal hold on the space refuses it with nothing
//! changed. SESSION_DELETE forgets the active memories of one session; a hard
//! one is refused while a hold stands. The admin erasure of a subject reaches
//! the generation of each active space.
//!
//! The caller is a service principal acting for a named end user, as the
//! hosted gateway is. The extractor's queues are left undrained, so no
//! extraction changes a read between two snapshots.

#![cfg(target_os = "linux")]

use std::path::Path;

use brain_core::nodes::{Modality, Polarity, Recurrence};
use brain_core::{SpaceId, SubjectId};
use brain_metadata::api_keys::bits;
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    ActAs, EntityGetRequest, EntityListRequest, EntityResolveRequest, EntityTypeListRequest,
    EntityView, ErrorCategoryWire, ErrorCodeWire, ErrorResponse, EvidenceRefWire,
    GraphFetchRequest, GraphFetchResponseFrame, MemoryInspectRequest, MemoryListDirWire,
    MemoryListRequest, MemoryListSortWire, RecallRequest, RelationCreateRequest,
    RelationGetRequest, RelationListFromRequest, RelationListToRequest, RelationTraverseRequest,
    RelationView, SchemaScope, SchemaUploadRequest, SessionDeleteRequest, SessionDeleteResponse,
    SpaceCreateResponse, SpaceDeleteRequest, SpaceDeleteResponse, StatementCreateRequest,
    StatementGetRequest, StatementGetResponse, StatementKindWire, StatementListRequest,
    StatementObjectWire, StatementValueWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{active_records, Client, Space};
use support_harness::{start_with_real_keystore_drain_disabled, Server};

const NAMESPACE: &str = "tenant_space_delete";
const TARGET: Space = Space::new(NAMESPACE, "space-target");
const SIBLING: Space = Space::new(NAMESPACE, "space-sibling");
const SUBJECT: &str = "user-alice";
const BYSTANDER: &str = "user-bob";
const RELATED_TO: &str = "brain:related_to";
const LIKES: &str = "tenant_space_delete:likes";
const SCHEMA: &str = r#"
namespace tenant_space_delete
define entity_type Person {}
define predicate likes { kind: Fact subject: Entity<Person> object: Value<text> }
"#;
/// The admin bearer token `config::Config::for_tests` configures.
const ADMIN_TOKEN: &str = "test-admin-token";

fn hex(bytes: [u8; 16]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// `space` acted on for `subject` with `grant`.
fn acting(space: Space, subject: &str, grant: u32) -> Option<ActAs> {
    Some(ActAs {
        namespace: space.namespace.to_owned(),
        space: space.name.to_owned(),
        subject: subject.to_owned(),
        grant,
    })
}

/// The subject `subject` names in `space`.
fn subject_id(space: Space, subject: &str) -> SubjectId {
    SubjectId::derive_from_string(space.namespace, SpaceId::from(space.id()), subject)
        .expect("a valid subject")
}

// ---------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------

fn refusal(response: (u16, ResponseBody), what: &str) -> ErrorResponse {
    match response {
        (_, ResponseBody::Error(error)) => error,
        (opcode, body) => panic!("{what}: expected a refusal, got opcode={opcode:#06x} {body:?}"),
    }
}

/// A conflict refusal naming `detail`: the edge answers it as 409.
fn assert_conflict(response: (u16, ResponseBody), detail: &str, what: &str) {
    let error = refusal(response, what);
    assert_eq!(
        (error.code as u16, error.category as u8),
        (
            ErrorCodeWire::IdempotencyConflict as u16,
            ErrorCategoryWire::Conflict as u8
        ),
        "{what}: {error:?}"
    );
    assert!(error.message.contains(detail), "{what}: {error:?}");
}

fn space_deleted(response: (u16, ResponseBody)) -> SpaceDeleteResponse {
    match response {
        (_, ResponseBody::SpaceDelete(deleted)) => deleted,
        (opcode, body) => panic!("SPACE_DELETE failed: opcode={opcode:#06x} {body:?}"),
    }
}

fn session_deleted(response: (u16, ResponseBody)) -> SessionDeleteResponse {
    match response {
        (_, ResponseBody::SessionDelete(deleted)) => deleted,
        (opcode, body) => panic!("SESSION_DELETE failed: opcode={opcode:#06x} {body:?}"),
    }
}

// ---------------------------------------------------------------------------
// Wire requests
// ---------------------------------------------------------------------------

fn space_delete(act_as: Option<ActAs>) -> RequestBody {
    RequestBody::SpaceDelete(SpaceDeleteRequest { act_as })
}

fn session_delete(space: Space, session: u64, hard: bool) -> RequestBody {
    RequestBody::SessionDelete(SessionDeleteRequest {
        session_id: session,
        hard,
        act_as: space.act_as(SUBJECT),
    })
}

fn encode_request(space: Space, subject: &str, session: u64, text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: session,
        txn_id: None,
        source_context: None,
        act_as: space.act_as(subject),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

fn memory_list_request(space: Space) -> RequestBody {
    RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Asc,
        limit: 100,
        cursor: Vec::new(),
        kinds: Vec::new(),
        q: None,
        state: Default::default(),
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: space.act_as("reader"),
    })
}

fn entity_list_request(space: Space, entity_type_id: u32) -> RequestBody {
    RequestBody::EntityList(EntityListRequest {
        entity_type_id,
        name_prefix: String::new(),
        kind: String::new(),
        mention_count_min: 0,
        include_tombstoned: false,
        include_merged: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: space.act_as("reader"),
    })
}

fn relation_get_request(space: Space, relation_id: [u8; 16]) -> RequestBody {
    RequestBody::RelationGet(RelationGetRequest {
        relation_id,
        follow_supersession: false,
        act_as: space.act_as("reader"),
    })
}

fn relation_list_from_request(space: Space, from_entity: [u8; 16]) -> RequestBody {
    RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: space.act_as("reader"),
    })
}

fn statement_get_request(space: Space, statement_id: [u8; 16]) -> RequestBody {
    RequestBody::StatementGet(StatementGetRequest {
        statement_id,
        follow_supersession: false,
        act_as: space.act_as("reader"),
    })
}

fn graph_fetch_request(space: Space) -> RequestBody {
    RequestBody::GraphFetch(GraphFetchRequest {
        limit: 100,
        cursor: Vec::new(),
        include_statements: true,
        include_memories: false,
        include_memory_edges: false,
        include_tombstoned: false,
        validity: brain_protocol::ValidityFilterWire::Any,
        act_as: space.act_as("reader"),
    })
}

/// Every read of a space's memories, graph and claims, naming the rows
/// `seeded` wrote there.
fn reads(space: Space, seeded: &Seeded) -> Vec<(&'static str, RequestBody)> {
    let reader = || space.act_as("reader");
    vec![
        (
            "RECALL",
            RequestBody::Recall(RecallRequest {
                scope: Default::default(),
                trace: false,
                cue_text: "Alice".into(),
                subject_name: String::new(),
                max_results: 10,
                confidence_threshold: 0.0,
                session_filter: None,
                age_bound_unix_nanos: None,
                as_of_record_time_unix_nanos: None,
                kinds: Vec::new(),
                speaker: None,
                entity: None,
                state: brain_protocol::ops::memory::MemoryListStateWire::Current,
                salience_floor: 0.0,
                include_edges: false,
                include_graph: false,
                include_text: true,
                txn_id: None,
                act_as: reader(),
                want: None,
                resolved_cell: None,
                claims_cursor: Vec::new(),
                event_operator: None,
                time_window: None,
            }),
        ),
        ("MEMORY_LIST", memory_list_request(space)),
        (
            "MEMORY_INSPECT",
            RequestBody::MemoryInspect(MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                trace: false,
                memory_id: seeded.memories[0],
                section_limit: None,
                as_of: None,
                include: Vec::new(),
                act_as: reader(),
            }),
        ),
        (
            "ENTITY_GET",
            RequestBody::EntityGet(EntityGetRequest {
                entity_id: seeded.alice,
                act_as: reader(),
            }),
        ),
        (
            "ENTITY_LIST",
            entity_list_request(space, seeded.person_type),
        ),
        (
            "ENTITY_TYPE_LIST",
            RequestBody::EntityTypeList(EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: reader(),
            }),
        ),
        (
            "ENTITY_RESOLVE",
            RequestBody::EntityResolve(EntityResolveRequest {
                candidate_name: "Alice".into(),
                resolution_context: String::new(),
                entity_type_hint: seeded.person_type,
                allow_create: false,
                act_as: reader(),
            }),
        ),
        ("RELATION_GET", relation_get_request(space, seeded.relation)),
        (
            "RELATION_LIST_FROM",
            relation_list_from_request(space, seeded.alice),
        ),
        (
            "RELATION_LIST_TO",
            RequestBody::RelationListTo(RelationListToRequest {
                to_entity: seeded.bob,
                relation_type_filter: String::new(),
                label_filter: String::new(),
                validity: brain_protocol::ValidityFilterWire::Any,
                include_superseded: false,
                include_tombstoned: false,
                limit: 100,
                cursor: Vec::new(),
                act_as: reader(),
            }),
        ),
        (
            "RELATION_TRAVERSE",
            RequestBody::RelationTraverse(RelationTraverseRequest {
                start_entity: seeded.alice,
                relation_types: Vec::new(),
                direction: 0,
                max_depth: 1,
                max_nodes: 100,
                labels: Vec::new(),
                validity: brain_protocol::ValidityFilterWire::Any,
                include_superseded: false,
                include_qualified: false,
                act_as: reader(),
            }),
        ),
        ("STATEMENT_GET", statement_get_request(space, seeded.claim)),
        (
            "STATEMENT_LIST",
            RequestBody::StatementList(StatementListRequest {
                subject: seeded.alice,
                predicate: String::new(),
                kind: 0,
                min_confidence: 0.0,
                time_range_start_unix_nanos: 0,
                time_range_end_unix_nanos: 0,
                only_current: false,
                include_tombstoned: false,
                limit: 100,
                cursor: Vec::new(),
                act_as: reader(),
            }),
        ),
        ("GRAPH_FETCH", graph_fetch_request(space)),
    ]
}

// ---------------------------------------------------------------------------
// Space contents
// ---------------------------------------------------------------------------

/// What one space was seeded with: two memories of the subject, two entities,
/// a relation between them and a claim about one of them, each citing the
/// first memory.
struct Seeded {
    memories: Vec<u128>,
    person_type: u32,
    alice: [u8; 16],
    bob: [u8; 16],
    relation: [u8; 16],
    claim: [u8; 16],
}

async fn encode(
    client: &mut Client,
    space: Space,
    subject: &str,
    session: u64,
    text: &str,
) -> u128 {
    match client
        .call(encode_request(space, subject, session, text))
        .await
    {
        (_, ResponseBody::Encode(encoded)) => encoded.memory_id,
        (opcode, body) => panic!("ENCODE into {space:?}: opcode={opcode:#06x} {body:?}"),
    }
}

async fn seed(client: &mut Client, space: Space) -> Seeded {
    client.create_space(space, SUBJECT).await;
    let (_, schema) = client
        .call(RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: SCHEMA.into(),
            dry_run: false,
            act_as: acting(space, SUBJECT, bits::SCHEMA_UPLOAD),
            scope: SchemaScope::Space,
        }))
        .await;
    let ResponseBody::SchemaUpload(schema) = schema else {
        panic!("SCHEMA_UPLOAD in {space:?}: {schema:?}");
    };
    assert!(schema.validation_errors.is_empty(), "{schema:?}");
    let (_, types) = client
        .call(RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: space.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::EntityTypeList(types) = types else {
        panic!("ENTITY_TYPE_LIST in {space:?}: {types:?}");
    };
    let person_type = types
        .items
        .iter()
        .find(|entry| entry.type_qname == "tenant_space_delete:Person")
        .expect("space-local Person type")
        .entity_type_id;
    let memories = vec![
        encode(
            client,
            space,
            SUBJECT,
            0,
            &format!("Alice met Bob in {}. Alice likes tea.", space.name),
        )
        .await,
        encode(
            client,
            space,
            SUBJECT,
            0,
            &format!("Bob audits {}", space.name),
        )
        .await,
    ];
    let alice = client
        .create_entity(space, SUBJECT, person_type, "Alice")
        .await;
    let bob = client
        .create_entity(space, SUBJECT, person_type, "Bob")
        .await;
    let evidence = || {
        EvidenceRefWire::Inline(vec![
            brain_core::MemoryId::from_raw(memories[0]).to_be_bytes()
        ])
    };
    let relation = match client
        .call(RequestBody::RelationCreate(RelationCreateRequest {
            relation_type: RELATED_TO.into(),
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
            act_as: space.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::RelationCreate(created)) => created.relation_id,
        (opcode, body) => panic!("RELATION_CREATE in {space:?}: opcode={opcode:#06x} {body:?}"),
    };
    let claim = match client
        .call(RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject: alice,
            predicate: LIKES.into(),
            object: StatementObjectWire::Value(StatementValueWire::Text("tea".into())),
            confidence: 0.8,
            evidence: evidence(),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: schema.schema_version,
            session_id: 0,
            act_as: space.act_as(SUBJECT),
        }))
        .await
    {
        (_, ResponseBody::StatementCreate(created)) => created.statement_id,
        (opcode, body) => panic!("STATEMENT_CREATE in {space:?}: opcode={opcode:#06x} {body:?}"),
    };
    Seeded {
        memories,
        person_type,
        alice,
        bob,
        relation,
        claim,
    }
}

/// The active memories of a space as `(memory, session, text)`, oldest first.
async fn memories(client: &mut Client, space: Space) -> Vec<(u128, u64, String)> {
    match client.call(memory_list_request(space)).await {
        (_, ResponseBody::MemoryList(page)) => {
            assert!(page.next_cursor.is_empty(), "{page:?}");
            page.items
                .into_iter()
                .map(|item| (item.memory_id, item.session_id, item.text))
                .collect()
        }
        (opcode, body) => panic!("MEMORY_LIST in {space:?}: opcode={opcode:#06x} {body:?}"),
    }
}

async fn entities(client: &mut Client, space: Space, entity_type_id: u32) -> Vec<EntityView> {
    match client
        .call(entity_list_request(space, entity_type_id))
        .await
    {
        (_, ResponseBody::EntityList(page)) => {
            assert!(page.is_final, "{page:?}");
            page.items.into_iter().map(|item| item.entity).collect()
        }
        (opcode, body) => panic!("ENTITY_LIST in {space:?}: opcode={opcode:#06x} {body:?}"),
    }
}

async fn graph(client: &mut Client, space: Space) -> GraphFetchResponseFrame {
    match client.call(graph_fetch_request(space)).await {
        (_, ResponseBody::GraphFetch(frame)) => frame,
        (opcode, body) => panic!("GRAPH_FETCH in {space:?}: opcode={opcode:#06x} {body:?}"),
    }
}

/// Everything a reader sees of a seeded space.
#[derive(Debug, PartialEq)]
struct Contents {
    memories: Vec<(u128, u64, String)>,
    entities: Vec<EntityView>,
    relation: RelationView,
    outgoing: Vec<RelationView>,
    claim: StatementGetResponse,
    graph: GraphFetchResponseFrame,
}

async fn contents(client: &mut Client, space: Space, seeded: &Seeded) -> Contents {
    let relation = match client
        .call(relation_get_request(space, seeded.relation))
        .await
    {
        (_, ResponseBody::RelationGet(got)) => got.relation,
        (opcode, body) => panic!("RELATION_GET in {space:?}: opcode={opcode:#06x} {body:?}"),
    };
    let row = &relation;
    assert_eq!(
        (row.polarity, row.modality, row.recurrence),
        (Polarity::Positive, Modality::Actual, Recurrence::Single)
    );
    let outgoing = match client
        .call(relation_list_from_request(space, seeded.alice))
        .await
    {
        (_, ResponseBody::RelationListFrom(page)) => {
            assert!(page.is_final, "{page:?}");
            page.items
        }
        (opcode, body) => {
            panic!("RELATION_LIST_FROM in {space:?}: opcode={opcode:#06x} {body:?}")
        }
    };
    let claim = match client
        .call(statement_get_request(space, seeded.claim))
        .await
    {
        (_, ResponseBody::StatementGet(got)) => got,
        (opcode, body) => panic!("STATEMENT_GET in {space:?}: opcode={opcode:#06x} {body:?}"),
    };
    Contents {
        memories: memories(client, space).await,
        entities: entities(client, space, seeded.person_type).await,
        relation,
        outgoing,
        claim,
        graph: graph(client, space).await,
    }
}

// ---------------------------------------------------------------------------
// Admin HTTP
// ---------------------------------------------------------------------------

/// One authenticated admin request; answers the status and the body.
async fn admin(server: &Server, method: &str, path: &str, body: &str) -> (u16, String) {
    let (status, _, body) = admin_response(server, method, path, body).await;
    (status, body)
}

async fn admin_response(
    server: &Server,
    method: &str,
    path: &str,
    body: &str,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(server.admin_addr)
        .await
        .expect("connect admin listener");
    let request = format!(
        "{method} {path} HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer {ADMIN_TOKEN}\r\n\
         content-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    let response = String::from_utf8(buf).expect("UTF-8 response");
    let (head, body) = response.split_once("\r\n\r\n").expect("HTTP response");
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .expect("HTTP status");
    (status, head.to_owned(), body.to_owned())
}

/// Place a hold on `space`, space-wide or on one subject.
async fn hold(server: &Server, space: Space, subject: Option<SubjectId>) {
    let subject = subject.map_or_else(String::new, |subject| {
        format!(r#","subject_hex":"{}""#, hex(subject.to_bytes()))
    });
    let body = format!(
        r#"{{"namespace":"{}","space_hex":"{}"{subject},"set_by":"counsel","reason":"litigation"}}"#,
        space.namespace,
        hex(space.id()),
    );
    let (status, reply) = admin(server, "POST", "/v1/legal-holds", &body).await;
    assert_eq!(status, 201, "hold on {space:?}: {reply}");
}

async fn release(server: &Server, space: Space, subject: Option<SubjectId>) {
    let subject = subject.map_or_else(String::new, |subject| {
        format!("&subject={}", hex(subject.to_bytes()))
    });
    let path = format!(
        "/v1/legal-holds?namespace={}&space={}{subject}",
        space.namespace,
        hex(space.id())
    );
    let (status, reply) = admin(server, "DELETE", &path, "").await;
    assert_eq!(
        (status, reply.as_str()),
        (200, r#"{"released":true}"#),
        "release on {space:?}"
    );
}

async fn erase(server: &Server, subject: SubjectId) -> (u16, serde_json::Value) {
    let body = format!(
        r#"{{"namespace":"{NAMESPACE}","subject":{{"hex":"{}"}},"phase2_deadline_hours":24}}"#,
        hex(subject.to_bytes())
    );
    let (status, reply) = admin(server, "POST", "/v1/erasure", &body).await;
    let reply = serde_json::from_str(&reply).unwrap_or_else(|_| panic!("erasure reply: {reply}"));
    (status, reply)
}

fn erased_spaces(reply: &serde_json::Value) -> Vec<String> {
    let mut spaces: Vec<String> = reply["spaces"]
        .as_array()
        .expect("the erased spaces")
        .iter()
        .map(|space| space.as_str().expect("a space hex").to_owned())
        .collect();
    spaces.sort_unstable();
    spaces
}

/// The space's generation and the directory its records live in, read from a
/// copy of the running server's stores.
fn generation(data_dir: &Path, space: Space) -> (uuid::Uuid, std::path::PathBuf) {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let (identity, records) = active_records(data_dir, space, Some(scratch.path()));
    let root = records
        .parent()
        .expect("records live in the generation directory")
        .to_path_buf();
    (identity.generation(), root)
}

// ---------------------------------------------------------------------------
// SPACE_DELETE
// ---------------------------------------------------------------------------

async fn connect_for_seed(server: &Server) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![NAMESPACE.into()],
    );
    Client::connect_with_token(server, &token).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deleted_space_is_gone_whole_and_its_sibling_is_complete() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut client = connect_for_seed(&server).await;
    let target = seed(&mut client, TARGET).await;
    let sibling = seed(&mut client, SIBLING).await;
    let sibling_before = contents(&mut client, SIBLING, &sibling).await;
    let (sibling_generation, sibling_root) = generation(data_dir.path(), SIBLING);
    let (deleted_generation, deleted_root) = generation(data_dir.path(), TARGET);
    assert!(deleted_root.is_dir(), "{deleted_root:?}");

    let deleted = space_deleted(client.call(space_delete(TARGET.act_as(SUBJECT))).await);
    assert_eq!(
        deleted,
        SpaceDeleteResponse {
            space: TARGET.name.to_owned(),
            existed: true,
            memories_forgotten: 2,
        }
    );
    assert!(
        !deleted_root.exists(),
        "an acknowledged delete has removed the generation's files: {deleted_root:?}"
    );

    let absent = refusal(
        client
            .call(encode_request(
                TARGET,
                SUBJECT,
                0,
                "no generation holds this",
            ))
            .await,
        "ENCODE after the delete",
    );
    assert_eq!(absent.code, ErrorCodeWire::InvalidArgument, "{absent:?}");
    assert!(absent.message.starts_with("space not found"), "{absent:?}");
    for (operation, request) in reads(TARGET, &target) {
        let refused = refusal(client.call(request).await, operation);
        assert_eq!(
            (refused.code, &refused.message),
            (absent.code, &absent.message),
            "{operation} in the deleted space: {refused:?}"
        );
    }

    assert_eq!(
        contents(&mut client, SIBLING, &sibling).await,
        sibling_before,
        "the sibling space is complete"
    );
    assert_eq!(
        generation(data_dir.path(), SIBLING),
        (sibling_generation, sibling_root.clone()),
        "the sibling keeps its generation"
    );
    assert!(sibling_root.is_dir(), "{sibling_root:?}");

    let repeat = space_deleted(client.call(space_delete(TARGET.act_as(SUBJECT))).await);
    assert_eq!(
        repeat,
        SpaceDeleteResponse {
            space: TARGET.name.to_owned(),
            existed: false,
            memories_forgotten: 0,
        },
        "a repeat finds nothing"
    );

    let recreated = match client
        .call(RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: TARGET.act_as(SUBJECT),
            extraction: brain_protocol::ExtractionMode::Enabled,
        }))
        .await
    {
        (_, ResponseBody::SpaceCreate(created)) => created,
        (opcode, body) => panic!("SPACE_CREATE after the delete: opcode={opcode:#06x} {body:?}"),
    };
    assert!(
        matches!(
            recreated,
            SpaceCreateResponse {
                created: true,
                memory_count: 0,
                ..
            }
        ),
        "{recreated:?}"
    );
    let (recreated_generation, recreated_root) = generation(data_dir.path(), TARGET);
    assert_ne!(
        recreated_generation, deleted_generation,
        "a re-created space is a new generation"
    );
    assert_ne!(recreated_root, deleted_root);
    assert!(!deleted_root.exists(), "{deleted_root:?}");
    assert!(memories(&mut client, TARGET).await.is_empty());
    assert!(entities(&mut client, TARGET, target.person_type)
        .await
        .is_empty());
    let empty = graph(&mut client, TARGET).await;
    assert!(
        empty.nodes.is_empty() && empty.edges.is_empty(),
        "{empty:?}"
    );
    let deleted_memory = refusal(
        client
            .call(RequestBody::MemoryInspect(MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                trace: false,
                memory_id: target.memories[0],
                section_limit: None,
                as_of: None,
                include: Vec::new(),
                act_as: TARGET.act_as("reader"),
            }))
            .await,
        "MEMORY_INSPECT of a deleted memory",
    );
    assert_eq!(
        deleted_memory.code,
        ErrorCodeWire::MemoryNotFound,
        "{deleted_memory:?}"
    );

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delete_needs_forget_and_a_legal_hold_refuses_it_with_nothing_changed() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut client = connect_for_seed(&server).await;
    let target = seed(&mut client, TARGET).await;
    let before = contents(&mut client, TARGET, &target).await;

    let unpermitted = refusal(
        client
            .call(space_delete(acting(
                TARGET,
                SUBJECT,
                bits::ENCODE | bits::RECALL | bits::LINK,
            )))
            .await,
        "SPACE_DELETE without FORGET",
    );
    assert_eq!(
        unpermitted.code,
        ErrorCodeWire::PermissionDenied,
        "{unpermitted:?}"
    );

    hold(&server, TARGET, None).await;
    assert_conflict(
        client.call(space_delete(TARGET.act_as(SUBJECT))).await,
        "space is under legal hold",
        "SPACE_DELETE under a hold",
    );
    assert_eq!(
        contents(&mut client, TARGET, &target).await,
        before,
        "a refused delete changes nothing"
    );

    release(&server, TARGET, None).await;
    let deleted = space_deleted(
        client
            .call(space_delete(acting(TARGET, SUBJECT, bits::FORGET)))
            .await,
    );
    assert!(
        deleted.existed && deleted.memories_forgotten == 2,
        "a grant of FORGET alone deletes the space: {deleted:?}"
    );

    drop(client);
    server.stop().await;
}

// ---------------------------------------------------------------------------
// SESSION_DELETE
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn session_delete_forgets_one_session_and_a_hard_delete_under_hold_is_refused() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(TARGET, SUBJECT).await;
    for n in 0..3 {
        encode(
            &mut client,
            TARGET,
            SUBJECT,
            7,
            &format!("session seven note {n}"),
        )
        .await;
    }
    let kept = vec![
        (
            encode(&mut client, TARGET, SUBJECT, 9, "session nine note").await,
            9,
            "session nine note".to_owned(),
        ),
        (
            encode(&mut client, TARGET, SUBJECT, 0, "sessionless note").await,
            0,
            "sessionless note".to_owned(),
        ),
    ];

    let deleted = session_deleted(client.call(session_delete(TARGET, 7, false)).await);
    assert_eq!(
        deleted,
        SessionDeleteResponse {
            space_id: TARGET.id(),
            session_id: 7,
            existed: true,
            memories_forgotten: 3,
        }
    );
    assert_eq!(
        memories(&mut client, TARGET).await,
        kept,
        "every other session is untouched"
    );
    let repeat = session_deleted(client.call(session_delete(TARGET, 7, false)).await);
    assert!(
        !repeat.existed && repeat.memories_forgotten == 0,
        "{repeat:?}"
    );

    let default = refusal(
        client.call(session_delete(TARGET, 0, false)).await,
        "SESSION_DELETE of session 0",
    );
    assert_eq!(default.code, ErrorCodeWire::InvalidArgument, "{default:?}");

    hold(&server, TARGET, None).await;
    assert_conflict(
        client.call(session_delete(TARGET, 9, true)).await,
        "legal hold",
        "hard SESSION_DELETE under a hold",
    );
    assert_eq!(memories(&mut client, TARGET).await, kept);

    release(&server, TARGET, None).await;
    let hard = session_deleted(client.call(session_delete(TARGET, 9, true)).await);
    assert!(hard.existed && hard.memories_forgotten == 1, "{hard:?}");
    assert_eq!(memories(&mut client, TARGET).await, kept[1..]);

    drop(client);
    server.stop().await;
}

// ---------------------------------------------------------------------------
// Admin subject erasure
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admin_subject_erasure_reaches_the_generation_of_each_active_space() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(TARGET, SUBJECT).await;
    client.create_space(SIBLING, SUBJECT).await;
    let erased = encode(&mut client, TARGET, SUBJECT, 0, "Alice's private note").await;
    let bystander = encode(&mut client, TARGET, BYSTANDER, 0, "Bob's own note").await;
    let elsewhere = encode(&mut client, SIBLING, SUBJECT, 0, "Alice elsewhere").await;
    let ids = |rows: Vec<(u128, u64, String)>| -> Vec<u128> {
        rows.into_iter().map(|(memory, _, _)| memory).collect()
    };
    let subject = subject_id(TARGET, SUBJECT);
    let mut both = vec![hex(TARGET.id()), hex(SIBLING.id())];
    both.sort_unstable();

    let private_name = "erasure-private-http-canary@example.test";
    let valid_subject = format!(r#"{{"hex":"{}"}}"#, hex(subject.to_bytes()));
    let request = |selector: &str, deadline: &str| {
        format!(
            r#"{{"namespace":"{NAMESPACE}","subject":{selector},"phase2_deadline_hours":{deadline}}}"#
        )
    };
    let both_forms = format!(
        r#"{{"hex":"{}","name":"{private_name}"}}"#,
        hex(subject.to_bytes())
    );
    let invalid_name = format!(r#"{{"name":"{private_name} with spaces"}}"#);
    let invalid_hex = format!(r#"{{"hex":"{private_name}"}}"#);
    let retired = format!(
        r#"{{"namespace":"{NAMESPACE}","subject":{valid_subject},"subject_hex":"{private_name}","phase2_deadline_hours":24}}"#
    );
    for (body, field) in [
        (format!(r#"{{"subject":"{private_name}""#), None),
        (request(&both_forms, "24"), Some(("subject", "invalid"))),
        (request("{}", "24"), Some(("subject", "invalid"))),
        (request("null", "24"), Some(("subject", "invalid"))),
        (
            request(&invalid_name, "24"),
            Some(("subject.name", "invalid")),
        ),
        (
            request(&invalid_hex, "24"),
            Some(("subject.hex", "invalid")),
        ),
        (retired, Some(("subject_hex", "unknown"))),
        (
            request(&valid_subject, "0"),
            Some(("phase2_deadline_hours", "invalid")),
        ),
        (
            request(&valid_subject, "18446744073709551616"),
            Some(("phase2_deadline_hours", "invalid")),
        ),
        (
            format!(
                r#"{{"namespace":"{NAMESPACE}","subject":{valid_subject},"phase2_deadline_hours":24,"extra":"{private_name}"}}"#
            ),
            Some(("extra", "unknown")),
        ),
        (
            format!(r#"{{"namespace":"{NAMESPACE}","subject":{valid_subject}}}"#),
            Some(("phase2_deadline_hours", "required")),
        ),
    ] {
        let (status, head, reply) =
            admin_response(&server, "POST", "/v1/erasure?probe=validation", &body).await;
        let header = |name: &str| {
            head.lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.trim())
                .expect("problem response header")
        };
        assert_eq!(header("content-type"), "application/problem+json");
        let request_id = header("x-request-id");
        assert!(!request_id.is_empty());
        assert!(!reply.contains(private_name), "{reply}");

        let problem: serde_json::Value = serde_json::from_str(&reply).expect("problem JSON");
        let (expected_status, code, kind, title, detail) = if field.is_some() {
            (
                422,
                "validation.failed",
                "validation/failed",
                "Unprocessable Entity",
                "request validation failed",
            )
        } else {
            (
                400,
                "request.malformed",
                "request/malformed",
                "Bad Request",
                "invalid JSON body",
            )
        };
        assert_eq!(status, expected_status, "{reply}");
        assert_eq!(problem["status"], expected_status);
        assert_eq!(
            problem["type"],
            format!("https://errors.arc-labs.ai/{kind}")
        );
        assert_eq!(problem["code"], code);
        assert_eq!(problem["title"], title);
        assert_eq!(problem["detail"], detail);
        assert_eq!(problem["instance"], "/v1/erasure");
        assert_eq!(problem["trace_id"], request_id);
        if let Some((field, field_code)) = field {
            let errors = problem["errors"].as_array().expect("field errors");
            assert_eq!(errors.len(), 1);
            assert_eq!(errors[0]["field"], field);
            assert_eq!(errors[0]["code"], field_code);
            assert!(errors[0]["message"]
                .as_str()
                .is_some_and(|message| !message.is_empty()));
        } else {
            assert!(problem.get("errors").is_none());
        }
    }
    assert_eq!(
        ids(memories(&mut client, TARGET).await),
        [erased, bystander]
    );
    assert_eq!(ids(memories(&mut client, SIBLING).await), [elsewhere]);

    hold(&server, TARGET, Some(subject)).await;
    let (status, refused) = erase(&server, subject).await;
    assert_eq!(
        (status, refused["error"].as_str()),
        (409, Some("legal_hold")),
        "{refused}"
    );
    assert_eq!(
        ids(memories(&mut client, TARGET).await),
        [erased, bystander],
        "a refused erasure applies nothing"
    );
    release(&server, TARGET, Some(subject)).await;

    let (status, reply) = erase(&server, subject).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(erased_spaces(&reply), both, "every active space is reached");
    assert!(
        reply["keys_destroyed"]
            .as_u64()
            .is_some_and(|keys| keys >= 1),
        "{reply}"
    );
    assert_eq!(
        ids(memories(&mut client, TARGET).await),
        [bystander],
        "the subject's memory is erased and another subject's is kept"
    );
    assert_eq!(
        ids(memories(&mut client, SIBLING).await),
        [elsewhere],
        "the same name in another space is another subject"
    );

    let deleted = space_deleted(client.call(space_delete(TARGET.act_as(SUBJECT))).await);
    assert!(deleted.existed, "{deleted:?}");
    let (status, reply) = erase(&server, subject).await;
    assert_eq!(status, 200, "{reply}");
    assert_eq!(
        erased_spaces(&reply),
        [hex(SIBLING.id())],
        "a deleted space is no longer reached"
    );

    drop(client);
    server.stop().await;
}
