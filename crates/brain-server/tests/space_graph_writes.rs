//! Entity and relation writes, and graph reads, on an exact space.
//!
//! A created space records its own graph: ENTITY_CREATE and RELATION_CREATE
//! write the caller's exact generation, and every entity, relation and graph
//! read answers from that generation alone. An entity is identified by its
//! type and exact name, so creating the same name twice yields one entity. A
//! relation cites 1 to 8 memories active in the same space as its evidence.
//! Entity and relation edits commit as edits of the same generation.
//!
//! The caller is a service principal driving the space through `act_as` on
//! behalf of a named end user, which is how the hosted gateway writes a
//! tenant's graph.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::relation::{RelationIdentity, TypedRelationView};
use brain_protocol::{
    ActAs, EntityCreateRequest, EntityGetRequest, EntityListRequest, EntityMergeRequest,
    EntityRenameRequest, EntityResolveRequest, EntityTombstoneRequest, EntityTypeListRequest,
    EntityUnmergeRequest, EntityUpdateRequest, EntityView, ErrorCodeWire, ErrorResponse,
    EvidenceRefWire, Frame, GraphFetchRequest, GraphFetchResponseFrame, RelationCreateRequest,
    RelationGetRequest, RelationListFromRequest, RelationListToRequest, RelationSupersedeRequest,
    RelationTombstoneRequest, RelationTraverseRequest, RelationTraverseResponseFrame, RelationView,
    ResolutionOutcomeWire, StatementCreateRequest, StatementGetRequest, StatementGetResponse,
    StatementKindWire, StatementObjectWire, StatementValueWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_space_graph";
const NEVER_CREATED_NAMESPACE: &str = "tenant_space_graph_never_created";
const TARGET: &str = "space-target";
const SIBLING: &str = "space-sibling";
const UNCREATED: &str = "space-uncreated";
const SUBJECT: &str = "user-alice";
const OTHER_SUBJECT: &str = "user-bob";
/// `Person`'s id in the first fixture space a fresh store creates.
const PERSON: u32 = 1;
/// The claim predicate every fixture space declares.
const FACTS: &str =
    "namespace tenant_space_graph\ndefine predicate likes { kind: Fact object: Value<text> }\n";
/// No space declares or inherits this entity type.
const UNKNOWN_TYPE: u32 = 999_999;
/// A built-in relation type.
const RELATED_TO: &str = "brain:related_to";
/// A user-declared directed relation type.
const MANAGED_BY: &str = "tenant_space_graph:managed_by";
/// Most times one request is sent while the space owner answers Overloaded.
const OWNER_BUSY_MAX_ATTEMPTS: usize = 20;

// ---------------------------------------------------------------------------
// Wire plumbing
// ---------------------------------------------------------------------------

async fn read_one_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("frame header")
        .payload_len_u32() as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload read");
    }
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
    key: Option<[u8; 16]>,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    send_frame(
        client,
        Frame::new(
            opcode,
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&req, key),
        ),
    )
    .await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-graph-writes-tester".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    };
    send_frame(
        client,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(hello).encode(),
        ),
    )
    .await;
    let welcome = read_one_frame(client).await;
    assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());
    let auth = AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    };
    send_frame(
        client,
        Frame::new(
            Opcode::Auth.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Auth(auth).encode(),
        ),
    )
    .await;
    let auth_ok = read_one_frame(client).await;
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

/// One authenticated connection; each request gets a fresh client stream id.
struct Client {
    stream: TcpStream,
    next_stream_id: u32,
}

impl Client {
    async fn connect(server: &support_harness::Server, token: &[u8]) -> Self {
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        handshake_as(&mut stream, token).await;
        Self {
            stream,
            next_stream_id: 1,
        }
    }

    /// Sends `req` and returns its answer. While the space owner answers
    /// Overloaded (busy with another operation, such as background
    /// extraction), the same request is resent on a fresh stream after the
    /// answer's `retry_after_ms`, at most `OWNER_BUSY_MAX_ATTEMPTS` times.
    async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        self.call_with_key(req, None).await
    }

    async fn call_keyed(&mut self, (key, req): ([u8; 16], RequestBody)) -> (u16, ResponseBody) {
        self.call_with_key(req, Some(key)).await
    }

    async fn call_with_key(
        &mut self,
        req: RequestBody,
        key: Option<[u8; 16]>,
    ) -> (u16, ResponseBody) {
        for _ in 0..OWNER_BUSY_MAX_ATTEMPTS {
            let stream_id = self.next_stream_id;
            self.next_stream_id += 2;
            match round_trip(&mut self.stream, stream_id, req.clone(), key).await {
                (opcode, ResponseBody::Error(error))
                    if opcode == Opcode::Error.as_u16()
                        && error.code == ErrorCodeWire::Overloaded =>
                {
                    let wait = error
                        .retry_after_ms
                        .expect("Overloaded carries retry_after_ms");
                    tokio::time::sleep(std::time::Duration::from_millis(u64::from(wait))).await;
                }
                answer => return answer,
            }
        }
        panic!("the space owner stayed busy through {OWNER_BUSY_MAX_ATTEMPTS} attempts");
    }
}

fn rid() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

fn act_as_for(namespace: &str, space: &str, subject: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: namespace.to_owned(),
        space: space.to_owned(),
        subject: subject.to_owned(),
        grant: bits::STANDARD_SPACE,
    })
}

fn act_as(space: &str) -> Option<ActAs> {
    act_as_for(NAMESPACE, space, SUBJECT)
}

fn space_id(space: &str) -> [u8; 16] {
    *brain_core::SpaceId::derive_from_string(NAMESPACE, space)
        .0
        .as_bytes()
}

async fn service_connection(server: &support_harness::Server) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        rid(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![NAMESPACE.to_owned(), NEVER_CREATED_NAMESPACE.to_owned()],
    );
    Client::connect(server, &token).await
}

/// A connection holding the space's own key, writing as itself rather than
/// through `act_as`.
async fn space_key_connection(server: &support_harness::Server, space: &str) -> Client {
    let token = server.mint(NAMESPACE, space_id(space), bits::FULL);
    Client::connect(server, &token).await
}

async fn create_space(client: &mut Client, space: &str) {
    let request = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: act_as(space),
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    match client.call(request).await {
        (opcode, ResponseBody::SpaceCreate(response))
            if opcode == Opcode::SpaceCreateResp.as_u16() =>
        {
            assert!(response.created, "SPACE_CREATE publishes {space}");
        }
        (opcode, other) => panic!("SPACE_CREATE {space} failed: opcode={opcode} body={other:?}"),
    }
    let mut identity = act_as(space).unwrap();
    identity.grant = bits::SCHEMA_UPLOAD;
    let (_, response) = client
        .call_keyed((
            rid(),
            RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
                schema_document: format!("namespace {NAMESPACE}\ndefine entity_type Person {{}}\ndefine relation_type managed_by {{ from: Person to: Person cardinality: many-to-many }}"),
                dry_run: false,
                act_as: Some(identity),
                scope: brain_protocol::SchemaScope::Space,
            }),
        ))
        .await;
    assert!(
        matches!(&response, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "fixture type upload failed: {response:?}"
    );
    let mut identity = act_as(space).unwrap();
    identity.grant = bits::SCHEMA_UPLOAD;
    let (_, response) = client
        .call_keyed((
            rid(),
            RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
                schema_document: FACTS.into(),
                dry_run: false,
                act_as: Some(identity),
                scope: brain_protocol::SchemaScope::Space,
            }),
        ))
        .await;
    assert!(
        matches!(&response, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "fixture predicate upload failed: {response:?}"
    );
}

async fn encode(client: &mut Client, space: &str, text: &str) -> u128 {
    let request = RequestBody::Encode(EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 0,
        txn_id: None,
        act_as: act_as(space),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    match client.call(request).await {
        (opcode, ResponseBody::Encode(response)) if opcode == Opcode::EncodeResp.as_u16() => {
            response.memory_id
        }
        (opcode, body) => panic!("ENCODE in {space} failed: opcode={opcode} body={body:?}"),
    }
}

async fn encode_many(client: &mut Client, space: &str, count: usize) -> Vec<u128> {
    let mut ids = Vec::with_capacity(count);
    for index in 0..count {
        let text = format!("observation {index} in {space}: alice and bob met on day {index}");
        ids.push(encode(client, space, &text).await);
    }
    ids
}

async fn forget(client: &mut Client, space: &str, memory_id: u128) {
    let request = RequestBody::Forget(ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: act_as(space),
    });
    let (opcode, body) = client.call(request).await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16(), "FORGET: {body:?}");
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

fn entity_create_as(
    act_as: Option<ActAs>,
    name: &str,
    entity_type_id: u32,
    request_id: [u8; 16],
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as,
        }),
    )
}

fn entity_create(space: &str, name: &str, request_id: [u8; 16]) -> ([u8; 16], RequestBody) {
    entity_create_as(act_as(space), name, PERSON, request_id)
}

fn evidence(memories: &[u128]) -> EvidenceRefWire {
    EvidenceRefWire::Inline(
        memories
            .iter()
            .map(|id| brain_core::MemoryId::from_raw(*id).to_be_bytes())
            .collect(),
    )
}

fn relation_body(
    space: &str,
    from: [u8; 16],
    to: [u8; 16],
    memories: &[u128],
) -> RelationCreateRequest {
    RelationCreateRequest {
        relation_type: RELATED_TO.into(),
        definition: None,
        from_entity: from,
        to_entity: to,
        properties_blob: Vec::new(),
        evidence: evidence(memories),
        extractor_id: 0,
        confidence: 0.9,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        session_id: 0,
        act_as: act_as(space),
    }
}

/// RELATION_CREATE of the user-declared `tenant_space_graph:managed_by`: each direction is
/// its own relation.
fn managed_by_create(
    space: &str,
    from: [u8; 16],
    to: [u8; 16],
    memories: &[u128],
    request_id: [u8; 16],
) -> ([u8; 16], RequestBody) {
    let mut body = relation_body(space, from, to, memories);
    body.relation_type = MANAGED_BY.into();
    (request_id, RequestBody::RelationCreate(body))
}

fn relation_create(
    space: &str,
    from: [u8; 16],
    to: [u8; 16],
    memories: &[u128],
    request_id: [u8; 16],
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::RelationCreate(relation_body(space, from, to, memories)),
    )
}

fn entity_get_request(act_as: Option<ActAs>, entity_id: [u8; 16]) -> RequestBody {
    RequestBody::EntityGet(EntityGetRequest { entity_id, act_as })
}

fn entity_list_request(act_as: Option<ActAs>) -> RequestBody {
    RequestBody::EntityList(EntityListRequest {
        entity_type_id: PERSON,
        name_prefix: String::new(),
        kind: String::new(),
        mention_count_min: 0,
        include_tombstoned: false,
        include_merged: false,
        limit: 100,
        cursor: Vec::new(),
        act_as,
    })
}

fn entity_resolve_request(act_as: Option<ActAs>, name: &str, type_hint: u32) -> RequestBody {
    RequestBody::EntityResolve(EntityResolveRequest {
        candidate_name: name.into(),
        resolution_context: String::new(),
        entity_type_hint: type_hint,
        allow_create: false,
        act_as,
    })
}

fn entity_type_list_request(act_as: Option<ActAs>) -> RequestBody {
    RequestBody::EntityTypeList(EntityTypeListRequest { act_as })
}

fn relation_get_request(act_as: Option<ActAs>, relation_id: [u8; 16]) -> RequestBody {
    RequestBody::RelationGet(RelationGetRequest {
        relation_id,
        follow_supersession: false,
        act_as,
    })
}

fn relation_list_from_request(act_as: Option<ActAs>, from_entity: [u8; 16]) -> RequestBody {
    RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as,
    })
}

fn relation_list_to_request(act_as: Option<ActAs>, to_entity: [u8; 16]) -> RequestBody {
    RequestBody::RelationListTo(RelationListToRequest {
        to_entity,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        include_tombstoned: false,
        limit: 100,
        cursor: Vec::new(),
        act_as,
    })
}

fn relation_traverse_request(act_as: Option<ActAs>, start_entity: [u8; 16]) -> RequestBody {
    RequestBody::RelationTraverse(RelationTraverseRequest {
        start_entity,
        relation_types: Vec::new(),
        direction: 0,
        max_depth: 1,
        max_nodes: 100,
        labels: Vec::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: false,
        act_as,
    })
}

fn graph_fetch_request(act_as: Option<ActAs>) -> RequestBody {
    RequestBody::GraphFetch(GraphFetchRequest {
        limit: 100,
        cursor: Vec::new(),
        include_statements: false,
        include_memories: false,
        include_memory_edges: false,
        include_tombstoned: false,
        validity: brain_protocol::ValidityFilterWire::Any,
        act_as,
    })
}

fn claim_request(subject: [u8; 16], evidence_memory: u128, text: &str) -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: "tenant_space_graph:likes".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text(text.into())),
        confidence: 0.8,
        evidence: evidence(&[evidence_memory]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    }
}

// ---------------------------------------------------------------------------
// Answers
// ---------------------------------------------------------------------------

fn created_entity(response: (u16, ResponseBody), what: &str) -> [u8; 16] {
    match response {
        (opcode, ResponseBody::EntityCreate(created))
            if opcode == Opcode::EntityCreateResp.as_u16() =>
        {
            assert_ne!(
                created.entity_id, [0; 16],
                "{what}: a stored id is never nil"
            );
            created.entity_id
        }
        (opcode, body) => {
            panic!("{what}: ENTITY_CREATE failed: opcode={opcode:#06x} body={body:?}")
        }
    }
}

fn created_relation(response: (u16, ResponseBody), what: &str) -> [u8; 16] {
    match response {
        (opcode, ResponseBody::RelationCreate(created))
            if opcode == Opcode::RelationCreateResp.as_u16() =>
        {
            assert_ne!(
                created.relation_id, [0; 16],
                "{what}: a stored id is never nil"
            );
            created.relation_id
        }
        (opcode, body) => {
            panic!("{what}: RELATION_CREATE failed: opcode={opcode:#06x} body={body:?}")
        }
    }
}

fn refused(response: (u16, ResponseBody), code: ErrorCodeWire, what: &str) -> ErrorResponse {
    match response {
        (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => {
            assert_eq!(error.code, code, "{what}: expected {code:?}, got {error:?}");
            error
        }
        (opcode, body) => {
            panic!("{what}: expected a refusal, got opcode={opcode:#06x} body={body:?}")
        }
    }
}

/// Evidence that is not an active memory of the space is an invalid argument
/// naming the `evidence` field and the memory.
fn evidence_not_found(response: (u16, ResponseBody), memory: u128, what: &str) {
    evidence_refused(
        response,
        &format!(
            "invalid request: evidence memory not found: memory {memory} is not active in this space"
        ),
        what,
    );
}

/// An evidence refusal with exactly `message`, naming the `evidence` field.
fn evidence_refused(response: (u16, ResponseBody), message: &str, what: &str) {
    let error = refused(response, ErrorCodeWire::InvalidArgument, what);
    assert_eq!(error.message, message, "{what}: {error:?}");
    assert_eq!(
        error
            .details
            .as_ref()
            .and_then(|details| details.field.as_deref()),
        Some("evidence"),
        "{what}: {error:?}"
    );
}

/// A graph operation on a space that does not exist is refused exactly as an
/// ENCODE there is: `expected` is that ENCODE refusal.
fn space_not_found(response: (u16, ResponseBody), expected: &ErrorResponse, what: &str) {
    match response {
        (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => {
            assert_eq!(
                (error.code, &error.message),
                (expected.code, &expected.message),
                "{what}: {error:?}"
            );
        }
        (opcode, body) => {
            panic!("{what}: expected space not found, got opcode={opcode:#06x} body={body:?}")
        }
    }
}

async fn get_entity(client: &mut Client, space: &str, entity_id: [u8; 16]) -> EntityView {
    match client
        .call(entity_get_request(act_as(space), entity_id))
        .await
    {
        (opcode, ResponseBody::EntityGet(got)) if opcode == Opcode::EntityGetResp.as_u16() => {
            got.entity
        }
        (opcode, body) => panic!("ENTITY_GET in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn list_entities(client: &mut Client, space: &str) -> Vec<EntityView> {
    match client.call(entity_list_request(act_as(space))).await {
        (opcode, ResponseBody::EntityList(page)) if opcode == Opcode::EntityListResp.as_u16() => {
            assert!(page.is_final);
            assert!(page.next_cursor.is_empty());
            page.items.into_iter().map(|item| item.entity).collect()
        }
        (opcode, body) => panic!("ENTITY_LIST in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn resolve(
    client: &mut Client,
    space: &str,
    name: &str,
    type_hint: u32,
) -> (ResolutionOutcomeWire, [u8; 16]) {
    match client
        .call(entity_resolve_request(act_as(space), name, type_hint))
        .await
    {
        (opcode, ResponseBody::EntityResolve(resolved))
            if opcode == Opcode::EntityResolveResp.as_u16() =>
        {
            (resolved.outcome, resolved.resolved_entity)
        }
        (opcode, body) => panic!("ENTITY_RESOLVE in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn get_relation(
    client: &mut Client,
    space: &str,
    relation_id: [u8; 16],
) -> TypedRelationView {
    match client
        .call(relation_get_request(act_as(space), relation_id))
        .await
    {
        (opcode, ResponseBody::RelationGet(got)) if opcode == Opcode::RelationGetResp.as_u16() => {
            assert!(!got.returned_via_supersession);
            let RelationView::Typed(relation) = got.relation else {
                panic!("expected typed relation, got {:?}", got.relation);
            };
            relation
        }
        (opcode, body) => panic!("RELATION_GET in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn relations_from(client: &mut Client, space: &str, entity: [u8; 16]) -> Vec<RelationView> {
    match client
        .call(relation_list_from_request(act_as(space), entity))
        .await
    {
        (opcode, ResponseBody::RelationListFrom(page))
            if opcode == Opcode::RelationListFromResp.as_u16() =>
        {
            assert!(page.is_final);
            page.items
        }
        (opcode, body) => {
            panic!("RELATION_LIST_FROM in {space}: opcode={opcode:#06x} body={body:?}")
        }
    }
}

async fn relations_to(client: &mut Client, space: &str, entity: [u8; 16]) -> Vec<RelationView> {
    match client
        .call(relation_list_to_request(act_as(space), entity))
        .await
    {
        (opcode, ResponseBody::RelationListTo(page))
            if opcode == Opcode::RelationListToResp.as_u16() =>
        {
            assert!(page.is_final);
            page.items
        }
        (opcode, body) => panic!("RELATION_LIST_TO in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn traverse(
    client: &mut Client,
    space: &str,
    start: [u8; 16],
) -> RelationTraverseResponseFrame {
    match client
        .call(relation_traverse_request(act_as(space), start))
        .await
    {
        (opcode, ResponseBody::RelationTraverse(frame))
            if opcode == Opcode::RelationTraverseResp.as_u16() =>
        {
            frame
        }
        (opcode, body) => {
            panic!("RELATION_TRAVERSE in {space}: opcode={opcode:#06x} body={body:?}")
        }
    }
}

async fn graph(client: &mut Client, space: &str) -> GraphFetchResponseFrame {
    match client.call(graph_fetch_request(act_as(space))).await {
        (opcode, ResponseBody::GraphFetch(frame)) if opcode == Opcode::GraphFetchResp.as_u16() => {
            assert!(frame.is_final);
            frame
        }
        (opcode, body) => panic!("GRAPH_FETCH in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

fn ids_of(entities: &[EntityView]) -> Vec<[u8; 16]> {
    let mut ids: Vec<_> = entities.iter().map(|entity| entity.entity_id).collect();
    ids.sort_unstable();
    ids
}

fn relation_ids(relations: &[RelationView]) -> Vec<[u8; 16]> {
    let mut ids: Vec<_> = relations
        .iter()
        .map(|row| match row {
            RelationView::Typed(typed) => typed.identity.relation_id,
            other => panic!("expected typed relation, got {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids
}

fn evidence_ids(relation: &TypedRelationView) -> Vec<u128> {
    let EvidenceRefWire::Inline(ids) = &relation.evidence;
    let mut ids: Vec<u128> = ids
        .iter()
        .map(|bytes| u128::from_be_bytes(*bytes))
        .collect();
    ids.sort_unstable();
    ids
}

fn sorted(ids: &[u128]) -> Vec<u128> {
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    ids
}

/// The entity nodes of a graph page, as `(id, label)`, in id order.
fn entity_nodes(frame: &GraphFetchResponseFrame) -> Vec<([u8; 16], String)> {
    let mut nodes: Vec<_> = frame
        .nodes
        .iter()
        .filter(|node| node.kind == 0)
        .map(|node| (node.id, node.label.clone()))
        .collect();
    nodes.sort();
    nodes
}

/// The relation edges of a graph page, as `(from, to)`, in order.
fn relation_edges(frame: &GraphFetchResponseFrame) -> Vec<([u8; 16], [u8; 16])> {
    let mut edges: Vec<_> = frame
        .edges
        .iter()
        .filter(|edge| edge.kind == 0)
        .map(|edge| (edge.from_id, edge.to_id))
        .collect();
    edges.sort();
    edges
}

/// A read a space without the row answers with a refusal or with nothing.
fn sees_nothing(response: (u16, ResponseBody), what: &str) {
    match response {
        (opcode, ResponseBody::Error(_)) if opcode == Opcode::Error.as_u16() => {}
        (_, ResponseBody::RelationListFrom(page)) => assert!(page.items.is_empty(), "{what}"),
        (_, ResponseBody::RelationListTo(page)) => assert!(page.items.is_empty(), "{what}"),
        (_, ResponseBody::RelationTraverse(frame)) => {
            assert!(
                frame.paths.iter().all(|path| path.steps.is_empty()),
                "{what}: {frame:?}"
            );
        }
        (opcode, body) => {
            panic!("{what}: expected nothing, got opcode={opcode:#06x} body={body:?}")
        }
    }
}

fn registry_lookup(data_dir: &std::path::Path, name: &str) -> Option<brain_core::NamespaceId> {
    let db = brain_metadata::MetadataDb::open(data_dir.join("0").join("metadata.redb"))
        .expect("open the shard registry after shutdown");
    let rtxn = db.read_txn().expect("registry read");
    brain_metadata::namespace::namespace_lookup_by_name(&rtxn, name).expect("registry lookup")
}

fn catalog_entry(
    data_dir: &std::path::Path,
    name: &str,
) -> Option<brain_storage::NamespaceCatalogEntry> {
    brain_storage::load_catalog(&data_dir.join("0"))
        .expect("read the shard namespace catalog")
        .into_iter()
        .find(|entry| entry.name == name)
}

// ---------------------------------------------------------------------------
// ENTITY_CREATE
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entity_create_answers_the_stored_id_and_replays_by_request_id() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;

    let first_request = rid();
    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", first_request))
            .await,
        "first create",
    );
    refused(
        svc.call_keyed(entity_create(TARGET, "Alice", first_request))
            .await,
        ErrorCodeWire::IdempotencyConflict,
        "replayed create",
    );

    let conflict = refused(
        svc.call_keyed(entity_create(TARGET, "Alicia", first_request))
            .await,
        ErrorCodeWire::IdempotencyConflict,
        "same request id, different name",
    );
    assert!(conflict.message.contains("idempotency key"), "{conflict:?}");
    refused(
        svc.call_keyed(entity_create_as(
            act_as(TARGET),
            "Alice",
            PERSON + 1,
            first_request,
        ))
        .await,
        ErrorCodeWire::IdempotencyConflict,
        "same request id, different entity type",
    );
    refused(
        svc.call_keyed(entity_create_as(
            act_as_for(NAMESPACE, TARGET, OTHER_SUBJECT),
            "Alice",
            PERSON,
            first_request,
        ))
        .await,
        ErrorCodeWire::IdempotencyConflict,
        "same request id, different end user",
    );

    let converged = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", rid())).await,
        "second request with the same name",
    );
    assert_eq!(converged, alice, "the same type and name is one entity");

    let bob = created_entity(
        svc.call_keyed(entity_create(TARGET, "Bob", rid())).await,
        "another name",
    );
    assert_ne!(bob, alice);

    let listed = list_entities(&mut svc, TARGET).await;
    let mut expected = vec![alice, bob];
    expected.sort_unstable();
    assert_eq!(ids_of(&listed), expected, "{listed:?}");
    let listed_alice = listed
        .iter()
        .find(|entity| entity.entity_id == alice)
        .expect("Alice is listed");
    assert_eq!(listed_alice.canonical_name.as_deref(), Some("Alice"));
    assert_eq!(listed_alice.entity_type_id, PERSON);

    let got = get_entity(&mut svc, TARGET, alice).await;
    assert_eq!(got.entity_id, alice);
    assert_eq!(got.entity_type_id, PERSON);
    assert_eq!(
        got.canonical_name.as_deref(),
        Some("Alice"),
        "the name opens under the end user's key"
    );
    assert_eq!(got.merged_into, [0; 16]);
    assert!(got.created_at_unix_nanos.is_some_and(|at| at > 0));

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entity_create_refuses_unknown_types_and_bad_names() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;

    let unknown_type = refused(
        svc.call_keyed(entity_create_as(
            act_as(TARGET),
            "Alice",
            UNKNOWN_TYPE,
            rid(),
        ))
        .await,
        ErrorCodeWire::InvalidArgument,
        "unknown entity type",
    );
    assert!(
        unknown_type.message.contains(&UNKNOWN_TYPE.to_string()),
        "the refusal names the type: {unknown_type:?}"
    );
    for (name, what) in [
        (String::new(), "empty name"),
        ("   ".to_owned(), "blank name"),
        ("a".repeat(257), "name over 256 bytes"),
    ] {
        refused(
            svc.call_keyed(entity_create(TARGET, &name, rid())).await,
            ErrorCodeWire::InvalidArgument,
            what,
        );
    }
    assert!(
        list_entities(&mut svc, TARGET).await.is_empty(),
        "a refused create writes nothing"
    );

    // A refused request id was never recorded, so a valid body may use it.
    let reused = rid();
    refused(
        svc.call_keyed(entity_create_as(
            act_as(TARGET),
            "Carol",
            UNKNOWN_TYPE,
            reused,
        ))
        .await,
        ErrorCodeWire::InvalidArgument,
        "unknown type before reuse",
    );
    refused(
        svc.call_keyed(entity_create(TARGET, "Carol", reused)).await,
        ErrorCodeWire::IdempotencyConflict,
        "reuse of a refused key",
    );
    let carol = created_entity(
        svc.call_keyed(entity_create(TARGET, "Carol", rid())).await,
        "corrected request with a fresh key",
    );

    let longest = "b".repeat(256);
    let boundary = created_entity(
        svc.call_keyed(entity_create(TARGET, &longest, rid())).await,
        "a 256-byte name",
    );
    assert_eq!(
        get_entity(&mut svc, TARGET, boundary)
            .await
            .canonical_name
            .as_deref(),
        Some(longest.as_str())
    );
    let mut expected = vec![carol, boundary];
    expected.sort_unstable();
    assert_eq!(ids_of(&list_entities(&mut svc, TARGET).await), expected);

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entity_is_invisible_from_a_sibling_space() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    create_space(&mut svc, SIBLING).await;

    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", rid())).await,
        "create in the target",
    );

    assert!(list_entities(&mut svc, SIBLING).await.is_empty());
    refused(
        svc.call(entity_get_request(act_as(SIBLING), alice)).await,
        ErrorCodeWire::EntityNotFound,
        "ENTITY_GET of another space's entity",
    );
    let sibling_graph = graph(&mut svc, SIBLING).await;
    assert!(sibling_graph.nodes.is_empty(), "{sibling_graph:?}");
    assert!(sibling_graph.edges.is_empty(), "{sibling_graph:?}");

    // The same name in another space is that space's own entity.
    let sibling_alice = created_entity(
        svc.call_keyed(entity_create(SIBLING, "Alice", rid())).await,
        "create in the sibling",
    );
    assert_ne!(sibling_alice, alice);
    assert_eq!(ids_of(&list_entities(&mut svc, TARGET).await), [alice]);
    assert_eq!(
        ids_of(&list_entities(&mut svc, SIBLING).await),
        [sibling_alice]
    );

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_created_space_offers_its_declared_entity_types() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;

    let types = match svc.call(entity_type_list_request(act_as(TARGET))).await {
        (opcode, ResponseBody::EntityTypeList(frame))
            if opcode == Opcode::EntityTypeListResp.as_u16() =>
        {
            frame.items
        }
        (opcode, body) => panic!("ENTITY_TYPE_LIST: opcode={opcode:#06x} body={body:?}"),
    };
    assert!(
        types.iter().any(|item| item.entity_type_id == PERSON
            && item.type_qname == format!("{NAMESPACE}:Person")),
        "a new space can name a Person: {types:?}"
    );

    drop(svc);
    server.stop().await;
}

// ---------------------------------------------------------------------------
// ENTITY_RESOLVE
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entity_resolve_finds_a_created_entity_by_exact_name_in_its_space_only() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    create_space(&mut svc, SIBLING).await;

    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice Liddell", rid()))
            .await,
        "create",
    );

    for type_hint in [0, PERSON] {
        assert_eq!(
            resolve(&mut svc, TARGET, "Alice Liddell", type_hint).await,
            (ResolutionOutcomeWire::Resolved, alice),
            "exact name, type hint {type_hint}"
        );
        let (outcome, _) = resolve(&mut svc, SIBLING, "Alice Liddell", type_hint).await;
        assert_eq!(
            outcome,
            ResolutionOutcomeWire::NotFound,
            "a sibling space resolves nothing, type hint {type_hint}"
        );
    }
    let (outcome, _) = resolve(&mut svc, TARGET, "Humpty Dumpty", 0).await;
    assert_eq!(outcome, ResolutionOutcomeWire::NotFound);
    assert_eq!(
        ids_of(&list_entities(&mut svc, TARGET).await),
        [alice],
        "a resolve without create writes nothing"
    );

    drop(svc);
    server.stop().await;
}

// ---------------------------------------------------------------------------
// RELATION_CREATE
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn relation_create_cites_evidence_and_every_graph_read_shows_it() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    create_space(&mut svc, SIBLING).await;

    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", rid())).await,
        "Alice",
    );
    let bob = created_entity(
        svc.call_keyed(entity_create(TARGET, "Bob", rid())).await,
        "Bob",
    );
    let memories = encode_many(&mut svc, TARGET, 8).await;

    let one_request = rid();
    let one = created_relation(
        svc.call_keyed(managed_by_create(
            TARGET,
            alice,
            bob,
            &memories[..1],
            one_request,
        ))
        .await,
        "one evidence memory",
    );
    refused(
        svc.call_keyed(managed_by_create(
            TARGET,
            alice,
            bob,
            &memories[..1],
            one_request,
        ))
        .await,
        ErrorCodeWire::IdempotencyConflict,
        "replay",
    );
    refused(
        svc.call_keyed(managed_by_create(
            TARGET,
            alice,
            bob,
            &memories[..2],
            one_request,
        ))
        .await,
        ErrorCodeWire::IdempotencyConflict,
        "same request id, different evidence",
    );
    let eight = created_relation(
        svc.call_keyed(managed_by_create(TARGET, bob, alice, &memories, rid()))
            .await,
        "eight evidence memories",
    );
    assert_ne!(eight, one);

    let got = get_relation(&mut svc, TARGET, one).await;
    assert_eq!(got.identity.relation_id, one);
    assert_eq!(got.identity.relation_type, MANAGED_BY);
    assert_eq!((got.from_entity, got.to_entity), (alice, bob));
    assert_eq!(evidence_ids(&got), sorted(&memories[..1]));
    assert!(got.properties_blob.is_empty());
    assert!(!got.tombstoned);
    assert_eq!(got.superseded_by, [0; 16]);
    let got_eight = get_relation(&mut svc, TARGET, eight).await;
    assert_eq!((got_eight.from_entity, got_eight.to_entity), (bob, alice));
    assert_eq!(evidence_ids(&got_eight), sorted(&memories));

    assert_eq!(
        relation_ids(&relations_from(&mut svc, TARGET, alice).await),
        [one]
    );
    assert_eq!(
        relation_ids(&relations_to(&mut svc, TARGET, bob).await),
        [one]
    );
    assert_eq!(
        relation_ids(&relations_from(&mut svc, TARGET, bob).await),
        [eight]
    );
    assert_eq!(
        relation_ids(&relations_to(&mut svc, TARGET, alice).await),
        [eight]
    );

    let walked = traverse(&mut svc, TARGET, alice).await;
    let steps: Vec<_> = walked
        .paths
        .iter()
        .flat_map(|path| path.steps.iter())
        .map(|step| {
            let RelationIdentity::Typed(identity) = &step.identity else {
                panic!("expected typed step, got {step:?}");
            };
            (
                identity.relation_id,
                step.from,
                step.to,
                identity.relation_type.clone(),
            )
        })
        .collect();
    assert_eq!(
        steps,
        [(one, alice, bob, MANAGED_BY.to_owned())],
        "{walked:?}"
    );

    let fetched = graph(&mut svc, TARGET).await;
    let mut expected_nodes = vec![(alice, "Alice".to_owned()), (bob, "Bob".to_owned())];
    expected_nodes.sort();
    assert_eq!(entity_nodes(&fetched), expected_nodes, "{fetched:?}");
    let mut expected_edges = vec![(alice, bob), (bob, alice)];
    expected_edges.sort();
    assert_eq!(relation_edges(&fetched), expected_edges, "{fetched:?}");

    // A sibling space holds none of it.
    sees_nothing(
        svc.call(relation_get_request(act_as(SIBLING), one)).await,
        "RELATION_GET of another space's relation",
    );
    sees_nothing(
        svc.call(relation_list_from_request(act_as(SIBLING), alice))
            .await,
        "RELATION_LIST_FROM in the sibling",
    );
    sees_nothing(
        svc.call(relation_list_to_request(act_as(SIBLING), bob))
            .await,
        "RELATION_LIST_TO in the sibling",
    );
    sees_nothing(
        svc.call(relation_traverse_request(act_as(SIBLING), alice))
            .await,
        "RELATION_TRAVERSE in the sibling",
    );
    let sibling_graph = graph(&mut svc, SIBLING).await;
    assert!(sibling_graph.nodes.is_empty(), "{sibling_graph:?}");
    assert!(sibling_graph.edges.is_empty(), "{sibling_graph:?}");

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn relation_create_refuses_bad_evidence_properties_and_endpoints() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    create_space(&mut svc, SIBLING).await;

    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", rid())).await,
        "Alice",
    );
    let bob = created_entity(
        svc.call_keyed(entity_create(TARGET, "Bob", rid())).await,
        "Bob",
    );
    let sibling_carol = created_entity(
        svc.call_keyed(entity_create(SIBLING, "Carol", rid())).await,
        "Carol in the sibling",
    );
    let memories = encode_many(&mut svc, TARGET, 9).await;
    let sibling_memory = encode(&mut svc, SIBLING, "alice met bob in the sibling space").await;
    let forgotten = encode(&mut svc, TARGET, "alice and bob were introduced once").await;
    forget(&mut svc, TARGET, forgotten).await;

    refused(
        svc.call_keyed(relation_create(TARGET, alice, bob, &[], rid()))
            .await,
        ErrorCodeWire::InvalidArgument,
        "no evidence",
    );
    refused(
        svc.call_keyed(relation_create(TARGET, alice, bob, &memories, rid()))
            .await,
        ErrorCodeWire::InvalidArgument,
        "nine evidence memories",
    );
    refused(
        svc.call_keyed(relation_create(
            TARGET,
            alice,
            bob,
            &[memories[0], memories[0]],
            rid(),
        ))
        .await,
        ErrorCodeWire::InvalidArgument,
        "the same evidence memory twice",
    );
    let never_written: u128 = 0xdead_beef;
    evidence_not_found(
        svc.call_keyed(relation_create(
            TARGET,
            alice,
            bob,
            &[sibling_memory],
            rid(),
        ))
        .await,
        sibling_memory,
        "evidence from a sibling space",
    );
    evidence_not_found(
        svc.call_keyed(relation_create(
            TARGET,
            alice,
            bob,
            &[memories[0], sibling_memory],
            rid(),
        ))
        .await,
        sibling_memory,
        "one of two evidence memories from a sibling space",
    );
    evidence_not_found(
        svc.call_keyed(relation_create(TARGET, alice, bob, &[forgotten], rid()))
            .await,
        forgotten,
        "forgotten evidence",
    );
    evidence_not_found(
        svc.call_keyed(relation_create(TARGET, alice, bob, &[never_written], rid()))
            .await,
        never_written,
        "evidence that was never written",
    );

    // A claim's evidence is held to the same rule.
    let mut owner = space_key_connection(&server, TARGET).await;
    for (memory, what) in [
        (sibling_memory, "claim evidence from a sibling space"),
        (forgotten, "forgotten claim evidence"),
        (never_written, "claim evidence that was never written"),
    ] {
        evidence_not_found(
            owner
                .call(RequestBody::StatementCreate(claim_request(
                    alice, memory, "tea",
                )))
                .await,
            memory,
            what,
        );
    }
    drop(owner);

    let with_properties = rid();
    let mut properties = relation_body(TARGET, alice, bob, &memories[..1]);
    properties.properties_blob = b"{\"since\":2020}".to_vec();
    let refusal = refused(
        svc.call_keyed((with_properties, RequestBody::RelationCreate(properties)))
            .await,
        ErrorCodeWire::ExactSpaceUnsupported,
        "a properties blob",
    );
    assert_eq!(
        refusal.message,
        "invalid request: RELATION_CREATE properties are not supported on an exact space"
    );

    refused(
        svc.call_keyed(relation_create(TARGET, alice, rid(), &memories[..1], rid()))
            .await,
        ErrorCodeWire::EntityNotFound,
        "an unknown target entity",
    );
    refused(
        svc.call_keyed(relation_create(TARGET, rid(), bob, &memories[..1], rid()))
            .await,
        ErrorCodeWire::EntityNotFound,
        "an unknown source entity",
    );
    refused(
        svc.call_keyed(relation_create(
            TARGET,
            alice,
            sibling_carol,
            &memories[..1],
            rid(),
        ))
        .await,
        ErrorCodeWire::EntityNotFound,
        "an endpoint from a sibling space",
    );

    assert!(relations_from(&mut svc, TARGET, alice).await.is_empty());
    assert!(relations_to(&mut svc, TARGET, bob).await.is_empty());
    assert!(
        relation_edges(&graph(&mut svc, TARGET).await).is_empty(),
        "a refused relation writes nothing"
    );

    refused(
        svc.call_keyed(relation_create(
            TARGET,
            alice,
            bob,
            &memories[..1],
            with_properties,
        ))
        .await,
        ErrorCodeWire::IdempotencyConflict,
        "reuse of a refused key",
    );
    let created = created_relation(
        svc.call_keyed(relation_create(TARGET, alice, bob, &memories[..1], rid()))
            .await,
        "corrected request with a fresh key",
    );
    assert_eq!(
        relation_ids(&relations_from(&mut svc, TARGET, alice).await),
        [created]
    );

    drop(svc);
    server.stop().await;
}

// ---------------------------------------------------------------------------
// Refused edits
// ---------------------------------------------------------------------------

/// Everything a graph edit could touch, read back.
#[derive(Debug, PartialEq)]
struct GraphState {
    alice: EntityView,
    bob: EntityView,
    entities: Vec<EntityView>,
    relation: TypedRelationView,
    outgoing: Vec<RelationView>,
    graph: GraphFetchResponseFrame,
    statement: StatementGetResponse,
}

async fn graph_state(
    svc: &mut Client,
    owner: &mut Client,
    alice: [u8; 16],
    bob: [u8; 16],
    relation: [u8; 16],
    statement: [u8; 16],
) -> GraphState {
    let statement = match owner
        .call(RequestBody::StatementGet(StatementGetRequest {
            statement_id: statement,
            follow_supersession: false,
            act_as: None,
        }))
        .await
    {
        (opcode, ResponseBody::StatementGet(got))
            if opcode == Opcode::StatementGetResp.as_u16() =>
        {
            got
        }
        (opcode, body) => panic!("STATEMENT_GET: opcode={opcode:#06x} body={body:?}"),
    };
    GraphState {
        alice: get_entity(svc, TARGET, alice).await,
        bob: get_entity(svc, TARGET, bob).await,
        entities: list_entities(svc, TARGET).await,
        relation: get_relation(svc, TARGET, relation).await,
        outgoing: relations_from(svc, TARGET, alice).await,
        graph: graph(svc, TARGET).await,
        statement,
    }
}

/// A service key acting for a space commits every entity and relation edit
/// in that space, and leaves what the edits do not name as it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn graph_edits_acting_for_a_space_commit_in_that_space() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    let mut owner = space_key_connection(&server, TARGET).await;

    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", rid())).await,
        "Alice",
    );
    let bob = created_entity(
        svc.call_keyed(entity_create(TARGET, "Bob", rid())).await,
        "Bob",
    );
    let memory = encode(&mut svc, TARGET, "alice likes green tea").await;
    let relation = created_relation(
        svc.call_keyed(relation_create(TARGET, alice, bob, &[memory], rid()))
            .await,
        "relation",
    );
    let statement = match owner
        .call(RequestBody::StatementCreate(claim_request(
            alice,
            memory,
            "green tea",
        )))
        .await
    {
        (opcode, ResponseBody::StatementCreate(created))
            if opcode == Opcode::StatementCreateResp.as_u16() =>
        {
            created.statement_id
        }
        (opcode, body) => panic!("STATEMENT_CREATE: opcode={opcode:#06x} body={body:?}"),
    };

    let carol = created_entity(
        svc.call_keyed(entity_create(TARGET, "Carol", rid())).await,
        "Carol",
    );
    let before = graph_state(&mut svc, &mut owner, alice, bob, relation, statement).await;
    assert_eq!(before.alice.canonical_name.as_deref(), Some("Alice"));

    let mut replacement = relation_body(TARGET, alice, bob, &[memory]);
    replacement.confidence = 0.5;
    let edits: Vec<(&str, RequestBody)> = vec![
        (
            "ENTITY_UPDATE",
            RequestBody::EntityUpdate(EntityUpdateRequest {
                entity_id: alice,
                canonical_name: "Alice Updated".into(),
                aliases: Vec::new(),
                attributes_blob: Vec::new(),
                act_as: act_as(TARGET),
            }),
        ),
        (
            "ENTITY_RENAME",
            RequestBody::EntityRename(EntityRenameRequest {
                entity_id: alice,
                new_canonical_name: "Alicia".into(),

                act_as: act_as(TARGET),
            }),
        ),
        (
            "RELATION_SUPERSEDE",
            RequestBody::RelationSupersede(RelationSupersedeRequest {
                old_relation_id: relation,
                new_relation: replacement,
                act_as: act_as(TARGET),
            }),
        ),
        (
            "ENTITY_MERGE",
            RequestBody::EntityMerge(EntityMergeRequest {
                survivor: alice,
                merged: carol,
                confidence: 1.0,
                reason: "the same person".into(),
                act_as: act_as(TARGET),
            }),
        ),
        (
            "ENTITY_UNMERGE",
            RequestBody::EntityUnmerge(EntityUnmergeRequest {
                merged_entity: carol,
                act_as: act_as(TARGET),
            }),
        ),
        (
            "ENTITY_TOMBSTONE",
            RequestBody::EntityTombstone(EntityTombstoneRequest {
                entity_id: carol,
                reason: "no longer relevant".into(),
                act_as: act_as(TARGET),
            }),
        ),
        (
            "RELATION_TOMBSTONE",
            RequestBody::RelationTombstone(RelationTombstoneRequest {
                relation_id: relation,
                reason: 2,
                reason_message: "no longer true".into(),
                act_as: act_as(TARGET),
            }),
        ),
    ];

    for (operation, request) in edits {
        let (opcode, body) = svc.call(request).await;
        assert!(
            !matches!(body, ResponseBody::Error(_)),
            "{operation} acting for the space commits: opcode={opcode:#06x} body={body:?}"
        );
    }

    let after = graph_state(&mut svc, &mut owner, alice, bob, relation, statement).await;
    for spelling in ["Alice Updated", "Alicia"] {
        assert!(
            after.alice.aliases.iter().any(|alias| alias == spelling),
            "{spelling} is an alias: {:?}",
            after.alice
        );
    }
    assert_ne!(
        after.relation.superseded_by, [0; 16],
        "{:?}",
        after.relation
    );
    assert!(after.relation.tombstoned, "{:?}", after.relation);
    assert_eq!(after.bob, before.bob);
    assert_eq!(after.statement, before.statement);

    drop((svc, owner));
    server.stop().await;
}

// ---------------------------------------------------------------------------
// Never-created spaces
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn graph_operations_on_a_never_created_space_answer_space_not_found() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    let memory = encode(&mut svc, TARGET, "alice met bob").await;
    let (alice, bob, relation) = (rid(), rid(), rid());

    let scopes = [
        ("an uncreated space", NAMESPACE, UNCREATED),
        ("a never-created namespace", NEVER_CREATED_NAMESPACE, TARGET),
    ];
    for (scope, namespace, space) in scopes {
        let who = || act_as_for(namespace, space, SUBJECT);
        let encode_refusal = match svc
            .call(RequestBody::Encode(EncodeRequest {
                source_context: None,
                text: "no generation holds this".into(),
                session_id: 0,
                txn_id: None,
                act_as: who(),
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }))
            .await
        {
            (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => error,
            (opcode, body) => panic!("ENCODE in {scope}: opcode={opcode:#06x} body={body:?}"),
        };
        assert!(
            encode_refusal.message.starts_with("space not found"),
            "ENCODE in {scope}: {encode_refusal:?}"
        );
        let mut relation_write = relation_body(space, alice, bob, &[memory]);
        relation_write.act_as = who();
        let operations: Vec<(&str, RequestBody)> = vec![
            ("ENTITY_GET", entity_get_request(who(), alice)),
            ("ENTITY_LIST", entity_list_request(who())),
            ("ENTITY_TYPE_LIST", entity_type_list_request(who())),
            ("ENTITY_RESOLVE", entity_resolve_request(who(), "Alice", 0)),
            ("GRAPH_FETCH", graph_fetch_request(who())),
            ("RELATION_GET", relation_get_request(who(), relation)),
            (
                "RELATION_LIST_FROM",
                relation_list_from_request(who(), alice),
            ),
            ("RELATION_LIST_TO", relation_list_to_request(who(), bob)),
            ("RELATION_TRAVERSE", relation_traverse_request(who(), alice)),
            (
                "ENTITY_CREATE",
                entity_create_as(who(), "Alice", PERSON, rid()).1,
            ),
            (
                "RELATION_CREATE",
                RequestBody::RelationCreate(relation_write),
            ),
        ];
        for (operation, request) in operations {
            space_not_found(
                svc.call(request).await,
                &encode_refusal,
                &format!("{operation} in {scope}"),
            );
        }
    }
    let untouched = graph(&mut svc, TARGET).await;
    assert!(
        untouched.nodes.is_empty() && untouched.edges.is_empty(),
        "the created space is unchanged: {untouched:?}"
    );

    drop(svc);
    server.stop().await;
    assert_eq!(
        registry_lookup(data_dir.path(), NEVER_CREATED_NAMESPACE),
        None,
        "a graph operation must not intern the namespace"
    );
    assert!(
        catalog_entry(data_dir.path(), NEVER_CREATED_NAMESPACE).is_none(),
        "a graph operation must not record a namespace address"
    );
}

// ---------------------------------------------------------------------------
// Restart
// ---------------------------------------------------------------------------

/// What a reader sees of the written graph.
#[derive(Debug, PartialEq)]
struct Written {
    alice: EntityView,
    bob: EntityView,
    entities: Vec<EntityView>,
    relation: TypedRelationView,
    outgoing: Vec<RelationView>,
    incoming: Vec<RelationView>,
    traversal: RelationTraverseResponseFrame,
    graph: GraphFetchResponseFrame,
}

async fn read_written(
    svc: &mut Client,
    alice: [u8; 16],
    bob: [u8; 16],
    relation: [u8; 16],
) -> Written {
    Written {
        alice: get_entity(svc, TARGET, alice).await,
        bob: get_entity(svc, TARGET, bob).await,
        entities: list_entities(svc, TARGET).await,
        relation: get_relation(svc, TARGET, relation).await,
        outgoing: relations_from(svc, TARGET, alice).await,
        incoming: relations_to(svc, TARGET, bob).await,
        traversal: traverse(svc, TARGET, alice).await,
        graph: graph(svc, TARGET).await,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entities_and_relations_survive_a_restart() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    let alice_request = rid();
    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", alice_request))
            .await,
        "Alice",
    );
    let bob = created_entity(
        svc.call_keyed(entity_create(TARGET, "Bob", rid())).await,
        "Bob",
    );
    let memories = encode_many(&mut svc, TARGET, 2).await;
    let relation_request = rid();
    let mut request = relation_body(TARGET, alice, bob, &memories);
    request.relation_type = "coordinated with".into();
    request.definition = Some("organized joint work with a partner".into());
    let request = RequestBody::RelationCreate(request);
    let relation = created_relation(
        svc.call_keyed((relation_request, request.clone())).await,
        "open relation",
    );
    let before = read_written(&mut svc, alice, bob, relation).await;
    assert_eq!(before.alice.canonical_name.as_deref(), Some("Alice"));
    assert_eq!(before.bob.canonical_name.as_deref(), Some("Bob"));
    assert_eq!(relation_ids(&before.outgoing), [relation]);
    let label = before
        .relation
        .identity
        .open_label
        .as_ref()
        .expect("open relation label");
    assert_eq!(label.text, "coordinated with");
    assert_eq!(label.definition, "organized joint work with a partner");
    drop(svc);
    server.stop().await;

    for round in 1..=2 {
        let server = start_with_real_keystore(data_dir.path()).await;
        let mut svc = service_connection(&server).await;
        assert_eq!(
            read_written(&mut svc, alice, bob, relation).await,
            before,
            "restart {round} reads the same graph"
        );
        drop(svc);
        server.stop().await;
    }

    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    refused(
        svc.call_keyed(entity_create(TARGET, "Alice", alice_request))
            .await,
        ErrorCodeWire::IdempotencyConflict,
        "entity replay after restart",
    );
    refused(
        svc.call_keyed(entity_create(TARGET, "Alicia", alice_request))
            .await,
        ErrorCodeWire::IdempotencyConflict,
        "a recorded request id with another name after restart",
    );
    refused(
        svc.call_keyed((relation_request, request)).await,
        ErrorCodeWire::IdempotencyConflict,
        "open relation replay after restart",
    );
    assert_eq!(
        read_written(&mut svc, alice, bob, relation).await,
        before,
        "replays after a restart write nothing new"
    );
    assert_eq!(
        created_entity(
            svc.call_keyed(entity_create(TARGET, "Alice", rid())).await,
            "same name after restart",
        ),
        alice,
        "a name recorded before the restart still converges"
    );
    assert_eq!(
        ids_of(&list_entities(&mut svc, TARGET).await),
        ids_of(&before.entities)
    );

    drop(svc);
    server.stop().await;
}
