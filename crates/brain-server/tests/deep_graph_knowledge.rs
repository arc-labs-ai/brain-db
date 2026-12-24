//! Exact-space RELATION_CREATE endpoint guarantees, proved by reading the
//! graph back after every write.
//!
//! An authored relation joins two distinct, live, unmerged entities of the
//! caller's space:
//!
//! - a relation whose two endpoints are the same entity is an invalid
//!   argument; nothing is written, the request's receipt records the refusal,
//!   and a second send under the same idempotency key is refused without
//!   writing anything either;
//! - a relation naming an entity merged into another, or a tombstoned entity,
//!   as either endpoint is refused `EntityNotFound`, and no relation lists
//!   under either entity, the survivor, the traversal or the graph page;
//! - a relation between two distinct live entities is one relation, listed
//!   from its source and to its target only, walked by a traversal and shown
//!   as one graph edge.
//!
//! The caller is a service principal acting for an end user of the space
//! through `act_as`, as the hosted gateway writes a tenant's graph. The wire
//! plumbing mirrors `space_graph_writes.rs`.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, ReceiptLookupRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::receipt_lookup::{ReceiptLookupBy, ReceiptLookupResponse};
use brain_protocol::receipt::{Receipt, ReceiptOutcome};
use brain_protocol::{
    ActAs, EntityCreateRequest, EntityGetRequest, EntityMergeRequest, EntityTombstoneRequest,
    EntityView, ErrorCodeWire, ErrorResponse, EvidenceRefWire, Frame, GraphFetchRequest,
    GraphFetchResponseFrame, RelationCreateRequest, RelationGetRequest, RelationListFromRequest,
    RelationListToRequest, RelationTraverseRequest, RelationTraverseResponseFrame, RelationView,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

/// The support harness reaches the server config through the crate root.
use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_deep_graph";
const TARGET: &str = "space-target";
const SUBJECT: &str = "user-alice";
/// `Person`'s id in the first fixture space a fresh store creates.
const PERSON: u32 = 1;
/// The user-declared directed relation type every fixture space declares.
const MANAGED_BY: &str = "tenant_deep_graph:managed_by";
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
        client_id: "deep-graph-knowledge-tester".into(),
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

    async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        self.call_with_key(req, None).await
    }

    async fn call_keyed(&mut self, (key, req): ([u8; 16], RequestBody)) -> (u16, ResponseBody) {
        self.call_with_key(req, Some(key)).await
    }

    /// Sends `req`; while the space owner answers Overloaded the same request
    /// is resent on a fresh stream after `retry_after_ms`.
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

fn act_as(space: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: NAMESPACE.to_owned(),
        space: space.to_owned(),
        subject: SUBJECT.to_owned(),
        grant: bits::STANDARD_SPACE,
    })
}

async fn service_connection(server: &support_harness::Server) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        rid(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![NAMESPACE.to_owned()],
    );
    Client::connect(server, &token).await
}

/// Creates `space` and declares `Person` and the directed `managed_by`.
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
                schema_document: format!(
                    "namespace {NAMESPACE}\ndefine entity_type Person {{}}\ndefine relation_type managed_by {{ from: Person to: Person cardinality: many-to-many }}"
                ),
                dry_run: false,
                act_as: Some(identity),
                scope: brain_protocol::SchemaScope::Space,
            }),
        ))
        .await;
    assert!(
        matches!(&response, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "fixture schema upload failed: {response:?}"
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

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

fn entity_create(space: &str, name: &str, request_id: [u8; 16]) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON,
            canonical_name: name.into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: act_as(space),
        }),
    )
}

fn evidence(memories: &[u128]) -> EvidenceRefWire {
    EvidenceRefWire::Inline(
        memories
            .iter()
            .map(|id| brain_core::MemoryId::from_raw(*id).to_be_bytes())
            .collect(),
    )
}

/// RELATION_CREATE of the directed `managed_by` from `from` to `to`.
fn managed_by_create(
    space: &str,
    from: [u8; 16],
    to: [u8; 16],
    memories: &[u128],
    request_id: [u8; 16],
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::RelationCreate(RelationCreateRequest {
            relation_type: MANAGED_BY.into(),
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
        }),
    )
}

fn relation_list_from_request(from_entity: [u8; 16]) -> RequestBody {
    RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: true,
        include_tombstoned: true,
        limit: 100,
        cursor: Vec::new(),
        act_as: act_as(TARGET),
    })
}

fn relation_list_to_request(to_entity: [u8; 16]) -> RequestBody {
    RequestBody::RelationListTo(RelationListToRequest {
        to_entity,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: true,
        include_tombstoned: true,
        limit: 100,
        cursor: Vec::new(),
        act_as: act_as(TARGET),
    })
}

fn relation_traverse_request(start_entity: [u8; 16]) -> RequestBody {
    RequestBody::RelationTraverse(RelationTraverseRequest {
        start_entity,
        relation_types: Vec::new(),
        direction: 0,
        max_depth: 1,
        max_nodes: 100,
        labels: Vec::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: true,
        include_qualified: true,
        act_as: act_as(TARGET),
    })
}

// ---------------------------------------------------------------------------
// Answers and read-backs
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

/// Any error answer; the relation was not created.
fn not_created(response: (u16, ResponseBody), what: &str) -> ErrorResponse {
    match response {
        (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => error,
        (opcode, body) => {
            panic!("{what}: expected no relation, got opcode={opcode:#06x} body={body:?}")
        }
    }
}

async fn get_entity(client: &mut Client, entity_id: [u8; 16]) -> EntityView {
    match client
        .call(RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: act_as(TARGET),
        }))
        .await
    {
        (opcode, ResponseBody::EntityGet(got)) if opcode == Opcode::EntityGetResp.as_u16() => {
            got.entity
        }
        (opcode, body) => panic!("ENTITY_GET: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn get_relation(client: &mut Client, relation_id: [u8; 16]) -> RelationView {
    match client
        .call(RequestBody::RelationGet(RelationGetRequest {
            relation_id,
            follow_supersession: false,
            act_as: act_as(TARGET),
        }))
        .await
    {
        (opcode, ResponseBody::RelationGet(got)) if opcode == Opcode::RelationGetResp.as_u16() => {
            got.relation
        }
        (opcode, body) => panic!("RELATION_GET: opcode={opcode:#06x} body={body:?}"),
    }
}

/// Relation ids listed from `entity`, superseded and tombstoned included. A
/// refusal (an entity that no longer reads as itself) lists nothing.
async fn listed_from(client: &mut Client, entity: [u8; 16]) -> Vec<[u8; 16]> {
    match client.call(relation_list_from_request(entity)).await {
        (opcode, ResponseBody::RelationListFrom(page))
            if opcode == Opcode::RelationListFromResp.as_u16() =>
        {
            assert!(page.is_final);
            relation_ids(&page.items)
        }
        (opcode, ResponseBody::Error(_)) if opcode == Opcode::Error.as_u16() => Vec::new(),
        (opcode, body) => panic!("RELATION_LIST_FROM: opcode={opcode:#06x} body={body:?}"),
    }
}

/// Relation ids listed to `entity`, superseded and tombstoned included.
async fn listed_to(client: &mut Client, entity: [u8; 16]) -> Vec<[u8; 16]> {
    match client.call(relation_list_to_request(entity)).await {
        (opcode, ResponseBody::RelationListTo(page))
            if opcode == Opcode::RelationListToResp.as_u16() =>
        {
            assert!(page.is_final);
            relation_ids(&page.items)
        }
        (opcode, ResponseBody::Error(_)) if opcode == Opcode::Error.as_u16() => Vec::new(),
        (opcode, body) => panic!("RELATION_LIST_TO: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn traverse(client: &mut Client, start: [u8; 16]) -> RelationTraverseResponseFrame {
    match client.call(relation_traverse_request(start)).await {
        (opcode, ResponseBody::RelationTraverse(frame))
            if opcode == Opcode::RelationTraverseResp.as_u16() =>
        {
            frame
        }
        (opcode, body) => panic!("RELATION_TRAVERSE: opcode={opcode:#06x} body={body:?}"),
    }
}

/// The `(relation id, from, to)` of every step a traversal walked.
fn walked_steps(frame: &RelationTraverseResponseFrame) -> Vec<([u8; 16], [u8; 16], [u8; 16])> {
    frame
        .paths
        .iter()
        .flat_map(|path| path.steps.iter())
        .map(|step| (step.identity.relation_id, step.from, step.to))
        .collect()
}

async fn graph(client: &mut Client) -> GraphFetchResponseFrame {
    match client
        .call(RequestBody::GraphFetch(GraphFetchRequest {
            limit: 100,
            cursor: Vec::new(),
            include_statements: false,
            include_memories: false,
            include_memory_edges: false,
            include_tombstoned: true,
            validity: brain_protocol::ValidityFilterWire::Any,
            act_as: act_as(TARGET),
        }))
        .await
    {
        (opcode, ResponseBody::GraphFetch(frame)) if opcode == Opcode::GraphFetchResp.as_u16() => {
            assert!(frame.is_final);
            frame
        }
        (opcode, body) => panic!("GRAPH_FETCH: opcode={opcode:#06x} body={body:?}"),
    }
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

fn relation_ids(relations: &[RelationView]) -> Vec<[u8; 16]> {
    let mut ids: Vec<_> = relations
        .iter()
        .map(|row| row.identity.relation_id)
        .collect();
    ids.sort_unstable();
    ids
}

/// The receipt the space's ledger holds for idempotency key `key`.
async fn receipt_of(client: &mut Client, key: [u8; 16]) -> Receipt {
    match client
        .call(RequestBody::ReceiptLookup(ReceiptLookupRequest {
            by: ReceiptLookupBy::IdempotencyKey(key),
            act_as: act_as(TARGET),
        }))
        .await
    {
        (_, ResponseBody::ReceiptLookup(ReceiptLookupResponse::Found { receipt })) => *receipt,
        (opcode, body) => panic!("RECEIPT_LOOKUP: opcode={opcode:#06x} body={body:?}"),
    }
}

/// No relation lists from or to any of `entities`, no traversal from them
/// walks a step, and the graph page holds no relation edge.
async fn assert_no_relation_touches(client: &mut Client, entities: &[[u8; 16]], what: &str) {
    for &entity in entities {
        assert!(
            listed_from(client, entity).await.is_empty(),
            "{what}: a relation lists from {entity:?}"
        );
        assert!(
            listed_to(client, entity).await.is_empty(),
            "{what}: a relation lists to {entity:?}"
        );
    }
    let fetched = graph(client).await;
    assert!(
        relation_edges(&fetched).is_empty(),
        "{what}: the graph holds a relation edge: {fetched:?}"
    );
}

/// A started server with one created space, its service connection, two
/// live entities and one evidence memory.
struct Fixture {
    server: support_harness::Server,
    svc: Client,
    alice: [u8; 16],
    bob: [u8; 16],
    memory: u128,
    _data_dir: tempfile::TempDir,
}

async fn fixture() -> Fixture {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    let alice = created_entity(
        svc.call_keyed(entity_create(TARGET, "Alice", rid())).await,
        "Alice",
    );
    let bob = created_entity(
        svc.call_keyed(entity_create(TARGET, "Bob", rid())).await,
        "Bob",
    );
    let memory = encode(
        &mut svc,
        TARGET,
        "alice reports to bob on the platform team",
    )
    .await;
    assert_no_relation_touches(&mut svc, &[alice, bob], "a fresh space").await;
    Fixture {
        server,
        svc,
        alice,
        bob,
        memory,
        _data_dir: data_dir,
    }
}

impl Fixture {
    async fn stop(self) {
        drop(self.svc);
        self.server.stop().await;
    }
}

// ---------------------------------------------------------------------------
// Distinct endpoints: the harness writes and reads one relation
// ---------------------------------------------------------------------------

mod distinct_endpoints {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_relation_between_two_live_entities_reads_back_from_both_endpoints_only() {
        let mut fx = fixture().await;
        let (alice, bob, memory) = (fx.alice, fx.bob, fx.memory);

        let relation = created_relation(
            fx.svc
                .call_keyed(managed_by_create(TARGET, alice, bob, &[memory], rid()))
                .await,
            "alice managed_by bob",
        );

        let got = get_relation(&mut fx.svc, relation).await;
        assert_eq!(got.identity.relation_id, relation);
        assert_eq!(got.identity.relation_type, MANAGED_BY);
        assert_eq!((got.from_entity, got.to_entity), (alice, bob));
        assert!(!got.tombstoned);

        assert_eq!(listed_from(&mut fx.svc, alice).await, [relation]);
        assert_eq!(listed_to(&mut fx.svc, bob).await, [relation]);
        assert!(listed_from(&mut fx.svc, bob).await.is_empty(), "directed");
        assert!(listed_to(&mut fx.svc, alice).await.is_empty(), "directed");

        let walked = traverse(&mut fx.svc, alice).await;
        assert_eq!(
            walked_steps(&walked),
            [(relation, alice, bob)],
            "{walked:?}"
        );
        let fetched = graph(&mut fx.svc).await;
        assert_eq!(relation_edges(&fetched), [(alice, bob)], "{fetched:?}");

        fx.stop().await;
    }
}

// ---------------------------------------------------------------------------
// Self relations: from == to is refused and writes nothing
// ---------------------------------------------------------------------------

mod self_relation {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_self_relation_is_refused_invalid_argument_and_its_receipt_records_the_refusal() {
        let mut fx = fixture().await;
        let (alice, bob, memory) = (fx.alice, fx.bob, fx.memory);

        let key = rid();
        refused(
            fx.svc
                .call_keyed(managed_by_create(TARGET, alice, alice, &[memory], key))
                .await,
            ErrorCodeWire::InvalidArgument,
            "alice managed_by alice",
        );
        let receipt = receipt_of(&mut fx.svc, key).await;
        assert_eq!(receipt.op, Opcode::RelationCreateReq.as_u16());
        assert_eq!(
            receipt.outcome,
            ReceiptOutcome::Refused {
                code: ErrorCodeWire::InvalidArgument as u16
            },
            "the receipt records a refusal, not a failure: {receipt:?}"
        );
        assert_no_relation_touches(&mut fx.svc, &[alice, bob], "after a self relation").await;
        assert!(
            walked_steps(&traverse(&mut fx.svc, alice).await).is_empty(),
            "no step walks from alice"
        );

        // The same content under a fresh key is the same refusal.
        refused(
            fx.svc
                .call_keyed(managed_by_create(TARGET, alice, alice, &[memory], rid()))
                .await,
            ErrorCodeWire::InvalidArgument,
            "alice managed_by alice, fresh key",
        );
        assert_no_relation_touches(&mut fx.svc, &[alice, bob], "after a second self relation")
            .await;

        fx.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn resending_a_self_relation_under_its_key_is_refused_and_writes_nothing() {
        let mut fx = fixture().await;
        let (alice, bob, memory) = (fx.alice, fx.bob, fx.memory);

        let key = rid();
        not_created(
            fx.svc
                .call_keyed(managed_by_create(TARGET, alice, alice, &[memory], key))
                .await,
            "alice managed_by alice",
        );
        assert_no_relation_touches(&mut fx.svc, &[alice, bob], "after the first send").await;
        let first = receipt_of(&mut fx.svc, key).await;
        assert_ne!(first.outcome, ReceiptOutcome::Ok, "{first:?}");

        refused(
            fx.svc
                .call_keyed(managed_by_create(TARGET, alice, alice, &[memory], key))
                .await,
            ErrorCodeWire::IdempotencyConflict,
            "the same request under the same key",
        );
        assert_no_relation_touches(&mut fx.svc, &[alice, bob], "after the resend").await;
        assert!(
            walked_steps(&traverse(&mut fx.svc, alice).await).is_empty(),
            "no step walks from alice"
        );
        let after = receipt_of(&mut fx.svc, key).await;
        assert_eq!(
            (after.server_request_id, after.outcome),
            (first.server_request_id, first.outcome),
            "the resend leaves the original receipt"
        );

        // The space still writes: a distinct pair commits one relation.
        let relation = created_relation(
            fx.svc
                .call_keyed(managed_by_create(TARGET, alice, bob, &[memory], rid()))
                .await,
            "alice managed_by bob",
        );
        assert_eq!(listed_from(&mut fx.svc, alice).await, [relation]);
        assert_eq!(listed_to(&mut fx.svc, bob).await, [relation]);
        assert!(listed_to(&mut fx.svc, alice).await.is_empty());

        fx.stop().await;
    }
}

// ---------------------------------------------------------------------------
// Retired endpoints: merged and tombstoned entities are not found
// ---------------------------------------------------------------------------

mod retired_endpoints {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_relation_naming_a_merged_entity_is_refused_entity_not_found() {
        let mut fx = fixture().await;
        let (alice, bob, memory) = (fx.alice, fx.bob, fx.memory);
        let carol = created_entity(
            fx.svc
                .call_keyed(entity_create(TARGET, "Carol", rid()))
                .await,
            "Carol",
        );

        let (opcode, body) = fx
            .svc
            .call(RequestBody::EntityMerge(EntityMergeRequest {
                survivor: alice,
                merged: carol,
                confidence: 1.0,
                reason: "the same person".into(),
                act_as: act_as(TARGET),
            }))
            .await;
        assert!(
            matches!(body, ResponseBody::EntityMerge(_)),
            "ENTITY_MERGE: opcode={opcode:#06x} body={body:?}"
        );
        assert_eq!(
            get_entity(&mut fx.svc, alice).await.merged_into,
            [0; 16],
            "the survivor is not merged"
        );

        refused(
            fx.svc
                .call_keyed(managed_by_create(TARGET, carol, bob, &[memory], rid()))
                .await,
            ErrorCodeWire::EntityNotFound,
            "a merged source",
        );
        refused(
            fx.svc
                .call_keyed(managed_by_create(TARGET, bob, carol, &[memory], rid()))
                .await,
            ErrorCodeWire::EntityNotFound,
            "a merged target",
        );
        assert_no_relation_touches(
            &mut fx.svc,
            &[alice, bob, carol],
            "after relations naming a merged entity",
        )
        .await;
        for start in [alice, bob] {
            assert!(
                walked_steps(&traverse(&mut fx.svc, start).await).is_empty(),
                "no step walks from {start:?}"
            );
        }

        fx.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_relation_naming_a_tombstoned_entity_is_refused_entity_not_found() {
        let mut fx = fixture().await;
        let (alice, bob, memory) = (fx.alice, fx.bob, fx.memory);
        let carol = created_entity(
            fx.svc
                .call_keyed(entity_create(TARGET, "Carol", rid()))
                .await,
            "Carol",
        );

        let (opcode, body) = fx
            .svc
            .call(RequestBody::EntityTombstone(EntityTombstoneRequest {
                entity_id: carol,
                reason: "no longer relevant".into(),
                act_as: act_as(TARGET),
            }))
            .await;
        let ResponseBody::EntityTombstone(tombstoned) = body else {
            panic!("ENTITY_TOMBSTONE: opcode={opcode:#06x} body={body:?}");
        };
        assert_ne!(tombstoned.tombstoned_at_unix_nanos, 0);

        refused(
            fx.svc
                .call_keyed(managed_by_create(TARGET, carol, bob, &[memory], rid()))
                .await,
            ErrorCodeWire::EntityNotFound,
            "a tombstoned source",
        );
        refused(
            fx.svc
                .call_keyed(managed_by_create(TARGET, alice, carol, &[memory], rid()))
                .await,
            ErrorCodeWire::EntityNotFound,
            "a tombstoned target",
        );
        assert_no_relation_touches(
            &mut fx.svc,
            &[alice, bob, carol],
            "after relations naming a tombstoned entity",
        )
        .await;
        for start in [alice, bob] {
            assert!(
                walked_steps(&traverse(&mut fx.svc, start).await).is_empty(),
                "no step walks from {start:?}"
            );
        }

        fx.stop().await;
    }
}
