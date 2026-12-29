//! Graph and claim writes as the hosted gateway sends them to an exact space.
//!
//! The gateway holds one service principal and writes every tenant's space
//! through `act_as`, naming the end user when the request carries one. A
//! claim or graph write whose `act_as` names the space the request is
//! authenticated for is stored there; an `act_as` the connection may not use
//! is refused before anything is written. An entity created with no end user
//! is the tenant's own name: it carries no mention of anyone, and its aliases
//! are kept with it.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    ActAs, EntityCreateRequest, EntityGetRequest, EntityListRequest, EntityResolveRequest,
    EntityView, ErrorCodeWire, ErrorResponse, EvidenceRefWire, Frame, ResolutionOutcomeWire,
    StatementCreateRequest, StatementGetRequest, StatementKindWire, StatementObjectWire,
    StatementValueWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_gateway_writes";
/// A namespace the service principal may not act for.
const FOREIGN_NAMESPACE: &str = "tenant_gateway_foreign";
const TARGET: &str = "space-target";
const SIBLING: &str = "space-sibling";
const SUBJECT: &str = "user-alice";
/// `Person`'s id in the first fixture space a fresh store creates.
const PERSON: u32 = 1;
/// The claim predicate every fixture space declares.
const FACTS: &str =
    "namespace tenant_gateway_writes\ndefine predicate likes { kind: Fact object: Value<text> }\n";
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
        client_id: "space-gateway-writes-tester".into(),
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

    /// Sends `req` and returns its answer, resending it after the answer's
    /// `retry_after_ms` while the space owner answers Overloaded.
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

/// The gateway's selector for a request carrying `X-Brain-Subject`.
fn act_as(space: &str) -> Option<ActAs> {
    act_as_for(NAMESPACE, space, SUBJECT)
}

/// The gateway's selector for a request with no `X-Brain-Subject`.
fn act_as_no_subject(space: &str) -> Option<ActAs> {
    act_as_for(NAMESPACE, space, "")
}

fn space_id(space: &str) -> [u8; 16] {
    *brain_core::SpaceId::derive_from_string(NAMESPACE, space)
        .0
        .as_bytes()
}

/// The gateway's principal: it may act for `NAMESPACE` only.
async fn service_connection(server: &support_harness::Server) -> Client {
    let token = server.mint_with_may_act(
        "svc",
        rid(),
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec![NAMESPACE.to_owned()],
    );
    Client::connect(server, &token).await
}

/// A connection holding one space's own key, which carries no `act_as` grant.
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
                schema_document: format!("namespace {NAMESPACE}\ndefine entity_type Person {{}}"),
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

fn encode_request(act_as: Option<ActAs>, text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 0,
        txn_id: None,
        act_as,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

async fn encode(client: &mut Client, space: &str, text: &str) -> u128 {
    match client.call(encode_request(act_as(space), text)).await {
        (opcode, ResponseBody::Encode(response)) if opcode == Opcode::EncodeResp.as_u16() => {
            response.memory_id
        }
        (opcode, body) => panic!("ENCODE in {space} failed: opcode={opcode} body={body:?}"),
    }
}

fn entity_create(
    act_as: Option<ActAs>,
    name: &str,
    aliases: &[&str],
    request_id: [u8; 16],
) -> ([u8; 16], RequestBody) {
    (
        request_id,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: PERSON,
            canonical_name: name.into(),
            aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as,
        }),
    )
}

fn claim_create(
    act_as: Option<ActAs>,
    subject: [u8; 16],
    evidence_memory: u128,
    text: &str,
) -> RequestBody {
    RequestBody::StatementCreate(StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: "tenant_gateway_writes:likes".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text(text.into())),
        confidence: 0.8,
        evidence: EvidenceRefWire::Inline(vec![
            brain_core::MemoryId::from_raw(evidence_memory).to_be_bytes()
        ]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as,
    })
}

fn claim_get(act_as: Option<ActAs>, statement_id: [u8; 16]) -> RequestBody {
    RequestBody::StatementGet(StatementGetRequest {
        statement_id,
        follow_supersession: false,
        act_as,
    })
}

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

async fn get_entity(client: &mut Client, space: &str, entity_id: [u8; 16]) -> EntityView {
    match client
        .call(RequestBody::EntityGet(EntityGetRequest {
            entity_id,
            act_as: act_as(space),
        }))
        .await
    {
        (opcode, ResponseBody::EntityGet(got)) if opcode == Opcode::EntityGetResp.as_u16() => {
            got.entity
        }
        (opcode, body) => panic!("ENTITY_GET in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn list_entities(client: &mut Client, space: &str) -> Vec<[u8; 16]> {
    let request = RequestBody::EntityList(EntityListRequest {
        entity_type_id: PERSON,
        name_prefix: String::new(),
        kind: String::new(),
        mention_count_min: 0,
        include_tombstoned: false,
        include_merged: false,
        limit: 100,
        cursor: Vec::new(),
        act_as: act_as(space),
    });
    match client.call(request).await {
        (opcode, ResponseBody::EntityList(page)) if opcode == Opcode::EntityListResp.as_u16() => {
            let mut ids: Vec<[u8; 16]> = page
                .items
                .into_iter()
                .map(|item| item.entity.entity_id)
                .collect();
            ids.sort_unstable();
            ids
        }
        (opcode, body) => panic!("ENTITY_LIST in {space}: opcode={opcode:#06x} body={body:?}"),
    }
}

async fn resolve(
    client: &mut Client,
    space: &str,
    name: &str,
) -> (ResolutionOutcomeWire, [u8; 16]) {
    let request = RequestBody::EntityResolve(EntityResolveRequest {
        candidate_name: name.into(),
        resolution_context: String::new(),
        entity_type_hint: PERSON,
        allow_create: false,
        act_as: act_as(space),
    });
    match client.call(request).await {
        (opcode, ResponseBody::EntityResolve(resolved))
            if opcode == Opcode::EntityResolveResp.as_u16() =>
        {
            (resolved.outcome, resolved.resolved_entity)
        }
        (opcode, body) => panic!("ENTITY_RESOLVE {name}: opcode={opcode:#06x} body={body:?}"),
    }
}

fn sorted(mut ids: Vec<[u8; 16]>) -> Vec<[u8; 16]> {
    ids.sort_unstable();
    ids
}

// ---------------------------------------------------------------------------
// act_as on claim writes
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn statement_create_acting_as_the_requests_own_space_is_stored_there() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    create_space(&mut svc, SIBLING).await;

    let memory = encode(&mut svc, TARGET, "alice drinks tea every morning").await;
    let alice = created_entity(
        svc.call_keyed(entity_create(act_as(TARGET), "Alice", &[], rid()))
            .await,
        "the claim's subject",
    );

    let created = match svc
        .call(claim_create(act_as(TARGET), alice, memory, "tea"))
        .await
    {
        (opcode, ResponseBody::StatementCreate(created))
            if opcode == Opcode::StatementCreateResp.as_u16() =>
        {
            created
        }
        (opcode, body) => {
            panic!("STATEMENT_CREATE acting as its own space: opcode={opcode:#06x} body={body:?}")
        }
    };
    assert_ne!(created.statement_id, [0; 16]);

    match svc
        .call(claim_get(act_as(TARGET), created.statement_id))
        .await
    {
        (opcode, ResponseBody::StatementGet(got))
            if opcode == Opcode::StatementGetResp.as_u16() =>
        {
            assert_eq!(got.statement.statement_id, created.statement_id);
            assert_eq!(got.statement.subject, alice);
            assert_eq!(got.statement.predicate, "tenant_gateway_writes:likes");
            assert_eq!(
                got.statement.object,
                StatementObjectWire::Value(StatementValueWire::Text("tea".into()))
            );
        }
        (opcode, body) => panic!("STATEMENT_GET in the target: opcode={opcode:#06x} body={body:?}"),
    }
    match svc
        .call(claim_get(act_as(SIBLING), created.statement_id))
        .await
    {
        (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => {
            assert_eq!(
                error.category,
                brain_protocol::shared::enums::ErrorCategoryWire::NotFound,
                "the claim is not in the sibling space: {error:?}"
            );
        }
        (opcode, body) => {
            panic!("STATEMENT_GET from the sibling must miss: opcode={opcode:#06x} body={body:?}")
        }
    }

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn statement_create_acting_as_another_space_is_refused_like_encode() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    create_space(&mut svc, SIBLING).await;
    let memory = encode(&mut svc, TARGET, "alice drinks tea every morning").await;
    let alice = created_entity(
        svc.call_keyed(entity_create(act_as(TARGET), "Alice", &[], rid()))
            .await,
        "the claim's subject",
    );

    // A space's own key holds no act_as grant: naming its sibling is refused
    // for a claim exactly as for an ENCODE.
    let mut owner = space_key_connection(&server, TARGET).await;
    let encode_refusal = refused(
        owner
            .call(encode_request(act_as(SIBLING), "written into the sibling"))
            .await,
        ErrorCodeWire::ActAsDenied,
        "ENCODE from a space key acting as its sibling",
    );
    let claim_refusal = refused(
        owner
            .call(claim_create(act_as(SIBLING), alice, memory, "tea"))
            .await,
        ErrorCodeWire::ActAsDenied,
        "STATEMENT_CREATE from a space key acting as its sibling",
    );
    assert_eq!(claim_refusal.message, encode_refusal.message);
    drop(owner);

    // The service principal may not act for a namespace outside its grant.
    let foreign = act_as_for(FOREIGN_NAMESPACE, TARGET, SUBJECT);
    let encode_refusal = refused(
        svc.call(encode_request(
            foreign.clone(),
            "written into another tenant",
        ))
        .await,
        ErrorCodeWire::ActAsDenied,
        "ENCODE acting for a foreign namespace",
    );
    let claim_refusal = refused(
        svc.call(claim_create(foreign, alice, memory, "tea")).await,
        ErrorCodeWire::ActAsDenied,
        "STATEMENT_CREATE acting for a foreign namespace",
    );
    assert_eq!(claim_refusal.message, encode_refusal.message);

    drop(svc);
    server.stop().await;
}

// ---------------------------------------------------------------------------
// ENTITY_CREATE without a subject, and aliases
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entity_create_without_a_subject_is_the_tenants_name_with_no_mention() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;
    create_space(&mut svc, SIBLING).await;

    let request = rid();
    let acme = created_entity(
        svc.call_keyed(entity_create(
            act_as_no_subject(TARGET),
            "Acme Corp",
            &[],
            request,
        ))
        .await,
        "a create naming no end user",
    );
    refused(
        svc.call_keyed(entity_create(
            act_as_no_subject(TARGET),
            "Acme Corp",
            &[],
            request,
        ))
        .await,
        ErrorCodeWire::IdempotencyConflict,
        "its replay",
    );
    refused(
        svc.call_keyed(entity_create(act_as(TARGET), "Acme Corp", &[], request))
            .await,
        ErrorCodeWire::IdempotencyConflict,
        "the same request id naming an end user",
    );

    let got = get_entity(&mut svc, TARGET, acme).await;
    assert_eq!(got.canonical_name.as_deref(), Some("Acme Corp"));
    assert_eq!(got.mention_count, 0, "{got:?}");
    assert!(got.aliases.is_empty(), "{got:?}");

    // With a subject the end user's spelling is recorded as before, and the
    // same name converges on the one entity.
    let alice = created_entity(
        svc.call_keyed(entity_create(act_as(TARGET), "Alice", &[], rid()))
            .await,
        "a create naming an end user",
    );
    let alice_view = get_entity(&mut svc, TARGET, alice).await;
    assert_eq!(alice_view.canonical_name.as_deref(), Some("Alice"));
    assert_eq!(
        alice_view.mention_count, 0,
        "a direct write cites no memory"
    );
    assert_eq!(
        created_entity(
            svc.call_keyed(entity_create(act_as(TARGET), "acme corp", &[], rid()))
                .await,
            "an end user naming the tenant's entity",
        ),
        acme
    );

    assert_eq!(
        list_entities(&mut svc, TARGET).await,
        sorted(vec![acme, alice])
    );
    assert!(
        list_entities(&mut svc, SIBLING).await.is_empty(),
        "the tenant's entity stays in its space"
    );

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entity_create_stores_its_aliases_once_each() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;

    let request = rid();
    let ada = created_entity(
        svc.call_keyed(entity_create(
            act_as(TARGET),
            "Ada Lovelace",
            &["Ada", " ada ", "ADA LOVELACE", "Countess of Lovelace"],
            request,
        ))
        .await,
        "a create with aliases",
    );
    let got = get_entity(&mut svc, TARGET, ada).await;
    assert_eq!(
        got.canonical_name.as_deref(),
        Some("Ada Lovelace"),
        "{got:?}"
    );
    assert_eq!(
        sorted_strings(&got.aliases),
        ["Ada", "Countess of Lovelace"],
        "aliases are kept once each after normalizing, never repeating the name"
    );
    assert_eq!(got.mention_count, 0);
    for name in ["Ada", "countess of lovelace"] {
        let (outcome, resolved) = resolve(&mut svc, TARGET, name).await;
        assert_eq!(resolved, ada, "{name} resolves to the entity: {outcome:?}");
    }
    refused(
        svc.call_keyed(entity_create(
            act_as(TARGET),
            "Ada Lovelace",
            &["Ada"],
            request,
        ))
        .await,
        ErrorCodeWire::IdempotencyConflict,
        "the same request id with other aliases",
    );

    let grace = created_entity(
        svc.call_keyed(entity_create(
            act_as_no_subject(TARGET),
            "Grace Hopper",
            &["Amazing Grace"],
            rid(),
        ))
        .await,
        "aliases on a create naming no end user",
    );
    let got = get_entity(&mut svc, TARGET, grace).await;
    assert_eq!(got.canonical_name.as_deref(), Some("Grace Hopper"));
    assert_eq!(got.aliases, ["Amazing Grace"]);
    assert_eq!(got.mention_count, 0);

    drop(svc);
    server.stop().await;
}

fn sorted_strings(values: &[String]) -> Vec<&str> {
    let mut values: Vec<&str> = values.iter().map(String::as_str).collect();
    values.sort_unstable();
    values
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entity_create_refuses_aliases_beyond_their_bounds() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, TARGET).await;

    let nine: Vec<String> = (0..9).map(|i| format!("alias {i}")).collect();
    let too_long = "a".repeat(257);
    for (aliases, what) in [
        (
            nine.iter().map(String::as_str).collect::<Vec<_>>(),
            "nine aliases",
        ),
        (vec!["   "], "a blank alias"),
        (vec![too_long.as_str()], "an alias over 256 bytes"),
    ] {
        let refusal = refused(
            svc.call_keyed(entity_create(act_as(TARGET), "Alice", &aliases, rid()))
                .await,
            ErrorCodeWire::InvalidArgument,
            what,
        );
        assert_eq!(
            refusal.details.as_ref().and_then(|d| d.field.as_deref()),
            Some("aliases"),
            "{what}: {refusal:?}"
        );
    }
    assert!(
        list_entities(&mut svc, TARGET).await.is_empty(),
        "a refused create writes nothing"
    );

    let eight: Vec<String> = (0..8).map(|i| format!("alias {i}")).collect();
    let longest = "b".repeat(256);
    let mut at_bound: Vec<&str> = eight.iter().map(String::as_str).collect();
    at_bound[7] = longest.as_str();
    let alice = created_entity(
        svc.call_keyed(entity_create(act_as(TARGET), "Alice", &at_bound, rid()))
            .await,
        "eight aliases, one of 256 bytes",
    );
    assert_eq!(get_entity(&mut svc, TARGET, alice).await.aliases.len(), 8);

    drop(svc);
    server.stop().await;
}
