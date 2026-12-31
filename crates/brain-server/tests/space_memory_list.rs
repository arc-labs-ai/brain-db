//! MEMORY_LIST of a created space pages that space's exact generation.
//!
//! The caller is a service principal driving the space through `act_as`,
//! which is how the hosted gateway reads a tenant's memories.

#![cfg(target_os = "linux")]

use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{SourceContext, SourceContextParts};
use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    ActAs, EntityCreateRequest, EvidenceRefWire, Frame, MemoryListDirWire, MemoryListItem,
    MemoryListRequest, MemoryListResponseFrame, MemoryListSortWire, SchemaScope,
    StatementCreateRequest, StatementKindWire, StatementObjectWire, StatementValueWire,
};
use brain_protocol::{Known, MemoryLifecycleWire};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, start_with_real_keystore_drain_disabled};

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_memory_list";
const TARGET: &str = "space-target";
const SIBLING: &str = "space-sibling";
const UNCREATED: &str = "space-uncreated";
/// `Person`'s entity-type id: the first type of the fixture vocabulary the
/// only space of a fresh store declares.
const PERSON: u32 = 1;
/// The claim predicate the fixture space declares.
const FACTS: &str =
    "namespace tenant_memory_list\ndefine predicate likes { kind: Fact object: Value<text> }\n";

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
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    send_frame(
        client,
        Frame::new(
            opcode,
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&req, None),
        ),
    )
    .await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    if resp_opcode == Opcode::MemoryListResp.as_u16() {
        assert_ne!(resp.header.flags_u8() & FLAG_EOS, 0, "one page per call");
    }
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-memory-list-tester".into(),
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

fn act_as(space: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: NAMESPACE.to_owned(),
        space: space.to_owned(),
        subject: "memory-list-fixture".into(),
        grant: bits::STANDARD_SPACE,
    })
}

fn space_id(space: &str) -> [u8; 16] {
    *brain_core::SpaceId::derive_from_string(NAMESPACE, space)
        .0
        .as_bytes()
}

async fn service_connection(server: &support_harness::Server) -> TcpStream {
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![NAMESPACE.to_owned()],
    );
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect service principal");
    handshake_as(&mut client, &token).await;
    client
}

async fn create_space(client: &mut TcpStream, stream_id: u32, space: &str) {
    let request = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: act_as(space),
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    let (opcode, body) = round_trip(client, stream_id, request).await;
    match body {
        ResponseBody::SpaceCreate(response) if opcode == Opcode::SpaceCreateResp.as_u16() => {
            assert!(response.created, "SPACE_CREATE publishes {space}");
        }
        other => panic!("SPACE_CREATE {space} failed: opcode={opcode} body={other:?}"),
    }
}

fn encode_request(space: &str, text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        source_context: Some(
            (&SourceContext::new(
                SourceContextParts {
                    created_at: None,
                    creator: Some(SourceIdentity::new("archivist".into()).unwrap()),
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                text,
            )
            .unwrap())
                .into(),
        ),
        text: text.into(),
        session_id: 0,
        txn_id: None,
        act_as: act_as(space).map(|selector| ActAs {
            subject: "fixture-user".to_owned(),
            ..selector
        }),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

async fn encode(client: &mut TcpStream, stream_id: u32, space: &str, text: &str) -> u128 {
    match round_trip(client, stream_id, encode_request(space, text)).await {
        (opcode, ResponseBody::Encode(response)) if opcode == Opcode::EncodeResp.as_u16() => {
            response.memory_id
        }
        (opcode, body) => panic!("ENCODE failed: opcode={opcode} body={body:?}"),
    }
}

/// Declares the fixture vocabulary and [`FACTS`] in the connection's space.
async fn declare_schema(client: &mut TcpStream, stream_id: u32) {
    let (_, declared) = round_trip(
        client,
        stream_id,
        support_harness::fixture_vocabulary_upload(NAMESPACE, SchemaScope::Space, None),
    )
    .await;
    support_harness::assert_vocabulary_declared(&declared);
    let (_, declared) = round_trip(
        client,
        stream_id,
        RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
            schema_document: FACTS.into(),
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }),
    )
    .await;
    support_harness::assert_vocabulary_declared(&declared);
}

/// Creates the claim subject in the connection's space and returns its id.
async fn create_subject(client: &mut TcpStream, stream_id: u32) -> [u8; 16] {
    let request = RequestBody::EntityCreate(EntityCreateRequest {
        entity_type_id: PERSON,
        canonical_name: "priya".into(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        act_as: None,
    });
    match round_trip(client, stream_id, request).await {
        (opcode, ResponseBody::EntityCreate(created))
            if opcode == Opcode::EntityCreateResp.as_u16() =>
        {
            created.entity_id
        }
        (opcode, body) => panic!("ENTITY_CREATE failed: opcode={opcode} body={body:?}"),
    }
}

fn list_request(space: &str, dir: MemoryListDirWire, limit: u32, cursor: Vec<u8>) -> RequestBody {
    RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir,
        limit,
        cursor,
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
        act_as: act_as(space),
    })
}

async fn list(
    client: &mut TcpStream,
    stream_id: u32,
    space: &str,
    dir: MemoryListDirWire,
    limit: u32,
    cursor: Vec<u8>,
) -> MemoryListResponseFrame {
    match round_trip(client, stream_id, list_request(space, dir, limit, cursor)).await {
        (opcode, ResponseBody::MemoryList(page)) if opcode == Opcode::MemoryListResp.as_u16() => {
            page
        }
        (opcode, body) => panic!("MEMORY_LIST failed: opcode={opcode} body={body:?}"),
    }
}

fn ids(items: &[MemoryListItem]) -> Vec<u128> {
    items.iter().map(|item| item.memory_id).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_pages_the_exact_generation() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, 1, TARGET).await;
    create_space(&mut svc, 3, SIBLING).await;

    let texts = [
        "the user drinks tea every morning",
        "the user walks the dog at noon",
        "the user reads before sleeping",
    ];
    let mut written = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        written.push(encode(&mut svc, 5 + 2 * index as u32, TARGET, text).await);
    }
    let newest_first: Vec<u128> = written.iter().rev().copied().collect();

    let first = list(&mut svc, 11, TARGET, MemoryListDirWire::Desc, 2, Vec::new()).await;
    assert_eq!(ids(&first.items), newest_first[..2]);
    assert!(!first.next_cursor.is_empty(), "a third memory remains");
    let second = list(
        &mut svc,
        13,
        TARGET,
        MemoryListDirWire::Desc,
        2,
        first.next_cursor.clone(),
    )
    .await;
    assert_eq!(ids(&second.items), newest_first[2..]);
    assert!(second.next_cursor.is_empty(), "the listing is exhausted");

    let all = list(
        &mut svc,
        15,
        TARGET,
        MemoryListDirWire::Desc,
        50,
        Vec::new(),
    )
    .await;
    assert_eq!(ids(&all.items), newest_first);
    for item in &all.items {
        let index = written
            .iter()
            .position(|id| *id == item.memory_id)
            .expect("listed memory was written");
        assert_eq!(
            item.text, texts[index],
            "the text opens under its payload key"
        );
        assert_eq!(item.space_id, space_id(TARGET));
        assert_eq!(
            item.lifecycle,
            MemoryLifecycleWire::Current,
            "listed memories are active"
        );
    }
    assert!(all
        .items
        .windows(2)
        .all(|pair| pair[0].ingested_at >= pair[1].ingested_at));
    let oldest_first = list(&mut svc, 17, TARGET, MemoryListDirWire::Asc, 50, Vec::new()).await;
    assert_eq!(ids(&oldest_first.items), written);

    // A cursor resumes only the listing that minted it.
    let (opcode, body) = round_trip(
        &mut svc,
        19,
        list_request(TARGET, MemoryListDirWire::Asc, 2, first.next_cursor),
    )
    .await;
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");

    let sibling = list(
        &mut svc,
        21,
        SIBLING,
        MemoryListDirWire::Desc,
        50,
        Vec::new(),
    )
    .await;
    assert!(sibling.items.is_empty(), "a sibling space lists nothing");
    assert!(sibling.next_cursor.is_empty());

    let forgotten = written[1];
    let (opcode, body) = round_trip(
        &mut svc,
        23,
        RequestBody::Forget(ForgetRequest {
            memory_id: forgotten,
            mode: ForgetMode::Soft,
            txn_id: None,
            act_as: act_as(TARGET),
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16(), "{body:?}");
    let after = list(
        &mut svc,
        25,
        TARGET,
        MemoryListDirWire::Desc,
        50,
        Vec::new(),
    )
    .await;
    assert_eq!(ids(&after.items), [written[2], written[0]]);

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_list_row_projection() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, 1, TARGET).await;
    let cited = encode(&mut svc, 3, TARGET, "the user drinks tea every morning").await;
    let uncited = encode(&mut svc, 5, TARGET, "the user walks the dog at noon").await;

    let mut owner = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect space key");
    handshake_as(
        &mut owner,
        &server.mint(NAMESPACE, space_id(TARGET), bits::FULL),
    )
    .await;
    declare_schema(&mut owner, 1).await;
    let subject = create_subject(&mut owner, 1).await;
    let (opcode, body) = round_trip(
        &mut owner,
        3,
        RequestBody::StatementCreate(StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject,
            predicate: "tenant_memory_list:likes".into(),
            object: StatementObjectWire::Value(StatementValueWire::Text("tea".into())),
            confidence: 0.8,
            evidence: EvidenceRefWire::Inline(vec![
                brain_core::MemoryId::from_raw(cited).to_be_bytes()
            ]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::StatementCreateResp.as_u16(), "{body:?}");

    let page = list(&mut svc, 7, TARGET, MemoryListDirWire::Desc, 50, Vec::new()).await;
    assert_eq!(ids(&page.items), [uncited, cited]);
    for item in &page.items {
        assert_eq!(item.speaker.as_deref(), Some("archivist"));
        assert_eq!(item.lifecycle, brain_protocol::MemoryLifecycleWire::Current);
        assert!(matches!(
            item.pipeline,
            brain_protocol::MemoryPipelineWire::Processing { .. }
        ));
    }
    let counts: Vec<_> = page
        .items
        .iter()
        .map(|item| match item.counts {
            Known::Exact { value } => (value.statements, value.entities, value.relations),
            ref unknown => panic!("expected exact graph counts, got {unknown:?}"),
        })
        .collect();
    // The extractor's queue is left undrained, so no memory mentions an
    // entity or sources a relation yet.
    assert_eq!(counts, [(0, 0, 0), (1, 0, 0)]);

    drop((svc, owner));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_refuses_a_space_that_was_never_created() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, 1, TARGET).await;

    let refusal = |response: (u16, ResponseBody)| match response {
        (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => error,
        (opcode, body) => panic!("expected a refusal: opcode={opcode} body={body:?}"),
    };
    let listed = refusal(
        round_trip(
            &mut svc,
            3,
            list_request(UNCREATED, MemoryListDirWire::Desc, 10, Vec::new()),
        )
        .await,
    );
    let encoded = refusal(
        round_trip(
            &mut svc,
            5,
            encode_request(UNCREATED, "no generation holds this"),
        )
        .await,
    );
    assert_eq!(
        (listed.code, &listed.message),
        (encoded.code, &encoded.message)
    );

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_list_scoped_filters_cursor_and_budget() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, 1, TARGET).await;
    create_space(&mut svc, 3, SIBLING).await;
    let mut written = Vec::new();
    for index in 0..10 {
        written.push(
            encode(
                &mut svc,
                5 + 2 * index,
                TARGET,
                &format!("list fixture entry {index}"),
            )
            .await,
        );
    }
    let foreign = encode(&mut svc, 25, SIBLING, "sibling fixture entry").await;

    let RequestBody::MemoryList(mut request) =
        list_request(TARGET, MemoryListDirWire::Asc, 1, Vec::new())
    else {
        unreachable!("list request")
    };
    request.ids = vec![written[7], foreign, written[1], written[7]];
    let (_, first) = round_trip(&mut svc, 27, RequestBody::MemoryList(request.clone())).await;
    let ResponseBody::MemoryList(first) = first else {
        panic!("{first:?}")
    };
    assert_eq!(ids(&first.items), [written[1]]);
    assert!(!first.next_cursor.is_empty());
    let mut foreign_request = request.clone();
    foreign_request.act_as = act_as(SIBLING);
    foreign_request.cursor = first.next_cursor.clone();
    let (opcode, _) = round_trip(&mut svc, 29, RequestBody::MemoryList(foreign_request)).await;
    assert_eq!(opcode, Opcode::Error.as_u16());

    request.ids = vec![written[1], written[7], foreign];
    request.cursor = first.next_cursor;
    let (_, second) = round_trip(&mut svc, 31, RequestBody::MemoryList(request.clone())).await;
    let ResponseBody::MemoryList(second) = second else {
        panic!("{second:?}")
    };
    assert_eq!(ids(&second.items), [written[7]]);
    assert!(second.next_cursor.is_empty());

    request.cursor.clear();
    request.ingested_from = Some(2);
    request.ingested_to = Some(1);
    let (opcode, _) = round_trip(&mut svc, 33, RequestBody::MemoryList(request)).await;
    assert_eq!(opcode, Opcode::Error.as_u16());

    drop(svc);
    server.stop().await;
}

pub async fn check_configured_memory_list_budget() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = support_harness::start_with_real_keystore_from_config(
        data_dir.path(),
        support_harness::stub_dispatcher(),
        |cfg| {
            cfg.memory = toml::from_str("list_visit_budget = 3").expect("memory list config");
        },
    )
    .await;
    let mut svc = service_connection(&server).await;
    create_space(&mut svc, 1, TARGET).await;
    let RequestBody::MemoryList(mut request) =
        list_request(TARGET, MemoryListDirWire::Asc, 50, Vec::new())
    else {
        unreachable!("list request")
    };
    request.session = Some(u64::MAX);

    let mut boundaries = Vec::new();
    for index in 0..20 {
        encode(
            &mut svc,
            3 + 2 * index,
            TARGET,
            &format!("visit budget fixture {index}"),
        )
        .await;
        if index == 9 || index == 19 {
            let baseline = list(
                &mut svc,
                101 + 4 * index,
                TARGET,
                MemoryListDirWire::Asc,
                50,
                Vec::new(),
            )
            .await;
            assert_eq!(baseline.items.len(), 3);
            let (_, sparse) = round_trip(
                &mut svc,
                103 + 4 * index,
                RequestBody::MemoryList(request.clone()),
            )
            .await;
            let ResponseBody::MemoryList(sparse) = sparse else {
                panic!("{sparse:?}")
            };
            assert!(sparse.items.is_empty());
            assert!(!sparse.next_cursor.is_empty());
            assert_eq!(sparse.scanned_through, Some(baseline.items[2].ingested_at));
            boundaries.push(sparse.scanned_through);
        }
    }
    assert_eq!(boundaries[0], boundaries[1]);
    drop(svc);
    server.stop().await;
}
