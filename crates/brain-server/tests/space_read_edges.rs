//! Edge cases of the space-scoped reads: MEMORY_LIST and the STATEMENT_GET,
//! _LIST and _HISTORY claim reads of a created space.
//!
//! The caller is a service principal driving each space through `act_as`,
//! which is how the hosted gateway reads a tenant's memories and claims.

#![cfg(target_os = "linux")]

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_core::nodes::{
    Attachment, AudienceMember, CreatedAt, Source, SourceContext, SourceContextParts,
    SourceIdentity, Zone,
};
use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};
use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::error::ErrorResponse;
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetMode, ForgetRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::{ErrorCategoryWire, ErrorCodeWire};
use brain_protocol::{
    ActAs, EntityCreateRequest, EvidenceRefWire, Frame, MemoryKindWire, MemoryListDirWire,
    MemoryListItem, MemoryListRequest, MemoryListResponseFrame, MemoryListSortWire,
    MemoryListTimeAxisWire, SchemaScope, StatementCreateRequest, StatementGetRequest,
    StatementHistoryRequest, StatementKindWire, StatementListRequest, StatementObjectWire,
    StatementValueWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
const NAMESPACE: &str = "tenant_read_edges";
const SPACE_A: &str = "space-a";
const SPACE_B: &str = "space-b";
const UNCREATED: &str = "space-uncreated";
const DEFAULT_CONTRIBUTOR: &str = "read-edges-writer";
const MEMORY_LIST_MAX_LIMIT: u32 = 100;
const STATEMENT_LIST_MAX_LIMIT: u32 = 1000;
/// The claim predicates every fixture space declares.
const FACTS: &str = r#"
namespace tenant_read_edges
define predicate keeps { kind: Fact object: Value<text> }
define predicate likes { kind: Fact object: Value<text> }
define predicate a { kind: Fact object: Value<text> }
define predicate b { kind: Fact object: Value<text> }
define predicate c { kind: Fact object: Value<text> }
define predicate d { kind: Fact object: Value<text> }
define predicate e { kind: Fact object: Value<text> }
"#;
const CONCURRENCY_DEADLINE: Duration = Duration::from_secs(90);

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

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "space-read-edges-tester".into(),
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

fn act_as_subject(space: &str, subject: &str) -> Option<ActAs> {
    Some(ActAs {
        namespace: NAMESPACE.to_owned(),
        space: space.to_owned(),
        subject: subject.to_owned(),
        grant: bits::STANDARD_SPACE,
    })
}

fn act_as(space: &str) -> Option<ActAs> {
    act_as_subject(space, "")
}

fn space_id(space: &str) -> [u8; 16] {
    *brain_core::SpaceId::derive_from_string(NAMESPACE, space)
        .0
        .as_bytes()
}

/// One authenticated service-principal connection with its own stream ids.
struct Conn {
    stream: TcpStream,
    next_stream_id: u32,
}

impl Conn {
    async fn service(server: &support_harness::Server) -> Self {
        let token = server.mint_with_may_act(
            "svc",
            *uuid::Uuid::now_v7().as_bytes(),
            bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
            vec![NAMESPACE.to_owned()],
        );
        Self::open(server, &token).await
    }

    /// A connection whose key is bound to `space` itself, as a tenant's own
    /// key is.
    async fn space_bound(server: &support_harness::Server, space: &str) -> Self {
        let token = server.mint(NAMESPACE, space_id(space), bits::FULL);
        Self::open(server, &token).await
    }

    async fn open(server: &support_harness::Server, token: &[u8]) -> Self {
        let mut stream = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        handshake_as(&mut stream, token).await;
        Self {
            stream,
            next_stream_id: 1,
        }
    }

    /// One request and its answer. Readers never wait on a writer and this
    /// suite stays inside the write lane's bounds, so no answer is
    /// Overloaded.
    async fn call(&mut self, req: RequestBody) -> (u16, ResponseBody) {
        let stream_id = self.next_stream_id;
        self.next_stream_id += 2;
        let opcode = req.opcode().as_u16();
        send_frame(
            &mut self.stream,
            Frame::new(
                opcode,
                FLAG_EOS,
                stream_id,
                support_harness::operation_payload(&req, None),
            ),
        )
        .await;
        let resp = read_one_frame(&mut self.stream).await;
        let resp_opcode = resp.header.opcode_u16();
        let body = ResponseBody::decode(
            Opcode::from_u16(resp_opcode).expect("known opcode"),
            support_harness::operation_response(&resp.payload),
        )
        .expect("decode resp");
        if let ResponseBody::Error(error) = &body {
            assert_ne!(
                error.code,
                ErrorCodeWire::Overloaded,
                "opcode {opcode} answered Overloaded: {error:?}"
            );
        }
        (resp_opcode, body)
    }

    async fn refused(&mut self, req: RequestBody) -> ErrorResponse {
        match self.call(req).await {
            (opcode, ResponseBody::Error(error)) if opcode == Opcode::Error.as_u16() => error,
            (opcode, body) => panic!("expected a refusal: opcode={opcode} body={body:?}"),
        }
    }

    async fn create_space(&mut self, space: &str) {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: act_as(space),
        });
        match self.call(request).await {
            (opcode, ResponseBody::SpaceCreate(response))
                if opcode == Opcode::SpaceCreateResp.as_u16() =>
            {
                assert!(response.created, "SPACE_CREATE publishes {space}");
            }
            (opcode, body) => panic!("SPACE_CREATE {space} failed: opcode={opcode} body={body:?}"),
        }
        let mut uploader = act_as(space).expect("exact space");
        uploader.grant = bits::SCHEMA_UPLOAD;
        let (_, declared) = self
            .call(support_harness::fixture_vocabulary_upload(
                NAMESPACE,
                SchemaScope::Space,
                Some(uploader.clone()),
            ))
            .await;
        support_harness::assert_vocabulary_declared(&declared);
        let (_, declared) = self
            .call(RequestBody::SchemaUpload(
                brain_protocol::SchemaUploadRequest {
                    schema_document: FACTS.into(),
                    dry_run: false,
                    act_as: Some(uploader),
                    scope: SchemaScope::Space,
                },
            ))
            .await;
        support_harness::assert_vocabulary_declared(&declared);
    }

    /// The id of the `Person` type the connection's space declares.
    async fn person_type(&mut self) -> u32 {
        let request =
            RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest { act_as: None });
        match self.call(request).await {
            (_, ResponseBody::EntityTypeList(listed)) => listed
                .items
                .iter()
                .find(|item| item.type_qname.ends_with(":Person"))
                .map(|item| item.entity_type_id)
                .unwrap_or_else(|| panic!("the space declares Person: {listed:?}")),
            other => panic!("ENTITY_TYPE_LIST failed: {other:?}"),
        }
    }

    async fn encode_with_scope(&mut self, act_as: Option<ActAs>, text: &str) -> u128 {
        match self.call(encode_request(act_as, text)).await {
            (opcode, ResponseBody::Encode(response)) if opcode == Opcode::EncodeResp.as_u16() => {
                response.memory_id
            }
            (opcode, body) => panic!("ENCODE failed: opcode={opcode} body={body:?}"),
        }
    }

    async fn encode_as(&mut self, space: &str, subject: &str, text: &str) -> u128 {
        self.encode_with_scope(act_as_subject(space, subject), text)
            .await
    }

    async fn encode(&mut self, space: &str, text: &str) -> u128 {
        self.encode_as(space, DEFAULT_CONTRIBUTOR, text).await
    }

    async fn list(&mut self, req: MemoryListRequest) -> MemoryListResponseFrame {
        match self.call(RequestBody::MemoryList(req)).await {
            (opcode, ResponseBody::MemoryList(page))
                if opcode == Opcode::MemoryListResp.as_u16() =>
            {
                assert!(page.is_final);
                assert_eq!(page.cumulative_count as usize, page.items.len());
                page
            }
            (opcode, body) => panic!("MEMORY_LIST failed: opcode={opcode} body={body:?}"),
        }
    }

    async fn forget(&mut self, space: &str, memory_id: u128) {
        let (opcode, body) = self
            .call(RequestBody::Forget(ForgetRequest {
                memory_id,
                mode: ForgetMode::Soft,
                txn_id: None,
                act_as: act_as_subject(space, DEFAULT_CONTRIBUTOR),
            }))
            .await;
        assert_eq!(opcode, Opcode::ForgetResp.as_u16(), "{body:?}");
    }

    /// Creates the claim subject in `space` through the space's own key and
    /// returns its id: a claim is refused unless its subject exists there.
    async fn create_subject(server: &support_harness::Server, space: &str) -> [u8; 16] {
        let mut owner = Self::space_bound(server, space).await;
        let request = RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: owner.person_type().await,
            canonical_name: "priya".into(),
            aliases: Vec::new(),
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        });
        match owner.call(request).await {
            (opcode, ResponseBody::EntityCreate(created))
                if opcode == Opcode::EntityCreateResp.as_u16() =>
            {
                created.entity_id
            }
            (opcode, body) => panic!("ENTITY_CREATE failed: opcode={opcode} body={body:?}"),
        }
    }

    /// A claim written through the space's own key: exact-space
    /// STATEMENT_CREATE refuses `act_as`.
    async fn claim(
        server: &support_harness::Server,
        space: &str,
        subject: [u8; 16],
        predicate: &str,
        object: &str,
        evidence: u128,
    ) -> [u8; 16] {
        let request = StatementCreateRequest {
            kind: StatementKindWire::Fact,
            subject,
            predicate: predicate.into(),
            object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
            confidence: 0.8,
            evidence: EvidenceRefWire::Inline(vec![
                brain_core::MemoryId::from_raw(evidence).to_be_bytes()
            ]),
            extractor_id: 0,
            valid_from_unix_nanos: 0,
            valid_to_unix_nanos: 0,
            event_at_unix_nanos: 0,
            schema_version: 0,
            session_id: 0,
            act_as: None,
        };
        let mut owner = Self::space_bound(server, space).await;
        match owner.call(RequestBody::StatementCreate(request)).await {
            (opcode, ResponseBody::StatementCreate(created))
                if opcode == Opcode::StatementCreateResp.as_u16() =>
            {
                created.statement_id
            }
            (opcode, body) => panic!("claim write failed: opcode={opcode} body={body:?}"),
        }
    }

    async fn statement_list(
        &mut self,
        req: StatementListRequest,
    ) -> brain_protocol::StatementListResponseFrame {
        match self.call(RequestBody::StatementList(req)).await {
            (opcode, ResponseBody::StatementList(page))
                if opcode == Opcode::StatementListResp.as_u16() =>
            {
                page
            }
            (opcode, body) => panic!("STATEMENT_LIST failed: opcode={opcode} body={body:?}"),
        }
    }
}

fn encode_request(act_as: Option<ActAs>, text: &str) -> RequestBody {
    RequestBody::Encode(encode_payload(act_as, text))
}

fn encode_payload(act_as: Option<ActAs>, text: &str) -> EncodeRequest {
    EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 0,
        txn_id: None,
        act_as,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn list_request(space: &str, dir: MemoryListDirWire, limit: u32) -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir,
        limit,
        cursor: Vec::new(),
        kinds: Vec::new(),
        include_tombstoned: false,
        time_axis: MemoryListTimeAxisWire::Created,
        from_unix_nanos: 0,
        to_unix_nanos: 0,
        salience_min: 0.0,
        salience_max: 1.0,
        text_contains: String::new(),
        act_as: act_as_subject(space, DEFAULT_CONTRIBUTOR),
    }
}

fn resumed(mut req: MemoryListRequest, cursor: &[u8]) -> MemoryListRequest {
    req.cursor = cursor.to_vec();
    req
}

fn get_request(space: &str, id: [u8; 16], follow_supersession: bool) -> RequestBody {
    RequestBody::StatementGet(StatementGetRequest {
        statement_id: id,
        follow_supersession,
        act_as: act_as(space),
    })
}

fn history_request(space: &str, anchor: [u8; 16], limit: u32, cursor: Vec<u8>) -> RequestBody {
    RequestBody::StatementHistory(StatementHistoryRequest {
        anchor_id: anchor,
        include_tombstoned: false,
        limit,
        cursor,
        act_as: act_as(space),
    })
}

fn statement_list_request(space: &str, subject: [u8; 16], limit: u32) -> StatementListRequest {
    StatementListRequest {
        subject,
        predicate: String::new(),
        kind: 0,
        min_confidence: 0.0,
        time_range_start_unix_nanos: 0,
        time_range_end_unix_nanos: 0,
        only_current: false,
        include_tombstoned: false,
        limit,
        cursor: Vec::new(),
        act_as: act_as(space),
    }
}

fn ids(items: &[MemoryListItem]) -> Vec<u128> {
    items.iter().map(|item| item.memory_id).collect()
}

fn assert_not_found(error: &ErrorResponse) {
    assert_eq!(error.category, ErrorCategoryWire::NotFound, "{error:?}");
}

fn assert_invalid(error: &ErrorResponse, mentions: &str) {
    assert_ne!(
        error.category,
        ErrorCategoryWire::NotFound,
        "a bad request is not an absent row: {error:?}"
    );
    assert!(
        error.message.contains(mentions),
        "the refusal names `{mentions}`: {error:?}"
    );
}

async fn started() -> (tempfile::TempDir, support_harness::Server) {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data_dir.path()).await;
    (data_dir, server)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_limit_bounds() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;

    let empty = svc
        .list(list_request(SPACE_A, MemoryListDirWire::Desc, 10))
        .await;
    assert!(empty.items.is_empty(), "an empty space lists nothing");
    assert!(
        empty.next_cursor.is_empty(),
        "an empty listing is exhausted"
    );
    let empty = svc
        .list(list_request(SPACE_A, MemoryListDirWire::Asc, 1))
        .await;
    assert!(empty.items.is_empty() && empty.next_cursor.is_empty());

    let text = "limit bound memory number 0";
    let identity = |name: &str| SourceIdentity::new(name.into()).unwrap();
    let created_at = CreatedAt::new(
        TimePoint::Civil(CivilDateTime::new(2025, 1, 9, 8, 30, 0, 0).unwrap()),
        TimePrecision::Minute,
        Some(Zone::Floating),
    )
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(created_at.clone()),
            creator: Some(identity("Sensor A")),
            submitter: Some(identity("Collector B")),
            audience: vec![
                AudienceMember {
                    agent: identity("Control desk"),
                    primary: true,
                },
                AudienceMember {
                    agent: identity("Operations"),
                    primary: false,
                },
            ],
            source: Some(Source {
                id: Some("sample-12".into()),
                title: None,
                part_of: Some("series-A".into()),
            }),
            attachments: vec![Attachment {
                text: "08:30,42".into(),
                media_type: "text/csv".into(),
            }],
            lang: Some("en".into()),
            region: Some("GB".into()),
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
    let written_first = svc
        .call(RequestBody::Encode(EncodeRequest {
            source_context: Some((&source).into()),
            ..encode_payload(act_as_subject(SPACE_A, DEFAULT_CONTRIBUTOR), text)
        }))
        .await;
    let (opcode, ResponseBody::Encode(first)) = written_first else {
        panic!("ENCODE failed: {written_first:?}");
    };
    assert_eq!(opcode, Opcode::EncodeResp.as_u16());
    let mut written = vec![first.memory_id];
    for index in 1..3 {
        written.push(
            svc.encode(SPACE_A, &format!("limit bound memory number {index}"))
                .await,
        );
    }

    for limit in [0, MEMORY_LIST_MAX_LIMIT + 1, u32::MAX] {
        let refused = svc
            .refused(RequestBody::MemoryList(list_request(
                SPACE_A,
                MemoryListDirWire::Desc,
                limit,
            )))
            .await;
        assert_invalid(&refused, "limit");
    }

    let one = svc
        .list(list_request(SPACE_A, MemoryListDirWire::Desc, 1))
        .await;
    assert_eq!(ids(&one.items), [written[2]]);
    assert!(!one.next_cursor.is_empty(), "two memories remain");

    let max = svc
        .list(list_request(
            SPACE_A,
            MemoryListDirWire::Desc,
            MEMORY_LIST_MAX_LIMIT,
        ))
        .await;
    assert_eq!(ids(&max.items), [written[2], written[1], written[0]]);
    assert!(max.next_cursor.is_empty());

    let exact = svc
        .list(list_request(SPACE_A, MemoryListDirWire::Asc, 3))
        .await;
    assert_eq!(ids(&exact.items), written);
    assert_eq!(exact.items[0].created_at, Some((&created_at).into()));
    assert!(exact.items[0].ingested_at > 0);
    assert!(exact.items[1..]
        .iter()
        .all(|item| item.created_at.is_none()));
    assert!(
        exact.next_cursor.is_empty(),
        "a page that ends on the last row is the last page"
    );

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_refuses_garbage_and_mismatched_cursors() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    for index in 0..4 {
        svc.encode(SPACE_A, &format!("cursor memory number {index}"))
            .await;
    }
    let base = list_request(SPACE_A, MemoryListDirWire::Desc, 2);
    let cursor = svc.list(base.clone()).await.next_cursor;
    assert!(!cursor.is_empty());

    let mut garbage: Vec<Vec<u8>> = vec![
        vec![0xFF],
        vec![0; 7],
        cursor[..cursor.len() - 1].to_vec(),
        [cursor.as_slice(), &[0]].concat(),
        vec![0xA5; cursor.len()],
    ];
    let mut wrong_sort = cursor.clone();
    wrong_sort[0] ^= 0xFF;
    garbage.push(wrong_sort);
    let mut wrong_signature = cursor.clone();
    wrong_signature[2] ^= 0x01;
    garbage.push(wrong_signature);
    for bad in garbage {
        let refused = svc
            .refused(RequestBody::MemoryList(resumed(base.clone(), &bad)))
            .await;
        assert_invalid(&refused, "cursor");
    }

    // A cursor resumes only the sort, direction and filters that minted it.
    let mut changed = Vec::new();
    let mut asc = base.clone();
    asc.dir = MemoryListDirWire::Asc;
    changed.push(asc);
    let mut tombstoned = base.clone();
    tombstoned.include_tombstoned = true;
    changed.push(tombstoned);
    let mut kinds = base.clone();
    kinds.kinds = vec![MemoryKindWire::Episodic];
    changed.push(kinds);
    let mut ranged = base.clone();
    ranged.from_unix_nanos = 1;
    changed.push(ranged);
    let mut band = base.clone();
    band.salience_max = 0.99;
    changed.push(band);
    for request in changed {
        let refused = svc
            .refused(RequestBody::MemoryList(resumed(request, &cursor)))
            .await;
        assert_invalid(&refused, "stale_cursor");
    }

    // The page size is not part of the result set.
    let mut wider = resumed(base.clone(), &cursor);
    wider.limit = 50;
    assert_eq!(svc.list(wider).await.items.len(), 2);

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_refuses_a_cursor_whose_key_was_altered() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    for index in 0..4 {
        svc.encode(SPACE_A, &format!("altered key memory number {index}"))
            .await;
    }
    let base = list_request(SPACE_A, MemoryListDirWire::Desc, 2);
    let cursor = svc.list(base.clone()).await.next_cursor;
    let mut altered = cursor.clone();
    let last = altered.len() - 1;
    altered[last] ^= 0x01;
    let (opcode, body) = svc
        .call(RequestBody::MemoryList(resumed(base, &altered)))
        .await;
    assert_eq!(
        opcode,
        Opcode::Error.as_u16(),
        "a cursor whose resume key was edited is refused, not resumed: {body:?}"
    );

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_refuses_a_cursor_minted_in_another_space() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    svc.create_space(SPACE_B).await;
    for index in 0..3 {
        svc.encode(SPACE_A, &format!("space a memory number {index}"))
            .await;
        svc.encode(SPACE_B, &format!("space b memory number {index}"))
            .await;
    }
    let mut outcomes = Vec::new();
    for dir in [MemoryListDirWire::Desc, MemoryListDirWire::Asc] {
        let cursor = svc.list(list_request(SPACE_A, dir, 1)).await.next_cursor;
        assert!(!cursor.is_empty());
        let (opcode, body) = svc
            .call(RequestBody::MemoryList(resumed(
                list_request(SPACE_B, dir, 50),
                &cursor,
            )))
            .await;
        if let ResponseBody::MemoryList(page) = &body {
            assert!(
                page.items
                    .iter()
                    .all(|item| item.space_id == space_id(SPACE_B)),
                "a foreign cursor never surfaces a foreign row: {page:?}"
            );
        }
        outcomes.push((dir, opcode, body));
    }
    assert!(
        outcomes
            .iter()
            .all(|(_, opcode, _)| *opcode == Opcode::Error.as_u16()),
        "a cursor of space A replayed in space B is refused: {outcomes:?}"
    );

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_cursor_survives_new_writes() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    let mut written = Vec::new();
    for index in 0..4 {
        written.push(
            svc.encode(SPACE_A, &format!("resumed memory number {index}"))
                .await,
        );
    }

    let oldest = list_request(SPACE_A, MemoryListDirWire::Asc, 2);
    let first = svc.list(oldest.clone()).await;
    assert_eq!(ids(&first.items), written[..2]);
    let newest = list_request(SPACE_A, MemoryListDirWire::Desc, 2);
    let newest_first = svc.list(newest.clone()).await;
    assert_eq!(ids(&newest_first.items), [written[3], written[2]]);

    for index in 4..6 {
        written.push(
            svc.encode(SPACE_A, &format!("resumed memory number {index}"))
                .await,
        );
    }

    // Oldest-first resumes past the cursor and reaches the new writes.
    let mut rest = resumed(oldest.clone(), &first.next_cursor);
    rest.limit = 50;
    let rest = svc.list(rest).await;
    assert_eq!(ids(&rest.items), written[2..]);
    assert!(rest.next_cursor.is_empty());

    // Newest-first resumes below the cursor: the new writes sit above it.
    let mut older = resumed(newest.clone(), &newest_first.next_cursor);
    older.limit = 50;
    let older = svc.list(older.clone()).await;
    assert_eq!(ids(&older.items), [written[1], written[0]]);

    // Replaying a cursor is idempotent.
    let replay = svc.list(resumed(oldest, &first.next_cursor)).await;
    assert_eq!(ids(&replay.items), written[2..4]);
    let replay = svc.list(resumed(newest, &newest_first.next_cursor)).await;
    assert_eq!(ids(&replay.items), [written[1], written[0]]);

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_order_holds_across_page_boundaries() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    let mut written = Vec::new();
    for index in 0..7 {
        written.push(
            svc.encode(SPACE_A, &format!("ordered memory number {index}"))
                .await,
        );
    }

    for (dir, expected) in [
        (MemoryListDirWire::Asc, written.clone()),
        (
            MemoryListDirWire::Desc,
            written.iter().rev().copied().collect(),
        ),
    ] {
        for limit in [1, 2, 3, 6, 7] {
            let base = list_request(SPACE_A, dir, limit);
            let mut cursor = Vec::new();
            let mut walked: Vec<MemoryListItem> = Vec::new();
            let mut pages = 0;
            loop {
                let page = svc.list(resumed(base.clone(), &cursor)).await;
                pages += 1;
                assert!(page.items.len() <= limit as usize);
                walked.extend(page.items);
                if page.next_cursor.is_empty() {
                    break;
                }
                cursor = page.next_cursor;
                assert!(pages <= written.len(), "paging terminates");
            }
            assert_eq!(ids(&walked), expected, "{dir:?} limit {limit}");
            assert_eq!(pages, written.len().div_ceil(limit as usize));
            assert!(walked.windows(2).all(|pair| match dir {
                MemoryListDirWire::Asc => {
                    pair[0].ingested_at <= pair[1].ingested_at
                }
                MemoryListDirWire::Desc => {
                    pair[0].ingested_at >= pair[1].ingested_at
                }
            }));
        }
    }

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_filters() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    let mut written = Vec::new();
    for index in 0..4 {
        written.push(
            svc.encode(SPACE_A, &format!("filtered memory number {index}"))
                .await,
        );
    }
    let all = svc
        .list(list_request(SPACE_A, MemoryListDirWire::Asc, 50))
        .await;
    assert_eq!(ids(&all.items), written);
    let created: Vec<u64> = all.items.iter().map(|item| item.ingested_at).collect();
    let kind = all.items[0].kind;
    assert!(all.items.iter().all(|item| item.kind == kind));
    assert!(all.items.iter().all(|item| item.session_id == 0));
    assert!(all.items.iter().all(|item| item.created_at.is_none()));

    // Kinds: the encoded kind lists everything, another kind lists nothing.
    let wire_kind = match kind {
        0 => MemoryKindWire::Episodic,
        1 => MemoryKindWire::Semantic,
        _ => MemoryKindWire::Consolidated,
    };
    let other_kind = if kind == 0 {
        MemoryKindWire::Semantic
    } else {
        MemoryKindWire::Episodic
    };
    let mut same = list_request(SPACE_A, MemoryListDirWire::Asc, 50);
    same.kinds = vec![wire_kind];
    assert_eq!(ids(&svc.list(same).await.items), written);
    let mut other = list_request(SPACE_A, MemoryListDirWire::Asc, 50);
    other.kinds = vec![other_kind];
    let other = svc.list(other).await;
    assert!(other.items.is_empty() && other.next_cursor.is_empty());

    // Created-time range: both bounds are inclusive; 0 means unbounded.
    let ranged = |from: u64, to: u64| {
        let mut request = list_request(SPACE_A, MemoryListDirWire::Asc, 50);
        request.from_unix_nanos = from;
        request.to_unix_nanos = to;
        request
    };
    assert_eq!(
        ids(&svc.list(ranged(created[1], created[2])).await.items),
        written[1..3]
    );
    assert_eq!(
        ids(&svc.list(ranged(created[1], created[1])).await.items),
        [written[1]]
    );
    assert_eq!(
        ids(&svc.list(ranged(created[2], 0)).await.items),
        written[2..]
    );
    assert_eq!(
        ids(&svc.list(ranged(0, created[1])).await.items),
        written[..2]
    );
    assert!(svc.list(ranged(created[3] + 1, 0)).await.items.is_empty());

    // A range page resumes inside the range.
    let mut first = ranged(created[0], created[2]);
    first.limit = 2;
    let page = svc.list(first.clone()).await;
    assert_eq!(ids(&page.items), written[..2]);
    let tail = svc.list(resumed(first, &page.next_cursor)).await;
    assert_eq!(ids(&tail.items), [written[2]]);
    assert!(tail.next_cursor.is_empty());

    // The full salience band admits every memory.
    let mut band = list_request(SPACE_A, MemoryListDirWire::Asc, 50);
    band.salience_min = 0.0;
    band.salience_max = 1.0;
    assert_eq!(ids(&svc.list(band).await.items), written);

    // Every filter the listing cannot serve from its index is refused.
    let mut refusals: Vec<(MemoryListRequest, &str)> = Vec::new();
    let mut by_salience = list_request(SPACE_A, MemoryListDirWire::Asc, 10);
    by_salience.sort = MemoryListSortWire::Salience;
    refusals.push((by_salience, "sort"));
    let mut by_occurred = list_request(SPACE_A, MemoryListDirWire::Asc, 10);
    by_occurred.time_axis = MemoryListTimeAxisWire::Occurred;
    refusals.push((by_occurred, "occurred_at"));
    let mut by_text = list_request(SPACE_A, MemoryListDirWire::Asc, 10);
    by_text.text_contains = "memory".into();
    refusals.push((by_text, "text filter"));
    let mut inverted_band = list_request(SPACE_A, MemoryListDirWire::Asc, 10);
    inverted_band.salience_min = 0.9;
    inverted_band.salience_max = 0.1;
    refusals.push((inverted_band, "salience_min"));
    let mut nan_band = list_request(SPACE_A, MemoryListDirWire::Asc, 10);
    nan_band.salience_max = f32::NAN;
    refusals.push((nan_band, "salience_max"));
    refusals.push((ranged(created[2], created[1]), "from_unix_nanos"));
    let mut many_kinds = list_request(SPACE_A, MemoryListDirWire::Asc, 10);
    many_kinds.kinds = vec![MemoryKindWire::Episodic; 65];
    refusals.push((many_kinds, "kinds"));
    for (request, mentions) in refusals {
        let refused = svc.refused(RequestBody::MemoryList(request)).await;
        assert_invalid(&refused, mentions);
    }

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_include_tombstoned() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    let mut written = Vec::new();
    for index in 0..3 {
        written.push(
            svc.encode(SPACE_A, &format!("tombstone memory number {index}"))
                .await,
        );
    }
    svc.forget(SPACE_A, written[1]).await;

    let live = svc
        .list(list_request(SPACE_A, MemoryListDirWire::Asc, 50))
        .await;
    assert_eq!(ids(&live.items), [written[0], written[2]]);

    // The timeline drops a memory when it is forgotten, so listing with
    // tombstones still enumerates only the active memories.
    let mut with_tombstoned = list_request(SPACE_A, MemoryListDirWire::Asc, 50);
    with_tombstoned.include_tombstoned = true;
    let listed = svc.list(with_tombstoned.clone()).await;
    assert_eq!(ids(&listed.items), [written[0], written[2]]);
    assert!(listed.items.iter().all(|item| item.state == 0));

    with_tombstoned.limit = 1;
    let first = svc.list(with_tombstoned.clone()).await;
    assert_eq!(ids(&first.items), [written[0]]);
    let second = svc.list(resumed(with_tombstoned, &first.next_cursor)).await;
    assert_eq!(ids(&second.items), [written[2]]);
    assert!(second.next_cursor.is_empty());

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_list_opens_each_subjects_text() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    let mut expected = HashMap::new();
    let mut owner = Conn::space_bound(&server, SPACE_A).await;
    for (subject, text) in [
        (Some("alice"), "alice prefers green tea"),
        (Some("bob"), "bob prefers black coffee"),
        (None, "the space itself remembers the office address"),
        (Some("alice"), "alice walks to work"),
        (Some("carol@example"), "carol keeps a vegetable garden"),
    ] {
        let id = match subject {
            Some(subject) => svc.encode_as(SPACE_A, subject, text).await,
            None => owner.encode_with_scope(None, text).await,
        };
        expected.insert(id, text.to_owned());
    }
    drop(owner);

    for reader in ["", "alice", "bob", "dave"] {
        let mut request = list_request(SPACE_A, MemoryListDirWire::Asc, 50);
        request.act_as = act_as_subject(SPACE_A, reader);
        let page = svc.list(request).await;
        let listed: HashMap<u128, String> = page
            .items
            .into_iter()
            .map(|item| (item.memory_id, item.text))
            .collect();
        assert_eq!(
            listed, expected,
            "a reader acting as `{reader}` lists every subject's memory with its own text"
        );
    }

    // A page boundary between subjects opens each text under its own key.
    let mut paged = list_request(SPACE_A, MemoryListDirWire::Desc, 2);
    paged.act_as = act_as(SPACE_A);
    let mut cursor = Vec::new();
    let mut seen = HashMap::new();
    loop {
        paged.cursor = cursor;
        let page = svc.list(paged.clone()).await;
        for item in page.items {
            assert!(seen.insert(item.memory_id, item.text).is_none());
        }
        if page.next_cursor.is_empty() {
            break;
        }
        cursor = page.next_cursor;
    }
    assert_eq!(seen, expected);

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn act_as_reads_only_the_named_space() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    svc.create_space(SPACE_B).await;
    let a_memory = svc.encode(SPACE_A, "space a keeps the blue notebook").await;
    let b_memory = svc.encode(SPACE_B, "space b keeps the red notebook").await;
    let a_subject = Conn::create_subject(&server, SPACE_A).await;
    let b_subject = Conn::create_subject(&server, SPACE_B).await;
    let a_claim = Conn::claim(
        &server,
        SPACE_A,
        a_subject,
        "tenant_read_edges:keeps",
        "blue",
        a_memory,
    )
    .await;
    let b_claim = Conn::claim(
        &server,
        SPACE_B,
        b_subject,
        "tenant_read_edges:keeps",
        "red",
        b_memory,
    )
    .await;

    for (space, subject, memory, claim, foreign_claim, text) in [
        (
            SPACE_A,
            a_subject,
            a_memory,
            a_claim,
            b_claim,
            "space a keeps the blue notebook",
        ),
        (
            SPACE_B,
            b_subject,
            b_memory,
            b_claim,
            a_claim,
            "space b keeps the red notebook",
        ),
    ] {
        let page = svc
            .list(list_request(space, MemoryListDirWire::Desc, 50))
            .await;
        assert_eq!(ids(&page.items), [memory]);
        assert_eq!(page.items[0].text, text);
        assert_eq!(page.items[0].space_id, space_id(space));

        let listed = svc
            .statement_list(statement_list_request(space, subject, 50))
            .await;
        assert_eq!(
            listed
                .items
                .iter()
                .map(|item| item.statement_id)
                .collect::<Vec<_>>(),
            [claim]
        );
        match svc.call(get_request(space, claim, false)).await {
            (_, ResponseBody::StatementGet(got)) => assert_eq!(got.statement.statement_id, claim),
            other => panic!("STATEMENT_GET of the space's own claim: {other:?}"),
        }
        assert_not_found(&svc.refused(get_request(space, foreign_claim, false)).await);
        assert_not_found(&svc.refused(get_request(space, foreign_claim, true)).await);
        assert_not_found(
            &svc.refused(history_request(space, foreign_claim, 10, Vec::new()))
                .await,
        );
    }

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_read_of_an_uncreated_space_is_space_not_found() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    let memory = svc.encode(SPACE_A, "a memory in a created space").await;
    let subject = Conn::create_subject(&server, SPACE_A).await;
    let claim = Conn::claim(
        &server,
        SPACE_A,
        subject,
        "tenant_read_edges:keeps",
        "memory",
        memory,
    )
    .await;

    let missing = svc
        .refused(encode_request(
            act_as_subject(UNCREATED, DEFAULT_CONTRIBUTOR),
            "no generation holds this",
        ))
        .await;
    let reads = [
        (
            "MEMORY_LIST",
            RequestBody::MemoryList(list_request(UNCREATED, MemoryListDirWire::Desc, 10)),
        ),
        ("STATEMENT_GET", get_request(UNCREATED, claim, false)),
        ("STATEMENT_GET follow", get_request(UNCREATED, claim, true)),
        (
            "STATEMENT_HISTORY",
            history_request(UNCREATED, claim, 10, Vec::new()),
        ),
        (
            "STATEMENT_LIST",
            RequestBody::StatementList(statement_list_request(UNCREATED, subject, 10)),
        ),
    ];
    for (kind, request) in reads {
        let refused = svc.refused(request).await;
        assert_eq!(
            (refused.code, &refused.message),
            (missing.code, &missing.message),
            "{kind} of an uncreated space is refused as ENCODE is"
        );
    }

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn statement_reads_of_unknown_and_sibling_ids() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    svc.create_space(SPACE_B).await;
    let memory = svc
        .encode(SPACE_A, "the user drinks tea every morning")
        .await;
    let subject = Conn::create_subject(&server, SPACE_A).await;
    let claim = Conn::claim(
        &server,
        SPACE_A,
        subject,
        "tenant_read_edges:likes",
        "tea",
        memory,
    )
    .await;

    for unknown in [[0u8; 16], [0xEE; 16], *uuid::Uuid::now_v7().as_bytes()] {
        for follow in [false, true] {
            assert_not_found(&svc.refused(get_request(SPACE_A, unknown, follow)).await);
        }
        assert_not_found(
            &svc.refused(history_request(SPACE_A, unknown, 10, Vec::new()))
                .await,
        );
    }
    for follow in [false, true] {
        assert_not_found(&svc.refused(get_request(SPACE_B, claim, follow)).await);
    }
    assert_not_found(
        &svc.refused(history_request(SPACE_B, claim, 10, Vec::new()))
            .await,
    );
    assert!(svc
        .statement_list(statement_list_request(SPACE_B, subject, 10))
        .await
        .items
        .is_empty());

    // A claim of an exact space is never superseded, so following
    // supersession returns the claim itself.
    match svc.call(get_request(SPACE_A, claim, true)).await {
        (opcode, ResponseBody::StatementGet(got))
            if opcode == Opcode::StatementGetResp.as_u16() =>
        {
            assert!(!got.returned_via_supersession);
            assert_eq!(got.statement.statement_id, claim);
            assert_eq!(got.statement.chain_root, claim);
        }
        other => panic!("STATEMENT_GET follow_supersession: {other:?}"),
    }

    // History: one version, limit bounds, and cursor validation.
    for limit in [0, STATEMENT_LIST_MAX_LIMIT + 1] {
        assert_invalid(
            &svc.refused(history_request(SPACE_A, claim, limit, Vec::new()))
                .await,
            "limit",
        );
    }
    match svc
        .call(history_request(SPACE_A, claim, 1, Vec::new()))
        .await
    {
        (_, ResponseBody::StatementHistory(history)) => {
            assert_eq!(history.total_versions, 1);
            assert_eq!(history.chain_root, claim);
            assert_eq!(history.items.len(), 1);
            assert!(history.next_cursor.is_empty());
        }
        other => panic!("STATEMENT_HISTORY: {other:?}"),
    }
    for bad in [vec![0xFF], vec![1; 42], vec![0; 41]] {
        assert_invalid(
            &svc.refused(history_request(SPACE_A, claim, 10, bad)).await,
            "cursor",
        );
    }

    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn statement_list_pages_and_refuses_tampered_cursors() {
    let (_dir, server) = started().await;
    let mut svc = Conn::service(&server).await;
    svc.create_space(SPACE_A).await;
    svc.create_space(SPACE_B).await;
    let memory = svc.encode(SPACE_A, "the user keeps several facts").await;
    let subject = Conn::create_subject(&server, SPACE_A).await;
    let mut claims = HashSet::new();
    for (index, predicate) in [
        "tenant_read_edges:a",
        "tenant_read_edges:b",
        "tenant_read_edges:c",
        "tenant_read_edges:d",
        "tenant_read_edges:e",
    ]
    .iter()
    .enumerate()
    {
        claims.insert(
            Conn::claim(
                &server,
                SPACE_A,
                subject,
                predicate,
                &format!("value {index}"),
                memory,
            )
            .await,
        );
    }
    let b_memory = svc.encode(SPACE_B, "space b keeps one fact").await;
    let b_subject = Conn::create_subject(&server, SPACE_B).await;
    Conn::claim(
        &server,
        SPACE_B,
        b_subject,
        "tenant_read_edges:a",
        "value b",
        b_memory,
    )
    .await;

    for limit in [0, STATEMENT_LIST_MAX_LIMIT + 1] {
        assert_invalid(
            &svc.refused(RequestBody::StatementList(statement_list_request(
                SPACE_A, subject, limit,
            )))
            .await,
            "limit",
        );
    }
    let at_max = svc
        .statement_list(statement_list_request(
            SPACE_A,
            subject,
            STATEMENT_LIST_MAX_LIMIT,
        ))
        .await;
    assert_eq!(at_max.items.len(), claims.len());
    assert!(at_max.next_cursor.is_empty());

    for limit in [1, 2, 4, 5] {
        let mut request = statement_list_request(SPACE_A, subject, limit);
        let mut walked = Vec::new();
        loop {
            let page = svc.statement_list(request.clone()).await;
            assert!(page.items.len() <= limit as usize);
            assert_eq!(page.cumulative_count as usize, page.items.len());
            walked.extend(page.items.iter().map(|item| item.statement_id));
            if page.next_cursor.is_empty() {
                break;
            }
            request.cursor = page.next_cursor;
            assert!(walked.len() <= claims.len(), "paging terminates");
        }
        assert_eq!(
            walked.len(),
            claims.len(),
            "limit {limit} lists each claim once"
        );
        assert_eq!(walked.iter().copied().collect::<HashSet<_>>(), claims);
    }

    let base = statement_list_request(SPACE_A, subject, 2);
    let cursor = svc.statement_list(base.clone()).await.next_cursor;
    assert!(!cursor.is_empty());
    let mut bad_cursors = vec![
        vec![0xFF],
        cursor[..cursor.len() - 1].to_vec(),
        [cursor.as_slice(), &[0]].concat(),
    ];
    for index in [0, 1, 5, 21] {
        let mut tampered = cursor.clone();
        tampered[index] ^= 0x01;
        bad_cursors.push(tampered);
    }
    for bad in bad_cursors {
        let mut request = base.clone();
        request.cursor = bad;
        let refused = svc.refused(RequestBody::StatementList(request)).await;
        assert_invalid(&refused, "cursor");
    }

    let mut changed_filter = base.clone();
    changed_filter.min_confidence = 0.5;
    changed_filter.cursor = cursor.clone();
    assert_invalid(
        &svc.refused(RequestBody::StatementList(changed_filter))
            .await,
        "cursor",
    );
    let mut foreign = statement_list_request(SPACE_B, subject, 2);
    foreign.cursor = cursor;
    assert_invalid(
        &svc.refused(RequestBody::StatementList(foreign)).await,
        "cursor",
    );

    drop(svc);
    server.stop().await;
}

/// Every listed row is whole: its text is the text written under its id, it
/// belongs to the listed space, and the page is newest-first without repeats.
fn assert_consistent_page(
    page: &MemoryListResponseFrame,
    space: &str,
    known: &Mutex<HashMap<u128, String>>,
) {
    let known = known.lock().expect("written texts");
    let mut seen = HashSet::new();
    for item in &page.items {
        assert!(seen.insert(item.memory_id), "a page repeats no memory");
        assert_eq!(item.space_id, space_id(space));
        assert_eq!(item.state, 0);
        assert!(
            item.text.starts_with(space) && item.text.contains(" writer "),
            "a listed text is one a writer of {space} wrote: {item:?}"
        );
        if let Some(text) = known.get(&item.memory_id) {
            assert_eq!(&item.text, text);
        }
    }
    assert!(page
        .items
        .windows(2)
        .all(|pair| pair[0].ingested_at >= pair[1].ingested_at));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_writes_and_lists_stay_consistent() {
    const WRITERS_PER_SPACE: usize = 3;
    const WRITES_PER_WRITER: usize = 10;

    let (_dir, server) = started().await;
    let mut setup = Conn::service(&server).await;
    setup.create_space(SPACE_A).await;
    setup.create_space(SPACE_B).await;
    let known: Arc<Mutex<HashMap<u128, String>>> = Arc::default();

    let mut tasks = Vec::new();
    for space in [SPACE_A, SPACE_B] {
        for writer in 0..WRITERS_PER_SPACE {
            let mut conn = Conn::service(&server).await;
            let known = Arc::clone(&known);
            tasks.push(tokio::spawn(async move {
                let mut mine = Vec::new();
                for index in 0..WRITES_PER_WRITER {
                    let text = format!("{space} writer {writer} memory {index}");
                    let id = conn.encode(space, &text).await;
                    known.lock().expect("written texts").insert(id, text);
                    mine.push(id);
                    let page = conn
                        .list(list_request(
                            space,
                            MemoryListDirWire::Desc,
                            MEMORY_LIST_MAX_LIMIT,
                        ))
                        .await;
                    assert_consistent_page(&page, space, &known);
                    let listed: HashSet<u128> = ids(&page.items).into_iter().collect();
                    assert!(
                        mine.iter().all(|id| listed.contains(id)),
                        "a writer lists every memory it has written"
                    );
                }
                mine
            }));
        }
        // A pager walks the space in small pages while the writers run.
        let mut conn = Conn::service(&server).await;
        let known = Arc::clone(&known);
        tasks.push(tokio::spawn(async move {
            for _ in 0..5 {
                let mut request = list_request(space, MemoryListDirWire::Desc, 3);
                let mut walked = Vec::new();
                loop {
                    let page = conn.list(request.clone()).await;
                    assert_consistent_page(&page, space, &known);
                    if let (Some(last), Some(next)) = (walked.last(), page.items.first()) {
                        let last: &MemoryListItem = last;
                        assert!(
                            last.ingested_at >= next.ingested_at,
                            "a later page continues below the earlier one"
                        );
                    }
                    walked.extend(page.items);
                    if page.next_cursor.is_empty() {
                        break;
                    }
                    request.cursor = page.next_cursor;
                }
                let unique: HashSet<u128> = ids(&walked).into_iter().collect();
                assert_eq!(unique.len(), walked.len(), "paging repeats no memory");
            }
            Vec::new()
        }));
    }

    let written = tokio::time::timeout(CONCURRENCY_DEADLINE, async {
        let mut written = Vec::new();
        for task in tasks {
            written.push(task.await.expect("a concurrent client completed"));
        }
        written
    })
    .await
    .expect("concurrent writes and lists finish before the deadline");

    let mut expected: HashMap<&str, HashSet<u128>> = HashMap::new();
    for (index, ids) in written.into_iter().enumerate() {
        let per_space = WRITERS_PER_SPACE + 1;
        let space = if index < per_space { SPACE_A } else { SPACE_B };
        expected.entry(space).or_default().extend(ids);
    }
    for space in [SPACE_A, SPACE_B] {
        let page = tokio::time::timeout(
            Duration::from_secs(10),
            setup.list(list_request(
                space,
                MemoryListDirWire::Desc,
                MEMORY_LIST_MAX_LIMIT,
            )),
        )
        .await
        .expect("the owner still answers after the concurrent run");
        assert_consistent_page(&page, space, &known);
        assert_eq!(
            ids(&page.items).into_iter().collect::<HashSet<_>>(),
            expected[space]
        );
        assert_eq!(page.items.len(), WRITERS_PER_SPACE * WRITES_PER_WRITER);
    }

    drop(setup);
    server.stop().await;
}
