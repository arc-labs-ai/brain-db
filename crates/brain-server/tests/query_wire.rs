//! Retrieval query introspection wire-op smoke tests.
//!
//! Drives the two query-introspection opcodes through the full
//! data-plane stack:
//!
//! - `QUERY_EXPLAIN`  (0x0161) — plan only → plan text.
//! - `QUERY_TRACE`    (0x0162) — plan + execute → trace text.
//!
#![cfg(target_os = "linux")]

use std::num::NonZeroU64;
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_protocol::{
    ActAs, EncodeRequest, ErrorCodeWire, ErrorResponse, QueryExplainRequest, QueryRequest,
    QueryTraceRequest, RecallRequest, RetrieverSelectionWire, RetrieverWire, SpaceCreateRequest,
    SpaceListRequest, WaitMode,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{
    start, start_with_real_keystore, start_with_real_keystore_drain_disabled, Server,
};

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers — copied from sibling *_wire.rs tests.
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
    let payload_len = u32::from_be_bytes([0, header[16], header[17], header[18]]) as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload");
    }
    let (frame, rest) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    debug_assert!(rest.is_empty());
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "query-tester".into(),
        supported_versions: vec![brain_protocol::VERSION],
        capabilities: HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        },
        client_connection_token: None,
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

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    round_trip_frame(
        client,
        Frame::new(req.opcode().as_u16(), FLAG_EOS, stream_id, req.encode()),
    )
    .await
}

/// How long a request is resent while the space owner refuses it as busy.
const BUSY_DEADLINE: Duration = Duration::from_secs(30);

/// Send `payload` as `opcode` on fresh stream ids until the space owner stops
/// refusing it as busy, waiting each refusal's `retry_after_ms` as a client must.
/// Every request sent here is a read or carries a request id, so a resend is
/// idempotent.
async fn round_trip_serving(
    client: &mut TcpStream,
    stream_ids: &mut impl Iterator<Item = u32>,
    opcode: Opcode,
    payload: Vec<u8>,
) -> (u16, ResponseBody) {
    let started = Instant::now();
    loop {
        let stream_id = stream_ids.next().expect("stream ids");
        let frame = Frame::new(opcode.as_u16(), FLAG_EOS, stream_id, payload.clone());
        let response = round_trip_frame(client, frame).await;
        let retry_after_ms = match &response.1 {
            ResponseBody::Error(error) if error.code == ErrorCodeWire::Overloaded as u16 => {
                error.retry_after_ms
            }
            _ => None,
        };
        match retry_after_ms {
            Some(wait_ms) if started.elapsed() < BUSY_DEADLINE => {
                tokio::time::sleep(Duration::from_millis(u64::from(wait_ms))).await;
            }
            _ => return response,
        }
    }
}

async fn round_trip_frame(client: &mut TcpStream, request: Frame) -> (u16, ResponseBody) {
    let stream_id = request.header.stream_id_u32();
    send_frame(client, request).await;
    let resp = read_one_frame(client).await;
    assert_eq!(resp.header.stream_id_u32(), stream_id);
    assert_eq!(resp.header.flags_u8() & FLAG_EOS, FLAG_EOS);
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        &resp.payload,
    )
    .expect("decode resp");
    (resp_opcode, body)
}

// ---------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------

fn sample_request_id() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}

fn text_only_query(text: &str) -> QueryRequest {
    QueryRequest {
        text: text.into(),
        entity_anchor: None,
        kind_filter: Vec::new(),
        predicate_filter: Vec::new(),
        session_filter: None,
        time_filter: None,
        as_of_record_time_unix_nanos: None,
        confidence_min: None,
        include_tombstoned: false,
        include_superseded: false,
        limit: 10,
        retrievers: RetrieverSelectionWire::Auto,
        fusion_config: None,
        request_id: sample_request_id(),
    }
}

fn explain(query: QueryRequest, act_as: Option<ActAs>) -> RequestBody {
    RequestBody::QueryExplain(QueryExplainRequest { query, act_as })
}

async fn connect(server: &Server, token: &[u8]) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, token).await;
    client
}

async fn create_space(client: &mut TcpStream) {
    let response = round_trip(
        client,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            request_id: sample_request_id(),
            act_as: None,
        }),
    )
    .await;
    assert!(
        matches!(&response, (opcode, ResponseBody::SpaceCreate(created))
            if *opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: {response:?}"
    );
}

fn prepare_namespace(data_dir: &std::path::Path) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("shard directories");
    let db =
        brain_metadata::MetadataDb::open(shard_root.join("metadata.redb")).expect("shard registry");
    let txn = db.write_txn().expect("write namespace");
    brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 1)
        .expect("register test namespace");
    txn.commit().expect("commit namespace");
}

async fn start_active_space(data_dir: &std::path::Path) -> (Server, TcpStream) {
    prepare_namespace(data_dir);
    let server = start_with_real_keystore(data_dir).await;
    let mut client = connect(&server, &server.token).await;
    create_space(&mut client).await;
    (server, client)
}

fn expect_error((opcode, body): (u16, ResponseBody), code: ErrorCodeWire) -> ErrorResponse {
    assert_eq!(opcode, Opcode::Error.as_u16(), "{body:?}");
    let ResponseBody::Error(error) = body else {
        panic!("expected ERROR, got {body:?}");
    };
    assert_eq!(error.code, code as u16, "{error:?}");
    error
}

/// Every file under `root` with its bytes, by path.
fn file_contents(
    root: &std::path::Path,
) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut files = std::collections::BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).expect("read generation directory") {
            let path = entry.expect("generation directory entry").path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let bytes = std::fs::read(&path).expect("read generation file");
                files.insert(path, bytes);
            }
        }
    }
    files
}

#[tokio::test(flavor = "current_thread")]
async fn query_explain_returns_plan_text_without_execution() {
    let data = tempfile::tempdir().expect("test data directory");
    prepare_namespace(data.path());
    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = connect(&server, &server.token).await;
    create_space(&mut client).await;
    let space = SpaceId::from(server.default_space);
    let encode = RequestBody::Encode(EncodeRequest {
        text: "Orchard apples ripen in autumn".into(),
        session_id: 73,
        request_id: sample_request_id(),
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    });
    let (opcode, body) = round_trip_serving(
        &mut client,
        &mut (3..).step_by(2),
        encode.opcode(),
        encode.encode(),
    )
    .await;
    assert_eq!(opcode, Opcode::EncodeResp.as_u16(), "{body:?}");
    drop(client);
    server.stop().await;

    let shard_root = data.path().join("0");
    let namespace = brain_storage::load_catalog(&shard_root)
        .expect("namespace catalog")
        .into_iter()
        .find(|entry| entry.name == "test")
        .expect("test namespace");
    let paths = brain_storage::NamespacePaths::at(&shard_root, namespace.uuid);
    let identity = {
        let db = brain_metadata::MetadataDb::open(paths.metadata_db()).expect("control metadata");
        let placements =
            brain_metadata::SpacePlacements::new(db.db(), namespace.uuid, NonZeroU64::MIN)
                .expect("placement index");
        let placement = placements
            .lookup(space)
            .expect("lookup")
            .expect("placement");
        assert!(matches!(
            placement.state(),
            brain_metadata::PlacementState::Active(_)
        ));
        placement.intent().identity()
    };
    let generation = brain_storage::SpaceGenerationPaths::new(&shard_root, &paths, identity)
        .expect("generation paths");

    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let token = server.mint("test", space.0.into_bytes(), bits::RECALL);
    let mut client = connect(&server, &token).await;
    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::SpaceList(SpaceListRequest {
            limit: 1,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SpaceListResp.as_u16(), "{body:?}");

    let before = file_contents(generation.root());
    assert!(before.contains_key(&generation.records()));
    let mut query = text_only_query("private-cue-explain-sentinel");
    query.limit = 0;
    query.session_filter = Some(vec![73]);
    let mut stream_ids = (3..).step_by(2);
    let mut explained = Vec::new();
    for _ in 0..2 {
        let request = explain(query.clone(), None);
        let (opcode, body) = round_trip_serving(
            &mut client,
            &mut stream_ids,
            request.opcode(),
            request.encode(),
        )
        .await;
        assert_eq!(opcode, Opcode::QueryExplainResp.as_u16(), "{body:?}");
        let ResponseBody::QueryExplain(response) = body else {
            panic!("expected plan text, got {body:?}");
        };
        explained.push(response);
    }
    assert_eq!(explained[0], explained[1], "EXPLAIN is a pure read");
    let response = explained.pop().expect("explained plan");
    let plan = response.plan_text;
    for expected in [
        "PhysicalPlan",
        &format!(
            "space={space_id} generation={generation}",
            space_id = space.0,
            generation = identity.generation()
        ),
        "effective_limit=50 cost=",
        "Hydrate include_edges=false",
        "Limit limit=50",
        "Filter predicate=filtered",
        "Access strategy=GenerationPostings",
        "If embedding is available choice=estimated/deferred",
        "Access strategy=ExactVectorScan",
        "Fuse rrf_k=",
    ] {
        assert!(plan.contains(expected), "missing {expected:?} in {plan}");
    }
    assert!(!plan.contains("cost=unknown"), "{plan}");
    assert!(response.estimated_cost_ms > 0.0, "{plan}");
    let header_cost = format!(
        "effective_limit=50 cost={:.3}ms",
        response.estimated_cost_ms
    );
    assert!(
        plan.contains(&header_cost),
        "missing {header_cost:?} in {plan}"
    );
    assert!(!plan.contains("private-cue-explain-sentinel"));
    assert!(!plan.contains("EXECUTION:"));
    assert!(
        file_contents(generation.root()) == before,
        "EXPLAIN changed the generation's files"
    );
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn query_explain_plans_graph_lane_and_refuses_statement_filters() {
    let data = tempfile::tempdir().expect("test data directory");
    let (server, mut client) = start_active_space(data.path()).await;
    let cue = "private-graph-cue";
    let mut query = text_only_query(cue);
    query.entity_anchor = Some([7; 16]);

    let (opcode, body) = round_trip(&mut client, 3, explain(query, None)).await;
    assert_eq!(opcode, Opcode::QueryExplainResp.as_u16(), "{body:?}");
    let ResponseBody::QueryExplain(explained) = body else {
        panic!("expected plan text, got {body:?}");
    };
    let plan = explained.plan_text;
    for expected in [
        "Fuse rrf_k=",
        "Access strategy=GenerationPostings",
        "Access strategy=Graph",
    ] {
        assert!(plan.contains(expected), "missing {expected:?} in {plan}");
    }
    assert!(!plan.contains(cue));

    let (opcode, body) = round_trip(
        &mut client,
        5,
        RequestBody::Recall(RecallRequest {
            cue_text: cue.into(),
            subject_name: String::new(),
            max_results: 10,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kind_filter: None,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: true,
            include_text: true,
            request_id: Some(sample_request_id()),
            txn_id: None,
            trace: false,
            act_as: None,
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::RecallResp.as_u16(), "{body:?}");

    let mut query = text_only_query(cue);
    query.predicate_filter = vec!["test:claim".into()];
    expect_error(
        round_trip(&mut client, 7, explain(query, None)).await,
        ErrorCodeWire::InvalidArgument,
    );

    drop(client);
    server.stop().await;
}

async fn session_filter_round_trip(
    client: &mut TcpStream,
    stream_ids: &mut impl Iterator<Item = u32>,
    request: RequestBody,
    sessions: Option<&[u64]>,
) -> (u16, ResponseBody) {
    let opcode = request.opcode();
    let payload = request.encode();
    let decoded = RequestBody::decode(opcode, &payload).expect("decode outgoing request");
    let encoded_sessions = match decoded {
        RequestBody::QueryExplain(request) => request.query.session_filter,
        RequestBody::Recall(request) => request.session_filter,
        other => panic!("unexpected request: {other:?}"),
    };
    assert_eq!(encoded_sessions.as_deref(), sessions, "outgoing {opcode:?}");
    round_trip_serving(client, stream_ids, opcode, payload).await
}

#[tokio::test(flavor = "current_thread")]
async fn query_explain_and_recall_agree_on_session_filters() {
    let data = tempfile::tempdir().expect("test data directory");
    let (server, mut client) = start_active_space(data.path()).await;
    let mut seeded = Vec::new();
    let mut stream_ids = (3..).step_by(2);
    for (session_id, text) in [
        (73, "Orchard apples ripen in autumn"),
        (74, "Orchard apples grow on trees"),
    ] {
        let encode = RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id,
            request_id: sample_request_id(),
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        });
        let (opcode, body) = round_trip_serving(
            &mut client,
            &mut stream_ids,
            encode.opcode(),
            encode.encode(),
        )
        .await;
        assert_eq!(opcode, Opcode::EncodeResp.as_u16(), "{body:?}");
        let ResponseBody::Encode(row) = body else {
            panic!("expected ENCODE response, got {body:?}");
        };
        assert_eq!(row.session_id, session_id);
        seeded.push(row.memory_id);
    }

    let mut outcomes = Vec::new();
    for (cue, sessions) in [
        ("orchard apples", None),
        ("orchard apples", Some(&[][..])),
        ("orchard apples", Some(&[73][..])),
        (" ", None),
        (" ", Some(&[][..])),
    ] {
        let mut query = text_only_query(cue);
        query.session_filter = sessions.map(<[u64]>::to_vec);
        let recall = RequestBody::Recall(RecallRequest {
            cue_text: cue.into(),
            subject_name: String::new(),
            max_results: query.limit,
            confidence_threshold: 0.0,
            session_filter: query.session_filter.clone(),
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kind_filter: None,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            request_id: Some(sample_request_id()),
            txn_id: None,
            trace: false,
            act_as: None,
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
        });
        let explained =
            session_filter_round_trip(&mut client, &mut stream_ids, explain(query, None), sessions)
                .await;
        let recalled =
            session_filter_round_trip(&mut client, &mut stream_ids, recall, sessions).await;

        if cue.trim().is_empty() {
            let errors = [explained, recalled].map(|response| {
                let error = expect_error(response, ErrorCodeWire::InvalidArgument);
                assert_eq!(error.code, 0x0040);
                assert_eq!(
                    error.details.and_then(|details| details.field).as_deref(),
                    Some("cue_text")
                );
                error.message
            });
            assert_eq!(errors[0], errors[1]);
            continue;
        }

        let (opcode, body) = explained;
        assert_eq!(opcode, Opcode::QueryExplainResp.as_u16(), "{body:?}");
        let ResponseBody::QueryExplain(plan) = body else {
            panic!("expected plan text, got {body:?}");
        };
        let (opcode, body) = recalled;
        assert_eq!(opcode, Opcode::RecallResp.as_u16(), "{body:?}");
        let ResponseBody::Recall(rows) = body else {
            panic!("expected RECALL response, got {body:?}");
        };
        assert!(rows.is_final);
        outcomes.push((
            plan.plan_text,
            rows.memories
                .iter()
                .map(|row| row.memory_id)
                .collect::<Vec<_>>(),
        ));
    }

    let [omitted, empty, filtered] = outcomes.as_slice() else {
        panic!("expected three successful selector cases");
    };
    assert_eq!(
        omitted, empty,
        "explicit empty sessions must match omitted sessions"
    );
    assert!(!omitted.0.contains("Filter predicate=filtered"));
    assert_eq!(omitted.1.len(), seeded.len());
    assert!(seeded.iter().all(|id| omitted.1.contains(id)));
    assert!(filtered.0.contains("Filter predicate=filtered"));
    assert_eq!(filtered.1, seeded[..1]);

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn query_explain_enforces_effective_scope() {
    let data = tempfile::tempdir().expect("test data directory");
    prepare_namespace(data.path());
    let server = start_with_real_keystore(data.path()).await;
    let target = SpaceId::derive_from_string("test", "explain-target");
    let owner_token = server.mint("test", target.0.into_bytes(), bits::FULL);
    let mut owner = connect(&server, &owner_token).await;
    create_space(&mut owner).await;
    let payload = "private-payload-explain-sentinel";
    let (opcode, body) = round_trip(
        &mut owner,
        3,
        RequestBody::Encode(EncodeRequest {
            text: payload.into(),
            session_id: 0,
            request_id: sample_request_id(),
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::EncodeResp.as_u16(), "{body:?}");

    let service = server.mint_with_may_act(
        "test",
        server.default_space,
        bits::RECALL | bits::ACT_AS,
        vec!["test".into()],
    );
    let mut client = connect(&server, &service).await;
    let selector = ActAs {
        namespace: "test".into(),
        space: "explain-target".into(),
        subject: String::new(),
        grant: bits::RECALL,
    };
    let mut query = text_only_query("explain scope");
    query.limit = u32::MAX;
    // The service principal's own space was never created.
    let never_created = expect_error(
        round_trip(&mut client, 1, explain(query.clone(), None)).await,
        ErrorCodeWire::InvalidArgument,
    );
    assert!(
        never_created.message.starts_with("space not found"),
        "{never_created:?}"
    );
    let (opcode, body) = round_trip(
        &mut client,
        3,
        explain(query.clone(), Some(selector.clone())),
    )
    .await;
    assert_eq!(opcode, Opcode::QueryExplainResp.as_u16(), "{body:?}");
    let ResponseBody::QueryExplain(response) = body else {
        panic!("expected delegated plan, got {body:?}");
    };
    assert!(response.plan_text.contains(&format!("space={}", target.0)));
    assert!(response.plan_text.contains("effective_limit=1000"));
    assert!(!response.plan_text.contains(payload));

    let mut denied = selector;
    denied.grant = 0;
    expect_error(
        round_trip(&mut client, 5, explain(query.clone(), Some(denied.clone()))).await,
        ErrorCodeWire::PermissionDenied,
    );

    denied.grant = bits::RECALL;
    denied.namespace = "outside-allowlist".into();
    expect_error(
        round_trip(&mut client, 7, explain(query, Some(denied))).await,
        ErrorCodeWire::ActAsDenied,
    );

    drop(client);
    drop(owner);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn query_trace_returns_execution_block() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::QueryTrace(QueryTraceRequest {
            query: text_only_query("budget pushback"),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::QueryTraceResp.as_u16());
    match body {
        ResponseBody::QueryTrace(r) => {
            assert!(r.trace_text.contains("PLAN:"));
            assert!(
                r.trace_text.contains("EXECUTION:"),
                "trace text should contain EXECUTION block — got: {}",
                r.trace_text,
            );
            assert!(r.trace_text.contains("TOTAL LATENCY"));
            assert!(r.total_latency_ms >= 0.0);
        }
        other => panic!("expected QueryTraceResp, got {other:?}"),
    }

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn query_no_signal_returns_error() {
    let data = tempfile::tempdir().expect("test data directory");
    let (server, mut client) = start_active_space(data.path()).await;
    let query = text_only_query("  ");
    let error = expect_error(
        round_trip(&mut client, 3, explain(query.clone(), None)).await,
        ErrorCodeWire::InvalidArgument,
    );
    assert_eq!(
        error.details.and_then(|details| details.field).as_deref(),
        Some("cue_text")
    );

    let mut query = query;
    query.session_filter = Some(vec![42]);
    let (opcode, body) = round_trip(&mut client, 5, explain(query, None)).await;
    assert_eq!(opcode, Opcode::QueryExplainResp.as_u16(), "{body:?}");
    let ResponseBody::QueryExplain(response) = body else {
        panic!("expected filter-only plan, got {body:?}");
    };
    assert!(response.plan_text.contains("estimate=exact(0)"));
    assert!(!response.plan_text.contains("ExactVectorScan"));

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn query_explicit_retriever_list_overflow_is_rejected() {
    let data = tempfile::tempdir().expect("test data directory");
    let (server, mut client) = start_active_space(data.path()).await;
    let mut query = text_only_query("topic");
    query.retrievers = RetrieverSelectionWire::Explicit(vec![
        RetrieverWire::Semantic,
        RetrieverWire::Lexical,
        RetrieverWire::Graph,
        RetrieverWire::Semantic,
    ]);
    let overflow = expect_error(
        round_trip(&mut client, 3, explain(query.clone(), None)).await,
        ErrorCodeWire::InvalidArgument,
    );
    assert!(overflow
        .message
        .contains("explicit retriever list exceeds 3 entries"));

    query.retrievers = RetrieverSelectionWire::Explicit(vec![RetrieverWire::Lexical]);
    let explicit = expect_error(
        round_trip(&mut client, 5, explain(query, None)).await,
        ErrorCodeWire::InvalidArgument,
    );
    assert!(explicit
        .message
        .contains("requires Auto retriever selection"));

    drop(client);
    server.stop().await;
}
