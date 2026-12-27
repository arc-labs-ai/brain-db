//! Retrieval query introspection wire-op smoke tests.
//!
//! Drives the two query-introspection opcodes through the full
//! data-plane stack:
//!
//! - `QUERY_EXPLAIN`  (0x0161) — plan only → plan text.
//! - `QUERY_TRACE`    (0x0162) — plan + execute → trace text.
//!
#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};

use brain_core::SpaceId;
use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::{GetCapabilitiesRequest, ResponseBody};
use brain_protocol::Frame;
use brain_protocol::{
    ActAs, AdminListMergeProposalsRequest, EncodeRequest, EncodeVectorDirectRequest,
    EntityCreateRequest, EntityGetRequest, ErrorCodeWire, ErrorResponse, EvidenceRefWire,
    MemoryKindWire, ObservationInput, PlanBudget, PlanRequest, PlanState, QueryExplainRequest,
    QueryRequest, QueryTraceRequest, ReasonRequest, RecallRequest, RelationCreateRequest,
    RelationListFromRequest, RelationSupersedeRequest, RetrieverSelectionWire, RetrieverWire,
    SchemaGetRequest, SessionListRequest, SpaceCreateRequest, SpaceListRequest, SpaceStatusRequest,
    SubscribeRequest, SubscriptionFilter, TxnBeginRequest, UnsubscribeRequest, WaitMode,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_derived;
mod support_harness;

use support_harness::{start_with_real_keystore, start_with_real_keystore_drain_disabled, Server};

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
            .expect("payload");
    }
    let (frame, rest) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    debug_assert!(rest.is_empty());
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    let frame = support_harness::with_request_envelope(frame);
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn exchange_hello(client: &mut TcpStream) {
    let hello = HelloPayload {
        client_id: "query-tester".into(),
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
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    exchange_hello(client).await;
    authenticate(client, token).await;
}

async fn authenticate(client: &mut TcpStream, token: &[u8]) {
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

/// Send `payload` as `opcode` on the next stream id and read its answer.
/// Readers never wait on a writer and these tests stay inside the write
/// lane's bounds, so no answer is Overloaded.
async fn round_trip_admitted(
    client: &mut TcpStream,
    stream_ids: &mut impl Iterator<Item = u32>,
    opcode: Opcode,
    payload: Vec<u8>,
) -> (u16, ResponseBody) {
    let stream_id = stream_ids.next().expect("stream ids");
    let frame = Frame::new(opcode.as_u16(), FLAG_EOS, stream_id, payload);
    let response = round_trip_frame(client, frame).await;
    if let ResponseBody::Error(error) = &response.1 {
        assert_ne!(
            error.code,
            ErrorCodeWire::Overloaded,
            "{opcode:?} answered Overloaded: {error:?}"
        );
    }
    response
}

async fn round_trip_frame(client: &mut TcpStream, request: Frame) -> (u16, ResponseBody) {
    let resp = exchange_frame(client, request).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_frame_body(&resp),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

async fn exchange_frame(client: &mut TcpStream, request: Frame) -> Frame {
    let stream_id = request.header.stream_id_u32();
    send_frame(client, request).await;
    let resp = read_one_frame(client).await;
    assert_eq!(resp.header.stream_id_u32(), stream_id);
    assert_eq!(resp.header.flags_u8() & FLAG_EOS, FLAG_EOS);
    resp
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
    }
}

/// A plan's text with the values of `fields` masked. The time a request has left and
/// the shard's measured costs move between two plans of the same query; the plan's
/// operators, paths and budgets do not.
fn plan_shape(plan: &str, fields: &[&str]) -> String {
    plan.lines()
        .map(|line| {
            line.split(' ')
                .map(
                    |token| match fields.iter().find(|field| token.starts_with(**field)) {
                        Some(field) => format!("{field}*"),
                        None => token.to_owned(),
                    },
                )
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n")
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
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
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
    assert_eq!(error.code, code, "{error:?}");
    error
}

type FileContents = BTreeMap<PathBuf, Vec<u8>>;

/// Every file under `root` with its bytes, by path.
fn file_contents(root: &Path) -> FileContents {
    let mut files = BTreeMap::new();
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

fn snapshot_file_changes(root: &Path, before: &mut FileContents) -> Vec<(&'static str, PathBuf)> {
    let after = file_contents(root);
    let relative = |path: &Path| {
        path.strip_prefix(root)
            .expect("file under root")
            .to_path_buf()
    };
    let mut changes = Vec::new();
    for (path, bytes) in before.iter() {
        match after.get(path) {
            None => changes.push(("removed", relative(path))),
            Some(current) if current != bytes => changes.push(("modified", relative(path))),
            Some(_) => {}
        }
    }
    for path in after.keys() {
        if !before.contains_key(path) {
            changes.push(("added", relative(path)));
        }
    }
    *before = after;
    changes
}

#[tokio::test(flavor = "current_thread")]
async fn internal_row_diagnostics_do_not_change_native_explain() {
    let data = tempfile::tempdir().expect("test data directory");
    prepare_namespace(data.path());
    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = connect(&server, &server.token).await;
    create_space(&mut client).await;
    let space = SpaceId::from(server.default_space);
    let encode = RequestBody::Encode(EncodeRequest {
        source_context: None,
        text: "Orchard apples ripen in autumn".into(),
        session_id: 73,
        txn_id: None,
        act_as: None,
        wait: WaitMode::Ack,
        allow_duplicates: false,
    });
    let (opcode, body) = round_trip_admitted(
        &mut client,
        &mut (3..).step_by(2),
        encode.opcode(),
        encode.encode(),
    )
    .await;
    assert_eq!(opcode, Opcode::EncodeResp.as_u16(), "{body:?}");
    drop(client);
    // No link work is left for the next boot to write into the generation.
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    support_derived::wait_hint_cleared(
        data.path(),
        "test",
        server.default_space,
        brain_metadata::SpaceWork::Links,
        scratch.path(),
    )
    .await;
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
    let root = generation.root();
    let mut snapshot = file_contents(root);

    use brain_planner::plan::recall::{
        EventDistinctProjection, EventOperand, EventOperation, EventOperator,
    };
    use brain_planner::query::{OperatorBudget, PhysicalPlan, QueryBudget, QueryScope};
    let exact = EventOperator::new(
        EventOperation::CountDistinct(EventOperand::default()),
        EventDistinctProjection::EventId,
    )
    .expect("exact row operator");
    let plan = exact
        .bind(QueryScope::from_authorized(identity), None)
        .expect("bound row operator");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let PhysicalPlan::Rows(internal) = PhysicalPlan::lower_rows(
        &plan,
        None,
        QueryBudget::new(OperatorBudget::new(128, 128, 4096, 16)),
        deadline,
    )
    .expect("physical row plan") else {
        panic!("expected a physical row plan");
    };
    let row_diagnostics = internal.explain_row_plan();
    assert!(row_diagnostics.contains("Aggregate"), "{row_diagnostics}");

    let server = start_with_real_keystore_drain_disabled(data.path()).await;
    let token = server.mint("test", space.0.into_bytes(), bits::RECALL);
    let mut client = connect(&server, &token).await;
    let startup_changes = snapshot_file_changes(root, &mut snapshot);
    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::SpaceList(SpaceListRequest {
            limit: 1,
            cursor: Vec::new(),
            spaces: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SpaceListResp.as_u16(), "{body:?}");
    let catalog_changes = snapshot_file_changes(root, &mut snapshot);
    assert!(snapshot.contains_key(&generation.records()));

    let (opcode, body) = round_trip(
        &mut client,
        3,
        RequestBody::SpaceStatus(SpaceStatusRequest { act_as: None }),
    )
    .await;
    assert!(
        matches!(&body, ResponseBody::SpaceStatus(_)) && opcode == Opcode::SpaceStatusResp.as_u16(),
        "SPACE_STATUS failed: {opcode:#06x} {body:?}"
    );
    let admission_changes = snapshot_file_changes(root, &mut snapshot);
    assert!(
        snapshot.contains_key(&generation.records()),
        "generation records missing after SPACE_STATUS: {admission_changes:?}"
    );

    let mut query = text_only_query("private-cue-explain-sentinel");
    query.limit = 0;
    query.session_filter = Some(vec![73]);
    let mut explained = Vec::new();
    let mut first_changes = Vec::new();
    for stream in [5, 7] {
        let request = explain(query.clone(), None);
        let frame = exchange_frame(
            &mut client,
            Frame::new(
                request.opcode().as_u16(),
                FLAG_EOS,
                stream,
                request.encode(),
            ),
        )
        .await;
        assert_eq!(frame.header.opcode_u16(), Opcode::QueryExplainResp.as_u16());
        let payload = support_harness::operation_frame_body(&frame);
        let map: ciborium::Value = ciborium::from_reader(payload).expect("native explain CBOR");
        let fields = map
            .as_map()
            .expect("explain map")
            .iter()
            .map(|(field, _)| field.as_text().expect("field name"))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(fields, ["estimated_cost_ms", "plan_text"].into());
        let ResponseBody::QueryExplain(response) =
            ResponseBody::decode(Opcode::QueryExplainResp, payload).expect("native explain")
        else {
            panic!("expected plan text");
        };
        explained.push(response);
        if stream == 5 {
            first_changes = snapshot_file_changes(root, &mut snapshot);
        }
    }
    // EXPLAIN records no cost and changes nothing: two plans differ only in the time left.
    let [first, second] = [&explained[0], &explained[1]].map(|response| {
        (
            plan_shape(&response.plan_text, &["share_us="]),
            response.estimated_cost_ms,
        )
    });
    assert_eq!(first, second, "EXPLAIN is a pure read");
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
        "Access strategy=Vector path=exact rows=",
        "Fuse rrf_k=",
    ] {
        assert!(plan.contains(expected), "missing {expected:?} in {plan}");
    }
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
    assert!(!plan.contains("Aggregate"), "{plan}");
    assert!(!plan.contains("RowPlan"), "{plan}");
    let second_changes = snapshot_file_changes(root, &mut snapshot);
    assert!(
        first_changes.is_empty() && second_changes.is_empty(),
        "EXPLAIN changed the generation's files (relative paths):\n\
         startup and authentication: {startup_changes:?}\n\
         SPACE_LIST (catalog): {catalog_changes:?}\n\
         SPACE_STATUS (exact-space admission): {admission_changes:?}\n\
         first QUERY_EXPLAIN: {first_changes:?}\n\
         second QUERY_EXPLAIN: {second_changes:?}"
    );
    let denied = server.mint("test", space.0.into_bytes(), bits::FORGET);
    let mut denied = connect(&server, &denied).await;
    expect_error(
        round_trip(&mut denied, 1, explain(query.clone(), None)).await,
        ErrorCodeWire::PermissionDenied,
    );
    query.include_superseded = true;
    expect_error(
        round_trip(&mut client, 9, explain(query, None)).await,
        ErrorCodeWire::InvalidArgument,
    );
    drop(denied);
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
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: brain_protocol::ops::memory::MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: true,
            include_text: true,
            txn_id: None,
            trace: false,
            act_as: None,
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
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
    round_trip_admitted(client, stream_ids, opcode, payload).await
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
            source_context: None,
            text: text.into(),
            session_id,
            txn_id: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        });
        let (opcode, body) = round_trip_admitted(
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
            kinds: Vec::new(),
            speaker: None,
            entity: None,
            state: brain_protocol::ops::memory::MemoryListStateWire::Current,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            txn_id: None,
            trace: false,
            act_as: None,
            scope: Default::default(),
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        });
        let explained =
            session_filter_round_trip(&mut client, &mut stream_ids, explain(query, None), sessions)
                .await;
        let recalled =
            session_filter_round_trip(&mut client, &mut stream_ids, recall, sessions).await;

        if cue.trim().is_empty() {
            let errors = [explained, recalled].map(|response| {
                let error = expect_error(response, ErrorCodeWire::InvalidArgument);
                assert_eq!(error.code as u16, 0x0040);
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
            plan_shape(&plan.plan_text, &["share_us=", "estimate_us=", "cost="]),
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
            source_context: None,
            text: payload.into(),
            session_id: 0,
            txn_id: None,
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

fn reason_request() -> RequestBody {
    RequestBody::Reason(ReasonRequest {
        observation: ObservationInput::ByText("deployment failed".into()),
        depth: 1,
        confidence_threshold: 0.5,
        session_filter: None,
        max_inferences: 5,
        budget_wall_time_ms: 1_000,
        txn_id: None,
        trace: false,
        act_as: None,
    })
}

async fn assert_refusal_codes(
    client: &mut TcpStream,
    requests: impl IntoIterator<Item = RequestBody>,
    code: u16,
) {
    for (stream_id, request) in (3..).step_by(2).zip(requests) {
        let request_opcode = request.opcode();
        let (opcode, body) = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            round_trip(client, stream_id, request),
        )
        .await
        .unwrap_or_else(|_| panic!("{request_opcode:?}: response deadline exceeded"));
        assert_eq!(
            opcode,
            Opcode::Error.as_u16(),
            "{request_opcode:?}: {body:?}"
        );
        let ResponseBody::Error(error) = body else {
            panic!("{request_opcode:?}: expected ERROR, got {body:?}");
        };
        assert_eq!(error.code as u16, code, "{request_opcode:?}: {error:?}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn space_refusal_missing_space_families() {
    let data = tempfile::tempdir().expect("test data directory");
    prepare_namespace(data.path());
    let server = start_with_real_keystore(data.path()).await;
    let nil = SpaceId::NIL.0.into_bytes();
    let token =
        server.mint_with_may_act("test", nil, bits::FULL | bits::ACT_AS, vec!["test".into()]);
    let mut client = connect(&server, &token).await;
    let (opcode, body) = round_trip(
        &mut client,
        1,
        RequestBody::SpaceList(SpaceListRequest {
            limit: 1,
            cursor: Vec::new(),
            spaces: Vec::new(),
            act_as: Some(ActAs {
                namespace: "test".into(),
                space: "refusal-fixture".into(),
                subject: String::new(),
                grant: bits::RECALL,
            }),
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SpaceListResp.as_u16(), "{body:?}");

    let stores = data.path().join("0").join(brain_storage::NS_DIR);
    let snapshot = || match stores
        .try_exists()
        .expect("check namespace store directory")
    {
        true => file_contents(&stores),
        false => Default::default(),
    };
    let before = snapshot();

    let requests = [
        RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: "rejected record".into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }),
        RequestBody::EntityGet(EntityGetRequest {
            entity_id: sample_request_id(),
            act_as: None,
        }),
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "test".into(),
            version: 1,
            act_as: None,
        }),
        RequestBody::SessionList(SessionListRequest {
            limit: 10,
            cursor: Vec::new(),
            act_as: None,
        }),
        explain(text_only_query("deployment failed"), None),
        reason_request(),
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id: sample_request_id(),
            timeout_seconds: 30,
            act_as: None,
        }),
        RequestBody::GetCapabilities(GetCapabilitiesRequest::default()),
        RequestBody::AdminListMergeProposals(AdminListMergeProposalsRequest { limit: 10 }),
        RequestBody::Subscribe(SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: Some(vec![nil]),
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 16,
            act_as: None,
        }),
        RequestBody::Unsubscribe(UnsubscribeRequest {
            target_stream_id: 21,
        }),
    ];
    assert_refusal_codes(&mut client, requests, 0x004D).await;
    assert!(
        snapshot() == before,
        "refused operations changed namespace store files"
    );

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn space_refusal_delegated_unsubscribe_uses_only_the_local_target() {
    use std::time::Duration;

    let data = tempfile::tempdir().expect("test data directory");
    prepare_namespace(data.path());
    let server = start_with_real_keystore(data.path()).await;
    let space_name = "delegated-subscription";
    let space = SpaceId::derive_from_string("test", space_name)
        .0
        .into_bytes();
    let owner_token = server.mint("test", space, bits::FULL);
    let mut owner = connect(&server, &owner_token).await;
    create_space(&mut owner).await;

    let nil = SpaceId::NIL.0.into_bytes();
    let token =
        server.mint_with_may_act("test", nil, bits::FULL | bits::ACT_AS, vec!["test".into()]);
    let mut client = connect(&server, &token).await;
    let mut other = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect second client");
    exchange_hello(&mut other).await;
    let subscribe = RequestBody::Subscribe(SubscribeRequest {
        filter: SubscriptionFilter {
            session_filter: None,
            kinds: None,
            similar_to: None,
            spaces: Some(vec![space]),
            memory_ids: None,
        },
        include_history: false,
        from_cursor: None,
        max_inflight: 16,
        act_as: Some(ActAs {
            namespace: "test".into(),
            space: space_name.into(),
            subject: String::new(),
            grant: bits::RECALL,
        }),
    });
    let unsubscribe =
        |target_stream_id| RequestBody::Unsubscribe(UnsubscribeRequest { target_stream_id });

    tokio::time::timeout(Duration::from_secs(5), async {
        for stream in [1, 3] {
            send_frame(
                &mut client,
                Frame::new(
                    Opcode::SubscribeReq.as_u16(),
                    FLAG_EOS,
                    stream,
                    subscribe.encode(),
                ),
            )
            .await;
            let opening = read_one_frame(&mut client).await;
            assert_eq!(opening.header.stream_id_u32(), stream);
            assert!(
                support_harness::is_subscription_opener(&opening),
                "{opening:?}"
            );
        }

        expect_error(
            round_trip(&mut client, 5, unsubscribe(99)).await,
            ErrorCodeWire::SpaceRequired,
        );
        expect_error(
            round_trip(&mut other, 1, unsubscribe(1)).await,
            ErrorCodeWire::NotAuthenticated,
        );
        authenticate(&mut other, &token).await;
        expect_error(
            round_trip(&mut other, 3, unsubscribe(1)).await,
            ErrorCodeWire::SpaceRequired,
        );

        for (target, request_stream) in [(1, 7), (3, 9)] {
            send_frame(
                &mut client,
                Frame::new(
                    Opcode::UnsubscribeReq.as_u16(),
                    FLAG_EOS,
                    request_stream,
                    unsubscribe(target).encode(),
                ),
            )
            .await;

            let mut ack = false;
            let mut eos = false;
            for _ in 0..2 {
                let frame = read_one_frame(&mut client).await;
                assert_eq!(frame.header.flags_u8() & FLAG_EOS, FLAG_EOS);
                match frame.header.stream_id_u32() {
                    stream if stream == request_stream => {
                        assert!(!ack, "duplicate unsubscribe ACK");
                        assert_eq!(frame.header.opcode_u16(), Opcode::UnsubscribeResp.as_u16());
                        let ResponseBody::Unsubscribe(response) = ResponseBody::decode(
                            Opcode::UnsubscribeResp,
                            support_harness::operation_frame_body(&frame),
                        )
                        .expect("decode unsubscribe ACK") else {
                            panic!("expected unsubscribe ACK");
                        };
                        assert_eq!(response.target_stream_id, target);
                        assert_eq!(response.final_cursor, None);
                        ack = true;
                    }
                    stream if stream == target => {
                        assert!(!eos, "duplicate subscription EOS");
                        assert_eq!(frame.header.opcode_u16(), Opcode::SubscribeEvent.as_u16());
                        assert!(frame.payload.is_empty());
                        eos = true;
                    }
                    stream => panic!("unexpected frame on stream {stream}"),
                }
            }
            assert!(ack && eos);
        }

        expect_error(
            round_trip(&mut client, 11, unsubscribe(1)).await,
            ErrorCodeWire::SpaceRequired,
        );
    })
    .await
    .expect("subscription cancellation deadline");

    drop((client, other, owner));
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn space_refusal_unsupported_exact_space() {
    let data = tempfile::tempdir().expect("test data directory");
    let (server, mut client) = start_active_space(data.path()).await;
    let mut vector = vec![0.0; brain_embed::VECTOR_DIM];
    vector[0] = 1.0;
    let requests = [
        RequestBody::QueryTrace(QueryTraceRequest {
            query: text_only_query("deployment failed"),
            act_as: None,
        }),
        RequestBody::EncodeVectorDirect(EncodeVectorDirectRequest {
            source_context: None,
            text: "deployment failed".into(),
            vector,
            model_fingerprint: [0; 16],
            session_id: 0,
            kind: MemoryKindWire::Episodic,
            salience_hint: 0.5,
            edges: vec![],
            txn_id: None,
            deduplicate: false,
            act_as: None,
        }),
    ];
    assert_refusal_codes(&mut client, requests, 0x004E).await;

    let plan = RequestBody::Plan(PlanRequest {
        start: PlanState::ByMemoryId(0),
        goal: PlanState::ByMemoryId(0),
        budget: PlanBudget {
            max_steps: 10,
            max_wall_time_ms: 1_000,
            max_branches_explored: 8,
        },
        strategy_hint: None,
        session_filter: None,
        txn_id: None,
        trace: false,
        act_as: None,
    });

    let (_, body) = round_trip(&mut client, 7, plan).await;
    let ResponseBody::Plan(frame) = body else {
        panic!("{body:?}")
    };
    assert!(frame.is_final);
    assert_eq!(
        frame.plan_status,
        Some(brain_protocol::envelope::response::PlanStatus::NoPathFound)
    );

    let reason = reason_request();
    send_frame(
        &mut client,
        Frame::new(reason.opcode().as_u16(), FLAG_EOS, 9, reason.encode()),
    )
    .await;
    for final_frame in [false, true] {
        let frame = read_one_frame(&mut client).await;
        assert_eq!(frame.header.stream_id_u32(), 9);
        assert_eq!(frame.header.flags_u8() & FLAG_EOS != 0, final_frame);
        let body = ResponseBody::decode(
            Opcode::ReasonResp,
            support_harness::operation_frame_body(&frame),
        )
        .unwrap();
        let ResponseBody::Reason(response) = body else {
            panic!("{body:?}")
        };
        assert_eq!(response.is_final, final_frame);
        if final_frame {
            assert_eq!(
                response.reason_status,
                Some(brain_protocol::envelope::response::ReasonStatus::Complete)
            );
        } else {
            assert!(response.inferences[0].supporting_memories.is_empty());
            assert!(response.inferences[0].contradicting_memories.is_empty());
        }
    }

    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn space_refusal_relation_properties() {
    let data = tempfile::tempdir().expect("test data directory");
    let (server, mut owner) = start_active_space(data.path()).await;
    let (_, upload) = round_trip(
        &mut owner,
        101,
        RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
            schema_document: "namespace test\ndefine entity_type Person {}".into(),
            dry_run: false,
            act_as: None,
            scope: brain_protocol::SchemaScope::Space,
        }),
    )
    .await;
    assert!(
        matches!(&upload, ResponseBody::SchemaUpload(result) if result.validation_errors.is_empty()),
        "{upload:?}"
    );
    let (opcode, body) = round_trip(
        &mut owner,
        3,
        RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: "The owner recorded the graph evidence".into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    let ResponseBody::Encode(encoded) = body else {
        panic!("expected ENCODE response, got {body:?}");
    };
    assert_eq!(opcode, Opcode::EncodeResp.as_u16());

    let mut entities = Vec::new();
    for (stream, name) in [(5, "property-source"), (7, "property-target")] {
        let (opcode, body) = round_trip(
            &mut owner,
            stream,
            RequestBody::EntityCreate(EntityCreateRequest {
                entity_type_id: 1,
                canonical_name: name.into(),
                aliases: vec![],
                attributes_blob: vec![],
                session_id: 0,
                act_as: None,
            }),
        )
        .await;
        let ResponseBody::EntityCreate(entity) = body else {
            panic!("expected ENTITY_CREATE response, got {body:?}");
        };
        assert_eq!(opcode, Opcode::EntityCreateResp.as_u16());
        entities.push(entity.entity_id);
    }
    let create = RelationCreateRequest {
        relation_type: "brain:related_to".into(),
        definition: None,
        from_entity: entities[0],
        to_entity: entities[1],
        properties_blob: vec![],
        evidence: EvidenceRefWire::Inline(vec![
            brain_core::MemoryId::from_raw(encoded.memory_id).to_be_bytes()
        ]),
        extractor_id: 0,
        confidence: 0.9,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        session_id: 0,
        act_as: None,
    };
    let mut with_properties = create.clone();
    with_properties.properties_blob = vec![1];
    let list = RequestBody::RelationListFrom(RelationListFromRequest {
        from_entity: create.from_entity,
        relation_type_filter: String::new(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Any,
        include_superseded: true,
        include_tombstoned: true,
        limit: 10,
        cursor: vec![],
        act_as: None,
    });
    let token = server.mint("test", server.default_space, bits::RECALL);
    let mut reader = connect(&server, &token).await;
    let rejected_create = RequestBody::RelationCreate(with_properties.clone());
    assert_refusal_codes(
        &mut reader,
        [rejected_create.clone()],
        ErrorCodeWire::PermissionDenied as u16,
    )
    .await;
    expect_error(
        round_trip(&mut owner, 9, rejected_create).await,
        ErrorCodeWire::ExactSpaceUnsupported,
    );
    let mut malformed = create.clone();
    malformed.confidence = 2.0;
    expect_error(
        round_trip(&mut owner, 11, RequestBody::RelationCreate(malformed)).await,
        ErrorCodeWire::InvalidArgument,
    );
    let (_, body) = round_trip(&mut owner, 13, list.clone()).await;
    let ResponseBody::RelationListFrom(empty) = body else {
        panic!("expected empty relation history, got {body:?}");
    };
    assert!(empty.items.is_empty(), "{empty:?}");

    let (opcode, body) =
        round_trip(&mut owner, 15, RequestBody::RelationCreate(create.clone())).await;
    let ResponseBody::RelationCreate(created) = body else {
        panic!("expected RELATION_CREATE response, got {body:?}");
    };
    assert_eq!(opcode, Opcode::RelationCreateResp.as_u16());

    let (_, body) = round_trip(&mut owner, 17, list.clone()).await;
    let ResponseBody::RelationListFrom(before) = body else {
        panic!("expected relation history, got {body:?}");
    };
    assert_eq!(before.items.len(), 1);
    let supersede = |new_relation| {
        RequestBody::RelationSupersede(RelationSupersedeRequest {
            old_relation_id: created.relation_id,
            new_relation,
            act_as: None,
        })
    };
    let rejected_supersede = supersede(with_properties);
    expect_error(
        round_trip(&mut reader, 5, rejected_supersede.clone()).await,
        ErrorCodeWire::PermissionDenied,
    );
    expect_error(
        round_trip(&mut owner, 19, rejected_supersede).await,
        ErrorCodeWire::ExactSpaceUnsupported,
    );
    let mut malformed = create.clone();
    malformed.valid_from_unix_nanos = 200;
    malformed.valid_to_unix_nanos = 100;
    expect_error(
        round_trip(&mut owner, 21, supersede(malformed)).await,
        ErrorCodeWire::InvalidArgument,
    );
    let (_, body) = round_trip(&mut owner, 23, list).await;
    let ResponseBody::RelationListFrom(after) = body else {
        panic!("expected unchanged relation history, got {body:?}");
    };
    assert_eq!(after, before);

    let (opcode, body) = round_trip(&mut owner, 25, supersede(create)).await;
    let ResponseBody::RelationSupersede(replacement) = body else {
        panic!("expected RELATION_SUPERSEDE response, got {body:?}");
    };
    assert_eq!(opcode, Opcode::RelationSupersedeResp.as_u16());
    assert_eq!(replacement.version, 2);
    assert_ne!(replacement.new_relation_id, created.relation_id);

    drop(reader);
    drop(owner);
    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn space_refusal_auth_precedes_missing_space() {
    let data = tempfile::tempdir().expect("test data directory");
    prepare_namespace(data.path());
    let server = start_with_real_keystore(data.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    exchange_hello(&mut client).await;

    assert_refusal_codes(
        &mut client,
        [explain(text_only_query("deployment failed"), None)],
        ErrorCodeWire::NotAuthenticated as u16,
    )
    .await;

    let mut token = server.mint("test", SpaceId::NIL.0.into_bytes(), bits::FULL);
    let last = token.last_mut().expect("minted token is nonempty");
    *last ^= 1;
    expect_error(
        round_trip(
            &mut client,
            0,
            RequestBody::Auth(AuthPayload {
                method: AuthMethod::Token,
                credentials: AuthCredentials::Token(token),
            }),
        )
        .await,
        ErrorCodeWire::Unauthenticated,
    );

    drop(client);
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
    assert!(!response.plan_text.contains("strategy=Vector"));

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

#[tokio::test(flavor = "current_thread")]
async fn credential_store_ingress_failed_open_can_retry_over_tcp() {
    use brain_protocol::LlmCredentialGetRequest;
    use support_harness::{start_with_real_keystore_and_provider, stub_dispatcher, ProviderKey};

    let data = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore_and_provider(
        data.path(),
        stub_dispatcher(),
        ProviderKey {
            namespace: "test",
            provider: "openai",
            base_url: "https://api.openai.com/v1",
            model: "fixture-model",
            api_key: "fixture-key-only",
        },
    )
    .await;
    let mut client = connect(&server, &server.token).await;
    let shard_root = data.path().join("0");
    let namespace = brain_storage::load_catalog(&shard_root)
        .unwrap()
        .into_iter()
        .find(|entry| entry.name == "test")
        .unwrap();
    let path = brain_storage::NamespacePaths::at(&shard_root, namespace.uuid).llm_credentials_db();
    let backup = path.with_extension("saved");
    std::fs::rename(&path, &backup).unwrap();
    std::fs::create_dir(&path).unwrap();

    let get = || RequestBody::LlmCredentialGet(LlmCredentialGetRequest { act_as: None });
    let error = expect_error(
        round_trip(&mut client, 1, get()).await,
        ErrorCodeWire::Internal,
    );
    assert_eq!(error.retry_after_ms, None);
    assert!(!error.message.contains("fixture-key-only"));

    std::fs::remove_dir(&path).unwrap();
    std::fs::rename(&backup, &path).unwrap();
    for stream in [3, 5] {
        let (_, response) = round_trip(&mut client, stream, get()).await;
        assert!(matches!(response, ResponseBody::LlmCredentialGet(response)
                if response.credential.as_ref().is_some_and(|value| value.model == "fixture-model")),);
    }
    drop(client);
    server.stop().await;
}
