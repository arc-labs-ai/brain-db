//! Per-request effective-identity (`act_as`) isolation on a single connection.
//!
//! The gateway/edge deployment model authenticates ONE trusted service
//! principal to Brain and then runs every downstream tenant's op on that one
//! connection by attaching a per-request `act_as` selector — no per-tenant
//! connection, no forwarded raw client key. This test proves the two
//! properties that make that model safe:
//!
//!   1. **Effective-identity isolation.** Two tenants driven through the SAME
//!      connection, distinguished only by the per-request `act_as`, never see
//!      each other's memories. Tenant A's RECALL (act_as = A) returns only A's
//!      rows; tenant B's (act_as = B) only B's.
//!
//!   1b. **Delegation attenuates, with no floor.** A delegated identity is
//!      `grant & delegator & DELEGABLE` — never a superset of its delegator,
//!      and never a fixed standard-space mask ORed in. A caller that wants
//!      the standard set names it, which is why every `act_as` selector in
//!      this file carries an explicit grant.
//!
//!   2. **Privilege gate before switch (R1/R2).** The switch is hard-gated:
//!      a principal WITHOUT the `ACT_AS` grant that supplies an `act_as` is
//!      rejected with `ActAsDenied` (never silently downgraded to its own
//!      identity), and a principal WITH the grant that names a namespace
//!      outside its `may_act` allowlist is likewise rejected.
//!
//!   3. **SUBSCRIBE honors the same `act_as` contract.** A shared-pool caller
//!      can scope a subscription to an authorized space. Both writes and
//!      subscriptions refuse malformed space selectors before routing.
//!
//! A single shard (`start(1)`) collocates every identity on shard 0, so what's
//! under test is the logical effective-identity scoping, not incidental
//! physical shard separation. The stub dispatcher embeds zero vectors, so
//! assertions are on result-set membership only, never score ordering.

#![cfg(target_os = "linux")]

use std::time::Duration;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, RecallRequest, RequestBody, SubscribeRequest, SubscriptionFilter,
};
use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
use brain_protocol::{ActAs, EventType, Frame, TxnBeginRequest, TxnCommitRequest};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{install_multi_namespace_bounds, start_with_real_keystore};

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers (mirrors space_isolation.rs)
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("decode header")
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
    let (frame, rest) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    debug_assert!(rest.is_empty());
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

/// Read one frame within `within`; `None` on timeout. SUBSCRIBE_EVENT
/// frames are server-pushed with no synchronous ack, so subscribe tests
/// can't use `round_trip` — they poll the raw stream instead.
async fn read_frame_within(client: &mut TcpStream, within: Duration) -> Option<Frame> {
    tokio::time::timeout(within, read_one_frame(client))
        .await
        .ok()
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
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "act-as-tester".into(),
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

/// Encode `text` running as `act_as` (when `Some`), returning the assigned
/// `memory_id`. With `None` the op runs as the connection's own principal.
async fn encode_as(
    client: &mut TcpStream,
    stream_id: u32,
    text: &str,
    act_as: Option<ActAs>,
) -> u128 {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("encode failed: opcode=0x{opcode:04x} body={other:?}"),
    }
}

/// Recall running as `act_as` (when `Some`); returns the `memory_id`s in the
/// result set. Scope is always the effective identity — there is no client
/// filter widening it.
async fn recall_ids_as(
    client: &mut TcpStream,
    stream_id: u32,
    cue: &str,
    act_as: Option<ActAs>,
) -> Vec<u128> {
    let req = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 50,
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
        include_text: false,
        txn_id: None,
        act_as,
        // No shape declared and no cell addressed: the answer is PASSAGES,
        // which is the honest shape for a question the engine was not given an
        // address for. First page, so no claims cursor.
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Recall(req)).await;
    assert_eq!(
        opcode,
        Opcode::RecallResp.as_u16(),
        "expected RecallResp, got 0x{opcode:04x}: {body:?}"
    );
    match body {
        ResponseBody::Recall(r) => {
            assert!(r.is_final, "RECALL response must be final");
            r.memories.iter().map(|h| h.memory_id).collect()
        }
        other => panic!("expected RecallResp, got {other:?}"),
    }
}

/// A delegation that names the standard space set.
///
/// There is no floor: `grant` is the whole of what a delegated identity
/// receives, intersected with the delegator and with `DELEGABLE`. These tests
/// drive ordinary tenant work (encode / recall / forget / link), so they name
/// the standard set the way a real gateway must.
fn act_as(namespace: &str, space: &str) -> ActAs {
    ActAs {
        subject: "subject".into(),
        ..act_as_granting(
            namespace,
            space,
            brain_metadata::api_keys::bits::STANDARD_SPACE,
        )
    }
}

/// Publish `space` in `namespace` on behalf of the delegating connection; a
/// space must exist before any write or transaction can name it.
async fn create_space_as(client: &mut TcpStream, stream_id: u32, namespace: &str, space: &str) {
    let request = RequestBody::SpaceCreate(brain_protocol::envelope::request::SpaceCreateRequest {
        metadata: None,
        act_as: Some(act_as(namespace, space)),
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    let (opcode, body) = round_trip(client, stream_id, request).await;
    assert!(
        matches!(body, ResponseBody::SpaceCreate(_)) && opcode == Opcode::SpaceCreateResp.as_u16(),
        "SPACE_CREATE {namespace}/{space} failed: opcode={opcode} body={body:?}"
    );
}

/// Declare the fixture vocabulary in `namespace`/`space` on behalf of the
/// delegating connection and answer the id of its `Person` type. Entity-type
/// ids are store-wide, so each space's `Person` has its own id.
async fn declare_person_as(
    client: &mut TcpStream,
    stream_id: u32,
    namespace: &str,
    space: &str,
) -> u32 {
    use brain_metadata::api_keys::bits;
    let declaring = || {
        Some(act_as_granting(
            namespace,
            space,
            bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        ))
    };
    let (_, body) = round_trip(
        client,
        stream_id,
        support_harness::fixture_vocabulary_upload(
            namespace,
            brain_protocol::SchemaScope::Space,
            declaring(),
        ),
    )
    .await;
    support_harness::assert_vocabulary_declared(&body);
    let (_, body) = round_trip(
        client,
        stream_id + 2,
        RequestBody::EntityTypeList(brain_protocol::EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: declaring(),
        }),
    )
    .await;
    let ResponseBody::EntityTypeList(types) = body else {
        panic!("ENTITY_TYPE_LIST {namespace}/{space} failed: {body:?}");
    };
    let person = format!("{namespace}:Person");
    types
        .items
        .iter()
        .find(|item| item.type_qname == person)
        .unwrap_or_else(|| panic!("{person} is declared: {types:?}"))
        .entity_type_id
}

async fn start(n_shards: usize) -> support_harness::Server {
    install_multi_namespace_bounds();
    support_harness::start(n_shards).await
}

/// A server with the real keystore, which is what lets SPACE_CREATE publish.
async fn start_real() -> (support_harness::Server, tempfile::TempDir) {
    install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().unwrap();
    let server = start_with_real_keystore(data_dir.path()).await;
    (server, data_dir)
}

/// A delegation that names nothing — the shape that used to be widened to
/// `STANDARD_SPACE` by the removed floor and now carries no permission at all.
fn act_as_granting_nothing(namespace: &str, space: &str) -> ActAs {
    act_as_granting(namespace, space, 0)
}

/// Open a transaction as `act_as` (when `Some`), returning the opcode/body so a
/// caller can assert either success (`TxnBeginResp`) or a denial (`Error`).
async fn txn_begin_as(
    client: &mut TcpStream,
    stream_id: u32,
    txn_id: [u8; 16],
    act_as: Option<ActAs>,
) -> (u16, ResponseBody) {
    let req = TxnBeginRequest {
        txn_id,
        timeout_seconds: 60,
        act_as,
    };
    round_trip(client, stream_id, RequestBody::TxnBegin(req)).await
}

/// Buffer an ENCODE into an open transaction, returning the reserved
/// `memory_id`. The transaction is frozen to the space named at begin, so a
/// buffered write names that same space.
async fn encode_in_txn(
    client: &mut TcpStream,
    stream_id: u32,
    txn_id: [u8; 16],
    text: &str,
    act_as: Option<ActAs>,
) -> u128 {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: Some(txn_id),
        source_context: None,
        act_as,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("encode-in-txn failed: opcode=0x{opcode:04x} body={other:?}"),
    }
}

/// Commit an open transaction (never carries `act_as`).
async fn txn_commit(client: &mut TcpStream, stream_id: u32, txn_id: [u8; 16]) {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(
        opcode,
        Opcode::TxnCommitResp.as_u16(),
        "expected TxnCommitResp, got 0x{opcode:04x}: {body:?}"
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Two tenants driven through ONE service-principal connection, distinguished
/// only by the per-request `act_as`, never see each other's memories. This is
/// the core guarantee behind the shared-pool gateway model: one authenticated
/// connection, per-request effective identity, hard tenant isolation.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn act_as_isolates_two_tenants_on_one_connection() {
    let (server, _data_dir) = start_real().await; // one shard → every identity collocated

    let space_a = "space-a";
    let space_b = "space-b";
    let svc_space = *uuid::Uuid::now_v7().as_bytes();

    // One trusted service principal: ACT_AS grant + an allowlist covering both
    // tenant namespaces. This is the only credential the "gateway" holds.
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        brain_metadata::api_keys::bits::ACT_AS | brain_metadata::api_keys::bits::STANDARD_SPACE,
        vec!["tenant_a".to_string(), "tenant_b".to_string()],
    );

    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    create_space_as(&mut svc, 101, "tenant_a", space_a).await;
    create_space_as(&mut svc, 103, "tenant_b", space_b).await;

    // Encode into tenant A and tenant B — same connection, different act_as.
    let a1 = encode_as(
        &mut svc,
        1,
        "tenant A private: the launch code is hunter2",
        Some(act_as("tenant_a", space_a)),
    )
    .await;
    let a2 = encode_as(
        &mut svc,
        3,
        "tenant A private: meet Priya at noon",
        Some(act_as("tenant_a", space_a)),
    )
    .await;
    let b1 = encode_as(
        &mut svc,
        5,
        "tenant B note: review the design doc",
        Some(act_as("tenant_b", space_b)),
    )
    .await;

    // Recall as tenant B → must see only B's row, never A's.
    let b_ids = recall_ids_as(
        &mut svc,
        7,
        "private launch code doc",
        Some(act_as("tenant_b", space_b)),
    )
    .await;
    assert!(
        !b_ids.contains(&a1) && !b_ids.contains(&a2),
        "ISOLATION BREACH: act_as=tenant_b recall returned tenant A's memory_id(s); \
         got {b_ids:?}, A owns [{a1}, {a2}]"
    );
    for id in &b_ids {
        assert_eq!(
            *id, b1,
            "act_as=tenant_b recall returned an id it doesn't own: {id} (B owns {b1})"
        );
    }

    // Recall as tenant A → must see only A's rows, never B's.
    let a_ids = recall_ids_as(
        &mut svc,
        9,
        "review design doc launch code",
        Some(act_as("tenant_a", space_a)),
    )
    .await;
    assert!(
        !a_ids.contains(&b1),
        "ISOLATION BREACH: act_as=tenant_a recall returned tenant B's memory {b1}; got {a_ids:?}"
    );
    for id in &a_ids {
        assert!(
            *id == a1 || *id == a2,
            "act_as=tenant_a recall returned an id it doesn't own: {id} (A owns [{a1}, {a2}])"
        );
    }

    server.stop().await;
}

/// R1: a principal WITHOUT the `ACT_AS` grant that supplies an `act_as` is
/// hard-rejected with `ActAsDenied` — never silently downgraded to run as its
/// own identity. Uses a plain FULL key (FULL excludes ACT_AS by construction).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn act_as_without_grant_is_denied() {
    let server = start(1).await;

    let space = [0xC3u8; 16];
    // FULL carries no ACT_AS bit, and this key has no may_act allowlist.
    let token = server.mint("plain", space, brain_metadata::api_keys::bits::FULL);

    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut client, &token).await;

    let req = EncodeRequest {
        text: "should be rejected before it ever writes".into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: Some(act_as("tenant_a", "space-a")),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(&mut client, 1, RequestBody::Encode(req)).await;
    expect_error(
        opcode,
        &body,
        ErrorCodeWire::ActAsDenied,
        "encode without grant",
    );

    server.stop().await;
}

/// Wildcard `may_act = ["*"]`: a trusted front-door principal (gateway/edge)
/// may act as ANY namespace, including ones never named at mint time. This is
/// the multi-tenant SaaS case — the tenant set grows at runtime, so the service
/// principal can't enumerate an allowlist. Two arbitrary, unlisted namespaces
/// are each reachable through the one wildcard key, and stay isolated.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn act_as_wildcard_allows_any_namespace() {
    let (server, _data_dir) = start_real().await;

    let space_x = "space-x";
    let space_y = "space-y";
    let svc_space = *uuid::Uuid::now_v7().as_bytes();

    // Wildcard grant: ACT_AS + may_act = ["*"]. No tenant namespace is named.
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        brain_metadata::api_keys::bits::ACT_AS | brain_metadata::api_keys::bits::STANDARD_SPACE,
        vec!["*".to_string()],
    );

    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    create_space_as(&mut svc, 101, "brand_new_tenant_x", space_x).await;
    create_space_as(&mut svc, 103, "brand_new_tenant_y", space_y).await;

    // REACH: encoding into two never-listed namespaces must SUCCEED. `encode_as`
    // panics on any non-`EncodeResp` (an `ActAsDenied` would land here), so a
    // returned memory_id is itself the proof that the wildcard admitted a
    // namespace that was never named in `may_act`. Without the `"*"` grant these
    // two calls would be rejected by R2.
    let x1 = encode_as(
        &mut svc,
        1,
        "tenant X (unlisted): the vault combination is 4-2-9",
        Some(act_as("brand_new_tenant_x", space_x)),
    )
    .await;
    let y1 = encode_as(
        &mut svc,
        3,
        "tenant Y (unlisted): standup is at 9am",
        Some(act_as("brand_new_tenant_y", space_y)),
    )
    .await;

    // ISOLATION: reaching every namespace must not collapse tenant boundaries.
    // (The harness embeds zero vectors, so similarity ranking is degenerate;
    // like the other isolation tests we assert only the non-leak direction —
    // one tenant's recall never returns the other's memory_id.)
    let x_ids = recall_ids_as(
        &mut svc,
        5,
        "vault combination standup",
        Some(act_as("brand_new_tenant_x", space_x)),
    )
    .await;
    assert!(
        !x_ids.contains(&y1),
        "wildcard act_as broke isolation: tenant X's recall returned tenant Y's memory {y1}; got {x_ids:?}"
    );

    let y_ids = recall_ids_as(
        &mut svc,
        7,
        "vault combination standup",
        Some(act_as("brand_new_tenant_y", space_y)),
    )
    .await;
    assert!(
        !y_ids.contains(&x1),
        "wildcard act_as broke isolation: tenant Y's recall returned tenant X's memory {x1}; got {y_ids:?}"
    );

    server.stop().await;
}

/// R2: a principal WITH the `ACT_AS` grant that names a namespace OUTSIDE its
/// `may_act` allowlist is hard-rejected with `ActAsDenied`. The grant is not a
/// blanket impersonation right — it is bounded by the allowlist.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn act_as_outside_allowlist_is_denied() {
    let server = start(1).await;

    let svc_space = *uuid::Uuid::now_v7().as_bytes();
    // Grant ACT_AS but only for "tenant_a"; the request targets "tenant_x".
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        brain_metadata::api_keys::bits::ACT_AS | brain_metadata::api_keys::bits::STANDARD_SPACE,
        vec!["tenant_a".to_string()],
    );

    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    let req = EncodeRequest {
        text: "target namespace is not in may_act".into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: Some(act_as("tenant_x", "space-x")),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(&mut svc, 1, RequestBody::Encode(req)).await;
    expect_error(
        opcode,
        &body,
        ErrorCodeWire::ActAsDenied,
        "encode outside allowlist",
    );

    server.stop().await;
}

// ---------------------------------------------------------------------------
// SUBSCRIBE act_as (item 7a)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn malformed_act_as_space_refuses_write_and_subscribe() {
    use brain_metadata::api_keys::bits;

    let (server, _data_dir) = start_real().await;
    let namespace = "tenant_a";
    let token = server.mint_with_may_act(
        "svc",
        *uuid::Uuid::now_v7().as_bytes(),
        bits::ACT_AS | bits::STANDARD_SPACE,
        vec![namespace.to_owned()],
    );
    let mut svc = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(&mut svc, &token).await;

    for (space, stream_id) in [("é".repeat(128) + "x", 1), ("line\nbreak".to_owned(), 5)] {
        let space_id = *brain_core::SpaceId::derive_from_string(namespace, &space)
            .0
            .as_bytes();
        let encode = EncodeRequest {
            text: "malformed delegation must leave no memory".into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: Some(act_as(namespace, &space)),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        };
        let subscribe = SubscribeRequest {
            filter: SubscriptionFilter {
                session_filter: None,
                kinds: None,
                similar_to: None,
                spaces: Some(vec![space_id]),
                memory_ids: None,
            },
            include_history: false,
            from_cursor: None,
            max_inflight: 100,
            act_as: Some(act_as(namespace, &space)),
        };
        for (id, request) in [
            (stream_id, RequestBody::Encode(encode)),
            (stream_id + 2, RequestBody::Subscribe(subscribe)),
        ] {
            let (opcode, body) =
                tokio::time::timeout(Duration::from_secs(2), round_trip(&mut svc, id, request))
                    .await
                    .expect("malformed selector must receive an error frame");
            expect_error(
                opcode,
                &body,
                ErrorCodeWire::InvalidArgument,
                "act_as.space",
            );
            let ResponseBody::Error(error) = body else {
                unreachable!();
            };
            assert!(error.message.contains("act_as.space"));
            assert!(!error.message.contains(&space));
        }

        // A malformed name can never be created, so the event that a rejected
        // subscription must not receive is written to a real space.
        let live_space = "live_space";
        let create =
            RequestBody::SpaceCreate(brain_protocol::envelope::request::SpaceCreateRequest {
                metadata: None,
                act_as: Some(act_as(namespace, live_space)),
                extraction: brain_protocol::ExtractionMode::Enabled,
            });
        let (opcode, body) = round_trip(&mut svc, stream_id + 4, create).await;
        assert!(
            matches!(body, ResponseBody::SpaceCreate(_))
                && opcode == Opcode::SpaceCreateResp.as_u16(),
            "SPACE_CREATE {live_space} failed: opcode={opcode} body={body:?}"
        );
        let live_id = *brain_core::SpaceId::derive_from_string(namespace, live_space)
            .0
            .as_bytes();
        let live_token = server.mint(namespace, live_id, bits::STANDARD_SPACE);
        let mut live = TcpStream::connect(server.data_plane_addr).await.unwrap();
        handshake_as(&mut live, &live_token).await;
        encode_as(&mut live, 3, "event for rejected subscription", None).await;
        assert!(
            read_frame_within(&mut svc, Duration::from_millis(250))
                .await
                .is_none(),
            "rejected subscription received a frame"
        );
    }

    server.stop().await;
}

/// Positive: a service-principal connection issues SUBSCRIBE with `act_as`
/// targeting a DIFFERENT space it's permitted to `may_act` for, and receives
/// that space's events — not its own raw connection identity's. Two
/// connections authenticated with the SAME shared-pool key: one subscribes
/// (act_as = target), the other encodes (act_as = the SAME target), proving
/// the subscription is scoped to the effective identity end-to-end.
#[ignore = "space writes publish no subscribe events yet (P2d)"]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_act_as_receives_target_spaces_events() {
    let (server, _data_dir) = start_real().await;

    let svc_space = *uuid::Uuid::now_v7().as_bytes();
    // The wire selector is a string; the subscribe `spaces` filter is checked
    // against the 16-byte EFFECTIVE space, which the server derives from the
    // selector via UUIDv5 — so the filter must name that derived id.
    let target_str = &"a".repeat(128);
    let target_space = *brain_core::SpaceId::derive_from_string("tenant_sub", target_str)
        .0
        .as_bytes();

    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        brain_metadata::api_keys::bits::ACT_AS | brain_metadata::api_keys::bits::STANDARD_SPACE,
        vec!["tenant_sub".to_string()],
    );

    // Subscriber connection: SUBSCRIBE act_as = the target space. The
    // `filter.spaces` is checked against the EFFECTIVE space, so it must
    // name the target, never the connection's own raw space.
    let mut sub = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect sub");
    handshake_as(&mut sub, &svc_token).await;
    create_space_as(&mut sub, 101, "tenant_sub", target_str).await;

    let sub_req = SubscribeRequest {
        filter: SubscriptionFilter {
            session_filter: None,
            kinds: None,
            similar_to: None,
            spaces: Some(vec![target_space]),
            memory_ids: None,
        },
        include_history: false,
        from_cursor: None,
        max_inflight: 100,
        act_as: Some(act_as("tenant_sub", target_str)),
    };
    send_frame(
        &mut sub,
        Frame::new(
            Opcode::SubscribeReq.as_u16(),
            FLAG_EOS,
            1,
            RequestBody::Subscribe(sub_req).encode(),
        ),
    )
    .await;
    // A successful SUBSCRIBE sends no synchronous opener frame; give the
    // registry a moment to register before the writer fires.
    tokio::time::sleep(Duration::from_millis(100)).await;

    // Writer connection, same shared-pool key: ENCODE act_as = the SAME
    // target space, so the event is published under the effective identity
    // the subscription is scoped to.
    let mut writer = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect writer");
    handshake_as(&mut writer, &svc_token).await;
    let memory_id = encode_as(
        &mut writer,
        1,
        "act_as-scoped subscribe: real-time delegated event",
        Some(act_as("tenant_sub", target_str)),
    )
    .await;

    let mut got_event = false;
    for _ in 0..5 {
        let Some(frame) = read_frame_within(&mut sub, Duration::from_secs(2)).await else {
            break;
        };
        if frame.header.opcode_u16() == Opcode::Error.as_u16() {
            let body = ResponseBody::decode(Opcode::Error, &frame.payload).expect("decode");
            panic!("unexpected Error frame on act_as-scoped subscription: {body:?}");
        }
        if frame.header.opcode_u16() == Opcode::SubscribeEvent.as_u16() {
            let body = ResponseBody::decode(Opcode::SubscribeEvent, &frame.payload)
                .expect("decode subscribe event");
            if let ResponseBody::SubscribeEvent(ev) = body {
                if ev.event_type == EventType::Encoded && ev.memory_id == Some(memory_id) {
                    got_event = true;
                    break;
                }
            }
        }
    }
    assert!(
        got_event,
        "act_as-scoped SUBSCRIBE did not receive the target space's ENCODE event"
    );

    server.stop().await;
}

/// R1: a principal WITHOUT the `ACT_AS` grant that supplies a SUBSCRIBE
/// `act_as` selector is hard-rejected with `ActAsDenied` — the same code
/// and the same check `act_as_without_grant_is_denied` proves for ENCODE.
/// SUBSCRIBE reaches this check from its own structurally-separate dispatch
/// branch, so this proves the branch didn't silently skip R1.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_act_as_without_grant_is_denied() {
    let server = start(1).await;

    let space = [0xC4u8; 16];
    // FULL deliberately excludes ACT_AS.
    let token = server.mint("plain", space, brain_metadata::api_keys::bits::FULL);

    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut client, &token).await;

    let req = SubscribeRequest {
        filter: SubscriptionFilter {
            session_filter: None,
            kinds: None,
            similar_to: None,
            spaces: Some(vec![[0xA1u8; 16]]),
            memory_ids: None,
        },
        include_history: false,
        from_cursor: None,
        max_inflight: 100,
        act_as: Some(act_as("tenant_a", "space-a")),
    };
    let (opcode, body) = round_trip(&mut client, 1, RequestBody::Subscribe(req)).await;
    expect_error(
        opcode,
        &body,
        ErrorCodeWire::ActAsDenied,
        "subscribe without grant",
    );

    server.stop().await;
}

/// R2: a principal WITH the `ACT_AS` grant that names a SUBSCRIBE `act_as`
/// namespace OUTSIDE its `may_act` allowlist is hard-rejected with
/// `ActAsDenied` — the same code and the same check
/// `act_as_outside_allowlist_is_denied` proves for ENCODE.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscribe_act_as_outside_allowlist_is_denied() {
    let server = start(1).await;

    let svc_space = *uuid::Uuid::now_v7().as_bytes();
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        brain_metadata::api_keys::bits::ACT_AS | brain_metadata::api_keys::bits::STANDARD_SPACE,
        vec!["tenant_a".to_string()],
    );

    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    let req = SubscribeRequest {
        filter: SubscriptionFilter {
            session_filter: None,
            kinds: None,
            similar_to: None,
            spaces: Some(vec![[0x99u8; 16]]),
            memory_ids: None,
        },
        include_history: false,
        from_cursor: None,
        max_inflight: 100,
        act_as: Some(act_as("tenant_x", "space-x")),
    };
    let (opcode, body) = round_trip(&mut svc, 1, RequestBody::Subscribe(req)).await;
    expect_error(
        opcode,
        &body,
        ErrorCodeWire::ActAsDenied,
        "subscribe outside allowlist",
    );

    server.stop().await;
}

// ---------------------------------------------------------------------------
// Delegated transactions (act_as on TXN_BEGIN)
// ---------------------------------------------------------------------------

/// A transaction begun with `act_as` commits its buffered writes under the
/// delegated identity — the shared-pool gateway model at the transaction level.
/// One service-principal connection opens a txn on behalf of a tenant, buffers
/// a write as its own identity, and commits (TXN_COMMIT never carries
/// `act_as`); the committed memory must be reachable by the tenant's effective
/// identity and invisible to the connection's own identity.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_begun_with_act_as_commits_under_delegated_identity() {
    let (server, _data_dir) = start_real().await; // one shard → begin/commit collocated

    let svc_space = *brain_core::SpaceId::derive_from_string("svc", "svc-own")
        .0
        .as_bytes();
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        brain_metadata::api_keys::bits::ACT_AS | brain_metadata::api_keys::bits::STANDARD_SPACE,
        vec!["tenant_txn".to_string(), "svc".to_string()],
    );

    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    create_space_as(&mut svc, 99, "svc", "svc-own").await;
    create_space_as(&mut svc, 101, "tenant_txn", "space-txn").await;

    let txn_id = *uuid::Uuid::now_v7().as_bytes();

    // BEGIN as tenant_txn.
    let (opcode, body) =
        txn_begin_as(&mut svc, 1, txn_id, Some(act_as("tenant_txn", "space-txn"))).await;
    assert_eq!(
        opcode,
        Opcode::TxnBeginResp.as_u16(),
        "delegated TXN_BEGIN should succeed, got 0x{opcode:04x}: {body:?}"
    );

    // Buffer a write (as the connection's own identity), then COMMIT (which
    // carries no act_as). The delegation fixed at begin must still steer it.
    let mem = encode_in_txn(
        &mut svc,
        3,
        txn_id,
        "tenant_txn secret: the pager code is 8080",
        Some(act_as("tenant_txn", "space-txn")),
    )
    .await;
    txn_commit(&mut svc, 5, txn_id).await;

    // The delegated identity sees the committed memory. The txn commit makes the
    // memory durable + semantically indexed synchronously, but the lexical
    // (tantivy) lane is maintained asynchronously — and the stub embedder makes
    // every semantic cosine 0.0, so under the test harness this recall is served
    // entirely by the lexical lane. Poll until the async index catches up
    // (fresh request_id per attempt, so RECALL idempotency never pins an early
    // empty result) rather than racing the indexer with a single shot.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let delegated_ids = loop {
        let ids = recall_ids_as(
            &mut svc,
            7,
            "pager code secret",
            Some(act_as("tenant_txn", "space-txn")),
        )
        .await;
        if ids.contains(&mem) || std::time::Instant::now() >= deadline {
            break ids;
        }
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
    };
    assert!(
        delegated_ids.contains(&mem),
        "delegated identity's RECALL must find the txn-committed memory {mem}; got {delegated_ids:?}"
    );

    // The connection's OWN identity (act_as = None) must NOT — proving the
    // write landed in the delegated space, not the committing connection's.
    let own_ids = recall_ids_as(&mut svc, 9, "pager code secret", None).await;
    assert!(
        !own_ids.contains(&mem),
        "TENANCY BREACH: the committing connection's own identity saw the delegated txn write {mem}; got {own_ids:?}"
    );

    server.stop().await;
}

/// R1 at the transaction boundary: a principal WITHOUT the `ACT_AS` grant that
/// opens a txn with an `act_as` selector is hard-rejected with `ActAsDenied` —
/// the same gate ENCODE enforces, reached through TXN_BEGIN's own dispatch arm.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn txn_begin_act_as_without_grant_is_denied() {
    let server = start(1).await;

    let space = [0xC5u8; 16];
    // FULL deliberately excludes ACT_AS.
    let token = server.mint("plain", space, brain_metadata::api_keys::bits::FULL);

    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake_as(&mut client, &token).await;

    let txn_id = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body) =
        txn_begin_as(&mut client, 1, txn_id, Some(act_as("tenant_a", "space-a"))).await;
    expect_error(
        opcode,
        &body,
        ErrorCodeWire::ActAsDenied,
        "txn_begin without grant",
    );

    server.stop().await;
}

// ---------------------------------------------------------------------------
// Delegated capabilities + schema ops (`act_as` + `grant`)
// ---------------------------------------------------------------------------

fn act_as_granting(namespace: &str, space: &str, grant: u32) -> ActAs {
    ActAs {
        namespace: namespace.to_string(),
        space: space.to_string(),
        subject: String::new(),
        grant,
    }
}

fn expect_error(opcode: u16, body: &ResponseBody, code: ErrorCodeWire, what: &str) {
    assert_eq!(
        opcode,
        Opcode::Error.as_u16(),
        "{what}: expected an Error frame, got 0x{opcode:04x}: {body:?}"
    );
    match body {
        ResponseBody::Error(e) => assert_eq!(
            e.code, code,
            "{what}: expected {code:?}, got {:?}: {}",
            e.code, e.message
        ),
        other => panic!("{what}: expected Error body, got {other:?}"),
    }
}

async fn schema_upload_as(
    client: &mut TcpStream,
    stream_id: u32,
    doc: &str,
    act_as: Option<ActAs>,
) -> (u16, ResponseBody) {
    use brain_protocol::SchemaUploadRequest;
    round_trip(
        client,
        stream_id,
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: doc.into(),
            dry_run: false,
            act_as,
            scope: brain_protocol::SchemaScope::Space,
        }),
    )
    .await
}

async fn capabilities_as(
    client: &mut TcpStream,
    stream_id: u32,
    act_as: Option<ActAs>,
) -> Vec<String> {
    use brain_protocol::envelope::response::GetCapabilitiesRequest;
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::GetCapabilities(GetCapabilitiesRequest { act_as }),
    )
    .await;
    match body {
        ResponseBody::GetCapabilities(r) => {
            let mut v = r.capabilities.schema_namespaces;
            v.sort();
            v
        }
        other => panic!("capabilities failed: opcode=0x{opcode:04x} body={other:?}"),
    }
}

/// The shared-pool gateway runs schema ops and capability discovery AS the
/// tenant: a delegated SCHEMA_UPLOAD (with an explicit `SCHEMA_UPLOAD`
/// grant) lands in the tenant's space, SCHEMA_GET binds to the effective
/// namespace (a foreign one is refused), a delegated upload that does not
/// name `SCHEMA_UPLOAD` is refused, and GET_CAPABILITIES lists only the
/// effective caller's own space schema namespace.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn act_as_schema_ops_and_capabilities_run_as_tenant() {
    use brain_metadata::api_keys::bits;
    use brain_protocol::SchemaGetRequest;

    let (server, _data_dir) = start_real().await;
    let svc_space = *uuid::Uuid::now_v7().as_bytes();
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec!["*".to_string()],
    );
    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    let su = bits::SCHEMA_UPLOAD;
    let doc_a =
        "namespace tenant_a\ndefine predicate prefers { kind: Preference object: Value<text> }\n";
    let doc_b =
        "namespace tenant_b\ndefine predicate dislikes { kind: Preference object: Value<text> }\n";

    // A grant that does not name SCHEMA_UPLOAD does not carry it, whether it
    // names the standard set or nothing at all. The second case is the one the
    // removed floor masked: a zero grant now reaches dispatch with no
    // permission bit whatsoever, so the op is refused on its own permission
    // check rather than on a mask that was ORed in for it.
    for (stream, selector, what) in [
        (
            1,
            act_as("tenant_a", "space-a"),
            "upload under a standard-space grant",
        ),
        (
            19,
            act_as_granting_nothing("tenant_a", "space-a"),
            "upload under a grant that names nothing",
        ),
    ] {
        let (op, body) = schema_upload_as(&mut svc, stream, doc_a, Some(selector)).await;
        expect_error(op, &body, ErrorCodeWire::PermissionDenied, what);
    }

    // Granted: each tenant's upload lands in its own space.
    create_space_as(&mut svc, 21, "tenant_a", "space-a").await;
    create_space_as(&mut svc, 25, "tenant_b", "space-b").await;
    for (i, (ns, space, doc)) in [
        ("tenant_a", "space-a", doc_a),
        ("tenant_b", "space-b", doc_b),
    ]
    .into_iter()
    .enumerate()
    {
        let (op, body) = schema_upload_as(
            &mut svc,
            3 + 2 * i as u32,
            doc,
            Some(act_as_granting(ns, space, su)),
        )
        .await;
        match body {
            ResponseBody::SchemaUpload(r) if op == Opcode::SchemaUploadResp.as_u16() => {
                assert!(r.validation_errors.is_empty(), "{:?}", r.validation_errors);
                assert_eq!(r.namespace, ns);
                assert_eq!(r.schema_version, 1);
            }
            other => panic!("granted upload for {ns} failed: 0x{op:04x} {other:?}"),
        }
    }

    // Cross-tenant write: acting as tenant_a with tenant_b's DSL.
    let (op, body) = schema_upload_as(
        &mut svc,
        7,
        doc_b,
        Some(act_as_granting("tenant_a", "space-a", su)),
    )
    .await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::PermissionDenied,
        "cross-tenant upload",
    );

    // SCHEMA_GET binds to the effective namespace and answers the effective
    // space's own schema.
    let get = |namespace: &str| {
        RequestBody::SchemaGet(SchemaGetRequest {
            namespace: namespace.into(),
            version: 0,
            act_as: Some(act_as("tenant_a", "space-a")),
        })
    };
    let (op, body) = round_trip(&mut svc, 9, get("tenant_a")).await;
    match body {
        ResponseBody::SchemaGet(r) if op == Opcode::SchemaGetResp.as_u16() => {
            assert_eq!(r.namespace, "tenant_a");
            assert_eq!(r.schema_version, 1);
            assert!(
                r.schema_document.contains("prefers"),
                "{}",
                r.schema_document
            );
        }
        other => panic!("own-namespace get failed: 0x{op:04x} {other:?}"),
    }
    let (op, body) = round_trip(&mut svc, 11, get("tenant_b")).await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::PermissionDenied,
        "cross-tenant get",
    );

    // Capabilities: each effective caller sees only its own space's schema
    // namespace, a sibling space without a schema sees none, and the
    // gateway's own identity ("svc", no space created) sees none of the
    // tenants.
    assert_eq!(
        capabilities_as(&mut svc, 13, Some(act_as("tenant_a", "space-a"))).await,
        ["tenant_a"]
    );
    assert_eq!(
        capabilities_as(&mut svc, 15, Some(act_as("tenant_b", "space-b"))).await,
        ["tenant_b"]
    );
    create_space_as(&mut svc, 27, "tenant_a", "space-c").await;
    assert!(
        capabilities_as(&mut svc, 29, Some(act_as("tenant_a", "space-c")))
            .await
            .is_empty()
    );
    assert!(capabilities_as(&mut svc, 17, None).await.is_empty());

    server.stop().await;
}

/// A delegated identity is never a superset of its delegator, and the removed
/// floor is what made it one.
///
/// Two halves. A grant that names nothing receives nothing, so an op the
/// floor used to cover — ENCODE — is refused; and a delegator holding only
/// `RECALL` cannot produce a delegate that writes, whatever the grant names.
/// Under the floor both wrote successfully.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delegated_identity_never_outranks_its_delegator() {
    use brain_metadata::api_keys::bits;

    let (server, _data_dir) = start_real().await;

    let encode_as = |selector: ActAs| {
        RequestBody::Encode(EncodeRequest {
            text: "delegated write".into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: Some(selector),
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        })
    };

    // A delegator that holds everything delegable, delegating nothing.
    let full_space = *uuid::Uuid::now_v7().as_bytes();
    let full_token = server.mint_with_may_act(
        "svc",
        full_space,
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD | bits::RESOLVE,
        vec!["*".to_string()],
    );
    let mut full = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect full");
    handshake_as(&mut full, &full_token).await;
    create_space_as(&mut full, 101, "tenant_a", "space-a").await;
    let (op, body) = round_trip(
        &mut full,
        1,
        encode_as(act_as_granting_nothing("tenant_a", "space-a")),
    )
    .await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::PermissionDenied,
        "ENCODE under a grant that names nothing",
    );

    // Naming the standard set is how the same delegator gets the write.
    let (op, body) = round_trip(&mut full, 3, encode_as(act_as("tenant_a", "space-a"))).await;
    assert_eq!(
        op,
        Opcode::EncodeResp.as_u16(),
        "a delegation naming STANDARD_SPACE must write: 0x{op:04x} {body:?}"
    );

    // A read-only delegator cannot manufacture write bits. The grant is
    // rejected at `check_act_as` because it exceeds the delegator, and the
    // constructor would mask it off even if that check were skipped.
    let ro_space = *uuid::Uuid::now_v7().as_bytes();
    let ro_token = server.mint_with_may_act(
        "ro",
        ro_space,
        bits::ACT_AS | bits::RECALL,
        vec!["*".to_string()],
    );
    let mut ro = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect ro");
    handshake_as(&mut ro, &ro_token).await;
    let (op, body) = round_trip(&mut ro, 1, encode_as(act_as("tenant_a", "space-a"))).await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::ActAsDenied,
        "a RECALL-only delegator granting STANDARD_SPACE",
    );

    server.stop().await;
}

/// `ADMIN` mints and revokes keys, so it must not survive a delegation hop
/// into a tenant namespace the request picks. A principal that holds it
/// cannot hand it over. Schema lifecycle control delegates independently
/// through SCHEMA_ADMIN within the tenant's namespace.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admin_never_survives_a_delegation_hop() {
    use brain_metadata::api_keys::bits;
    use brain_protocol::SchemaReplaceRequest;

    let (server, _data_dir) = start_real().await;
    let svc_space = *uuid::Uuid::now_v7().as_bytes();
    // The service principal holds ADMIN itself — the exploitable shape.
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        bits::ACT_AS | bits::FULL,
        vec!["*".to_string()],
    );
    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;
    create_space_as(&mut svc, 101, "tenant_a", "space-a").await;

    // Naming ADMIN is refused outright: it is not delegable.
    let replace = |selector: ActAs| {
        RequestBody::SchemaReplace(SchemaReplaceRequest {
            schema_document: "namespace tenant_a
define predicate prefers { kind: Preference object: Value<text> }
"
            .into(),
            force_drop_existing: true,
            act_as: Some(selector),
            scope: brain_protocol::SchemaScope::Space,
        })
    };
    let (op, body) = round_trip(
        &mut svc,
        1,
        replace(act_as_granting("tenant_a", "space-a", bits::ADMIN)),
    )
    .await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::ActAsDenied,
        "ADMIN named in a grant",
    );

    // `bits::DELEGABLE` is the bit space's delegable set, not this
    // delegator's: it names RESOLVE, which `ACT_AS | FULL` does not hold, so
    // granting it wholesale is refused on the ceiling rather than on
    // delegability. Asserted so the two refusals stay distinguishable — they
    // send an operator to different places.
    let (op, body) = round_trip(
        &mut svc,
        3,
        replace(act_as_granting("tenant_a", "space-a", bits::DELEGABLE)),
    )
    .await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::ActAsDenied,
        "a grant naming RESOLVE, which this delegator lacks",
    );

    // The maximal grant carries SCHEMA_ADMIN without credential authority.
    let maximal = (bits::ACT_AS | bits::FULL) & bits::DELEGABLE;
    assert_eq!(maximal & bits::ADMIN, 0);
    assert_eq!(maximal & bits::SCHEMA_ADMIN, bits::SCHEMA_ADMIN);
    let (op, body) = round_trip(
        &mut svc,
        5,
        replace(act_as_granting("tenant_a", "space-a", maximal)),
    )
    .await;
    assert_eq!(
        op,
        Opcode::SchemaReplaceResp.as_u16(),
        "SCHEMA_REPLACE under the maximal grant this delegator can make: {body:?}"
    );

    server.stop().await;
}

/// A delegator can never grant more than it holds: a grant naming a bit the
/// principal lacks (ADMIN here), or a non-delegable bit (ACT_AS), is
/// hard-rejected with `ActAsDenied` before any work runs — on the normal
/// dispatch path and on SUBSCRIBE's separate branch alike (both call
/// `check_act_as`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn act_as_grant_beyond_delegator_is_denied() {
    use brain_metadata::api_keys::bits;
    use brain_protocol::SchemaReplaceRequest;

    let server = start(1).await;
    let svc_space = *uuid::Uuid::now_v7().as_bytes();
    // Holds SCHEMA_UPLOAD but NOT ADMIN.
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec!["*".to_string()],
    );
    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    let replace = RequestBody::SchemaReplace(SchemaReplaceRequest {
        schema_document: "namespace tenant_a\ndefine predicate prefers { kind: Preference object: Value<text> }\n".into(),
        force_drop_existing: true,
        act_as: Some(act_as_granting("tenant_a", "space-a", bits::ADMIN)),
        scope: brain_protocol::SchemaScope::Space,
    });
    let (op, body) = round_trip(&mut svc, 1, replace).await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::ActAsDenied,
        "ADMIN grant w/o ADMIN",
    );

    // ACT_AS is never delegable, even by a principal that holds it.
    let (op, body) = schema_upload_as(
        &mut svc,
        3,
        "namespace tenant_a\n",
        Some(act_as_granting("tenant_a", "space-a", bits::ACT_AS)),
    )
    .await;
    expect_error(op, &body, ErrorCodeWire::ActAsDenied, "ACT_AS grant");

    // The same bound applies to non-schema ops carrying a grant.
    let req = EncodeRequest {
        text: "never written".into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: Some(act_as_granting("tenant_a", "space-a", bits::ADMIN)),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (op, body) = round_trip(&mut svc, 5, RequestBody::Encode(req)).await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::ActAsDenied,
        "ADMIN grant on encode",
    );

    server.stop().await;
}

/// A typed-graph create under a delegation that names no end user lands in
/// the delegated space as the tenant's own name, and nowhere else; the
/// delegation reaches no row outside it, and an `act_as` the connection may
/// not use is refused.
///
/// - a delegated **create** with no subject is the tenant's name in the
///   delegated space: readable there, and not found from the delegating
///   credential's own space or from a sibling delegation;
/// - a delegated **mutation** of a row created outside the delegation is
///   refused;
/// - a connection holding one space's own key, which carries no `act_as`
///   grant, is refused when it names another space.
///
/// A first-party write by the same connection still works, which is the
/// control: the refusals are about the delegation, not about the verbs being
/// broken.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn delegated_typed_graph_writes_stay_in_the_delegated_space_and_say_which_check_refused() {
    use brain_metadata::api_keys::bits;
    use brain_protocol::{
        EntityCreateRequest, EntityGetRequest, EntityRenameRequest, EntityTombstoneRequest,
        EntityUpdateRequest,
    };

    let (server, _data_dir) = start_real().await; // one shard → both identities collocated
    let svc_space = *brain_core::SpaceId::derive_from_string("svc", "svc-own")
        .0
        .as_bytes();
    let svc_token = server.mint_with_may_act(
        "svc",
        svc_space,
        bits::ACT_AS | bits::STANDARD_SPACE | bits::SCHEMA_UPLOAD,
        vec!["*".to_string()],
    );
    let mut svc = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect svc");
    handshake_as(&mut svc, &svc_token).await;

    create_space_as(&mut svc, 99, "svc", "svc-own").await;
    create_space_as(&mut svc, 101, "tenant_a", "space-a").await;
    create_space_as(&mut svc, 103, "tenant_b", "space-b").await;
    let svc_person = declare_person_as(&mut svc, 105, "svc", "svc-own").await;
    let tenant_a_person = declare_person_as(&mut svc, 109, "tenant_a", "space-a").await;

    let as_a = || Some(act_as("tenant_a", "space-a"));
    let as_b = || Some(act_as("tenant_b", "space-b"));

    let get = |entity_id, act_as| RequestBody::EntityGet(EntityGetRequest { entity_id, act_as });

    // A delegated create naming no end user is the tenant's own name in the
    // delegated space.
    let (op, body) = round_trip(
        &mut svc,
        1,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: tenant_a_person,
            canonical_name: "Tenant Alice".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: as_a(),
        }),
    )
    .await;
    let delegated_id = match body {
        ResponseBody::EntityCreate(r) if op == Opcode::EntityCreateResp.as_u16() => r.entity_id,
        other => panic!("delegated create must succeed: 0x{op:04x} {other:?}"),
    };
    let (op, body) = round_trip(&mut svc, 15, get(delegated_id, as_a())).await;
    match body {
        ResponseBody::EntityGet(r) if op == Opcode::EntityGetResp.as_u16() => assert_eq!(
            r.entity.canonical_name.as_deref(),
            Some("Tenant Alice"),
            "the delegated create is readable in the delegated space"
        ),
        other => panic!("delegated get failed: 0x{op:04x} {other:?}"),
    }
    for (stream_id, label, act_as) in [
        (17u32, "the delegating credential's own space", None),
        (19, "a sibling delegation", as_b()),
    ] {
        let (op, body) = round_trip(&mut svc, stream_id, get(delegated_id, act_as)).await;
        expect_error(
            op,
            &body,
            ErrorCodeWire::EntityNotFound,
            &format!("ISOLATION BREACH: the delegated create was read from {label}"),
        );
    }

    // The control: the same connection writing for ITSELF carries its own
    // credential identity as the contributing subject, so the verb works and
    // the row exists. Without this the refusals below would also pass if
    // entity writes had simply stopped working.
    let (op, body) = round_trip(
        &mut svc,
        3,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: svc_person,
            canonical_name: "Alice".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: None,
        }),
    )
    .await;
    let entity_id = match body {
        ResponseBody::EntityCreate(r) if op == Opcode::EntityCreateResp.as_u16() => r.entity_id,
        other => panic!("first-party create must succeed: 0x{op:04x} {other:?}"),
    };

    // Every delegated mutation of that row is refused. The row exists and is
    // named, so the refusal is the scope wall and not a missing row in
    // disguise — which the first-party read below proves.
    for (stream_id, label, req) in [
        (
            5u32,
            "update as tenant_a",
            RequestBody::EntityUpdate(EntityUpdateRequest {
                entity_id,
                canonical_name: "Alice Cooper".into(),
                // No aliases: each spelling of a name is its own write, and
                // that validation would fire before any scope check.
                aliases: vec![],
                attributes_blob: Vec::new(),
                act_as: as_a(),
            }),
        ),
        (
            7,
            "update as tenant_b",
            RequestBody::EntityUpdate(EntityUpdateRequest {
                entity_id,
                canonical_name: "Owned By B".into(),
                aliases: vec![],
                attributes_blob: Vec::new(),
                act_as: as_b(),
            }),
        ),
        (
            9,
            "rename as tenant_b",
            RequestBody::EntityRename(EntityRenameRequest {
                entity_id,
                new_canonical_name: "Renamed By B".into(),

                act_as: as_b(),
            }),
        ),
        (
            11,
            "tombstone as tenant_b",
            RequestBody::EntityTombstone(EntityTombstoneRequest {
                entity_id,
                reason: "not yours".into(),
                act_as: as_b(),
            }),
        ),
    ] {
        let (op, body) = round_trip(&mut svc, stream_id, req).await;
        assert_eq!(
            op,
            Opcode::Error.as_u16(),
            "ISOLATION BREACH: delegated {label} reached the service principal's own \
             entity instead of being refused; got {body:?}"
        );
    }

    // And the row is intact, under the identity that wrote it: still there,
    // still named "Alice", carrying none of the attempts above.
    let (op, body) = round_trip(&mut svc, 13, get(entity_id, None)).await;
    match body {
        ResponseBody::EntityGet(r) if op == Opcode::EntityGetResp.as_u16() => {
            assert_eq!(r.entity.entity_id, entity_id);
            assert_eq!(
                r.entity.canonical_name.as_deref(),
                Some("Alice"),
                "the name comes back from the mention the first-party write sealed, \
                 and no delegated attempt displaced it"
            );
        }
        other => panic!("first-party get failed: 0x{op:04x} {other:?}"),
    }

    // A space's own key carries no act_as grant: naming another space is
    // refused, and nothing is created there.
    let space_a = *brain_core::SpaceId::derive_from_string("tenant_a", "space-a")
        .0
        .as_bytes();
    let owner_token = server.mint("tenant_a", space_a, bits::FULL);
    let mut owner = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect space-a owner");
    handshake_as(&mut owner, &owner_token).await;
    let (op, body) = round_trip(
        &mut owner,
        1,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: tenant_a_person,
            canonical_name: "Written Into B".into(),
            aliases: vec![],
            attributes_blob: Vec::new(),
            session_id: 0,
            act_as: as_b(),
        }),
    )
    .await;
    expect_error(
        op,
        &body,
        ErrorCodeWire::ActAsDenied,
        "a space key acting as another space",
    );

    server.stop().await;
}
