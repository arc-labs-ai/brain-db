//! Graceful shutdown preserves acknowledged writes — the "no data loss"
//! acceptance criterion at the *server* level.
//!
//! Brain's durability contract is WAL-before-acknowledge: an ENCODE that
//! returns a `memory_id` has been fsynced. This test proves that contract
//! holds across the production graceful-shutdown path — not just at the shard
//! level (covered by `shard.rs::wal_persists_across_restart`), but through the
//! full server: connection listener + admin + shards.
//!
//! Sequence:
//!   1. `start_with_real_keystore(dir)` — a full one-shard server on a
//!      persistent data dir and its real key material.
//!   2. Handshake, SPACE_CREATE the key's space, then ENCODE several memories;
//!      collect the acknowledged ids.
//!   3. `Server::stop()` — the graceful drain (signal → listener/admin exit →
//!      shard channels close → in-shard drain: scheduler → WAL flush → arena
//!      msync → joiner returns).
//!   4. `start_with_real_keystore(dir)` again — a brand-new server binds the
//!      same dir and replays the WAL / reseeds from the arena.
//!   5. RECALL each memory's text and assert its id comes back.
//!
//! With the harness's zero-vector stub dispatcher, semantic ranking is
//! degenerate, but the lexical (tantivy) retriever matches on real text — so a
//! cue overlapping the stored text deterministically surfaces the memory.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, MemoryInspectRequest, RecallRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::shared::enums::ErrorCategoryWire;
use brain_protocol::Frame;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;
const OWNER_BUSY_MAX_RETRIES: u32 = 400;
const OWNER_BUSY_BACKOFF_CAP: std::time::Duration = std::time::Duration::from_millis(100);
/// Even, so a resent request keeps an odd (client-initiated) stream id.
const OWNER_BUSY_STREAM_STEP: u32 = 1_000_000;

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

async fn round_trip_once(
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

/// One request, resent while the space owner answers Overloaded: the owner
/// serves one operation at a time and asks the client to retry. Each resend
/// takes a fresh odd stream id above every id these tests assign.
async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let mut attempt_stream_id = stream_id;
    for _ in 0..OWNER_BUSY_MAX_RETRIES {
        match round_trip_once(client, attempt_stream_id, req.clone()).await {
            (opcode, ResponseBody::Error(error))
                if opcode == Opcode::Error.as_u16()
                    && error.code == brain_protocol::shared::enums::ErrorCodeWire::Overloaded =>
            {
                let hint =
                    std::time::Duration::from_millis(error.retry_after_ms.unwrap_or(50).into());
                tokio::time::sleep(hint.min(OWNER_BUSY_BACKOFF_CAP)).await;
                attempt_stream_id += OWNER_BUSY_STREAM_STEP;
            }
            answer => return answer,
        }
    }
    panic!("the space owner stayed busy through {OWNER_BUSY_MAX_RETRIES} retries");
}

async fn handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "durability-tester".into(),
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

/// Send one ENCODE on `stream_id` without reading its response.
async fn send_encode(client: &mut TcpStream, stream_id: u32, req: EncodeRequest) {
    let frame = Frame::new(
        Opcode::EncodeReq.as_u16(),
        FLAG_EOS,
        stream_id,
        support_harness::operation_payload(&RequestBody::Encode(req), None),
    );
    send_frame(client, frame).await;
}

/// Create the key's space: every memory operation requires a created space,
/// and the space survives a restart like any other committed state.
async fn create_space(client: &mut TcpStream) {
    let response = round_trip(
        client,
        99,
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

/// ENCODE `text`, requiring success, and return the acknowledged (durable)
/// memory_id.
async fn encode(client: &mut TcpStream, stream_id: u32, text: &str) -> u128 {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => {
            panic!("encode must succeed to be a durable write: opcode={opcode} body={other:?}")
        }
    }
}

/// RECALL `cue` and return the memory_ids in the result set.
async fn recall_ids(client: &mut TcpStream, stream_id: u32, cue: &str) -> Vec<u128> {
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
        act_as: None,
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
        "expected RecallResp, got 0x{opcode:02x}"
    );
    match body {
        ResponseBody::Recall(r) => r.memories.iter().map(|h| h.memory_id).collect(),
        other => panic!("expected RecallResp, got {other:?}"),
    }
}

/// Read a memory back by id, bypassing every search index.
///
/// `MEMORY_INSPECT` is a direct metadata lookup, so it answers the durability
/// question on its own: did the acknowledged write survive the restart? A
/// recall cannot answer that, because it also depends on the lexical index
/// having been repopulated — an asynchronous step whose latency has nothing to
/// do with whether the bytes are on disk.
async fn inspect_found(client: &mut TcpStream, stream_id: u32, memory_id: u128) -> bool {
    let req = MemoryInspectRequest {
        limit: None,
        cursors: Default::default(),
        trace: false,
        memory_id,
        section_limit: None,
        as_of: None,
        include: Vec::new(),
        act_as: None,
    };
    let (_opcode, body) = round_trip(client, stream_id, RequestBody::MemoryInspect(req)).await;
    match body {
        // Present. A durable memory answers with its bundle.
        ResponseBody::MemoryInspect(_) => true,
        // Absent. `MEMORY_INSPECT` reports a missing memory with the
        // `NotFound` category now, like every sibling read, rather than a
        // success carrying `found: false`.
        ResponseBody::Error(e) if e.category == ErrorCategoryWire::NotFound => false,
        other => panic!("expected MEMORY_INSPECT_RESP or a NotFound error, got {other:?}"),
    }
}

/// Retry a recall until it surfaces `wanted` or a deadline passes. After
/// restart the lexical index is repopulated asynchronously, so a recall fired
/// immediately can race ahead of it; durability is about the write surviving,
/// which it does once the index catches up. Each attempt mints a fresh
/// request_id (in `recall_ids`) so idempotency never pins an early empty.
async fn recall_ids_until_contains(
    client: &mut TcpStream,
    mut stream_id: u32,
    cue: &str,
    wanted: u128,
) -> Vec<u128> {
    // 90s, not 3s: the loop returns the instant `wanted` surfaces (50ms poll),
    // so this ceiling only bites the worst case — the async post-restart lexical
    // reindex catching up under heavy CPU contention (the full workspace suite
    // sharing cores). The write's durability is already proven synchronously by
    // recovery (redb + arena repopulate before the shard serves); this only
    // waits out the index rebuild rather than flaking when the box is saturated.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    loop {
        let ids = recall_ids(client, stream_id, cue).await;
        if ids.contains(&wanted) || std::time::Instant::now() >= deadline {
            return ids;
        }
        stream_id += 2;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Acknowledged ENCODEs survive a graceful `Server::stop()` and are served by
/// a fresh server bound to the same data dir. This is the end-to-end
/// "no data loss" guarantee through the production shutdown path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn acknowledged_writes_survive_graceful_shutdown_and_restart() {
    // Caller-owned dir so it outlives the first server's stop().
    let dir = TempDir::new().expect("tmp");
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    // Distinctive phrases so the lexical retriever can re-find each one by a
    // cue that overlaps its text.
    let memories = [
        "the launch sequence checkpoint is alpha seven niner",
        "quarterly revenue beat the forecast by twelve percent",
        "the backup vault rotates its key every ninety days",
    ];
    let cues = [
        "launch sequence checkpoint alpha",
        "quarterly revenue forecast",
        "backup vault key rotation",
    ];

    // --- Server instance 1: encode + graceful shutdown ---
    let mut ids = Vec::new();
    {
        let server = start_with_real_keystore(dir.path()).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect 1");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;
        create_space(&mut client).await;

        for (i, text) in memories.iter().enumerate() {
            // Client-initiated streams must be odd.
            ids.push(encode(&mut client, 1 + (i as u32) * 2, text).await);
        }
        drop(client);

        // The production graceful drain: signal → listener/admin exit → shard
        // channels close → WAL flush + arena msync → joiners return. When this
        // resolves, every acknowledged write is durable on disk.
        server.stop().await;
    }

    // --- Server instance 2: same dir, must recover every write ---
    {
        let server = start_with_real_keystore(dir.path()).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect 2");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;

        // Durability first, on its own terms. This is the "no data loss"
        // criterion, and it must not be entangled with index latency: a direct
        // lookup either finds the acknowledged write or the write was lost.
        for (i, id) in ids.iter().enumerate() {
            assert!(
                inspect_found(&mut client, 1 + (i as u32) * 2, *id).await,
                "DATA LOSS: memory {} (\"{}\") was acknowledged before graceful \
                 shutdown and is absent after restart",
                id,
                memories[i],
            );
        }

        // Then searchability, which is a different property with a different
        // failure mode. The lexical index is repopulated asynchronously after
        // restart, so this is a latency assertion, and it must not be the ONLY
        // assertion: on its own it reports "DATA LOSS" whenever a loaded
        // machine takes longer than its budget, and the whole 6491-test suite
        // running alongside is load enough to do that.
        // Crying wolf on the flagship durability criterion is worse than not
        // checking it: people learn to ignore the failure, and a real
        // regression then hides in the noise.
        for (i, cue) in cues.iter().enumerate() {
            let got =
                recall_ids_until_contains(&mut client, 101 + (i as u32) * 2, cue, ids[i]).await;
            assert!(
                got.contains(&ids[i]),
                "NOT SEARCHABLE (the write itself survived — the assertion above \
                 passed): memory {} (\"{}\") did not surface within the index-rebuild \
                 budget; recall for \"{}\" returned {:?}",
                ids[i],
                memories[i],
                cue,
                got,
            );
        }
        drop(client);
        server.stop().await;
    }
}

/// A graceful shutdown with no writes in flight still restarts to an empty,
/// serving state — proves the drain/restart cycle is clean on the cold path,
/// not only when there's data to flush.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn graceful_shutdown_with_no_writes_restarts_clean() {
    let dir = TempDir::new().expect("tmp");
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    {
        let server = start_with_real_keystore(dir.path()).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect 1");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;
        create_space(&mut client).await;
        drop(client);
        server.stop().await;
    }

    {
        let server = start_with_real_keystore(dir.path()).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect 2");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;
        // The shard recovered to an empty, queryable state.
        let got = recall_ids(&mut client, 1, "anything at all").await;
        assert!(
            got.is_empty(),
            "expected empty recall on a fresh dir, got {got:?}"
        );
        drop(client);
        server.stop().await;
    }
}

/// Fire a burst of ENCODEs and shut the server down while writes are still
/// draining, then restart and prove the acknowledged ones survived.
///
/// This targets the shutdown-time `RefCell` borrow race: the per-shard WAL
/// drain task holds a shared borrow of `shard.wal` across its
/// `append_many().await`, and the shutdown path takes the WAL out of the same
/// cell with `borrow_mut()`. If the drain task can be parked mid-append when
/// `borrow_mut()` runs, the cell double-borrows and panics — aborting the
/// shard thread mid-shutdown and skipping the WAL/arena flush. By pipelining
/// many encodes and reading back only the head of the response stream before
/// stopping, the drain task is maximally likely to be in-flight at `stop()`. A
/// clean `stop()` (no panic, no hang) plus recovery of every acknowledged id
/// proves the shutdown ordering cancels the drain task before reclaiming the
/// WAL and still flushes.
///
/// The durability claim is over the writes the server ACKNOWLEDGED. A space's
/// owner serves one operation at a time and refuses the rest of a pipelined
/// burst as busy, as admission control may too; a busy refusal carries no
/// durability claim, so that write is sent again on a fresh stream, keeping a
/// write in flight until shutdown. Any other error on the write path fails.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn burst_encode_then_graceful_shutdown_does_not_panic_and_flushes() {
    let dir = TempDir::new().expect("tmp");
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    // How many to pipeline vs. how many acks to read before stopping. The
    // unread tail stays in flight through the drain task at shutdown.
    const BURST: u32 = 16;
    const ACKED_BEFORE_STOP: u32 = 4;

    // Each acknowledged write, paired with the burst index that produced it.
    let mut durable_ids: Vec<(u32, u128)> = Vec::new();
    {
        let server = start_with_real_keystore(dir.path()).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect 1");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;
        create_space(&mut client).await;

        let burst_request = |i: u32| EncodeRequest {
            text: format!("burst drain memory number {i} sentinel phrase zebra{i}"),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: true,
        };
        // Each open client stream, keyed by stream id, with the burst index and
        // the request it carries. Client-initiated streams are odd.
        let mut open: std::collections::HashMap<u32, (u32, EncodeRequest)> =
            std::collections::HashMap::new();
        let mut next_stream_id = 1u32;

        // Pipeline the whole burst without waiting for acks: back-to-back
        // frames on odd client stream ids.
        for i in 0..BURST {
            let req = burst_request(i);
            send_encode(&mut client, next_stream_id, req.clone()).await;
            open.insert(next_stream_id, (i, req));
            next_stream_id += 2;
        }

        // Read responses and keep the ACKNOWLEDGED writes: an ack is
        // fsynced-durable by contract, and the durability claim is about what
        // the server acknowledged, never about how many frames arrived.
        // Responses arrive in completion order, not send order, so `stream_id`
        // pairs a response with its request.
        //
        // A busy refusal (ResourceExhausted / Unavailable) is not an
        // acknowledgement and carries no durability claim: that write is sent
        // again on a fresh stream, so writes stay in flight through the drain
        // task at `stop()`, which is the race this test exists to catch. Any
        // other error is a genuine fault on the write path and fails here.
        const FRAME_READ_BUDGET: u32 = BURST * 64;
        let mut refusals = 0u32;
        let mut frames_read = 0u32;
        while durable_ids.len() < ACKED_BEFORE_STOP as usize && frames_read < FRAME_READ_BUDGET {
            let resp = read_one_frame(&mut client).await;
            frames_read += 1;
            let stream_id = resp.header.stream_id_u32();
            let (index, req) = open.remove(&stream_id).unwrap_or_else(|| {
                panic!("response carried stream_id {stream_id}, which no open burst write holds")
            });
            let opcode = Opcode::from_u16(resp.header.opcode_u16()).expect("known opcode");
            let body = ResponseBody::decode(opcode, support_harness::operation_frame_body(&resp))
                .expect("decode resp");
            match body {
                ResponseBody::Encode(r) => {
                    durable_ids.push((index, r.memory_id));
                }
                ResponseBody::Error(e)
                    if e.category == ErrorCategoryWire::ResourceExhausted
                        || e.category == ErrorCategoryWire::Unavailable =>
                {
                    refusals += 1;
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                    send_encode(&mut client, next_stream_id, req.clone()).await;
                    open.insert(next_stream_id, (index, req));
                    next_stream_id += 2;
                }
                other => panic!(
                    "burst encode on stream {stream_id} must ack with EncodeResp or be \
                     refused as busy (ResourceExhausted / Unavailable); got {other:?}"
                ),
            }
        }
        assert!(
            durable_ids.len() == ACKED_BEFORE_STOP as usize,
            "the engine acknowledged {} of {ACKED_BEFORE_STOP} writes within \
             {FRAME_READ_BUDGET} responses ({refusals} busy refusals)",
            durable_ids.len()
        );
        drop(client);

        // Stop immediately — the unread tail is still draining. This must
        // return (no panic-induced hang) within the drain budget.
        server.stop().await;
    }

    assert!(
        durable_ids.len() <= ACKED_BEFORE_STOP as usize,
        "collected more acks than the loop's quota: {}",
        durable_ids.len()
    );

    // Restart on the same dir; every acknowledged write must be recoverable —
    // proving the shutdown flushed the WAL/arena rather than aborting on a
    // borrow panic.
    {
        let server = start_with_real_keystore(dir.path()).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect 2");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;

        for (slot, &(index, id)) in durable_ids.iter().enumerate() {
            let cue = format!("burst drain memory number {index} sentinel zebra{index}");
            let got = recall_ids_until_contains(&mut client, 1 + (slot as u32) * 2, &cue, id).await;
            assert!(
                got.contains(&id),
                "DATA LOSS: acknowledged burst write {id} (burst index {index}) was not \
                 recoverable after graceful shutdown; recall for \"{cue}\" returned {got:?}"
            );
        }
        drop(client);
        server.stop().await;
    }
}
