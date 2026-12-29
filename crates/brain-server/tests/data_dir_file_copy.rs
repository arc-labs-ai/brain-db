//! A file-level copy of a stopped Brain's data directory is a backup: a Brain
//! booted on the copy serves every memory the original held, and it never
//! shares a file with the original.
//!
//! Linux-only because the shard runtime uses Glommio.

#![cfg(target_os = "linux")]

use std::os::unix::fs::MetadataExt;
use std::path::Path;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::memory::RecallRequest;
use brain_protocol::{Frame, MemoryInspectRequest};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;

async fn read_one_frame(stream: &mut TcpStream) -> Frame {
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("frame header")
        .payload_len_u32() as usize;
    let mut buf = vec![0; brain_protocol::HEADER_SIZE + payload_len];
    buf[..brain_protocol::HEADER_SIZE].copy_from_slice(&header);
    stream
        .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
        .await
        .expect("payload");
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn connect(server: &Server, token: &[u8]) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    let hello = RequestBody::Hello(HelloPayload {
        client_id: "data-dir-file-copy".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    })
    .encode();
    send_frame(
        &mut client,
        Frame::new(Opcode::Hello.as_u16(), FLAG_EOS, 0, hello),
    )
    .await;
    assert_eq!(
        read_one_frame(&mut client).await.header.opcode_u16(),
        Opcode::Welcome.as_u16()
    );
    let auth = RequestBody::Auth(AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    })
    .encode();
    send_frame(
        &mut client,
        Frame::new(Opcode::Auth.as_u16(), FLAG_EOS, 0, auth),
    )
    .await;
    assert_eq!(
        read_one_frame(&mut client).await.header.opcode_u16(),
        Opcode::AuthOk.as_u16()
    );
    client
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

fn prepare_namespace(data_dir: &Path) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("shard directories");
    let db =
        brain_metadata::MetadataDb::open(shard_root.join("metadata.redb")).expect("shard registry");
    let txn = db.write_txn().expect("write namespace");
    brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 1)
        .expect("register test namespace");
    txn.commit().expect("commit namespace");
}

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

async fn encode(client: &mut TcpStream, stream_id: u32, text: &str) -> u128 {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 0,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        }),
    )
    .await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("expected EncodeResp, got {other:?}"),
    }
}

async fn recall(client: &mut TcpStream, stream_id: u32, cue: &str) -> Vec<u128> {
    let request = RecallRequest {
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
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Recall(request)).await;
    assert_eq!(opcode, Opcode::RecallResp.as_u16(), "{body:?}");
    let ResponseBody::Recall(result) = body else {
        panic!("expected RECALL response")
    };
    result.memories.iter().map(|m| m.memory_id).collect()
}

async fn inspect_found(client: &mut TcpStream, stream_id: u32, memory_id: u128) -> bool {
    let (_, body) = round_trip(
        client,
        stream_id,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            trace: false,
            memory_id,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: None,
        }),
    )
    .await;
    matches!(body, ResponseBody::MemoryInspect(_))
}

/// Copy every file into new files, as `cp -r` or a tar restore does.
fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create copy directory");
    for entry in std::fs::read_dir(from).expect("read data directory") {
        let entry = entry.expect("directory entry");
        let target = to.join(entry.file_name());
        let kind = entry.file_type().expect("entry type");
        if kind.is_dir() {
            copy_tree(&entry.path(), &target);
        } else if kind.is_symlink() {
            let link = std::fs::read_link(entry.path()).expect("read link");
            std::os::unix::fs::symlink(link, &target).expect("copy link");
        } else {
            std::fs::copy(entry.path(), &target).expect("copy file");
        }
    }
}

fn inodes(root: &Path) -> std::collections::BTreeSet<(u64, u64)> {
    let mut found = std::collections::BTreeSet::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(path) = pending.pop() {
        let metadata = std::fs::symlink_metadata(&path).expect("metadata");
        if metadata.is_dir() {
            for entry in std::fs::read_dir(&path).expect("read directory") {
                pending.push(entry.expect("entry").path());
            }
        } else if metadata.is_file() {
            found.insert((metadata.dev(), metadata.ino()));
        }
    }
    found
}

#[tokio::test(flavor = "current_thread")]
async fn a_file_copy_of_a_stopped_data_directory_boots_with_every_memory_readable() {
    let original = TempDir::new().expect("tmp");
    prepare_namespace(original.path());
    let server = start_with_real_keystore(original.path()).await;
    let mut client = connect(&server, &server.token.clone()).await;
    create_space(&mut client).await;
    let first = encode(&mut client, 1, "restored HERON-7 first note").await;
    let second = encode(&mut client, 3, "restored HERON-7 second note").await;
    let space = server.default_space;
    drop(client);
    server.stop().await;

    let restored = TempDir::new().expect("tmp");
    copy_tree(original.path(), restored.path());
    assert!(
        inodes(original.path()).is_disjoint(&inodes(restored.path())),
        "the copy shares no file with the original"
    );
    drop(original);

    let server = start_with_real_keystore(restored.path()).await;
    let token = server.mint("test", space, brain_metadata::api_keys::bits::FULL);
    let mut client = connect(&server, &token).await;
    let found = recall(&mut client, 1, "heron-7").await;
    assert!(found.contains(&first), "{found:?}");
    assert!(found.contains(&second), "{found:?}");
    assert!(inspect_found(&mut client, 3, first).await);
    assert!(inspect_found(&mut client, 5, second).await);
    let third = encode(&mut client, 7, "restored HERON-7 written after restore").await;
    assert!(recall(&mut client, 9, "heron-7").await.contains(&third));
    server.stop().await;
}
