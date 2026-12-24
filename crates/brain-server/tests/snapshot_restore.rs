//! Backup and offline restore through the production admin and native planes.
//! Restored shards recover tenant rows from their bundles and retain space
//! isolation. Integrity and completeness checks run before replacement.

#![cfg(target_os = "linux")]

use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, LlmCredentialGetRequest, RecallRequest, RequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_server::shard::snapshot_manifest::{SnapshotManifest, MANIFEST_FILE};
use brain_storage::layout::{
    captured_as, CapturedAs, ARENA_FILE, KEYSTORE_DIR, LLM_CREDENTIALS_DB_FILE, METADATA_DB_FILE,
    RECEIPTS_DB_FILE, SHARD_UUID_FILE, SNAPSHOTS_DIR, SPACE_RECORDS_FILE,
};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;
use brain_server::shard;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers (mirror graceful_shutdown_durability.rs).
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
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
    let (frame, rest) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    debug_assert!(rest.is_empty());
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
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

async fn handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "snapshot-restore-tester".into(),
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

/// Create the authenticated caller's space; every memory operation runs in it.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let req = SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::SpaceCreate(req)).await;
    match body {
        ResponseBody::SpaceCreate(r) if opcode == Opcode::SpaceCreateResp.as_u16() => {
            assert!(r.created, "SPACE_CREATE must publish a fresh space")
        }
        other => panic!("SPACE_CREATE failed: opcode={opcode} body={other:?}"),
    }
}

fn prepare_namespace(data_dir: &Path) {
    let root = shard_root(data_dir);
    brain_storage::ensure_dirs(&root).expect("shard directories");
    let db = brain_metadata::MetadataDb::open(root.join(METADATA_DB_FILE)).expect("shard registry");
    let txn = db.write_txn().expect("write namespace");
    brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 1)
        .expect("register test namespace");
    txn.commit().expect("commit namespace");
}

/// Boot one shard on real key material, then connect as `space` in namespace
/// "test" and create that space.
async fn start_active_space(data_dir: &Path, space: [u8; 16]) -> (Server, TcpStream) {
    prepare_namespace(data_dir);
    let server = start_with_real_keystore(data_dir).await;
    let mut client = connect_space(&server, space).await;
    // The first client creates its space on the first client-initiated stream.
    create_space(&mut client, 1).await;
    (server, client)
}

async fn connect_space(server: &Server, space: [u8; 16]) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake(
        &mut client,
        &server.mint("test", space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    client
}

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
        other => panic!("encode must succeed: opcode={opcode} body={other:?}"),
    }
}

#[tokio::test]
async fn every_durable_file_of_a_shard_is_captured_safely_or_excluded_with_a_reason() {
    // redb 5.0.1, src/tree_store/page_store/header.rs, MAGICNUMBER.
    const REDB_MAGIC: &[u8] = b"redb\x1a\x0a\xa9\x0d\x0a";

    let dir = TempDir::new().unwrap();
    let checkpoint = Arc::new(brain_metadata::CheckpointDurability::default());
    let server = support_harness::start_with_configured_provider(
        dir.path(),
        support_harness::stub_dispatcher(),
        support_harness::ProviderKey {
            namespace: "test",
            provider: "openai",
            base_url: "https://llm-stub.invalid/v1",
            model: "fixture",
            api_key: "fixture-provider-key",
        },
        |config| config.with_checkpoint_registry(checkpoint.clone()),
    )
    .await;
    let mut client = connect_space(&server, server.default_space).await;
    let (_, body) = round_trip(
        &mut client,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Disabled,
        }),
    )
    .await;
    assert!(matches!(body, ResponseBody::SpaceCreate(reply) if reply.created));

    let (_, body) = round_trip(
        &mut client,
        3,
        RequestBody::LlmCredentialGet(LlmCredentialGetRequest { act_as: None }),
    )
    .await;
    assert!(
        matches!(body, ResponseBody::LlmCredentialGet(ref reply) if reply.credential.is_some()),
        "{body:?}"
    );

    encode(
        &mut client,
        5,
        "A memory written before the receipted operation.",
    )
    .await;
    let request = RequestBody::Encode(EncodeRequest {
        text: "A receipted memory survives in the shard bundle.".into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    let key = *uuid::Uuid::now_v7().as_bytes();
    for (stream, replayed) in [(7, false), (9, true)] {
        send_frame(
            &mut client,
            Frame::new(
                request.opcode().as_u16(),
                FLAG_EOS,
                stream,
                support_harness::operation_payload(&request, Some(key)),
            ),
        )
        .await;
        let response = read_one_frame(&mut client).await;
        assert_eq!(response.header.opcode_u16(), Opcode::EncodeResp.as_u16());
        let (envelope, _) =
            brain_protocol::envelope::ResponseEnvelope::decode_prefix(&response.payload).unwrap();
        assert_eq!(envelope.receipt.replayed, replayed);
    }

    let root = shard_root(dir.path());
    let mut pending = vec![root.clone()];
    let mut stores = Vec::new();
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                pending.push(path);
                continue;
            }
            let relative = path.strip_prefix(&root).unwrap();
            let policy = captured_as(relative)
                .unwrap_or_else(|| panic!("unclassified shard file {}", relative.display()));
            let mut magic = [0; REDB_MAGIC.len()];
            let mut file = std::fs::File::open(&path).unwrap();
            match file.read_exact(&mut magic) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => continue,
                Err(error) => panic!("read {}: {error}", relative.display()),
            }
            if magic.as_slice() == REDB_MAGIC {
                match policy {
                    CapturedAs::InPlaceStore => {
                        assert!(
                            checkpoint.is_on_capture_list(&path),
                            "{}",
                            relative.display()
                        );
                        stores.push(relative.to_owned());
                    }
                    CapturedAs::Excluded(reason) => assert!(!reason.is_empty()),
                    _ => panic!("redb file {} classified as {policy:?}", relative.display()),
                }
            }
        }
    }
    for name in [
        METADATA_DB_FILE,
        SPACE_RECORDS_FILE,
        LLM_CREDENTIALS_DB_FILE,
        RECEIPTS_DB_FILE,
    ] {
        assert!(
            stores.iter().any(|path| path.ends_with(name)),
            "missing {name}"
        );
    }
    assert!(stores
        .iter()
        .any(|path| path == Path::new(METADATA_DB_FILE)));
    assert!(stores.iter().any(|path| {
        path.starts_with(brain_storage::layout::NS_DIR) && path.ends_with(METADATA_DB_FILE)
    }));
    assert!(stores
        .iter()
        .any(|path| path == Path::new(RECEIPTS_DB_FILE)));
    let backup = take_backup(&server, dir.path()).await;
    for relative in stores {
        assert!(
            backup.join(&relative).is_file(),
            "backup omitted {}",
            relative.display()
        );
    }
    drop(client);
    server.stop().await;
}

// ---------------------------------------------------------------------------
// Admin HTTP helpers.
// ---------------------------------------------------------------------------

async fn http_request(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect admin");
    // Admin /v1 routes are gated on the operator secret; Config::for_tests
    // sets it to "test-admin-token".
    let req = format!(
        "{method} {path} HTTP/1.1\r\nhost: localhost\r\ncontent-type: application/json\r\n\
         authorization: Bearer test-admin-token\r\n\
         content-length: {len}\r\nconnection: close\r\n\r\n{body}",
        len = body.len(),
    );
    stream.write_all(req.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    let response = String::from_utf8_lossy(&buf).into_owned();
    let first_line = response.lines().next().unwrap_or("");
    let code = first_line
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let resp_body = response
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_owned())
        .unwrap_or_default();
    (code, resp_body)
}

/// Extract `"id":N` from a small JSON response.
fn parse_id(body: &str) -> u64 {
    let needle = "\"id\":";
    let start = body.find(needle).expect("id field present") + needle.len();
    let rest = &body[start..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().expect("id is u64")
}

fn shard_root(dir: &Path) -> PathBuf {
    dir.join("0")
}

fn read_shard_uuid(dir: &Path) -> [u8; 16] {
    let bytes = std::fs::read(shard_root(dir).join(SHARD_UUID_FILE)).expect("shard.uuid");
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&bytes[..16]);
    uuid
}

fn snapshot_dir(dir: &Path, id: u64) -> PathBuf {
    shard_root(dir)
        .join(SNAPSHOTS_DIR)
        .join(format!("{id:020}"))
}

/// Count rows in an offline generation's memory table.
fn count_memory_rows_at(metadata_db: &Path) -> u64 {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use redb::ReadableTableMetadata;

    let md = brain_metadata::MetadataDb::open(metadata_db).expect("open metadata");
    let rtxn = md.read_txn().expect("read_txn");
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .expect("open MEMORIES_TABLE");
    let n = table.len().expect("table len");
    drop(table);
    drop(rtxn);
    n
}

fn space_records_path(dir: &Path, space: [u8; 16]) -> PathBuf {
    let root = shard_root(dir);
    let namespace = {
        let shard = brain_metadata::MetadataDb::open(root.join(METADATA_DB_FILE))
            .expect("open shard registry");
        let rtxn = shard.read_txn().expect("read namespace registry");
        brain_metadata::namespace::namespace_lookup_by_name(&rtxn, "test")
            .expect("lookup test namespace")
            .expect("test namespace exists")
    };
    let entry = brain_storage::load_catalog(&root)
        .expect("load namespace catalog")
        .into_iter()
        .find(|entry| entry.id == namespace.raw())
        .expect("test namespace has a durable address");
    let namespace_paths = brain_storage::NamespacePaths::at(&root, entry.uuid);
    let control = brain_metadata::MetadataDb::open(namespace_paths.metadata_db())
        .expect("open namespace placement store");
    let placements = brain_metadata::SpacePlacements::new(
        control.db(),
        namespace_paths.uuid(),
        std::num::NonZeroU64::MIN,
    )
    .expect("open space placements");
    let placement = placements
        .lookup(brain_core::SpaceId::from(space))
        .expect("read space placement")
        .expect("SPACE_CREATE published a placement");
    let identity = placement.intent().identity();
    drop(control);
    let paths = brain_storage::SpaceGenerationPaths::new(&root, &namespace_paths, identity)
        .expect("derive space generation paths");
    paths.records()
}

fn count_space_memory_rows(dir: &Path, space: [u8; 16]) -> u64 {
    count_memory_rows_at(&space_records_path(dir, space))
}

async fn take_backup(server: &Server, dir: &Path) -> PathBuf {
    let (code, body) = http_request(server.admin_addr, "POST", "/v1/snapshots?shard=0", "").await;
    assert_eq!(code, 201, "create snapshot response: {body}");
    snapshot_dir(dir, parse_id(&body))
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let destination = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &destination);
        } else {
            std::fs::copy(entry.path(), destination).unwrap();
        }
    }
}

async fn recall_space(client: &mut TcpStream, cue: &str, expected: u128) -> Vec<u128> {
    // Match the routing fixture's polling window for asynchronous text indexing.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(3);
    // Native clients start at stream one and increment by two.
    let mut stream = 1;
    loop {
        let req = RecallRequest {
            scope: Default::default(),
            trace: false,
            cue_text: cue.into(),
            subject_name: String::new(),
            // A response can fit both memories used to probe space isolation.
            max_results: 2,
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
            include_text: true,
            txn_id: None,
            act_as: None,
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            event_operator: None,
            time_window: None,
        };
        let (opcode, body) = round_trip(client, stream, RequestBody::Recall(req)).await;
        assert_eq!(opcode, Opcode::RecallResp.as_u16(), "recall: {body:?}");
        let ResponseBody::Recall(answer) = body else {
            panic!("expected recall response: {body:?}");
        };
        assert!(answer.is_final);
        let hits: Vec<_> = answer
            .memories
            .into_iter()
            .map(|memory| memory.memory_id)
            .collect();
        if hits.contains(&expected) || tokio::time::Instant::now() >= deadline {
            return hits;
        }
        // Each retry uses a fresh stream and gives indexing time to publish.
        stream += 2;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

// Four test runtime threads match the integration harness's parallel server workload.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restore_returns_every_space_to_the_bundle() {
    let dir = TempDir::new().unwrap();
    let space = *uuid::Uuid::now_v7().as_bytes();
    let before = [
        "the orbital relay station broadcasts on band gamma four",
        "the vault combination rotates each lunar cycle",
        "the courier departs at dawn from terminal nine",
    ];
    let (server, mut client) = start_active_space(dir.path(), space).await;
    // The create used the first odd stream. Each encode gets its own stream.
    for (stream, text) in (3..).step_by(2).zip(before) {
        encode(&mut client, stream, text).await;
    }
    let bundle = take_backup(&server, dir.path()).await;
    // Follow the three backup encodes with a fourth on the next odd stream.
    encode(
        &mut client,
        9,
        "the eclipse festival begins under the violet moon",
    )
    .await;
    drop(client);
    server.stop().await;

    let root = shard_root(dir.path());
    let records = space_records_path(dir.path(), space);
    let relative = records.strip_prefix(&root).unwrap().to_str().unwrap();
    let manifest = SnapshotManifest::read_from(&bundle.join(MANIFEST_FILE)).unwrap();
    assert!(manifest.files.contains_key(relative));
    assert_eq!(
        count_space_memory_rows(dir.path(), space),
        before.len() as u64 + 1
    );

    shard::restore::restore_snapshot(&bundle, &root, read_shard_uuid(dir.path())).unwrap();
    start_with_real_keystore(dir.path()).await.stop().await;
    assert_eq!(
        count_space_memory_rows(dir.path(), space),
        before.len() as u64
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_shard_restored_from_its_bundle_alone_into_an_empty_data_dir_recalls_its_spaces() {
    let original = TempDir::new().unwrap();
    let east = *uuid::Uuid::now_v7().as_bytes();
    let west = *uuid::Uuid::now_v7().as_bytes();
    let (server, mut east_client) = start_active_space(original.path(), east).await;
    let mut west_client = connect_space(&server, west).await;
    // Both connections create their space on the first odd stream.
    create_space(&mut west_client, 1).await;
    // The next odd stream encodes memories matching the same recall cue.
    let east_memory = encode(
        &mut east_client,
        3,
        "My meeting preferences include a cedar hall.",
    )
    .await;
    let west_memory = encode(
        &mut west_client,
        3,
        "My meeting preferences include a marble hall.",
    )
    .await;
    let bundle = take_backup(&server, original.path()).await;
    let uuid = read_shard_uuid(original.path());
    drop((east_client, west_client));
    server.stop().await;

    let bundle_copy = TempDir::new().unwrap();
    copy_tree(&bundle, bundle_copy.path());
    let data = TempDir::new().unwrap();
    // These paths are the deployment key-source inputs used by the real-keystore harness.
    for name in [KEYSTORE_DIR, "destruction-log"] {
        copy_tree(&original.path().join(name), &data.path().join(name));
    }
    let kek = brain_crypto::kek_file::KEK_FILE_NAME;
    std::fs::copy(original.path().join(kek), data.path().join(kek)).unwrap();
    drop(original);
    shard::restore::restore_snapshot(bundle_copy.path(), &shard_root(data.path()), uuid).unwrap();

    let restored = start_with_real_keystore(data.path()).await;
    let mut east_client = connect_space(&restored, east).await;
    let mut west_client = connect_space(&restored, west).await;
    let east_hits = recall_space(&mut east_client, "meeting preferences", east_memory).await;
    let west_hits = recall_space(&mut west_client, "meeting preferences", west_memory).await;
    assert!(east_hits.contains(&east_memory), "east hits: {east_hits:?}");
    assert!(
        !east_hits.contains(&west_memory),
        "east hits: {east_hits:?}"
    );
    assert!(west_hits.contains(&west_memory), "west hits: {west_hits:?}");
    assert!(
        !west_hits.contains(&east_memory),
        "west hits: {west_hits:?}"
    );
    drop((east_client, west_client));
    restored.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restore_refuses_a_bundle_missing_a_generation_store() {
    let dir = TempDir::new().unwrap();
    let space = *uuid::Uuid::now_v7().as_bytes();
    let (server, client) = start_active_space(dir.path(), space).await;
    let bundle = take_backup(&server, dir.path()).await;
    drop(client);
    server.stop().await;

    let root = shard_root(dir.path());
    let records = space_records_path(dir.path(), space);
    let relative = records.strip_prefix(&root).unwrap().to_str().unwrap();
    std::fs::remove_file(bundle.join(relative)).unwrap();
    let manifest_path = bundle.join(MANIFEST_FILE);
    let mut manifest = SnapshotManifest::read_from(&manifest_path).unwrap();
    manifest
        .files
        .remove(relative)
        .expect("manifest names records");
    manifest.write_to(&manifest_path).unwrap();

    let live = [root.join(ARENA_FILE), root.join(METADATA_DB_FILE)];
    let before = live.each_ref().map(|path| std::fs::read(path).unwrap());
    let error =
        shard::restore::restore_snapshot(&bundle, &root, read_shard_uuid(dir.path())).unwrap_err();
    assert!(matches!(error, shard::restore::RestoreError::Incomplete { file } if file == relative));
    assert_eq!(live.map(|path| std::fs::read(path).unwrap()), before);
}

/// Corrupting a single byte of a bundle file makes restore refuse the
/// bundle (BLAKE3 integrity) and leave the target data dir untouched.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restore_rejects_corrupt_bundle() {
    let dir = TempDir::new().expect("tmp");
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    let snapshot_id;
    {
        let (server, mut client) = start_active_space(dir.path(), space_id).await;
        encode(
            &mut client,
            3,
            "the lighthouse keeper logs the tide at midnight",
        )
        .await;

        let (code, body) =
            http_request(server.admin_addr, "POST", "/v1/snapshots?shard=0", "").await;
        assert_eq!(code, 201, "snapshot create should 201; body={body}");
        snapshot_id = parse_id(&body);

        drop(client);
        server.stop().await;
    }

    let uuid = read_shard_uuid(dir.path());
    let snap = snapshot_dir(dir.path(), snapshot_id);

    // Flip one byte of metadata.redb in the bundle.
    let target = snap.join(METADATA_DB_FILE);
    let mut bytes = std::fs::read(&target).expect("read bundle metadata");
    bytes[0] ^= 0xFF;
    std::fs::write(&target, bytes).expect("write corrupt metadata");

    // Snapshot the live arena before the attempted restore.
    let live_arena = shard_root(dir.path()).join(ARENA_FILE);
    let before = std::fs::read(&live_arena).expect("read live arena");

    let err = shard::restore::restore_snapshot(&snap, &shard_root(dir.path()), uuid)
        .expect_err("corrupt bundle must be rejected");
    assert!(
        matches!(err, shard::restore::RestoreError::Integrity { .. }),
        "expected Integrity error, got {err:?}"
    );

    // The data dir was not touched — verification runs before placement.
    let after = std::fs::read(&live_arena).expect("read live arena after");
    assert_eq!(
        before, after,
        "arena must be untouched on a rejected restore"
    );
}
