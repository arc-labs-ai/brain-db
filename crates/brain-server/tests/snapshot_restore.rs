//! Snapshot → restore round-trip through the production stack.
//!
//! **The disaster-recovery contract is not met, and the first test is the
//! measurement of what is met instead.** A snapshot bundle reflinks the
//! shard-root `arena.bin`, the shard-root `metadata.redb` and the WAL tail;
//! every tenant row lives in its namespace's own store under `ns/<id>/`, which
//! the bundle never names. So a bundle holds no tenant row, a restore replaces
//! no namespace store, and a restore to LSN X leaves every row written after X
//! in place. Architecture **I2** states the same gap; the first test pins it.
//!
//! What the two tests cover:
//!   - a snapshot taken at LSN X, after which the shard is mutated, does NOT
//!     rewind the rows — the bundle's manifest names no namespace store, the
//!     shard-root store it does carry holds no memory row, and the namespace
//!     store keeps all four memories across the restore;
//!   - corrupting one byte of a bundle file makes restore refuse it (BLAKE3
//!     integrity), leaving the data dir untouched.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;
use brain_server::shard;

mod support_harness;

use support_harness::start_in;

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
    let payload_len = u32::from_be_bytes([0, header[16], header[17], header[18]]) as usize;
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
        Frame::new(opcode, FLAG_EOS, stream_id, req.encode()),
    )
    .await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        &resp.payload,
    )
    .expect("decode resp");
    (resp_opcode, body)
}

async fn handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "snapshot-restore-tester".into(),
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

async fn encode(client: &mut TcpStream, stream_id: u32, text: &str) -> u128 {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        txn_id: None,
        occurred_at_unix_nanos: None,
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
    let bytes = std::fs::read(shard_root(dir).join("shard.uuid")).expect("shard.uuid");
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&bytes[..16]);
    uuid
}

fn snapshot_dir(dir: &Path, id: u64) -> PathBuf {
    shard_root(dir).join("snapshots").join(format!("{id:020}"))
}

/// Count rows in a store's MEMORIES table by opening the on-disk redb file
/// directly (read-only).
fn count_memory_rows_at(metadata_db: &Path) -> u64 {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use redb::{ReadableDatabase, ReadableTableMetadata};

    // Read the file as it is, at whatever level it was written: opening it as
    // a full metadata store would seed tables into a store that holds one
    // level's only.
    let db = redb::Database::open(metadata_db).expect("open store file");
    let rtxn = db.begin_read().expect("read_txn");
    match rtxn.open_table(MEMORIES_TABLE) {
        Ok(table) => table.len().expect("table len"),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(e) => panic!("open MEMORIES_TABLE: {e}"),
    }
}

/// A tenant's memory rows live in its spaces' own stores, `ns/<id>/<ord>/`.
/// The shard-root `metadata.redb` holds the namespace registry, the checkpoint
/// log and the worker state, and no tenant row at all.
fn count_namespace_memory_rows(dir: &Path, namespace: brain_core::NamespaceId) -> u64 {
    let ns_root = brain_storage::NamespacePaths::at(shard_root(dir), namespace)
        .root()
        .to_path_buf();
    let Ok(entries) = std::fs::read_dir(&ns_root) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.parse::<u16>().is_ok())
        })
        .map(|e| e.path().join(brain_storage::ROWS_DB_FILE))
        .filter(|p| p.is_file())
        .map(|p| count_memory_rows_at(&p))
        .sum()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A snapshot bundle carries every space's rows, so a restore rewinds them.
///
/// Architecture **I2**: a snapshot is each space's `rows.redb` (and its
/// namespace's `ns.meta`), copied at a committed point. A restore places
/// those stores back and replaces the target's whole `ns/` tree, so a memory
/// written after the snapshot is gone afterwards — the point-in-time
/// contract. Erased data does not come back with it: payloads are ciphertext
/// and the keystore is outside the bundle and never rolled back.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn snapshot_bundle_carries_each_spaces_rows_so_a_restore_rewinds_them() {
    let dir = TempDir::new().expect("tmp");
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    let pre_snapshot = [
        "the orbital relay station broadcasts on band gamma four",
        "the vault combination rotates each lunar cycle",
        "the courier departs at dawn from terminal nine",
    ];
    let post_snapshot = "the eclipse festival begins under the violet moon";

    let snapshot_id;
    let namespace;

    // --- Instance 1: encode, snapshot, mutate, stop ---
    {
        let server = start_in(dir.path(), 1).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect 1");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;

        let mut first = None;
        for (i, text) in pre_snapshot.iter().enumerate() {
            let id = encode(&mut client, 1 + (i as u32) * 2, text).await;
            first.get_or_insert(id);
        }
        // Every id a write returns names the namespace holding its row, so the
        // store under test is chosen from the data rather than guessed.
        namespace = brain_core::MemoryId::from_raw(first.expect("three encodes")).namespace();

        // Take the snapshot over the admin HTTP plane.
        let (code, body) =
            http_request(server.admin_addr, "POST", "/v1/snapshots?shard=0", "").await;
        assert_eq!(code, 201, "snapshot create should 201; body={body}");
        snapshot_id = parse_id(&body);

        // Mutate after the snapshot (the 4th memory, M4).
        encode(&mut client, 99, post_snapshot).await;

        drop(client);
        server.stop().await;
    }

    // Where the rows are: all four in the namespace's own store, none in the
    // shard-root store the bundle copies.
    assert_eq!(
        count_namespace_memory_rows(dir.path(), namespace),
        4,
        "pre-restore: all 3 pre-snapshot + 1 post-snapshot rows are in ns/{}/metadata.redb",
        namespace.raw(),
    );
    assert_eq!(
        count_memory_rows_at(&shard_root(dir.path()).join("metadata.redb")),
        0,
        "the shard-root store holds the registry and no tenant row",
    );

    let uuid = read_shard_uuid(dir.path());
    let snap = snapshot_dir(dir.path(), snapshot_id);
    assert!(snap.is_dir(), "snapshot dir {} exists", snap.display());

    // The bundle's own manifest is the evidence: it names the namespace's
    // `ns.meta` and its space's `rows.redb`.
    let manifest = shard::snapshot_manifest::SnapshotManifest::read_from(
        &snap.join(shard::snapshot_manifest::MANIFEST_FILE),
    )
    .expect("bundle manifest");
    let names = |suffix: &str| {
        manifest
            .files
            .keys()
            .filter(|rel| rel.starts_with("ns/") && rel.ends_with(suffix))
            .count()
    };
    assert!(
        manifest.files.contains_key(&format!(
            "ns/{}/{}",
            namespace.raw(),
            brain_storage::NS_META_FILE
        )),
        "the tenant namespace's ns.meta is bundled"
    );
    assert!(
        names(brain_storage::ROWS_DB_FILE) >= 1,
        "the space's rows are bundled"
    );

    // --- Offline restore: place the bundle's files into the data dir ---
    let report = shard::restore::restore_snapshot(&snap, &shard_root(dir.path()), uuid)
        .expect("restore_snapshot");
    assert!(report.wal_segments_placed >= 1, "WAL tail placed");
    assert!(report.quarantined_spaces.is_empty(), "every space verified");

    // The rewind reached the rows: the three pre-snapshot memories are back,
    // and the one written after the snapshot is not.
    assert_eq!(
        count_namespace_memory_rows(dir.path(), namespace),
        3,
        "a restore puts each space back as the snapshot took it",
    );
}

/// Corrupting a single byte of a bundle file makes restore refuse the
/// bundle (BLAKE3 integrity) and leave the target data dir untouched.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restore_rejects_corrupt_bundle() {
    let dir = TempDir::new().expect("tmp");
    let space_id = *uuid::Uuid::now_v7().as_bytes();

    let snapshot_id;
    {
        let server = start_in(dir.path(), 1).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        handshake(
            &mut client,
            &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
        )
        .await;
        encode(
            &mut client,
            1,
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
    let target = snap.join("metadata.redb");
    let mut bytes = std::fs::read(&target).expect("read bundle metadata");
    bytes[0] ^= 0xFF;
    std::fs::write(&target, bytes).expect("write corrupt metadata");

    // Snapshot the live shard store before the attempted restore.
    let live_metadata = shard_root(dir.path()).join("metadata.redb");
    let before = std::fs::read(&live_metadata).expect("read live metadata");

    let err = shard::restore::restore_snapshot(&snap, &shard_root(dir.path()), uuid)
        .expect_err("corrupt bundle must be rejected");
    assert!(
        matches!(err, shard::restore::RestoreError::Integrity { .. }),
        "expected Integrity error, got {err:?}"
    );

    // The data dir was not touched — verification runs before placement.
    let after = std::fs::read(&live_metadata).expect("read live metadata after");
    assert_eq!(
        before, after,
        "the shard store must be untouched on a rejected restore"
    );
}
