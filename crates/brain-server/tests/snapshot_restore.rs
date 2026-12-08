//! Snapshot → restore round-trip through the production stack.
//!
//! **The disaster-recovery contract is not met, and the first test is the
//! measurement of what is met instead.** A snapshot bundle reflinks the
//! shard-root `arena.bin`, the shard-root `metadata.redb` and the WAL tail;
//! every tenant row lives in its space's generation records store under
//! `ns/<id>/`, which the bundle never names. So a bundle holds no tenant row, a
//! restore replaces no space store, and a restore to LSN X leaves every row written after X
//! in place. Architecture **I2** states the same gap; the first test pins it.
//!
//! What the two tests cover:
//!   - a snapshot taken at LSN X, after which the shard is mutated, does NOT
//!     rewind the rows — the bundle's manifest names nothing under `ns/`, the
//!     shard-root store it does carry holds no memory row, and the space's
//!     records store keeps all four memories across the restore;
//!   - corrupting one byte of a bundle file makes restore refuse it (BLAKE3
//!     integrity), leaving the data dir untouched.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use brain_planner::executor::context::NamespaceStores;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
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

/// Create the authenticated caller's space; every memory operation runs in it.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let req = SpaceCreateRequest {
        metadata: None,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        act_as: None,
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
    let db = brain_metadata::MetadataDb::open(root.join("metadata.redb")).expect("shard registry");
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
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake(
        &mut client,
        &server.mint("test", space, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    create_space(&mut client, 97).await;
    (server, client)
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

/// A tenant's memory rows live in its space's generation records store under
/// `ns/<id>/`. The shard-root `metadata.redb` holds the namespace registry, the
/// checkpoint log and the worker state, and no tenant row at all.
fn count_space_memory_rows(dir: &Path, space: [u8; 16]) -> u64 {
    let root = shard_root(dir);
    let namespace = {
        let shard = brain_metadata::MetadataDb::open(root.join("metadata.redb"))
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
    count_memory_rows_at(&paths.records())
}

/// Run the same WAL recovery the next shard spawn would run against the
/// restored data dir, then return the memory-row count in the SHARD-ROOT store.
/// This is the lightweight stand-in for a full second server: it replays the
/// bundled WAL to the snapshot LSN through the real
/// `brain_storage::recovery::recover`.
///
/// Replay routes each record to the store that owns its namespace, so a tenant
/// row lands in `ns/<id>/metadata.redb` and the shard-root count this returns
/// is a statement about what the shard store does NOT hold. That used to be
/// true only because replay was handed the shard store and wrote tenant rows
/// into it where no tenant read would find them; now it is a property of the
/// routing.
fn run_recovery(dir: &Path, uuid: [u8; 16], namespace: brain_core::NamespaceId) -> u64 {
    use brain_storage::arena::ArenaFile;

    let root = shard_root(dir);
    let mut arena = ArenaFile::open(root.join("arena.bin"), uuid, 1024).expect("open arena");
    let md = std::sync::Arc::new(
        brain_metadata::MetadataDb::open(root.join("metadata.redb")).expect("open metadata"),
    );
    let stores = NamespaceStores::try_new(std::sync::Arc::clone(&md), &root)
        .expect("reconcile shard catalog");
    let tenant = std::sync::Arc::new(
        brain_metadata::MetadataDb::open(
            stores
                .catalog()
                .lookup(namespace)
                .expect("namespace address")
                .metadata_db(),
        )
        .expect("open namespace store"),
    );
    let wal_dir = root.join("wal");
    let sinks = RestoreSinks {
        namespace,
        tenant,
        shard: std::sync::Arc::clone(&md),
    };
    let (report, _alloc) =
        brain_storage::recovery::recover(&mut arena, &wal_dir, uuid, &sinks).expect("recover");
    // The report is informational; the durable truth is the row count.
    let _ = report;
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use redb::ReadableTableMetadata;
    let rtxn = md.read_txn().expect("read_txn");
    let table = rtxn
        .open_table(MEMORIES_TABLE)
        .expect("open MEMORIES_TABLE");
    let n = table.len().expect("table len");
    drop(table);
    drop(rtxn);
    n
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A snapshot bundle holds no tenant row, so a restore cannot rewind one.
///
/// This pins the model the snapshot path actually implements, which is **not**
/// the disaster-recovery contract the module header describes. A memory row
/// lives in its space's generation records store under `ns/<id>/`; the bundle
/// reflinks the SHARD-ROOT `arena.bin`, the SHARD-ROOT `metadata.redb` and the
/// WAL tail, and names nothing under `ns/`. Restore places that same set back.
/// So:
///
/// - the shard-root store the bundle carries holds zero memory rows, and
/// - the space store that holds all four is neither captured nor replaced,
///   so it still holds all four after a restore — the post-snapshot write is
///   still there and the rewind did not happen.
///
/// Architecture **I2** states this gap ("the bundle a snapshot actually takes
/// holds NO TENANT ROW AT ALL ... a restore from a bundle cannot rebuild the
/// derived structures from rows, because it has no rows to rebuild from"), and
/// this test is the measurement behind it. It is deliberately written as the
/// thing that is true rather than the thing that is intended: when the bundle
/// learns to carry each space's store and recovery learns to route a
/// record to the store its `MemoryId` names, this test must be rewritten to
/// assert the rewind — it is not a specification of correct behaviour.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn snapshot_bundle_carries_no_tenant_rows_so_a_restore_cannot_rewind_them() {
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
        let (server, mut client) = start_active_space(dir.path(), space_id).await;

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

    // Where the rows are: all four in the space's records store, none in the
    // shard-root store the bundle copies.
    assert_eq!(
        count_space_memory_rows(dir.path(), space_id),
        4,
        "pre-restore: all 3 pre-snapshot + 1 post-snapshot rows are in the space's records store",
    );
    assert_eq!(
        count_memory_rows_at(&shard_root(dir.path()).join("metadata.redb")),
        0,
        "the shard-root store holds the registry and no tenant row",
    );

    let uuid = read_shard_uuid(dir.path());
    let snap = snapshot_dir(dir.path(), snapshot_id);
    assert!(snap.is_dir(), "snapshot dir {} exists", snap.display());

    // The bundle's own manifest is the evidence: it names the shard-root files
    // and nothing under `ns/`, so no tenant row is inside it.
    let manifest = shard::snapshot_manifest::SnapshotManifest::read_from(
        &snap.join(shard::snapshot_manifest::MANIFEST_FILE),
    )
    .expect("bundle manifest");
    let tenant_entries: Vec<&String> = manifest
        .files
        .keys()
        .filter(|rel| rel.starts_with("ns/"))
        .collect();
    assert!(
        tenant_entries.is_empty(),
        "the bundle names nothing under ns/, so it carries no tenant row; got {tenant_entries:?}",
    );
    assert!(
        !snap.join("ns").exists(),
        "no tenant store was copied into the bundle directory either",
    );

    // --- Offline restore: place the bundle's files into the data dir ---
    let report = shard::restore::restore_snapshot(&snap, &shard_root(dir.path()), uuid)
        .expect("restore_snapshot");
    assert!(report.wal_segments_placed >= 1, "WAL tail placed");

    // --- Recovery: replay the restored (bundled) WAL to the snapshot LSN ---
    //
    // Replay routes each record to the store that owns its namespace, so the
    // shard-root store holds no tenant row before or after a restore — not
    // because replay missed them, but because that is not where they belong.
    let recovered_rows = run_recovery(dir.path(), uuid, namespace);
    assert_eq!(
        recovered_rows, 0,
        "the shard-root store holds no memory row before or after a restore: a \
         replayed memory goes to its own namespace's store; got {recovered_rows}"
    );

    // The rewind did not reach the rows. The space store still carries the
    // post-snapshot write, which a real restore-to-snapshot-LSN would have
    // removed.
    assert_eq!(
        count_space_memory_rows(dir.path(), space_id),
        4,
        "a restore replaces no space store, so every tenant row — including \
         the one written AFTER the snapshot — survives it unchanged",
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
        let (server, mut client) = start_active_space(dir.path(), space_id).await;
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

    // Snapshot the live arena before the attempted restore.
    let live_arena = shard_root(dir.path()).join("arena.bin");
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

/// The two stores a restored shard's replay routes between.
///
/// A tenant record goes to that namespace's own store; a checkpoint or a
/// transaction bracket goes to the shard store. A record naming any other
/// namespace is refused, which is what a production boot does with a namespace
/// its shard does not own.
struct RestoreSinks {
    namespace: brain_core::NamespaceId,
    tenant: std::sync::Arc<brain_metadata::MetadataDb>,
    shard: std::sync::Arc<brain_metadata::MetadataDb>,
}

impl brain_storage::recovery::RecoverySinks for RestoreSinks {
    fn durable_lsn(&self) -> u64 {
        brain_storage::recovery::MetadataSink::durable_lsn(self.shard.as_ref())
    }

    fn namespace_sink(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<
        std::sync::Arc<dyn brain_storage::recovery::MetadataSink>,
        brain_storage::recovery::SinkRouteError,
    > {
        if namespace != self.namespace {
            return Err(brain_storage::recovery::SinkRouteError::UnknownNamespace(
                namespace.raw(),
            ));
        }
        Ok(std::sync::Arc::clone(&self.tenant)
            as std::sync::Arc<
                dyn brain_storage::recovery::MetadataSink,
            >)
    }

    fn shard_sink(&self) -> std::sync::Arc<dyn brain_storage::recovery::MetadataSink> {
        std::sync::Arc::clone(&self.shard)
            as std::sync::Arc<dyn brain_storage::recovery::MetadataSink>
    }

    fn phase_body_namespace(
        &self,
        _record: &brain_storage::wal::payload::PhaseBodyRecord,
    ) -> Result<brain_core::NamespaceId, brain_storage::recovery::SinkRouteError> {
        // The bundled WAL carries this one tenant's writes, so a phase body in
        // it was written under the same namespace. Stating that keeps the
        // fixture independent of a body format it makes no assertion about.
        Ok(self.namespace)
    }
}
