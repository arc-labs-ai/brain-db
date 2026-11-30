//! Integration tests for the shard scaffold.
//!
//! Linux-only — Glommio requires io_uring; brain-storage requires
//! mmap + pwritev2. Each test runs the Tokio side as `#[tokio::test]`
//! and spawns a Glommio shard via `spawn_shard`. The cross-runtime
//! boundary is exercised through `flume` channels.

#![cfg(target_os = "linux")]

use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, VECTOR_DIM};
use tempfile::TempDir;

// shard.rs uses `crate::shard_adapters::…`; pull both source files into
// the test binary so that `crate::` resolves the same as in main.rs.
// The `dispatch_op` surface is used only by `tests/dispatch.rs`;
// silence the dead-code lint from this binary's perspective.
use brain_server::shard;

use shard::{spawn_shard, ShardHandle, ShardSpawnConfig};

/// File-local stub: the substrate tests in this file don't exercise
/// embedding quality. The real dispatcher is built in production by
/// `linux_main::build_dispatcher`, over the configured endpoint.
struct TestStubDispatcher;
impl Dispatcher for TestStubDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}
fn stub() -> Arc<dyn Dispatcher> {
    Arc::new(TestStubDispatcher)
}

// ---------------------------------------------------------------------------
// Ping + lifecycle
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_pings_via_cloned_handles() {
    let dir = TempDir::new().unwrap();
    let (handle, joiner) = spawn_shard(
        2,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");

    let mut joins = Vec::with_capacity(50);
    for _ in 0..50 {
        let h: ShardHandle = handle.clone();
        joins.push(tokio::spawn(async move { h.ping().await }));
    }
    for j in joins {
        j.await.expect("task panic").expect("ping err");
    }
    drop(handle);
    joiner.join().expect("shard joins cleanly");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drop_last_handle_lets_joiner_complete() {
    let dir = TempDir::new().unwrap();
    let (handle, joiner) = spawn_shard(
        3,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    handle.ping().await.expect("ping pre-drop");

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("spawn_blocking join")
        .expect("shard joins cleanly");
}

// ---------------------------------------------------------------------------
// Arena hookup
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn arena_first_spawn_creates_files() {
    let dir = TempDir::new().unwrap();
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");

    let shard_dir = dir.path().join("0");
    assert!(shard_dir.is_dir(), "shard dir created at {shard_dir:?}");
    assert!(
        !shard_dir.join("arena.bin").exists(),
        "no shard-wide arena: each space's vectors.arena lives in its space (§2)"
    );
    assert!(shard_dir.join("shard.uuid").is_file(), "shard.uuid present");
    let uuid_bytes = std::fs::read(shard_dir.join("shard.uuid")).unwrap();
    assert_eq!(uuid_bytes.len(), 16);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rebuild_index_dispatches_each_target() {
    use shard::rebuild::RebuildTarget;
    let dir = TempDir::new().unwrap();
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");

    // A fresh shard has no space; every target rebuilds cleanly from
    // authoritative (empty) redb, returning 0 entries.
    for target in [
        RebuildTarget::TantivyMemory,
        RebuildTarget::TantivyStatement,
    ] {
        let report = handle
            .rebuild_index(target)
            .await
            .unwrap_or_else(|e| panic!("rebuild {target:?} failed: {e:?}"));
        assert_eq!(report.entries, 0, "empty shard, target {target:?}");
    }

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");
}

/// §2/§3: each space has its own `vectors.arena`, and a slot is an offset
/// into its space's own arena. Two spaces' memories at the SAME slot number
/// replay into two files, independently.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn each_space_replays_into_its_own_arena() {
    let dir = TempDir::new().unwrap();
    let ns = register_tenant(dir.path());
    let in_space =
        |ord: u16, byte: u8| encode_record_at(ns, MemoryId::pack_in(ns.raw(), ord, 5, 1), byte);
    for round in 0..2 {
        let (handle, joiner) = spawn_shard(
            0,
            ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
        )
        .expect("spawn");
        if round == 0 {
            handle.append_wal_record(in_space(7, 1)).await.unwrap();
            handle.append_wal_record(in_space(8, 2)).await.unwrap();
        }
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking join")
            .expect("join");
    }
    let shard_dir = dir.path().join("0");
    let uuid = read_shard_uuid(&shard_dir);
    for ord in [7u16, 8] {
        let path = shard_dir.join(format!("ns/{}/{ord}/vectors.arena", ns.raw()));
        let arena = brain_storage::arena::ArenaFile::open(&path, uuid, 16)
            .unwrap_or_else(|e| panic!("space {ord} has its own arena: {e}"));
        assert!(
            arena.slot(5).is_occupied(),
            "slot 5 of space {ord} is occupied in that space's arena"
        );
    }
    assert!(!shard_dir.join("arena.bin").exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn arena_uuid_persists_across_restarts() {
    let dir = TempDir::new().unwrap();
    let uuid_path = dir.path().join("0").join("shard.uuid");

    let uuid_before = {
        let (handle, joiner) = spawn_shard(
            0,
            ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
        )
        .expect("spawn 1st");
        let u = std::fs::read(&uuid_path).unwrap();
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking 1")
            .expect("join 1");
        u
    };
    // Re-spawn on the same dir.
    {
        let (handle, joiner) = spawn_shard(
            0,
            ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
        )
        .expect("spawn 2nd");
        let uuid_after = std::fs::read(&uuid_path).unwrap();
        assert_eq!(uuid_before, uuid_after, "UUID must persist across restarts");
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking 2")
            .expect("join 2");
    }
}

/// Smoke: `take_snapshot()` completes and creates the bundle directory with
/// its arena/metadata/manifest siblings.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn take_snapshot_creates_the_bundle_directory() {
    let dir = TempDir::new().unwrap();
    let ns = register_tenant(dir.path());
    {
        let (handle, joiner) = spawn_shard(
            0,
            ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
        )
        .expect("spawn 1");
        handle
            .append_wal_record(encode_record(ns, 0, 1))
            .await
            .unwrap();
        let _snap_id = handle.take_snapshot().await.expect("take_snapshot");
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking 1")
            .expect("join 1");
    }

    // Snapshot directory was created for arena/metadata/manifest.
    let snapshots_root = dir.path().join("0").join("snapshots");
    assert!(
        snapshots_root.exists(),
        "snapshot worker should have created {}",
        snapshots_root.display()
    );
    let snap_subdirs: Vec<_> = std::fs::read_dir(&snapshots_root)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .collect();
    assert!(
        !snap_subdirs.is_empty(),
        "expected at least one snapshot subdirectory under {}",
        snapshots_root.display()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shard_uuid_mismatch_errors_on_reopen() {
    let dir = TempDir::new().unwrap();

    // First spawn writes the UUID.
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn initial");
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking")
        .expect("join");

    // Corrupt shard.uuid with a different value while the WAL segment the
    // first spawn wrote still carries the original.
    let uuid_path = dir.path().join("0").join("shard.uuid");
    std::fs::write(&uuid_path, [0u8; 16]).unwrap();

    match spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    ) {
        Ok(_) => panic!("expected mismatch error"),
        Err(e) => {
            // The WAL's segment header names the shard it belongs to, so
            // recovery refuses a log written under another UUID.
            let msg = format!("{e:?}").to_lowercase();
            assert!(
                msg.contains("uuid") || msg.contains("header"),
                "expected uuid-mismatch-shaped error, got: {e:?}"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn data_dir_under_nested_path() {
    let dir = TempDir::new().unwrap();
    let nested = dir.path().join("a").join("b").join("c");
    let (handle, joiner) = spawn_shard(
        7,
        ShardSpawnConfig::new(&nested, stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    handle.ping().await.expect("ping");
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");
    assert!(nested.join("7").join("shard.uuid").is_file());
}

// ---------------------------------------------------------------------------
// Real WAL hookup
// ---------------------------------------------------------------------------

use brain_core::{MemoryId, MemoryKind, RequestId, SessionId, SpaceId};
use brain_storage::wal::payload::{EncodePayload, WalPayload};
use brain_storage::wal::reader::WalReader;
use brain_storage::wal::record::{Lsn, WalRecord};

/// Register a tenant on shard 0 under `data_dir`, before the shard first
/// opens, and return its id.
///
/// A real write is only ever made for a namespace the shard already knows, and
/// replay holds a WAL record to that: it refuses one whose namespace is not in
/// the shard's registry rather than land it where no tenant read could see it.
/// The registry lives in the shard-level store, so it is written there directly
/// while no shard holds the file open.
fn register_tenant(data_dir: &std::path::Path) -> brain_core::NamespaceId {
    let shard_dir = data_dir.join("0");
    std::fs::create_dir_all(&shard_dir).expect("shard dir");
    // Opened at the shard store's own level, as the shard will reopen it:
    // the shard store holds the registry and no schema.
    let store = brain_metadata::MetadataDb::open_at(
        shard_dir.join("metadata.redb"),
        brain_metadata::StoreLevel::Shard,
    )
    .expect("shard store");
    let wtxn = store.write_txn().expect("write txn");
    let namespace =
        brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", 1).expect("intern");
    wtxn.commit().expect("commit");
    namespace
}

/// One ENCODE record, sealed the way the encode path seals.
///
/// **The fixture seals, because the write path seals before it appends.** The
/// shard this record is handed replays it on the next boot, and replay COPIES
/// the ciphertext into the row store rather than re-sealing it — so a record
/// whose payloads were not sealed here is a record no write path could have
/// produced and no replay could land. The record names no subject, so both
/// payloads are under the space-level payload key the fixture key sources
/// hold for every namespace.
///
/// `namespace` must be registered on the shard (see [`register_tenant`]):
/// replay refuses a record for a namespace the shard does not know, and it is
/// named in both places a record states one — the memory id and the payload —
/// because replay refuses a record whose two statements disagree. `byte` only
/// varies the record's other fields.
fn encode_record(namespace: brain_core::NamespaceId, slot: u64, byte: u8) -> WalRecord {
    encode_record_at(namespace, MemoryId::pack(namespace.raw(), slot, 1), byte)
}

fn encode_record_at(
    namespace: brain_core::NamespaceId,
    memory_id: MemoryId,
    byte: u8,
) -> WalRecord {
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
        Some(&keys as &dyn brain_metadata::SubjectDataKeys),
        brain_metadata::RowScope::new(namespace, SpaceId::from([byte; 16])),
        memory_id,
        None,
        &format!("memory {byte}"),
        &vec![0.0f32; brain_core::VECTOR_DIM],
    )
    .expect("the fixture key source holds the space-level payload key");
    let p = EncodePayload {
        memory_id,
        request_id: RequestId::from([byte; 16]),
        space_id: SpaceId::from([byte; 16]),
        namespace_id: namespace,
        session_id: SessionId(0),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [byte; 16],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: vec![],
        request_hash: [byte; 32],
        response_payload: vec![],
        occurred_at_unix_nanos: None,
        deduplicate: false,
        // No dedup opt-in, so no preimage: the BLAKE3 of the text rides the
        // record only for a write that asked to deduplicate, because replay
        // can no longer compute one from a sealed text.
        content_hash: None,
        subject: None,
        tier: brain_metadata::statement::resolve::tier_to_byte(brain_core::TrustTier::Asserted),
    };
    WalRecord::from_typed(
        Lsn(0),
        0,
        1_700_000_000_000_000_000,
        u64::from(byte),
        &WalPayload::Encode(p),
    )
}

/// Read the shard's UUID file. Used by tests that need to construct a
/// `WalReader` matching the shard's identity.
fn read_shard_uuid(shard_dir: &std::path::Path) -> [u8; 16] {
    let bytes = std::fs::read(shard_dir.join("shard.uuid")).expect("read shard.uuid");
    let mut out = [0u8; 16];
    out.copy_from_slice(&bytes);
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wal_first_spawn_creates_segment_zero() {
    let dir = TempDir::new().unwrap();
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");

    let wal_dir = dir.path().join("0").join("wal");
    assert!(wal_dir.is_dir(), "wal dir present");
    assert!(
        wal_dir.join("0000000000.wal").is_file(),
        "segment 0 file present"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wal_persists_across_restart() {
    let dir = TempDir::new().unwrap();
    let data_path = dir.path().to_owned();
    let ns = register_tenant(&data_path);

    // Run 1: write 2 records, clean shutdown.
    {
        let (handle, joiner) = spawn_shard(
            0,
            ShardSpawnConfig::new(&data_path, stub()).with_fixture_key_sources(),
        )
        .expect("spawn 1");
        handle
            .append_wal_record(encode_record(ns, 0, 1))
            .await
            .unwrap();
        handle
            .append_wal_record(encode_record(ns, 1, 2))
            .await
            .unwrap();
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking 1")
            .expect("join 1");
    }
    // Run 2: re-spawn; recovery seeds next_lsn at 3; next append returns 3.
    {
        let (handle, joiner) = spawn_shard(
            0,
            ShardSpawnConfig::new(&data_path, stub()).with_fixture_key_sources(),
        )
        .expect("spawn 2");
        let lsn = handle
            .append_wal_record(encode_record(ns, 2, 3))
            .await
            .unwrap();
        assert_eq!(lsn, 3, "LSN continues across restart");
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking 2")
            .expect("join 2");
    }
    // The three ENCODE records persist at LSNs 1, 2, 3. The shutdown
    // snapshot (enabled now that PQ persistence is wired) may append
    // CHECKPOINT_BEGIN/END records after them when the recovered HNSW
    // is non-empty — those are expected and not part of this test's
    // contract, so assert the encode records specifically rather than
    // the full WAL contents.
    use brain_storage::wal::kinds::WalRecordKind;
    let shard_dir = data_path.join("0");
    let uuid = read_shard_uuid(&shard_dir);
    let reader = WalReader::open(shard_dir.join("wal"), uuid).unwrap();
    let records: Vec<_> = reader.map(|r| r.unwrap()).collect();
    let encode_lsns: Vec<u64> = records
        .iter()
        .filter(|r| r.kind == WalRecordKind::Encode)
        .map(|r| r.lsn.raw())
        .collect();
    assert_eq!(
        encode_lsns,
        vec![1, 2, 3],
        "the three encodes must persist at sequential LSNs across restart"
    );
    // Any trailing records must be checkpoint bookkeeping, and the LSN
    // sequence must stay gap-free overall (the reader already enforces
    // this — a gap would have surfaced as a WalReadError above).
    for r in &records {
        assert!(
            matches!(
                r.kind,
                WalRecordKind::Encode
                    | WalRecordKind::CheckpointBegin
                    | WalRecordKind::CheckpointEnd
            ),
            "unexpected WAL record kind {:?}",
            r.kind
        );
    }
}

// ---------------------------------------------------------------------------
// Per-shard OpsContext + workers wired in
// ---------------------------------------------------------------------------

/// Spawn → full OpsContext stack constructed (metadata + writer +
/// ops + scheduler with its workers) → ping → append → drop →
/// joiner.join. Asserts no panic; smoke-checks the wire-up end-to-end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shard_constructs_full_ops_stack() {
    let dir = TempDir::new().unwrap();
    let ns = register_tenant(dir.path());
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    handle.ping().await.expect("ping");
    handle
        .append_wal_record(encode_record(ns, 0, 1))
        .await
        .expect("append");
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");

    // metadata.redb is present + has been touched by recovery (writes
    // happen on next_lsn bookkeeping).
    assert!(dir.path().join("0").join("metadata.redb").is_file());
}

/// Spawn → drop immediately → joiner.join. Exercises the scheduler's
/// shutdown drain (the workers terminate cleanly within the 5s budget).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shard_shutdown_drains_workers_cleanly() {
    let dir = TempDir::new().unwrap();
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    handle
        .ping()
        .await
        .expect("ping (verifies workers started)");
    drop(handle);
    let start = std::time::Instant::now();
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");
    let elapsed = start.elapsed();
    // Workers default to long intervals; shutdown should return promptly
    // once the flag is set + each task's next sleep yields.
    assert!(
        elapsed < Duration::from_secs(10),
        "shutdown took {elapsed:?}, expected < 10s"
    );
}

/// §8c's Inactive ↔ Offloaded edge, through the shard: offload archives an
/// Inactive space's rows into `archive/`, a second offload is refused, and
/// restore brings the rows back as Inactive. An Active space is refused —
/// eviction, not offload, is what leaves Active.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_space_is_offloaded_to_its_archive_and_restored() {
    use brain_metadata::tables::space::{space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE};
    let dir = TempDir::new().unwrap();
    let namespace = register_tenant(dir.path());
    let shard_dir = dir.path().join("0");
    let (inactive, active) = ([7u8; 16], [8u8; 16]);
    {
        let shared = Arc::new(
            brain_metadata::MetadataDb::open_at(
                shard_dir.join("metadata.redb"),
                brain_metadata::StoreLevel::Shard,
            )
            .unwrap(),
        );
        let stores =
            brain_planner::executor::context::NamespaceStores::new(shared, shard_dir.clone())
                .with_key_sources(Arc::new(
                    brain_planner::executor::context::FixtureKeySources,
                ));
        for (space, activity) in [
            (inactive, SpaceActivity::Inactive),
            (active, SpaceActivity::Active),
            (brain_core::SpaceId::KB.into(), SpaceActivity::Active),
        ] {
            drop(stores.space(namespace, space).expect("space store"));
            let ns = stores.namespace(namespace).unwrap();
            let wtxn = ns.write_txn().unwrap();
            let mut row = SpaceMetadata::new(1, String::new(), None);
            row.activity = activity;
            wtxn.open_table(SPACES_TABLE)
                .unwrap()
                .insert(&space_key(namespace.raw(), space), &row)
                .unwrap();
            wtxn.commit().unwrap();
        }
    }
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    let space_dir = shard_dir.join(format!("ns/{}/1", namespace.raw()));
    let partition = shard_dir.join(format!("archive/ns={}/space=1", namespace.raw()));
    let before = brain_metadata::tables::raw_rows::dump(
        &redb::Database::open(space_dir.join("rows.redb")).unwrap(),
    )
    .unwrap();

    assert!(
        handle
            .space_residency(namespace, active, true)
            .await
            .is_err(),
        "an Active space is evicted, not offloaded"
    );
    let refused = handle
        .space_residency(namespace, brain_core::SpaceId::KB.into(), true)
        .await
        .expect_err("the knowledge base is never offloaded");
    assert!(refused.to_string().contains("knowledge base"), "{refused}");
    assert_eq!(
        handle
            .space_residency(namespace, inactive, true)
            .await
            .expect("offload"),
        SpaceActivity::Offloaded
    );
    assert!(partition.join("part-00000.parquet").exists());
    assert!(
        partition.join("_SUCCESS").exists(),
        "a complete archive is marked"
    );
    assert!(!space_dir.join("rows.redb").exists());
    assert!(space_dir
        .join(brain_storage::layout::OFFLOADED_MARKER)
        .exists());

    // Queryable in place, without restoring the space.
    let rows = handle
        .read_archive(
            namespace,
            inactive,
            None,
            None,
            usize::MAX,
            "admin:t".into(),
        )
        .await
        .expect("read in place");
    assert_eq!(rows.as_array().map(Vec::len), Some(before.len()));
    assert!(
        handle
            .read_archive(namespace, active, None, None, 1, "admin:t".into())
            .await
            .is_err(),
        "only an Offloaded space is read from the archive"
    );
    // §12: both reads — the served one and the refused one — are in the
    // namespace's read log, chained, with who read and how many rows.
    let log =
        brain_server::read_log::read_verified(&shard_dir.join(format!("ns/{}", namespace.raw())))
            .expect("an intact read log");
    assert_eq!(log.len(), 2);
    assert_eq!(log[0].principal, "admin:t");
    assert_eq!(log[0].rows_returned, before.len() as u64);
    assert_eq!(log[0].outcome, "served");
    assert!(log[1].outcome.starts_with("refused"));
    assert!(
        handle
            .space_residency(namespace, inactive, true)
            .await
            .is_err(),
        "an Offloaded space is not offloaded twice"
    );

    // The archive is authoritative, so the snapshot carries it (I2); and the
    // knowledge base is bundled at its own `kb/` directory, where restore
    // places it back.
    let snap_id = handle.take_snapshot().await.expect("snapshot");
    let bundle = shard_dir.join("snapshots").join(format!("{snap_id:020}"));
    assert!(
        bundle
            .join(format!("archive/ns={}/space=1/_SUCCESS", namespace.raw()))
            .exists(),
        "an Offloaded space's archive is in the snapshot"
    );
    assert!(
        bundle
            .join(format!("ns/{}/kb/rows.redb", namespace.raw()))
            .exists(),
        "the knowledge base is bundled under kb/"
    );
    assert_eq!(
        handle
            .space_residency(namespace, inactive, false)
            .await
            .expect("restore"),
        SpaceActivity::Inactive
    );
    assert!(space_dir.join("rows.redb").exists());
    assert!(
        !partition.exists(),
        "the archive goes once the rows are back"
    );

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");

    // Every table, byte for byte.
    let after = brain_metadata::tables::raw_rows::dump(
        &redb::Database::open(space_dir.join("rows.redb")).unwrap(),
    )
    .unwrap();
    assert_eq!(after, before);
}

/// An offload that stopped after its archive was written but before the rows
/// were deleted: the space is recorded Offloaded and both copies exist.
/// Restore keeps the rows in place, which are authoritative, and drops the
/// archive.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restore_finishes_an_offload_that_stopped_before_deleting_the_rows() {
    use brain_metadata::tables::space::SpaceActivity;
    let dir = TempDir::new().unwrap();
    let namespace = register_tenant(dir.path());
    let shard_dir = dir.path().join("0");
    let space = [9u8; 16];
    seed_space_states(&shard_dir, namespace, &[(space, SpaceActivity::Offloaded)]);
    let space_dir = shard_dir.join(format!("ns/{}/1", namespace.raw()));
    let archive = brain_server::archive::shard_archive(&shard_dir);
    brain_server::archive::export_space(
        archive.as_ref(),
        namespace.raw(),
        1,
        &space_dir.join("rows.redb"),
    )
    .expect("export");
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");

    assert_eq!(
        handle
            .space_residency(namespace, space, false)
            .await
            .expect("restore"),
        SpaceActivity::Inactive
    );
    assert!(space_dir.join("rows.redb").exists());
    assert!(!shard_dir
        .join(format!("archive/ns={}/space=1", namespace.raw()))
        .exists());

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");
}

/// Seed `(space, activity)` registry rows in `namespace`'s `ns.meta` and open
/// each space's store once, with the shard stopped.
fn seed_space_states(
    shard_dir: &std::path::Path,
    namespace: brain_core::NamespaceId,
    spaces: &[([u8; 16], brain_metadata::tables::space::SpaceActivity)],
) {
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    let stores = offline_stores(shard_dir);
    for (space, activity) in spaces {
        drop(stores.space(namespace, *space).expect("space store"));
        let ns = stores.namespace(namespace).unwrap();
        let wtxn = ns.write_txn().unwrap();
        let mut row = SpaceMetadata::new(1, String::new(), None);
        row.activity = *activity;
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(&space_key(namespace.raw(), *space), &row)
            .unwrap();
        wtxn.commit().unwrap();
    }
}

/// The shard's stores, opened with the shard stopped.
fn offline_stores(
    shard_dir: &std::path::Path,
) -> brain_planner::executor::context::NamespaceStores {
    let shared = Arc::new(
        brain_metadata::MetadataDb::open_at(
            shard_dir.join("metadata.redb"),
            brain_metadata::StoreLevel::Shard,
        )
        .unwrap(),
    );
    brain_planner::executor::context::NamespaceStores::new(shared, shard_dir.to_path_buf())
        .with_key_sources(Arc::new(
            brain_planner::executor::context::FixtureKeySources,
        ))
}

/// `(memories in space, pending replay LSN)`, read with the shard stopped.
fn space_state(
    shard_dir: &std::path::Path,
    namespace: brain_core::NamespaceId,
    space: [u8; 16],
) -> (u64, Option<u64>) {
    use redb::ReadableTableMetadata;
    let stores = offline_stores(shard_dir);
    let store = stores.space(namespace, space).unwrap();
    let rows = store
        .read_txn()
        .unwrap()
        .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
        .unwrap()
        .len()
        .unwrap();
    let ns = stores.namespace(namespace).unwrap();
    let pending = brain_metadata::tables::residency::replay_pending_get(
        &ns.read_txn().unwrap(),
        namespace.raw(),
        space,
    )
    .unwrap();
    (rows, pending)
}

async fn run_shard(data_dir: &std::path::Path, lazy: bool, body: impl AsyncFnOnce(&ShardHandle)) {
    let mut cfg = ShardSpawnConfig::new(data_dir, stub()).with_fixture_key_sources();
    cfg.lazy_replay = lazy;
    let (handle, joiner) = spawn_shard(0, cfg).expect("spawn");
    body(&handle).await;
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");
}

fn list_request() -> brain_protocol::envelope::request::RequestBody {
    use brain_protocol::ops::memory::{
        MemoryListDirWire, MemoryListRequest, MemoryListSortWire, MemoryListTimeAxisWire,
    };
    brain_protocol::envelope::request::RequestBody::MemoryList(MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: 100,
        cursor: Vec::new(),
        kinds: Vec::new(),
        include_tombstoned: false,
        time_axis: MemoryListTimeAxisWire::Created,
        from_unix_nanos: 0,
        to_unix_nanos: 0,
        salience_min: 0.0,
        salience_max: 1.0,
        text_contains: String::new(),
        act_as: None,
    })
}

/// §4b lazy replay, across crashes: a lazy boot replays the Active space and
/// defers the Inactive one, recording where it must start; a restart before
/// activation keeps the deferral and the WAL behind it; a read activates the
/// space, which replays its deferred records and clears the deferral; and a
/// restart after that replays nothing twice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lazy_boot_defers_an_inactive_space_until_it_is_activated() {
    use brain_metadata::tables::space::SpaceActivity;
    let dir = TempDir::new().unwrap();
    let ns = register_tenant(dir.path());
    let shard_dir = dir.path().join("0");
    let (inactive, active) = ([7u8; 16], [8u8; 16]);
    seed_space_states(
        &shard_dir,
        ns,
        &[
            (inactive, SpaceActivity::Inactive),
            (active, SpaceActivity::Active),
        ],
    );

    // The records reach the WAL only; the next boot is what replays them.
    run_shard(dir.path(), false, async |h| {
        assert_eq!(
            h.append_wal_record(encode_record(ns, 0, 7)).await.unwrap(),
            1
        );
        assert_eq!(
            h.append_wal_record(encode_record(ns, 1, 8)).await.unwrap(),
            2
        );
    })
    .await;

    // (a)/(d) A lazy boot: the Active space replays, the Inactive one waits.
    run_shard(dir.path(), true, async |_| {}).await;
    assert_eq!(space_state(&shard_dir, ns, active), (1, None));
    assert_eq!(space_state(&shard_dir, ns, inactive), (0, Some(1)));

    // (b) A restart before activation keeps the deferral and its WAL record.
    run_shard(dir.path(), true, async |_| {}).await;
    assert_eq!(space_state(&shard_dir, ns, inactive), (0, Some(1)));
    let uuid = read_shard_uuid(&shard_dir);
    assert!(
        WalReader::open(shard_dir.join("wal"), uuid)
            .unwrap()
            .any(|r| r.unwrap().lsn.raw() == 1),
        "the deferred record's segment is retained"
    );

    // A read activates the space, which replays what was deferred.
    run_shard(dir.path(), true, async |h| {
        let caller = brain_ops::RequestCaller::from_scope(
            SpaceId::from(inactive),
            [0u8; 16],
            [0u8; 16],
            "acme".into(),
            brain_metadata::api_keys::bits::FULL,
        );
        let first = h
            .dispatch_op(list_request(), caller.clone(), tracing::Span::none())
            .await;
        assert!(
            matches!(
                first,
                Err(shard::DispatchError::Op(
                    brain_ops::OpError::SpaceActivating { .. }
                ))
            ),
            "the first read activates: {first:?}"
        );
        h.dispatch_op(list_request(), caller, tracing::Span::none())
            .await
            .expect("the activated space serves");
    })
    .await;
    assert_eq!(space_state(&shard_dir, ns, inactive), (1, None));

    // (c) A restart after activation: nothing pending, nothing replayed twice.
    run_shard(dir.path(), true, async |_| {}).await;
    assert_eq!(space_state(&shard_dir, ns, inactive), (1, None));
    assert_eq!(space_state(&shard_dir, ns, active), (1, None));
}

/// With the flag off, every space replays at boot whatever its state, and a
/// deferral recorded by an earlier lazy boot is honoured rather than stranded.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_eager_boot_replays_an_inactive_space_and_a_stranded_deferral() {
    use brain_metadata::tables::space::SpaceActivity;
    let dir = TempDir::new().unwrap();
    let ns = register_tenant(dir.path());
    let shard_dir = dir.path().join("0");
    let inactive = [7u8; 16];
    seed_space_states(&shard_dir, ns, &[(inactive, SpaceActivity::Inactive)]);
    run_shard(dir.path(), false, async |h| {
        h.append_wal_record(encode_record(ns, 0, 7)).await.unwrap();
    })
    .await;
    run_shard(dir.path(), true, async |_| {}).await;
    assert_eq!(space_state(&shard_dir, ns, inactive), (0, Some(1)));
    run_shard(dir.path(), false, async |_| {}).await;
    assert_eq!(space_state(&shard_dir, ns, inactive), (1, None));
}

/// Replayed is not resident (§4b, §8c): a namespace-wide recall over a space
/// a lazy boot deferred applies the deferred records to its rows before it
/// reads them, and leaves the space Inactive and uncharged — a broad read
/// never makes every space it touches resident.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_namespace_wide_read_catches_a_deferred_space_up_without_activating_it() {
    use brain_metadata::tables::space::SpaceActivity;
    use brain_protocol::ops::memory::{RecallRequest, RecallScopeWire};
    let dir = TempDir::new().unwrap();
    let ns = register_tenant(dir.path());
    let shard_dir = dir.path().join("0");
    let (inactive, active) = ([7u8; 16], [8u8; 16]);
    seed_space_states(
        &shard_dir,
        ns,
        &[
            (inactive, SpaceActivity::Inactive),
            (active, SpaceActivity::Active),
        ],
    );
    run_shard(dir.path(), false, async |h| {
        h.append_wal_record(encode_record(ns, 0, 7)).await.unwrap();
    })
    .await;

    run_shard(dir.path(), true, async |h| {
        let caller = brain_ops::RequestCaller::from_scope(
            SpaceId::from(active),
            [0u8; 16],
            [0u8; 16],
            "acme".into(),
            brain_metadata::api_keys::bits::FULL,
        );
        let req = RecallRequest {
            scope: RecallScopeWire::Namespace,
            trace: false,
            cue_text: "anything".into(),
            subject_name: String::new(),
            max_results: 20,
            confidence_threshold: 0.0,
            session_filter: None,
            age_bound_unix_nanos: None,
            as_of_record_time_unix_nanos: None,
            kind_filter: None,
            salience_floor: 0.0,
            include_edges: false,
            include_graph: false,
            include_text: true,
            request_id: Some(*uuid::Uuid::now_v7().as_bytes()),
            txn_id: None,
            act_as: None,
            want: None,
            resolved_cell: None,
            claims_cursor: Vec::new(),
            include_kb: false,
            kb_weight: None,
        };
        h.recall_gather(req, caller, tracing::Span::none())
            .await
            .expect("namespace-wide gather");
    })
    .await;

    assert_eq!(
        space_state(&shard_dir, ns, inactive),
        (1, None),
        "the deferred record is applied and the marker cleared"
    );
    let stores = offline_stores(&shard_dir);
    let meta = stores.namespace(ns).unwrap();
    let rtxn = meta.read_txn().unwrap();
    assert_eq!(
        brain_metadata::space_get(&rtxn, ns.raw(), inactive)
            .unwrap()
            .unwrap()
            .activity,
        SpaceActivity::Inactive,
        "a broad read does not activate the space"
    );
    let charged = brain_metadata::tables::residency::residency_get(&rtxn, ns.raw(), inactive)
        .unwrap()
        .map_or(0, |row| row.charged_bytes);
    assert_eq!(charged, 0, "and charges nothing to the budget");
}

/// Erasure phase 2's per-space step through the shard: the space's
/// graph.hnsw is deleted (it may name an erased memory's id), and a space
/// without one is no error.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn phase_2_drops_a_spaces_persisted_graph() {
    let dir = TempDir::new().unwrap();
    let namespace = register_tenant(dir.path());
    let shard_dir = dir.path().join("0");
    let space = [9u8; 16];
    {
        let shared = Arc::new(
            brain_metadata::MetadataDb::open_at(
                shard_dir.join("metadata.redb"),
                brain_metadata::StoreLevel::Shard,
            )
            .unwrap(),
        );
        let stores =
            brain_planner::executor::context::NamespaceStores::new(shared, shard_dir.clone())
                .with_key_sources(Arc::new(
                    brain_planner::executor::context::FixtureKeySources,
                ));
        drop(stores.space(namespace, space).expect("space store"));
        let graph = stores.space_paths(namespace, space).unwrap().graph_hnsw();
        std::fs::write(&graph, b"structure").unwrap();
    }
    let (handle, joiner) = spawn_shard(
        0,
        ShardSpawnConfig::new(dir.path(), stub()).with_fixture_key_sources(),
    )
    .expect("spawn");
    let graph = shard_dir.join(format!("ns/{}/1/graph.hnsw", namespace.raw()));
    assert!(graph.exists());
    handle
        .drop_space_derived(namespace, space)
        .await
        .expect("phase 2 step");
    assert!(!graph.exists(), "phase 2 leaves no graph.hnsw behind");
    handle
        .drop_space_derived(namespace, space)
        .await
        .expect("a space with no graph.hnsw is no error");

    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .expect("blocking join")
        .expect("join");
}
