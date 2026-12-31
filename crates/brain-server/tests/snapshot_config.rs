#![cfg(target_os = "linux")]

mod support_derived;
mod support_harness;

use std::path::Path;
use std::sync::{Arc, Mutex, Once};

use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier};
use brain_index::{HnswIndex, IndexParams, SharedHnsw};
use brain_metadata::memory_frames::append_memory_frame;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_planner::executor::context::NamespaceStores;
use brain_server::config;
use brain_server::shard::keys;
use brain_storage::layout::{ShardPaths, SNAPSHOTS_DIR};
use serde_json::Value;
use support_derived::{Client, Space};
use support_harness::{start_with_real_keystore_from_config, KeywordDispatcher, Server};
use tracing_subscriber::fmt::MakeWriter;

const SPACE: Space = Space::new("test", "snapshot_config");
const SUBJECT: &str = "archivist";
const TEXT: &str = "The cobalt archive opens at dawn.";
const REBUILD_WARNING: &str = "memory HNSW snapshot parameters changed; rebuilding";

static BOOTS: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
static LOG: Mutex<Vec<u8>> = Mutex::new(Vec::new());

fn install_logging() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        tracing::subscriber::set_global_default(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::DEBUG)
                .with_writer(|| LOG.make_writer())
                .json()
                .finish(),
        )
        .expect("test binary owns the tracing subscriber");
    });
}

fn boot_events() -> Vec<Value> {
    LOG.lock()
        .unwrap()
        .split(|byte| *byte == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice(line).expect("JSON tracing event"))
        .collect()
}

async fn start(data: &Path, dispatcher: Arc<KeywordDispatcher>, params: IndexParams) -> Server {
    start_with_real_keystore_from_config(data, dispatcher, |config| {
        config.hnsw.m = params.m;
        config.hnsw.ef_construction = params.ef_construction;
        config.hnsw.ef_search = params.ef_search;
        config.hnsw.ef_factor = params.ef_factor;
    })
    .await
}

async fn checkpoint(server: &Server, data: &Path) -> HnswIndex {
    let shard = &server.handles[0];
    let id = shard.take_snapshot().await.expect("publish checkpoint");
    let dir = data.join("0").join(SNAPSHOTS_DIR).join(format!("{id:020}"));
    let (index, _) = SharedHnsw::load_snapshot(&dir, "hnsw", shard.shard_uuid())
        .expect("checkpoint contains the memory HNSW graph");
    index
}

fn seed_rebuild_input(data: &Path, vector: &[f32; brain_core::VECTOR_DIM]) -> MemoryId {
    let root = data.join("0");
    let shard_db = Arc::new(MetadataDb::open(ShardPaths::at(&root).metadata_db()).unwrap());
    let namespace = brain_metadata::namespace::namespace_lookup_by_name(
        &shard_db.read_txn().unwrap(),
        SPACE.namespace,
    )
    .unwrap()
    .expect("SPACE_CREATE registered the namespace");
    let key_config = config::KeystoreConfig {
        dir: Some(data.join("keystore")),
        replica_dir: Some(data.join("destruction-log")),
        signing_seed: None,
    };
    let key_sources = Arc::new(keys::open(&key_config, data, None).unwrap());
    let stores = NamespaceStores::new(shard_db, root).with_key_sources(key_sources);
    let metadata = stores.get(namespace).unwrap();

    let id = MemoryId::pack(namespace.raw(), 1, 1);
    let row = MemoryMetadata::new_active(
        id,
        namespace,
        SPACE.id().into(),
        SessionId(1),
        id.slot(),
        1,
        None,
        TrustTier::Asserted,
        MemoryKind::Episodic,
        [1; 16],
        0.5,
        TEXT.len() as u32,
        1_700_000_000_000_000_000,
    );
    let write = metadata.write_txn().unwrap();
    // The namespace store's space is provisioned there, which mints the space
    // key its unattributed payloads are sealed under.
    brain_metadata::registry::space_create(
        &write,
        metadata.space_keys(),
        namespace.raw(),
        SPACE.id(),
        SPACE.name.to_owned(),
        1_700_000_000_000_000_000,
        None,
    )
    .expect("provision the space in the namespace store");
    write
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(id.to_be_bytes(), row)
        .unwrap();
    append_memory_frame(&metadata, &write, id, vector).expect("persist rebuild input");
    write.commit().unwrap();

    id
}

async fn restart_with(configured: IndexParams, expected_source: &str) -> Vec<Value> {
    let _boot = BOOTS.lock().await;
    install_logging();
    let data = tempfile::tempdir().unwrap();
    let dispatcher = KeywordDispatcher::new(&[("cobalt", 0)], [1; 16]);
    let original = IndexParams::default();
    let server = start(data.path(), dispatcher.clone(), original).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    drop(client);
    server.stop().await;

    let vector = dispatcher.vector_of(TEXT);
    let id = seed_rebuild_input(data.path(), &vector);
    let server = start(data.path(), dispatcher.clone(), original).await;
    let snapshot = checkpoint(&server, data.path()).await;
    assert_eq!(snapshot.params(), original);
    assert!(snapshot.contains(id));
    server.stop().await;
    LOG.lock().unwrap().clear();
    let server = start(data.path(), dispatcher.clone(), configured).await;
    let events = boot_events();
    let sources: Vec<_> = events
        .iter()
        .filter(|event| event["fields"]["message"] == "memory HNSW recovered")
        .map(|event| event["fields"]["source"].as_str().expect("recovery source"))
        .collect();
    assert_eq!(sources, [expected_source]);

    let index = checkpoint(&server, data.path()).await;
    assert_eq!(index.params(), configured);
    let hits = index.search(&vector, 1, None, |_| true);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, id);
    server.stop().await;
    events
}

#[tokio::test(flavor = "multi_thread")]
async fn incompatible_snapshot_is_rebuilt_with_configured_m() {
    let configured = IndexParams {
        m: 8,
        ..IndexParams::default()
    };
    let events = restart_with(configured, "rebuilt").await;
    let warnings: Vec<_> = events
        .iter()
        .filter(|event| event["level"] == "WARN" && event["fields"]["message"] == REBUILD_WARNING)
        .collect();
    assert_eq!(warnings.len(), 1);
    assert_eq!(
        warnings[0]["fields"]["snapshot_m"],
        IndexParams::default().m
    );
    assert_eq!(warnings[0]["fields"]["configured_m"], configured.m);
    assert_eq!(
        warnings[0]["fields"]["snapshot_ef_construction"],
        configured.ef_construction
    );
    assert_eq!(
        warnings[0]["fields"]["configured_ef_construction"],
        configured.ef_construction
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn compatible_snapshot_uses_configured_query_settings() {
    let configured = IndexParams {
        ef_search: 32,
        ef_factor: 3,
        ..IndexParams::default()
    };
    let events = restart_with(configured, "snapshot").await;
    assert!(!events
        .iter()
        .any(|event| event["fields"]["message"] == REBUILD_WARNING));
}
