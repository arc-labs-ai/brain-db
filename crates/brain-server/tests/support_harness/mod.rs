//! Shared in-process server harness for integration tests.
//!
//! Brings up N shards + the data-plane connection listener + the
//! admin HTTP server on ephemeral 127.0.0.1 ports, returns a
//! [`Server`] with the bound addresses. The `e2e.rs` tests and
//! the wire integration tests share this scaffold.
//!
//! ## How this reaches the server's internals
//!
//! Through the `brain_server` library, like any other dependant. A crate with
//! no library target leaves only one way in: `#[path]`-mounting every source
//! module at each test file's own crate root so that `crate::config` and
//! friends resolve. That mount makes the mounted modules look unused and
//! forces a blanket dead-code suppression in each test crate.

#![cfg(target_os = "linux")]
// This module is compiled into EVERY integration-test binary, and no single
// binary uses every helper in it. That is inherent to a shared test scaffold
// rather than code nobody needs, so the suppression is a statement about the
// scaffold and is scoped to it alone.
#![allow(dead_code)]

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};
use tempfile::TempDir;

use crate::config;
use brain_server::admin::{AdminServer, AdminState};
use brain_server::network::connection::{
    ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, ShutdownTrigger,
    Topology,
};
use brain_server::network::routing::RoutingTable;
use brain_server::shard::{
    spawn_shard, LlmSpawnConfig, RerankSpawnConfig, ShardHandle, ShardJoiner, ShardSpawnConfig,
};

/// The `user_id` every harness key carries, and why it is not zero.
///
/// A first-party key's own credential identity **is** the contributing
/// subject an entity mention is filed under, and an all-zero `user_id` is the
/// reserved knowledge-base subject — which has no contributing end user and
/// which no erasure reaches. `RequestCaller::mention_subject` therefore
/// answers `None` for it, and every entity write refuses rather than putting
/// a spelling beyond the reach of every erasure. A harness that minted zero
/// would be testing a key no tenant can have.
const HARNESS_USER: [u8; 16] = [0x11; 16];

/// Integration-test stub dispatcher. The harness never exercises
/// embedding quality and must not reach a billed endpoint per test
/// binary.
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

pub fn stub_dispatcher() -> Arc<dyn Dispatcher> {
    Arc::new(TestStubDispatcher)
}

pub struct Server {
    pub data_plane_addr: SocketAddr,
    pub admin_addr: SocketAddr,
    pub trigger: ShutdownTrigger,
    pub listener_handle: tokio::task::JoinHandle<std::io::Result<SocketAddr>>,
    pub admin_handle: tokio::task::JoinHandle<std::io::Result<SocketAddr>>,
    pub handles: Vec<ShardHandle>,
    pub joiners: Vec<Option<ShardJoiner>>,
    /// Mandatory-auth handle for tests: the API-key store the data plane
    /// resolves credentials against. Tests mint keys via [`Server::mint`].
    pub auth_store: Arc<brain_server::network::auth::AuthStore>,
    /// A pre-minted token (raw secret bytes) carrying `FULL | RESOLVE` for a
    /// default `(namespace="test", space=default_space)`. Most tests just
    /// present this; multi-space tests call [`Server::mint`] for more.
    pub token: Vec<u8>,
    /// The space_id bound to [`Server::token`].
    pub default_space: [u8; 16],
    /// `Some` when [`start`] owns the data dir (auto-cleanup on `stop`);
    /// `None` when [`start_in`] was used and the caller holds the
    /// `TempDir` (so the data dir survives `stop` for inspection).
    pub _data_dir: Option<TempDir>,
}

impl Server {
    /// Mint an API key for `(namespace, space)` with the given permission
    /// bitfield and return the raw secret bytes to present in AUTH.
    pub fn mint(&self, namespace: &str, space: [u8; 16], permissions: u32) -> Vec<u8> {
        self.mint_with_may_act(namespace, space, permissions, Vec::new())
    }

    /// Like [`Server::mint`] but attaches a `may_act` allowlist — the set of
    /// namespaces an `ACT_AS`-bearing service principal is permitted to run
    /// on behalf of. Used by the `act_as` isolation test to mint a trusted
    /// gateway/edge principal.
    pub fn mint_with_may_act(
        &self,
        namespace: &str,
        space: [u8; 16],
        permissions: u32,
        may_act: Vec<String>,
    ) -> Vec<u8> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        self.auth_store
            .mint(
                [0u8; 16],
                HARNESS_USER,
                namespace.to_string(),
                space,
                permissions,
                may_act,
                now,
            )
            .expect("mint test key")
            .secret_bytes
            .to_vec()
    }
}

impl Server {
    pub async fn stop(mut self) {
        self.trigger.signal();
        let _ = tokio::time::timeout(Duration::from_secs(2), &mut self.listener_handle).await;
        let _ = tokio::time::timeout(Duration::from_secs(2), &mut self.admin_handle).await;
        drop(self.handles);
        for joiner in self.joiners.iter_mut().filter_map(|j| j.take()) {
            let _ = tokio::task::spawn_blocking(move || joiner.join())
                .await
                .map_err(|_| ());
        }
    }
}

pub async fn start(n_shards: usize) -> Server {
    let data_dir = TempDir::new().expect("tmp");
    let mut server = start_in(data_dir.path(), n_shards).await;
    server._data_dir = Some(data_dir);
    server
}

/// Same as [`start`] but uses a caller-supplied data directory. The
/// caller owns the directory's lifetime — useful when a test wants to
/// inspect on-disk state after `Server::stop()` returns.
pub async fn start_in(data_dir: &Path, n_shards: usize) -> Server {
    // ShardSpawnConfig::new defaults the model/key-dependent capabilities
    // (classifier, llm, rerank) to OFF so a shard spawns without GLiNER /
    // cross-encoder models or an LLM key — see their Default impls. The tests
    // on this harness exercise the wire / dispatch / storage / recall paths,
    // not extraction quality, so the model-free pattern tier is enough.
    start_in_with(data_dir, n_shards, |dd| {
        ShardSpawnConfig::new(dd, stub_dispatcher())
    })
    .await
}

/// Boot one shard on this deployment's **real** key material: a keystore and a
/// destruction-log replica under `data_dir`, opened the way `[keystore]` opens
/// them in production.
///
/// The other harness entry points attach the in-process fixture sources, which
/// prove nothing about key handling. This one proves the whole chain a write
/// depends on: config → `shard::keys::open` → the `NamespaceKeySources`
/// factory → the namespace store's attached key sources → a sealed mention.
pub async fn start_with_real_keystore(data_dir: &Path) -> Server {
    start_with_real_keystore_and(data_dir, |config| config).await
}

/// [`start_with_real_keystore`] with the extractor's queues left undrained:
/// every memory a write enqueues, in a namespace or an exact space, stays
/// queued while this server runs.
pub async fn start_with_real_keystore_drain_disabled(data_dir: &Path) -> Server {
    start_with_real_keystore_and(
        data_dir,
        ShardSpawnConfig::with_fixture_extractor_drain_disabled,
    )
    .await
}

async fn start_with_real_keystore_and(
    data_dir: &Path,
    configure: fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Server {
    let keystore_cfg = brain_server::config::KeystoreConfig {
        dir: Some(data_dir.join("keystore")),
        replica_dir: Some(data_dir.join("destruction-log")),
        signing_seed: None,
    };
    let sources = Arc::new(
        brain_server::shard::keys::open(&keystore_cfg, data_dir, None)
            .expect("the deployment's key material opens"),
    );
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |dd| {
        configure(
            ShardSpawnConfig::new(dd, stub_dispatcher())
                .with_key_sources(sources.clone())
                .with_generation_custody(Some(sources.clone())),
        )
    })
    .await
}

#[cfg(feature = "wal-crash-test-hooks")]
pub async fn start_with_real_keystore_paused_after_sync(data_dir: &Path, marker: &Path) -> Server {
    let keystore_cfg = brain_server::config::KeystoreConfig {
        dir: Some(data_dir.join("keystore")),
        replica_dir: Some(data_dir.join("destruction-log")),
        signing_seed: None,
    };
    let sources = Arc::new(
        brain_server::shard::keys::open(&keystore_cfg, data_dir, None)
            .expect("the deployment's key material opens"),
    );
    let marker = marker.to_path_buf();
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |dd| {
        ShardSpawnConfig::new(dd, stub_dispatcher())
            .with_key_sources(sources.clone())
            .with_generation_custody(Some(sources.clone()))
            .with_wal_sync_marker(marker.clone())
    })
    .await
}

/// Boot a single shard with the FULL extraction pipeline live: a real
/// embedding dispatcher plus the pattern + classifier (GLiNER) + LLM extractor
/// tiers enabled, with the OpenAI key ferried into the LLM tier. Rerank is left
/// off (read-path only; skips loading the cross-encoder). The GLiNER model is
/// auto-discovered from the XDG model dir at shard spawn. Used by the
/// write-extraction-accuracy corpus test, which needs every tier running to
/// exercise real entity/statement/relation extraction.
/// Boot the full pipeline, optionally with a provider credential registered
/// for one namespace.
///
/// A deployment holds no provider key of its own, so a test that wants the
/// model-backed stages to run registers one the way a tenant would:
/// `provider_key` is `(namespace, provider, model, api_key)`.
pub async fn start_full_pipeline_in(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    provider_key: Option<(String, String, String, String)>,
) -> Server {
    let ring = Arc::new(brain_crypto::load_or_create(data_dir).expect("sealing key"));

    if let Some((namespace, provider, model, api_key)) = provider_key {
        // A tenant's provider key lives in that tenant's own directory on the
        // shard that holds it, so registering one before the shard boots
        // means naming the namespace to that shard's registry first. Every
        // handle opened here is closed again before the shard opens the same
        // files: redb refuses a second open.
        let shard_root = data_dir.join("0");
        brain_storage::ensure_dirs(&shard_root).expect("the shard directories");
        let setup = brain_server::shard::credential_resolver::ShardCredentials::new(ring.clone());
        let shard = Arc::new(
            brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
                .expect("the shard store"),
        );
        let id = {
            let wtxn = shard.write_txn().expect("a write transaction");
            let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, &namespace, 0)
                .expect("intern the namespace");
            wtxn.commit().expect("commit");
            id
        };
        let catalog = brain_storage::NamespaceCatalog::reconcile(
            &shard_root,
            &[(id.raw(), namespace.clone())],
        )
        .expect("reconcile shard catalog");
        setup
            .open_for_shard(shard, catalog)
            .put(
                brain_metadata::tables::scope::DeclScope::base(&namespace),
                brain_metadata::llm_credential::CredentialWrite {
                    purpose: brain_metadata::tables::llm_credential::CredentialPurpose::Chat,
                    kind: brain_metadata::tables::llm_credential::ProviderKind::from_wire_name(
                        &provider,
                    )
                    .expect("a dialect this build serves"),
                    provider: &provider,
                    base_url: "https://api.openai.com/v1",
                    model: &model,
                    api_key: &api_key,
                },
                0,
            )
            .expect("register credential");
    }

    let credentials =
        Arc::new(brain_server::shard::credential_resolver::ShardCredentials::new(ring));
    start_in_with(data_dir, 1, move |dd| {
        ShardSpawnConfig::new(dd, dispatcher.clone())
            .with_llm(LlmSpawnConfig {
                extractor_max_tokens: None,
                model: None,
                credentials: Some(credentials.clone()),
            })
            .with_rerank(RerankSpawnConfig { enabled: false })
    })
    .await
}

async fn start_in_with<F>(data_dir: &Path, n_shards: usize, mk_cfg: F) -> Server
where
    F: Fn(&Path) -> ShardSpawnConfig,
{
    start_in_with_keys(data_dir, n_shards, None, mk_cfg).await
}

async fn start_in_with_keys<F>(
    data_dir: &Path,
    n_shards: usize,
    keys: Option<Arc<brain_server::shard::keys::KeystoreKeySources>>,
    mk_cfg: F,
) -> Server
where
    F: Fn(&Path) -> ShardSpawnConfig,
{
    let mut handles = Vec::with_capacity(n_shards);
    let mut joiners = Vec::with_capacity(n_shards);
    for shard_id in 0..n_shards {
        let mut cfg = mk_cfg(data_dir);
        // A shard with no key material provisions no space and admits no
        // write, which is what a deployment with no `[keystore]` is. These
        // tests exercise the wire, dispatch, storage and recall paths, so they
        // need writes to land — and a test that needs one has to supply
        // something rather than have the engine invent a key.
        //
        // The fixture sources hold their material in process, so nothing here
        // proves anything about key handling: a destruction is not a
        // destruction record, and every namespace shares one tag key, so this
        // harness proves nothing about cross-namespace tag isolation either.
        // A test that wants to prove the keyless refusal builds its own
        // `ShardSpawnConfig` and leaves `key_sources` unset.
        if !cfg.has_key_sources() {
            cfg = cfg.with_key_sources(std::sync::Arc::new(
                brain_planner::executor::context::FixtureKeySources,
            ));
        }
        let (h, j) = spawn_shard(shard_id as u16, cfg).expect("spawn shard");
        handles.push(h);
        joiners.push(Some(j));
    }
    let shards: Arc<Vec<ShardHandle>> = Arc::new(handles.clone());
    let routing = Arc::new(arc_swap::ArcSwap::from_pointee(
        RoutingTable::new(n_shards as u16, std::collections::HashMap::new()).unwrap(),
    ));
    let request_metrics = Arc::new(brain_server::metrics::request::RequestMetrics::new());

    let auth_store_path = data_dir.join("api_keys.redb");
    let auth_store = Arc::new(
        brain_server::network::auth::AuthStore::open(&auth_store_path).expect("open auth store"),
    );
    // Mandatory auth: mint a default FULL-permission key so tests can
    // connect. The default key is bound to a real namespace ("test") — an
    // authenticated caller with no namespace is now rejected fail-closed at
    // dispatch (no SYSTEM fallback for user data), so the harness key must
    // carry one. Namespace-scoped tests mint their own keys via
    // `Server::mint` for other tenants.
    //
    // `RESOLVE` is granted on top of `FULL`, which deliberately excludes it:
    // the four operations that move a claim's currency — resolve_conflict,
    // retract, retroactive invalidation and re-tier — are in no bundle, so a
    // key carrying only `FULL` is refused them.
    let default_space = *uuid::Uuid::now_v7().as_bytes();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let token = auth_store
        .mint(
            [0u8; 16],
            HARNESS_USER,
            "test".to_string(),
            default_space,
            brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE,
            Vec::new(),
            now,
        )
        .expect("mint default test key")
        .secret_bytes
        .to_vec();
    let topology = Topology {
        shards: shards.clone(),
        routing,
        server_caps: Arc::new(ServerCapabilities::v1_default(
            "brain-server/e2e",
            vec![AuthMethod::Token],
        )),
        request_metrics: request_metrics.clone(),
        auth_store: auth_store.clone(),
    };

    let connections = Arc::new(ConnectionMetrics::default());
    let (trigger, signal) = ShutdownSignal::channel();

    let listener = ConnectionListener::new(
        "127.0.0.1:0".parse().unwrap(),
        None,
        topology,
        connections.clone(),
        ConnectionLimits::default(),
        signal.clone(),
    );
    let bound = listener.bind().expect("bind listener");
    let data_plane_addr = bound.local_addr();
    let listener_handle = tokio::spawn(async move { bound.serve().await });

    let admin_state = Arc::new(AdminState::new(
        shards,
        connections,
        Arc::new(config::Config::for_tests()),
        request_metrics,
        auth_store.clone(),
        keys,
    ));
    let admin = AdminServer::new("127.0.0.1:0".parse().unwrap(), admin_state, signal);
    let bound_admin = admin.bind().await.expect("bind admin");
    let admin_addr = bound_admin.local_addr();
    let admin_handle = tokio::spawn(async move { bound_admin.serve().await });

    Server {
        data_plane_addr,
        admin_addr,
        trigger,
        listener_handle,
        admin_handle,
        handles,
        joiners,
        auth_store,
        token,
        default_space,
        _data_dir: None,
    }
}
