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
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_planner::executor::context::NamespaceKeySources;
use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};
use tempfile::TempDir;

use super::config;
use brain_server::admin::{AdminServer, AdminState};
use brain_server::network::connection::{
    ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, ShutdownTrigger,
    Topology,
};
use brain_server::network::routing::RoutingTable;
use brain_server::shard::credential_resolver::ShardCredentials;
use brain_server::shard::keys::KeystoreKeySources;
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

/// Axes a text maps to when it names no keyword: the upper half of the
/// vector, one axis per text hash.
const UNKEYED_AXES: std::ops::Range<usize> = (VECTOR_DIM / 2)..VECTOR_DIM;

type TextMatcher = fn(&str) -> bool;

/// A deterministic embedder for wire tests: each text embeds as the unit
/// vector of one axis, chosen by the first keyword of its table that the text
/// contains (case-insensitive), or by a hash of the whole text when it
/// contains none. Two texts sharing a keyword's axis have cosine 1; texts on
/// different axes have cosine 0.
///
/// The test holding it can switch its model fingerprint, make embeds fail
/// as a transient transport fault, and read every text it was asked to
/// embed.
pub struct KeywordDispatcher {
    keywords: Vec<(&'static str, usize)>,
    fingerprint: Mutex<[u8; 16]>,
    failing: Mutex<Failing>,
    embedded: Mutex<Vec<Vec<String>>>,
    hold: tokio::sync::watch::Sender<Option<TextMatcher>>,
}

/// Which embed calls fail.
enum Failing {
    None,
    All,
    /// A call naming any of these texts exactly.
    Texts(Vec<String>),
}

impl KeywordDispatcher {
    /// `keywords` pairs each keyword with its axis, below `VECTOR_DIM / 2`;
    /// synonyms share an axis.
    pub fn new(keywords: &[(&'static str, usize)], fingerprint: [u8; 16]) -> Arc<Self> {
        assert!(
            keywords.iter().all(|(_, axis)| *axis < UNKEYED_AXES.start),
            "keyword axes stay below the unkeyed half"
        );
        Arc::new(Self {
            keywords: keywords.to_vec(),
            fingerprint: Mutex::new(fingerprint),
            failing: Mutex::new(Failing::None),
            embedded: Mutex::new(Vec::new()),
            hold: tokio::sync::watch::Sender::new(None),
        })
    }

    /// The model every later embed reports.
    pub fn set_fingerprint(&self, fingerprint: [u8; 16]) {
        *self.fingerprint.lock().expect("fingerprint lock") = fingerprint;
    }

    /// Whether every later embed fails as a transient transport fault.
    pub fn set_failing(&self, failing: bool) {
        *self.failing.lock().expect("failing lock") =
            if failing { Failing::All } else { Failing::None };
    }

    /// Fail every later embed call that names one of `texts` exactly.
    pub fn fail_texts(&self, texts: &[&str]) {
        *self.failing.lock().expect("failing lock") =
            Failing::Texts(texts.iter().map(|text| (*text).to_owned()).collect());
    }

    /// Every text embedded so far, in call order, failed calls included.
    pub fn embedded(&self) -> Vec<String> {
        self.embedded
            .lock()
            .expect("embedded lock")
            .iter()
            .flatten()
            .cloned()
            .collect()
    }

    pub fn hold_matching(&self, matcher: fn(&str) -> bool) {
        self.hold.send_replace(Some(matcher));
    }

    pub fn release(&self) {
        self.hold.send_replace(None);
    }

    pub fn calls_matching(&self, matcher: fn(&str) -> bool) -> usize {
        self.embedded
            .lock()
            .expect("embedded lock")
            .iter()
            .filter(|call| call.iter().any(|text| matcher(text)))
            .count()
    }

    /// The unit vector `text` embeds as.
    pub fn vector_of(&self, text: &str) -> [f32; VECTOR_DIM] {
        let lower = text.to_lowercase();
        let axis = self
            .keywords
            .iter()
            .find(|(keyword, _)| lower.contains(keyword))
            .map_or_else(
                || {
                    let hash = lower.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
                    });
                    UNKEYED_AXES.start + (hash % UNKEYED_AXES.len() as u64) as usize
                },
                |(_, axis)| *axis,
            );
        let mut vector = [0.0; VECTOR_DIM];
        vector[axis] = 1.0;
        vector
    }

    async fn answer(
        &self,
        texts: &[&str],
    ) -> Result<Vec<[f32; VECTOR_DIM]>, brain_embed::EmbedError> {
        let mut hold = self.hold.subscribe();
        self.embedded
            .lock()
            .expect("embedded lock")
            .push(texts.iter().map(|text| (*text).to_owned()).collect());
        hold.wait_for(|matcher| {
            !matcher.is_some_and(|matcher| texts.iter().any(|text| matcher(text)))
        })
        .await
        .expect("dispatcher owns the hold gate");
        let fails = match &*self.failing.lock().expect("failing lock") {
            Failing::None => false,
            Failing::All => true,
            Failing::Texts(failing) => texts.iter().any(|text| failing.iter().any(|f| f == text)),
        };
        if fails {
            return Err(brain_embed::EmbedError::ProviderTransport {
                provider: "keyword-fixture",
                detail: "the fixture is failing".into(),
            });
        }
        Ok(texts.iter().map(|text| self.vector_of(text)).collect())
    }
}

impl Dispatcher for KeywordDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            self.answer(&[text])
                .await
                .map(|mut vectors| vectors.remove(0))
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { self.answer(texts).await })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        *self.fingerprint.lock().expect("fingerprint lock")
    }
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
    /// Make every commit acknowledged or applied before this call durable in
    /// the store files before returning.
    pub async fn checkpoint(&self) {
        for shard in &self.handles {
            shard
                .take_snapshot()
                .await
                .unwrap_or_else(|error| panic!("checkpoint shard {}: {error}", shard.shard_id()));
        }
    }

    /// Stop the server. The data listener stops accepting and returns once
    /// every connection task has ended, cancelling any still running at its
    /// shutdown budget; the admin listener stops; every shard executor is
    /// joined. When this returns, every store file the server opened is
    /// closed and the data directory can be reopened at once. Stopping
    /// consumes the server, so it happens once.
    pub async fn stop(mut self) {
        self.trigger.signal();
        let _ = (&mut self.listener_handle).await;
        if tokio::time::timeout(Duration::from_secs(2), &mut self.admin_handle)
            .await
            .is_err()
        {
            self.admin_handle.abort();
            let _ = (&mut self.admin_handle).await;
        }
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
    // (classifier, llm, rerank) to OFF so a shard spawns without classifier /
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
    start_with_real_keystore_and(data_dir, stub_dispatcher(), |config| config).await
}

pub async fn start_with_wrapped_real_key_sources(
    data_dir: &Path,
    wrap: impl FnOnce(Arc<KeystoreKeySources>) -> Arc<dyn NamespaceKeySources>,
) -> Server {
    let sources = real_key_sources(data_dir);
    let wrapped = wrap(sources.clone());
    let dispatcher = stub_dispatcher();
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |dd| {
        ShardSpawnConfig::new(dd, dispatcher.clone())
            .with_key_sources(wrapped.clone())
            .with_generation_custody(Some(sources.clone()))
    })
    .await
}

#[cfg(feature = "telemetry")]
pub async fn start_with_sampled_tracing(data_dir: &Path) -> Server {
    start_with_real_keystore_and(data_dir, stub_dispatcher(), |config| {
        config.with_telemetry_switches(Arc::new(brain_telemetry::TelemetrySwitches::new(
            true,
            true,
            1_000_000,
            u32::MAX,
        )))
    })
    .await
}

/// [`start_with_real_keystore`] with the extractor's queues left undrained:
/// every memory a write enqueues, in a namespace or an exact space, stays
/// queued while this server runs.
pub async fn start_with_real_keystore_drain_disabled(data_dir: &Path) -> Server {
    start_with_real_keystore_and(
        data_dir,
        stub_dispatcher(),
        ShardSpawnConfig::with_fixture_extractor_drain_disabled,
    )
    .await
}

/// Budget two namespaces and three resident spaces at the default per-space size.
///
/// A process fixes its bounds on first read, and every server start reads
/// them, so a test binary that needs these bounds anywhere calls this first in
/// every test that starts a server. Calling it again, from any copy of this
/// module in the binary, finds the same bounds in force.
///
/// # Panics
///
/// When other bounds were fixed first.
pub fn install_multi_namespace_bounds() {
    use brain_core::bounds::{active, install, space_registry_bounds, MachineBounds};

    let defaults = MachineBounds::default();
    let slot = space_registry_bounds(&defaults, defaults.requests_per_shard);
    let bounds = MachineBounds {
        open_namespace_stores_per_shard: 2,
        space_records_cache_share_bytes: 3 * slot.slot_charge_bytes(),
        ..defaults
    };
    assert!(
        install(bounds) || *active() == bounds,
        "install bounds before starting a fixture shard"
    );
}

/// [`start_with_real_keystore`] embedding on `dispatcher`.
pub async fn start_with_real_keystore_with_dispatcher(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
) -> Server {
    start_with_real_keystore_and(data_dir, dispatcher, |config| config).await
}

/// [`start_with_real_keystore_with_dispatcher`] with the extractor's queues
/// left undrained.
pub async fn start_with_real_keystore_with_dispatcher_drain_disabled(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
) -> Server {
    start_with_real_keystore_and(
        data_dir,
        dispatcher,
        ShardSpawnConfig::with_fixture_extractor_drain_disabled,
    )
    .await
}

/// Boot one shard on the deployment's real key material and `dispatcher`,
/// its spawn configuration resolved from a [`config::Config`] the way the
/// server binary resolves it: [`config::Config::for_tests`] as `configure`
/// leaves it.
pub async fn start_with_real_keystore_from_config(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    configure: impl Fn(&mut config::Config),
) -> Server {
    start_with_real_keystore_and_classifier(
        data_dir,
        dispatcher,
        configure,
        brain_server::shard::ShardClassifier::default(),
    )
    .await
}

pub async fn start_with_real_keystore_and_classifier(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    configure: impl Fn(&mut config::Config),
    classifier: brain_server::shard::ShardClassifier,
) -> Server {
    start_configured_shard(data_dir, dispatcher, configure, classifier, None).await
}

/// [`start_with_real_keystore_and_classifier`] with `key` registered for its
/// namespace. Detection runs inside composition, so a space's classifier is
/// consulted only when its namespace holds a chat provider.
pub async fn start_with_real_keystore_classifier_and_provider(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    key: ProviderKey<'_>,
    configure: impl Fn(&mut config::Config),
    classifier: brain_server::shard::ShardClassifier,
) -> Server {
    let credentials = fixture_credentials(data_dir, key);
    start_configured_shard(
        data_dir,
        dispatcher,
        configure,
        classifier,
        Some(credentials),
    )
    .await
}

/// Boot a configured shard with a registered chat provider for native derivation.
pub async fn start_with_provider_from_config(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    key: ProviderKey<'_>,
    configure: impl Fn(&mut config::Config),
) -> Server {
    let credentials = fixture_credentials(data_dir, key);
    start_configured_shard(
        data_dir,
        dispatcher,
        configure,
        brain_server::shard::ShardClassifier::default(),
        Some(credentials),
    )
    .await
}

async fn start_configured_shard(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    configure: impl Fn(&mut config::Config),
    classifier: brain_server::shard::ShardClassifier,
    credentials: Option<Arc<ShardCredentials>>,
) -> Server {
    let sources = real_key_sources(data_dir);
    let mut cfg = config::Config::for_tests();
    cfg.storage.data_dir = data_dir.to_path_buf();
    cfg.rerank.enabled = false;
    configure(&mut cfg);
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |_| {
        let deps = brain_server::shard::ShardDeps::new(
            dispatcher.clone(),
            Arc::new(brain_embed::CueCache::disabled()),
            None,
            credentials.clone(),
            Some(sources.clone() as Arc<dyn brain_planner::executor::context::NamespaceKeySources>),
            classifier.clone(),
        );
        ShardSpawnConfig::from_config(&cfg, deps)
            .expect("the configuration resolves a shard")
            .with_generation_custody(Some(sources.clone()))
    })
    .await
}

/// Boot one shard with the statement-vector deployment.
pub async fn start_with_statement_vectors(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    configure: impl Fn(&mut config::Config),
) -> Server {
    start_statement_vector_shard(data_dir, dispatcher, configure, None, |spawn| spawn).await
}

/// [`start_with_statement_vectors`] with each of `keys` registered for its
/// namespace and `spawn` applied to the resolved shard configuration.
pub async fn start_with_statement_vectors_and_provider(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    keys: &[ProviderKey<'_>],
    configure: impl Fn(&mut config::Config),
    spawn: impl Fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Server {
    let ring = Arc::new(brain_crypto::load_or_create(data_dir).expect("sealing key"));
    for key in keys {
        register_provider_key(data_dir, &ring, ProviderKey { ..*key });
    }
    let credentials = Arc::new(ShardCredentials::new(ring));
    start_statement_vector_shard(data_dir, dispatcher, configure, Some(credentials), spawn).await
}

async fn start_statement_vector_shard(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    configure: impl Fn(&mut config::Config),
    credentials: Option<Arc<ShardCredentials>>,
    spawn_with: impl Fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Server {
    let sources = real_key_sources(data_dir);
    let mut cfg = config::Config::for_tests();
    cfg.storage.data_dir = data_dir.to_path_buf();
    cfg.rerank.enabled = false;
    configure(&mut cfg);
    let machine = brain_core::bounds::active();
    let deployment = config::StatementVectorDeployment::resolve(&cfg.statement_vectors, machine);
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |_| {
        let deps = brain_server::shard::ShardDeps::new(
            dispatcher.clone(),
            Arc::new(brain_embed::CueCache::disabled()),
            None,
            credentials.clone(),
            Some(sources.clone() as Arc<dyn brain_planner::executor::context::NamespaceKeySources>),
            brain_server::shard::ShardClassifier::default(),
        );
        let spawn = ShardSpawnConfig::from_config(&cfg, deps)
            .expect("the configuration resolves a shard")
            .with_generation_custody(Some(sources.clone()));
        let max_resident = brain_core::bounds::space_registry_bounds(
            machine,
            brain_server::shard::requests_in_flight_for(&spawn),
        )
        .max_resident();
        spawn_with(spawn.with_statement_vector_deployment(
            &deployment,
            Vec::new(),
            Vec::new(),
            cfg.hnsw.pending_capacity.get(),
            max_resident,
        ))
    })
    .await
}

fn real_key_sources(data_dir: &Path) -> Arc<brain_server::shard::keys::KeystoreKeySources> {
    let keystore_cfg = brain_server::config::KeystoreConfig {
        dir: Some(data_dir.join("keystore")),
        replica_dir: Some(data_dir.join("destruction-log")),
        signing_seed: None,
    };
    Arc::new(
        brain_server::shard::keys::open(&keystore_cfg, data_dir, None)
            .expect("the deployment's key material opens"),
    )
}

pub fn offline_lexical_dirs(
    stores: brain_planner::executor::context::NamespaceStores,
    data_dir: &Path,
) -> Arc<brain_ops::index::text_indexer::ShardLexicalDirs> {
    Arc::new(
        brain_server::shard::tantivy_recovery::GenerationLexical::with_key_sources(
            stores,
            real_key_sources(data_dir),
            brain_core::bounds::SlotStoreBounds::for_machine(brain_core::bounds::active()),
        ),
    )
    .dirs()
}

async fn start_with_real_keystore_and(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    configure: fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Server {
    let sources = real_key_sources(data_dir);
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |dd| {
        configure(
            ShardSpawnConfig::new(dd, dispatcher.clone())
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

/// [`start_with_real_keystore_paused_after_sync`] embedding on `dispatcher`,
/// its spawn configuration then passed through `configure`: the first write
/// of any space whose record syncs is never applied.
#[cfg(feature = "wal-crash-test-hooks")]
pub async fn start_with_real_keystore_with_dispatcher_paused_after_sync(
    data_dir: &Path,
    marker: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    configure: fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Server {
    let sources = real_key_sources(data_dir);
    let marker = marker.to_path_buf();
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |dd| {
        configure(
            ShardSpawnConfig::new(dd, dispatcher.clone())
                .with_key_sources(sources.clone())
                .with_generation_custody(Some(sources.clone()))
                .with_wal_sync_marker(marker.clone()),
        )
    })
    .await
}

/// A tenant's chat credential, registered the way LLM_CREDENTIAL_PUT stores
/// it.
pub struct ProviderKey<'a> {
    pub namespace: &'a str,
    pub provider: &'a str,
    pub base_url: &'a str,
    pub model: &'a str,
    pub api_key: &'a str,
}

/// Register `key` for its namespace on shard 0 before the shard boots.
///
/// A tenant's provider key lives in that tenant's own directory on the shard
/// that holds it, so registering one before the shard boots means naming the
/// namespace to that shard's registry first. Every handle opened here is
/// closed again before the shard opens the same files: redb refuses a second
/// open.
fn register_provider_key(data_dir: &Path, ring: &Arc<brain_crypto::KeyRing>, key: ProviderKey<'_>) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("the shard directories");
    let setup = brain_server::shard::credential_resolver::ShardCredentials::new(ring.clone());
    let shard = Arc::new(
        brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
            .expect("the shard store"),
    );
    let id = {
        let wtxn = shard.write_txn().expect("a write transaction");
        let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, key.namespace, 0)
            .expect("intern the namespace");
        wtxn.commit().expect("commit");
        id
    };
    let catalog = brain_storage::NamespaceCatalog::reconcile(
        &shard_root,
        &[(id.raw(), key.namespace.to_owned())],
    )
    .expect("reconcile shard catalog");
    setup
        .open_for_shard(shard, catalog)
        .put(
            brain_metadata::tables::scope::DeclScope::base(key.namespace),
            brain_metadata::llm_credential::CredentialWrite {
                purpose: brain_metadata::tables::llm_credential::CredentialPurpose::Chat,
                kind: brain_metadata::tables::llm_credential::ProviderKind::from_wire_name(
                    key.provider,
                )
                .expect("a dialect this build serves"),
                provider: key.provider,
                base_url: key.base_url,
                model: key.model,
                api_key: key.api_key,
            },
            0,
        )
        .expect("register credential");
}

/// [`start_with_real_keystore_with_dispatcher`] with Brain's credential store
/// wired and `key` registered for its namespace, so the model-backed stages
/// of that namespace resolve it.
pub struct NamedDetections {
    pub label: &'static str,
    pub names: &'static [&'static str],
}

impl brain_extractors::ClassifierModel for NamedDetections {
    fn predict(
        &self,
        text: &str,
        labels: &[&str],
    ) -> Result<Vec<brain_extractors::ClassifiedSpan>, brain_extractors::ExtractorError> {
        if !labels.contains(&self.label) {
            return Ok(Vec::new());
        }
        Ok(self
            .names
            .iter()
            .flat_map(|name| text.match_indices(*name))
            .map(|(start, name)| brain_extractors::ClassifiedSpan {
                label: self.label.into(),
                text: name.into(),
                char_start: start,
                char_end: start + name.len(),
                confidence: 0.99,
            })
            .collect())
    }

    fn version(&self) -> &str {
        "recorded-detections"
    }
}

pub async fn start_with_real_keystore_and_provider(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    key: ProviderKey<'_>,
) -> Server {
    start_with_configured_provider(data_dir, dispatcher, key, |spawn| spawn).await
}

pub async fn start_with_configured_provider(
    data_dir: &Path,
    dispatcher: Arc<dyn Dispatcher>,
    key: ProviderKey<'_>,
    configure: impl Fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Server {
    let credentials = fixture_credentials(data_dir, key);
    let sources = real_key_sources(data_dir);
    start_in_with_keys(data_dir, 1, Some(sources.clone()), move |dd| {
        configure(
            ShardSpawnConfig::new(dd, dispatcher.clone())
                .with_key_sources(sources.clone())
                .with_generation_custody(Some(sources.clone()))
                .with_llm(LlmSpawnConfig {
                    extractor_max_tokens: None,
                    compose_window_tokens: None,
                    model: None,
                    credentials: Some(credentials.clone()),
                    egress: brain_llm::EgressPolicy::Hosted,
                }),
        )
    })
    .await
}

fn fixture_credentials(data_dir: &Path, key: ProviderKey<'_>) -> Arc<ShardCredentials> {
    let ring = Arc::new(brain_crypto::load_or_create(data_dir).expect("sealing key"));
    register_provider_key(data_dir, &ring, key);
    Arc::new(ShardCredentials::new(ring))
}

/// Boot a single shard with the FULL extraction pipeline live: a real
/// embedding dispatcher plus the pattern + classifier + LLM extractor
/// tiers enabled, with the OpenAI key ferried into the LLM tier. Rerank is left
/// off (read-path only; skips loading the cross-encoder). The classifier model is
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
        register_provider_key(
            data_dir,
            &ring,
            ProviderKey {
                namespace: &namespace,
                provider: &provider,
                base_url: "https://api.openai.com/v1",
                model: &model,
                api_key: &api_key,
            },
        );
    }

    let credentials =
        Arc::new(brain_server::shard::credential_resolver::ShardCredentials::new(ring));
    start_in_with(data_dir, 1, move |dd| {
        ShardSpawnConfig::new(dd, dispatcher.clone())
            .with_llm(LlmSpawnConfig {
                extractor_max_tokens: None,
                compose_window_tokens: None,
                model: None,
                credentials: Some(credentials.clone()),
                egress: brain_llm::EgressPolicy::Hosted,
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
        boot_nonce: brain_server::shard::BootNonce::from_clock(),
        connection_sequence: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1)),
        shards: shards.clone(),
        routing,
        server_caps: Arc::new(ServerCapabilities::streaming_only(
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

/// The entity types wire fixtures declare, in declaration order. The system
/// schema declares no entity type, so on a fresh store whose first upload is
/// [`fixture_vocabulary`], `Person` is entity type 1 and the rest follow.
pub const FIXTURE_ENTITY_TYPES: [&str; 6] = brain_metadata::test_support::FIXTURE_ENTITY_TYPES;

/// A schema document declaring [`FIXTURE_ENTITY_TYPES`] in `namespace`.
pub fn fixture_vocabulary(namespace: &str) -> String {
    let mut document = format!("namespace {namespace}\n");
    for name in FIXTURE_ENTITY_TYPES {
        document.push_str(&format!("define entity_type {name} {{}}\n"));
    }
    document
}

/// SCHEMA_UPLOAD of [`fixture_vocabulary`] at `scope`, for the caller or the
/// identity `act_as` names. The caller needs `SCHEMA_UPLOAD`.
pub fn fixture_vocabulary_upload(
    namespace: &str,
    scope: brain_protocol::SchemaScope,
    act_as: Option<brain_protocol::ActAs>,
) -> brain_protocol::envelope::request::RequestBody {
    brain_protocol::envelope::request::RequestBody::SchemaUpload(
        brain_protocol::SchemaUploadRequest {
            schema_document: fixture_vocabulary(namespace),
            dry_run: false,
            act_as,
            scope,
        },
    )
}

/// Panics unless `body` is a SCHEMA_UPLOAD answer with no validation error.
pub fn assert_vocabulary_declared(body: &brain_protocol::envelope::response::ResponseBody) {
    match body {
        brain_protocol::envelope::response::ResponseBody::SchemaUpload(upload) => assert!(
            upload.validation_errors.is_empty(),
            "fixture vocabulary refused: {upload:?}"
        ),
        other => panic!("SCHEMA_UPLOAD of the fixture vocabulary failed: {other:?}"),
    }
}

pub fn operation_payload(
    body: &brain_protocol::envelope::request::RequestBody,
    key: Option<[u8; 16]>,
) -> Vec<u8> {
    let mut payload = Vec::new();
    brain_protocol::envelope::RequestEnvelope {
        idempotency_key: key,
        ..Default::default()
    }
    .encode_into(&mut payload)
    .expect("encode the request envelope");
    payload.extend(body.encode());
    payload
}

pub fn operation_response(payload: &[u8]) -> &[u8] {
    let (envelope, body) = brain_protocol::envelope::ResponseEnvelope::decode_prefix(payload)
        .expect("decode the response envelope");
    assert_eq!(
        envelope.server_request_id != envelope.receipt.server_request_id,
        envelope.receipt.replayed,
        "only a replay carries the original operation's receipt ID"
    );
    body
}

pub fn with_request_envelope(frame: brain_protocol::Frame) -> brain_protocol::Frame {
    use brain_protocol::{
        envelope::{carries_envelope, RequestEnvelope},
        Opcode,
    };
    let opcode = frame.header.opcode_u16();
    if !Opcode::from_u16(opcode).is_ok_and(carries_envelope) {
        return frame;
    }
    let mut payload = Vec::new();
    RequestEnvelope::default()
        .encode_into(&mut payload)
        .expect("encode request envelope");
    payload.extend(frame.payload);
    brain_protocol::Frame::new(
        opcode,
        frame.header.flags_u8(),
        frame.header.stream_id_u32(),
        payload,
    )
}

pub fn operation_frame_body(frame: &brain_protocol::Frame) -> &[u8] {
    use brain_protocol::{envelope::carries_envelope, Opcode};
    let opcode = Opcode::from_u16(frame.header.opcode_u16()).expect("known response opcode");
    if frame.header.stream_id_u32() != 0
        && carries_envelope(opcode)
        && opcode != Opcode::SubscribeEvent
    {
        operation_response(&frame.payload)
    } else {
        &frame.payload
    }
}

pub fn is_subscription_opener(frame: &brain_protocol::Frame) -> bool {
    use brain_protocol::{envelope::ResponseEnvelope, receipt::ReceiptOutcome, Opcode};
    if frame.header.opcode_u16() != Opcode::SubscribeEvent.as_u16() || frame.header.flags_u8() != 0
    {
        return false;
    }
    let Ok((envelope, rest)) = ResponseEnvelope::decode_prefix(&frame.payload) else {
        return false;
    };
    assert!(rest.is_empty(), "subscription opener has no event body");
    assert_eq!(envelope.receipt.op, Opcode::SubscribeReq.as_u16());
    assert_eq!(envelope.receipt.outcome, ReceiptOutcome::Ok);
    assert_eq!(
        envelope.server_request_id,
        envelope.receipt.server_request_id
    );
    true
}

/// The source context of a memory whose only stated source fact is its creator.
pub fn creator_context(
    creator: &str,
    text: &str,
) -> brain_protocol::ops::assertion_read::SourceContextView {
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_core::nodes::{SourceContext, SourceContextParts};

    (&SourceContext::new(
        SourceContextParts {
            created_at: None,
            creator: Some(SourceIdentity::new(creator.into()).expect("valid creator")),
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .expect("valid source context"))
        .into()
}
