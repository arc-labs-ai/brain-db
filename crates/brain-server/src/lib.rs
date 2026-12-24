//! # brain-server
//!
//! Entry point for the Brain cognitive substrate.
//!
//! The Tokio connection layer accepts TCP/TLS and routes each accepted
//! stream through a per-connection task, then the frame dispatcher.

#![allow(clippy::missing_errors_doc)]

#[cfg(target_os = "linux")]
pub mod admin;
pub mod bootstrap;
#[cfg(target_os = "linux")]
mod extraction_worker_client;
#[cfg(target_os = "linux")]
pub use extraction_worker_client::detect_on_socket;
#[cfg(target_os = "linux")]
extern crate self as brain_server;
#[cfg(all(test, target_os = "linux"))]
#[path = "../tests/space_extraction.rs"]
mod classifier_native_fixture;
pub mod config;
#[cfg(target_os = "linux")]
mod consolidation_prompt;
#[cfg(target_os = "linux")]
pub mod embed_binding;
#[cfg(target_os = "linux")]
mod erasure_access;
#[cfg(target_os = "linux")]
pub mod llm;
pub mod machine;
#[cfg(target_os = "linux")]
pub mod metrics;
#[cfg(target_os = "linux")]
pub mod network;
#[cfg(target_os = "linux")]
mod request_traces;
#[cfg(target_os = "linux")]
pub mod vector_space;
#[cfg(all(target_os = "linux", feature = "telemetry"))]
pub use request_traces::export as export_request_traces;
#[cfg(target_os = "linux")]
pub mod residency;
#[cfg(target_os = "linux")]
pub mod shard;
pub mod storage_layout;

// Crate-root aliases. Each module lives in a thematic sub-module
// (`bootstrap::tls`, `network::connection`, …) while every file
// references its peers by the bare top-level name (`crate::tls`,
// `crate::connection`, …). Re-exporting at the crate root is what
// makes those paths resolve.
#[cfg(target_os = "linux")]
use bootstrap::{logging, shutdown, tls};
#[cfg(target_os = "linux")]
use network::{auth, connection, routing, subscribe};

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::config::{Config, ConfigError};

const NAME: &str = env!("CARGO_PKG_NAME");
const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIT_COMMIT: &str = env!("BRAIN_BUILD_COMMIT");
const DEFAULT_CONFIG_PATH: &str = "config/dev.toml";

/// Select the TOML path and identify the source that chose it.
#[must_use]
pub fn resolve_config_path(cli: Option<PathBuf>, env: Option<String>) -> (PathBuf, &'static str) {
    if let Some(path) = cli {
        (path, "--config")
    } else if let Some(path) = env.filter(|path| !path.trim().is_empty()) {
        (PathBuf::from(path), "BRAIN_CONFIG")
    } else {
        (PathBuf::from(DEFAULT_CONFIG_PATH), "default")
    }
}

/// Start the server: parse arguments, load configuration, settle the storage
/// layout, and run until shutdown.
///
/// Lives in the library rather than the binary so integration tests can reach
/// the same modules the server runs by depending on the crate. Without a
/// library target a test has to `#[path]`-mount each source file into its own
/// crate, which makes every mounted module look unused and forces a blanket
/// dead-code suppression in each test crate.
pub fn run() -> ExitCode {
    #[cfg(target_os = "linux")]
    let boot_started = std::time::Instant::now();
    let args = match parse_args(env::args().skip(1)) {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!();
            print_help();
            return ExitCode::FAILURE;
        }
    };

    if args.show_version {
        println!("{NAME} {VERSION}");
        return ExitCode::SUCCESS;
    }
    if args.show_help {
        print_help();
        return ExitCode::SUCCESS;
    }

    let (config_path, config_source) =
        resolve_config_path(args.config, env::var("BRAIN_CONFIG").ok());
    let config_file = || {
        // protocol-token: config source or trace sampler config value
        let source = if config_source == "default" {
            "default; override with --config or BRAIN_CONFIG"
        } else {
            config_source
        };
        format!("config file: {} ({source})", config_path.display())
    };
    let (cfg, overrides) = match Config::load(&config_path) {
        Ok(loaded) => loaded,
        Err(e) => {
            eprintln!("config error: {e}");
            if matches!(e, ConfigError::Read { .. }) {
                eprintln!("{}", config_file());
            }
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = cfg.check_required(&|name| env::var(name).ok()) {
        eprintln!("config error: {e}");
        eprintln!("{}", config_file());
        if let ConfigError::MissingRequired(entries) = e {
            eprintln!("{}", entries.join("\n"));
        }
        eprintln!("\nprecedence: compiled defaults < config file < BRAIN__ environment variables");
        eprintln!(
            "brain-server does not read .env; the launcher passes it \
             (docker compose env_file, docker --env-file, just)."
        );
        return ExitCode::FAILURE;
    }

    #[cfg(target_os = "linux")]
    let log_handle = logging::init_pre_config();
    #[cfg(not(target_os = "linux"))]
    init_tracing_pre_config_portable();

    // Apply the configured formatter + level immediately, so the startup
    // logs below already honor `[monitoring.logging]`. OTel is attached
    // later, from inside the Tokio runtime (its exporter needs one).
    #[cfg(target_os = "linux")]
    log_handle.reconfigure(&cfg.monitoring.logging);

    tracing::info!(
        config_path = %config_path.display(),
        config_source,
        override_keys = %overrides.override_keys.join(","),
        ignored_empty_keys = %overrides.ignored_empty_keys.join(","),
        "configuration loaded"
    );

    tracing::info!(
        rerank = cfg.rerank.enabled,
        query_embed_hedge_ms = cfg.retrieval.query_embed_hedge_ms,
        write_embed_hedge_percent = cfg.shard.write_embed_hedge_percent,
        "retrieval configured"
    );

    // Install the process-wide retrieval tuning from the parsed `[retrieval]`
    // section before any shard or read path runs. This replaces the former
    // bespoke `BRAIN_*` env reads at the fusion / retriever / RECALL call
    // sites; the generic `BRAIN__RETRIEVAL__*` override already applied during
    // `Config::load`, so TOML is the single source of truth.
    let _ = brain_core::RetrievalTuning {
        ef_occupancy_scaling: cfg.retrieval.ef_occupancy_scaling,
        lexical_language: cfg.retrieval.lexical_language.clone(),
        bm25: cfg.retrieval.bm25,
    }
    .install();

    let _ = brain_llm::egress::configure(cfg.egress.policy());

    // Settle the shard count before anything reads it. An unpinned count is
    // sized to this machine on a fresh data directory and taken from the
    // directory's own record thereafter, so the same data serves identically
    // on a host with a different number of cores. A pinned count that
    // disagrees with the record is refused rather than served wrongly: ids
    // route by shard, so the alternative is quietly unreachable memories.
    #[cfg(target_os = "linux")]
    let mut cfg = cfg;
    #[cfg(target_os = "linux")]
    let admitted_layout = match crate::storage_layout::admit_space_layout(
        &cfg.storage.data_dir,
        cfg.storage.shard_count,
        crate::config::shards_for_this_machine,
    ) {
        Ok(admitted) => {
            let resolved = admitted.shard_count();
            cfg.storage.shard_count = Some(resolved);
            admitted
        }
        Err(e) => {
            tracing::error!(error = %e, "refusing to start");
            return ExitCode::FAILURE;
        }
    };
    let cfg = cfg;

    tracing::info!(
        commit = GIT_COMMIT,
        listen = %cfg.server.listen_addr,
        metrics = %cfg.server.metrics_addr,
        admin = %cfg.server.admin_addr,
        shards = cfg.storage.shards(),
        data_dir = %cfg.storage.data_dir.display(),
        "brain-server starting"
    );

    // Settle how wide a single in-process model's forward pass may fan out,
    // now that the shard count is known and before any model loads or any
    // shard spawns. Both the Rayon pool that runs gemm and candle's own matmul
    // split size themselves from the host's core count unless told otherwise —
    // which on a ten-core machine running nine shards had every shard's pass
    // asking for all ten cores and measured a 46.0 ms p50 against 20.7 ms when
    // one pass took one core. Nothing reads the setting until a shard first
    // runs a model and nothing re-reads it after, so this is the only point at
    // which it can be written.
    let model_threads = machine::install_model_thread_width(cfg.storage.shards());
    tracing::info!(
        threads = model_threads,
        shards = cfg.storage.shards(),
        "model fan-out sized against the shard count"
    );

    // RLIMIT_MEMLOCK is a runtime property of the container. Glommio's
    // reactor reports its own refusal only as a dead executor thread, so an
    // operator seeing this process exit can act on the cause without inferring
    // it from a later shard-readiness failure.
    match machine::locked_memory_limit_bytes() {
        Some(limit) if limit < machine::MIN_LOCKED_MEMORY_BYTES => {
            tracing::error!(
                limit,
                minimum = machine::MIN_LOCKED_MEMORY_BYTES,
                "refusing to start: locked-memory limit is too low; each shard's io_uring reactor \
                 pins its \
                 submission and completion rings in locked memory, so no shard can start under the \
                 floor. Raise it with --ulimit memlock=-1 on docker run, ulimits: memlock: -1 in \
                 compose, LimitMEMLOCK=infinity in a systemd unit, or a memlock unlimited line in \
                 /etc/security/limits.conf"
            );
            return ExitCode::FAILURE;
        }
        Some(limit) => tracing::info!(
            limit,
            "locked-memory limit was read and clears the floor a shard reactor needs"
        ),
        None => {
            tracing::debug!(
                "locked-memory limit could not be read; startup therefore does not refuse on it"
            )
        }
    }

    // One reading of the memory ceiling, taken before anything derived from it
    // is installed, so every figure this boot resolves describes one machine
    // rather than two moments of a live sensor.
    let memory = machine::memory_reading();
    let available = memory.map(|reading| reading.bytes);
    let fd_soft_limit = machine::fd_soft_limit();
    // Every sizing value this process runs with, resolved from one reading of
    // the machine and the operator's overrides. The table carries
    // the page caches, lexical writer heaps, derivation budget and every
    // runtime's thread count, and each is installed before the first thing
    // that reads it: no database is opened, no writer built, no provider
    // called and no runtime started before this point.
    //
    // The whole table is logged and served at `GET /v1/bounds`, because a
    // sizing value nobody reports is one nobody can tell is wrong.
    let bounds = brain_core::bounds::resolve(
        &machine::probe(available, fd_soft_limit, cfg.storage.shards()),
        &cfg.bounds_overrides(),
    );
    // Every shard keeps two spaces resident with a segment handle each, so a
    // descriptor limit that cannot hold that refuses the boot here, before any
    // shard opens a file, rather than as space faults under load.
    if let Err(shortfall) = brain_core::bounds::check_descriptors(&bounds) {
        tracing::error!(
            fd_soft_limit = shortfall.fd_soft_limit,
            fd_soft_limit_sensed = bounds.fd_soft_limit.is_some(),
            fd_reserve = shortfall.fd_reserve,
            segment_handle_fd_share = shortfall.segment_handle_fd_share,
            shards = shortfall.shards,
            needed = shortfall.needed,
            "refusing to start: {shortfall}"
        );
        return ExitCode::FAILURE;
    }
    brain_core::deadline::install(cfg.server.request_deadline());
    if brain_core::bounds::install(bounds) {
        tracing::info!(
            cores = bounds.cores,
            available_memory_bytes = bounds.available_memory_bytes,
            derivation_share_bytes = bounds.derivation_share_bytes,
            memory_source = memory.map_or("unsensed", |reading| reading.source.as_str()),
            derivation_budget_bytes = bounds.derivation_budget_bytes,
            derivation_preparation_bytes = bounds.derivation_preparation_bytes,
            shards = bounds.shards,
            cores_per_shard = bounds.cores_per_shard,
            blocking_lanes_min = bounds.blocking_lanes_min,
            blocking_lanes_ceiling = bounds.blocking_lanes_ceiling,
            text_writers_per_shard = bounds.text_writers_per_shard,
            embed_passes_per_shard = bounds.embed_passes_per_shard,
            wal_batch_bytes = bounds.wal_batch_bytes,
            requests_per_shard = bounds.requests_per_shard,
            max_requests_in_flight = bounds.max_requests_in_flight,
            classifier_batch = bounds.classifier_batch,
            llm_fanout = bounds.llm_fanout,
            inflight_memories = bounds.inflight_memories,
            inflight_memories_ceiling = bounds.inflight_memories_ceiling,
            provider_transports_max = bounds.provider_transports_max,
            tenant_llm_calls = bounds.tenant_llm_calls,
            tenant_llm_budget_bytes = bounds.tenant_llm_budget_bytes,
            metadata_page_cache_bytes = bounds.metadata_page_cache_bytes,
            llm_page_cache_bytes = bounds.llm_page_cache_bytes,
            text_writer_heap_bytes = bounds.text_writer_heap_bytes,
            fd_soft_limit = bounds.fd_soft_limit,
            fd_reserve = bounds.fd_reserve,
            segment_handle_fd_share = bounds.segment_handle_fd_share,
            max_connections = bounds.max_connections,
            conn_worker_threads = bounds.conn_worker_threads,
            provider_worker_threads = bounds.provider_worker_threads,
            bridge_worker_threads = bounds.bridge_worker_threads,
            runtime_threads_total = bounds.runtime_threads_total,
            blocking_threads_total = bounds.blocking_threads_total,
            "sizing bounds resolved against this machine"
        );
        if let Some(asked) = cfg.shard.wal_batch_bytes {
            if asked != bounds.wal_batch_bytes as u64 {
                tracing::warn!(
                    requested_bytes = asked,
                    in_force_bytes = bounds.wal_batch_bytes,
                    requests_per_shard = bounds.requests_per_shard,
                    "shard.wal_batch_bytes was clamped: a shard dispatching fewer than two                      requests at once reproduces serial dispatch"
                );
            }
        }
    } else {
        tracing::warn!(
            in_force = ?brain_core::bounds::active(),
            "sizing bounds were already installed; this process is not sized against its machine"
        );
    }

    // Every consumer this boot sizes reserves its bytes against one budget
    // over the sensed ceiling, and a ceiling that cannot hold them refuses the
    // boot naming the consumer. The grants are held until the process exits.
    let bounds = brain_core::bounds::active();
    let boot_memory = match machine::reserve_boot_memory(available, bounds) {
        Ok(memory) => memory,
        Err(refusal) => {
            tracing::error!(
                consumer = refusal.consumer().as_str(),
                requested_bytes = refusal.requested(),
                available_bytes = refusal.available(),
                "refusing to start: this machine cannot hold the memory its sized consumers \
                 would reach"
            );
            return ExitCode::FAILURE;
        }
    };
    boot_memory.log_summary();

    // A batch inside the CPU embedder holds one of a shard's blocking lanes
    // for the whole forward pass, so how many batches a shard may have inside
    // the model at once is the width of that pool. brain-embed cannot see the
    // executor this process builds per shard, so it is told the figure the
    // sizing table resolved. After the install, because reading the table
    // first would settle it at its unconfigured default.
    if machine::configure_embed_passes(brain_core::bounds::active().embed_passes_per_shard) {
        tracing::info!(
            concurrent_passes = brain_core::bounds::active().embed_passes_per_shard,
            "embedding passes bounded by each shard's blocking pool"
        );
    } else {
        tracing::warn!(
            concurrent_passes = brain_embed::passes::max_concurrent_passes(),
            "embedding passes were already bounded; this process is not bounded by its \
             shards' blocking pool"
        );
    }

    #[cfg(target_os = "linux")]
    {
        if let Err(error) = admitted_layout.check_root() {
            tracing::error!(error = %error, "storage root changed before runtime admission");
            return ExitCode::FAILURE;
        }
        // Probe the embedding endpoint once at process startup and bind the
        // arena to the vector space it answered in. The same dispatcher Arc
        // and the same cue cache are cloned into each shard executor, so one
        // cache and one bound space serve every shard. A deployment whose
        // endpoint cannot be reached or whose space has moved fails to start
        // — the substrate has no honest fallback that still produces
        // meaningful recall results.
        // The cue cache holds one vector per namespace, credential and cued
        // text for the whole process, so it is sized by the memory budget's
        // embedding-cache grant undivided rather than a slice per shard.
        linux_main::run(cfg, &boot_memory, log_handle, config_path, boot_started)
    }

    #[cfg(not(target_os = "linux"))]
    {
        tracing::warn!(
            "non-Linux host: brain-server is a stub (Glommio + io_uring require Linux). \
             Config loaded; runtime not started."
        );
        tracing::info!("brain-server exiting cleanly");
        ExitCode::SUCCESS
    }
}

// ----------------------------------------------------------------------------
// Linux runtime: Tokio multi-thread + ConnectionListener.
// The listener accepts connections; the frame dispatcher routes to shards.
// ----------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod linux_main {

    struct CredentialBoot {
        access: Arc<crate::shard::credential_resolver::ShardCredentials>,
        checkpoints: Vec<Arc<brain_metadata::CheckpointDurability>>,
    }

    /// Load the key that opens tenant provider credentials, and the handle
    /// each shard publishes its own view of them into.
    ///
    /// A namespace's credentials live in that namespace's own directory, on
    /// the shard that holds it. The key that opens them is the deployment's
    /// and is held once, outside every namespace directory, so a copy of one
    /// directory carries ciphertext and nothing that opens it. It is
    /// generated into the data directory on a deployment's first boot, so a
    /// fresh install stores tenant provider keys sealed with no operator
    /// configuration.
    ///
    /// A failure here is fatal rather than degrading. This is how every
    /// namespace gets a serving credential, and a server that silently came
    /// up unable to hold one would accept registrations it could not persist.
    fn open_credential_store(cfg: &Config) -> Result<CredentialBoot, String> {
        let dir = &cfg.storage.data_dir;
        // An operator-supplied key keeps the sealing key off Brain's disk;
        // without one Brain generates and persists its own so a fresh install
        // needs no configuration.
        let ring = match cfg
            .llm
            .credentials
            .kek
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            Some(hex) => brain_crypto::from_supplied_hex(hex)
                .map_err(|e| format!("`[llm.credentials] kek` is not a valid sealing key: {e}"))?,
            None => brain_crypto::load_or_create(dir)
                .map_err(|e| format!("loading the LLM credential sealing key: {e}"))?,
        };

        // Every namespace's credential store, on every shard. Audited before
        // a shard opens one of them, so the files are free for the shard that
        // owns them.
        let shard_roots: Vec<_> = (0..cfg.storage.shards())
            .map(|shard_id| (dir.join(shard_id.to_string()), Arc::default()))
            .collect();

        // Credentials that none of the loaded keys can open are a restore
        // that carried the namespace directories without their sealing key.
        // Serving it would admit every write and fail derivation on all of
        // them, silently and permanently, so it stops here instead.
        let (total, openable) =
            brain_metadata::llm_credential::audit_openable_in(&shard_roots, &ring)
                .map_err(|e| format!("reading the tenant credential stores: {e}"))?;
        if total > 0 && openable == 0 {
            return Err(format!(
                "this deployment holds {total} tenant credential(s) and the loaded sealing \
                 key opens none of them. This is what a restore looks like when the backup \
                 carried the namespace directories without `llm_credential_kek`: Brain \
                 generated a fresh key, and every stored credential is now unreadable. \
                 Restore the original sealing key (or set `[llm.credentials] kek` to it), \
                 or delete the stores and have each namespace register again."
            ));
        }
        if openable < total {
            tracing::warn!(
                target: "brain_server::credentials",
                total,
                openable,
                "some stored LLM credentials do not open under the loaded sealing key; \
                 those namespaces will report their credential as unavailable",
            );
        }

        let extraction = &cfg.extractors.llm;
        let pool = brain_llm::ClientPool::for_bounds(brain_core::bounds::active())
            .with_extraction_settings(extraction.provider_settings().clone())
            .with_key_ceilings(cfg.llm.call_ceilings.clone())
            .with_embed_request_limits(cfg.llm.embed_request_limits.clone());
        extraction.log_provider_summary();
        for (endpoint, model, limits) in cfg.llm.embed_request_limits.entries() {
            tracing::info!(
                endpoint,
                model,
                inputs = limits.inputs.map(std::num::NonZeroUsize::get),
                tokens = limits.tokens.map(std::num::NonZeroU64::get),
                "embedding request limits configured"
            );
        }
        for (endpoint, model, calls) in cfg.llm.call_ceilings.entries() {
            tracing::info!(
                endpoint,
                model,
                calls = calls.get(),
                "provider key call ceiling configured"
            );
        }
        Ok(CredentialBoot {
            access: Arc::new(
                crate::shard::credential_resolver::ShardCredentials::with_provider_pool(
                    Arc::new(ring),
                    Arc::new(pool),
                ),
            ),
            checkpoints: shard_roots
                .into_iter()
                .map(|(_, checkpoint)| checkpoint)
                .collect(),
        })
    }
    use std::collections::HashMap;
    use std::process::ExitCode;
    use std::sync::Arc;
    use std::time::Instant;

    use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};

    use super::config::{Config, LiveConfig};
    use crate::bootstrap::signals::{self, BootPhase, BootProgress};
    use crate::bootstrap::{DependencyActivation, DependencyError, PendingDependencies};
    use crate::connection::{ConnectionLimits, ConnectionListener, Topology};
    use crate::routing::RoutingTable;
    use crate::shard::{spawn_shard, ShardDeps, ShardHandle, ShardJoiner, ShardSpawnConfig};

    /// The embedder this deployment configured, and the vector space it is
    /// bound to.
    pub struct BoundEmbedder {
        /// What every shard embeds through: the operator's endpoint behind the
        /// gate.
        pub dispatcher: Arc<dyn brain_embed::Dispatcher>,
        vector_space: brain_llm::VectorSpaceIdentity,
    }

    impl BoundEmbedder {
        fn identity(&self) -> &brain_llm::VectorSpaceIdentity {
            &self.vector_space
        }
    }

    /// Errors surfaced by [`build_dispatcher`]. Each is a local fact a boot
    /// refuses on; nothing the endpoint answers is among them, because the
    /// endpoint is asked only after the boot, by the
    /// [`crate::vector_space::VectorSpaceProbe`].
    #[derive(Debug)]
    pub enum EmbedderInitError {
        /// The hosted embedder's key could not be read from the source the
        /// config names. Carries the refusal, which names the entry and the
        /// variable or the path, and never what was read from it.
        MissingApiKey(String),
        /// The selected registry entry does not describe a servable endpoint.
        Endpoint(String),
        /// This endpoint's key is bound to another host.
        Binding(String),
        /// The recorded vector space could not be read.
        Record(crate::vector_space::RecordError),
    }

    impl std::error::Error for EmbedderInitError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            match self {
                Self::Record(error) => Some(error),
                _ => None,
            }
        }
    }

    impl std::fmt::Display for EmbedderInitError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::MissingApiKey(e) => write!(f, "read the embedding provider key: {e}"),
                Self::Endpoint(e) => write!(f, "{e}"),
                Self::Binding(e) => write!(f, "{e}"),
                Self::Record(e) => write!(f, "{e}"),
            }
        }
    }

    /// Build the embedder this deployment configured, and the probe that
    /// verifies its vector space. Every shard reaches the embedder through the
    /// process's cue cache, scoped to the caller's namespace.
    fn build_dispatcher(
        cfg: &super::config::EmbedderConfig,
        statement_width: u16,
        data_dir: &std::path::Path,
    ) -> Result<(BoundEmbedder, crate::vector_space::VectorSpaceProbe), EmbedderInitError> {
        let super::config::EmbedderConfig::Openai(openai) = cfg;
        let endpoint = openai
            .endpoint(brain_llm::egress::global())
            .map_err(|e| EmbedderInitError::Endpoint(e.to_string()))?;
        let transport: Arc<dyn brain_llm::EmbedTransport> =
            Arc::new(brain_llm::ReqwestTransport::new(
                brain_llm::Provider::OpenAi.name(),
                brain_llm::OpenAiEmbeddings::AUTH,
            ));
        build_api_dispatcher(
            openai,
            endpoint,
            statement_width,
            data_dir,
            transport,
            crate::vector_space::ProbeBackoff::DEFAULT,
        )
    }

    /// The hosted path over a supplied transport.
    ///
    /// Local work only: the key, its host pairing and the recorded vector
    /// space. No request is sent. The space's name is the recorded one, or on
    /// a first boot the one the configuration declares, so the arena binds
    /// the same sixteen bytes before and after the probe answers. The gate
    /// starts pending; the returned probe settles it.
    ///
    /// The transport [`build_dispatcher`] installs is the production one; a
    /// test supplies its own, so the key binding and the probe can be driven
    /// without a socket and without a provider account.
    fn build_api_dispatcher(
        openai: &super::config::OpenaiEmbedderConfig,
        endpoint: brain_llm::EmbedEndpoint,
        statement_width: u16,
        data_dir: &std::path::Path,
        transport: Arc<dyn brain_llm::EmbedTransport>,
        backoff: crate::vector_space::ProbeBackoff,
    ) -> Result<(BoundEmbedder, crate::vector_space::VectorSpaceProbe), EmbedderInitError> {
        let api_key = openai
            .resolve_key()
            .map_err(|e| EmbedderInitError::MissingApiKey(e.to_string()))?;
        if api_key.is_empty() {
            return Err(EmbedderInitError::MissingApiKey(
                "the configured source yielded an empty key".to_owned(),
            ));
        }

        // Before the key leaves this process: the host it is about to be sent
        // to must be the host it was last sent to, or a host the operator
        // supplied a new key for.
        crate::embed_binding::bind(data_dir, endpoint.name(), endpoint.base_url(), &api_key)
            .map_err(|e| EmbedderInitError::Binding(e.to_string()))?;

        let recorded = crate::vector_space::VectorSpaceRecord::read(data_dir)
            .map_err(EmbedderInitError::Record)?;
        let vector_space = recorded.as_ref().map_or_else(
            || brain_llm::VectorSpaceIdentity::declared(endpoint.model(), endpoint.dimensions()),
            |record| record.identity().clone(),
        );

        let to_client = |endpoint: brain_llm::EmbedEndpoint| {
            brain_llm::OpenAiEmbeddings::new(endpoint, api_key.clone()).ok_or_else(|| {
                EmbedderInitError::MissingApiKey(
                    "the configured source yielded an empty key".to_owned(),
                )
            })
        };
        let embedding = to_client(endpoint.clone())?;
        let probing = to_client(endpoint)?;

        let (window, request_limits) = brain_llm::providers::pool::embed_key(
            embedding.endpoint().base_url(),
            &api_key,
            embedding.endpoint().model(),
            brain_llm::OPENAI_REQUEST_LIMITS,
        );
        let embedding = embedding.with_request_limits(request_limits);
        let gate = Arc::new(brain_embed::EmbedderGate::pending());
        let api =
            brain_llm::ApiDispatcher::with_transport(embedding, transport.clone(), &vector_space)
                .with_shared_admission(window);
        let dispatcher: Arc<dyn brain_embed::Dispatcher> = Arc::new(
            brain_embed::GatedDispatcher::new(Arc::new(api), gate.clone()),
        );
        let probe = crate::vector_space::VectorSpaceProbe::new(
            probing,
            transport,
            data_dir.to_path_buf(),
            vector_space.clone(),
            recorded,
            statement_width,
            gate,
            backoff,
        );
        Ok((
            BoundEmbedder {
                dispatcher,
                vector_space,
            },
            probe,
        ))
    }

    pub fn run(
        cfg: Config,
        boot_memory: &crate::machine::BootMemory,
        log_handle: crate::logging::LoggingHandle,
        config_path: std::path::PathBuf,
        boot_started: std::time::Instant,
    ) -> ExitCode {
        let live_config = match LiveConfig::new(config_path, &cfg, log_handle.clone()) {
            Ok(controller) => Arc::new(controller),
            Err(error) => {
                tracing::error!(%error, "invalid live configuration");
                return ExitCode::FAILURE;
            }
        };
        let recent_errors = log_handle.recent_errors();
        if let Err(error) = recent_errors.configure(cfg.storage.shards()) {
            tracing::error!(%error, "failed to initialize shard error histories");
            return ExitCode::FAILURE;
        }
        // One cue cache for the whole process, striped so the shards cueing
        // at once mostly take different locks.
        let embed_cache = boot_memory.granted(brain_core::CacheConsumer::EmbeddingCache);
        let cue_cache = match brain_embed::CueCache::for_shards(embed_cache, cfg.storage.shards()) {
            Ok(cache) => Arc::new(cache),
            Err(error) => {
                tracing::error!(%error, "refusing to start: the embedding cue cache has no key");
                return ExitCode::FAILURE;
            }
        };
        tracing::info!(
            cache_bytes = embed_cache,
            entries = cue_cache.capacity_entries(),
            stripes = cue_cache.stripe_count(),
            "embedding cue cache sized against this machine"
        );
        // Every client request is framed, decrypted and dispatched on this
        // runtime, so it is the one tier on the path of all traffic and the
        // first the resolved table spends the cores the shard executors left
        // on. Unsized it takes one worker per core, beside a shard executor
        // already claiming each of them.
        let conn_worker_threads = brain_core::bounds::active().conn_worker_threads;
        let runtime = match tokio::runtime::Builder::new_multi_thread()
            .worker_threads(conn_worker_threads)
            .enable_all()
            .thread_name("brain-conn")
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                tracing::error!(error = %e, "failed to build Tokio runtime");
                return ExitCode::FAILURE;
            }
        };
        let progress = Arc::new(BootProgress::new());
        let shutdown = signals::install(runtime.handle(), progress.clone());
        tracing::info!(
            worker_threads = conn_worker_threads,
            shards = cfg.storage.shards(),
            "connection runtime sized against the cores the shards left"
        );

        if let Err(error) = brain_llm::egress::configure_http(cfg.llm.pool_idle_timeout_secs) {
            tracing::error!(dependency = "provider_http", %error, "refusing to start");
            runtime.shutdown_background();
            return ExitCode::FAILURE;
        }
        BootMemory::record("before_models");
        let tuning = cfg.extraction.worker.clone();
        let memory_ceiling = boot_memory.memory_ceiling();
        let extraction_worker_metrics =
            Arc::new(crate::extraction_worker_client::ExtractionWorkerMetrics::new());
        let metrics = extraction_worker_metrics.clone();
        let classifier_runtime = runtime.handle().clone();
        let classifier_data_dir = cfg.storage.data_dir.clone();
        let shards = cfg.storage.shards();
        let embedder_config = cfg.embedder.clone();
        let statement_width = cfg.statement_vectors.width;
        let data_dir = cfg.storage.data_dir.clone();
        let pending = PendingDependencies::start(
            runtime.handle(),
            async move {
                // The probe runs beside the rest of boot and is never awaited
                // by it: until it settles, the gate holds embeds back.
                let (embedder, probe) =
                    build_dispatcher(&embedder_config, statement_width, &data_dir)?;
                tokio::spawn(probe.run());
                Ok::<_, EmbedderInitError>(embedder)
            },
            move || {
                build_classifier(
                    tuning,
                    &classifier_data_dir,
                    shards,
                    memory_ceiling,
                    metrics,
                    &classifier_runtime,
                )
            },
        );
        let tls = match build_tls(&cfg) {
            Ok(config) => config,
            Err(rc) => {
                drop(pending);
                runtime.shutdown_background();
                return rc;
            }
        };

        let models = runtime.block_on(pending.resolve(shutdown.signal()));
        let (embedder, classifier) = match models {
            DependencyActivation::Ready {
                embedder,
                classifier,
            } if !shutdown.is_requested() => (embedder, classifier),
            DependencyActivation::Ready { .. } | DependencyActivation::Cancelled => {
                runtime.shutdown_background();
                log_stopped(shutdown.started_at(), progress.current());
                return ExitCode::SUCCESS;
            }
            DependencyActivation::Failed(error) => {
                match error {
                    DependencyError::Embedder(error) => {
                        eprintln!("error: failed to initialise embedder: {error}");
                        eprintln!(
                            "brain-server embeds through one OpenAI-compatible endpoint, declared \
                             in `[embedder]`:"
                        );
                        eprintln!("  kind     = \"openai\"");
                        eprintln!("  base_url = \"https://api.openai.com/v1\"");
                        eprintln!("  model    = \"text-embedding-3-small\"");
                        eprintln!("  key_env  = \"BRAIN_EMBED_OPENAI_KEY\"   # or key_file");
                    }
                    DependencyError::Classifier(error) => {
                        tracing::error!(dependency = "classifier", error = %error, "refusing to start");
                    }
                    DependencyError::Task { dependency, source } => {
                        tracing::error!(
                            error = %source,
                            failure = dependency.task_failure(),
                            "refusing to start"
                        );
                    }
                }
                runtime.shutdown_background();
                return ExitCode::FAILURE;
            }
        };

        // The key that opens tenant provider credentials. Loaded, and every
        // namespace's store audited against it, before any shard spawns, so a
        // deployment that cannot open what it holds stops here with a reason
        // rather than per write later.
        BootMemory::record("models_ready");
        progress.enter(BootPhase::Storage);
        let credentials = match open_credential_store(&cfg) {
            Ok(c) => c,
            Err(detail) => {
                tracing::error!(detail = %detail, "refusing to start");
                return ExitCode::FAILURE;
            }
        };

        // This deployment's key material, shared by every shard. Opened
        // before any shard spawns for the same reason the credential store
        // is: a keystore that is configured and will not open means a
        // rollback, an unreachable destruction-log replica or a key the ring
        // cannot unwrap, and the server stops here with the reason rather
        // than per write later.
        let key_sources = match open_key_sources(&cfg) {
            Ok(k) => k,
            Err(detail) => {
                tracing::error!(detail = %detail, "refusing to start");
                return ExitCode::FAILURE;
            }
        };
        if shutdown.is_requested() {
            log_stopped(shutdown.started_at(), progress.current());
            return ExitCode::SUCCESS;
        }

        // Spawn one Glommio shard per `cfg.storage.shard_count`,
        // then build a `Topology` (shards + `RoutingTable` + `ServerCapabilities`)
        // and feed it into the `ConnectionListener`.
        BootMemory::record("storage_ready");
        progress.enter(BootPhase::Shards);
        let deps = ShardDeps::new(
            embedder.dispatcher.clone(),
            cue_cache,
            Some(embedder.identity().clone()),
            Some(credentials.access),
            key_sources.clone().map(|sources| {
                sources as Arc<dyn brain_planner::executor::context::NamespaceKeySources>
            }),
            classifier,
        );
        let tracing_cfg = &cfg.monitoring.tracing;
        let sample_ppm = match tracing_cfg.sampler.as_str() {
            "always_on" => 1_000_000,
            // protocol-token: config source or trace sampler config value
            "ratio" | "parent_based" => {
                (tracing_cfg.sample_ratio.clamp(0.0, 1.0) * 1_000_000.0) as u32
            }
            _ => 0,
        };
        let telemetry_switches = Arc::new(brain_telemetry::TelemetrySwitches::new(
            true,
            tracing_cfg.enabled,
            sample_ppm,
            1_000_000,
        ));
        let boot_nonce = crate::shard::BootNonce::from_clock();
        let spawn_cfg = match ShardSpawnConfig::from_config(&cfg, deps) {
            Ok(spawn_cfg) => spawn_cfg,
            Err(error) => {
                tracing::error!(error = %error, "invalid shard spawn configuration");
                return ExitCode::FAILURE;
            }
        }
        .with_boot_nonce(boot_nonce)
        .with_telemetry_switches(telemetry_switches.clone())
        .with_live_worker_intervals(live_config.worker_intervals())
        .with_generation_custody(key_sources.clone());
        let (shards, joiners) =
            match spawn_shards(&cfg, spawn_cfg, boot_memory, credentials.checkpoints) {
                Ok(pair) => pair,
                Err(rc) => return rc,
            };
        let shards = Arc::new(shards);
        if shutdown.is_requested() {
            let shard_rc = crate::shutdown::graceful_shutdown_shards(
                shards,
                joiners,
                crate::shutdown::DEFAULT_SHARD_DRAIN_BUDGET,
            );
            log_stopped(shutdown.started_at(), progress.current());
            return shard_rc;
        }
        BootMemory::record("shards_ready");
        progress.enter(BootPhase::Listeners);

        // Publish the routing table via `ArcSwap` so a
        // future admin RPC can hot-reload it without restarting
        // connections.
        let routing = match RoutingTable::new(cfg.storage.shards() as u16, HashMap::new()) {
            Ok(t) => Arc::new(arc_swap::ArcSwap::from_pointee(t)),
            Err(e) => {
                tracing::error!(error = %e, "RoutingTable construction failed");
                return ExitCode::FAILURE;
            }
        };

        // Mandatory key auth. The store lives in its own redb file under
        // the configured data dir. Every data-plane connection must present
        // a valid, resolvable, non-revoked key; identity (namespace, space,
        // permissions) is derived entirely from it. Keys are minted via the
        // admin HTTP listener — there is no permissive / anonymous mode.
        let auth_store_path = cfg.storage.data_dir.join("api_keys.redb");
        let auth_store = match crate::auth::AuthStore::open(&auth_store_path) {
            Ok(s) => Arc::new(s),
            Err(e) => {
                tracing::error!(
                    error = %e,
                    path = %auth_store_path.display(),
                    "failed to open API-key store",
                );
                return ExitCode::FAILURE;
            }
        };
        tracing::info!(
            path = %auth_store_path.display(),
            "API-key scope store opened (auth is mandatory)",
        );

        // WELCOME carries one stream budget and the connection layer enforces
        // two: in-flight op dispatch and live subscriptions. The smaller is
        // what the server can honour whatever mix of streams a client opens,
        // so that is what is advertised — a client is never refused a stream
        // the handshake promised it.
        let limits = ConnectionLimits::for_bounds(brain_core::bounds::active());
        let mut caps =
            ServerCapabilities::streaming_only(crate::NAME.to_owned(), vec![AuthMethod::Token]);
        caps.server_features.max_concurrent_streams = limits
            .max_concurrent_requests
            .min(limits.max_concurrent_subscriptions);
        tracing::info!(
            advertised_streams = caps.server_features.max_concurrent_streams,
            max_concurrent_requests = limits.max_concurrent_requests,
            max_concurrent_subscriptions = limits.max_concurrent_subscriptions,
            "per-connection stream budgets resolved"
        );
        let server_caps = Arc::new(caps);

        // Keep an extra `Arc<Vec<ShardHandle>>` clone outside the
        // runtime so `graceful_shutdown_shards` can
        // drop it (and thereby close every shard's request channel)
        // after the connection + admin servers have exited.
        let shards_for_drain = shards.clone();

        let request_metrics = Arc::new(
            crate::metrics::request::RequestMetrics::new()
                .with_extraction_worker(extraction_worker_metrics),
        );

        let topology = Topology {
            boot_nonce,
            connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            shards,
            routing,
            server_caps,
            request_metrics: request_metrics.clone(),
            auth_store,
        };

        let shutdown = &shutdown;
        let (rc, stopped_phase) = runtime.block_on(async move {
            // Attach the OpenTelemetry exporter now that we're inside the
            // Tokio runtime — its OTLP batch processor spawns a background
            // task here. Held for the whole serving block so buffered spans
            // flush when it drops at shutdown.
            let _otel_provider = log_handle.attach_otel(&cfg.monitoring.tracing);

            let signal = shutdown.signal();

            #[cfg(feature = "telemetry")]
            let _trace_export = tokio::spawn(tracing::Instrument::in_current_span(
                crate::export_request_traces(
                    topology.shards.clone(),
                    cfg.monitoring.tracing.clone(),
                    signal.clone(),
                ),
            ));

            let connection_metrics = Arc::new(crate::connection::ConnectionMetrics::default());

            // Two HTTP listeners (see `crates/brain-server/src/admin/mod.rs`
            // module docs):
            //   - public → `/healthz` + `/readyz` + `/metrics`, on
            //     `metrics_addr`
            //   - admin  → `/v1/*`, on `admin_addr`
            // Both share the same ShutdownSignal so a single ctrl-c brings
            // them down together.
            let admin_state = Arc::new(
                crate::admin::AdminState::new(
                    topology.shards.clone(),
                    connection_metrics.clone(),
                    Arc::new(cfg.clone()),
                    request_metrics.clone(),
                    topology.auth_store.clone(),
                    key_sources.clone(),
                )
                .with_recent_errors(recent_errors)
                .with_live_config(live_config)
                .with_telemetry_switches(telemetry_switches),
            );

            let public = crate::admin::AdminServer::public(
                cfg.server.metrics_addr,
                admin_state.clone(),
                signal.clone(),
            );
            if shutdown.is_requested() {
                return (ExitCode::SUCCESS, Some(progress.current()));
            }
            let (metrics_addr, public_handle) = match public.bind().await {
                Ok(bound) => {
                    let addr = bound.local_addr();
                    tracing::info!(role = "metrics", %addr, tls = false, "listener bound");
                    (addr, tokio::spawn(async move { bound.serve().await }))
                }
                Err(e) => {
                    tracing::error!(error = %e, "failed to bind metrics server");
                    return (ExitCode::FAILURE, None);
                }
            };

            let admin = crate::admin::AdminServer::admin(
                cfg.server.admin_addr,
                admin_state,
                signal.clone(),
            );
            let (admin_addr, admin_handle) = match admin.bind().await {
                Ok(bound) => {
                    let addr = bound.local_addr();
                    tracing::info!(role = "admin", %addr, tls = false, "listener bound");
                    (addr, tokio::spawn(async move { bound.serve().await }))
                }
                Err(e) => {
                    tracing::error!(error = %e, "failed to bind admin server");
                    return (ExitCode::FAILURE, None);
                }
            };

            let data_tls = tls.is_some();
            let listener = ConnectionListener::new(
                cfg.server.listen_addr,
                tls,
                topology,
                connection_metrics.clone(),
                limits,
                signal,
            )
            .with_loopback_confidential(cfg.server.loopback_confidential);
            let bound = match listener.bind() {
                Ok(b) => b,
                Err(e) => {
                    tracing::error!(error = %e, "failed to bind connection listener");
                    return (ExitCode::FAILURE, None);
                }
            };
            let data_addr = bound.local_addr();
            tracing::info!(role = "data", addr = %data_addr, tls = data_tls, "listener bound");

            // Spawn the listener as a JoinHandle so we
            // can `await` it deterministically, then drain the admin
            // server with a bounded budget. Both servers observe the
            // same `ShutdownSignal` clone, so a single SIGINT/SIGTERM
            // brings them both down.
            let listener_handle = tokio::spawn(async move { bound.serve().await });

            if !shutdown.is_requested() {
                progress.enter(BootPhase::Serving);
                tracing::info!(
                    commit = super::GIT_COMMIT,
                    shards = cfg.storage.shards(),
                    %data_addr,
                    %metrics_addr,
                    %admin_addr,
                    boot_ms = boot_started.elapsed().as_millis() as u64,
                    "brain-server ready"
                );
            }

            let listener_result = listener_handle.await;
            // Without a signal, shutdown timing starts when the data listener ends.
            let _ = shutdown.started_at();
            let serve_rc = match listener_result {
                Ok(Ok(addr)) => {
                    tracing::debug!(addr = %addr, "connection listener drained");
                    ExitCode::SUCCESS
                }
                Ok(Err(e)) => {
                    tracing::error!(error = %e, "connection listener failed");
                    ExitCode::FAILURE
                }
                Err(e) => {
                    tracing::error!(error = %e, "connection listener task panicked");
                    ExitCode::FAILURE
                }
            };

            // Bounded wait for both HTTP listeners to observe the same
            // signal and exit. 2s is generous — the accept loop's
            // shutdown arm resolves immediately.
            let admin_rc = drain_http_listener(
                "admin server",
                admin_handle,
                std::time::Duration::from_secs(2),
            )
            .await;
            let public_rc = drain_http_listener(
                "metrics server",
                public_handle,
                std::time::Duration::from_secs(2),
            )
            .await;

            let rc = [serve_rc, admin_rc, public_rc]
                .into_iter()
                .find(|rc| *rc != ExitCode::SUCCESS)
                .unwrap_or(ExitCode::SUCCESS);
            (rc, Some(progress.current()))
        });

        // Outside the Tokio runtime: close every shard's
        // request channel, then join each `ShardJoiner` with a per-
        // shard timeout.
        let shard_rc = crate::shutdown::graceful_shutdown_shards(
            shards_for_drain,
            joiners,
            crate::shutdown::DEFAULT_SHARD_DRAIN_BUDGET,
        );

        if let Some(phase) = stopped_phase {
            log_stopped(shutdown.started_at(), phase);
        }

        if rc == ExitCode::SUCCESS {
            shard_rc
        } else {
            rc
        }
    }

    fn log_stopped(started: Instant, phase: BootPhase) {
        tracing::info!(
            shutdown_ms = started.elapsed().as_millis() as u64,
            phase = phase.as_str(),
            "brain-server stopped"
        );
    }

    /// Spawn one shard per `cfg.storage.shard_count`. Returns the
    /// cloneable `Vec<ShardHandle>` for the listener + the `Vec<ShardJoiner>`
    /// to await on shutdown.
    /// Open this deployment's key material.
    ///
    /// Shared by every shard: a space key is one answer per `(namespace,
    /// space)` and every shard that touches that space must unwrap the same
    /// one. The destruction log's write-once replica is shared for the same
    /// reason — one keystore chain per deployment, under one custody.
    ///
    /// Because it is shared, it addresses a namespace by NAME. The interned
    /// `NamespaceId` is allocated by one shard's registry and starts again at
    /// `1` in every other shard, so it names a different tenant on each.
    ///
    /// `None` is the **no key material** state. It is not a failure to start:
    /// memories, statements and recall all work without the entity graph, so
    /// a deployment that has not configured a keystore serves what it can and
    /// refuses the rest, naming the cause here at boot and again at every
    /// shard. A keystore that IS configured and will not open is fatal: it
    /// means a rollback, an unreachable replica or a key the ring cannot
    /// unwrap, and serving past any of those is what §9a's open rule exists
    /// to prevent.
    fn open_key_sources(
        cfg: &Config,
    ) -> Result<Option<Arc<crate::shard::keys::KeystoreKeySources>>, String> {
        match crate::shard::keys::open(
            &cfg.keystore,
            &cfg.storage.data_dir,
            cfg.llm.credentials.kek.as_deref(),
        ) {
            Ok(sources) => Ok(Some(Arc::new(sources))),
            Err(crate::shard::keys::KeystoreSourceError::NotConfigured) => {
                tracing::error!(
                    target: "brain_server::keys",
                    "no key material is configured: this deployment provisions no space, \
                     mints no key and serves no entity graph. Memories, statements and \
                     recall are unaffected. Set [keystore] dir and [keystore] replica_dir.",
                );
                Ok(None)
            }
            Err(e) => Err(e.to_string()),
        }
    }

    struct BootMemory {
        rss_kib: u64,
        hwm_kib: u64,
    }

    impl BootMemory {
        fn read() -> Option<Self> {
            let status = std::fs::read_to_string("/proc/self/status").ok()?;
            let field = |name: &str| {
                let value = status.lines().find_map(|line| line.strip_prefix(name))?;
                value.split_whitespace().next()?.parse::<u64>().ok()
            };
            Some(Self {
                rss_kib: field("VmRSS:")?,
                hwm_kib: field("VmHWM:")?,
            })
        }

        fn record(phase: &'static str) {
            if !tracing::enabled!(tracing::Level::DEBUG) {
                return;
            }
            if let Some(sample) = Self::read() {
                tracing::debug!(
                    phase,
                    rss_kib = sample.rss_kib,
                    hwm_kib = sample.hwm_kib,
                    "boot process memory"
                );
            }
        }
    }

    fn build_classifier(
        tuning: crate::config::ExtractionWorkerConfig,
        data_dir: &std::path::Path,
        shards: usize,
        memory_ceiling: Option<u64>,
        metrics: Arc<crate::extraction_worker_client::ExtractionWorkerMetrics>,
        runtime: &tokio::runtime::Handle,
    ) -> std::io::Result<crate::shard::ShardClassifier> {
        if tuning.mode == crate::config::ExtractionWorkerMode::Disabled {
            return Ok(crate::shard::ShardClassifier::default());
        }
        // Each shard may keep its share of the worker's in-flight batch
        // capacity waiting, so the worker can fill a batch from every shard.
        let lanes = (tuning.batch_max.get() * tuning.max_inflight_batches.get())
            .div_ceil(shards.max(1))
            .max(1);
        let model = crate::extraction_worker_client::ExtractionWorkerClient::new(
            tuning,
            data_dir,
            shards,
            memory_ceiling,
            metrics,
            runtime,
        )?;
        Ok(crate::shard::ShardClassifier::new(
            brain_extractors::ClassifierConfig::default(),
            Arc::new(model),
        )
        .with_lanes(lanes))
    }

    fn spawn_shards(
        cfg: &Config,
        spawn_cfg: ShardSpawnConfig,
        boot_memory: &crate::machine::BootMemory,
        checkpoints: Vec<Arc<brain_metadata::CheckpointDurability>>,
    ) -> Result<(Vec<ShardHandle>, Vec<ShardJoiner>), ExitCode> {
        let shard_count = checkpoints.len();
        let machine = brain_core::bounds::active();
        let statement_vectors =
            crate::config::StatementVectorDeployment::resolve(&cfg.statement_vectors, machine);
        statement_vectors.log_boot();
        cfg.memory.log_boot();
        let base_resident: Vec<Arc<dyn brain_metadata::ResidentStatementIndexMaintainer>> =
            Vec::new();
        let max_resident = brain_core::bounds::space_registry_bounds(
            machine,
            crate::shard::requests_in_flight_for(&spawn_cfg),
        )
        .max_resident();
        let configs: Vec<ShardSpawnConfig> = checkpoints
            .into_iter()
            .map(|checkpoint| {
                spawn_cfg
                    .clone()
                    .with_checkpoint_registry(checkpoint)
                    .with_statement_vector_deployment(
                        &statement_vectors,
                        Vec::new(),
                        base_resident.clone(),
                        cfg.hnsw.pending_capacity.get(),
                        max_resident,
                    )
            })
            .collect();

        std::thread::scope(|scope| {
            let initializers: Vec<_> = configs
                .into_iter()
                .enumerate()
                .map(|(shard_id, spawn_cfg)| {
                    let spawn_cfg = spawn_cfg.with_runtime_memory(boot_memory, shard_id);
                    std::thread::Builder::new()
                        .name(format!("brain-shard-init-{shard_id}"))
                        .spawn_scoped(scope, move || spawn_shard(shard_id as u16, spawn_cfg))
                })
                .collect();

            let mut handles = Vec::with_capacity(shard_count);
            let mut joiners = Vec::with_capacity(shard_count);
            let mut failed = false;
            for (shard_id, initializer) in initializers.into_iter().enumerate() {
                let result = initializer
                    .map_err(|error| crate::shard::ShardError::Spawn(error.to_string()))
                    .and_then(|thread| {
                        thread.join().unwrap_or_else(|_| {
                            Err(crate::shard::ShardError::Spawn(
                                "shard initializer panicked".to_string(),
                            ))
                        })
                    });
                match result {
                    Ok((handle, joiner)) => {
                        handles.push(handle);
                        joiners.push(joiner);
                    }
                    Err(e) => {
                        tracing::error!(shard_id, error = %e, "failed to spawn shard");
                        failed = true;
                    }
                }
            }
            if failed {
                let _ = crate::shutdown::graceful_shutdown_shards(
                    Arc::new(handles),
                    joiners,
                    crate::shutdown::DEFAULT_SHARD_DRAIN_BUDGET,
                );
                return Err(ExitCode::FAILURE);
            }
            Ok((handles, joiners))
        })
    }

    /// Bounded drain helper for one HTTP listener task. `label` is
    /// the human-facing name used in error logs (e.g. "admin server"
    /// vs "metrics server"). Returns the appropriate `ExitCode`.
    async fn drain_http_listener(
        label: &'static str,
        handle: tokio::task::JoinHandle<std::io::Result<std::net::SocketAddr>>,
        budget: std::time::Duration,
    ) -> ExitCode {
        match tokio::time::timeout(budget, handle).await {
            Ok(Ok(Ok(_))) => ExitCode::SUCCESS,
            Ok(Ok(Err(e))) => {
                tracing::error!(error = %e, "{label} failed");
                ExitCode::FAILURE
            }
            Ok(Err(e)) => {
                tracing::error!(error = %e, "{label} task panicked");
                ExitCode::FAILURE
            }
            Err(_) => {
                tracing::error!("{label} drain timed out");
                ExitCode::FAILURE
            }
        }
    }

    fn build_tls(
        cfg: &Config,
    ) -> Result<Option<std::sync::Arc<tokio_rustls::rustls::ServerConfig>>, ExitCode> {
        if !cfg.server.tls.enabled {
            // A cleartext listener protects nothing that leaves the host:
            // the API key a client presents at AUTH, and every memory it
            // then reads or writes, cross the network readable. A loopback
            // listener has no such hop.
            if !cfg.server.listen_addr.ip().is_loopback() {
                tracing::warn!(
                    listen_addr = %cfg.server.listen_addr,
                    "data plane is cleartext on a non-loopback address: API keys and memory \
                     contents cross the network unprotected. Set server.tls.enabled with \
                     server.tls.cert and server.tls.key, or terminate TLS in front of this \
                     listener."
                );
            }
            return Ok(None);
        }
        let cert = match cfg.server.tls.cert.as_ref() {
            Some(p) => p,
            None => {
                tracing::error!("server.tls.enabled = true but server.tls.cert is unset");
                return Err(ExitCode::FAILURE);
            }
        };
        let key = match cfg.server.tls.key.as_ref() {
            Some(p) => p,
            None => {
                tracing::error!("server.tls.enabled = true but server.tls.key is unset");
                return Err(ExitCode::FAILURE);
            }
        };
        match crate::tls::load_server_tls_config(cert, key) {
            Ok(cfg) => Ok(Some(cfg)),
            Err(e) => {
                tracing::error!(error = %e, "TLS config load failed");
                Err(ExitCode::FAILURE)
            }
        }
    }

    #[cfg(test)]
    mod embedder_tests {
        use super::*;
        use base64::Engine as _;
        use brain_llm::embedding::transport::{
            EmbedHttpFuture, EmbedHttpRequest, EmbedHttpResponse,
        };
        use std::sync::Mutex;

        const BASE_URL: &str = "https://api.betterrate.staging.scalerailabs.com/v1";

        /// Every runtime this process starts is built at a width the resolved
        /// table carries, and the tiers together satisfy the invariant the
        /// install refuses to start on.
        #[test]
        fn every_runtime_tier_is_sized_by_the_resolved_table() {
            let bounds = brain_core::bounds::active();
            assert!(bounds.conn_worker_threads >= brain_core::bounds::MIN_RUNTIME_THREADS_PER_TIER);
            assert!(
                bounds.provider_worker_threads >= brain_core::bounds::MIN_RUNTIME_THREADS_PER_TIER
            );
            assert!(
                bounds.bridge_worker_threads >= brain_core::bounds::MIN_RUNTIME_THREADS_PER_TIER
            );
            assert_eq!(
                bounds.runtime_threads_total,
                bounds.shards
                    + bounds.conn_worker_threads
                    + bounds.provider_worker_threads
                    + bounds.bridge_worker_threads
            );
            brain_core::bounds::check(bounds).expect("the tiers this host resolves are consistent");
        }

        /// Answers the probe from a script. No socket is opened and no
        /// provider is contacted.
        struct ScriptedTransport {
            answers: Mutex<
                std::collections::VecDeque<Result<EmbedHttpResponse, brain_embed::EmbedError>>,
            >,
            calls: Mutex<usize>,
            /// While set, every request waits: a slow endpoint.
            held: std::sync::atomic::AtomicBool,
        }

        impl ScriptedTransport {
            fn new(answers: Vec<Result<EmbedHttpResponse, brain_embed::EmbedError>>) -> Arc<Self> {
                Arc::new(Self {
                    answers: Mutex::new(answers.into()),
                    calls: Mutex::new(0),
                    held: std::sync::atomic::AtomicBool::new(false),
                })
            }

            fn hold(&self) {
                self.held.store(true, std::sync::atomic::Ordering::SeqCst);
            }

            fn release(&self) {
                self.held.store(false, std::sync::atomic::Ordering::SeqCst);
            }

            /// An endpoint that answers the full-width and statement-width probes consistently.
            fn stable(lanes: usize) -> Arc<Self> {
                Self::stable_at(lanes, 0)
            }

            /// A stable endpoint whose rows are `offset`'s rows: another offset
            /// is another model.
            fn stable_at(lanes: usize, offset: usize) -> Arc<Self> {
                let rows = probe_rows(lanes, offset);
                let width = usize::from(crate::config::StatementVectorsConfig::default().width);
                let short = [rows[0][..width].to_vec()];
                Self::new(vec![
                    Self::answer(&rows),
                    Self::answer(&rows),
                    Self::answer(&short),
                ])
            }

            /// A stable endpoint serving `offset`'s rows at bfloat16 precision:
            /// the same model on a self-hosted kernel.
            fn stable_bf16(lanes: usize, offset: usize) -> Arc<Self> {
                let rows = bf16(&probe_rows(lanes, offset));
                let width = usize::from(crate::config::StatementVectorsConfig::default().width);
                let short = [rows[0][..width].to_vec()];
                Self::new(vec![
                    Self::answer(&rows),
                    Self::answer(&rows),
                    Self::answer(&short),
                ])
            }

            /// An endpoint with one answer and nothing after it, for a probe
            /// that establishes nothing on its first call and stops there.
            fn once(answer: Result<EmbedHttpResponse, brain_embed::EmbedError>) -> Arc<Self> {
                Self::new(vec![answer])
            }

            /// `rows` in the base64 wire shape a real endpoint answers.
            fn answer(rows: &[Vec<f32>]) -> Result<EmbedHttpResponse, brain_embed::EmbedError> {
                let data: Vec<serde_json::Value> = rows
                    .iter()
                    .enumerate()
                    .map(|(index, row)| {
                        let mut raw = Vec::with_capacity(row.len() * 4);
                        for lane in row {
                            raw.extend_from_slice(&lane.to_le_bytes());
                        }
                        serde_json::json!({
                            "object": "embedding",
                            "index": index,
                            "embedding": base64::engine::general_purpose::STANDARD.encode(raw),
                        })
                    })
                    .collect();
                Ok(EmbedHttpResponse::new(
                    200,
                    0,
                    serde_json::to_vec(&serde_json::json!({
                        "object": "list",
                        "data": data,
                    }))
                    .expect("a response body"),
                ))
            }

            fn status(status: u16) -> Result<EmbedHttpResponse, brain_embed::EmbedError> {
                Ok(EmbedHttpResponse::new(
                    status,
                    0,
                    b"from the endpoint".to_vec(),
                ))
            }
        }

        /// One row per probe input, every lane populated, so a precision
        /// change moves the bits of every lane rather than none.
        fn probe_rows(lanes: usize, offset: usize) -> Vec<Vec<f32>> {
            (0..brain_llm::IDENTITY_PROBE_INPUTS.len())
                .map(|index| {
                    let mut seed = (index + offset) as u64 * 7919 + 1;
                    (0..lanes)
                        .map(|_| {
                            seed ^= seed << 13;
                            seed ^= seed >> 7;
                            seed ^= seed << 17;
                            (seed as f64 / u64::MAX as f64 * 2.0 - 1.0) as f32
                        })
                        .collect()
                })
                .collect()
        }

        /// Round every lane through bfloat16 and back.
        fn bf16(rows: &[Vec<f32>]) -> Vec<Vec<f32>> {
            rows.iter()
                .map(|row| {
                    row.iter()
                        .map(|&lane| {
                            let bits = lane.to_bits();
                            let lsb = (bits >> 16) & 1;
                            f32::from_bits(bits.wrapping_add(0x7fff + lsb) & 0xffff_0000)
                        })
                        .collect()
                })
                .collect()
        }

        /// The identity the rows at `offset` measure to.
        fn measured_identity(lanes: usize, offset: usize) -> brain_llm::VectorSpaceIdentity {
            brain_llm::VectorSpaceReference::measure(&probe_rows(lanes, offset))
                .expect("a space")
                .identity()
        }

        impl brain_llm::EmbedTransport for ScriptedTransport {
            fn post<'a>(&'a self, _request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
                Box::pin(async move {
                    while self.held.load(std::sync::atomic::Ordering::SeqCst) {
                        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                    }
                    *self.calls.lock().expect("the call count") += 1;
                    self.answers
                        .lock()
                        .expect("the script")
                        .pop_front()
                        .expect("one probe, one answer")
                })
            }
        }

        /// One declared OpenAI-compatible endpoint, reading its key from `key_file`.
        fn hosted(base_url: &str, key_file: std::path::PathBuf) -> crate::config::EmbedderConfig {
            crate::config::EmbedderConfig::Openai(crate::config::OpenaiEmbedderConfig {
                base_url: base_url.to_owned(),
                model: "text-embedding-3-small".to_owned(),
                dimensions: brain_embed::VECTOR_DIM as u32,
                key_env: None,
                key_file: Some(key_file),
            })
        }

        fn key_at(dir: &std::path::Path, contents: &str) -> std::path::PathBuf {
            let path = dir.join("embed.key");
            std::fs::write(&path, contents).expect("write the key");
            path
        }

        /// Build the hosted path over a scripted transport, with a probe whose
        /// retries wait milliseconds rather than seconds.
        fn build(
            cfg: &crate::config::EmbedderConfig,
            data_dir: &std::path::Path,
            transport: Arc<ScriptedTransport>,
        ) -> Result<(BoundEmbedder, crate::vector_space::VectorSpaceProbe), EmbedderInitError>
        {
            let crate::config::EmbedderConfig::Openai(entry) = cfg;
            let endpoint = entry
                .endpoint(brain_llm::EgressPolicy::Hosted)
                .expect("a well-formed endpoint");
            build_api_dispatcher(
                entry,
                endpoint,
                crate::config::StatementVectorsConfig::default().width,
                data_dir,
                transport as Arc<dyn brain_llm::EmbedTransport>,
                crate::vector_space::ProbeBackoff::new(
                    std::time::Duration::from_millis(1),
                    std::time::Duration::from_millis(4),
                ),
            )
        }

        fn runtime() -> tokio::runtime::Runtime {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a test runtime")
        }

        /// One probe attempt, and what it settles the gate to.
        fn attempt(probe: &mut crate::vector_space::VectorSpaceProbe) -> brain_embed::GateState {
            runtime().block_on(probe.settle_once()).state().clone()
        }

        /// The probe run to a final state.
        fn settle(probe: crate::vector_space::VectorSpaceProbe) -> brain_embed::GateState {
            let gate = probe.gate().clone();
            runtime().block_on(probe.run());
            gate.state()
        }

        /// The name a first boot gives the space of this test's endpoint.
        fn declared() -> brain_llm::VectorSpaceIdentity {
            brain_llm::VectorSpaceIdentity::declared(
                "text-embedding-3-small",
                brain_embed::VECTOR_DIM as u32,
            )
        }

        fn recorded(dir: &std::path::Path) -> Option<crate::vector_space::VectorSpaceRecord> {
            crate::vector_space::VectorSpaceRecord::read(dir).expect("a readable record")
        }

        /// Boot builds the embedder from local facts alone: no request reaches
        /// the endpoint, the gate is pending, and the fingerprint the arena
        /// binds is already the space's. A slow endpoint holds the probe and
        /// not the boot; once it answers, the gate is verified.
        #[test]
        fn boot_does_not_wait_for_the_probe() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key\n"));
            let transport = ScriptedTransport::stable(brain_embed::VECTOR_DIM);
            transport.hold();
            let (built, probe) =
                build(&cfg, dir.path(), Arc::clone(&transport)).expect("boot builds the embedder");
            assert_eq!(*transport.calls.lock().expect("the call count"), 0);
            assert_eq!(probe.gate().state(), brain_embed::GateState::Pending);
            assert_eq!(
                built.dispatcher.fingerprint(),
                brain_embed::compute_api_fingerprint(
                    declared().as_str(),
                    brain_embed::VECTOR_DIM as u32,
                    true,
                ),
            );
            assert_eq!(built.identity(), &declared());

            let gate = probe.gate().clone();
            let probing = std::thread::spawn(move || runtime().block_on(probe.run()));
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert_eq!(
                gate.state(),
                brain_embed::GateState::Pending,
                "the endpoint is held"
            );
            transport.release();
            probing.join().expect("the probe");
            assert_eq!(
                gate.state(),
                brain_embed::GateState::Verified {
                    space: declared().to_string()
                }
            );
        }

        /// The first boot measures the endpoint and records the space under
        /// its declared name; a later boot reads the name back, binds the same
        /// fingerprint before probing, and its probe verifies the record.
        #[test]
        fn the_first_boot_records_the_space_and_a_later_boot_verifies_it() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            assert!(
                recorded(dir.path()).is_none(),
                "nothing before the first boot"
            );
            let (first, probe) = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("the first boot");
            assert!(
                recorded(dir.path()).is_none(),
                "boot writes no record before the probe measured one"
            );
            assert_eq!(
                settle(probe),
                brain_embed::GateState::Verified {
                    space: declared().to_string()
                }
            );
            let record = recorded(dir.path()).expect("the probe recorded the space");
            assert_eq!(record.identity(), &declared());
            assert_eq!(record.model(), "text-embedding-3-small");
            assert_eq!(record.dimensions(), brain_embed::VECTOR_DIM as u32);

            let transport = ScriptedTransport::stable(brain_embed::VECTOR_DIM);
            let (later, probe) =
                build(&cfg, dir.path(), Arc::clone(&transport)).expect("a later boot");
            assert_eq!(later.identity(), first.identity());
            assert_eq!(
                later.dispatcher.fingerprint(),
                first.dispatcher.fingerprint()
            );
            assert_eq!(
                settle(probe),
                brain_embed::GateState::Verified {
                    space: declared().to_string()
                }
            );
            assert_eq!(*transport.calls.lock().expect("the call count"), 3);
        }

        /// A self-hosted endpoint serving the same model at bfloat16 precision
        /// moves every lane's low bits and is the same vector space.
        #[test]
        fn a_later_boot_against_a_bf16_endpoint_is_the_same_space() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let (_, probe) = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("the first boot");
            settle(probe);
            assert_ne!(
                bf16(&probe_rows(brain_embed::VECTOR_DIM, 0)),
                probe_rows(brain_embed::VECTOR_DIM, 0),
                "the test proves nothing unless the precision change moved the rows",
            );
            let (_, probe) = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable_bf16(brain_embed::VECTOR_DIM, 0),
            )
            .expect("a later boot");
            assert!(matches!(
                settle(probe),
                brain_embed::GateState::Verified { .. }
            ));
        }

        /// An endpoint answering another model's rows is a mismatch naming the
        /// space the arena holds and the space the endpoint serves, and the
        /// gated dispatcher refuses every embed without reaching the endpoint.
        #[test]
        fn a_changed_model_is_a_mismatch_and_embeds_nothing() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let (_, probe) = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("the first boot");
            settle(probe);
            let transport = ScriptedTransport::stable_at(brain_embed::VECTOR_DIM, 5);
            let (later, probe) =
                build(&cfg, dir.path(), Arc::clone(&transport)).expect("a later boot");
            assert_eq!(
                settle(probe),
                brain_embed::GateState::Mismatch {
                    bound: declared().to_string(),
                    measured: measured_identity(brain_embed::VECTOR_DIM, 5).to_string(),
                }
            );
            let calls = *transport.calls.lock().expect("the call count");
            let refused = futures_lite::future::block_on(later.dispatcher.embed("text"))
                .expect_err("a mismatched space embeds nothing");
            let rendered = refused.to_string();
            assert!(rendered.contains(declared().as_str()), "{rendered}");
            assert!(
                rendered.contains(measured_identity(brain_embed::VECTOR_DIM, 5).as_str()),
                "{rendered}"
            );
            assert_eq!(*transport.calls.lock().expect("the call count"), calls);
            assert_eq!(
                recorded(dir.path()).expect("kept").identity(),
                &declared(),
                "a mismatch never replaces the record"
            );
        }

        /// An endpoint down at boot leaves the space unverified, is probed
        /// again, and verifies the space once it answers.
        #[test]
        fn an_endpoint_down_at_boot_is_retried_until_it_answers() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let rows = probe_rows(brain_embed::VECTOR_DIM, 0);
            let width = usize::from(crate::config::StatementVectorsConfig::default().width);
            let transport = ScriptedTransport::new(vec![
                ScriptedTransport::status(503),
                ScriptedTransport::status(503),
                ScriptedTransport::answer(&rows),
                ScriptedTransport::answer(&rows),
                ScriptedTransport::answer(&[rows[0][..width].to_vec()]),
            ]);
            let (built, mut probe) = build(&cfg, dir.path(), Arc::clone(&transport)).expect("boot");
            let state = attempt(&mut probe);
            assert!(
                matches!(&state, brain_embed::GateState::Unavailable { cause } if cause.contains("503")),
                "{state:?}"
            );
            assert!(
                recorded(dir.path()).is_none(),
                "nothing measured, nothing recorded"
            );
            probe.gate().settle(state).expect("pending → unavailable");
            let refused = futures_lite::future::block_on(built.dispatcher.embed("text"))
                .expect_err("an unavailable endpoint embeds nothing");
            assert!(matches!(
                refused,
                brain_embed::EmbedError::EmbedderUnavailable { .. }
            ));
            assert_eq!(
                settle(probe),
                brain_embed::GateState::Verified {
                    space: declared().to_string()
                }
            );
            assert_eq!(*transport.calls.lock().expect("the call count"), 5);
            assert!(recorded(dir.path()).is_some());
        }

        /// An account out of quota leaves the space unverified with the quota
        /// cause, is probed again, and verifies once billing lets the endpoint
        /// answer, with no restart.
        #[test]
        fn a_quota_exhausted_endpoint_is_retried_until_it_answers() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let rows = probe_rows(brain_embed::VECTOR_DIM, 0);
            let width = usize::from(crate::config::StatementVectorsConfig::default().width);
            let quota = || {
                Ok(EmbedHttpResponse::new(
                    429,
                    0,
                    br#"{"error":{"message":"m","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#
                        .to_vec(),
                ))
            };
            let transport = ScriptedTransport::new(vec![
                quota(),
                quota(),
                ScriptedTransport::answer(&rows),
                ScriptedTransport::answer(&rows),
                ScriptedTransport::answer(&[rows[0][..width].to_vec()]),
            ]);
            let (_, mut probe) = build(&cfg, dir.path(), Arc::clone(&transport)).expect("boot");
            let first = runtime().block_on(probe.settle_once());
            assert_eq!(
                first.cause(),
                Some(crate::vector_space::UnavailableCause::QuotaExhausted)
            );
            assert!(
                matches!(first.state(), brain_embed::GateState::Unavailable { cause } if cause.contains("429")),
                "{first:?}"
            );
            assert_eq!(
                settle(probe),
                brain_embed::GateState::Verified {
                    space: declared().to_string()
                }
            );
            assert_eq!(*transport.calls.lock().expect("the call count"), 5);
            assert!(recorded(dir.path()).is_some());
        }

        #[test]
        fn statement_prefix_disagreement_leaves_the_space_unverified() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let rows = probe_rows(brain_embed::VECTOR_DIM, 0);
            let width = crate::config::StatementVectorsConfig::default().width;
            let short = [rows[0][..usize::from(width)]
                .iter()
                .map(|lane| -lane)
                .collect()];
            let transport = ScriptedTransport::new(vec![
                ScriptedTransport::answer(&rows),
                ScriptedTransport::answer(&rows),
                ScriptedTransport::answer(&short),
            ]);
            let (_, mut probe) = build(&cfg, dir.path(), transport).expect("boot");
            let brain_embed::GateState::Unavailable { cause } = attempt(&mut probe) else {
                panic!("an inconsistent endpoint must leave the space unverified");
            };
            assert!(cause.contains("text-embedding-3-small"), "{cause}");
            assert!(cause.contains(&width.to_string()), "{cause}");
            assert!(recorded(dir.path()).is_none());
        }

        /// The bound reaches the shard through the cache the shard actually
        /// holds, so a hosted embedder's own number must survive the gate.
        #[test]
        fn a_hosted_embedder_keeps_its_pass_bound_through_the_gate() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let (built, _) = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("a hosted embedder");
            assert!(built.dispatcher.max_concurrent_passes() >= 1);
            assert!(
                built.dispatcher.max_concurrent_passes()
                    <= brain_core::bounds::MAX_PROVIDER_WORKER_THREADS,
            );
            assert!(!built.dispatcher.occupies_calling_thread());
        }

        /// A deployment whose key source yields nothing is refused at startup,
        /// with the entry and the source named and nothing read from it.
        #[test]
        fn a_hosted_embedder_without_a_key_is_refused_at_startup() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "   \n"));
            let transport = ScriptedTransport::stable(brain_embed::VECTOR_DIM);
            let err = match build(&cfg, dir.path(), Arc::clone(&transport)) {
                Ok(_) => panic!("whitespace is not a key"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("embed.key"), "{err}");
            assert_eq!(
                *transport.calls.lock().expect("the call count"),
                0,
                "no probe may be sent without a key",
            );
        }

        /// A recorded space that does not decode refuses the boot: the
        /// deployment's vectors are bound to it, so it is never replaced.
        #[test]
        fn a_corrupt_vector_space_record_refuses_the_boot() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let path = dir.path().join(crate::vector_space::RECORD_FILE);
            std::fs::write(&path, "provider = \"openai\"\n").expect("a torn record");
            let transport = ScriptedTransport::stable(brain_embed::VECTOR_DIM);
            let Err(EmbedderInitError::Record(crate::vector_space::RecordError::Corrupt {
                ..
            })) = build(&cfg, dir.path(), Arc::clone(&transport))
            else {
                panic!("a corrupt record must refuse the boot");
            };
            assert_eq!(*transport.calls.lock().expect("the call count"), 0);
            assert_eq!(
                std::fs::read_to_string(&path).expect("kept"),
                "provider = \"openai\"\n"
            );
        }

        /// An endpoint that ignores `dimensions` never verifies the space, and
        /// the cause names both numbers.
        #[test]
        fn an_endpoint_that_ignores_dimensions_never_verifies() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let (_, mut probe) =
                build(&cfg, dir.path(), ScriptedTransport::stable(1536)).expect("boot");
            let brain_embed::GateState::Unavailable { cause } = attempt(&mut probe) else {
                panic!("an endpoint that ignores dimensions must not verify");
            };
            assert!(
                cause.contains(&brain_embed::VECTOR_DIM.to_string()),
                "{cause}"
            );
            assert!(cause.contains("1536"), "{cause}");
        }

        /// A refused key, a throttle and a redirect each leave the space
        /// unverified, naming the status, and a first boot binds nothing.
        #[test]
        fn a_refused_throttled_or_redirected_probe_binds_nothing() {
            for status in [401, 429, 302] {
                let dir = tempfile::tempdir().expect("a temp dir");
                let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
                let (_, mut probe) = build(
                    &cfg,
                    dir.path(),
                    ScriptedTransport::once(ScriptedTransport::status(status)),
                )
                .expect("boot");
                let brain_embed::GateState::Unavailable { cause } = attempt(&mut probe) else {
                    panic!("status {status} must leave the space unverified");
                };
                assert!(cause.contains(&status.to_string()), "{cause}");
                assert!(
                    recorded(dir.path()).is_none(),
                    "status {status} bound a space"
                );
            }
        }

        /// Editing a `base_url` under an unchanged key must refuse, naming
        /// both hosts, rather than send that key somewhere new.
        #[test]
        fn moving_a_base_url_under_the_same_key_refuses_the_boot() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let key = key_at(dir.path(), "sk-not-a-real-key");
            let first = hosted(BASE_URL, key.clone());
            build(
                &first,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("the first boot binds the key");

            let moved = hosted("https://api.openai.com/v1", key);
            let transport = ScriptedTransport::stable(brain_embed::VECTOR_DIM);
            let err = match build(&moved, dir.path(), Arc::clone(&transport)) {
                Ok(_) => panic!("the key is bound to the host that issued it"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains(BASE_URL), "{err}");
            assert!(err.contains("https://api.openai.com/v1"), "{err}");
            assert_eq!(
                *transport.calls.lock().expect("the call count"),
                0,
                "the old key must not reach the new host, not even as a probe",
            );
        }

        /// An http endpoint that is not the loopback never becomes an
        /// endpoint at all, so no key is read and no request is shaped.
        #[test]
        fn a_cleartext_base_url_never_becomes_an_endpoint() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(
                "http://api.betterrate.staging.scalerailabs.com/v1",
                key_at(dir.path(), "sk-not-a-real-key"),
            );
            let crate::config::EmbedderConfig::Openai(entry) = &cfg;
            let err = entry
                .endpoint(brain_llm::EgressPolicy::Hosted)
                .expect_err("cleartext")
                .to_string();
            assert!(err.contains("allowed scheme"), "{err}");
        }
    }
}

// ----------------------------------------------------------------------------
// argv parsing (no clap dep)
// ----------------------------------------------------------------------------

struct Args {
    config: Option<PathBuf>,
    show_version: bool,
    show_help: bool,
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<Args, String> {
    let mut config = None;
    let mut show_version = false;
    let mut show_help = false;
    let mut iter = iter.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--config" => {
                let v = iter
                    .next()
                    .ok_or_else(|| "--config requires a path argument".to_owned())?;
                config = Some(PathBuf::from(v));
            }
            "--version" | "-V" => show_version = true,
            "--help" | "-h" => show_help = true,
            other => {
                if let Some(rest) = other.strip_prefix("--config=") {
                    config = Some(PathBuf::from(rest));
                } else {
                    return Err(format!("unrecognized argument: {other}"));
                }
            }
        }
    }
    Ok(Args {
        config,
        show_version,
        show_help,
    })
}

// ----------------------------------------------------------------------------
// tracing init (non-Linux fallback)
//
// Linux uses crate::bootstrap::logging — it owns the JSON / EnvFilter
// wiring. The shim below keeps the non-Linux build
// path (which never reaches linux_main) compilable.
// ----------------------------------------------------------------------------

#[cfg(not(target_os = "linux"))]
fn init_tracing_pre_config_portable() {
    use tracing_subscriber::{fmt, EnvFilter};
    let filter = EnvFilter::new("info");
    let _ = fmt().with_env_filter(filter).with_target(true).try_init();
}

fn print_help() {
    println!(
        "{NAME} {VERSION}
The Brain cognitive substrate server.

USAGE:
    brain-server [OPTIONS]

OPTIONS:
    --config <PATH>     Path to configuration file (overrides BRAIN_CONFIG)
    --version, -V       Print version
    --help, -h          Print this help

ENVIRONMENT:
    BRAIN_CONFIG        Path to configuration file (default: {DEFAULT_CONFIG_PATH})
    BRAIN__SECTION__FIELD=value
                        Override any TOML field. Double underscore separates
                        nesting. Examples:
                          BRAIN__SERVER__LISTEN_ADDR=0.0.0.0:8080
                          BRAIN__STORAGE__SHARD_COUNT=8
                          BRAIN__SHARD__ARENA_CAPACITY_BYTES=2GiB
"
    );
}
