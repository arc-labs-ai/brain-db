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
pub mod config;
#[cfg(target_os = "linux")]
pub mod embed_binding;
#[cfg(target_os = "linux")]
pub mod llm;
pub mod machine;
#[cfg(target_os = "linux")]
pub mod metrics;
#[cfg(target_os = "linux")]
pub mod network;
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
use network::{auth, connection, dispatch, routing, subscribe};
#[cfg(target_os = "linux")]
#[allow(unused_imports)] // re-export kept for symmetry; binary doesn't reach it directly
use shard::adapters as shard_adapters;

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
        version = VERSION,
        commit = GIT_COMMIT,
        listen = %cfg.server.listen_addr,
        metrics = %cfg.server.metrics_addr,
        admin = %cfg.server.admin_addr,
        shards = cfg.storage.shards(),
        data_dir = %cfg.storage.data_dir.display(),
        "brain-server starting"
    );

    tracing::info!(
        rerank = cfg.rerank.enabled,
        hype_questions = cfg.extractors.hype.num_questions.max(1),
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
    }
    .install();

    // The egress policy every provider and embedder client in this process is
    // built over. Installed before any client exists, because a client built
    // earlier carries the unwidened policy and reaches no private range the
    // operator named. `validate_post` has already refused a malformed range.
    let _ = brain_llm::egress::configure(
        cfg.egress
            .policy()
            .expect("invariant: the egress ranges were validated at load"),
    );

    // Settle the shard count before anything reads it. An unpinned count is
    // sized to this machine on a fresh data directory and taken from the
    // directory's own record thereafter, so the same data serves identically
    // on a host with a different number of cores. A pinned count that
    // disagrees with the record is refused rather than served wrongly: ids
    // route by shard, so the alternative is quietly unreachable memories.
    let mut cfg = cfg;
    match crate::storage_layout::resolve(
        &cfg.storage.data_dir,
        cfg.storage.shard_count,
        crate::config::shards_for_this_machine,
    ) {
        Ok(resolved) => {
            if cfg.storage.shard_count.is_none() {
                tracing::info!(
                    shards = resolved,
                    "storage.shard_count was not set; sized to this machine"
                );
            }
            cfg.storage.shard_count = Some(resolved);
        }
        Err(e) => {
            tracing::error!(error = %e, "refusing to start");
            return ExitCode::FAILURE;
        }
    }
    let cfg = cfg;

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
    let available = machine::available_memory_bytes();
    // Every sizing value this process runs with, resolved from one reading of
    // the machine and the operator's `[shard]` overrides. The table carries
    // the page caches, lexical writer heaps, derivation budget and every
    // runtime's thread count, and each is installed before the first thing
    // that reads it: no database is opened, no writer built, no provider
    // called and no runtime started before this point.
    //
    // The whole table is logged and served at `GET /v1/bounds`, because a
    // sizing value nobody reports is one nobody can tell is wrong.
    let bounds = brain_core::bounds::resolve(
        &machine::probe(available, cfg.storage.shards()),
        &brain_core::bounds::Overrides {
            wal_batch_bytes: cfg
                .shard
                .wal_batch_bytes
                .map(|bytes| usize::try_from(bytes).unwrap_or(usize::MAX)),
            llm_fanout: cfg.workers.extractor.batch_size,
        },
    );
    if brain_core::bounds::install(bounds) {
        tracing::info!(
            cores = bounds.cores,
            available_memory_bytes = bounds.available_memory_bytes,
            derivation_share_bytes = bounds.derivation_share_bytes,
            derivation_budget_bytes = bounds.derivation_budget_bytes,
            shards = bounds.shards,
            cores_per_shard = bounds.cores_per_shard,
            blocking_pool_width = bounds.blocking_pool_width,
            text_writers_per_shard = bounds.text_writers_per_shard,
            embed_passes_per_shard = bounds.embed_passes_per_shard,
            wal_batch_bytes = bounds.wal_batch_bytes,
            requests_per_shard = bounds.requests_per_shard,
            max_requests_in_flight = bounds.max_requests_in_flight,
            classifier_batch = bounds.classifier_batch,
            llm_fanout = bounds.llm_fanout,
            inflight_memories = bounds.inflight_memories,
            provider_transports_max = bounds.provider_transports_max,
            tenant_llm_calls = bounds.tenant_llm_calls,
            tenant_llm_budget_bytes = bounds.tenant_llm_budget_bytes,
            metadata_page_cache_bytes = bounds.metadata_page_cache_bytes,
            llm_page_cache_bytes = bounds.llm_page_cache_bytes,
            text_writer_heap_bytes = bounds.text_writer_heap_bytes,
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

    // The per-space graphs divide one budget per shard. A machine that would
    // not say what it has runs on the fallback, and the retriever raises any
    // budget too small to hold a single graph-bearing space.
    let space_graph_budget = machine::space_graph_share_for(available)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .unwrap_or(brain_ops::index::semantic_retriever::SPACE_HNSW_BUDGET_FALLBACK_BYTES);
    if brain_ops::index::semantic_retriever::install_space_graph_budget(space_graph_budget) {
        tracing::info!(
            space_graph_budget_bytes = space_graph_budget,
            "per-space graph budget installed"
        );
    }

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
        // Probe the embedding endpoint once at process startup and bind the
        // arena to the vector space it answered in. The same
        // CachingDispatcher Arc is cloned into each shard executor, so one
        // cache and one bound space serve every shard. A deployment whose
        // endpoint cannot be reached or whose space has moved fails to start
        // — the substrate has no honest fallback that still produces
        // meaningful recall results.
        // The embedding cache holds one vector per cued text for the whole
        // process, so its budget is the share undivided rather than a slice
        // per shard.
        let embed_cache = machine::embed_cache_for(available);
        tracing::info!(
            cache_bytes = embed_cache,
            entries = brain_embed::entries_for_bytes(embed_cache),
            available_bytes = available,
            "embedding cache sized against this machine"
        );
        linux_main::run(cfg, embed_cache, log_handle, config_path, boot_started)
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
    fn open_credential_store(
        cfg: &Config,
    ) -> Result<Arc<crate::shard::credential_resolver::ShardCredentials>, String> {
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
        let shard_roots: Vec<std::path::PathBuf> = (0..cfg.storage.shards())
            .map(|shard_id| dir.join(shard_id.to_string()))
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

        Ok(Arc::new(
            crate::shard::credential_resolver::ShardCredentials::new(Arc::new(ring)),
        ))
    }
    use std::collections::HashMap;
    use std::process::ExitCode;
    use std::sync::Arc;
    use std::time::Instant;

    use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};

    use super::config::Config;
    use crate::bootstrap::signals::{self, BootPhase, BootProgress};
    use crate::connection::{ConnectionLimits, ConnectionListener, Topology};
    use crate::routing::RoutingTable;
    use crate::shard::{
        spawn_shard, AmbiguityResolverSpawnConfig, AutoEdgeSpawnConfig, CausalEdgeSpawnConfig,
        ConfidenceSweepSpawnConfig, ExtractorSpawnConfig, ExtractorTuningSpawnConfig,
        IndexSpawnConfig, LlmCacheSweepSpawnConfig, PredicateGcSpawnConfig, RerankSpawnConfig,
        ShardHandle, ShardJoiner, ShardSpawnConfig, StatementReclaimSpawnConfig,
        SupersessionSweeperSpawnConfig, TemporalEdgeSpawnConfig,
    };

    /// The embedder this deployment configured, and the vector space it is bound
    /// to.
    pub struct BoundEmbedder {
        /// What every shard embeds through.
        pub dispatcher: Arc<dyn brain_embed::Dispatcher>,
        /// The space the arena is bound to, measured from the endpoint's own
        /// rows and recorded in the data directory. Every shard and every
        /// tenant embedding credential is held to it.
        pub identity: brain_llm::VectorSpaceIdentity,
    }

    /// Errors surfaced by [`build_dispatcher`]. Hand-rolled `Display`
    /// rather than `thiserror` because `main.rs` is a binary and the
    /// error never crosses a library boundary.
    #[derive(Debug)]
    pub enum EmbedderInitError {
        /// The hosted embedder's key could not be read from the source the
        /// config names. Carries the refusal, which names the entry and the
        /// variable or the path, and never what was read from it.
        MissingApiKey(String),
        /// The selected registry entry does not describe a servable endpoint.
        Endpoint(String),
        /// The endpoint refused the startup probe, or answered something it
        /// cannot have served for this entry's declaration.
        ProbeRefused(String),
        /// This endpoint's key is bound to another host.
        Binding(String),
        /// The endpoint answers in a vector space that is not the one this
        /// deployment's arena is bound to.
        VectorSpaceMoved(String),
        /// No boot has bound a vector space and this one measured none.
        VectorSpaceUnmeasured(String),
    }

    impl std::fmt::Display for EmbedderInitError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::MissingApiKey(e) => write!(f, "read the embedding provider key: {e}"),
                Self::Endpoint(e) => write!(f, "{e}"),
                Self::ProbeRefused(e) => write!(f, "the embedding endpoint was refused: {e}"),
                Self::Binding(e) => write!(f, "{e}"),
                Self::VectorSpaceMoved(e) => write!(f, "{e}"),
                Self::VectorSpaceUnmeasured(detail) => write!(
                    f,
                    "this deployment has bound no vector space and the embedding endpoint \
                     did not answer the startup probe, so there is no space to bind: \
                     {detail}. A first boot on a hosted embedder needs one answered probe; \
                     no space is assumed on an endpoint's behalf, because an arena bound \
                     to a guess accepts another model's vectors for the life of the data \
                     set."
                ),
            }
        }
    }

    /// Build the embedder this deployment configured, behind a
    /// `CachingDispatcher` bounded to `cache_bytes` so process-wide repeated
    /// query embeds skip the endpoint.
    ///
    /// The cache covers single cue texts only — `embed_batch` is a
    /// passthrough — so the write path, which embeds through the batch
    /// window, reaches the endpoint on every memory, and every write is a
    /// billed call.
    async fn build_dispatcher(
        cfg: &super::config::EmbedderConfig,
        data_dir: &std::path::Path,
        cache_bytes: u64,
    ) -> Result<BoundEmbedder, EmbedderInitError> {
        let super::config::EmbedderConfig::Openai(openai) = cfg;
        let endpoint = openai
            .endpoint()
            .map_err(|e| EmbedderInitError::Endpoint(e.to_string()))?;
        let transport: Arc<dyn brain_llm::EmbedTransport> =
            Arc::new(brain_llm::ReqwestTransport::new(
                brain_llm::Provider::OpenAi.name(),
                brain_llm::OpenAiEmbeddings::AUTH,
            ));
        build_api_dispatcher(openai, endpoint, data_dir, cache_bytes, transport).await
    }

    /// The hosted path over a supplied transport.
    ///
    /// The vector space is the endpoint's own answer. A first boot records
    /// what it measured and binds the arena to it; a later boot compares the
    /// endpoint's answer against the recorded rows by cosine and keeps the
    /// recorded name, so a kernel, batch shape or precision that moves the
    /// low bits is the same space and the arena's sixteen bytes do not move.
    /// An endpoint answering another space refuses the boot, naming both.
    ///
    /// The transport [`build_dispatcher`] installs is the production one; a
    /// test supplies its own, so the key binding and the startup probe can be
    /// driven without a socket and without a provider account.
    async fn build_api_dispatcher(
        openai: &super::config::OpenaiEmbedderConfig,
        endpoint: brain_llm::EmbedEndpoint,
        data_dir: &std::path::Path,
        cache_bytes: u64,
        transport: Arc<dyn brain_llm::EmbedTransport>,
    ) -> Result<BoundEmbedder, EmbedderInitError> {
        let api_key = openai
            .resolve_key()
            .map_err(|e| EmbedderInitError::MissingApiKey(e.to_string()))?;

        // Before the key leaves this process: the host it is about to be sent
        // to must be the host it was last sent to, or a host the operator
        // supplied a new key for.
        let bound =
            crate::embed_binding::bind(data_dir, endpoint.name(), endpoint.base_url(), &api_key)
                .map_err(|e| EmbedderInitError::Binding(e.to_string()))?;

        // The space this deployment's arena already holds, if a boot has bound
        // one. Read before the probe, because it is what an unverifiable
        // endpoint is served from.
        let recorded = crate::embed_binding::bound_vector_space(data_dir)
            .map_err(|e| EmbedderInitError::Binding(e.to_string()))?;

        let provider = brain_llm::OpenAiEmbeddings::new(endpoint, api_key).ok_or_else(|| {
            EmbedderInitError::MissingApiKey(
                "the configured source yielded an empty key".to_owned(),
            )
        })?;
        let endpoint = provider.endpoint();

        // What this endpoint actually does. None of it is a property of the
        // wire shape it copies, so none of it may be assumed: an endpoint that
        // ignores `dimensions`, serves rows in another byte order, or answers
        // in another vector space is caught here rather than after ten million
        // writes.
        let first_boot = recorded.is_none();
        let probe_started = std::time::Instant::now();
        let verdict = brain_llm::probe_endpoint(&provider, transport.as_ref()).await;
        let probe_ms = probe_started.elapsed().as_millis() as u64;
        let identity = match verdict {
            brain_llm::KeyCheck::Ok(caps) => {
                let identity = match &recorded {
                    Some(bound_space) => {
                        let agreement = bound_space.reference.compare(&caps.vector_space);
                        if !agreement.is_same() {
                            return Err(EmbedderInitError::VectorSpaceMoved(format!(
                                "this deployment's arena is bound to vector space \
                                 `{}` and `{}` now answers the startup probe in \
                                 `{}`: {agreement}. Vectors from two models are \
                                 not comparable, so every write would be refused \
                                 ahead of the WAL append and every semantic query \
                                 would fail. Point this deployment back at an \
                                 endpoint serving `{}`, or start from a fresh data \
                                 directory and re-embed.",
                                bound_space.identity,
                                endpoint.name(),
                                caps.vector_space.identity(),
                                bound_space.identity,
                            )));
                        }
                        bound_space.identity.clone()
                    }
                    None => {
                        let measured = caps.vector_space.identity();
                        crate::embed_binding::bind_vector_space(
                            data_dir,
                            &measured,
                            &caps.vector_space,
                        )
                        .map_err(|e| EmbedderInitError::Binding(e.to_string()))?;
                        measured
                    }
                };
                identity
            }
            brain_llm::KeyCheck::Inconclusive(detail) => {
                let Some(bound_space) = recorded else {
                    return Err(EmbedderInitError::VectorSpaceUnmeasured(detail));
                };
                tracing::warn!(
                    provider = %endpoint.name(),
                    base_url = %endpoint.base_url(),
                    vector_space = %bound_space.identity,
                    detail = %detail,
                    binding = ?bound,
                    "the embedding endpoint could not be verified at startup; this deployment \
                     keeps the vector space it is bound to and the first write will find out",
                );
                bound_space.identity
            }
            brain_llm::KeyCheck::Rejected(detail) => {
                return Err(EmbedderInitError::ProbeRefused(detail))
            }
        };

        tracing::info!(
            provider = %endpoint.name(),
            base_url = %endpoint.base_url(),
            model = %endpoint.model(),
            dimensions = endpoint.dimensions(),
            vector_space = %identity,
            first_boot,
            probe_ms,
            billed = true,
            "embedder ready",
        );
        let api = brain_llm::ApiDispatcher::with_transport(provider, transport, &identity);
        Ok(BoundEmbedder {
            dispatcher: Arc::new(brain_embed::CachingDispatcher::new(api, cache_bytes)),
            identity,
        })
    }

    pub fn run(
        cfg: Config,
        embed_cache: u64,
        log_handle: crate::logging::LoggingHandle,
        config_path: std::path::PathBuf,
        boot_started: std::time::Instant,
    ) -> ExitCode {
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

        let tuning = cfg.extractors.classifier.clone();
        let embedder_config = cfg.embedder.clone();
        let data_dir = cfg.storage.data_dir.clone();
        let models = runtime.block_on(async {
            let classifier = tokio::task::spawn_blocking(move || load_classifier(&tuning));
            let embedder = tokio::spawn(async move {
                build_dispatcher(&embedder_config, &data_dir, embed_cache).await
            });
            tokio::select! {
                biased;
                () = shutdown.requested() => None,
                models = async { tokio::join!(embedder, classifier) } => Some(models),
            }
        });
        let Some((embedder, classifier)) = models.filter(|_| !shutdown.is_requested()) else {
            // A stop request ends the boot without waiting for either model load.
            runtime.shutdown_background();
            log_stopped(shutdown.started_at(), progress.current());
            return ExitCode::SUCCESS;
        };
        let embedder = match embedder {
            Ok(Ok(embedder)) => Some(embedder),
            Ok(Err(e)) => {
                eprintln!("error: failed to initialise embedder: {e}");
                eprintln!(
                    "brain-server embeds through one OpenAI-compatible endpoint, declared \
                     in `[embedder]`:"
                );
                eprintln!("  kind     = \"openai\"");
                eprintln!("  base_url = \"https://api.openai.com/v1\"");
                eprintln!("  model    = \"text-embedding-3-small\"");
                eprintln!("  key_env  = \"BRAIN_EMBED_OPENAI_KEY\"   # or key_file");
                None
            }
            Err(error) => {
                tracing::error!(
                    error = %error,
                    failure = "embedder load task failed",
                    "refusing to start"
                );
                return ExitCode::FAILURE;
            }
        };

        let classifier = match classifier {
            Ok(Ok(classifier)) => classifier,
            Ok(Err(error)) => {
                tracing::error!(error = %error, "refusing to start");
                return ExitCode::FAILURE;
            }
            Err(error) => {
                tracing::error!(
                    error = %error,
                    failure = "classifier load task failed",
                    "refusing to start"
                );
                return ExitCode::FAILURE;
            }
        };
        let Some(embedder) = embedder else {
            return ExitCode::FAILURE;
        };

        // The key that opens tenant provider credentials. Loaded, and every
        // namespace's store audited against it, before any shard spawns, so a
        // deployment that cannot open what it holds stops here with a reason
        // rather than per write later.
        progress.enter(BootPhase::Storage);
        let credentials = match open_credential_store(&cfg) {
            Ok(c) => c,
            Err(detail) => {
                tracing::error!(detail = %detail, "refusing to start");
                return ExitCode::FAILURE;
            }
        };

        // Build the configured Summarizer (default `DisabledSummarizer`).
        // Construction happens once and the resulting `Arc<dyn Summarizer>`
        // is cloned into each shard's `ShardSpawnConfig`. The LLM backend
        // takes the same per-namespace resolver every other model-backed
        // stage uses, so a consolidation run is paid for by the tenant whose
        // memories it consolidates.
        let summarizer_resolver: Option<Arc<dyn brain_llm::LlmCredentialResolver>> =
            Some(Arc::new(
                crate::shard::credential_resolver::StoreCredentialResolver::new(
                    credentials.clone(),
                ),
            ));
        let summarizer = match crate::llm::factory::build_summarizer(&cfg, summarizer_resolver) {
            Ok(s) => s,
            Err(e) => {
                tracing::error!(error = %e, "summarizer construction failed");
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
        progress.enter(BootPhase::Shards);
        let (shards, joiners) = match spawn_shards(
            &cfg,
            &summarizer,
            &embedder,
            &credentials,
            key_sources.clone(),
            classifier,
        ) {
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
        let limits = ConnectionLimits::default();
        let mut caps = ServerCapabilities::v1_default(
            format!("brain-server/{}", env!("CARGO_PKG_VERSION")),
            vec![AuthMethod::Token],
        );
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

        let request_metrics = Arc::new(crate::metrics::request::RequestMetrics::new());

        let topology = Topology {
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
            let _otel_provider =
                log_handle.attach_otel(&cfg.monitoring.logging, &cfg.monitoring.tracing);

            let signal = shutdown.signal();

            let tls = match build_tls(&cfg) {
                Ok(t) => t,
                Err(rc) => return (rc, None),
            };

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
                .with_reload(config_path, {
                    let h = log_handle.clone();
                    Arc::new(move |level: &str| h.set_level(level))
                }),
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
                    version = super::VERSION,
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

    fn load_classifier(
        tuning: &crate::config::ClassifierExtractorConfig,
    ) -> Result<crate::shard::ShardClassifier, String> {
        let mut config = match tuning.model_path.as_deref() {
            Some(path) if !path.is_empty() => {
                brain_extractors::ClassifierConfig::with_model_path(std::path::PathBuf::from(path))
            }
            _ => brain_extractors::ClassifierConfig::auto_discover(),
        };
        config.threshold = tuning.threshold;

        if !config.has_path() {
            let expected = brain_extractors::default_xdg_model_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "<unknown: set HOME or XDG_DATA_HOME>".to_string());
            return Err(format!(
                "classifier (NER) model not found. Brain requires it: the \
                 classifier tier of the extractor pipeline is mandatory, and \
                 running without it silently degrades every write. Looked at \
                 {expected} and found no model. Set \
                 [extractors.classifier] model_path, or install the model \
                 there with .devcontainer/bootstrap-model.sh ner. The \
                 published container image ships it at \
                 /opt/brain/models/gliner-small-v2.1."
            ));
        }

        let model = brain_extractors::GlinerClassifier::load(&config).map_err(|e| {
            format!(
                "classifier model load failed at {}: {e}",
                config.model_path().display()
            )
        })?;
        Ok(crate::shard::ShardClassifier::new(config, Arc::new(model)))
    }

    fn spawn_shards(
        cfg: &Config,
        summarizer: &Arc<dyn brain_workers::Summarizer>,
        embedder: &BoundEmbedder,
        credentials: &Arc<crate::shard::credential_resolver::ShardCredentials>,
        key_sources: Option<Arc<crate::shard::keys::KeystoreKeySources>>,
        classifier: crate::shard::ShardClassifier,
    ) -> Result<(Vec<ShardHandle>, Vec<ShardJoiner>), ExitCode> {
        let dispatcher = &embedder.dispatcher;
        let shard_count = cfg.storage.shards();
        let mut configs = Vec::with_capacity(shard_count);
        for _ in 0..shard_count {
            let mut spawn_cfg =
                ShardSpawnConfig::new(cfg.storage.data_dir.clone(), dispatcher.clone())
                    .with_classifier(classifier.clone());
            spawn_cfg.summarizer = summarizer.clone();
            // The space this deployment's arena is bound to. The per-tenant
            // embedder tier resolves only where one exists: a tenant
            // credential is registered against a measured space, and a
            // tenant's dispatcher reports this deployment's own fingerprint
            // so the stamp and the vector it stamps agree by construction.
            spawn_cfg.embedding_identity = Some(embedder.identity.clone());
            // Ferry `[hnsw]` into the shard's index. Until this existed the
            // section reached only a metrics label, so an operator who tuned
            // `ef_search` got no change in behaviour.
            spawn_cfg.index_params = cfg.hnsw.index_params();
            // Ferry the `[workers]` maintenance cadences. A worker takes its
            // cadence at registration and keeps it for the life of the
            // process, so this is the only point at which a value from the
            // file can take effect.
            spawn_cfg.maintenance_worker_configs = cfg.workers.maintenance_worker_configs();
            // Each shard opens its own view over the namespaces it holds, out
            // of the one sealing key; nothing here carries a provider key.
            spawn_cfg.llm = crate::shard::LlmSpawnConfig {
                model: cfg.llm.model.clone(),
                extractor_max_tokens: Some(cfg.extractors.llm.max_tokens),
                credentials: Some(credentials.clone()),
            };
            // Every shard resolves a namespace's key sources through the one
            // deployment keystore, for the same reason it resolves credentials
            // through one store: there is one answer per namespace and all
            // shards must agree on it.
            spawn_cfg.key_sources = key_sources
                .clone()
                .map(|s| s as Arc<dyn brain_planner::executor::context::NamespaceKeySources>);
            // Ferry the operator's `[workers.auto_edge]`
            // overrides into the per-shard spawn config so the
            // AutoEdgeWorker registers with the configured knobs
            // (or stays unwired when disabled).
            spawn_cfg.auto_edge = AutoEdgeSpawnConfig {
                enabled: cfg.workers.auto_edge.enabled,
                interval_ms: cfg.workers.auto_edge.interval_ms,
                batch_size: cfg.workers.auto_edge.batch_size,
                similarity_threshold: cfg.workers.auto_edge.similarity_threshold,
                top_k: cfg.workers.auto_edge.top_k,
                ef_search: cfg.workers.auto_edge.ef_search,
                channel_capacity: cfg.workers.auto_edge.channel_capacity,
            };
            // Ferry the operator's `[workers.extractor]` TUNING overrides into
            // the per-shard spawn config. The worker's existence is derived
            // from the extractor tier gates (`[extractors.<tier>].enabled`),
            // not a separate flag here — so only tuning knobs are ferried.
            spawn_cfg.extractor = ExtractorSpawnConfig {
                interval_ms: cfg.workers.extractor.interval_ms,
                drain_per_cycle: cfg.workers.extractor.drain_per_cycle,
                channel_capacity: cfg.workers.extractor.channel_capacity,
                skip_already_extracted: cfg.workers.extractor.skip_already_extracted,
                // The resolved width, not the configured one: an operator
                // value is folded into the resolution and held to the shard's
                // request lane there, so this is the figure the process
                // reports.
                batch_size: brain_core::bounds::active().llm_fanout,
                retry_policy: brain_workers::workers::extractor::ExtractorRetryPolicy {
                    max_apply_attempts_per_memory: cfg
                        .workers
                        .extractor
                        .max_apply_attempts_per_memory,
                    provider_reachable_window_nanos: cfg
                        .workers
                        .extractor
                        .provider_reachable_window_ms
                        .saturating_mul(1_000_000),
                    transient: brain_metadata::tables::extractor_audit::TransientRetryBudget {
                        max_item_attributable_failures: cfg
                            .workers
                            .extractor
                            .max_item_attributable_failures,
                        max_attempts: cfg.workers.extractor.max_transient_attempts,
                    },
                },
                reextract_on_schema_change: cfg.workers.extractor.reextract_on_schema_change,
            };
            // Ferry the operator's `[workers.temporal_edge]`
            // overrides into the per-shard spawn config.
            spawn_cfg.temporal_edge = TemporalEdgeSpawnConfig {
                enabled: cfg.workers.temporal_edge.enabled,
                interval_ms: cfg.workers.temporal_edge.interval_ms,
                batch_size: cfg.workers.temporal_edge.batch_size,
                window_seconds: cfg.workers.temporal_edge.window_seconds,
                weight_min: cfg.workers.temporal_edge.weight_min,
                channel_capacity: cfg.workers.temporal_edge.channel_capacity,
                cross_session: cfg.workers.temporal_edge.cross_session,
                topical_threshold: cfg.workers.temporal_edge.topical_threshold,
            };
            // Ferry the operator's `[workers.causal_edge]`
            // overrides. The whitelist strings are split into
            // (namespace, name) pairs here so the spawn config never
            // carries unparsed qnames. Malformed entries (missing or
            // extra `:`) are dropped with a warn — the worker resolver
            // also tolerates this on its side via the validator.
            let causal_whitelist: Vec<(String, String)> = cfg
                .workers
                .causal_edge
                .whitelist_qnames
                .iter()
                .filter_map(|s| {
                    let (ns, name) = s.split_once(':')?;
                    if ns.is_empty() || name.is_empty() {
                        tracing::warn!(
                            qname = %s,
                            "causal_edge whitelist entry is not in `namespace:name` form; skipping",
                        );
                        return None;
                    }
                    Some((ns.to_string(), name.to_string()))
                })
                .collect();
            spawn_cfg.causal_edge = CausalEdgeSpawnConfig {
                enabled: cfg.workers.causal_edge.enabled,
                interval_ms: cfg.workers.causal_edge.interval_ms,
                batch_size: cfg.workers.causal_edge.batch_size,
                min_confidence: cfg.workers.causal_edge.min_confidence,
                whitelist_qnames: causal_whitelist,
                max_effect_memories_per_statement: cfg
                    .workers
                    .causal_edge
                    .max_effect_memories_per_statement,
                max_cause_memories_per_statement: cfg
                    .workers
                    .causal_edge
                    .max_cause_memories_per_statement,
                max_related_statements_per_entity: cfg
                    .workers
                    .causal_edge
                    .max_related_statements_per_entity,
                channel_capacity: cfg.workers.causal_edge.channel_capacity,
            };
            // Cross-encoder rerank capability gate. The operator opt-out
            // rides the same config plumbing the worker knobs above use;
            // spawn_shard hard-fails when an enabled capability can't be
            // brought up. Extraction has no such gate — all three tiers are
            // always-on (see `spawn_shard`'s tier gate).
            spawn_cfg.rerank = RerankSpawnConfig {
                enabled: cfg.rerank.enabled,
            };
            // Ferry the per-worker cadence / gate knobs from the config file,
            // which is the one place a deployment sets them.
            spawn_cfg.predicate_gc = PredicateGcSpawnConfig {
                enabled: cfg.workers.predicate_gc.enabled,
                grace_seconds: cfg.workers.predicate_gc.grace_seconds,
                period_seconds: cfg.workers.predicate_gc.period_seconds,
                dry_run: cfg.workers.predicate_gc.dry_run,
            };
            spawn_cfg.statement_reclaim = StatementReclaimSpawnConfig {
                enabled: cfg.workers.statement_reclaim.enabled,
                grace_seconds: cfg.workers.statement_reclaim.grace_seconds,
                period_seconds: cfg.workers.statement_reclaim.period_seconds,
            };
            spawn_cfg.frame_reclaim = cfg.workers.frame_reclaim.worker_config();
            spawn_cfg.frame_reclaim_knobs = cfg.workers.frame_reclaim.knobs();
            spawn_cfg.supersession_sweeper = SupersessionSweeperSpawnConfig {
                enabled: cfg.workers.supersession_sweeper.enabled,
                retention_seconds: cfg.workers.supersession_sweeper.retention_seconds,
                period_seconds: cfg.workers.supersession_sweeper.period_seconds,
                dry_run: cfg.workers.supersession_sweeper.dry_run,
            };
            spawn_cfg.ambiguity_resolver = AmbiguityResolverSpawnConfig {
                enabled: cfg.workers.ambiguity_resolver.enabled,
                interval_secs: cfg.workers.ambiguity_resolver.interval_secs,
            };
            spawn_cfg.confidence_sweep = ConfidenceSweepSpawnConfig {
                enabled: cfg.workers.confidence_sweep.enabled,
                interval_secs: cfg.workers.confidence_sweep.interval_secs,
            };
            spawn_cfg.llm_cache_sweep = LlmCacheSweepSpawnConfig {
                enabled: cfg.workers.llm_cache_sweep.enabled,
                interval_secs: cfg.workers.llm_cache_sweep.interval_secs,
            };
            spawn_cfg.extractor_tuning = ExtractorTuningSpawnConfig {
                resolver_embed_threshold: cfg.extractors.resolver.embed_threshold,
                hype_num_questions: cfg.extractors.hype.num_questions,
            };
            // The deployment's shard count. A shard reads only its own
            // data, so handlers need this to say whether a per-shard answer
            // is the whole answer (`SPACE_LIST.cross_shard_complete`).
            spawn_cfg.total_shards = cfg.storage.shards();
            // Ferry the per-shard WAL configuration.
            spawn_cfg.wal_config = crate::shard::wal_config_for(
                brain_core::bounds::active(),
                cfg.shard.wal_segment_size_bytes,
            );
            // Ferry the tantivy commit cadence.
            spawn_cfg.index = IndexSpawnConfig {
                tantivy_commit_n: cfg.index.tantivy_commit_n,
                tantivy_commit_ms: cfg.index.tantivy_commit_ms,
            };
            configs.push(spawn_cfg);
        }

        std::thread::scope(|scope| {
            let initializers: Vec<_> = configs
                .into_iter()
                .enumerate()
                .map(|(shard_id, spawn_cfg)| {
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
        }

        impl ScriptedTransport {
            fn new(answers: Vec<Result<EmbedHttpResponse, brain_embed::EmbedError>>) -> Arc<Self> {
                Arc::new(Self {
                    answers: Mutex::new(answers.into()),
                    calls: Mutex::new(0),
                })
            }

            /// An endpoint that answers both probes with the same rows, which
            /// is what a stable endpoint does.
            fn stable(lanes: usize) -> Arc<Self> {
                Self::stable_at(lanes, 0)
            }

            /// A stable endpoint whose rows are `offset`'s rows: another offset
            /// is another model.
            fn stable_at(lanes: usize, offset: usize) -> Arc<Self> {
                let rows = probe_rows(lanes, offset);
                Self::new(vec![Self::answer(&rows), Self::answer(&rows)])
            }

            /// A stable endpoint serving `offset`'s rows at bfloat16 precision:
            /// the same model on a self-hosted kernel.
            fn stable_bf16(lanes: usize, offset: usize) -> Arc<Self> {
                let rows = bf16(&probe_rows(lanes, offset));
                Self::new(vec![Self::answer(&rows), Self::answer(&rows)])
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
                Ok(EmbedHttpResponse {
                    status: 200,
                    retry_after_ms: 0,
                    body: serde_json::to_vec(&serde_json::json!({
                        "object": "list",
                        "data": data,
                    }))
                    .expect("a response body"),
                })
            }

            fn status(status: u16) -> Result<EmbedHttpResponse, brain_embed::EmbedError> {
                Ok(EmbedHttpResponse {
                    status,
                    retry_after_ms: 0,
                    body: b"from the endpoint".to_vec(),
                })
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

        /// Build the hosted path over a scripted transport.
        fn build(
            cfg: &crate::config::EmbedderConfig,
            data_dir: &std::path::Path,
            transport: Arc<ScriptedTransport>,
        ) -> Result<BoundEmbedder, EmbedderInitError> {
            let crate::config::EmbedderConfig::Openai(entry) = cfg;
            let endpoint = entry.endpoint().expect("a well-formed endpoint");
            futures_lite::future::block_on(build_api_dispatcher(
                entry,
                endpoint,
                data_dir,
                1 << 20,
                transport as Arc<dyn brain_llm::EmbedTransport>,
            ))
        }

        /// A deployment on a hosted embedder needs no weights in its image:
        /// nothing is read from the model directory, and the dispatcher it
        /// gets stamps the endpoint's vector space, which is what the arena
        /// binds and every later write is checked against.
        #[test]
        fn a_hosted_embedder_builds_without_a_model_on_disk() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key\n"));
            let built = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("a hosted embedder needs no weights");
            assert_eq!(
                built.dispatcher.fingerprint(),
                brain_embed::compute_api_fingerprint(
                    measured_identity(brain_embed::VECTOR_DIM, 0).as_str(),
                    brain_embed::VECTOR_DIM as u32,
                    true,
                ),
            );
            assert_eq!(
                built.identity,
                measured_identity(brain_embed::VECTOR_DIM, 0),
                "the bound identity reaches every shard",
            );
        }

        /// The bound reaches the shard through the cache the shard actually
        /// holds, so a hosted embedder's own number must survive the wrapper.
        #[test]
        fn a_hosted_embedder_keeps_its_pass_bound_through_the_cache() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let built = build(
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
            assert!(err.contains("embed.key"), "{err}");
            assert_eq!(
                *transport.calls.lock().expect("the call count"),
                0,
                "no probe may be sent without a key",
            );
        }

        /// The reason the probe exists. An endpoint that ignores `dimensions`
        /// is caught before the arena binds anything, and the refusal names
        /// both numbers.
        #[test]
        fn an_endpoint_that_ignores_dimensions_refuses_the_boot() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let err = match build(&cfg, dir.path(), ScriptedTransport::stable(1536)) {
                Ok(_) => panic!("an endpoint that ignores dimensions must refuse the boot"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains(&brain_embed::VECTOR_DIM.to_string()), "{err}");
            assert!(err.contains("1536"), "{err}");
        }

        #[test]
        fn a_rejected_key_refuses_the_boot() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let err = match build(
                &cfg,
                dir.path(),
                ScriptedTransport::once(ScriptedTransport::status(401)),
            ) {
                Ok(_) => panic!("a refused key must refuse the boot"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("401"), "{err}");
        }

        /// A first boot has no space of its own and no space recorded, so a
        /// throttle refuses rather than binding the arena to a guess.
        #[test]
        fn a_throttled_first_boot_refuses_rather_than_binding_a_guess() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let err = match build(
                &cfg,
                dir.path(),
                ScriptedTransport::once(ScriptedTransport::status(429)),
            ) {
                Ok(_) => panic!("a first boot cannot bind a space it did not measure"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("429"), "{err}");
            assert!(
                crate::embed_binding::bound_vector_space(dir.path())
                    .expect("readable")
                    .is_none(),
                "a refused boot must bind nothing",
            );
        }

        /// A provider's bad minute must not take a healthy deployment down. A
        /// later boot's arena is already bound, so the recorded space serves
        /// and the first write finds out.
        #[test]
        fn a_throttled_later_boot_keeps_the_space_it_is_bound_to() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let first = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("the first boot binds the space it measured");
            let later = build(
                &cfg,
                dir.path(),
                ScriptedTransport::once(ScriptedTransport::status(429)),
            )
            .expect("a transient must not condemn a bound deployment");
            assert_eq!(
                later.dispatcher.fingerprint(),
                first.dispatcher.fingerprint(),
                "an unverifiable boot keeps the arena's own space",
            );
            assert_eq!(later.identity, first.identity);
        }

        /// A 30x reaches the dispatcher as a status, because the transport does
        /// not follow one with the credential attached.
        #[test]
        fn a_redirecting_endpoint_refuses_the_boot() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let err = match build(
                &cfg,
                dir.path(),
                ScriptedTransport::once(ScriptedTransport::status(302)),
            ) {
                Ok(_) => panic!("a redirect is not an embeddings response"),
                Err(e) => e.to_string(),
            };
            assert!(err.contains("302"), "{err}");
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
            let err = entry.endpoint().expect_err("cleartext").to_string();
            assert!(err.contains("cleartext"), "{err}");
        }

        /// The first boot records what it measured, so every later boot has a
        /// space to hold the endpoint to.
        #[test]
        fn the_first_boot_records_the_space_it_measured() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            assert!(
                crate::embed_binding::bound_vector_space(dir.path())
                    .expect("readable")
                    .is_none(),
                "nothing is bound before the first boot",
            );
            let built = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("a hosted embedder");
            let bound = crate::embed_binding::bound_vector_space(dir.path())
                .expect("readable")
                .expect("the first boot bound a space");
            assert_eq!(
                bound.identity,
                measured_identity(brain_embed::VECTOR_DIM, 0)
            );
            assert_eq!(built.identity, bound.identity);
        }

        /// The change this scheme exists for. A self-hosted endpoint serving
        /// the same model at bfloat16 precision moves every lane's low bits,
        /// and is the same vector space: the deployment boots, and the arena's
        /// sixteen bytes do not move.
        #[test]
        fn a_later_boot_against_a_bf16_endpoint_keeps_the_same_fingerprint() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            let first = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("the first boot binds the space it measured");
            assert_ne!(
                bf16(&probe_rows(brain_embed::VECTOR_DIM, 0)),
                probe_rows(brain_embed::VECTOR_DIM, 0),
                "the test proves nothing unless the precision change moved the rows",
            );
            let later = build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable_bf16(brain_embed::VECTOR_DIM, 0),
            )
            .expect("a precision change is not another model");
            assert_eq!(
                later.dispatcher.fingerprint(),
                first.dispatcher.fingerprint(),
            );
            assert_eq!(later.identity, first.identity);
        }

        /// An endpoint answering another model's rows refuses the boot, and
        /// the refusal names both spaces: the one the arena holds and the one
        /// the endpoint serves.
        #[test]
        fn a_later_boot_against_another_vector_space_refuses_naming_both() {
            let dir = tempfile::tempdir().expect("a temp dir");
            let cfg = hosted(BASE_URL, key_at(dir.path(), "sk-not-a-real-key"));
            build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable(brain_embed::VECTOR_DIM),
            )
            .expect("the first boot binds the space it measured");
            let err = match build(
                &cfg,
                dir.path(),
                ScriptedTransport::stable_at(brain_embed::VECTOR_DIM, 5),
            ) {
                Ok(_) => panic!("another model's rows must refuse the boot"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains(measured_identity(brain_embed::VECTOR_DIM, 0).as_str()),
                "the refusal must name the space the arena holds: {err}",
            );
            assert!(
                err.contains(measured_identity(brain_embed::VECTOR_DIM, 5).as_str()),
                "the refusal must name the space the endpoint serves: {err}",
            );
            assert!(err.contains("cosine"), "{err}");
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
