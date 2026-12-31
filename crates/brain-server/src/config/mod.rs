//! Typed configuration for `brain-server`.
//!
//! # Precedence
//!
//! From lowest to highest: compiled defaults < TOML file < `BRAIN__`
//! process environment overrides. Override values are trimmed of surrounding
//! whitespace before use. Blank values are ignored.
//! The TOML path is selected in this order: `--config`, nonblank
//! `BRAIN_CONFIG`, then `config/dev.toml` relative to the working directory.
//! Env overrides follow the `BRAIN__SECTION__FIELD=value` pattern
//! (double underscore separates nesting). The binary never reads a `.env` file.
//!
//! The admin controller can update the logging level and format and the
//! statistics and embedder-cache eviction cadences on a running server.

#[cfg(target_os = "linux")]
mod live;
#[cfg(target_os = "linux")]
pub use live::{LiveConfig, LiveConfigEdit, LiveConfigError, ReloadReport};

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer, Serialize};

use brain_core::bounds::MAX_STATEMENT_VECTORS_PER_RECORD;
#[cfg(target_os = "linux")]
use brain_core::bounds::{MachineBounds, StatementVectorBounds};
use brain_core::retry_backoff::RetryBackoff;
use brain_core::{DEFAULT_HISTORY_MAX_AGE_NANOS, DEFAULT_HISTORY_MAX_ENTRIES_PER_MEMORY};
#[cfg(target_os = "linux")]
use brain_metadata::{cascade::ForgetGrace, HistoryRetention};
#[cfg(target_os = "linux")]
use brain_planner::executor::StatementVectorWidth;
use brain_planner::query::RecallTarget;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};

// The built-in cadence table and the worker kinds it is keyed on. Linux-only
// because the worker crate runs on Glommio.
#[cfg(target_os = "linux")]
use brain_workers::{WorkerConfig, WorkerKind};

// The shipped worker defaults, owned by `brain_core::worker_defaults` so the
// portable config parser and CLI read the same values on every host.
mod worker_defaults {
    pub use brain_core::worker_defaults::*;
    pub const FRAME_RECLAIM_ENABLED: bool = true;
    pub const FRAME_RECLAIM_PERIOD_SECONDS: u64 = 86_400;
    pub const FRAME_RECLAIM_BATCH_SIZE: usize = 16;
}

#[cfg(target_os = "linux")]
mod worker_retry_defaults {
    use brain_metadata::tables::extractor_audit::TransientRetryBudget;
    use brain_workers::workers::extractor::ExtractorRetryPolicy;

    pub fn extractor_max_apply_attempts_per_memory() -> u32 {
        ExtractorRetryPolicy::default().max_apply_attempts_per_memory
    }
    pub fn extractor_provider_reachable_window_ms() -> u64 {
        ExtractorRetryPolicy::default().provider_reachable_window_nanos / 1_000_000
    }
    pub fn extractor_max_item_attributable_failures() -> u8 {
        TransientRetryBudget::default().max_item_attributable_failures
    }
    pub fn extractor_max_transient_attempts() -> u8 {
        TransientRetryBudget::default().max_attempts
    }
}

#[cfg(not(target_os = "linux"))]
mod worker_retry_defaults {
    // Stand-ins for the extraction retry policy, which lives in the worker
    // crate and so is unreachable here. A host without the workers never runs
    // the pipeline these bound; it only parses and prints the config.
    pub fn extractor_max_apply_attempts_per_memory() -> u32 {
        3
    }
    pub fn extractor_provider_reachable_window_ms() -> u64 {
        900_000
    }
    pub fn extractor_max_item_attributable_failures() -> u8 {
        5
    }
    pub fn extractor_max_transient_attempts() -> u8 {
        48
    }
}

// ----------------------------------------------------------------------------
// Top-level Config
// ----------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub server: ServerConfig,
    pub storage: StorageConfig,
    pub shard: ShardConfig,
    #[serde(default)]
    pub bounds: BoundsConfig,
    pub hnsw: HnswConfig,
    pub embedder: EmbedderConfig,
    /// Cross-encoder rerank capability. **Defaults to disabled**
    /// (`default_rerank_enabled() == false`).
    ///
    /// While disabled, every recall orders by RRF alone and no request is
    /// refused — rerank has no per-request toggle. `GET_CAPABILITIES`
    /// reports `rerank: false`, which is how a caller knows whether the
    /// results it holds were reranked.
    ///
    /// Enabling rerank requires a build with the `rerank` feature and a
    /// cross-encoder model. Otherwise shard startup refuses the configuration.
    #[serde(default)]
    pub rerank: RerankConfig,
    /// Extractor pipeline tuning.
    #[serde(default)]
    pub extractors: ExtractorsConfig,
    #[serde(default)]
    pub extraction: ExtractionConfig,
    #[serde(default)]
    pub workers: WorkersConfig,
    #[serde(default)]
    pub memory: MemoryConfig,
    /// Index-pipeline tuning (tantivy commit cadence). Section may be
    /// omitted; every field defaults.
    #[serde(default)]
    pub index: IndexConfig,
    #[serde(default)]
    pub retrieval: RetrievalConfig,
    #[serde(default, skip_serializing)]
    pub statement_vectors: StatementVectorsConfig,
    #[serde(default)]
    pub monitoring: MonitoringConfig,
    /// Operator admin-plane config. Boot preflight requires a nonblank token.
    #[serde(default)]
    pub admin: AdminConfig,
    /// Default model id for every LLM consumer (the
    /// extractor's LLM tier, the entity disambiguator, consolidation),
    /// plus how stored tenant credentials are sealed. It holds no
    /// provider credential: each namespace registers its own. Section
    /// may be omitted; `BRAIN__LLM__MODEL` overrides the model id.
    #[serde(default)]
    pub llm: LlmConfig,
    /// Where a tenant's registered provider endpoint may be reached. Section
    /// may be omitted; omitted, no private range is reachable and the
    /// loopback is.
    #[serde(default)]
    pub egress: EgressConfig,
    /// Where the key material under this deployment's key-encryption key
    /// lives: every space key, every subject data key, every row-key
    /// wrapping, and the signed destruction log they are opened against.
    ///
    /// Section may be omitted, and omitted the deployment holds **no key
    /// material**: it provisions no space, mints no key and refuses the
    /// entity graph, naming that cause. Nothing is generated to stand in for
    /// it — a deletion guarantee that cannot be honoured must not be offered.
    #[serde(default)]
    pub keystore: KeystoreConfig,
}

/// Startup ceilings for machine-sized resources.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct BoundsConfig {
    /// Overrides the measured default for prepared memories per shard.
    pub inflight_memories_ceiling: Option<usize>,
    /// Lowers the bytes one shard's exact-space derivations may hold in
    /// flight below the share sensed from the machine's memory.
    pub derivation_preparation_bytes: Option<u64>,
}

/// Startup settings for memory lifecycle and listing.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, default)]
pub struct MemoryConfig {
    /// Maximum listing candidates visited per page.
    #[serde(deserialize_with = "deserialize_list_visit_budget")]
    list_visit_budget: NonZeroUsize,
    /// Soft-forget retention in whole seconds.
    #[serde(
        deserialize_with = "deserialize_forget_grace",
        serialize_with = "serialize_forget_grace"
    )]
    forget_grace: ConfigForgetGrace,
    #[serde(deserialize_with = "deserialize_history_max_entries")]
    max_entries_per_memory: NonZeroU32,
    /// Maximum history age in whole seconds on the configuration surface.
    #[serde(
        rename = "max_age",
        deserialize_with = "deserialize_history_max_age",
        serialize_with = "serialize_history_max_age"
    )]
    max_age_nanos: NonZeroU64,
    /// The fraction of the exact top-k a disk IVF probe is planned and
    /// calibrated to return, in (0, 1).
    #[serde(
        deserialize_with = "deserialize_ivf_recall_target",
        serialize_with = "serialize_ivf_recall_target"
    )]
    ivf_recall_target: IvfRecallTarget,
}

/// The disk IVF recall target as configured. Equality compares the
/// fraction's bits, so the configuration keeps a total equality.
#[derive(Clone, Copy, Debug)]
struct IvfRecallTarget(RecallTarget);

impl PartialEq for IvfRecallTarget {
    fn eq(&self, other: &Self) -> bool {
        self.0.fraction().to_bits() == other.0.fraction().to_bits()
    }
}

impl Eq for IvfRecallTarget {}

/// The disk tier design's recall target (disk-tier design §6.2): a probe
/// returns at least 95% of the exact top-k on average.
const DEFAULT_IVF_RECALL_TARGET: f32 = 0.95;

#[cfg(target_os = "linux")]
type ConfigForgetGrace = ForgetGrace;
#[cfg(not(target_os = "linux"))]
type ConfigForgetGrace = std::time::Duration;

impl Default for MemoryConfig {
    fn default() -> Self {
        #[cfg(target_os = "linux")]
        let forget_grace = ForgetGrace::DEFAULT;
        #[cfg(not(target_os = "linux"))]
        let forget_grace = std::time::Duration::from_secs(7 * 24 * 3600);
        Self {
            list_visit_budget: NonZeroUsize::new(4_096).unwrap(),
            forget_grace,
            max_entries_per_memory: DEFAULT_HISTORY_MAX_ENTRIES_PER_MEMORY,
            max_age_nanos: DEFAULT_HISTORY_MAX_AGE_NANOS,
            ivf_recall_target: IvfRecallTarget(
                RecallTarget::new(DEFAULT_IVF_RECALL_TARGET).expect("0.95 is a recall fraction"),
            ),
        }
    }
}

impl MemoryConfig {
    #[must_use]
    pub const fn list_visit_budget(&self) -> NonZeroUsize {
        self.list_visit_budget
    }

    #[cfg(target_os = "linux")]
    #[must_use]
    pub const fn forget_grace(&self) -> ForgetGrace {
        self.forget_grace
    }

    /// The recall fraction disk IVF probes are planned and calibrated to reach.
    #[must_use]
    pub const fn ivf_recall_target(&self) -> RecallTarget {
        self.ivf_recall_target.0
    }

    #[cfg(target_os = "linux")]
    pub const fn history_retention(&self) -> HistoryRetention {
        HistoryRetention::new(self.max_entries_per_memory, self.max_age_nanos)
    }

    #[cfg(target_os = "linux")]
    pub fn log_boot(&self) {
        tracing::info!(
            max_entries_per_memory = self.max_entries_per_memory.get(),
            max_age_secs = history_age_seconds(self.max_age_nanos),
            forget_grace_secs = self.forget_grace.duration().as_secs(),
            list_visit_budget = self.list_visit_budget().get(),
            ivf_recall_target = f64::from(self.ivf_recall_target().fraction()),
            "memory lifecycle configured"
        );
    }
}

const NANOS_PER_SECOND: u64 = 1_000_000_000;

fn deserialize_ivf_recall_target<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<IvfRecallTarget, D::Error> {
    let refused = || {
        serde::de::Error::custom(
            "memory.ivf_recall_target must be a fraction strictly between 0 and 1",
        )
    };
    let fraction = f32::deserialize(deserializer).map_err(|_| refused())?;
    // A target of 1 asks every probe to read every list: that is the exact scan.
    if !(fraction > 0.0 && fraction < 1.0) {
        return Err(refused());
    }
    RecallTarget::new(fraction)
        .map(IvfRecallTarget)
        .ok_or_else(refused)
}

fn serialize_ivf_recall_target<S: serde::Serializer>(
    target: &IvfRecallTarget,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_f32(target.0.fraction())
}

fn deserialize_list_visit_budget<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<NonZeroUsize, D::Error> {
    NonZeroUsize::deserialize(deserializer).map_err(|_| {
        serde::de::Error::custom("memory.list_visit_budget must be a positive integer")
    })
}

fn deserialize_history_max_entries<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<NonZeroU32, D::Error> {
    NonZeroU32::deserialize(deserializer).map_err(|_| {
        serde::de::Error::custom(
            "memory.max_entries_per_memory must be an integer in 1..=4294967295",
        )
    })
}

fn deserialize_history_max_age<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<NonZeroU64, D::Error> {
    let seconds = NonZeroU64::deserialize(deserializer).map_err(|_| {
        serde::de::Error::custom("memory.max_age must be a positive integer in seconds")
    })?;
    seconds
        .checked_mul(NonZeroU64::new(NANOS_PER_SECOND).unwrap())
        .ok_or_else(|| {
            serde::de::Error::custom("memory.max_age exceeds the Unix timestamp nanosecond range")
        })
}

const fn history_age_seconds(age: NonZeroU64) -> u64 {
    age.get() / NANOS_PER_SECOND
}

fn serialize_history_max_age<S: serde::Serializer>(
    age: &NonZeroU64,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.serialize_u64(history_age_seconds(*age))
}

fn deserialize_forget_grace<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<ConfigForgetGrace, D::Error> {
    let seconds = u64::deserialize(deserializer).map_err(|_| {
        <D::Error as serde::de::Error>::custom(
            "memory.forget_grace must be a nonnegative integer in seconds",
        )
    })?;
    let duration = std::time::Duration::from_secs(seconds);
    #[cfg(target_os = "linux")]
    let resolved = ForgetGrace::new(duration);
    #[cfg(not(target_os = "linux"))]
    let resolved = u64::try_from(duration.as_nanos()).map(|_| duration);
    resolved.map_err(|_| {
        serde::de::Error::custom("memory.forget_grace exceeds the Unix timestamp nanosecond range")
    })
}

fn serialize_forget_grace<S: serde::Serializer>(
    grace: &ConfigForgetGrace,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[cfg(target_os = "linux")]
    let duration = grace.duration();
    #[cfg(not(target_os = "linux"))]
    let duration = grace;
    serializer.serialize_u64(duration.as_secs())
}

/// `[keystore]` TOML section — where the key tree below the deployment KEK
/// lives, and where a destruction is recorded before it becomes an absence.
///
/// Three things are configured, in the shape `kek_file` already uses: the
/// keystore directory, the write-once replica the destruction log is
/// replicated to, and the Ed25519 seed the engine signs destruction records
/// with.
///
/// **The key-encryption key is the deployment's existing one**, not a fourth
/// knob: `[llm.credentials] kek` when set, else the key file `kek_file`
/// creates in the data directory. One deployment has one KEK, and a second
/// one would mean two roots of trust where the design names a single key
/// above the space keys. The knob's name predates this use and reads as
/// though it covered only provider credentials; it does not, and an operator
/// who rotates it rotates what wraps every space key.
///
/// `dir` unset is the no-key-material state, and it is a refusal rather than
/// a default: the entity graph is unavailable and every space provisioning
/// is refused, loudly, at startup. `dir` set with `replica_dir` unset is a
/// configuration error, not a weaker mode — a destruction is a record in
/// write-once storage before it is an absence in the keystore, so a keystore
/// with nowhere to replicate to could not honour an erasure.
#[derive(Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct KeystoreConfig {
    /// Directory holding this deployment's keystore files, one per
    /// namespace. Override with `BRAIN__KEYSTORE__DIR`.
    ///
    /// Unset: the deployment holds no key material.
    #[serde(default)]
    pub dir: Option<PathBuf>,

    /// Directory the destruction log is replicated to, under custody the
    /// engine does not hold. Append-only: a record there cannot be deleted
    /// by the party the proof is against.
    ///
    /// A local directory is as much as a filesystem can enforce against the
    /// operator who owns it; separate custody in a deployment is an
    /// immutable bucket with a retention lock, and reaching one is an
    /// operator's mount, not a dependency of this process.
    #[serde(default)]
    pub replica_dir: Option<PathBuf>,

    /// The destruction log's Ed25519 signing seed, as 64 hex characters.
    /// Surrounding whitespace is trimmed and a blank value is treated as unset.
    /// Override with `BRAIN__KEYSTORE__SIGNING_SEED`.
    ///
    /// Unset, the seed is loaded from — or created in — `dir`, exactly as
    /// the key-encryption key is loaded from or created in the data
    /// directory. The signature is what separates a destruction record from
    /// the operator's own note about their own conduct, so a seed that
    /// changed between restarts would make every earlier receipt
    /// unverifiable.
    #[serde(default)]
    pub signing_seed: Option<String>,
}

/// Redact the signing seed: it is what lets anything sign a destruction
/// record in this engine's name.
impl std::fmt::Debug for KeystoreConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeystoreConfig")
            .field("dir", &self.dir)
            .field("replica_dir", &self.replica_dir)
            .field(
                "signing_seed",
                &self.signing_seed.as_ref().map(|_| "[redacted]"),
            )
            .finish()
    }
}

/// `[llm]` TOML section. The default model id for every LLM consumer in
/// the server, and the sealing key for stored tenant credentials. No
/// provider key lives here. The provider is derived from the model id
/// prefix, so adding one is a routing-table entry, not a new config key.
/// Both fields are optional; `BRAIN__LLM__MODEL` wins when present.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LlmConfig {
    /// Model id a tenant's extraction runs on when their registered
    /// credential does not name one. Override with `BRAIN__LLM__MODEL`.
    ///
    /// There is deliberately no key here. A deployment holds no provider
    /// credential of its own: each namespace registers one and Brain's
    /// model-backed stages bill to it.
    #[serde(default)]
    pub model: Option<String>,
    /// `[llm.credentials]` — how stored tenant credentials are sealed.
    #[serde(default)]
    pub credentials: LlmCredentialsConfig,
    /// Idle keep-alive lifetime for connections to provider origins.
    pub pool_idle_timeout_secs: std::num::NonZeroU32,
    /// `[llm.call_ceilings."<endpoint>"]` — `"<model>" = <calls>`: the most
    /// calls one provider key on that endpoint and model may hold at once.
    /// A key with none grows its window to the ceiling derived from the
    /// machine's derivation budget.
    pub call_ceilings: brain_llm::providers::limiter::KeyCeilings,
    /// `[llm.embed_request_limits."<endpoint>"."<model>"]` — `inputs` and
    /// `tokens`: what one embedding request on that endpoint and model may
    /// carry. A limit not named keeps the provider's documented one.
    pub embed_request_limits: brain_llm::EmbedRequestLimits,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            model: None,
            credentials: LlmCredentialsConfig::default(),
            pool_idle_timeout_secs: std::num::NonZeroU32::new(
                brain_llm::egress::DEFAULT_POOL_IDLE_TIMEOUT_SECS,
            )
            .expect("positive provider idle timeout"),
            call_ceilings: brain_llm::providers::limiter::KeyCeilings::default(),
            embed_request_limits: brain_llm::EmbedRequestLimits::default(),
        }
    }
}

/// `[llm.credentials]` — where the key that seals stored tenant credentials
/// comes from.
#[derive(Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LlmCredentialsConfig {
    /// The sealing key, as 64 hex characters.
    /// Surrounding whitespace is trimmed and a blank value is treated as unset.
    /// Override with `BRAIN__LLM__CREDENTIALS__KEK`.
    ///
    /// Unset, Brain generates one into the data directory on first boot, so a
    /// fresh install seals tenant keys with no operator configuration. That
    /// protects a copied volume or a backup archive, because neither carries
    /// the key file; it does not protect against someone holding the whole
    /// data directory. Supplying a key here is what keeps the sealing key
    /// somewhere Brain's disk is not.
    #[serde(default)]
    pub kek: Option<String>,
}

/// Redact the sealing key from `Debug` output: it is what makes every stored
/// tenant credential readable.
impl std::fmt::Debug for LlmCredentialsConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmCredentialsConfig")
            .field("kek", &self.kek.as_ref().map(|_| "[redacted]"))
            .finish()
    }
}

/// Egress policy for tenant provider destinations.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EgressConfig {
    /// Permit HTTP, loopback and private destinations for local development.
    #[serde(default)]
    pub allow_local_base_url: bool,
}

impl EgressConfig {
    #[must_use]
    pub fn policy(&self) -> brain_llm::EgressPolicy {
        if self.allow_local_base_url {
            brain_llm::EgressPolicy::Development
        } else {
            brain_llm::EgressPolicy::Hosted
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    pub listen_addr: SocketAddr,
    pub metrics_addr: SocketAddr,
    pub admin_addr: SocketAddr,
    #[serde(default)]
    pub tls: TlsConfig,
    /// Whether a loopback peer on the cleartext data-plane port counts as a
    /// confidential transport for registering a provider key.
    ///
    /// Off by default: a loopback peer is not confidential, and a provider
    /// key is accepted over TLS only. A same-host forwarder (socat,
    /// `kubectl port-forward`, a plain TCP proxy) makes every remote client
    /// appear as a loopback peer, so its key would cross the network in
    /// cleartext. Turn it on only when nothing forwards to the port.
    #[serde(default = "default_loopback_confidential")]
    pub loopback_confidential: bool,
    /// Milliseconds a request may take when its client sends no `timeout_ms`
    /// of its own; every wait the request causes ends by then. Default
    /// 30 000: Brain's callers are the HTTP edge, whose request timeout
    /// defaults to 30 s, and native clients, whose connection read timeout is
    /// 30 s, so work past it produces an answer nobody reads.
    #[serde(default = "default_request_deadline_ms")]
    pub request_deadline_ms: std::num::NonZeroU32,
    /// Milliseconds a restart may spend replaying the log. The checkpoint
    /// interval is derived from it, the replay throughput and the measured
    /// checkpoint duration.
    /// Default 5 000.
    #[serde(default = "default_boot_replay_budget_ms")]
    pub boot_replay_budget_ms: std::num::NonZeroU32,
}

fn default_loopback_confidential() -> bool {
    false
}

fn default_request_deadline_ms() -> std::num::NonZeroU32 {
    let default = brain_core::deadline::ServiceDeadline::DEFAULT.duration();
    u32::try_from(default.as_millis())
        .ok()
        .and_then(std::num::NonZeroU32::new)
        .expect("the shipped service deadline is a nonzero u32 of milliseconds")
}

fn default_boot_replay_budget_ms() -> std::num::NonZeroU32 {
    u32::try_from(brain_core::bounds::DEFAULT_BOOT_REPLAY_BUDGET.as_millis())
        .ok()
        .and_then(std::num::NonZeroU32::new)
        .expect("the shipped boot replay budget is a nonzero u32 of milliseconds")
}

impl ServerConfig {
    /// Whether the listener binds to loopback, including IPv4-mapped IPv6 loopback.
    pub fn listens_on_loopback(&self) -> bool {
        self.listen_addr.ip().to_canonical().is_loopback()
    }

    /// How long a restart may spend replaying the log.
    pub fn boot_replay_budget(&self) -> std::time::Duration {
        std::time::Duration::from_millis(u64::from(self.boot_replay_budget_ms.get()))
    }

    /// The deadline of a request whose client sends none.
    pub fn request_deadline(&self) -> brain_core::deadline::ServiceDeadline {
        brain_core::deadline::ServiceDeadline::new(std::time::Duration::from_millis(u64::from(
            self.request_deadline_ms.get(),
        )))
        .expect("a nonzero request deadline")
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TlsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub cert: Option<PathBuf>,
    #[serde(default)]
    pub key: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StorageConfig {
    pub data_dir: PathBuf,
    /// Shards to run, as the OPERATOR asked for it.
    ///
    /// `None` means they did not ask, and the server sizes itself to the
    /// machine. Kept as intent rather than a resolved number because the two
    /// are treated differently on an existing data directory: a pinned count
    /// that disagrees with what the directory holds is an error, while an
    /// unpinned one simply yields to the record. `main` overwrites this with
    /// the resolved value once `storage_layout::admit_space_layout` has decided, so
    /// everything downstream reads one agreed number.
    #[serde(default)]
    pub shard_count: Option<usize>,
}

/// How many shards to run when the operator has not pinned a count.
///
/// One per available core less one, floored at one: a shard owns a glommio
/// executor and that executor owns a core, and the core held back is for the
/// network and admin runtimes, which do not run on a shard executor and
/// would otherwise contend with one. `available_parallelism` reads the
/// cgroup quota on Linux, so a container limited to two CPUs gets one shard
/// rather than a count sized to the host.
#[must_use]
pub fn shards_for_this_machine() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .saturating_sub(1)
        .max(1)
}

impl StorageConfig {
    /// The shard count to use — the operator's, or one sized to this machine.
    ///
    /// Only meaningful before `storage_layout::admit_space_layout` has run; afterwards
    /// `shard_count` is `Some` and this just unwraps it.
    #[must_use]
    pub fn shards(&self) -> usize {
        self.shard_count.unwrap_or_else(shards_for_this_machine)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ShardConfig {
    #[serde(deserialize_with = "deserialize_human_bytes")]
    pub arena_capacity_bytes: u64,
    #[serde(deserialize_with = "deserialize_human_bytes")]
    pub wal_segment_size_bytes: u64,
    /// The share of write embedding passes, in percent, that may send one
    /// hedge when a pass is still open past the delay the shard observed
    /// for passes of its size. `0` sends no hedge. Refused above
    /// [`brain_ops::MAX_WRITE_EMBED_HEDGE_PERCENT`]. Default
    /// [`brain_ops::DEFAULT_WRITE_EMBED_HEDGE_PERCENT`].
    #[serde(default = "default_write_embed_hedge_percent")]
    pub write_embed_hedge_percent: u8,
}

fn default_write_embed_hedge_percent() -> u8 {
    brain_ops::DEFAULT_WRITE_EMBED_HEDGE_PERCENT
}

impl ShardConfig {
    /// When a write window's embedding pass sends its hedge.
    pub fn write_embed_hedge(&self) -> Result<brain_ops::WriteEmbedHedge, ConfigError> {
        brain_ops::WriteEmbedHedge::from_percent(self.write_embed_hedge_percent)
            .map_err(|e| ConfigError::Invariant(format!("shard.write_embed_hedge_percent: {e}")))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct HnswConfig {
    pub m: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    /// Multiplier deriving the search beam from the requested `k` when a
    /// query gives no explicit `ef`: the beam is `max(ef_search, k *
    /// ef_factor)`. Range `1..=16`, validated in
    /// [`brain_index::IndexParams::validate`].
    ///
    /// Defaults to `1`: `ef_search` alone decides the beam. Raising it
    /// costs read work in proportion to `k`.
    #[serde(default = "default_ef_factor")]
    pub ef_factor: usize,
    /// Maximum number of occupied or reserved pending slots per shard.
    #[serde(default)]
    pub pending_capacity: brain_index::PendingCapacity,
}

/// `1`. See [`HnswConfig::ef_factor`].
fn default_ef_factor() -> usize {
    1
}

impl HnswConfig {
    /// The index parameters this section describes.
    ///
    /// Lives here, not inline in `main.rs`, so it is reachable from a test.
    /// The bug this guards against is a field that exists in `[hnsw]` and
    /// never arrives at the index: that was true of EVERY field here until
    /// the shard started carrying `index_params`, and it was invisible
    /// because the config defaults match `IndexParams::default()`.
    ///
    /// `ef_search_max` is deliberately not configurable — it is the clamp on
    /// per-query `ef` overrides, so taking it from `IndexParams::default()` keeps the
    /// ceiling a property of the build rather than something a config can
    /// raise.
    #[must_use]
    pub fn index_params(&self) -> brain_index::IndexParams {
        brain_index::IndexParams {
            m: self.m,
            ef_construction: self.ef_construction,
            ef_search: self.ef_search,
            ef_search_max: brain_index::IndexParams::default().ef_search_max,
            ef_factor: self.ef_factor,
        }
    }
}

/// The hosted OpenAI-compatible embedder configuration.
///
/// Holds **no credential**: the key's source is named here and read at
/// startup, so no provider key is ever written to a committed TOML and none
/// appears in `GET /v1/config`, which serialises this struct.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OpenaiEmbedderConfig {
    /// Everything a request path is appended to, e.g.
    /// `https://api.openai.com/v1` or
    /// `https://api.betterrate.staging.scalerailabs.com/v1`. Whatever answers
    /// there must answer the OpenAI embeddings shape.
    ///
    /// `https` is required, except against `localhost`, `127.0.0.1`, `[::1]`
    /// or a `.localhost` name, where a local vLLM or Ollama is reached without
    /// a certificate. A credential is never sent over cleartext to anything
    /// else, private address or not.
    pub base_url: String,

    /// Model id as this endpoint spells it, e.g. `text-embedding-3-small`. A
    /// proxy may expose the same model under another name. The name does not
    /// identify a vector space; the rows the endpoint returns do.
    pub model: String,

    /// Lanes this endpoint is asked to answer in.
    ///
    /// Must be [`brain_embed::VECTOR_DIM`]. Vector frames,
    /// the HNSW graph and the `ENCODE_VECTOR_DIRECT` wire contract are all
    /// built for that width, so another value is refused at load rather than
    /// failing every write. A width the named model does not answer in is
    /// refused at load too, naming the set it does. Whether the endpoint
    /// honours it is not taken on trust: it is measured by the startup probe.
    #[serde(default = "default_embedder_dimensions")]
    pub dimensions: u32,

    /// Environment variable holding this endpoint's key.
    ///
    /// Exactly one of this and `key_file` must be set. Neither names a secret:
    /// one is a variable name, the other a path, so a leaked config file
    /// leaks neither.
    #[serde(default)]
    pub key_env: Option<String>,

    /// File whose entire contents are this endpoint's key, trailing
    /// whitespace trimmed. The shape a container secret arrives in.
    #[serde(default)]
    pub key_file: Option<PathBuf>,
}

fn default_embedder_dimensions() -> u32 {
    brain_embed::VECTOR_DIM as u32
}

/// Where an endpoint's key is read from, once the config has been validated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedderKeySource<'a> {
    Env(&'a str),
    File(&'a std::path::Path),
}

impl OpenaiEmbedderConfig {
    /// Which of the two sources this entry names.
    ///
    /// Returns `None` when the entry does not name exactly one source.
    #[must_use]
    pub fn key_source(&self) -> Option<EmbedderKeySource<'_>> {
        match (self.key_env.as_deref(), self.key_file.as_deref()) {
            (Some(var), None) => Some(EmbedderKeySource::Env(var)),
            (None, Some(path)) => Some(EmbedderKeySource::File(path)),
            _ => None,
        }
    }

    /// This entry as a checked endpoint: where to POST and what to ask for.
    ///
    /// The one step from a declared entry to something a credential may be
    /// sent to, so the scheme and host rules cannot be bypassed.
    pub fn endpoint(
        &self,
        egress: brain_llm::EgressPolicy,
    ) -> Result<brain_llm::EmbedEndpoint, ConfigError> {
        brain_llm::EmbedEndpoint::over(
            egress,
            "openai",
            &self.base_url,
            &self.model,
            self.dimensions,
        )
        .map_err(|e| ConfigError::Invariant(e.to_string()))
    }

    /// Read this entry's key from the source it names.
    ///
    /// The key is returned and never stored on the config, logged, or
    /// rendered: every error below names the entry and the variable or the
    /// path, and nothing that was read from either.
    pub fn resolve_key(&self) -> Result<String, ConfigError> {
        self.resolve_key_with(&|k| std::env::var(k).ok())
    }

    /// Same as [`Self::resolve_key`] but reads env through the supplied
    /// closure, so a test drives the cascade without touching the global
    /// process environment.
    pub fn resolve_key_with<F>(&self, env: &F) -> Result<String, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let key = match self.key_source() {
            Some(EmbedderKeySource::Env(var)) => env(var).unwrap_or_default(),
            Some(EmbedderKeySource::File(path)) => std::fs::read_to_string(path).map_err(|e| {
                ConfigError::Invariant(format!(
                    "`[embedder] key_file` could not be read at {}: {e}",
                    path.display()
                ))
            })?,
            None => {
                return Err(ConfigError::Invariant(
                    "`[embedder]` names no key source; set exactly one of `key_env` \
                     or `key_file`"
                        .to_owned(),
                ));
            }
        };
        let key = key.trim().to_owned();
        if key.is_empty() {
            return Err(ConfigError::Invariant(match self.key_source() {
                Some(EmbedderKeySource::Env(var)) => {
                    format!("`[embedder] key_env` names {var}, which is unset or empty")
                }
                Some(EmbedderKeySource::File(path)) => {
                    format!("`[embedder] key_file` at {} is empty", path.display())
                }
                None => unreachable!("a key was read, so a source was named"),
            }));
        }
        Ok(key)
    }
}

/// `[embedder]` TOML section. The one endpoint this deployment embeds
/// through, selected by `kind`.
///
#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum EmbedderConfig {
    /// The one OpenAI-compatible endpoint this deployment embeds through.
    ///
    /// **Declaring one on a deployment that already holds data refuses every
    /// write and fails every semantic query**, unless the endpoint is measured
    /// into the vector space the arena already bound. An arena binds
    /// its embedding model on first boot: a vector-bearing write whose
    /// fingerprint differs is refused ahead of the WAL append, and a query
    /// embedded by another model fails the semantic lane while the other lanes
    /// still fuse. Switching otherwise needs a fresh data directory or a
    /// re-embed.
    Openai(OpenaiEmbedderConfig),
}

/// The only `kind` this engine serves.
pub const EMBEDDER_KIND: &str = "openai"; // protocol-token: embedder provider config value

impl<'de> Deserialize<'de> for EmbedderConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::de::Error as _;

        let mut table = toml::Table::deserialize(deserializer)?;
        let kind = table
            .remove("kind")
            .ok_or_else(|| {
                D::Error::custom(format!(
                    "`[embedder]` names no `kind`; set `kind = \"{EMBEDDER_KIND}\"` and \
                     declare the endpoint it embeds through"
                ))
            })?
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| D::Error::custom("`[embedder] kind` must be a string"))?;
        if kind != EMBEDDER_KIND {
            return Err(D::Error::custom(format!(
                "`[embedder] kind` must be \"{EMBEDDER_KIND}\", got \"{kind}\""
            )));
        }
        OpenaiEmbedderConfig::deserialize(toml::Value::Table(table))
            .map(Self::Openai)
            .map_err(D::Error::custom)
    }
}

impl EmbedderConfig {
    /// The endpoint's model id, as that endpoint spells it.
    #[must_use]
    pub fn model(&self) -> &str {
        match self {
            Self::Openai(cfg) => &cfg.model,
        }
    }
}

/// `[rerank]` TOML section. Controls the per-shard cross-encoder
/// reranker. Section may be omitted; every field has a default.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RerankConfig {
    /// Master switch. `false` (default) skips loading the cross-encoder
    /// entirely. Rerank only reorders already-retrieved candidates; it
    /// cannot surface a memory the retrieval+grounding stages missed, so
    /// the real correctness work happens before it and the deploy pays
    /// neither its load cost nor its per-read latency by default. Set
    /// `true` to load it; enabled-but-failed-to-load is a spawn failure
    /// (no silently-degraded reranker).
    /// Off by default. See the note on [`Config::rerank`]: enabling this
    /// without a cross-encoder model on disk is a fatal boot error, and the
    /// published image does not carry one.
    #[serde(default = "default_rerank_enabled")]
    pub enabled: bool,
}

impl Default for RerankConfig {
    fn default() -> Self {
        Self {
            enabled: default_rerank_enabled(),
        }
    }
}

fn default_rerank_enabled() -> bool {
    false
}

/// `[extractors]` TOML section. Per-tier tuning for the extractor
/// pipeline.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExtractorsConfig {
    /// Entity-resolution embedding tier tuning.
    #[serde(default)]
    pub resolver: ResolverExtractorConfig,
    /// LLM tier tuning.
    #[serde(default)]
    pub llm: LlmExtractorConfig,
}

/// `[extractors.llm]` TOML sub-section. Provider settings for extraction.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LlmExtractorConfig {
    /// Output ceiling for declared LLM extractors.
    max_tokens: Option<NonZeroU32>,
    /// Source token threshold for sentence-aligned compose units.
    compose_window_tokens: Option<NonZeroU32>,
    /// Effort overrides keyed by registered model ID. Extraction defaults
    /// to high on Anthropic and to low reasoning effort on OpenAI where the
    /// model supports it.
    models: brain_llm::providers::pool::ExtractionProviderSettings,
}

impl LlmExtractorConfig {
    pub fn max_tokens(&self) -> Option<u32> {
        self.max_tokens.map(NonZeroU32::get)
    }

    pub fn compose_window_tokens(&self) -> Option<NonZeroU32> {
        self.compose_window_tokens
    }

    pub fn provider_settings(&self) -> &brain_llm::providers::pool::ExtractionProviderSettings {
        &self.models
    }

    /// Log the provider policy before any shard serves tenant credentials.
    #[cfg(target_os = "linux")]
    pub fn log_provider_summary(&self) {
        use brain_llm::providers::{anthropic::AnthropicEffort, openai::OpenAiReasoningEffort};

        tracing::info!(
            compose_budget = "model",
            compose_window_tokens = self.compose_window_tokens().map(NonZeroU32::get).unwrap_or(
                brain_extractors::framework::assertion_stages::DEFAULT_COMPOSE_WINDOW_TOKENS
            ),
            declared_max_tokens = self.max_tokens(),
            anthropic_default_effort = AnthropicEffort::default().as_str(),
            openai_default_reasoning_effort = OpenAiReasoningEffort::default().as_str(),
            "LLM provider settings resolved"
        );
        for (model, effort) in self.models.anthropic_overrides() {
            tracing::info!(
                provider = "anthropic",
                model,
                effort = effort.as_str(),
                "LLM extraction model override"
            );
        }
        for (model, effort) in self.models.openai_overrides() {
            tracing::info!(
                provider = "openai",
                model,
                reasoning_effort = effort.as_str(),
                "LLM extraction model override"
            );
        }
    }
}

/// `[extraction]` settings.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ExtractionConfig {
    pub worker: ExtractionWorkerConfig,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionWorkerMode {
    #[default]
    Worker,
    Disabled,
}

/// Settings for the separately managed classification process.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct ExtractionWorkerConfig {
    pub mode: ExtractionWorkerMode,
    pub model: String,
    pub idle_timeout_sec: std::num::NonZeroU64,
    pub progress_stall_sec: std::num::NonZeroU32,
    pub batch_item_budget_sec: std::num::NonZeroU32,
    pub threads: usize,
    pub batch_max: std::num::NonZeroUsize,
    pub max_inflight_batches: std::num::NonZeroUsize,
    pub memory_limit_mb: Option<std::num::NonZeroU64>,
}

impl Default for ExtractionWorkerConfig {
    fn default() -> Self {
        Self {
            mode: ExtractionWorkerMode::Worker,
            model: brain_extractors::NER_MODEL_DIR_NAME.into(),
            idle_timeout_sec: 300.try_into().unwrap(),
            progress_stall_sec: 30.try_into().unwrap(),
            batch_item_budget_sec: 60.try_into().unwrap(),
            threads: 0,
            batch_max: 16.try_into().unwrap(),
            max_inflight_batches: 2.try_into().unwrap(),
            memory_limit_mb: None,
        }
    }
}

/// `[extractors.resolver]` TOML sub-section. Entity-resolution
/// embedding-tier tuning.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ResolverExtractorConfig {
    /// Cosine floor for tier-3 embedding lookups. A surface form whose
    /// top embedding-HNSW neighbour scores at or above this is accepted
    /// as an alias. Defaults to 0.78.
    #[serde(default = "default_resolver_embed_threshold")]
    pub embed_threshold: f32,
}

impl Default for ResolverExtractorConfig {
    fn default() -> Self {
        Self {
            embed_threshold: default_resolver_embed_threshold(),
        }
    }
}

fn default_resolver_embed_threshold() -> f32 {
    worker_defaults::EMBED_RESOLVE_THRESHOLD
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkersConfig {
    pub decay_interval_sec: Option<u64>,
    /// Time between restorable backup bundles.
    pub snapshot_interval_sec: Option<u64>,
    pub hnsw_maintenance_interval_sec: Option<u64>,
    pub idempotency_cleanup_interval_sec: Option<u64>,
    pub slot_reclamation_interval_sec: Option<u64>,
    pub wal_retention_interval_sec: Option<u64>,
    pub edge_scrub_interval_sec: Option<u64>,
    pub counter_reconciliation_interval_sec: Option<u64>,
    pub embedder_cache_eviction_interval_sec: Option<u64>,
    /// Substrate auto-derived `SimilarTo` edges. Defaults
    /// kick in when the section is omitted from TOML.
    #[serde(default)]
    pub auto_edge: AutoEdgeWorkerConfig,
    /// Per-shard extractor pipeline worker. Drains the
    /// writer's post-encode channel and runs the three-tier
    /// extractor framework (pattern + classifier + LLM) before
    /// writing entities / statements / relations / mention edges.
    /// Section may be omitted; every field has a default.
    #[serde(default)]
    pub extractor: ExtractorWorkerConfig,
    /// `FollowedBy` links of the exact-space link pipeline. Defaults
    /// kick in when the section is omitted from TOML.
    #[serde(default)]
    pub succession: SuccessionConfig,
    /// Substrate auto-derived `Caused` edges, sourced from
    /// extractor-asserted causal statements (`brain:caused_by` etc).
    /// No-schema deployments resolve an empty whitelist and the
    /// worker no-ops; setting `enabled = false` skips registration
    /// entirely.
    #[serde(default)]
    pub causal_edge: CausalEdgeWorkerConfig,
    /// Physical reclamation of retracted statement rows after the
    /// retract grace window. Off by default. Section may be omitted.
    #[serde(default)]
    pub statement_reclaim: StatementReclaimWorkerConfig,
    /// Physical reclamation of dead memory-frame bytes. On by default.
    #[serde(default)]
    pub frame_reclaim: FrameReclaimWorkerConfig,
    #[serde(default)]
    pub predicate_gc: PredicateGcWorkerConfig,
    /// Entity merge-review-queue sweeper cadence. Section may be
    /// omitted; the field defaults.
    #[serde(default)]
    pub ambiguity_resolver: AmbiguityResolverWorkerConfig,
    /// Statement confidence-refresh sweep cadence. Section may be
    /// omitted; the field defaults.
    #[serde(default)]
    pub confidence_sweep: ConfidenceSweepWorkerConfig,
    /// LLM extractor response-cache TTL sweep cadence. Section may be
    /// omitted; the field defaults.
    #[serde(default)]
    pub llm_cache_sweep: LlmCacheSweepWorkerConfig,
    /// Physical reclamation of superseded statement rows after a
    /// retention window. Off by default (retention 0); superseded rows
    /// stay in redb (invisible to retrieval) until an operator opts in.
    /// Section may be omitted.
    #[serde(default)]
    pub supersession_sweeper: SupersessionSweeperWorkerConfig,
}

impl WorkersConfig {
    /// The exact-space link policy of `[workers.auto_edge]` and
    /// `[workers.succession]`. A section with `enabled = false` disables
    /// its stage, which then settles every queued memory `Empty`.
    ///
    /// # Errors
    /// Refuses an enabled `auto_edge` whose `top_k` is outside
    /// `1..=MAX_SIMILAR_PER_SOURCE`, and an enabled `succession` whose
    /// `window_seconds` is zero or whose `weight_min` is not in `(0, 1)`. Which
    /// cosines are similar is decided by each space's own calibration, never
    /// by a configured cut.
    pub fn space_link_policy(&self) -> Result<brain_metadata::SpaceLinkPolicy, ConfigError> {
        let invalid = |section: &str, error: brain_metadata::SpaceLinkInvalid| {
            ConfigError::Invariant(format!("workers.{section}: {error}"))
        };
        let auto = self
            .auto_edge
            .enabled
            .then(|| {
                brain_metadata::AutoEdgePolicy::new(self.auto_edge.top_k)
                    .map_err(|error| invalid("auto_edge", error))
            })
            .transpose()?;
        let succession = self
            .succession
            .enabled
            .then(|| {
                brain_metadata::SuccessionPolicy::new(
                    self.succession.window_seconds,
                    self.succession.weight_min,
                    self.succession.cross_session,
                )
                .map_err(|error| invalid("succession", error))
            })
            .transpose()?;
        Ok(brain_metadata::SpaceLinkPolicy::new(auto, succession))
    }
}

#[cfg(target_os = "linux")]
impl WorkersConfig {
    /// The maintenance cadences this section declares, each resolved against
    /// the built-in cadence table and paired with the worker kind it governs.
    ///
    /// Lives here, not inline at the registration site, so it is reachable
    /// from a test. The defect this guards against is a cadence that exists in
    /// `[workers]` and never arrives at a scheduler: an operator who edits the
    /// value sees no error and no change, because the scheduler reads a
    /// worker's config once at registration and nothing ever compares it back
    /// to the file.
    ///
    /// An omitted key leaves its worker on the built-in cadence, so a config
    /// that names none of them runs exactly as a build with no config at all.
    /// The array is fixed-width: a key cannot drop out of the inventory
    /// without a compile error.
    ///
    /// Eleven maintenance workers have nine cadence keys. `access_boost`
    /// uses its built-in tick and `checkpoint` polls at the cadence derived
    /// from `[server] boot_replay_budget_ms`.
    #[must_use]
    pub fn maintenance_worker_configs(&self) -> [(WorkerKind, WorkerConfig); 9] {
        let resolve = |kind: WorkerKind, declared: Option<u64>| {
            let mut cfg = WorkerConfig::defaults_for(kind);
            if let Some(secs) = declared {
                cfg.interval = std::time::Duration::from_secs(secs);
            }
            (kind, cfg)
        };
        [
            resolve(WorkerKind::Decay, self.decay_interval_sec),
            resolve(WorkerKind::Snapshot, self.snapshot_interval_sec),
            resolve(
                WorkerKind::HnswMaintenance,
                self.hnsw_maintenance_interval_sec,
            ),
            resolve(
                WorkerKind::IdempotencyCleanup,
                self.idempotency_cleanup_interval_sec,
            ),
            resolve(
                WorkerKind::SlotReclamation,
                self.slot_reclamation_interval_sec,
            ),
            resolve(WorkerKind::WalRetention, self.wal_retention_interval_sec),
            resolve(WorkerKind::EdgeScrub, self.edge_scrub_interval_sec),
            resolve(
                WorkerKind::CounterReconcile,
                self.counter_reconciliation_interval_sec,
            ),
            resolve(
                WorkerKind::EmbedderCacheEvict,
                self.embedder_cache_eviction_interval_sec,
            ),
        ]
    }
}

/// `[workers.supersession_sweeper]` TOML section. Controls physical
/// reclamation of superseded statement rows. Off by default — a
/// superseded row is filtered from every read regardless, so retention
/// is purely a disk-reclamation knob the operator opts into.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SupersessionSweeperWorkerConfig {
    /// Master switch. `false` (default) registers the worker as a no-op;
    /// `true` physically deletes superseded rows past the retention
    /// window each cycle. A superseded row is filtered from every read
    /// regardless, so this is purely a disk-reclamation opt-in.
    #[serde(default = "default_supersession_enabled")]
    pub enabled: bool,
    /// Retention window in seconds. A superseded row is eligible for
    /// physical delete once this long has elapsed since it was
    /// superseded. (Tuning only — gating is `enabled`.)
    #[serde(default = "default_supersession_retention_seconds")]
    pub retention_seconds: u64,
    /// Sweep cadence in seconds. Defaults to 1 day.
    #[serde(default = "default_supersession_period_seconds")]
    pub period_seconds: u64,
    /// When `true`, the sweeper logs what it would delete without
    /// deleting. Useful for validating a retention window before
    /// arming it.
    #[serde(default)]
    pub dry_run: bool,
}

impl Default for SupersessionSweeperWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_supersession_enabled(),
            retention_seconds: default_supersession_retention_seconds(),
            period_seconds: default_supersession_period_seconds(),
            dry_run: false,
        }
    }
}

fn default_supersession_enabled() -> bool {
    false
}
fn default_supersession_retention_seconds() -> u64 {
    0
}
fn default_supersession_period_seconds() -> u64 {
    worker_defaults::SUPERSESSION_PERIOD_SECONDS
}

/// `[workers.predicate_gc]` TOML section. Controls reclamation of coined
/// (`ImplicitFromWrite`) predicates that no live statement references. Off by
/// default: the review queue is a shortlist of names worth promoting into a
/// schema, so an operator may prefer coined vocabulary to accumulate.
/// Schema-declared predicates are never touched.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PredicateGcWorkerConfig {
    /// Master switch. `false` (default) leaves the worker unregistered.
    #[serde(default = "default_predicate_gc_enabled")]
    pub enabled: bool,
    /// Grace window in seconds measured from the predicate's intern time,
    /// covering the gap between coining a name and its statement landing.
    /// Defaults to 7 days.
    #[serde(default = "default_predicate_gc_grace_seconds")]
    pub grace_seconds: u64,
    /// Sweep cadence in seconds. Defaults to 1 day.
    #[serde(default = "default_predicate_gc_period_seconds")]
    pub period_seconds: u64,
    /// Report-only. `true` logs what each cycle would reclaim and deletes
    /// nothing — the way to see the shape of a deployment's coined
    /// vocabulary before trusting a GC with it.
    #[serde(default)]
    pub dry_run: bool,
}

impl Default for PredicateGcWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_predicate_gc_enabled(),
            grace_seconds: default_predicate_gc_grace_seconds(),
            period_seconds: default_predicate_gc_period_seconds(),
            dry_run: false,
        }
    }
}

fn default_predicate_gc_enabled() -> bool {
    false
}
fn default_predicate_gc_grace_seconds() -> u64 {
    brain_workers::workers::predicate_gc::DEFAULT_GRACE_SECONDS
}
fn default_predicate_gc_period_seconds() -> u64 {
    brain_workers::workers::predicate_gc::DEFAULT_PERIOD_SECONDS
}

/// `[workers.statement_reclaim]` TOML section. Controls the retracted-
/// statement GC worker. Off by default — retracted rows stay in redb
/// (invisible to retrieval) until an operator opts in.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StatementReclaimWorkerConfig {
    /// Master switch. `false` (default) registers the worker as a
    /// no-op; `true` physically deletes retracted rows past the grace
    /// window each cycle.
    #[serde(default = "default_statement_reclaim_enabled")]
    pub enabled: bool,
    /// Retract grace window in seconds. A retracted row is eligible for
    /// physical delete only once this long has elapsed since the
    /// retract. Defaults to 30 days, matching the retract handler's
    /// `will_zero_at` promise.
    #[serde(default = "default_statement_reclaim_grace_seconds")]
    pub grace_seconds: u64,
    /// Sweep cadence in seconds. Defaults to 1 day.
    #[serde(default = "default_statement_reclaim_period_seconds")]
    pub period_seconds: u64,
}

impl Default for StatementReclaimWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_statement_reclaim_enabled(),
            grace_seconds: default_statement_reclaim_grace_seconds(),
            period_seconds: default_statement_reclaim_period_seconds(),
        }
    }
}

fn default_statement_reclaim_enabled() -> bool {
    false
}
fn default_statement_reclaim_grace_seconds() -> u64 {
    worker_defaults::STATEMENT_RECLAIM_GRACE_SECONDS
}
fn default_statement_reclaim_period_seconds() -> u64 {
    worker_defaults::STATEMENT_RECLAIM_PERIOD_SECONDS
}

/// `[workers.frame_reclaim]` TOML section. Reclaims dead memory-frame bytes.
/// A pass rewrites a space's frame segment, excludes writes to that space for
/// its duration, and leaves the segment it superseded on disk until a later
/// pass retires it. Section may be omitted; reclamation defaults to enabled.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FrameReclaimWorkerConfig {
    /// Enables scheduled memory-frame reclamation. Defaults to true.
    #[serde(default = "default_frame_reclaim_enabled")]
    pub enabled: bool,
    /// Seconds between reclamation cycles. Defaults to 86,400.
    #[serde(default = "default_frame_reclaim_period_seconds")]
    pub period_seconds: u64,
    /// Maximum discovery slots per cycle. Each space and each namespace with
    /// no eligible space consumes one slot. Defaults to 16.
    #[serde(default = "default_frame_reclaim_batch_size")]
    pub batch_size: usize,
    /// Maximum source frames inspected per space per pass. Defaults to 64.
    #[serde(default = "default_frame_reclaim_frame_ceiling")]
    pub frame_ceiling: usize,
}

impl Default for FrameReclaimWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_frame_reclaim_enabled(),
            period_seconds: default_frame_reclaim_period_seconds(),
            batch_size: default_frame_reclaim_batch_size(),
            frame_ceiling: default_frame_reclaim_frame_ceiling(),
        }
    }
}

#[cfg(target_os = "linux")]
impl FrameReclaimWorkerConfig {
    /// Scheduler settings passed through `ShardSpawnConfig` to the worker builder.
    #[must_use]
    pub fn worker_config(&self) -> WorkerConfig {
        WorkerConfig {
            enabled: self.enabled,
            interval: std::time::Duration::from_secs(self.period_seconds),
            batch_size: self.batch_size,
            ..WorkerConfig::defaults_for(WorkerKind::FrameReclaim)
        }
    }

    /// Frame-work limit passed through `ShardSpawnConfig` to the worker builder.
    #[must_use]
    pub fn knobs(&self) -> brain_workers::workers::frame_reclaim::FrameReclaimKnobs {
        brain_workers::workers::frame_reclaim::FrameReclaimKnobs {
            frame_ceiling: self.frame_ceiling,
        }
    }
}

fn default_frame_reclaim_enabled() -> bool {
    worker_defaults::FRAME_RECLAIM_ENABLED
}
fn default_frame_reclaim_period_seconds() -> u64 {
    worker_defaults::FRAME_RECLAIM_PERIOD_SECONDS
}
fn default_frame_reclaim_batch_size() -> usize {
    worker_defaults::FRAME_RECLAIM_BATCH_SIZE
}

fn default_frame_reclaim_frame_ceiling() -> usize {
    64
}

/// `[workers.ambiguity_resolver]` TOML section. Controls the entity
/// merge-review-queue sweeper cadence.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AmbiguityResolverWorkerConfig {
    /// Master switch. `true` (default) registers the worker; `false`
    /// skips registration. Low-cost metadata maintenance — on by default.
    #[serde(default = "default_worker_enabled_true")]
    pub enabled: bool,
    /// Sweep interval in seconds. Slow on purpose: a proposal's
    /// confidence shifts as the HNSW absorbs new aliases, on the order
    /// of hours. Defaults to 1 hour.
    #[serde(default = "default_ambiguity_resolver_interval_secs")]
    pub interval_secs: u64,
}

impl Default for AmbiguityResolverWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_worker_enabled_true(),
            interval_secs: default_ambiguity_resolver_interval_secs(),
        }
    }
}

fn default_ambiguity_resolver_interval_secs() -> u64 {
    worker_defaults::AMBIGUITY_RESOLVER_INTERVAL_SECS
}

/// `[workers.confidence_sweep]` TOML section. Controls the Statement
/// confidence-refresh sweep cadence.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ConfidenceSweepWorkerConfig {
    /// Master switch. `true` (default) registers the worker; `false`
    /// skips registration. Low-cost metadata maintenance — on by default.
    #[serde(default = "default_worker_enabled_true")]
    pub enabled: bool,
    /// Sweep interval in seconds. Defaults to 1 hour.
    #[serde(default = "default_confidence_sweep_interval_secs")]
    pub interval_secs: u64,
}

impl Default for ConfidenceSweepWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_worker_enabled_true(),
            interval_secs: default_confidence_sweep_interval_secs(),
        }
    }
}

fn default_confidence_sweep_interval_secs() -> u64 {
    worker_defaults::CONFIDENCE_SWEEP_INTERVAL_SECS
}

/// Shared default for low-cost maintenance workers that are on unless an
/// operator explicitly opts out.
fn default_worker_enabled_true() -> bool {
    true
}

/// `[workers.llm_cache_sweep]` TOML section. Controls the LLM
/// extractor response-cache TTL sweep cadence.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LlmCacheSweepWorkerConfig {
    /// Master switch. `true` (default) registers the worker; `false`
    /// skips registration. Low-cost metadata maintenance — on by default.
    #[serde(default = "default_worker_enabled_true")]
    pub enabled: bool,
    /// Sweep interval in seconds. Defaults to 1 hour.
    #[serde(default = "default_llm_cache_sweep_interval_secs")]
    pub interval_secs: u64,
}

impl Default for LlmCacheSweepWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_worker_enabled_true(),
            interval_secs: default_llm_cache_sweep_interval_secs(),
        }
    }
}

fn default_llm_cache_sweep_interval_secs() -> u64 {
    worker_defaults::LLM_CACHE_SWEEP_INTERVAL_SECS
}

/// `[index]` TOML section. Index-pipeline tuning. Currently the tantivy
/// text-indexer group-commit cadence. Section may be omitted; every
/// field defaults.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IndexConfig {
    /// Group-commit the tantivy writer after this many queued writes,
    /// whichever comes first with `tantivy_commit_ms`. Defaults to 256.
    #[serde(default = "default_tantivy_commit_n")]
    pub tantivy_commit_n: usize,
    /// Group-commit the tantivy writer after this many milliseconds,
    /// whichever comes first with `tantivy_commit_n`. Defaults to 1000.
    #[serde(default = "default_tantivy_commit_ms")]
    pub tantivy_commit_ms: u64,
}

impl Default for IndexConfig {
    fn default() -> Self {
        Self {
            tantivy_commit_n: default_tantivy_commit_n(),
            tantivy_commit_ms: default_tantivy_commit_ms(),
        }
    }
}

fn default_tantivy_commit_n() -> usize {
    worker_defaults::TEXT_INDEX_COMMIT_N
}
fn default_tantivy_commit_ms() -> u64 {
    worker_defaults::TEXT_INDEX_COMMIT_MS
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StatementVectorsConfig {
    #[serde(default = "default_statement_vector_width")]
    pub width: u16,
    #[serde(default = "default_statement_vector_batch_size")]
    pub batch_size: usize,
}

fn default_statement_vector_width() -> u16 {
    256
}

fn default_statement_vector_batch_size() -> usize {
    MAX_STATEMENT_VECTORS_PER_RECORD
}

impl Default for StatementVectorsConfig {
    fn default() -> Self {
        Self {
            width: default_statement_vector_width(),
            batch_size: default_statement_vector_batch_size(),
        }
    }
}

#[cfg(target_os = "linux")]
pub struct StatementVectorDeployment {
    width: StatementVectorWidth,
    batch_size: NonZeroUsize,
    permits: NonZeroUsize,
}

#[cfg(target_os = "linux")]
impl StatementVectorDeployment {
    /// Resolve the deployment from config that has passed load validation.
    #[must_use]
    pub fn resolve(config: &StatementVectorsConfig, machine: &MachineBounds) -> Self {
        Self {
            width: StatementVectorWidth::new(config.width)
                .expect("validated statement vector width"),
            batch_size: NonZeroUsize::new(config.batch_size)
                .expect("validated statement vector batch size"),
            permits: StatementVectorBounds::for_machine(machine).permits(),
        }
    }

    #[must_use]
    pub fn width(&self) -> StatementVectorWidth {
        self.width
    }

    #[must_use]
    pub fn batch_size(&self) -> NonZeroUsize {
        self.batch_size
    }

    #[must_use]
    pub fn permits(&self) -> NonZeroUsize {
        self.permits
    }

    pub fn log_boot(&self) {
        tracing::info!(
            width = self.width.get(),
            batch_size = self.batch_size.get(),
            permits = self.permits.get(),
            "statement vector lane"
        );
    }
}

/// `[retrieval]` TOML section. Deploy-time read-path tuning for the planner /
/// retriever / RECALL handler, declared in one place rather than read deep
/// inside each of them. Every field has a default, so the section may be
/// omitted entirely. The generic `BRAIN__RETRIEVAL__FIELD` override applies
/// like any other section.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RetrievalConfig {
    /// Scale the memory probe's `ef_search` by index occupancy. Default false.
    #[serde(default)]
    pub ef_occupancy_scaling: bool,
    /// Stemming language for the lexical lane's word tokens, by Snowball
    /// language name (`"english"`, `"french"`, `"russian"`, …), or `"none"` to
    /// index words in their lowercased surface form. Applied identically on
    /// the index and the query side. Unsegmented scripts (Han, Kana, Hangul,
    /// Thai, Lao, Khmer, Myanmar) are tokenised as character bigrams and are
    /// never stemmed, whatever this is set to. Changing it invalidates every
    /// existing lexical index: the shard reports `NeedsRebuild` on open and
    /// the text indexer rebuilds it. Default `"english"`.
    #[serde(default = "default_lexical_language")]
    pub lexical_language: String,
    /// Memory lexical ranking parameters under `[retrieval.bm25]`.
    #[serde(default)]
    pub bm25: brain_core::Bm25Config,
    /// How long a recall's query-cue embed may stay open before one identical
    /// request is sent through the same embedder, and whichever answers first
    /// is used. `0` sends no hedge. Write-path passes are hedged by
    /// `[shard] write_embed_hedge_percent`.
    /// Refused above [`brain_ops::MAX_QUERY_EMBED_HEDGE_MS`]. Default
    /// [`brain_ops::DEFAULT_QUERY_EMBED_HEDGE_MS`].
    #[serde(default = "default_query_embed_hedge_ms")]
    pub query_embed_hedge_ms: u64,
    /// Per-collection row maximum for traced MEMORY_INSPECT.
    #[serde(default)]
    pub memory_inspect_max_rows: brain_ops::memory_artifact::InspectPageLimit,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            ef_occupancy_scaling: false,
            lexical_language: default_lexical_language(),
            bm25: brain_core::Bm25Config::default(),
            query_embed_hedge_ms: default_query_embed_hedge_ms(),
            memory_inspect_max_rows: Default::default(),
        }
    }
}

impl RetrievalConfig {
    /// When a recall's query-cue embed sends its hedge.
    pub fn query_embed_hedge(&self) -> Result<brain_ops::QueryEmbedHedge, ConfigError> {
        brain_ops::QueryEmbedHedge::from_millis(self.query_embed_hedge_ms)
            .map_err(|e| ConfigError::Invariant(format!("retrieval.query_embed_hedge_ms: {e}")))
    }
}

fn default_lexical_language() -> String {
    "english".to_string()
}

fn default_query_embed_hedge_ms() -> u64 {
    brain_ops::DEFAULT_QUERY_EMBED_HEDGE_MS
}

/// `[workers.auto_edge]` TOML section. Controls the substrate
/// SimilarTo derivation worker. Every field defaults, so the section
/// may be omitted.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AutoEdgeWorkerConfig {
    /// Master switch. `false` skips registration entirely — encodes
    /// see a None sender, the worker isn't spawned, the channel is
    /// never created. Latency-sensitive deployments that don't want
    /// auto-derived edges should flip this to `false`.
    #[serde(default = "default_auto_edge_enabled")]
    pub enabled: bool,
    /// Scheduler tick in milliseconds. Smaller = faster encode → edge
    /// visibility; larger = less worker overhead.
    #[serde(default = "default_auto_edge_interval_ms")]
    pub interval_ms: u64,
    /// Max memories drained per cycle. Caps HNSW search bursts.
    #[serde(default = "default_auto_edge_batch_size")]
    pub batch_size: usize,
    /// Cosine similarity floor. Neighbours below this don't get an
    /// edge even if HNSW returned them.
    #[serde(default = "default_auto_edge_similarity_threshold")]
    pub similarity_threshold: f32,
    /// Per-memory neighbour count. The worker fetches `top_k + 1`
    /// from HNSW so the self-hit doesn't eat into the requested k.
    #[serde(default = "default_auto_edge_top_k")]
    pub top_k: usize,
    /// HNSW `ef` override for the per-encode search.
    #[serde(default = "default_auto_edge_ef_search")]
    pub ef_search: usize,
    /// Writer→worker queue depth. On overflow the writer drops the
    /// enqueue with a warn; the encode itself never fails.
    #[serde(default = "default_auto_edge_channel_capacity")]
    pub channel_capacity: usize,
}

impl Default for AutoEdgeWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_auto_edge_enabled(),
            interval_ms: default_auto_edge_interval_ms(),
            batch_size: default_auto_edge_batch_size(),
            similarity_threshold: default_auto_edge_similarity_threshold(),
            top_k: default_auto_edge_top_k(),
            ef_search: default_auto_edge_ef_search(),
            channel_capacity: default_auto_edge_channel_capacity(),
        }
    }
}

fn default_auto_edge_enabled() -> bool {
    true
}
fn default_auto_edge_interval_ms() -> u64 {
    100
}
fn default_auto_edge_batch_size() -> usize {
    256
}
fn default_auto_edge_similarity_threshold() -> f32 {
    // 0.85 is the near-duplicate floor; a looser value manufactures
    // false SimilarTo edges and hub clutter. Operators override via
    // `BRAIN__WORKERS__AUTO_EDGE__SIMILARITY_THRESHOLD` (the generic
    // env-override path) or directly in TOML.
    worker_defaults::AUTO_EDGE_SIMILARITY_THRESHOLD
}
fn default_auto_edge_top_k() -> usize {
    5
}
fn default_auto_edge_ef_search() -> usize {
    64
}
fn default_auto_edge_channel_capacity() -> usize {
    1024
}

/// `[workers.succession]` TOML section. Configures the `FollowedBy`
/// succession links of the exact-space link pipeline: each memory queued in
/// an exact space is placed on its subject's event-time timeline and linked
/// from its predecessor and to its successor when their event times lie
/// within the window. Every field defaults.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SuccessionConfig {
    /// Master switch. `false` disables the succession stage, which then
    /// settles every queued memory `Empty`.
    #[serde(default = "default_succession_enabled")]
    pub enabled: bool,
    /// Succession window in seconds. Neighbours whose event times lie
    /// further apart earn no link.
    #[serde(default = "default_succession_window_seconds")]
    pub window_seconds: u64,
    /// Hard floor on the decay-weight curve. Below this, no link is
    /// written even if the gap is within the window.
    #[serde(default = "default_succession_weight_min")]
    pub weight_min: f32,
    /// Allow `FollowedBy` links across session boundaries.
    #[serde(default = "default_succession_cross_session")]
    pub cross_session: bool,
}

impl Default for SuccessionConfig {
    fn default() -> Self {
        Self {
            enabled: default_succession_enabled(),
            window_seconds: default_succession_window_seconds(),
            weight_min: default_succession_weight_min(),
            cross_session: default_succession_cross_session(),
        }
    }
}

fn default_succession_enabled() -> bool {
    true
}
fn default_succession_window_seconds() -> u64 {
    worker_defaults::SUCCESSION_WINDOW_SECONDS
}
fn default_succession_weight_min() -> f32 {
    worker_defaults::SUCCESSION_WEIGHT_MIN
}
fn default_succession_cross_session() -> bool {
    false
}

/// `[workers.causal_edge]` TOML section. Controls extractor-driven
/// `Caused` derivation. Every field defaults so an existing `dev.toml`
/// keeps working without edits.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CausalEdgeWorkerConfig {
    /// Master switch. `false` skips registration entirely.
    #[serde(default = "default_causal_edge_enabled")]
    pub enabled: bool,
    /// Scheduler tick in milliseconds.
    #[serde(default = "default_causal_edge_interval_ms")]
    pub interval_ms: u64,
    /// Max statements drained per cycle.
    #[serde(default = "default_causal_edge_batch_size")]
    pub batch_size: usize,
    /// Minimum statement confidence. Below this, no causal edge —
    /// inferring causality at low confidence produces more noise than
    /// signal.
    #[serde(default = "default_causal_edge_min_confidence")]
    pub min_confidence: f32,
    /// Explicitly configured predicate qnames eligible for causal
    /// derivation. Each entry is `"namespace:name"` and must resolve
    /// against the schema. The list defaults to empty.
    #[serde(default)]
    pub whitelist_qnames: Vec<String>,
    /// Per-statement cap on effect-side memories drawn from the
    /// causal statement's own evidence.
    #[serde(default = "default_causal_edge_max_effect_memories")]
    pub max_effect_memories_per_statement: usize,
    /// Per-related-statement cap on cause-side memories drawn from
    /// the object entity's statement evidence.
    #[serde(default = "default_causal_edge_max_cause_memories")]
    pub max_cause_memories_per_statement: usize,
    /// Cap on related statements walked back from the cause-side
    /// entity. Net per causal statement: max_effect × max_cause ×
    /// max_related edges.
    #[serde(default = "default_causal_edge_max_related_statements")]
    pub max_related_statements_per_entity: usize,
    /// Extractor → worker queue depth.
    #[serde(default = "default_causal_edge_channel_capacity")]
    pub channel_capacity: usize,
}

impl Default for CausalEdgeWorkerConfig {
    fn default() -> Self {
        Self {
            enabled: default_causal_edge_enabled(),
            interval_ms: default_causal_edge_interval_ms(),
            batch_size: default_causal_edge_batch_size(),
            min_confidence: default_causal_edge_min_confidence(),
            whitelist_qnames: Vec::new(),
            max_effect_memories_per_statement: default_causal_edge_max_effect_memories(),
            max_cause_memories_per_statement: default_causal_edge_max_cause_memories(),
            max_related_statements_per_entity: default_causal_edge_max_related_statements(),
            channel_capacity: default_causal_edge_channel_capacity(),
        }
    }
}

fn default_causal_edge_enabled() -> bool {
    true
}
fn default_causal_edge_interval_ms() -> u64 {
    200
}
fn default_causal_edge_batch_size() -> usize {
    64
}
fn default_causal_edge_min_confidence() -> f32 {
    worker_defaults::CAUSAL_MIN_CONFIDENCE
}
fn default_causal_edge_max_effect_memories() -> usize {
    worker_defaults::CAUSAL_MAX_EFFECT_MEMORIES
}
fn default_causal_edge_max_cause_memories() -> usize {
    worker_defaults::CAUSAL_MAX_CAUSE_MEMORIES
}
fn default_causal_edge_max_related_statements() -> usize {
    worker_defaults::CAUSAL_MAX_RELATED_STATEMENTS
}
fn default_causal_edge_channel_capacity() -> usize {
    1024
}

/// `[workers.extractor]` TOML section — TUNING for the extraction-pipeline
/// worker. The worker is NOT enabled/disabled here: extraction is always-on
/// and non-configurable, so the worker is always provisioned. This section
/// only carries per-worker tuning (interval, drain-per-cycle, queue depth).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExtractorWorkerConfig {
    /// Scheduler tick in milliseconds.
    #[serde(default = "default_extractor_interval_ms")]
    pub interval_ms: u64,
    /// Max memories drained per cycle (caps pattern / classifier /
    /// LLM work per scheduler tick).
    ///
    /// This is a CEILING ON `batch_size`, not an independent knob: a
    /// micro-batch is `min(batch_size, remaining cycle budget)`, so raising
    /// `batch_size` above this changes nothing at all. Raise both together or
    /// the wider fan-out you asked for never happens.
    #[serde(default = "default_extractor_drain_per_cycle")]
    pub drain_per_cycle: usize,
    /// Writer → worker queue depth. Overflow drops the enqueue with
    /// a warn (encode itself never fails).
    #[serde(default = "default_extractor_channel_capacity")]
    pub channel_capacity: usize,
    /// Skip memories that already carry a pipeline audit row. Set to
    /// `false` only for re-extraction backfill scenarios.
    #[serde(default = "default_extractor_skip_audited")]
    pub skip_already_extracted: bool,
    /// Provider calls one derivation micro-batch issues at once, which is
    /// also the micro-batch's width.
    ///
    /// Unset is resolved from the shard's request lane, which is the resource
    /// a wider fan-out was measured to saturate. A set value is still held to
    /// that lane and to the residency the write path tolerates, so the figure
    /// in force is the one reported at `GET /v1/bounds`, not necessarily the
    /// one written here.
    ///
    /// This is not the classifier's forward-pass width: that follows the
    /// cores one shard may claim and is reported as `classifier_batch`.
    #[serde(default)]
    pub batch_size: Option<usize>,
    /// Apply/gate infra-failure attempts one memory gets before its extraction
    /// is abandoned. Policy: the shard keeps draining the rest of the queue
    /// while a memory that cannot be applied stops costing a pipeline pass, and
    /// on the LLM-bearing path a provider round-trip, every cycle.
    #[serde(default = "default_extractor_max_apply_attempts_per_memory")]
    pub max_apply_attempts_per_memory: u32,
    /// How recently the LLM tier must have succeeded for a transient failure to
    /// be charged to the memory rather than to the provider. Policy: wide enough
    /// that a shard extracting normally keeps the evidence alive across a
    /// backing-off memory's retries, narrow enough to expire inside an outage.
    #[serde(default = "default_extractor_provider_reachable_window_ms")]
    pub provider_reachable_window_ms: u64,
    /// Transient failures a memory may accrue while the provider is reachable
    /// before its extraction is abandoned. Policy: a failure that lands while
    /// other memories' calls succeed is the memory's own, and the same text
    /// fails the same way next time.
    #[serde(default = "default_extractor_max_item_attributable_failures")]
    pub max_item_attributable_failures: u8,
    /// Absolute ceiling on extraction attempts for one memory, whatever the
    /// cause. The default is the provider-outage window the deployment commits
    /// to surviving divided by the capped retry interval.
    #[serde(default = "default_extractor_max_transient_attempts")]
    pub max_transient_attempts: u8,
    /// `[workers.extractor.retry_backoff]`: the delay the worker's in-memory
    /// retry ladders wait after a failed attempt. `base_ms` is the first
    /// delay, each further failure doubles it, and `cap_ms` (at least
    /// `base_ms`) bounds it. A pair `RetryBackoff` refuses is refused when the
    /// config is read, naming this table.
    #[serde(default, with = "retry_backoff_millis")]
    pub retry_backoff: RetryBackoff,
}

/// The `[workers.extractor.retry_backoff]` table: `base_ms` and `cap_ms`,
/// read into a [`RetryBackoff`] through its constructor.
mod retry_backoff_millis {
    use brain_core::retry_backoff::RetryBackoff;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::time::Duration;

    #[derive(Deserialize, Serialize)]
    #[serde(deny_unknown_fields)]
    struct Millis {
        base_ms: u64,
        cap_ms: u64,
    }

    pub fn serialize<S: Serializer>(
        backoff: &RetryBackoff,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Millis {
            base_ms: backoff.base_nanos() / 1_000_000,
            cap_ms: backoff.cap_nanos() / 1_000_000,
        }
        .serialize(serializer)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<RetryBackoff, D::Error> {
        let millis = Millis::deserialize(deserializer)?;
        RetryBackoff::new(
            Duration::from_millis(millis.base_ms),
            Duration::from_millis(millis.cap_ms),
        )
        .map_err(|error| {
            serde::de::Error::custom(format!("workers.extractor.retry_backoff: {error}"))
        })
    }
}

impl Default for ExtractorWorkerConfig {
    fn default() -> Self {
        Self {
            interval_ms: default_extractor_interval_ms(),
            drain_per_cycle: default_extractor_drain_per_cycle(),
            channel_capacity: default_extractor_channel_capacity(),
            skip_already_extracted: default_extractor_skip_audited(),
            batch_size: None,
            max_apply_attempts_per_memory: default_extractor_max_apply_attempts_per_memory(),
            provider_reachable_window_ms: default_extractor_provider_reachable_window_ms(),
            max_item_attributable_failures: default_extractor_max_item_attributable_failures(),
            max_transient_attempts: default_extractor_max_transient_attempts(),
            retry_backoff: RetryBackoff::default(),
        }
    }
}

fn default_extractor_interval_ms() -> u64 {
    1000
}
fn default_extractor_drain_per_cycle() -> usize {
    32
}
fn default_extractor_channel_capacity() -> usize {
    1024
}
fn default_extractor_skip_audited() -> bool {
    true
}
fn default_extractor_max_apply_attempts_per_memory() -> u32 {
    worker_retry_defaults::extractor_max_apply_attempts_per_memory()
}
fn default_extractor_provider_reachable_window_ms() -> u64 {
    worker_retry_defaults::extractor_provider_reachable_window_ms()
}
fn default_extractor_max_item_attributable_failures() -> u8 {
    worker_retry_defaults::extractor_max_item_attributable_failures()
}
fn default_extractor_max_transient_attempts() -> u8 {
    worker_retry_defaults::extractor_max_transient_attempts()
}
/// `[monitoring]` TOML section. Groups logging and distributed-tracing
/// configuration. All sub-sections default so existing configs that
/// omit the block entirely still load.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MonitoringConfig {
    #[serde(default)]
    pub logging: LoggingConfig,
    #[serde(default)]
    pub tracing: TracingConfig,
    #[serde(default)]
    pub receipts: ReceiptConfig,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ReceiptConfig {
    pub capacity: std::num::NonZeroU64,
    pub ttl_secs: std::num::NonZeroU64,
}

impl Default for ReceiptConfig {
    fn default() -> Self {
        Self {
            capacity: std::num::NonZeroU64::new(1_000_000).expect("capacity is nonzero"),
            ttl_secs: std::num::NonZeroU64::new(86_400).expect("TTL is nonzero"),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct LoggingConfig {
    pub level: String,
    pub output: String,
    pub format: String,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: "info".into(),
            output: "stdout".into(),
            format: "compact".into(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TracingConfig {
    /// Master switch. When false no tracer is installed at all, so no
    /// spans are exported regardless of the other fields. Default
    /// `false`.
    #[serde(default)]
    pub enabled: bool,
    /// Sampler name: `always_on`, `always_off`, `ratio`, `parent_based`.
    /// Default `always_off`.
    #[serde(default)]
    pub sampler: String,
    /// Used only when `sampler == "ratio"`. Clamped to `[0.0, 1.0]`.
    #[serde(default)]
    pub sample_ratio: f64,
    /// OTLP/HTTP endpoint of the upstream collector. Empty falls back
    /// to `http://localhost:4318/v1/traces`; it does not disable
    /// tracing. Only `enabled = false` or an `always_off` sampler
    /// does that.
    #[serde(default)]
    pub endpoint: String,
    /// Service-name attribute attached to every span (OTel
    /// `service.name`). Defaults to `brain-server`.
    #[serde(default = "default_service_name")]
    pub service_name: String,
}

fn default_service_name() -> String {
    "brain-server".to_string()
}

/// `[admin]` TOML section. Gates the operator admin HTTP plane (key
/// mint / revoke / stats). Data-plane auth is always mandatory and is not
/// configurable here — identity is the API key. Override the token with
/// `BRAIN__ADMIN__TOKEN`; prefer the environment for production secrets.
#[derive(Clone, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AdminConfig {
    /// Required operator secret. Every admin HTTP request must present it as
    /// `Authorization: Bearer <token>`. Loading trims surrounding whitespace
    /// so startup preflight and the admin gate use the same secret.
    /// Startup preflight rejects a missing or blank token.
    #[serde(default)]
    pub token: Option<String>,
}

impl AdminConfig {
    /// Whether a usable admin secret is configured. A token that is unset
    /// or whitespace-only is treated as absent by startup preflight.
    pub fn has_token(&self) -> bool {
        self.token.as_deref().is_some_and(|t| !t.trim().is_empty())
    }
}

// Redact the admin secret from `Debug` output. A future `debug!(?cfg)` must
// never leak the operator token; `Serialize` (GET /v1/config) redacts
// separately and is left untouched.
impl std::fmt::Debug for AdminConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdminConfig")
            .field("token", &self.token.as_ref().map(|_| "[redacted]"))
            .finish()
    }
}

// ----------------------------------------------------------------------------
// Errors
// ----------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("config file not found or unreadable at {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("config TOML parse error at {path}, line {line}: {message}")]
    Parse {
        path: PathBuf,
        line: usize,
        message: String,
    },

    #[error("config validation error at {path}: {detail}")]
    Validate {
        path: PathBuf,
        /// Why the value was refused; an override's value never appears in it.
        detail: String,
        #[source]
        source: Box<toml::de::Error>,
    },

    #[error("{0} does not name a config field")]
    UnknownEnvKey(String),

    #[error("{} required settings are missing", .0.len())]
    MissingRequired(Vec<String>),

    #[error(
        "bad byte suffix: '{0}' (expected one of: KiB, MiB, GiB, TiB, KB, MB, GB, B, or bare digits)"
    )]
    BadByteSuffix(String),

    #[error("byte value '{0}' is not a valid unsigned integer")]
    BadByteDigits(String),

    #[error("byte value overflows u64")]
    Overflow,

    #[error("invalid config: {0}")]
    Invariant(String),
}

/// Why a value was refused. A refused override is named by its key, with the field's reason
/// and every occurrence of the override's value redacted.
fn validation_detail(override_value: Option<(&str, &str)>, source: &toml::de::Error) -> String {
    match override_value {
        Some((key, value)) => format!(
            "invalid value for override {key}: {}",
            redact_value(&source.to_string(), value)
        ),
        None => source.to_string(),
    }
}

/// `message` with each occurrence of `value`, as written or as Rust escapes it when quoting
/// it, replaced by `<redacted>`. An occurrence that continues a longer word or number on an
/// alphanumeric edge of `value` is other text (`3` inside `u32`), not the value.
fn redact_value(message: &str, value: &str) -> String {
    let escaped = value.escape_debug().to_string();
    let mut redacted = message.to_owned();
    for form in [value, escaped.as_str()] {
        if form.is_empty() {
            continue;
        }
        let joins = |edge: Option<char>, neighbour: Option<char>| {
            edge.is_some_and(char::is_alphanumeric) && neighbour.is_some_and(char::is_alphanumeric)
        };
        let mut out = String::with_capacity(redacted.len());
        let mut rest = redacted.as_str();
        while let Some(at) = rest.find(form) {
            out.push_str(&rest[..at]);
            let next = rest[at + form.len()..].chars().next();
            let standalone = !joins(form.chars().next(), out.chars().next_back())
                && !joins(form.chars().next_back(), next);
            out.push_str(if standalone { "<redacted>" } else { form });
            rest = &rest[at + form.len()..];
        }
        out.push_str(rest);
        redacted = out;
    }
    redacted
}

// ----------------------------------------------------------------------------
// human_bytes
// ----------------------------------------------------------------------------

/// Reject a zero value for a cadence / capacity / timeout field with a clear,
/// field-named boot error. A zero interval busy-spins a shard core, a zero
/// channel capacity drops all work, and a zero timeout hangs on retries.
fn require_nonzero(name: &str, v: u64) -> Result<(), ConfigError> {
    if v == 0 {
        return Err(ConfigError::Invariant(format!("{name} must be >= 1")));
    }
    Ok(())
}

fn deserialize_human_bytes<'de, D>(d: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    let s = String::deserialize(d)?;
    parse_human_bytes(&s).map_err(serde::de::Error::custom)
}

/// Parse a byte size like "1GiB", "256MiB", "1024", "1MB".
pub fn parse_human_bytes(s: &str) -> Result<u64, ConfigError> {
    let s = s.trim();
    if s.is_empty() {
        return Err(ConfigError::BadByteDigits(String::new()));
    }
    let split = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let (digits, suffix) = s.split_at(split);
    if digits.is_empty() {
        return Err(ConfigError::BadByteDigits(s.to_owned()));
    }
    let n: u64 = digits
        .parse()
        .map_err(|_| ConfigError::BadByteDigits(digits.to_owned()))?;
    let mult: u64 = match suffix.trim() {
        "" | "B" => 1,       // protocol-token: config value syntax (byte unit or TOML boolean)
        "KiB" => 1u64 << 10, // protocol-token: config value syntax (byte unit or TOML boolean)
        "MiB" => 1u64 << 20, // protocol-token: config value syntax (byte unit or TOML boolean)
        "GiB" => 1u64 << 30, // protocol-token: config value syntax (byte unit or TOML boolean)
        "TiB" => 1u64 << 40, // protocol-token: config value syntax (byte unit or TOML boolean)
        "KB" => 1_000,       // protocol-token: config value syntax (byte unit or TOML boolean)
        "MB" => 1_000_000,   // protocol-token: config value syntax (byte unit or TOML boolean)
        "GB" => 1_000_000_000, // protocol-token: config value syntax (byte unit or TOML boolean)
        other => return Err(ConfigError::BadByteSuffix(other.to_owned())),
    };
    n.checked_mul(mult).ok_or(ConfigError::Overflow)
}

// ----------------------------------------------------------------------------
// Env overrides
// ----------------------------------------------------------------------------

/// Names of environment overrides encountered while loading a config.
#[derive(Debug, Default)]
pub struct EnvOverrides {
    pub override_keys: Vec<String>,
    pub ignored_empty_keys: Vec<String>,
}

impl EnvOverrides {
    fn key_for_validation_error(&self, error: &toml::de::Error) -> Option<&str> {
        let rendered = error.to_string();
        // Spanless TOML validation errors append the field path (toml_edit 0.22.27, src/error.rs:128–130).
        let field = rendered
            .strip_prefix(error.message())?
            .trim()
            .strip_prefix("in `")?
            .strip_suffix('`')?;
        let key = format!("BRAIN__{}", field.replace('.', "__"));
        self.override_keys
            .iter()
            .rev()
            .find(|applied| applied.eq_ignore_ascii_case(&key))
            .map(String::as_str)
    }
}

/// Apply overrides to scalar fields, preserving TOML values for blank inputs.
fn apply_env_overrides(
    value: &mut toml::Value,
    env: &HashMap<String, String>,
) -> Result<EnvOverrides, ConfigError> {
    let reference = coercion_reference();
    let mut keys: Vec<_> = env
        .keys()
        .filter(|key| key.starts_with("BRAIN__"))
        .collect();
    keys.sort_unstable();

    let mut overrides = EnvOverrides::default();
    for key in keys {
        let path: Vec<_> = key["BRAIN__".len()..]
            .split("__")
            .map(str::to_ascii_lowercase)
            .collect();
        if !reference_leaf(&reference, &path).is_some_and(|leaf| !leaf.is_table()) {
            return Err(ConfigError::UnknownEnvKey(key.clone()));
        }

        let val = env[key].trim();
        if val.is_empty() {
            overrides.ignored_empty_keys.push(key.clone());
        } else {
            set_path(value, &path, val, &reference);
            overrides.override_keys.push(key.clone());
        }
    }
    Ok(overrides)
}

/// Reference tree containing every scalar override target and its TOML type.
fn coercion_reference() -> toml::Value {
    let mut cfg = Config::for_tests();
    cfg.llm.model = Some(String::new());
    cfg.llm.credentials.kek = Some(String::new());
    cfg.server.tls.cert = Some(PathBuf::new());
    cfg.server.tls.key = Some(PathBuf::new());
    cfg.keystore.dir = Some(PathBuf::new());
    cfg.keystore.replica_dir = Some(PathBuf::new());
    cfg.keystore.signing_seed = Some(String::new());
    let EmbedderConfig::Openai(embedder) = &mut cfg.embedder;
    embedder.key_env = Some(String::new());
    embedder.key_file = Some(PathBuf::new());
    let mut reference = toml::Value::try_from(&cfg).expect("invariant: Config serializes to TOML");
    let schema = serde_json::to_value(&cfg).expect("invariant: Config serializes to JSON");
    admit_unset_optionals(&mut reference, &schema);
    reference.as_table_mut().expect("config table").insert(
        "statement_vectors".into(),
        toml::Value::try_from(&cfg.statement_vectors)
            .expect("invariant: StatementVectorsConfig serializes to TOML"),
    );
    let shard = reference["shard"].as_table_mut().expect("shard table");
    for field in ["arena_capacity_bytes", "wal_segment_size_bytes"] {
        shard.insert(field.to_owned(), toml::Value::String(String::new()));
    }
    reference
}

/// Every optional field is an override target even when its default is unset.
/// An unset field's override value is coerced from its text alone; a string
/// field whose value can look numeric must be set in `coercion_reference`.
fn admit_unset_optionals(reference: &mut toml::Value, schema: &serde_json::Value) {
    let (Some(table), serde_json::Value::Object(fields)) = (reference.as_table_mut(), schema)
    else {
        return;
    };
    for (name, field) in fields {
        match table.get_mut(name) {
            Some(child) => admit_unset_optionals(child, field),
            None if field.is_null() => {
                table.insert(name.clone(), toml::Value::Boolean(false));
            }
            None => {}
        }
    }
}

fn reference_leaf<'a>(reference: &'a toml::Value, path: &[String]) -> Option<&'a toml::Value> {
    path.iter()
        .try_fold(reference, |cursor, segment| cursor.as_table()?.get(segment))
}

fn reference_leaf_is_string(reference: &toml::Value, path: &[String]) -> bool {
    matches!(
        reference_leaf(reference, path),
        Some(toml::Value::String(_))
    )
}

/// Coerce a trimmed env-var string to the most specific TOML scalar that fits.
/// When `force_string` is set the value is kept verbatim as a `String` — this
/// is how string-typed targets (secrets, model ids, addresses, paths) accept
/// values that happen to look numeric or boolean. Byte-size strings (e.g.
/// "2GiB") also fall through to `String`, which is what
/// `deserialize_human_bytes` expects.
fn coerce_leaf(raw: &str, force_string: bool) -> toml::Value {
    if force_string {
        return toml::Value::String(raw.to_owned());
    }
    match raw {
        // protocol-token: config value syntax (byte unit or TOML boolean)
        "true" => return toml::Value::Boolean(true),
        // protocol-token: config value syntax (byte unit or TOML boolean)
        "false" => return toml::Value::Boolean(false),
        _ => {}
    }
    if let Ok(i) = raw.parse::<i64>() {
        return toml::Value::Integer(i);
    }
    // Only treat as float if it contains a decimal point or scientific 'e'.
    if (raw.contains('.') || raw.contains('e') || raw.contains('E')) && raw.parse::<f64>().is_ok() {
        return toml::Value::Float(raw.parse::<f64>().expect("just checked"));
    }
    toml::Value::String(raw.to_owned())
}

fn set_path(value: &mut toml::Value, path: &[String], leaf: &str, reference: &toml::Value) {
    if path.is_empty() {
        return;
    }
    let force_string = reference_leaf_is_string(reference, path);
    let mut cursor = value;
    for segment in &path[..path.len() - 1] {
        if !matches!(cursor, toml::Value::Table(_)) {
            *cursor = toml::Value::Table(toml::value::Table::new());
        }
        let toml::Value::Table(table) = cursor else {
            unreachable!("ensured above");
        };
        cursor = table
            .entry(segment.clone())
            .or_insert_with(|| toml::Value::Table(toml::value::Table::new()));
    }
    if !matches!(cursor, toml::Value::Table(_)) {
        *cursor = toml::Value::Table(toml::value::Table::new());
    }
    let toml::Value::Table(table) = cursor else {
        unreachable!("ensured above");
    };
    let leaf_key = path.last().expect("path non-empty").clone();
    table.insert(leaf_key, coerce_leaf(leaf, force_string));
}

// ----------------------------------------------------------------------------
// load
// ----------------------------------------------------------------------------

impl Config {
    /// Read config from disk and apply env overrides from the live process env.
    pub fn load(path: impl AsRef<Path>) -> Result<(Config, EnvOverrides), ConfigError> {
        let env: HashMap<String, String> = std::env::vars().collect();
        Self::load_with_env(path, &env)
    }

    /// Read config from disk, applying overrides from `env` instead of the
    /// global process environment. Used by tests to avoid global env mutation.
    pub fn load_with_env(
        path: impl AsRef<Path>,
        env: &HashMap<String, String>,
    ) -> Result<(Config, EnvOverrides), ConfigError> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path).map_err(|source| ConfigError::Read {
            path: path.to_owned(),
            source,
        })?;
        let mut value: toml::Value = toml::from_str(&raw).map_err(|error| {
            let offset = error.span().map_or(0, |span| span.start);
            let line = raw.bytes().take(offset).filter(|&b| b == b'\n').count() + 1;
            ConfigError::Parse {
                path: path.to_owned(),
                line,
                message: error.message().to_owned(),
            }
        })?;
        fn normalize_secret(table: Option<&mut toml::Value>, key: &str) {
            let Some(table) = table.and_then(toml::Value::as_table_mut) else {
                return;
            };
            if let Some(toml::Value::String(secret)) = table.get_mut(key) {
                let trimmed = secret.trim();
                if trimmed.is_empty() {
                    table.remove(key);
                } else if trimmed.len() != secret.len() {
                    *secret = trimmed.to_owned();
                }
            }
        }

        normalize_secret(value.get_mut("admin"), "token");
        normalize_secret(
            value
                .get_mut("llm")
                .and_then(|table| table.get_mut("credentials")),
            "kek",
        );
        normalize_secret(value.get_mut("keystore"), "signing_seed");
        let overrides = apply_env_overrides(&mut value, env)?;
        for (name, field) in [
            (
                "admin.token",
                value.get("admin").and_then(|table| table.get("token")),
            ),
            (
                "llm.credentials.kek",
                value
                    .get("llm")
                    .and_then(|table| table.get("credentials"))
                    .and_then(|table| table.get("kek")),
            ),
            (
                "keystore.signing_seed",
                value
                    .get("keystore")
                    .and_then(|table| table.get("signing_seed")),
            ),
        ] {
            if field.is_some_and(|value| !value.is_str()) {
                return Err(ConfigError::Invariant(format!("{name} must be a string")));
            }
        }
        let cfg: Config = value.try_into().map_err(|source| ConfigError::Validate {
            path: path.to_owned(),
            detail: validation_detail(
                overrides
                    .key_for_validation_error(&source)
                    .map(|key| (key, env.get(key).map_or("", |value| value.trim()))),
                &source,
            ),
            source: Box::new(source),
        })?;
        cfg.validate_post()?;
        Ok((cfg, overrides))
    }

    /// Check all credentials required to start serving requests.
    pub fn check_required(&self, env: &impl Fn(&str) -> Option<String>) -> Result<(), ConfigError> {
        let mut missing = Vec::new();
        if !self.admin.has_token() {
            missing.push(
                "\n  [admin] token\n      the operator secret every admin request presents\n      \
                 set BRAIN__ADMIN__TOKEN, or token under [admin] in the config file"
                    .to_owned(),
            );
        }

        let EmbedderConfig::Openai(embedder) = &self.embedder;
        if embedder.resolve_key_with(env).is_err() {
            let (setting, hint) = match embedder.key_source() {
                Some(EmbedderKeySource::Env(var)) => {
                    (format!("key_env = {var:?}"), format!("set {var}"))
                }
                Some(EmbedderKeySource::File(path)) => (
                    format!("key_file = {path:?}"),
                    "make the named file readable and give it a nonblank key".to_owned(),
                ),
                None => (
                    "key_env or key_file".to_owned(),
                    "set key_env to the name of a variable holding the key, or key_file to a \
                     readable file holding the key"
                        .to_owned(),
                ),
            };
            missing.push(format!(
                "\n  [embedder] {setting}\n      the embedding endpoint's API key\n      {hint}"
            ));
        }

        if missing.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::MissingRequired(missing))
        }
    }

    pub fn bounds_overrides(&self) -> brain_core::bounds::Overrides {
        brain_core::bounds::Overrides {
            llm_fanout: self.workers.extractor.batch_size,
            inflight_memories_ceiling: self.bounds.inflight_memories_ceiling,
            derivation_preparation_bytes: self.bounds.derivation_preparation_bytes,
        }
    }

    /// Minimal valid `Config` used by integration tests that need to
    /// construct an [`AdminState`](crate::admin::AdminState) without
    /// reading a TOML file. Numeric defaults mirror `config/dev.toml`.
    #[doc(hidden)]
    pub fn for_tests() -> Self {
        Self {
            server: ServerConfig {
                listen_addr: "127.0.0.1:0".parse().expect("addr"),
                metrics_addr: "127.0.0.1:0".parse().expect("addr"),
                admin_addr: "127.0.0.1:0".parse().expect("addr"),
                tls: TlsConfig::default(),
                loopback_confidential: default_loopback_confidential(),
                request_deadline_ms: default_request_deadline_ms(),
                boot_replay_budget_ms: default_boot_replay_budget_ms(),
            },
            storage: StorageConfig {
                data_dir: PathBuf::from("/tmp/brain-test"),
                shard_count: Some(1),
            },
            shard: ShardConfig {
                arena_capacity_bytes: 1u64 << 20,
                wal_segment_size_bytes: 1u64 << 20,
                write_embed_hedge_percent: default_write_embed_hedge_percent(),
            },
            bounds: BoundsConfig::default(),
            hnsw: HnswConfig {
                m: 16,
                ef_construction: 64,
                ef_search: 64,
                ef_factor: 1,
                pending_capacity: brain_index::PendingCapacity::default(),
            },
            embedder: EmbedderConfig::Openai(OpenaiEmbedderConfig {
                base_url: "https://api.openai.com/v1".into(),
                model: "text-embedding-3-small".into(),
                dimensions: default_embedder_dimensions(),
                key_env: Some("BRAIN_EMBED_OPENAI_KEY".into()),
                key_file: None,
            }),
            rerank: RerankConfig::default(),
            extractors: ExtractorsConfig::default(),
            extraction: ExtractionConfig::default(),
            workers: WorkersConfig::default(),
            memory: MemoryConfig::default(),
            index: IndexConfig::default(),
            retrieval: RetrievalConfig::default(),
            statement_vectors: StatementVectorsConfig::default(),
            monitoring: MonitoringConfig::default(),
            admin: AdminConfig {
                // Non-empty so the admin listener boots in tests; admin
                // HTTP tests present this as `Authorization: Bearer …`.
                token: Some("test-admin-token".to_string()),
            },
            llm: LlmConfig::default(),
            egress: EgressConfig::default(),
            keystore: KeystoreConfig::default(),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn validate_post(&self) -> Result<(), ConfigError> {
        self.retrieval.query_embed_hedge()?;
        self.shard.write_embed_hedge()?;
        let width = self.statement_vectors.width;
        #[cfg(target_os = "linux")]
        let width_valid = StatementVectorWidth::new(width).is_ok();
        #[cfg(not(target_os = "linux"))]
        let width_valid =
            (64..=brain_core::VECTOR_DIM as u16).contains(&width) && width.is_multiple_of(8);
        if !width_valid {
            return Err(ConfigError::Invariant(format!(
                "statement_vectors.width must be in 64..=1024 in steps of 8, got {width}"
            )));
        }
        let batch_size = self.statement_vectors.batch_size;
        if !(1..=MAX_STATEMENT_VECTORS_PER_RECORD).contains(&batch_size) {
            return Err(ConfigError::Invariant(format!(
                "statement_vectors.batch_size must be in 1..=16, got {batch_size}"
            )));
        }
        if self.storage.shard_count == Some(0) {
            return Err(ConfigError::Invariant(
                "storage.shard_count must be >= 1".into(),
            ));
        }
        if self.hnsw.m < 2 {
            return Err(ConfigError::Invariant("hnsw.m must be >= 2".into()));
        }
        if self.hnsw.ef_construction < self.hnsw.m {
            return Err(ConfigError::Invariant(
                "hnsw.ef_construction must be >= hnsw.m".into(),
            ));
        }
        if self.hnsw.ef_search == 0 {
            return Err(ConfigError::Invariant("hnsw.ef_search must be >= 1".into()));
        }
        let max_txn_ops = brain_ops::handlers::txn::MAX_TXN_OPS;
        if self.hnsw.pending_capacity.get() < max_txn_ops as usize {
            return Err(ConfigError::Invariant(format!(
                "hnsw.pending_capacity must be >= {max_txn_ops}"
            )));
        }
        if self.shard.arena_capacity_bytes == 0 {
            return Err(ConfigError::Invariant(
                "shard.arena_capacity_bytes must be > 0".into(),
            ));
        }
        if self.shard.wal_segment_size_bytes == 0 {
            return Err(ConfigError::Invariant(
                "shard.wal_segment_size_bytes must be > 0".into(),
            ));
        }
        if self.server.tls.enabled
            && (self.server.tls.cert.is_none() || self.server.tls.key.is_none())
        {
            return Err(ConfigError::Invariant(
                "server.tls.enabled = true requires both server.tls.cert and server.tls.key".into(),
            ));
        }

        // The one declared endpoint, checked at load: the day an operator
        // first points a deployment at it is the wrong day to find out its
        // URL sends a key in cleartext.
        {
            let EmbedderConfig::Openai(openai) = &self.embedder;
            // Every layer below the dispatcher is built for this width, so a
            // deployment asking for another one is refused here rather than
            // having its every write refused by the arena.
            let stored = brain_embed::VECTOR_DIM as u32;
            if openai.dimensions != stored {
                return Err(ConfigError::Invariant(format!(
                    "`[embedder] dimensions` must be {stored}: vector frames, the HNSW graph \
                     and the ENCODE_VECTOR_DIRECT contract are built for that width; got {}",
                    openai.dimensions
                )));
            }
            if openai.key_env.is_some() && openai.key_file.is_some() {
                return Err(ConfigError::Invariant(
                    "`[embedder]` must name exactly one of `key_env` or `key_file`; \
                     a provider key is never a value in this file"
                        .to_owned(),
                ));
            }
            // The scheme and host rules a credential may be sent under.
            openai.endpoint(self.egress.policy())?;
        }

        // Worker cadences and queue depths. A zero interval busy-spins a shard
        // core (the scheduler sleeps for the interval each tick); a zero
        // channel capacity silently drops every enqueued item; a zero
        // drain/batch stalls the worker. All are config errors, not runtime
        // surprises — validate them at boot.
        let w = &self.workers;

        // Optional maintenance cadences: only constrained when set.
        for (name, v) in [
            ("workers.decay_interval_sec", w.decay_interval_sec),
            ("workers.snapshot_interval_sec", w.snapshot_interval_sec),
            (
                "workers.hnsw_maintenance_interval_sec",
                w.hnsw_maintenance_interval_sec,
            ),
            (
                "workers.idempotency_cleanup_interval_sec",
                w.idempotency_cleanup_interval_sec,
            ),
            (
                "workers.slot_reclamation_interval_sec",
                w.slot_reclamation_interval_sec,
            ),
            (
                "workers.wal_retention_interval_sec",
                w.wal_retention_interval_sec,
            ),
            ("workers.edge_scrub_interval_sec", w.edge_scrub_interval_sec),
            (
                "workers.counter_reconciliation_interval_sec",
                w.counter_reconciliation_interval_sec,
            ),
            (
                "workers.embedder_cache_eviction_interval_sec",
                w.embedder_cache_eviction_interval_sec,
            ),
        ] {
            if let Some(v) = v {
                require_nonzero(name, v)?;
            }
        }

        require_nonzero("workers.auto_edge.interval_ms", w.auto_edge.interval_ms)?;
        require_nonzero(
            "workers.auto_edge.channel_capacity",
            w.auto_edge.channel_capacity as u64,
        )?;
        require_nonzero(
            "workers.auto_edge.batch_size",
            w.auto_edge.batch_size as u64,
        )?;

        w.space_link_policy()?;

        require_nonzero("workers.causal_edge.interval_ms", w.causal_edge.interval_ms)?;
        require_nonzero(
            "workers.causal_edge.channel_capacity",
            w.causal_edge.channel_capacity as u64,
        )?;
        require_nonzero(
            "workers.causal_edge.batch_size",
            w.causal_edge.batch_size as u64,
        )?;

        require_nonzero("workers.extractor.interval_ms", w.extractor.interval_ms)?;
        require_nonzero(
            "workers.extractor.channel_capacity",
            w.extractor.channel_capacity as u64,
        )?;
        require_nonzero(
            "workers.extractor.drain_per_cycle",
            w.extractor.drain_per_cycle as u64,
        )?;
        // An explicitly configured fan-out of zero issues no provider call and
        // derives nothing. Unset is not zero: it means the machine decides.
        if let Some(batch_size) = w.extractor.batch_size {
            require_nonzero("workers.extractor.batch_size", batch_size as u64)?;
        }
        require_nonzero(
            "workers.extractor.max_apply_attempts_per_memory",
            w.extractor.max_apply_attempts_per_memory as u64,
        )?;
        require_nonzero(
            "workers.extractor.provider_reachable_window_ms",
            w.extractor.provider_reachable_window_ms,
        )?;
        require_nonzero(
            "workers.extractor.max_item_attributable_failures",
            w.extractor.max_item_attributable_failures as u64,
        )?;
        require_nonzero(
            "workers.extractor.max_transient_attempts",
            w.extractor.max_transient_attempts as u64,
        )?;

        require_nonzero(
            "workers.ambiguity_resolver.interval_secs",
            w.ambiguity_resolver.interval_secs,
        )?;
        require_nonzero(
            "workers.confidence_sweep.interval_secs",
            w.confidence_sweep.interval_secs,
        )?;
        require_nonzero(
            "workers.llm_cache_sweep.interval_secs",
            w.llm_cache_sweep.interval_secs,
        )?;
        require_nonzero(
            "workers.supersession_sweeper.period_seconds",
            w.supersession_sweeper.period_seconds,
        )?;
        require_nonzero(
            "workers.statement_reclaim.period_seconds",
            w.statement_reclaim.period_seconds,
        )?;
        require_nonzero(
            "workers.frame_reclaim.period_seconds",
            w.frame_reclaim.period_seconds,
        )?;
        require_nonzero(
            "workers.frame_reclaim.batch_size",
            w.frame_reclaim.batch_size as u64,
        )?;

        require_nonzero(
            "workers.frame_reclaim.frame_ceiling",
            w.frame_reclaim.frame_ceiling as u64,
        )?;

        Ok(())
    }
}

// ----------------------------------------------------------------------------
// Unit tests (env-override + parser primitives). Integration round-trip lives
// in `tests/config.rs`.
// ----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_redacted_value_is_removed_where_it_stands_alone_and_kept_inside_other_text() {
        assert_eq!(
            redact_value("invalid value: integer `3`, expected u32", "3"),
            "invalid value: integer `<redacted>`, expected u32"
        );
        assert_eq!(
            redact_value(r#"invalid type: string "a\"b", expected u32"#, "a\"b"),
            r#"invalid type: string "<redacted>", expected u32"#
        );
        assert_eq!(redact_value("x 33 3", "3"), "x 33 <redacted>");
        assert_eq!(redact_value("-key- in `k`", "-key-"), "<redacted> in `k`");
    }

    #[test]
    fn preparation_ceiling_accepts_toml_and_environment_overrides() {
        let mut value: toml::Value =
            toml::from_str(include_str!("../../../../config/dev.toml")).unwrap();
        value.as_table_mut().unwrap().insert(
            "bounds".into(),
            toml::from_str("inflight_memories_ceiling = 4").unwrap(),
        );
        let config: Config = value.clone().try_into().unwrap();
        assert_eq!(config.bounds_overrides().inflight_memories_ceiling, Some(4));
        let key = "BRAIN__BOUNDS__INFLIGHT_MEMORIES_CEILING";
        let overrides = apply_env_overrides(&mut value, &env_of(&[(key, "2")])).unwrap();
        assert_eq!(overrides.override_keys, [key]);
        let config: Config = value.try_into().unwrap();
        assert_eq!(config.bounds_overrides().inflight_memories_ceiling, Some(2));
    }

    #[test]
    fn the_provider_pool_idle_timeout_defaults_and_rejects_zero() {
        let default: super::LlmConfig = toml::from_str("").unwrap();
        assert_eq!(default.pool_idle_timeout_secs.get(), 90);
        let configured: super::LlmConfig = toml::from_str("pool_idle_timeout_secs = 15").unwrap();
        assert_eq!(configured.pool_idle_timeout_secs.get(), 15);
        assert!(toml::from_str::<super::LlmConfig>("pool_idle_timeout_secs = 0").is_err());
    }

    /// An operator names a provider key's ceiling by endpoint and model; a
    /// key not named keeps the machine-derived ceiling, and a zero ceiling
    /// is refused.
    #[test]
    fn a_provider_call_ceiling_is_configured_per_endpoint_and_model() {
        let default: super::LlmConfig = toml::from_str("").unwrap();
        assert!(default.call_ceilings.is_empty());
        let configured: super::LlmConfig = toml::from_str(
            "[call_ceilings.\"https://api.openai.com/v1\"]\n\"gpt-4.1-mini\" = 400\n",
        )
        .unwrap();
        assert_eq!(
            configured
                .call_ceilings
                .calls("https://api.openai.com/v1/", "gpt-4.1-mini")
                .map(std::num::NonZeroU32::get),
            Some(400)
        );
        assert_eq!(
            configured
                .call_ceilings
                .calls("https://api.openai.com/v1", "gpt-4.1"),
            None
        );
        assert!(toml::from_str::<super::LlmConfig>(
            "[call_ceilings.\"https://api.openai.com/v1\"]\n\"gpt-4.1-mini\" = 0\n"
        )
        .is_err());
    }

    /// An operator names an embedding host's request limits by endpoint and
    /// model; a limit left out keeps the provider's documented one, and a
    /// zero limit is refused.
    #[test]
    fn embedding_request_limits_are_configured_per_endpoint_and_model() {
        let default: super::LlmConfig = toml::from_str("").unwrap();
        assert!(default.embed_request_limits.is_empty());
        let configured: super::LlmConfig = toml::from_str(
            "[embed_request_limits.\"http://127.0.0.1:8000/v1\".\"bge-m3\"]\ninputs = 64\n",
        )
        .unwrap();
        let limits = configured.embed_request_limits.limits(
            "http://127.0.0.1:8000/v1/",
            "bge-m3",
            brain_llm::OPENAI_REQUEST_LIMITS,
        );
        assert_eq!(limits.inputs().get(), 64);
        assert_eq!(limits.tokens(), brain_llm::OPENAI_REQUEST_LIMITS.tokens());
        assert!(toml::from_str::<super::LlmConfig>(
            "[embed_request_limits.\"http://127.0.0.1:8000/v1\".\"bge-m3\"]\ntokens = 0\n"
        )
        .is_err());
    }

    #[test]
    fn extraction_uses_model_limits_high_anthropic_effort_and_low_openai_effort_by_default() {
        use brain_llm::providers::{anthropic::AnthropicEffort, openai::OpenAiReasoningEffort};

        for config in [
            LlmExtractorConfig::default(),
            toml::from_str("").unwrap(),
            toml::from_str::<Config>(include_str!("../../../../config/dev.toml"))
                .unwrap()
                .extractors
                .llm,
            toml::from_str::<Config>(include_str!("../../../../config/docker.toml"))
                .unwrap()
                .extractors
                .llm,
        ] {
            assert_eq!(config.max_tokens, None);
            assert_eq!(
                config.models.anthropic_effort("claude-sonnet-5-5"),
                Some(AnthropicEffort::High)
            );
            assert_eq!(config.models.anthropic_effort("claude-haiku-4-5"), None);
            assert_eq!(
                config.models.openai_reasoning_effort("gpt-6.2-sol"),
                OpenAiReasoningEffort::Low
            );
        }
    }

    #[test]
    fn extraction_provider_config_applies_overrides_to_the_named_models() {
        use brain_llm::providers::{anthropic::AnthropicEffort, openai::OpenAiReasoningEffort};

        let config: LlmExtractorConfig = toml::from_str(
            r#"
            max_tokens = 32000
            [models.anthropic_effort]
            "claude-sonnet-5-5" = "medium"
            [models.openai_reasoning_effort]
            "gpt-6.2-sol" = "none"
            "#,
        )
        .unwrap();
        assert_eq!(config.max_tokens.map(NonZeroU32::get), Some(32_000));
        assert_eq!(
            config.models.anthropic_effort("claude-sonnet-5-5"),
            Some(AnthropicEffort::Medium)
        );
        assert_eq!(
            config.models.anthropic_effort("claude-opus-5-5"),
            Some(AnthropicEffort::High)
        );
        assert_eq!(
            config.models.openai_reasoning_effort("gpt-6.2-sol"),
            OpenAiReasoningEffort::None
        );
        assert_eq!(
            config.models.openai_reasoning_effort("gpt-6-luna"),
            OpenAiReasoningEffort::Low
        );

        #[cfg(target_os = "linux")]
        {
            let events = crate::logging::capture_json(|| config.log_provider_summary());
            assert_eq!(events.len(), 3);
            assert_eq!(events[0]["fields"]["declared_max_tokens"], 32_000);
            assert_eq!(events[1]["fields"]["effort"], "medium");
            assert_eq!(events[2]["fields"]["reasoning_effort"], "none");
        }
    }

    #[test]
    fn extraction_provider_config_refuses_zero_budget_and_unknown_effort() {
        for text in [
            "max_tokens = 0",
            "[models.anthropic_effort]\nclaude = 'minimal'",
            "[models.openai_reasoning_effort]\ngpt = 'automatic'",
        ] {
            assert!(
                toml::from_str::<LlmExtractorConfig>(text).is_err(),
                "{text}"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_history_policy_reported_in_config_summary() {
        use std::io::Write;
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct LogBuffer(Arc<Mutex<Vec<u8>>>);

        impl Write for LogBuffer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        fn captured(emit: impl FnOnce()) -> Vec<serde_json::Value> {
            let log = LogBuffer::default();
            let subscriber = tracing_subscriber::fmt()
                .json()
                .with_max_level(tracing::Level::INFO)
                .with_writer({
                    let log = log.clone();
                    move || log.clone()
                })
                .finish();
            tracing::subscriber::with_default(subscriber, emit);
            let bytes = log.0.lock().unwrap();
            serde_json::Deserializer::from_slice(&bytes)
                .into_iter()
                .collect::<Result<_, _>>()
                .unwrap()
        }

        let memory: MemoryConfig =
            toml::from_str("max_entries_per_memory = 7\nmax_age = 11\n").unwrap();
        let events = captured(|| memory.log_boot());
        let fields = events
            .iter()
            .map(|event| &event["fields"])
            .find(|fields| fields["message"] == "memory lifecycle configured")
            .expect("memory lifecycle summary");
        assert_eq!(fields["max_entries_per_memory"], serde_json::json!(7));
        assert_eq!(fields["max_age_secs"], serde_json::json!(11));
    }

    #[test]
    fn memories_forget_grace_rejects_overflow() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/docker.toml");
        for (value, detail) in [
            ("18446744074", "exceeds the Unix timestamp nanosecond range"),
            ("unparseable", "must be a nonnegative integer in seconds"),
        ] {
            let env = env_of(&[("BRAIN__MEMORY__FORGET_GRACE", value)]);
            let error = Config::load_with_env(&path, &env).unwrap_err().to_string();
            assert!(error.contains("memory.forget_grace"), "{error}");
            assert!(error.contains(detail), "{error}");
        }
    }

    fn parse_statement_vectors(section: &str) -> Result<Config, toml::de::Error> {
        let base = r#"
[server]
listen_addr = "127.0.0.1:7070"
metrics_addr = "127.0.0.1:9090"
admin_addr = "127.0.0.1:9091"

[storage]
data_dir = "fixture"

[shard]
arena_capacity_bytes = "1MiB"
wal_segment_size_bytes = "4MiB"

[hnsw]
m = 16
ef_construction = 64
ef_search = 64

[embedder]
kind = "openai"
base_url = "https://api.openai.com/v1"
model = "text-embedding-3-small"
key_env = "BRAIN_TEST_EMBEDDER_KEY"
"#;
        toml::from_str(&format!("{base}\n{section}"))
    }

    fn parsed_statement_vectors(section: &str) -> Config {
        parse_statement_vectors(section).unwrap()
    }

    #[test]
    fn statement_vectors_width_outside_range_is_refused() {
        for width in [63, 100, 1032] {
            let config = parsed_statement_vectors(&format!("[statement_vectors]\nwidth = {width}"));
            let error = config.validate_post().unwrap_err().to_string();
            assert!(
                error.contains(&format!(
                    "statement_vectors.width must be in 64..=1024 in steps of 8, got {width}"
                )),
                "{error}"
            );
        }
    }

    #[test]
    fn statement_vectors_batch_outside_range_is_refused() {
        for batch in [0, 17] {
            let config =
                parsed_statement_vectors(&format!("[statement_vectors]\nbatch_size = {batch}"));
            let error = config.validate_post().unwrap_err().to_string();
            assert!(
                error.contains(&format!(
                    "statement_vectors.batch_size must be in 1..=16, got {batch}"
                )),
                "{error}"
            );
        }
    }

    #[test]
    fn statement_vectors_defaults_load() {
        for section in ["", "[statement_vectors]"] {
            let config = parsed_statement_vectors(section);
            config.validate_post().unwrap();
            assert_eq!(config.statement_vectors.width, 256);
            assert_eq!(config.statement_vectors.batch_size, 16);
        }
    }

    #[test]
    fn statement_vectors_refuse_removed_prefix_truncation_key() {
        let error = parse_statement_vectors("prefix_truncation = true")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unknown field `prefix_truncation`"),
            "{error}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn statement_vectors_resolve_default_width_without_opt_in() {
        let config = parsed_statement_vectors("");
        config.validate_post().unwrap();
        let deployment = StatementVectorDeployment::resolve(
            &config.statement_vectors,
            &MachineBounds::default(),
        );
        assert_eq!(deployment.width().get(), 256);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn docker_preset_resolves_256_wide_statement_vectors() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/docker.toml");
        let (config, _) = Config::load_with_env(path, &HashMap::new()).expect("load Docker preset");
        let deployment = StatementVectorDeployment::resolve(
            &config.statement_vectors,
            &MachineBounds::default(),
        );

        assert_eq!(deployment.width().get(), 256);
    }

    fn env_of(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn env_key(path: &[String]) -> String {
        format!("BRAIN__{}", path.join("__").to_ascii_uppercase())
    }

    fn leaf_paths(value: &serde_json::Value, path: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
        match value {
            serde_json::Value::Object(fields) => {
                for (name, field) in fields {
                    path.push(name.clone());
                    leaf_paths(field, path, out);
                    path.pop();
                }
            }
            _ => out.push(path.clone()),
        }
    }

    #[test]
    fn extraction_worker_memory_limit_env_override_loads() {
        let mut value = toml::Value::try_from(Config::for_tests()).unwrap();
        let env = env_of(&[("BRAIN__EXTRACTION__WORKER__MEMORY_LIMIT_MB", "1024")]);
        let overrides = apply_env_overrides(&mut value, &env).expect("the key is accepted");
        assert_eq!(
            overrides.override_keys,
            ["BRAIN__EXTRACTION__WORKER__MEMORY_LIMIT_MB"]
        );
        let extraction: ExtractionConfig = value["extraction"]
            .clone()
            .try_into()
            .expect("the override deserializes");
        assert_eq!(
            extraction.worker.memory_limit_mb,
            std::num::NonZeroU64::new(1024)
        );
    }

    #[test]
    fn unknown_env_key_is_refused() {
        let mut value = toml::Value::try_from(Config::for_tests()).unwrap();
        for key in [
            "BRAIN__EXTRACTION__WORKER__NO_SUCH_FIELD",
            "BRAIN__NO_SUCH_SECTION__FIELD",
            "BRAIN__EXTRACTION__WORKER",
        ] {
            let failed = apply_env_overrides(&mut value, &env_of(&[(key, "1")]))
                .expect_err("an unknown key is refused");
            assert!(
                matches!(&failed, ConfigError::UnknownEnvKey(refused) if refused == key),
                "{key}: {failed}"
            );
        }
    }

    #[test]
    fn every_config_field_including_unset_optionals_accepts_env_override() {
        let schema = serde_json::to_value(Config::for_tests()).unwrap();
        let mut paths = Vec::new();
        leaf_paths(&schema, &mut Vec::new(), &mut paths);
        assert!(paths
            .iter()
            .any(|path| path.join(".") == "extraction.worker.memory_limit_mb"));
        let base = toml::Value::try_from(Config::for_tests()).unwrap();
        let refused: Vec<_> = paths
            .iter()
            .map(|path| env_key(path))
            .filter(|key| apply_env_overrides(&mut base.clone(), &env_of(&[(key, "1")])).is_err())
            .collect();
        assert!(refused.is_empty(), "refused env keys: {refused:?}");
    }

    #[derive(Debug, Deserialize, Serialize)]
    struct FrameReclaimTestConfig {
        #[serde(default)]
        workers: WorkersConfig,
    }

    #[test]
    fn space_link_policy_resolves_both_edge_sections() {
        let cfg: FrameReclaimTestConfig = toml::from_str(
            "[workers.auto_edge]\ntop_k = 3\n\
             [workers.succession]\nwindow_seconds = 60\nweight_min = 0.2\n\
             cross_session = true\n",
        )
        .unwrap();
        let policy = cfg.workers.space_link_policy().unwrap();
        let auto = policy.auto().expect("auto_edge is enabled");
        assert_eq!(auto.top_k(), 3);
        let temporal = policy.temporal().expect("succession is enabled");
        assert_eq!(temporal.window_nanos(), 60_000_000_000);
        assert_eq!(temporal.weight_min(), 0.2);
        assert!(temporal.cross_session());

        let defaults = WorkersConfig::default().space_link_policy().unwrap();
        assert_eq!(defaults.auto().map(|a| a.top_k()), Some(5));
        assert_eq!(
            defaults.temporal().map(|t| t.window_nanos()),
            Some(1_800_000_000_000)
        );
    }

    #[test]
    fn space_link_policy_disables_a_stage_and_ignores_its_knobs() {
        let cfg: FrameReclaimTestConfig = toml::from_str(
            "[workers.auto_edge]\nenabled = false\ntop_k = 0\n\
             [workers.succession]\nenabled = false\nweight_min = 2.0\n",
        )
        .unwrap();
        let policy = cfg.workers.space_link_policy().unwrap();
        assert!(policy.auto().is_none());
        assert!(policy.temporal().is_none());
    }

    #[test]
    fn space_link_policy_refuses_an_enabled_stage_out_of_range() {
        for (document, section) in [
            ("[workers.auto_edge]\ntop_k = 9\n", "workers.auto_edge"),
            (
                "[workers.succession]\nwindow_seconds = 0\n",
                "workers.succession",
            ),
            (
                "[workers.succession]\nweight_min = 1.0\n",
                "workers.succession",
            ),
        ] {
            let cfg: FrameReclaimTestConfig = toml::from_str(document).unwrap();
            let error = cfg.workers.space_link_policy().unwrap_err().to_string();
            assert!(error.contains(section), "{document}: {error}");
        }
    }

    #[test]
    fn omitted_frame_reclaim_section_defaults_to_enabled() {
        for document in ["", "[workers]\n"] {
            let cfg: FrameReclaimTestConfig = toml::from_str(document).unwrap();
            assert!(cfg.workers.frame_reclaim.enabled);
            assert_eq!(cfg.workers.frame_reclaim.period_seconds, 86_400);
            assert_eq!(cfg.workers.frame_reclaim.batch_size, 16);
            assert_eq!(cfg.workers.frame_reclaim.frame_ceiling, 64);
            assert_eq!(
                cfg.workers.frame_reclaim,
                FrameReclaimWorkerConfig::default()
            );
        }
    }

    #[test]
    fn frame_reclaim_fields_override_defaults_and_round_trip() {
        for (field, value) in [
            ("enabled", "false"),
            ("period_seconds", "172800"),
            ("batch_size", "3"),
            ("frame_ceiling", "7"),
        ] {
            let cfg: FrameReclaimTestConfig =
                toml::from_str(&format!("[workers.frame_reclaim]\n{field} = {value}\n")).unwrap();
            let expected = match field {
                "enabled" => FrameReclaimWorkerConfig {
                    enabled: false,
                    ..FrameReclaimWorkerConfig::default()
                },
                "period_seconds" => FrameReclaimWorkerConfig {
                    period_seconds: 172_800,
                    ..FrameReclaimWorkerConfig::default()
                },
                "batch_size" => FrameReclaimWorkerConfig {
                    batch_size: 3,
                    ..FrameReclaimWorkerConfig::default()
                },
                "frame_ceiling" => FrameReclaimWorkerConfig {
                    frame_ceiling: 7,
                    ..FrameReclaimWorkerConfig::default()
                },
                _ => unreachable!(),
            };
            assert_eq!(cfg.workers.frame_reclaim, expected);
            let encoded = toml::to_string(&cfg).unwrap();
            let decoded: FrameReclaimTestConfig = toml::from_str(&encoded).unwrap();
            assert_eq!(decoded.workers.frame_reclaim, expected);
        }
    }

    #[test]
    fn extractor_retry_backoff_defaults_and_refuses_an_invalid_pair() {
        let defaults: WorkersConfig = toml::from_str("").unwrap();
        assert_eq!(defaults.extractor.retry_backoff, RetryBackoff::default());

        let configured: WorkersConfig =
            toml::from_str("[extractor.retry_backoff]\nbase_ms = 2000\ncap_ms = 9000\n").unwrap();
        assert_eq!(
            configured.extractor.retry_backoff,
            RetryBackoff::new(
                std::time::Duration::from_secs(2),
                std::time::Duration::from_secs(9),
            )
            .unwrap()
        );
        let encoded = toml::to_string(&configured).unwrap();
        let decoded: WorkersConfig = toml::from_str(&encoded).unwrap();
        assert_eq!(
            decoded.extractor.retry_backoff,
            configured.extractor.retry_backoff
        );

        for (base, cap) in [(0, 60_000), (5_000, 4_999)] {
            let error = toml::from_str::<WorkersConfig>(&format!(
                "[extractor.retry_backoff]\nbase_ms = {base}\ncap_ms = {cap}\n"
            ))
            .unwrap_err()
            .to_string();
            assert!(error.contains("workers.extractor.retry_backoff"), "{error}");
        }
    }

    #[test]
    fn snapshot_cadence_refuses_zero() {
        let mut cfg = Config::for_tests();
        cfg.workers = toml::from_str("snapshot_interval_sec = 0").unwrap();
        let error = cfg.validate_post().unwrap_err().to_string();
        assert!(error.contains("workers.snapshot_interval_sec"), "{error}");
    }

    #[test]
    fn frame_reclaim_rejects_zero_frame_ceiling() {
        let parsed: FrameReclaimTestConfig =
            toml::from_str("[workers.frame_reclaim]\nframe_ceiling = 0\n").unwrap();
        let mut cfg = Config::for_tests();
        cfg.workers.frame_reclaim = parsed.workers.frame_reclaim;
        let error = cfg.validate_post().unwrap_err().to_string();
        assert!(
            error.contains("workers.frame_reclaim.frame_ceiling"),
            "{error}"
        );
    }

    #[test]
    fn frame_reclaim_rejects_unknown_fields() {
        let error =
            toml::from_str::<FrameReclaimTestConfig>("[workers.frame_reclaim]\nunknown = 1\n")
                .unwrap_err();
        assert!(error.to_string().contains("unknown field `unknown`"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn frame_reclaim_configuration_reaches_worker_builder() {
        use brain_workers::Worker;
        use std::sync::Arc;
        use std::time::Duration;

        struct UnusedDispatcher;
        impl brain_embed::Dispatcher for UnusedDispatcher {
            fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
                panic!("frame reclaim does not embed")
            }
            fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                panic!("frame reclaim does not embed")
            }
            fn query_prefix(&self) -> &str {
                ""
            }
            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let parts = brain_workers::test_support::shard_parts(dir.path());
        let writer = Arc::new(brain_ops::RealWriterHandle::new(
            parts.stores,
            parts.hnsw_writer,
        ));
        for enabled in [true, false] {
            let cfg: FrameReclaimTestConfig = toml::from_str(&format!(
                "[workers.frame_reclaim]\nenabled = {enabled}\nperiod_seconds = 172800\nbatch_size = 3\nframe_ceiling = 7\n"
            ))
            .unwrap();
            let spawn = crate::shard::ShardSpawnConfig::new(dir.path(), Arc::new(UnusedDispatcher))
                .with_frame_reclaim(
                    cfg.workers.frame_reclaim.worker_config(),
                    cfg.workers.frame_reclaim.knobs(),
                );
            let worker = brain_workers::FrameReclaimWorker::new(writer.clone())
                .with_config(spawn.frame_reclaim().clone())
                .with_knobs(spawn.frame_reclaim_knobs());
            let received = worker.config();
            assert_eq!(received.enabled, enabled);
            assert_eq!(received.interval, Duration::from_secs(172_800));
            assert_eq!(received.batch_size, 3);
            assert_eq!(worker.knobs().frame_ceiling, 7);
        }
    }

    /// The index uses the configured graph parameters and pending slot limit.
    #[test]
    fn every_hnsw_config_field_reaches_the_index() {
        let graph = "m = 32\nef_construction = 300\nef_search = 128\nef_factor = 4\n";
        let parse = |capacity| {
            toml::from_str::<HnswConfig>(&format!("{graph}pending_capacity = {capacity}\n"))
        };
        assert!(parse(0).is_err());
        let default: HnswConfig = toml::from_str(graph).expect("default pending capacity");
        assert_eq!(default.pending_capacity.get(), 1_024);

        let mut cfg = Config::for_tests();
        assert_eq!(cfg.hnsw.pending_capacity, default.pending_capacity);
        cfg.hnsw = default;
        cfg.validate_post().expect("default capacity validates");
        cfg.hnsw = parse(999).expect("nonzero capacity parses");
        let err = cfg
            .validate_post()
            .expect_err("capacity below transaction limit");
        assert!(matches!(
            err,
            ConfigError::Invariant(message) if message == "hnsw.pending_capacity must be >= 1000"
        ));
        cfg.hnsw = parse(1_000).expect("transaction-sized capacity parses");
        cfg.validate_post()
            .expect("transaction-sized capacity validates");
        let (index, writer) = brain_index::SharedHnsw::new_with_pending_capacity(
            cfg.hnsw.index_params(),
            cfg.hnsw.pending_capacity,
        )
        .expect("config-derived index settings must validate");
        let p = index.params();
        assert_eq!(p.m, 32, "m must be carried");
        assert_eq!(p.ef_construction, 300, "ef_construction must be carried");
        assert_eq!(p.ef_search, 128, "ef_search must be carried");
        assert_eq!(p.ef_factor, 4, "ef_factor must be carried");
        assert!(writer.try_reserve(1_000).is_ok());
        assert!(matches!(
            writer.try_reserve(1_001),
            Err(brain_index::PendingAdmissionError::BatchTooLarge {
                requested: 1_001,
                capacity: 1_000,
            })
        ));
    }

    /// `ef_factor` is absent from every config written before it existed, so
    /// its default has to be the value that reproduces prior behaviour.
    #[test]
    fn omitted_ef_factor_defaults_to_one() {
        let cfg: HnswConfig = toml::from_str("m = 16\nef_construction = 200\nef_search = 64\n")
            .expect("a pre-existing [hnsw] section must still parse");
        assert_eq!(
            cfg.ef_factor, 1,
            "an omitted ef_factor must not change behaviour"
        );
    }

    /// Every field of `[workers]` must be accounted for, and every cadence
    /// among them must arrive at the worker config the scheduler reads.
    ///
    /// The scheduler takes `worker.config()` once, before its loop, and sleeps
    /// on `cfg.interval` for the life of the process. A cadence not applied
    /// before registration is therefore a cadence that never runs at all —
    /// parsed, validated for non-zero, and then ignored.
    ///
    /// Asserted with distinct, NON-default probes on purpose. A probe equal to
    /// the built-in cadence cannot tell a carried field from an ignored one,
    /// and distinct probes are what catch a key wired to another worker's
    /// kind.
    ///
    /// The destructuring is exhaustive on purpose. A new field in
    /// `WorkersConfig` stops this test compiling until its author says whether
    /// it is a cadence that has to reach a worker, and dropping a name from
    /// the inventory leaves its binding unused.
    #[cfg(target_os = "linux")]
    #[test]
    fn every_workers_cadence_reaches_its_worker() {
        let cfg = WorkersConfig {
            decay_interval_sec: Some(1_001),
            // Each cadence probe uses a distinct value away from its default.
            snapshot_interval_sec: Some(1_002),
            hnsw_maintenance_interval_sec: Some(1_003),
            idempotency_cleanup_interval_sec: Some(1_004),
            slot_reclamation_interval_sec: Some(1_005),
            wal_retention_interval_sec: Some(1_006),
            edge_scrub_interval_sec: Some(1_007),
            counter_reconciliation_interval_sec: Some(1_008),
            embedder_cache_eviction_interval_sec: Some(1_010),
            ..WorkersConfig::default()
        };

        let WorkersConfig {
            decay_interval_sec,
            snapshot_interval_sec,
            hnsw_maintenance_interval_sec,
            idempotency_cleanup_interval_sec,
            slot_reclamation_interval_sec,
            wal_retention_interval_sec,
            edge_scrub_interval_sec,
            counter_reconciliation_interval_sec,
            embedder_cache_eviction_interval_sec,
            auto_edge: _,
            extractor: _,
            succession: _,
            causal_edge: _,
            statement_reclaim: _,
            frame_reclaim: _,
            predicate_gc: _,
            ambiguity_resolver: _,
            confidence_sweep: _,
            llm_cache_sweep: _,
            supersession_sweeper: _,
        } = cfg.clone();

        // Fully qualified, because these are the names an operator reads in a
        // validation error and writes in a config file.
        let inventory = [
            (
                "workers.decay_interval_sec",
                WorkerKind::Decay,
                decay_interval_sec,
            ),
            (
                "workers.snapshot_interval_sec",
                WorkerKind::Snapshot,
                snapshot_interval_sec,
            ),
            (
                "workers.hnsw_maintenance_interval_sec",
                WorkerKind::HnswMaintenance,
                hnsw_maintenance_interval_sec,
            ),
            (
                "workers.idempotency_cleanup_interval_sec",
                WorkerKind::IdempotencyCleanup,
                idempotency_cleanup_interval_sec,
            ),
            (
                "workers.slot_reclamation_interval_sec",
                WorkerKind::SlotReclamation,
                slot_reclamation_interval_sec,
            ),
            (
                "workers.wal_retention_interval_sec",
                WorkerKind::WalRetention,
                wal_retention_interval_sec,
            ),
            (
                "workers.edge_scrub_interval_sec",
                WorkerKind::EdgeScrub,
                edge_scrub_interval_sec,
            ),
            (
                "workers.counter_reconciliation_interval_sec",
                WorkerKind::CounterReconcile,
                counter_reconciliation_interval_sec,
            ),
            (
                "workers.embedder_cache_eviction_interval_sec",
                WorkerKind::EmbedderCacheEvict,
                embedder_cache_eviction_interval_sec,
            ),
        ];

        let resolved = cfg.maintenance_worker_configs();
        assert_eq!(
            inventory.len(),
            resolved.len(),
            "the inventory of [workers] cadences changed size: carry the field \
             to its worker and name it here"
        );

        for (name, kind, declared) in inventory {
            let declared = declared.expect("every probe above is set");
            let defaults = WorkerConfig::defaults_for(kind);
            assert_ne!(
                declared,
                defaults.interval.as_secs(),
                "{name}'s probe equals the built-in cadence, so the assertion \
                 below would pass against unwired code: pick another probe"
            );
            let (_, got) = resolved
                .iter()
                .find(|(resolved_kind, _)| *resolved_kind == kind)
                .unwrap_or_else(|| panic!("{name} reaches no worker config"));
            assert_eq!(
                got.interval,
                std::time::Duration::from_secs(declared),
                "{name} must reach the worker config the scheduler reads"
            );
            // The cadence is the only knob a `[workers]` interval may move.
            assert_eq!(
                got.enabled, defaults.enabled,
                "{name} must not change whether its worker is enabled"
            );
            assert_eq!(
                got.batch_size, defaults.batch_size,
                "{name} must not change its worker's batch size"
            );
            assert_eq!(
                got.max_runtime, defaults.max_runtime,
                "{name} must not change its worker's max runtime"
            );
        }

        // Pairwise distinct, so a key wired to the wrong kind fails the
        // assertion above rather than coinciding with it.
        let mut carried: Vec<u64> = resolved
            .iter()
            .map(|(_, worker_cfg)| worker_cfg.interval.as_secs())
            .collect();
        carried.sort_unstable();
        carried.dedup();
        assert_eq!(
            carried.len(),
            resolved.len(),
            "the probes must be pairwise distinct or a cross-wired key passes"
        );

        // An omitted cadence must leave the built-in one in place: a config
        // naming none of these keys has to run exactly as no config at all.
        for (kind, got) in WorkersConfig::default().maintenance_worker_configs() {
            assert_eq!(
                got.interval,
                WorkerConfig::defaults_for(kind).interval,
                "omitting a cadence must leave {} on its built-in interval",
                kind.name()
            );
        }

        for kind in [WorkerKind::AccessBoost, WorkerKind::Checkpoint] {
            assert!(
                !resolved.iter().any(|(declared, _)| *declared == kind),
                "{} has no [workers] key and must resolve no cadence",
                kind.name()
            );
        }
    }

    #[test]
    fn human_bytes_binary_units() {
        assert_eq!(parse_human_bytes("1GiB").unwrap(), 1u64 << 30);
        assert_eq!(parse_human_bytes("256MiB").unwrap(), 256 * (1u64 << 20));
        assert_eq!(parse_human_bytes("4KiB").unwrap(), 4096);
        assert_eq!(parse_human_bytes("1TiB").unwrap(), 1u64 << 40);
    }

    #[test]
    fn human_bytes_decimal_units() {
        assert_eq!(parse_human_bytes("1KB").unwrap(), 1_000);
        assert_eq!(parse_human_bytes("1MB").unwrap(), 1_000_000);
        assert_eq!(parse_human_bytes("2GB").unwrap(), 2_000_000_000);
    }

    #[test]
    fn human_bytes_bare_number() {
        assert_eq!(parse_human_bytes("1024").unwrap(), 1024);
        assert_eq!(parse_human_bytes("1024B").unwrap(), 1024);
        assert_eq!(parse_human_bytes("0").unwrap(), 0);
    }

    #[test]
    fn human_bytes_rejects_bad_suffix() {
        assert!(matches!(
            parse_human_bytes("1XYZ"),
            Err(ConfigError::BadByteSuffix(_))
        ));
        assert!(matches!(
            parse_human_bytes("100gigs"),
            Err(ConfigError::BadByteSuffix(_))
        ));
    }

    #[test]
    fn human_bytes_rejects_missing_digits() {
        assert!(matches!(
            parse_human_bytes("GiB"),
            Err(ConfigError::BadByteDigits(_))
        ));
        assert!(matches!(
            parse_human_bytes(""),
            Err(ConfigError::BadByteDigits(_))
        ));
    }

    #[test]
    fn coerce_leaf_handles_primitive_types() {
        assert_eq!(coerce_leaf("true", false), toml::Value::Boolean(true));
        assert_eq!(coerce_leaf("false", false), toml::Value::Boolean(false));
        assert_eq!(coerce_leaf("42", false), toml::Value::Integer(42));
        assert_eq!(coerce_leaf("-7", false), toml::Value::Integer(-7));
        assert_eq!(coerce_leaf("0.5", false), toml::Value::Float(0.5));
        assert_eq!(coerce_leaf("1e3", false), toml::Value::Float(1000.0));
        // Strings that aren't numeric or bool keep type String — including
        // byte-size syntax that human_bytes will parse downstream.
        assert_eq!(
            coerce_leaf("2GiB", false),
            toml::Value::String("2GiB".into())
        );
        assert_eq!(
            coerce_leaf("127.0.0.1:9090", false),
            toml::Value::String("127.0.0.1:9090".into())
        );
    }

    #[test]
    fn coerce_leaf_force_string_keeps_numeric_looking_values() {
        // A string-typed target (secret / model id / path) must keep a
        // numeric- or bool-looking value verbatim rather than re-typing it.
        assert_eq!(
            coerce_leaf("12345678", true),
            toml::Value::String("12345678".into())
        );
        assert_eq!(
            coerce_leaf("true", true),
            toml::Value::String("true".into())
        );
        assert_eq!(
            coerce_leaf("99999", true),
            toml::Value::String("99999".into())
        );
    }

    #[test]
    fn reference_marks_string_secrets_and_numeric_fields() {
        let reference = coercion_reference();
        // Secrets / ids / addresses are string-typed.
        assert!(reference_leaf_is_string(
            &reference,
            &["admin".into(), "token".into()]
        ));
        // A hex sealing key is the strongest case for this guard: it can
        // consist entirely of digits, and re-typing it to an integer would
        // make the server refuse to boot on a valid key.
        assert!(reference_leaf_is_string(
            &reference,
            &["llm".into(), "credentials".into(), "kek".into()]
        ));
        assert!(reference_leaf_is_string(
            &reference,
            &["llm".into(), "model".into()]
        ));
        assert!(reference_leaf_is_string(
            &reference,
            &["server".into(), "listen_addr".into()]
        ));
        // Genuine numeric fields are not string-typed.
        assert!(!reference_leaf_is_string(
            &reference,
            &["storage".into(), "shard_count".into()]
        ));
        assert!(!reference_leaf_is_string(
            &reference,
            &["workers".into(), "auto_edge".into(), "interval_ms".into()]
        ));
        // Unknown paths default to non-string (numeric heuristic).
        assert!(!reference_leaf_is_string(
            &reference,
            &["nope".into(), "missing".into()]
        ));
    }

    #[test]
    fn set_path_replaces_existing_scalar() {
        let reference = coercion_reference();
        let mut value: toml::Value = toml::from_str("[a]\nb = 1\n").unwrap();
        set_path(
            &mut value,
            &["a".into(), "b".into()],
            "0.0.0.0:8080",
            &reference,
        );
        let s = value["a"]["b"].as_str().unwrap();
        assert_eq!(s, "0.0.0.0:8080");
    }

    #[test]
    fn set_path_forces_string_for_secret_leaf() {
        let reference = coercion_reference();
        let mut value: toml::Value = toml::from_str("[admin]\ntoken = \"x\"\n").unwrap();
        set_path(
            &mut value,
            &["admin".into(), "token".into()],
            "48291057",
            &reference,
        );
        assert_eq!(value["admin"]["token"].as_str().unwrap(), "48291057");
    }

    #[test]
    fn admin_config_has_token_trims_whitespace() {
        let mut admin = AdminConfig::default();
        assert!(!admin.has_token(), "unset token is not usable");
        admin.token = Some("   ".to_string());
        assert!(!admin.has_token(), "whitespace-only token is not usable");
        admin.token = Some(String::new());
        assert!(!admin.has_token(), "empty token is not usable");
        admin.token = Some("real-secret".to_string());
        assert!(admin.has_token(), "a real token is usable");
    }

    #[test]
    fn debug_redacts_secrets() {
        let mut cfg = Config::for_tests();
        cfg.llm.credentials.kek = Some("sk-supersecret-value".to_string());
        cfg.admin.token = Some("operator-token-value".to_string());
        let rendered = format!("{cfg:?}");
        assert!(
            !rendered.contains("sk-supersecret-value"),
            "api_key must not appear in Debug output"
        );
        assert!(
            !rendered.contains("operator-token-value"),
            "admin token must not appear in Debug output"
        );
        assert!(
            rendered.contains("[redacted]"),
            "Debug output must mark secrets as [redacted]"
        );
    }

    fn entry(base_url: &str) -> OpenaiEmbedderConfig {
        OpenaiEmbedderConfig {
            base_url: base_url.to_owned(),
            model: "text-embedding-3-small".to_owned(),
            dimensions: brain_embed::VECTOR_DIM as u32,
            key_env: Some("BRAIN_EMBED_OPENAI_KEY".to_owned()),
            key_file: None,
        }
    }

    /// A config embedding through the explicit hosted variant.
    fn hosted(api: OpenaiEmbedderConfig) -> Config {
        let mut cfg = Config::for_tests();
        cfg.embedder = EmbedderConfig::Openai(api);
        cfg
    }

    /// The one embedder is the endpoint, and the section parses to it.
    #[test]
    fn the_embedder_is_the_configured_endpoint() {
        let parsed: EmbedderConfig = toml::from_str(
            "kind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\n\
             model = \"text-embedding-3-small\"\nkey_env = \"K\"",
        )
        .expect("an endpoint section parses");
        assert_eq!(parsed.model(), "text-embedding-3-small");
        assert!(matches!(parsed, EmbedderConfig::Openai(_)));
    }

    #[test]
    fn an_unknown_embedder_kind_is_refused() {
        let err = toml::from_str::<EmbedderConfig>("kind = \"unsupported\"\nmodel = \"whatever\"")
            .expect_err("only one kind is served")
            .to_string();
        assert!(err.contains("\"unsupported\""), "{err}");
        assert!(err.contains("\"openai\""), "{err}");
    }

    /// An `[embedder]` section with no `kind` is refused naming the key, not
    /// the fields of a variant the operator never selected.
    #[test]
    fn an_embedder_section_without_a_kind_is_refused_by_name() {
        let err = toml::from_str::<EmbedderConfig>("model = \"text-embedding-3-small\"")
            .expect_err("the kind is required")
            .to_string();
        assert!(err.contains("kind"), "{err}");
    }

    #[test]
    fn a_provider_must_name_exactly_one_key_source() {
        let mut api = entry("https://api.openai.com/v1");
        api.key_env = None;
        let mut cfg = hosted(api);
        let err = cfg
            .check_required(&|_| None)
            .expect_err("neither source named");
        assert!(
            matches!(&err, ConfigError::MissingRequired(entries) if entries.iter().any(|entry| entry.contains("key_env"))),
            "{err:?}"
        );

        let EmbedderConfig::Openai(api) = &mut cfg.embedder;
        api.key_env = Some("BRAIN_EMBED_OPENAI_KEY".into());
        assert!(cfg.validate_post().is_ok(), "one source is enough");

        let EmbedderConfig::Openai(api) = &mut cfg.embedder;
        api.key_file = Some(PathBuf::from("/run/secrets/embed"));
        let err = cfg.validate_post().expect_err("both sources named");
        assert!(err.to_string().contains("exactly one"), "{err}");
    }

    /// A width other than the stored one would have the arena refuse every
    /// write. It is refused at load, where an operator can read why.
    #[test]
    fn a_provider_must_ask_for_the_stored_width() {
        let mut api = entry("https://api.openai.com/v1");
        api.dimensions = 1536;
        let mut cfg = hosted(api);
        let err = cfg.validate_post().expect_err("a foreign width");
        assert!(
            err.to_string()
                .contains(&brain_embed::VECTOR_DIM.to_string()),
            "{err}"
        );
        assert!(err.to_string().contains("1536"), "{err}");
        let EmbedderConfig::Openai(api) = &mut cfg.embedder;
        api.dimensions = brain_embed::VECTOR_DIM as u32;
        assert!(cfg.validate_post().is_ok());
    }

    /// A key sent over plain http is readable by everything on the path. The
    /// hosted egress policy admits only https, and the refusal happens at load.
    #[test]
    fn http_to_a_host_that_is_not_the_loopback_is_refused_at_load() {
        for base in [
            "http://api.openai.com/v1",
            "http://10.0.0.7:8000/v1",
            "http://embed.internal/v1",
        ] {
            let cfg = hosted(entry(base));
            let err = cfg.validate_post().unwrap_err().to_string();
            assert!(err.contains("allowed scheme"), "{base}: {err}");
        }
    }

    /// Local vLLM and Ollama development is why the development egress
    /// policy exists: under it a loopback engine may be reached over http.
    #[test]
    fn a_loopback_engine_may_be_reached_over_http() {
        for base in [
            "http://localhost:8000/v1",
            "http://127.0.0.1:11434/v1",
            "http://[::1]:8000/v1",
        ] {
            let mut cfg = hosted(entry(base));
            cfg.egress.allow_local_base_url = true;
            assert!(cfg.validate_post().is_ok(), "{base} is a local engine");
        }
    }

    /// An entry holds a variable name and a path, never key material.
    /// `GET /v1/config` serialises this struct, so a key placed here would be
    /// readable by every admin-token holder.
    #[test]
    fn the_hosted_entry_has_no_field_a_key_could_be_written_into() {
        let json = serde_json::to_value(entry("https://api.openai.com/v1")).expect("serialises");
        let mut fields: Vec<&str> = json
            .as_object()
            .expect("an object")
            .keys()
            .map(String::as_str)
            .collect();
        fields.sort_unstable();
        assert_eq!(
            fields,
            vec!["base_url", "dimensions", "key_env", "key_file", "model"],
            "a new field here must not be able to hold a credential",
        );
        // `deny_unknown_fields` is what stops a key being smuggled in under
        // a name this struct does not have.
        assert!(toml::from_str::<OpenaiEmbedderConfig>(
            "base_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\napi_key = \"sk-live\""
        )
        .is_err());
    }

    #[test]
    fn a_key_is_read_from_the_variable_the_entry_names() {
        let mut api = entry("https://api.openai.com/v1");
        api.key_env = Some("BRAIN_TEST_EMBED_KEY".into());
        let env = |k: &str| match k {
            "BRAIN_TEST_EMBED_KEY" => Some("  sk-from-env\n".to_owned()),
            _ => None,
        };
        assert_eq!(api.resolve_key_with(&env).expect("a key"), "sk-from-env");
    }

    #[test]
    fn a_key_is_read_from_the_file_the_entry_names() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("embed.key");
        std::fs::write(&path, "sk-from-file\n").expect("write the key");
        let mut api = entry("https://api.openai.com/v1");
        api.key_env = None;
        api.key_file = Some(path);
        assert_eq!(
            api.resolve_key_with(&|_| None).expect("a key"),
            "sk-from-file"
        );
    }

    /// Every refusal names the entry and the variable or the path, and nothing
    /// that was read from either: these messages reach a log and an operator's
    /// terminal.
    #[test]
    fn a_key_failure_never_quotes_what_it_read() {
        let mut api = entry("https://api.openai.com/v1");
        api.key_env = Some("BRAIN_TEST_EMBED_KEY".into());
        let rendered = api
            .resolve_key_with(&|_| Some("   ".to_owned()))
            .expect_err("whitespace is not a key")
            .to_string();
        assert!(rendered.contains("BRAIN_TEST_EMBED_KEY"), "{rendered}");
        assert!(
            rendered.contains("BRAIN_TEST_EMBED_KEY"),
            "the refusal must name the source whose key is missing: {rendered}",
        );

        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("embed.key");
        std::fs::write(&path, "sk-leaky-value").expect("write the key");
        let mut api = entry("https://api.openai.com/v1");
        api.key_env = None;
        api.key_file = Some(path.clone());
        let key = api.resolve_key_with(&|_| None).expect("a key");
        assert_eq!(key, "sk-leaky-value");
        std::fs::write(&path, "").expect("empty the key");
        let rendered = api
            .resolve_key_with(&|_| None)
            .expect_err("an empty file is not a key")
            .to_string();
        assert!(!rendered.contains("sk-leaky-value"), "{rendered}");
        assert!(rendered.contains("embed.key"), "{rendered}");
        assert!(rendered.contains("embed.key"), "{rendered}");

        // A repeated read from the same file must still quote nothing.
        std::fs::write(&path, "sk-leaky-value").expect("restore the key");
        assert_eq!(
            api.resolve_key_with(&|_| None).expect("a key"),
            "sk-leaky-value"
        );
        std::fs::write(&path, "   ").expect("blank the key");
        let rendered = api
            .resolve_key_with(&|_| None)
            .expect_err("blank is not a key")
            .to_string();
        assert!(!rendered.contains("sk-leaky-value"), "{rendered}");
        assert!(rendered.contains("embed.key"), "{rendered}");
    }

    /// A hosted embedder's key is never in the config, so nothing about it
    /// can reach `Debug` output either.
    #[test]
    fn debug_output_of_the_embedder_carries_no_key() {
        let cfg = hosted(entry("https://api.openai.com/v1"));
        let rendered = format!("{cfg:?}");
        assert!(rendered.contains("BRAIN_EMBED_OPENAI_KEY"), "{rendered}");
        assert!(!rendered.contains("sk-"), "{rendered}");
    }

    /// A declared endpoint is what the deployment embeds through, and it is
    /// checked at load like every other key.
    #[test]
    fn a_declared_hosted_entry_makes_the_deployment_hosted() {
        let cfg = hosted(entry("https://api.betterrate.staging.scalerailabs.com/v1"));
        assert!(matches!(cfg.embedder, EmbedderConfig::Openai(_)));
        assert!(cfg.validate_post().is_ok());
    }

    /// The entry resolves to where to POST and what to ask for under the
    /// OpenAI-compatible transport name used by the binding.
    #[test]
    fn the_hosted_entry_resolves_to_its_endpoint() {
        let endpoint = entry("https://api.betterrate.staging.scalerailabs.com/v1")
            .endpoint(brain_llm::EgressPolicy::Hosted)
            .expect("a well-formed endpoint");
        assert_eq!(endpoint.name(), "openai");
        assert_eq!(
            endpoint.embeddings_url(),
            "https://api.betterrate.staging.scalerailabs.com/v1/embeddings"
        );
        assert_eq!(endpoint.model(), "text-embedding-3-small");
        assert_eq!(endpoint.dimensions(), brain_embed::VECTOR_DIM as u32);
    }

    /// There is no `provider` key. A deployment that still names one is a
    /// parse error, not a deployment that quietly embeds somewhere else.
    #[test]
    fn the_embedder_section_has_no_provider_selector() {
        let err = toml::from_str::<EmbedderConfig>(
            "kind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\n\
             key_env = \"K\"\nprovider = \"betterrate\"",
        )
        .expect_err("`provider` is not a key")
        .to_string();
        assert!(err.contains("provider"), "{err}");
    }

    /// There is no registry. A deployment that still declares one is a parse
    /// error rather than a deployment with endpoints nothing reads.
    #[test]
    fn the_embedder_section_has_no_provider_registry() {
        let err = toml::from_str::<EmbedderConfig>(
            "kind = \"openai\"\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\n\
             key_env = \"K\"\n\n[providers.openai]\nbase_url = \"https://api.openai.com/v1\"\nmodel = \"m\"",
        )
        .expect_err("`providers` is not a key")
        .to_string();
        assert!(err.contains("providers"), "{err}");
    }

    /// The vector space is measured from the endpoint's rows and is not
    /// configurable. An operator asserting one is a parse error rather than
    /// an assertion that silently corrupts the index.
    #[test]
    fn the_hosted_entry_cannot_declare_a_vector_space() {
        let err = toml::from_str::<OpenaiEmbedderConfig>(
            "base_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nvector_space = \"openai:m:384\"",
        )
        .expect_err("a declared space is not a field");
        assert!(err.to_string().contains("vector_space"), "{err}");
    }

    /// The entry reads its own key from its own source, and the key is never
    /// a value in the file.
    #[test]
    fn the_openai_entry_reads_its_key_from_its_own_source() {
        let mut api = entry("https://api.openai.com/v1");
        api.key_env = Some("BRAIN_EMBED_OPENAI_KEY".into());
        let env = |k: &str| match k {
            "BRAIN_EMBED_OPENAI_KEY" => Some("sk-openai".to_owned()),
            _ => None,
        };
        assert_eq!(api.resolve_key_with(&env).expect("a key"), "sk-openai");
    }

    /// The hosted variant is checked at load, because every declared variant
    /// is the live one.
    #[test]
    fn a_hosted_entry_is_checked_at_load() {
        let cfg = hosted(entry("http://embed.internal/v1"));
        let err = cfg
            .validate_post()
            .expect_err("a cleartext host is refused at load");
        assert!(err.to_string().contains("allowed scheme"), "{err}");
    }

    /// `dimensions` defaults to the stored width, so an entry that omits it
    /// is the width every storage layer is built for.
    #[test]
    fn an_omitted_width_is_the_stored_width() {
        let parsed: OpenaiEmbedderConfig = toml::from_str(
            "base_url = \"https://api.openai.com/v1\"\nmodel = \"m\"\nkey_env = \"K\"",
        )
        .expect("an entry parses");
        assert_eq!(parsed.dimensions, brain_embed::VECTOR_DIM as u32);
    }

    #[test]
    fn set_path_inserts_into_missing_section() {
        let mut value: toml::Value = toml::from_str("[a]\nb = 1\n").unwrap();
        let reference = coercion_reference();
        set_path(
            &mut value,
            &["c".into(), "d".into(), "e".into()],
            "true",
            &reference,
        );
        // "true" coerces to a Boolean (unknown path → numeric heuristic).
        assert!(value["c"]["d"]["e"].as_bool().unwrap());
    }

    #[test]
    fn egress_defaults_to_hosted_and_accepts_explicit_development_mode() {
        assert_eq!(
            EgressConfig::default().policy(),
            brain_llm::EgressPolicy::Hosted
        );
        let development: EgressConfig = toml::from_str("allow_local_base_url = true").unwrap();
        assert_eq!(development.policy(), brain_llm::EgressPolicy::Development);
        let mut local = hosted(entry("http://127.0.0.1:8000/v1"));
        assert!(local.validate_post().is_err());
        local.egress = development;
        assert!(local.validate_post().is_ok());
    }
}
