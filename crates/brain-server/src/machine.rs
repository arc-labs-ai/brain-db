//! How much memory this process may use.
//!
//! Every other capacity knob in the engine is a number an operator typed.
//! This module is the one that asks the machine instead, so the rest can be
//! derived from a real ceiling rather than from a guess that happens to be
//! right on a laptop and wrong in a 512 MiB container.
//!
//! The ceiling is whatever binds first: a cgroup limit if the process is in a
//! limited cgroup, otherwise what the host can actually hand out. A cgroup
//! limit is a *cap*, not a reservation — a container limited to 8 GiB on a
//! host with 1 GiB free still cannot get 8 GiB — so when both are known the
//! smaller one wins.
//!
//! Sensing can fail: an unreadable `/proc`, a hostile sandbox, a non-Linux
//! build. A failed reading is reported as `None` rather than smoothed over
//! with a plausible number, and the budgets below fall back to a floor small
//! enough to be safe anywhere. Pretending to know is the one answer that
//! cannot be recovered from.
//!
//! What the budget bounds is derivation's *in-flight* bytes — prompt, response
//! schema and response buffer held while an LLM call is outstanding — not
//! stored data. Stored data is cheap by comparison (a memory is ~82 KB on disk
//! and 7 vectors of 1024 f32s, ~28 KB resident) and is already bounded by the
//! arena and the index configuration.

mod stats_scans;

use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::bounds::{MachineBounds, WAL_RECORD_BUDGET_BYTES};
use brain_core::nodes::assertion_derivation::SchemaViewLimits;
use brain_core::{CacheConsumer, CacheGrant, CacheRefusal, MemoryBudget};
use brain_metadata::space_schema::{ActiveSchemaError, SchemaSnapshotLimits, SystemSchemaBaseline};
use brain_metadata::system_schema::SYSTEM_SCHEMA_SOURCE;
use brain_protocol::schema::{
    parse_schema_with_limits, schema_declaration_bytes, ParseError, SchemaItem, SchemaParseLimits,
};
use brain_storage::wal::payload::{SchemaPageSource, MAX_SCHEMA_PAGE_ROWS};
use brain_storage::wal::record::{FOOTER_LEN, HEADER_LEN, MAX_PAYLOAD};

pub use stats_scans::{
    StatsScanExecutor, StatsScanFailure, StatsScanStartError, StatsScanSubmitError,
};

/// The share of the sensed ceiling that derivation may hold in flight.
///
/// One tenth. The process is not an LLM client with a database attached: the
/// HNSW graphs, the write arena, the metadata cache and the request path all
/// live in the same address space and all of them are *durable* holders, while
/// in-flight derivation payloads are transient. Transient work that can be
/// queued must never be the reason a durable structure cannot grow, so it gets
/// the small share. Ten percent of 512 MiB is ~51 MiB, which at the few
/// hundred KB a prompt-plus-response occupies still admits dozens of
/// concurrent derivations — the fraction constrains a pathological burst, not
/// normal operation.
pub const DERIVATION_MEMORY_PERCENT: u64 = 10;

/// The minimum locked-memory limit for a shard to start.
///
/// This is the limit glommio's io_uring reactor checks before it will create
/// itself. The figure is fixed rather than derived from the shard count or the
/// ring size, and a process under it cannot bring up a single shard.
pub const MIN_LOCKED_MEMORY_BYTES: u64 = 512 * 1024;

/// The share of the sensed ceiling every redb page cache in the process may
/// occupy together: each shard's metadata database and LLM response database,
/// split by [`metadata_cache_share_for`] and [`llm_cache_share_for`].
///
/// Twenty percent — twice derivation's tenth, and for the opposite reason. A
/// redb page cache is not a reservation: redb allocates nothing at open and
/// grows the cache as pages are touched, so this figure is the point at which
/// eviction starts rather than a block of memory taken out of circulation. On
/// a machine larger than the data it will never be reached; on a machine
/// smaller than the data it is the only thing that stops the cache growing
/// until the kernel intervenes. That asymmetry — costs nothing when generous,
/// saves the process when tight — is what earns it the larger share.
/// Derivation's tenth has to be reserved whether or not it is used, because
/// admission hands it out in advance.
///
/// Three quarters fund shard metadata, resident records, publication overlap,
/// namespace metadata, aids, credentials, API keys and erasure receipts. One
/// quarter funds the shard response caches.
pub const REDB_CACHE_MEMORY_PERCENT: u64 = 20;

/// The share of the sensed ceiling the lexical index writers may occupy,
/// summed over every writer in the process.
///
/// Ten percent. A tantivy writer heap is a watermark rather than a
/// reservation: the arena grows a megabyte at a time as terms are buffered,
/// and the writer closes a segment once the remaining budget falls below
/// tantivy's own margin. So the figure is the point at which a segment is
/// flushed, and it is reached only under sustained write load — the same
/// asymmetry the metadata page cache has, which is why it gets a comparable
/// share.
///
/// What the share buys is segment size. A larger heap means fewer, larger
/// segments and less merge work for the same corpus; a smaller one means the
/// writer flushes more often. Neither is a correctness boundary, so the share
/// is divided rather than floored high.
pub const TEXT_WRITER_HEAP_MEMORY_PERCENT: u64 = 10;

/// Bound this process's CPU embedding passes by the pool they run in.
///
/// A batch inside the CPU embedder holds one of a shard's blocking lanes for
/// the whole forward pass, so a shard admits as many passes as the lanes its
/// pool always keeps. A bound above them admits a pass that waits for the pool
/// to grow, delaying the pass in front of it and amortising nothing.
///
/// `brain-embed` cannot see the pools this process runs per shard, so it is
/// told. The figure is the resolved `embed_passes_per_shard`, which the
/// sizing table has already checked against `blocking_lanes_min`; passing it in
/// rather than reading the constant keeps one number in one place. Call after
/// the bounds are installed and before any shard embeds: the figure is fixed
/// on first read. `false` means something settled it first, which the caller
/// should log because the process is then running a bound nobody chose.
pub fn configure_embed_passes(passes: usize) -> bool {
    brain_embed::passes::configure(passes)
}

/// The share of the sensed ceiling the embedding cache may occupy.
///
/// Five percent, and not divided by the shard count: the dispatcher is built
/// once for the process and every shard holds the same `Arc`, so there is one
/// cache however many shards read it.
///
/// The cache holds a 1024-dimensional vector and the fingerprint of the model
/// that produced it per cued text, and it reaches the share only when that
/// many distinct cues have been embedded — at which point the memory is
/// buying hit rate on a forward pass measured in tens of milliseconds. Below
/// that it costs what it holds and no more.
pub const EMBED_CACHE_MEMORY_PERCENT: u64 = 5;

/// The shard memory ANN indexes' share of sensed memory, summed across shards.
pub const SPACE_GRAPH_MEMORY_PERCENT: u64 = 5;

/// The smallest embedding cache this server will run with.
///
/// 4 MiB holds a few thousand vectors. Below a cache that can span one
/// request's cues the hit rate collapses to zero and every repeat pays the
/// endpoint's round trip again — and its tokens — so the floor wins over a
/// share that rounds towards nothing.
pub const MIN_EMBED_CACHE_BYTES: u64 = 4 * 1024 * 1024;

/// The machine-derived memory shares cannot promise more than the machine has.
///
/// Fifty percent in total, leaving the shared HNSW graphs, the write arena,
/// the classifier weights (~582 MiB, loaded once *per shard*), the request
/// path and the allocator's own slack the remaining fifty. The assertion is
/// here so that raising any one share has to be argued against the others at
/// compile time rather than discovered under memory pressure.
const _: () = assert!(
    DERIVATION_MEMORY_PERCENT
        + REDB_CACHE_MEMORY_PERCENT
        + TEXT_WRITER_HEAP_MEMORY_PERCENT
        + EMBED_CACHE_MEMORY_PERCENT
        + SPACE_GRAPH_MEMORY_PERCENT
        <= 50,
    "the machine-derived shares must leave the majority of memory to the \
     indexes, the arena, the model weights and the request path"
);

/// Which ceiling bound a memory reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemorySource {
    /// The process's cgroup limit, v2 `memory.max` or v1 `limit_in_bytes`.
    Cgroup,
    /// What the host reports available.
    Physical,
}

impl MemorySource {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cgroup => "cgroup",
            Self::Physical => "physical",
        }
    }
}

/// One reading of the memory ceiling and the limit that set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryReading {
    pub bytes: u64,
    pub source: MemorySource,
}

/// The memory ceiling this process runs under and which limit set it, or
/// `None` if the machine would not say. The same live reading as
/// [`available_memory_bytes`].
#[must_use]
pub fn memory_reading() -> Option<MemoryReading> {
    #[cfg(target_os = "linux")]
    {
        linux::sense()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Memory this process may use, in bytes, or `None` if the machine would not
/// say.
///
/// A live reading, not a cached one: `MemAvailable` moves with the rest of the
/// host and a caller asking a second time wants the second answer. Callers
/// that need a number to stay still for the life of the process should derive
/// it once and pass that reading to [`probe`].
#[must_use]
pub fn available_memory_bytes() -> Option<u64> {
    // The engine runs on Linux; other hosts build the portable half of the
    // crate for tooling and tests. Nothing there can sense them honestly, so
    // nothing claims to.
    memory_reading().map(|reading| reading.bytes)
}

/// The soft locked-memory limit for this process, in bytes, or `None` if the
/// machine would not say.
#[must_use]
pub fn locked_memory_limit_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        linux::locked_memory_limit_bytes()
    }
    #[cfg(not(target_os = "linux"))]
    {
        // The engine runs on Linux; other hosts build the portable half of the
        // crate for tooling and tests. Nothing here can sense them honestly,
        // so nothing here claims to.
        None
    }
}

/// The soft limit on open file descriptors for this process, or `None` if the
/// machine would not say.
///
/// Read once at boot and passed to [`probe`]: every descriptor budget the
/// resolver derives is a share of it, and a process whose limit is raised
/// while it runs keeps the budgets it booted with. Read through `getrlimit` on
/// every unix target, so a native macOS run is sized against its own limit
/// rather than the default.
#[must_use]
pub fn fd_soft_limit() -> Option<usize> {
    #[cfg(unix)]
    {
        rlimit::open_files_soft_limit()
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Timed rounds of [`wal_flush_latency`]: the fewest whose median discards
/// one outlier on either side.
const WAL_FLUSH_SAMPLES: usize = 3;

/// The file [`wal_flush_latency`] times its flushes on, removed after the
/// measurement.
const WAL_FLUSH_PROBE_FILE: &str = ".wal-flush-probe";

/// How long one durable WAL flush takes on the device holding `data_dir`, or
/// `None` when the probe file could not be written, flushed or removed.
///
/// Each round appends one [`WAL_RECORD_BUDGET_BYTES`] record to the end of a
/// file and `fdatasync`s it, as a group commit appends to its segment; the
/// first round, which also creates the file, is not timed. The median of the
/// timed rounds is returned. Taken once at boot, before the sizing table is
/// resolved, so every bound derived from it describes one reading of the
/// device.
#[must_use]
pub fn wal_flush_latency(data_dir: &std::path::Path) -> Option<std::time::Duration> {
    let path = data_dir.join(WAL_FLUSH_PROBE_FILE);
    let measured = time_wal_flushes(&path);
    let removed = std::fs::remove_file(&path);
    match (measured, removed) {
        (Ok(latency), Ok(())) => Some(latency),
        (Err(error), _) | (Ok(_), Err(error)) => {
            tracing::debug!(
                error = %error,
                path = %path.display(),
                "the WAL flush latency could not be measured; the request lane holds one request per core"
            );
            None
        }
    }
}

fn time_wal_flushes(path: &std::path::Path) -> std::io::Result<std::time::Duration> {
    use std::io::Write as _;
    let record = vec![0_u8; WAL_RECORD_BUDGET_BYTES];
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(path)?;
    file.write_all(&record)?;
    file.sync_all()?;
    let mut rounds = [std::time::Duration::ZERO; WAL_FLUSH_SAMPLES];
    for round in &mut rounds {
        let started = std::time::Instant::now();
        file.write_all(&record)?;
        file.sync_data()?;
        *round = started.elapsed();
    }
    rounds.sort_unstable();
    Ok(rounds[WAL_FLUSH_SAMPLES / 2])
}

/// Derivation's share of a given ceiling, before the floor.
///
/// The floor on
/// [`brain_core::bounds::MachineBounds::derivation_budget_bytes`] is what keeps
/// admission from handing out nothing at all; it is not a statement about how
/// much memory the machine has. A caller sizing something else against the
/// same share wants the share itself, because below the floor the floor is the
/// only thing it would ever read and the bound it derived could never respond
/// to a small machine.
/// `None` when the machine would not say, which is an answer and not a zero.
#[must_use]
pub fn derivation_share_for(available_bytes: Option<u64>) -> Option<u64> {
    share_for(available_bytes, DERIVATION_MEMORY_PERCENT)
}

/// A process-wide share of a sensed ceiling, before any division or floor.
///
/// `None` when the machine would not say, which is an answer and not a zero:
/// every bound derived from it then lands on its own floor instead of on a
/// guess. The division across the shards or the writers that open the thing
/// being sized, and the floor under it, both belong to the sizing resolver —
/// this is the percentage and nothing else.
fn share_for(available_bytes: Option<u64>, percent: u64) -> Option<u64> {
    // Divide before multiplying: the product of a plausible byte count and a
    // percentage cannot overflow, but the rule should not depend on that being
    // true of every future percentage. The cost is under 100 bytes.
    available_bytes.map(|bytes| (bytes / 100).saturating_mul(percent))
}

/// Bytes the resident spaces' record page caches may occupy, summed over
/// every shard: a third of the metadata share, which pays for them at boot.
/// The sizing resolver divides it across the shards and keeps as many spaces
/// resident as it pays for.
#[must_use]
pub fn space_records_cache_share_for(available_bytes: Option<u64>) -> Option<u64> {
    metadata_cache_share_for(available_bytes).map(|share| share / 3)
}

/// Bytes the metadata page caches may occupy, summed over every shard.
///
/// Covers process stores and every shard’s fixed metadata, resident records,
/// publication overlap, stats rebuild scans and resident namespace stores.
#[must_use]
pub fn metadata_cache_share_for(available_bytes: Option<u64>) -> Option<u64> {
    redb_cache_share_for(available_bytes).map(|share| share / 4 * 3)
}

/// The LLM response page caches' share, on the same terms, floored at
/// [`brain_core::bounds::MIN_LLM_PAGE_CACHE_BYTES`].
#[must_use]
pub fn llm_cache_share_for(available_bytes: Option<u64>) -> Option<u64> {
    redb_cache_share_for(available_bytes).map(|share| share / 4)
}

/// Bytes every machine-sized redb page cache may occupy together: the
/// metadata and LLM response caches of every shard.
#[must_use]
pub fn redb_cache_share_for(available_bytes: Option<u64>) -> Option<u64> {
    share_for(available_bytes, REDB_CACHE_MEMORY_PERCENT)
}

/// Bytes the lexical index writers may occupy, summed over every writer in
/// the process.
///
/// A shard holds [`brain_core::bounds::TEXT_WRITERS_PER_SHARD`]
/// of them, so the resolver divides this by that times the shard count and
/// clamps the result to the heap range tantivy accepts.
#[must_use]
pub fn text_writer_heap_share_for(available_bytes: Option<u64>) -> Option<u64> {
    share_for(available_bytes, TEXT_WRITER_HEAP_MEMORY_PERCENT)
}

/// Every machine-derived consumer's reservation against the process's
/// [`brain_core::MemoryBudget`], held for the life of the process.
///
/// Built once at boot from the sensed ceiling and the resolved sizing table.
/// Each grant returns its bytes when this value drops, at shutdown.
#[derive(Debug)]
pub struct BootMemory {
    budget: brain_core::MemoryBudget,
    derivation: MemoryBudget,
    _fixed_grants: Vec<brain_core::CacheGrant>,
    runtime: Vec<[(brain_core::CacheConsumer, brain_core::MemoryBudget); 5]>,
    bounds: MachineBounds,
}

/// Preparation bytes a schema validation holds per declaration byte, a byte
/// outside a comment: its parser pairs, AST and verification allocations.
const PREPARATION_BYTES_PER_DECLARATION_BYTE: usize = 16;

/// Preparation bytes a schema validation holds per document byte, comments
/// included: the request's document and the parsed schema's source copy.
const PREPARATION_BYTES_PER_DOCUMENT_BYTE: usize = 2;

/// Half of a validation's preparation holds document copies and half its
/// declaration allocations.
fn preparation_bytes_for(document_bytes: usize, declaration_bytes: usize) -> Option<usize> {
    document_bytes
        .checked_mul(PREPARATION_BYTES_PER_DOCUMENT_BYTE)?
        .max(declaration_bytes.checked_mul(PREPARATION_BYTES_PER_DECLARATION_BYTE)?)
        .checked_mul(2)
}

/// Limits resolved from the installed detector and composer.
#[derive(Clone, Copy, Debug)]
pub struct SchemaExtractorLimits {
    pub label_groups: NonZeroUsize,
    pub labels: NonZeroUsize,
    pub labels_per_group: NonZeroUsize,
    pub prompt_tokens: NonZeroUsize,
}

#[derive(Debug, thiserror::Error)]
pub enum SchemaBudgetError {
    #[error("schema resource allocation does not fit the boot ledger")]
    Allocation,
    #[error("schema derivation reservation: {0}")]
    Reservation(#[from] CacheRefusal),
    #[error("embedded system schema could not be parsed: {0}")]
    BaselineParse(#[from] ParseError),
    #[error("embedded system schema could not be admitted: {0}")]
    Baseline(#[from] ActiveSchemaError),
}

/// The immutable limits shared by snapshot construction, validation and paging.
#[derive(Clone, Copy, Debug)]
pub struct SchemaResourceLimits {
    parser: SchemaParseLimits,
    snapshot: SchemaSnapshotLimits,
    wal_payload_bytes: usize,
    page_rows: usize,
}

impl SchemaResourceLimits {
    pub fn parser(self) -> SchemaParseLimits {
        self.parser
    }

    pub fn snapshot(self) -> SchemaSnapshotLimits {
        self.snapshot
    }

    pub fn check_wal_payload(self, bytes: usize) -> Result<(), ActiveSchemaError> {
        if bytes > self.wal_payload_bytes {
            return Err(ActiveSchemaError::BudgetExceeded {
                resource: "WAL payload bytes",
                limit: self.wal_payload_bytes,
            });
        }
        Ok(())
    }

    pub fn page_rows(
        self,
        queue_seats: usize,
        queue_bytes: usize,
        worker_admits: usize,
    ) -> Option<NonZeroUsize> {
        NonZeroUsize::new(
            self.page_rows
                .min(queue_seats)
                .min(queue_bytes / std::mem::size_of::<SchemaPageSource>())
                .min(worker_admits),
        )
    }
}

/// One system schema and its reservation, shared across the shards.
#[derive(Debug)]
pub struct SchemaBaseline {
    compiled: Arc<SystemSchemaBaseline>,
    _memory: CacheGrant,
}

impl SchemaBaseline {
    pub fn compiled(&self) -> &Arc<SystemSchemaBaseline> {
        &self.compiled
    }
}

/// The shard's part of the derivation reservation. One owner consumes it.
#[derive(Debug)]
pub struct SchemaShardBudget {
    limits: SchemaResourceLimits,
    baseline: Arc<SchemaBaseline>,
    ledger: MemoryBudget,
    validation_slots: NonZeroUsize,
}

impl SchemaShardBudget {
    pub fn limits(&self) -> SchemaResourceLimits {
        self.limits
    }

    pub fn baseline(&self) -> &Arc<SchemaBaseline> {
        &self.baseline
    }

    pub fn validation_slots(&self) -> NonZeroUsize {
        self.validation_slots
    }

    pub fn reserve_preparation(&self) -> Result<CacheGrant, CacheRefusal> {
        self.reserve(self.limits.snapshot().max_preparation_bytes)
    }

    /// The snapshot retains its grant for as long as any reader holds it.
    pub fn reserve_snapshot(&self) -> Result<CacheGrant, CacheRefusal> {
        self.reserve(self.limits.snapshot().max_snapshot_bytes)
    }

    fn reserve(&self, bytes: usize) -> Result<CacheGrant, CacheRefusal> {
        self.ledger
            .reserve(CacheConsumer::DerivationInFlight, bytes as u64)
    }
}

/// The derivation reservation split between the schema owners and worker work.
#[derive(Debug)]
pub struct SchemaBootBudget {
    worker: CacheGrant,
    shards: Vec<SchemaShardBudget>,
}

impl SchemaBootBudget {
    pub fn into_parts(self) -> (CacheGrant, Vec<SchemaShardBudget>) {
        (self.worker, self.shards)
    }
}

impl BootMemory {
    /// The baseline's checked charge must fit the same limits as an activation.
    pub fn schema_budget(
        &self,
        extractor: SchemaExtractorLimits,
    ) -> Result<SchemaBootBudget, SchemaBudgetError> {
        let bounds = &self.bounds;
        let shards = u64::try_from(bounds.shards).map_err(|_| SchemaBudgetError::Allocation)?;
        let residents =
            brain_core::bounds::space_registry_bounds(bounds, bounds.requests_per_shard)
                .max_resident();
        let resident_slots = u64::try_from(residents)
            .ok()
            .and_then(|residents| residents.checked_mul(shards))
            .filter(|slots| *slots != 0)
            .ok_or(SchemaBudgetError::Allocation)?;
        let worker_admits =
            NonZeroUsize::new(bounds.inflight_memories).ok_or(SchemaBudgetError::Allocation)?;

        let derivation_bytes = self.granted(CacheConsumer::DerivationInFlight);
        let worker_share = derivation_bytes / shards;
        let schema_share =
            NonZeroU64::new(worker_share / 4).ok_or(SchemaBudgetError::Allocation)?;
        let schema_bytes = schema_share
            .get()
            .checked_mul(shards)
            .ok_or(SchemaBudgetError::Allocation)?;
        let worker_bytes = derivation_bytes
            .checked_sub(schema_bytes)
            .ok_or(SchemaBudgetError::Allocation)?;
        let shard_bytes =
            usize::try_from(schema_share.get()).map_err(|_| SchemaBudgetError::Allocation)?;
        // Half the shard's share prepares validations. Every preparation can
        // hold the embedded system schema, so the concurrent validations are
        // the blocking lanes a shard keeps less one, as many as that half
        // holds preparations of the system schema, and never fewer than one.
        let baseline_preparation_bytes = preparation_bytes_for(
            SYSTEM_SCHEMA_SOURCE.len(),
            schema_declaration_bytes(SYSTEM_SCHEMA_SOURCE)?,
        )
        .ok_or(SchemaBudgetError::Allocation)?;
        let validation_slots = NonZeroUsize::new(
            bounds
                .blocking_lanes_min
                .saturating_sub(1)
                .min(worker_admits.get())
                .min(shard_bytes / 2 / baseline_preparation_bytes)
                .max(1),
        )
        .ok_or(SchemaBudgetError::Allocation)?;
        let preparation_bytes = shard_bytes / 2 / validation_slots;
        let retained_slots = residents
            .checked_add(2)
            .ok_or(SchemaBudgetError::Allocation)?;
        let resident_bytes = self.granted(CacheConsumer::ResidentSpaces) / resident_slots;
        let worker_bytes_per_memory =
            (worker_share - schema_share.get()) / worker_admits.get() as u64;
        let snapshot_bytes = (shard_bytes / 2 / retained_slots)
            .min(
                usize::try_from(resident_bytes.min(worker_bytes_per_memory))
                    .map_err(|_| SchemaBudgetError::Allocation)?,
            )
            .min(preparation_bytes / 2);

        let mut parser = SchemaParseLimits::default();
        parser.max_document_bytes = parser
            .max_document_bytes
            .min(brain_ops::handlers::limits::SCHEMA_DOCUMENT_MAX_BYTES)
            .min(preparation_bytes / 2 / PREPARATION_BYTES_PER_DOCUMENT_BYTE);
        parser.max_declaration_bytes = parser
            .max_declaration_bytes
            .min(preparation_bytes / 2 / PREPARATION_BYTES_PER_DECLARATION_BYTE);
        parser.max_work = parser.max_work.min(preparation_bytes / 64);

        // One schema page record fits the bytes the shard's request lane
        // brings to one group commit, less one ordinary write record.
        let wal_payload_bytes = bounds
            .requests_per_shard
            .saturating_mul(WAL_RECORD_BUDGET_BYTES)
            .checked_sub(WAL_RECORD_BUDGET_BYTES + HEADER_LEN + FOOTER_LEN)
            .ok_or(SchemaBudgetError::Allocation)?
            .min(MAX_PAYLOAD as usize);
        // Each staged page holds its selected sources and one encoded WAL payload.
        const PAGE_ENVELOPE_BYTES: usize = 1024;
        const PAGE_SOURCE_BYTES: usize = 16 + 8;
        let page_rows = (wal_payload_bytes.saturating_sub(PAGE_ENVELOPE_BYTES) / PAGE_SOURCE_BYTES)
            .min(
                preparation_bytes.saturating_sub(PAGE_ENVELOPE_BYTES)
                    / (std::mem::size_of::<SchemaPageSource>() + PAGE_SOURCE_BYTES),
            )
            .min(worker_admits.get())
            .min(MAX_SCHEMA_PAGE_ROWS);
        if snapshot_bytes == 0 || parser.max_work == 0 || page_rows == 0 {
            return Err(SchemaBudgetError::Allocation);
        }

        let limits = SchemaResourceLimits {
            parser,
            snapshot: SchemaSnapshotLimits {
                view: SchemaViewLimits {
                    max_entries: snapshot_bytes / std::mem::size_of::<SchemaItem>(),
                    max_text_bytes: snapshot_bytes,
                },
                max_label_groups: extractor.label_groups.get(),
                max_labels: extractor.labels.get().min(usize::from(u16::MAX) + 1),
                max_labels_per_group: extractor.labels_per_group.get(),
                max_prompt_tokens: extractor.prompt_tokens.get(),
                max_canonical_bytes: snapshot_bytes
                    .min(brain_ops::handlers::limits::MERGED_SCHEMA_SOURCE_MAX_BYTES),
                max_snapshot_bytes: snapshot_bytes,
                max_preparation_bytes: preparation_bytes,
            },
            wal_payload_bytes,
            page_rows,
        };
        // The baseline retains both the system document and the qualified snapshot.
        let baseline_bytes = u64::try_from(snapshot_bytes)
            .ok()
            .and_then(|bytes| bytes.checked_mul(2))
            .ok_or(SchemaBudgetError::Allocation)?;
        let worker_bytes = worker_bytes
            .checked_sub(baseline_bytes)
            .filter(|bytes| *bytes > 0)
            .ok_or(SchemaBudgetError::Allocation)?;
        let baseline_grant = self
            .derivation
            .reserve(CacheConsumer::DerivationInFlight, baseline_bytes)?;
        let baseline = parse_schema_with_limits(SYSTEM_SCHEMA_SOURCE, limits.parser())?;
        let baseline = Arc::new(SchemaBaseline {
            compiled: Arc::new(SystemSchemaBaseline::new(&baseline, limits.snapshot())?),
            _memory: baseline_grant,
        });
        let worker = self
            .derivation
            .reserve(CacheConsumer::DerivationInFlight, worker_bytes)?;
        let shards = (0..bounds.shards)
            .map(|_| {
                Ok(SchemaShardBudget {
                    limits,
                    baseline: Arc::clone(&baseline),
                    ledger: self
                        .derivation
                        .reserve_envelope(CacheConsumer::DerivationInFlight, schema_share)?,
                    validation_slots,
                })
            })
            .collect::<Result<_, CacheRefusal>>()?;
        Ok(SchemaBootBudget { worker, shards })
    }

    pub fn memory_ceiling(&self) -> Option<u64> {
        self.budget.ceiling().bytes()
    }

    /// Bytes every boot reservation holds together.
    #[must_use]
    pub fn reserved_bytes(&self) -> u64 {
        self.budget.reserved_bytes()
    }

    /// Bytes the boot reserved for `consumer`: what that consumer may grow
    /// to, and so what it is sized by.
    #[must_use]
    pub fn granted(&self, consumer: brain_core::CacheConsumer) -> u64 {
        self.budget.reserved_by(consumer)
    }

    /// The fixed admission envelope for one shard and runtime store class.
    #[must_use]
    pub fn runtime_envelope(
        &self,
        shard: usize,
        consumer: brain_core::CacheConsumer,
    ) -> Option<&brain_core::MemoryBudget> {
        self.runtime
            .get(shard)?
            .iter()
            .find_map(|(class, budget)| (*class == consumer).then_some(budget))
    }

    /// The one boot line: the ceiling, each consumer's reservation and what
    /// is left.
    pub fn log_summary(&self) {
        use brain_core::CacheConsumer as C;
        let budget = &self.budget;
        tracing::info!(
            ceiling_bytes = budget.ceiling().bytes(),
            ceiling_sensed = budget.ceiling().bytes().is_some(),
            reserved_bytes = budget.reserved_bytes(),
            headroom_bytes = budget.headroom_bytes(),
            derivation_in_flight_bytes = budget.reserved_by(C::DerivationInFlight),
            metadata_page_caches_bytes = budget.reserved_by(C::MetadataPageCaches),
            llm_response_page_caches_bytes = budget.reserved_by(C::LlmResponsePageCaches),
            text_writer_heaps_bytes = budget.reserved_by(C::TextWriterHeaps),
            embedding_cache_bytes = budget.reserved_by(C::EmbeddingCache),
            api_keys_page_cache_bytes = budget.reserved_by(C::ApiKeysPageCache),
            erasure_receipts_page_cache_bytes = budget.reserved_by(C::ErasureReceiptsPageCache),
            resident_spaces_bytes = budget.reserved_by(C::ResidentSpaces),
            space_graphs_bytes = budget.reserved_by(C::SpaceGraphs),
            namespace_metadata_page_caches_bytes =
                budget.reserved_by(C::NamespaceMetadataPageCaches),
            space_publication_page_caches_bytes = budget.reserved_by(C::SpacePublicationPageCaches),
            stats_rebuild_scans_bytes = budget.reserved_by(C::StatsRebuildScans),
            stats_rebuild_scans_per_shard = self.bounds.stats_rebuild_scans_per_shard,
            stats_rebuild_scan_cache_bytes_per_store =
                self.bounds.stats_rebuild_scan_cache_bytes_per_store,
            aids_page_caches_bytes = budget.reserved_by(C::AidsPageCaches),
            llm_credentials_page_caches_bytes = budget.reserved_by(C::LlmCredentialsPageCaches),
            namespace_metadata_cache_bytes_per_store =
                self.bounds.namespace_metadata_cache_bytes_per_store,
            shard_metadata_cache_bytes_per_store = self.bounds.shard_metadata_cache_bytes_per_store,
            space_records_cache_bytes_per_store = self.bounds.space_records_cache_bytes_per_store,
            space_graph_cache_bytes_per_store = self.bounds.space_graph_cache_bytes_per_store,
            space_publication_cache_bytes_per_store =
                self.bounds.space_publication_cache_bytes_per_store,
            aids_cache_bytes_per_store = self.bounds.aids_cache_bytes_per_store,
            credentials_cache_bytes_per_store = self.bounds.credentials_cache_bytes_per_store,
            llm_response_cache_bytes_per_store = self.bounds.llm_response_cache_bytes_per_store,
            api_keys_cache_bytes_per_store = self.bounds.api_keys_cache_bytes_per_store,
            erasure_receipts_cache_bytes_per_store =
                self.bounds.erasure_receipts_cache_bytes_per_store,
            open_namespace_stores_per_shard = self.bounds.open_namespace_stores_per_shard,
            "memory budget reserved"
        );
    }
}

/// Reserve the fixed store charges and each shard's runtime envelopes.
///
/// # Errors
/// Returns a typed refusal naming the store class if the cache share or the
/// process ceiling cannot fit the minimum layout.
pub fn reserve_boot_memory(
    available_bytes: Option<u64>,
    bounds: &brain_core::bounds::MachineBounds,
) -> Result<BootMemory, brain_core::CacheRefusal> {
    use brain_core::CacheConsumer as C;

    let shards = bounds.shards as u64;
    let capacity = bounds.open_namespace_stores_per_shard as u64;
    let registry = brain_core::bounds::space_registry_bounds(bounds, bounds.requests_per_shard);

    // The metadata share includes the process stores, fixed shard metadata,
    // resident records and runtime store envelopes.
    let metadata = brain_core::MemoryBudget::from_sensed(metadata_cache_share_for(available_bytes));
    let resident_records = metadata.instance_capacity(
        C::ResidentSpaces,
        bounds.space_records_cache_bytes_per_store,
        registry.max_resident() as u64,
    )?;
    let size = |consumer, per_store, slots| {
        metadata
            .instance_capacity(consumer, per_store, slots)
            .map(|bytes| (consumer, bytes))
    };
    let scans = (
        C::StatsRebuildScans,
        bounds.stats_rebuild_scan_cache_capacity(&metadata)?,
    );
    // A shard holds one publication cache per blocking lane it always keeps.
    // A publication that finds none free waits for one, so the envelope stays
    // this size however far the pool grows.
    let publication = size(
        C::SpacePublicationPageCaches,
        bounds.space_publication_cache_bytes_per_store,
        bounds.blocking_lanes_min as u64,
    )?;
    let namespace = size(
        C::NamespaceMetadataPageCaches,
        bounds.namespace_metadata_cache_bytes_per_store,
        capacity,
    )?;
    let aids = size(
        C::AidsPageCaches,
        bounds.aids_cache_bytes_per_store,
        capacity,
    )?;
    let credentials = size(
        C::LlmCredentialsPageCaches,
        bounds.credentials_cache_bytes_per_store,
        capacity,
    )?;
    let _metadata_grants = [
        metadata.reserve(C::ApiKeysPageCache, bounds.api_keys_cache_bytes_per_store)?,
        metadata.reserve(
            C::ErasureReceiptsPageCache,
            bounds.erasure_receipts_cache_bytes_per_store,
        )?,
        metadata.reserve_instances(
            C::MetadataPageCaches,
            bounds.shard_metadata_cache_bytes_per_store,
            shards,
        )?,
        metadata.reserve_instances(C::ResidentSpaces, resident_records.get(), shards)?,
        metadata.reserve_instances(publication.0, publication.1.get(), shards)?,
        metadata.reserve_instances(namespace.0, namespace.1.get(), shards)?,
        metadata.reserve_instances(aids.0, aids.1.get(), shards)?,
        metadata.reserve_instances(credentials.0, credentials.1.get(), shards)?,
        metadata.reserve_instances(scans.0, scans.1.get(), shards)?,
    ];
    let responses = brain_core::MemoryBudget::from_sensed(llm_cache_share_for(available_bytes));
    let _response_grant = responses.reserve_instances(
        C::LlmResponsePageCaches,
        bounds.llm_response_cache_bytes_per_store,
        shards,
    )?;

    let budget = brain_core::MemoryBudget::from_sensed(available_bytes);
    let writer_bytes = budget.instance_capacity(
        C::TextWriterHeaps,
        bounds.text_writer_heap_bytes,
        bounds.text_writers_per_shard as u64,
    )?;
    let derivation = budget.reserve_envelope(
        C::DerivationInFlight,
        budget.instance_capacity(C::DerivationInFlight, bounds.derivation_budget_bytes, 1)?,
    )?;
    let fixed_grants = vec![
        budget.reserve(C::ApiKeysPageCache, bounds.api_keys_cache_bytes_per_store)?,
        budget.reserve(
            C::ErasureReceiptsPageCache,
            bounds.erasure_receipts_cache_bytes_per_store,
        )?,
        budget.reserve_instances(
            C::MetadataPageCaches,
            bounds.shard_metadata_cache_bytes_per_store,
            shards,
        )?,
        budget.reserve_instances(
            C::LlmResponsePageCaches,
            bounds.llm_response_cache_bytes_per_store,
            shards,
        )?,
        budget.reserve_instances(C::TextWriterHeaps, writer_bytes.get(), shards)?,
        budget.reserve(C::EmbeddingCache, embed_cache_for(available_bytes))?,
        budget.reserve_instances(
            C::ResidentSpaces,
            resident_space_bytes_per_shard(bounds),
            shards,
        )?,
        budget.reserve_instances(
            C::SpaceGraphs,
            bounds.space_graph_cache_bytes_per_store,
            shards,
        )?,
    ];

    let reserve = |(consumer, bytes)| {
        budget
            .reserve_envelope(consumer, bytes)
            .map(|envelope| (consumer, envelope))
    };
    let publication_envelopes = (0..bounds.shards)
        .map(|_| reserve(publication))
        .collect::<Result<Vec<_>, _>>()?;
    let envelopes = publication_envelopes
        .into_iter()
        .map(|publication| {
            Ok([
                publication,
                reserve(namespace)?,
                reserve(aids)?,
                reserve(credentials)?,
                reserve(scans)?,
            ])
        })
        .collect::<Result<Vec<_>, brain_core::CacheRefusal>>()?;
    Ok(BootMemory {
        budget,
        derivation,
        _fixed_grants: fixed_grants,
        runtime: envelopes,
        bounds: *bounds,
    })
}

/// Bytes one shard's resident spaces hold at most: as many spaces as its
/// registry keeps, each charged its record page cache, segment offset
/// indexes, per-store state and warm vector indexes.
#[must_use]
pub fn resident_space_bytes_per_shard(bounds: &brain_core::bounds::MachineBounds) -> u64 {
    let registry = brain_core::bounds::space_registry_bounds(bounds, bounds.requests_per_shard);
    let per_space = registry
        .slot_charge_bytes()
        .saturating_add(registry.slot_store().warm_vector_bytes());
    per_space.saturating_mul(u64::try_from(registry.max_resident()).unwrap_or(u64::MAX))
}

/// What the sizing resolver reads about this machine.
///
/// One reading of each fact, taken before anything derived from it is
/// installed. The memory cascade is the sensor's own — a cgroup v2 limit, then
/// a cgroup v1 limit, then what the host reports available, whichever binds
/// first — so no caller senses memory a second time. The descriptor limit is
/// the [`fd_soft_limit`] reading taken at the same moment, and the flush
/// latency is the [`wal_flush_latency`] reading. The core count is
/// `available_parallelism`, which honours the process's CPU quota and
/// affinity; each shard's blocking pool is sized from it
/// ([`brain_core::bounds::BlockingLanes`]).
#[must_use]
pub fn probe(
    available_bytes: Option<u64>,
    fd_soft_limit: Option<usize>,
    wal_flush_latency: Option<std::time::Duration>,
    shards: usize,
) -> brain_core::bounds::Probe {
    brain_core::bounds::Probe {
        cores: std::thread::available_parallelism()
            .ok()
            .map(std::num::NonZeroUsize::get),
        available_memory_bytes: available_bytes,
        derivation_share_bytes: derivation_share_for(available_bytes),
        metadata_cache_share_bytes: metadata_cache_share_for(available_bytes),
        llm_cache_share_bytes: llm_cache_share_for(available_bytes),
        text_writer_heap_share_bytes: text_writer_heap_share_for(available_bytes),
        space_records_cache_share_bytes: space_records_cache_share_for(available_bytes),
        space_graph_cache_share_bytes: share_for(available_bytes, SPACE_GRAPH_MEMORY_PERCENT)
            .unwrap_or(0),
        embedding_cache_bytes: embed_cache_for(available_bytes),
        fd_soft_limit,
        wal_flush_latency,
        shards,
        text_writers_per_shard: brain_core::bounds::TEXT_WRITERS_PER_SHARD,
    }
}

/// The embedding cache this process may hold, given a ceiling.
///
/// Takes no shard count: one cache serves every shard, so the share is the
/// whole of [`EMBED_CACHE_MEMORY_PERCENT`] and not a slice of it.
#[must_use]
pub fn embed_cache_for(available_bytes: Option<u64>) -> u64 {
    available_bytes
        // Divide before multiplying, as the other shares do, so the rule does
        // not rely on every future percentage being small enough for the
        // product to fit.
        .map_or(0, |bytes| {
            (bytes / 100).saturating_mul(EMBED_CACHE_MEMORY_PERCENT)
        })
        .max(MIN_EMBED_CACHE_BYTES)
}

/// The environment variable that decides how wide one in-process model's
/// forward pass fans out.
///
/// Rayon and candle both read this name, and that shared reading is the whole
/// mechanism: candle's `get_num_threads` consults it and otherwise falls back
/// to the host's core count, and it exposes no setter, so an in-process call
/// cannot narrow candle's matmul split any other way. A rayon pool built
/// without an explicit width reads the same name. Setting it once therefore
/// aims both consumers at one number instead of leaving each to guess from the
/// machine.
const MODEL_THREADS_ENV: &str = "RAYON_NUM_THREADS";

/// Settle how wide one in-process model's forward pass may fan out, for this
/// process.
///
/// The models are the extractor pipeline's classifier and, where it is
/// enabled, the cross-encoder reranker. Both run on the shard's own blocking
/// thread while every other shard does the same.
///
/// Returns the width it settled on, so the caller can log what the process
/// will run with.
///
/// Must be called before any model loads and before any shard spawns. Two
/// things read the variable after this point and neither re-reads it: a rayon
/// pool fixes its width when it is built, and the per-shard intra-op pool is
/// built on first use inside a shard. Writing it later would leave pools
/// already built at the host's core count. It is also the only write to the
/// process environment, and it happens while the process is still
/// single-threaded, so no thread can be reading the variable as it changes.
pub fn install_model_thread_width(shards: usize) -> usize {
    let width = model_thread_width_for(
        std::thread::available_parallelism()
            .ok()
            .map(std::num::NonZeroUsize::get),
        shards,
    );
    std::env::set_var(MODEL_THREADS_ENV, width.to_string());
    width
}

/// How many threads one in-process model's forward pass may use, given the
/// cores this machine has and the shards that divide them.
///
/// A shard runs its model on its own blocking thread while every other shard
/// does the same, so the cores a single forward pass may claim are the
/// machine's cores divided by the shards competing for them — not the
/// machine's cores, which is what both rayon and candle assume when nobody
/// tells them otherwise.
///
/// Measured on 10 cores, one shard, as the rayon pool width and candle's
/// matmul split were varied independently: 10 and 10 gave a p50 of 46.0 ms,
/// 10 and 1 gave 26.4 ms, 1 and 10 gave 30.2 ms, and 1 and 1 gave 20.7 ms.
/// Narrowing either half alone leaves most of the difference unclaimed, which
/// is why one variable that both halves read is the mechanism rather than two
/// settings that can disagree.
///
/// The result tracks the deployment, and is not a figure that holds
/// everywhere: it is 1 at the default shard count of one per core less one,
/// and 5 for two shards on ten cores.
///
/// A machine whose core count cannot be read lands on 1. Of the two ways to be
/// wrong, a pass that is narrower than the machine could afford costs latency
/// that shows up in a measurement, while one that is wider than the shards
/// allow costs the oversubscription this rule exists to remove.
#[must_use]
pub fn model_thread_width_for(cores: Option<usize>, shards: usize) -> usize {
    // A shard count of zero is not something anyone can run, but it is a
    // number this function can be handed, and dividing by it would abort the
    // process at the moment it is trying to be careful about cores.
    cores
        .map_or(1, |cores| cores.div_euclid(shards.max(1)))
        .max(1)
}

/// Process resource limits read through `getrlimit(2)`.
#[cfg(unix)]
mod rlimit {
    /// The soft open-files limit of this process. An unlimited or oversized
    /// limit reads as the largest count a `usize` holds; a refused call reads
    /// as `None`.
    pub fn open_files_soft_limit() -> Option<usize> {
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `limit` is a live, writable `struct rlimit` for the whole
        // call, and `getrlimit` writes only that struct.
        let status = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) };
        if status != 0 {
            return None;
        }
        Some(usize::try_from(limit.rlim_cur).unwrap_or(usize::MAX))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn getrlimit_reads_the_limit_the_shell_reports() {
            let limit = open_files_soft_limit().expect("every unix reports RLIMIT_NOFILE");
            assert_eq!(crate::machine::fd_soft_limit(), Some(limit));
            assert!(limit > 0, "a process with no descriptors could not run");
            let shell = std::process::Command::new("sh")
                .args(["-c", "ulimit -n"])
                .output()
                .expect("sh runs");
            let reported = String::from_utf8(shell.stdout).expect("utf-8");
            let expected = match reported.trim() {
                "unlimited" => usize::MAX,
                count => count.parse::<usize>().expect("a count"),
            };
            assert_eq!(limit, expected);
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::path::{Path, PathBuf};

    /// Where the cgroup hierarchy is mounted. Inside a container with its own
    /// cgroup namespace this *is* the container's own cgroup, which is why
    /// `/sys/fs/cgroup/memory.max` is the limit a container reads directly.
    const CGROUP_ROOT: &str = "/sys/fs/cgroup";

    /// Holds `self/cgroup` (which cgroup this process is in) and `meminfo`
    /// (what the host has left). Both are read through this one path so tests
    /// can supply a directory that looks like either.
    const PROC_ROOT: &str = "/proc";

    /// cgroup v2: one file per cgroup, `max` or a byte count.
    const V2_LIMIT_FILE: &str = "memory.max";

    /// cgroup v1: the memory controller is a separate hierarchy.
    const V1_CONTROLLER_DIR: &str = "memory"; // protocol-token: cgroup v1 controller directory
    const V1_LIMIT_FILE: &str = "memory.limit_in_bytes";

    /// At or above this, a cgroup limit is a sentinel for "no limit".
    ///
    /// cgroup v1 spells unlimited as `i64::MAX` rounded down to a page
    /// boundary: `9223372036854771712` on a 4 KiB-page kernel, a different
    /// number on a 64 KiB-page one, and `u64::MAX` on some. Rather than
    /// enumerate kernels, anything at or above 4 EiB is read as a sentinel —
    /// no machine has four exabytes of RAM, so such a value cannot be a real
    /// limit, and treating it as one would hand out an absurd budget.
    const UNLIMITED_AT_OR_ABOVE_BYTES: u64 = 1 << 62;

    /// How a cgroup limit file reads.
    #[derive(Debug, PartialEq, Eq)]
    enum Limit {
        /// A real ceiling, in bytes.
        Bytes(u64),
        /// The cgroup imposes none. This is an answer, not a failure: `max`
        /// and the v1 sentinel both mean "ask someone else", and a reader that
        /// treated them as parse errors would be right by accident and wrong
        /// as soon as it logged why.
        Unlimited,
        /// The file was not there or did not parse. Also "ask someone else",
        /// but for a reason worth distinguishing when reasoning about a
        /// machine that answers unexpectedly.
        Unknown,
    }

    /// The ceiling this machine imposes, as the public sensor reports it.
    pub fn sense() -> Option<super::MemoryReading> {
        sense_at(Path::new(CGROUP_ROOT), Path::new(PROC_ROOT))
    }

    /// The soft locked-memory limit published for this process by Linux.
    pub fn locked_memory_limit_bytes() -> Option<u64> {
        locked_memory_limit_at(Path::new(PROC_ROOT).join("self/limits").as_path())
    }

    /// Read and parse a process limits file at an injectable path.
    fn locked_memory_limit_at(path: &Path) -> Option<u64> {
        fs::read_to_string(path)
            .ok()
            .and_then(|limits| parse_locked_memory_limit(&limits))
    }

    /// Parse the soft `Max locked memory` value from `/proc/self/limits`.
    fn parse_locked_memory_limit(limits: &str) -> Option<u64> {
        parse_soft_limit(limits, &["locked", "memory"])
    }

    /// The soft column of the `Max <name>` row, with `unlimited` as
    /// `u64::MAX`.
    fn parse_soft_limit(limits: &str, name: &[&str]) -> Option<u64> {
        limits.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            // protocol-token: Linux procfs or cgroup file token
            if fields.next()? != "Max" {
                return None;
            }
            for word in name {
                if fields.next()? != *word {
                    return None;
                }
            }
            match fields.next()? {
                "unlimited" => Some(u64::MAX), // protocol-token: Linux procfs or cgroup file token
                value => value.parse::<u64>().ok(),
            }
        })
    }

    /// The ceiling implied by a cgroup tree and a `/proc` tree.
    ///
    /// Both limits are advisory on their own and binding together: the cgroup
    /// says how much this process is allowed, the host says how much exists to
    /// be allowed. Whichever is smaller is what a large allocation will
    /// actually hit.
    fn sense_at(cgroup_root: &Path, proc_root: &Path) -> Option<super::MemoryReading> {
        use super::{MemoryReading, MemorySource};
        let self_cgroup = fs::read_to_string(proc_root.join("self/cgroup")).unwrap_or_default();
        let cgroup_limit = cgroup_v2_limit(cgroup_root, &self_cgroup)
            .or_else(|| cgroup_v1_limit(cgroup_root, &self_cgroup));

        let host_available = fs::read_to_string(proc_root.join("meminfo"))
            .ok()
            .and_then(|meminfo| parse_mem_available_bytes(&meminfo));

        let reading = |bytes, source| Some(MemoryReading { bytes, source });
        match (cgroup_limit, host_available) {
            (Some(limit), Some(available)) if limit <= available => {
                reading(limit, MemorySource::Cgroup)
            }
            (Some(_), Some(available)) | (None, Some(available)) => {
                reading(available, MemorySource::Physical)
            }
            (Some(limit), None) => reading(limit, MemorySource::Cgroup),
            (None, None) => None,
        }
    }

    /// The effective cgroup v2 limit for this process.
    ///
    /// A limit set on a parent binds every descendant, so the effective
    /// ceiling is the smallest limit anywhere on the chain from this
    /// process's own cgroup up to the mount root — not the leaf's own value.
    /// The leaf saying `max` is therefore not the end of the question, and
    /// neither is the leaf saying a number: both cases walk the whole chain.
    /// This also covers the container case from the other direction, where the
    /// mount root *is* the container's cgroup and the walk is one step long.
    fn cgroup_v2_limit(cgroup_root: &Path, self_cgroup: &str) -> Option<u64> {
        let relative = v2_relative_path(self_cgroup);
        min_limit_up_the_chain(cgroup_root, &relative, V2_LIMIT_FILE)
    }

    /// The effective cgroup v1 memory limit for this process.
    ///
    /// Same chain rule as v2. The memory controller is mounted under its own
    /// directory, and a process not in a v1 memory cgroup simply has no such
    /// files to read.
    fn cgroup_v1_limit(cgroup_root: &Path, self_cgroup: &str) -> Option<u64> {
        let controller_root = cgroup_root.join(V1_CONTROLLER_DIR);
        let relative = v1_relative_path(self_cgroup).unwrap_or_else(|| "/".to_string());
        min_limit_up_the_chain(&controller_root, &relative, V1_LIMIT_FILE)
    }

    /// The smallest real limit found between `root/relative` and `root`.
    ///
    /// Missing files and unlimited values are skipped rather than ending the
    /// walk: an intermediate cgroup with no limit of its own sits between two
    /// that have one, and the outer one still binds. `None` means nothing on
    /// the chain imposed a ceiling.
    fn min_limit_up_the_chain(root: &Path, relative: &str, file: &str) -> Option<u64> {
        let mut current = join_under(root, relative);
        let mut smallest: Option<u64> = None;

        loop {
            if let Limit::Bytes(bytes) = read_limit(&current.join(file)) {
                smallest = Some(smallest.map_or(bytes, |seen: u64| seen.min(bytes)));
            }
            if current == root {
                break;
            }
            match current.parent() {
                // Stop at the mount root. Anything above it belongs to a
                // hierarchy this process is not part of.
                Some(parent) if parent.starts_with(root) => current = parent.to_path_buf(),
                _ => break,
            }
        }

        smallest
    }

    /// `root` joined with a cgroup path, which is always absolute in `/proc`.
    ///
    /// `Path::join` with an absolute argument discards the left side, which
    /// would silently read the host's `/` instead of the mount root, so the
    /// leading separator is stripped first. `..` components are dropped for
    /// the same reason: a cgroup path never contains one, and honouring it
    /// would walk out of the hierarchy.
    fn join_under(root: &Path, relative: &str) -> PathBuf {
        let mut path = root.to_path_buf();
        for part in relative.split('/') {
            if !part.is_empty() && part != "." && part != ".." {
                path.push(part);
            }
        }
        path
    }

    /// This process's cgroup path from a `/proc/self/cgroup` body.
    ///
    /// The v2 entry is the one with an empty hierarchy id and no controller:
    /// `0::/some/path`. A container with its own cgroup namespace reports
    /// `0::/`, which is correct — relative to its mount root, it is at the
    /// root.
    fn v2_relative_path(self_cgroup: &str) -> String {
        self_cgroup
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .unwrap_or("/")
            .trim()
            .to_string()
    }

    /// This process's memory-controller path from a `/proc/self/cgroup` body.
    ///
    /// v1 entries are `<id>:<controllers>:<path>` and the memory controller
    /// may be co-mounted with others, so the controller field is a
    /// comma-separated list that has to be searched rather than compared.
    fn v1_relative_path(self_cgroup: &str) -> Option<String> {
        self_cgroup.lines().find_map(|line| {
            let mut fields = line.splitn(3, ':');
            let _id = fields.next()?;
            let controllers = fields.next()?;
            let path = fields.next()?;
            controllers
                .split(',')
                .any(|c| c == V1_CONTROLLER_DIR)
                .then(|| path.trim().to_string())
        })
    }

    /// Read one cgroup limit file.
    fn read_limit(path: &Path) -> Limit {
        match fs::read_to_string(path) {
            Ok(raw) => parse_limit(&raw),
            Err(_) => Limit::Unknown,
        }
    }

    /// Interpret the contents of a cgroup limit file.
    fn parse_limit(raw: &str) -> Limit {
        let text = raw.trim();
        // protocol-token: Linux procfs or cgroup file token
        if text == "max" {
            return Limit::Unlimited;
        }
        match text.parse::<u64>() {
            Ok(bytes) if bytes >= UNLIMITED_AT_OR_ABOVE_BYTES => Limit::Unlimited,
            // Zero is a real setting (nothing may be charged to this cgroup)
            // but as a ceiling it is unusable, and a cgroup that truly had it
            // would have killed this process before it could read the file.
            // Treating it as no answer lets the host reading stand.
            Ok(0) => Limit::Unknown,
            Ok(bytes) => Limit::Bytes(bytes),
            Err(_) => Limit::Unknown,
        }
    }

    /// `MemAvailable` from a `/proc/meminfo` body, in bytes.
    ///
    /// `MemAvailable`, not `MemTotal`: total counts memory already spoken for
    /// by other processes, and sizing to it is how a server ends up asking for
    /// memory that exists only on paper. The kernel reports it in kB — the
    /// file's own spelling for KiB — so the value is scaled by 1024.
    ///
    /// Kernels before 3.14 do not publish the field. `None` there, so the
    /// caller falls back rather than silently sizing to something else.
    fn parse_mem_available_bytes(meminfo: &str) -> Option<u64> {
        meminfo
            .lines()
            .find_map(|line| line.strip_prefix("MemAvailable:"))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
            .map(|kib| kib.saturating_mul(1024))
    }

    #[cfg(test)]
    mod tests {
        use std::fs;

        use tempfile::TempDir;

        use super::*;
        use crate::machine::{MemoryReading, MemorySource};

        /// Build a cgroup-shaped directory tree: each entry is a path
        /// relative to the root and the contents of a file at that path.
        fn tree(files: &[(&str, &str)]) -> TempDir {
            let dir = TempDir::new().expect("tempdir");
            for (relative, contents) in files {
                let path = dir.path().join(relative);
                fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
                fs::write(&path, contents).expect("write");
            }
            dir
        }

        #[test]
        fn locked_memory_limit_parses_bytes() {
            assert_eq!(
                parse_locked_memory_limit("Max locked memory 524288 524288 bytes\n"),
                Some(524288)
            );
        }

        #[test]
        fn locked_memory_limit_parses_unlimited() {
            assert_eq!(
                parse_locked_memory_limit("Max locked memory unlimited unlimited bytes\n"),
                Some(u64::MAX)
            );
        }

        #[test]
        fn locked_memory_limit_missing_row_is_unknown() {
            assert_eq!(
                parse_locked_memory_limit("Max open files 1024 1024 files\n"),
                None
            );
        }

        #[test]
        fn locked_memory_limit_malformed_row_is_unknown() {
            assert_eq!(
                parse_locked_memory_limit("Max locked memory not-a-number 524288 bytes\n"),
                None
            );
        }

        #[test]
        fn locked_memory_limit_ignores_rows_before_target() {
            let limits = concat!(
                "Limit  Soft Limit  Hard Limit  Units\n",
                "Max open files 1024 1024 files\n",
                "Max processes 256 256 processes\n",
                "Max locked memory 524288 1048576 bytes\n",
            );

            assert_eq!(parse_locked_memory_limit(limits), Some(524288));
        }

        #[test]
        fn the_literal_max_is_unlimited_not_a_parse_failure() {
            assert_eq!(parse_limit("max\n"), Limit::Unlimited);
            assert_eq!(parse_limit("  max  "), Limit::Unlimited);
        }

        #[test]
        fn the_v1_unlimited_sentinel_is_not_a_real_limit() {
            // i64::MAX rounded down to a 4 KiB page, the usual spelling.
            assert_eq!(parse_limit("9223372036854771712"), Limit::Unlimited);
            // The same idea on a 64 KiB-page kernel.
            assert_eq!(parse_limit("9223372036854710272"), Limit::Unlimited);
            assert_eq!(parse_limit(&u64::MAX.to_string()), Limit::Unlimited);
            assert_eq!(parse_limit(&i64::MAX.to_string()), Limit::Unlimited);
        }

        #[test]
        fn a_plausible_limit_is_taken_at_face_value() {
            assert_eq!(parse_limit("536870912"), Limit::Bytes(536_870_912));
            // One byte under the sentinel floor is still nonsense as a real
            // machine, but the rule is a threshold and the threshold is where
            // it is on purpose.
            let below = UNLIMITED_AT_OR_ABOVE_BYTES - 1;
            assert_eq!(parse_limit(&below.to_string()), Limit::Bytes(below));
        }

        #[test]
        fn unreadable_contents_are_unknown_not_zero() {
            assert_eq!(parse_limit(""), Limit::Unknown);
            assert_eq!(parse_limit("garbage"), Limit::Unknown);
            assert_eq!(parse_limit("-1"), Limit::Unknown);
            assert_eq!(parse_limit("0"), Limit::Unknown);
        }

        #[test]
        fn a_container_reads_the_limit_at_its_own_mount_root() {
            // What a cgroup-namespaced container sees: it is at `/`, and the
            // limit file sits directly under the mount.
            let cgroup = tree(&[("memory.max", "536870912\n")]);
            assert_eq!(
                cgroup_v2_limit(cgroup.path(), "0::/\n"),
                Some(536_870_912),
                "512 MiB container limit"
            );
        }

        #[test]
        fn a_leaf_saying_max_yields_to_a_parent_that_does_not() {
            let cgroup = tree(&[
                ("memory.max", "max\n"),
                ("system.slice/memory.max", "2147483648\n"),
                ("system.slice/brain.service/memory.max", "max\n"),
            ]);
            assert_eq!(
                cgroup_v2_limit(cgroup.path(), "0::/system.slice/brain.service\n"),
                Some(2_147_483_648),
                "the parent's limit binds the leaf that set none"
            );
        }

        #[test]
        fn the_smallest_limit_on_the_chain_wins_even_when_the_leaf_has_one() {
            let cgroup = tree(&[
                ("memory.max", "max\n"),
                ("pod/memory.max", "268435456\n"),
                ("pod/brain/memory.max", "4294967296\n"),
            ]);
            assert_eq!(
                cgroup_v2_limit(cgroup.path(), "0::/pod/brain\n"),
                Some(268_435_456),
                "a leaf cannot grant itself more than its parent allows"
            );
        }

        #[test]
        fn an_all_unlimited_chain_imposes_nothing() {
            let cgroup = tree(&[("memory.max", "max\n"), ("pod/memory.max", "max\n")]);
            assert_eq!(cgroup_v2_limit(cgroup.path(), "0::/pod\n"), None);
        }

        #[test]
        fn a_missing_hierarchy_imposes_nothing() {
            let empty = TempDir::new().expect("tempdir");
            assert_eq!(cgroup_v2_limit(empty.path(), "0::/\n"), None);
            assert_eq!(cgroup_v1_limit(empty.path(), ""), None);
        }

        #[test]
        fn cgroup_v1_reads_the_memory_controller_hierarchy() {
            let cgroup = tree(&[("memory/docker/abc/memory.limit_in_bytes", "1073741824\n")]);
            let self_cgroup = "9:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n";
            assert_eq!(
                cgroup_v1_limit(cgroup.path(), self_cgroup),
                Some(1_073_741_824)
            );
        }

        #[test]
        fn cgroup_v1_sentinel_falls_through_to_nothing() {
            let cgroup = tree(&[
                ("memory/memory.limit_in_bytes", "9223372036854771712\n"),
                (
                    "memory/docker/abc/memory.limit_in_bytes",
                    "9223372036854771712\n",
                ),
            ]);
            assert_eq!(
                cgroup_v1_limit(cgroup.path(), "4:memory:/docker/abc\n"),
                None
            );
        }

        #[test]
        fn the_memory_controller_is_found_when_co_mounted() {
            let self_cgroup = "3:cpuset,memory,blkio:/limited\n";
            assert_eq!(v1_relative_path(self_cgroup).as_deref(), Some("/limited"));
        }

        #[test]
        fn a_process_outside_the_memory_controller_has_no_v1_path() {
            assert_eq!(v1_relative_path("5:cpu:/some/path\n"), None);
            assert_eq!(v1_relative_path("0::/\n"), None);
        }

        #[test]
        fn the_v2_path_defaults_to_the_root_when_absent() {
            assert_eq!(v2_relative_path(""), "/");
            assert_eq!(v2_relative_path("4:memory:/docker/abc\n"), "/");
            assert_eq!(v2_relative_path("0::/pod/brain\n"), "/pod/brain");
        }

        #[test]
        fn an_absolute_cgroup_path_stays_under_the_mount_root() {
            let root = Path::new("/sys/fs/cgroup");
            assert_eq!(
                join_under(root, "/system.slice/brain.service"),
                Path::new("/sys/fs/cgroup/system.slice/brain.service")
            );
            assert_eq!(join_under(root, "/"), root);
            assert_eq!(
                join_under(root, "/../../etc"),
                Path::new("/sys/fs/cgroup/etc"),
                "a traversal component cannot escape the hierarchy"
            );
        }

        #[test]
        fn mem_available_is_read_in_kib_and_mem_total_is_ignored() {
            let meminfo = "MemTotal:       16384000 kB\nMemAvailable:    1048576 kB\n";
            assert_eq!(
                parse_mem_available_bytes(meminfo),
                Some(1_073_741_824),
                "1 GiB available, not the 16 GB total"
            );
        }

        #[test]
        fn a_meminfo_without_mem_available_says_nothing() {
            assert_eq!(parse_mem_available_bytes("MemTotal: 16384000 kB\n"), None);
            assert_eq!(parse_mem_available_bytes(""), None);
        }

        #[test]
        fn a_cgroup_limit_above_what_the_host_has_is_capped_by_the_host() {
            let cgroup = tree(&[("memory.max", "8589934592\n")]);
            let proc_root = tree(&[
                ("self/cgroup", "0::/\n"),
                (
                    "meminfo",
                    "MemTotal: 16384000 kB\nMemAvailable: 1048576 kB\n",
                ),
            ]);
            assert_eq!(
                sense_at(cgroup.path(), proc_root.path()),
                Some(MemoryReading {
                    bytes: 1_073_741_824,
                    source: MemorySource::Physical,
                }),
                "an 8 GiB allowance on a host with 1 GiB free is still 1 GiB"
            );
        }

        #[test]
        fn a_cgroup_limit_below_what_the_host_has_binds() {
            let cgroup = tree(&[("memory.max", "268435456\n")]);
            let proc_root = tree(&[
                ("self/cgroup", "0::/\n"),
                ("meminfo", "MemAvailable: 8388608 kB\n"),
            ]);
            let reading = sense_at(cgroup.path(), proc_root.path());
            assert_eq!(
                reading,
                Some(MemoryReading {
                    bytes: 268_435_456,
                    source: MemorySource::Cgroup,
                }),
                "the container's 256 MiB, not the host's 8 GiB"
            );
            let preparation = |bytes| {
                brain_core::bounds::resolve(
                    &crate::machine::probe(Some(bytes), None, None, 1),
                    &brain_core::bounds::Overrides::default(),
                )
                .derivation_preparation_bytes
            };
            assert!(
                preparation(reading.unwrap().bytes) < preparation(8_589_934_592),
                "in-flight derivation bytes follow the binding cgroup limit"
            );
        }

        #[test]
        fn an_unlimited_cgroup_falls_through_to_the_host() {
            let cgroup = tree(&[("memory.max", "max\n")]);
            let proc_root = tree(&[
                ("self/cgroup", "0::/\n"),
                ("meminfo", "MemAvailable: 2097152 kB\n"),
            ]);
            assert_eq!(
                sense_at(cgroup.path(), proc_root.path()),
                Some(MemoryReading {
                    bytes: 2_147_483_648,
                    source: MemorySource::Physical,
                })
            );
        }

        #[test]
        fn a_machine_that_answers_nothing_is_reported_as_unknown() {
            let nothing = TempDir::new().expect("tempdir");
            let also_nothing = TempDir::new().expect("tempdir");
            assert_eq!(sense_at(nothing.path(), also_nothing.path()), None);
        }

        #[test]
        fn this_machine_answers() {
            // The build and test host is Linux, so sensing must succeed on it.
            // A `None` here means the resolution order missed a real machine,
            // which is the failure this module exists to prevent.
            let sensed = sense().expect("a Linux host reports its memory").bytes;
            assert!(
                sensed >= 1024 * 1024,
                "a machine running this test has at least a MiB: {sensed}"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    fn resolved(available: Option<u64>, shards: usize) -> brain_core::bounds::MachineBounds {
        brain_core::bounds::resolve(
            &probe(available, None, None, shards),
            &brain_core::bounds::Overrides::default(),
        )
    }

    #[test]
    fn the_wal_flush_probe_measures_the_data_directory_and_leaves_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let latency = wal_flush_latency(dir.path()).expect("a writable directory is measured");
        assert!(latency > std::time::Duration::ZERO);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        assert_eq!(wal_flush_latency(&dir.path().join("absent")), None);
    }

    #[test]
    fn the_derivation_share_is_a_tenth_of_what_was_sensed() {
        assert_eq!(
            derivation_share_for(Some(8 * GIB)),
            Some(8 * GIB / 100 * DERIVATION_MEMORY_PERCENT),
        );
    }

    #[test]
    fn an_unknown_machine_gets_the_floor_rather_than_the_benefit_of_the_doubt() {
        assert_eq!(
            resolved(None, 1).derivation_budget_bytes,
            brain_core::bounds::MIN_DERIVATION_BUDGET_BYTES
        );
    }

    #[test]
    fn a_tiny_ceiling_still_yields_a_usable_budget() {
        // A tenth of 16 MiB is 1.6 MiB, below what one derivation needs; a
        // tenth of 50 bytes is zero, which would stall derivation forever.
        assert_eq!(
            resolved(Some(16 * MIB), 1).derivation_budget_bytes,
            brain_core::bounds::MIN_DERIVATION_BUDGET_BYTES
        );
        assert_eq!(
            resolved(Some(50), 1).derivation_budget_bytes,
            brain_core::bounds::MIN_DERIVATION_BUDGET_BYTES
        );
        assert_eq!(
            resolved(Some(0), 1).derivation_budget_bytes,
            brain_core::bounds::MIN_DERIVATION_BUDGET_BYTES
        );
    }

    #[test]
    fn an_implausible_ceiling_does_not_overflow_the_budget() {
        assert_eq!(
            derivation_share_for(Some(u64::MAX)),
            Some((u64::MAX / 100) * DERIVATION_MEMORY_PERCENT)
        );
    }

    /// A share this sensor computes and does not put on the probe is a share
    /// the resolved table cannot see and nothing reports.
    #[test]
    fn every_share_this_sensor_computes_reaches_the_probe() {
        let flush = std::time::Duration::from_micros(330);
        let p = probe(Some(8 * GIB), Some(4096), Some(flush), 9);
        assert_eq!(p.wal_flush_latency, Some(flush));
        assert_eq!(
            p.derivation_share_bytes,
            derivation_share_for(Some(8 * GIB))
        );
        assert_eq!(
            p.metadata_cache_share_bytes,
            metadata_cache_share_for(Some(8 * GIB))
        );
        assert_eq!(p.llm_cache_share_bytes, llm_cache_share_for(Some(8 * GIB)));
        assert_eq!(
            p.text_writer_heap_share_bytes,
            text_writer_heap_share_for(Some(8 * GIB))
        );
        assert_eq!(
            p.text_writers_per_shard,
            brain_core::bounds::TEXT_WRITERS_PER_SHARD
        );
        assert_eq!(p.fd_soft_limit, Some(4096));
    }

    /// The descriptor limit sensed at boot is the one the segment-handle share
    /// is a fraction of, and a machine that reports none is sized against the
    /// default limit.
    #[test]
    fn the_sensed_descriptor_limit_sizes_the_segment_handle_share() {
        let resolve = |fds| {
            brain_core::bounds::resolve(
                &probe(Some(8 * GIB), fds, None, 2),
                &brain_core::bounds::Overrides::default(),
            )
        };
        let raised = resolve(Some(65_536));
        assert_eq!(raised.fd_soft_limit, Some(65_536));
        assert_eq!(
            raised.segment_handle_fd_share,
            (65_536 - raised.fd_reserve) / brain_core::bounds::SEGMENT_HANDLE_FD_DIVISOR
        );
        let unsensed = resolve(None);
        assert_eq!(unsensed.fd_soft_limit, None);
        assert_eq!(
            unsensed.segment_handle_fd_share,
            resolve(Some(brain_core::bounds::DEFAULT_FD_SOFT_LIMIT)).segment_handle_fd_share
        );
        assert!(raised.segment_handle_fd_share > unsensed.segment_handle_fd_share);
    }

    #[test]
    fn a_shard_gets_its_slice_of_the_metadata_share() {
        use brain_core::CacheConsumer as C;
        let available = Some(8 * GIB);
        let bounds = resolved(available, 9);
        let boot = reserve_boot_memory(available, &bounds).expect("layout fits");
        assert_eq!(
            boot.granted(C::MetadataPageCaches),
            bounds.metadata_page_cache_bytes * 9
        );
    }

    #[test]
    fn stats_scan_resources_shard_holds_the_remaining_metadata_share() {
        use brain_core::CacheConsumer as C;
        let available = Some(8 * GIB);
        let bounds = resolved(available, 1);
        let registry =
            brain_core::bounds::space_registry_bounds(&bounds, bounds.requests_per_shard);
        let boot = reserve_boot_memory(available, &bounds).expect("layout fits");
        let other_metadata = [
            C::ApiKeysPageCache,
            C::ErasureReceiptsPageCache,
            C::SpacePublicationPageCaches,
            C::StatsRebuildScans,
            C::NamespaceMetadataPageCaches,
            C::AidsPageCaches,
            C::LlmCredentialsPageCaches,
        ]
        .into_iter()
        .map(|class| boot.granted(class))
        .sum::<u64>();
        assert_eq!(
            bounds.metadata_page_cache_bytes
                + other_metadata
                + bounds.space_records_cache_bytes_per_store * registry.max_resident() as u64,
            metadata_cache_share_for(available).expect("sensed")
        );
    }

    /// The share rule and the budget rule are the same percentage. A caller
    /// sizing something else against the share must get the share, not the
    /// floor, or every bound it derives saturates on any machine — which is
    /// how a `budget / 65536` clamp came to return its ceiling on every box.
    #[test]
    fn the_share_is_the_budget_without_its_floor() {
        let huge = Some(100 * 1024 * 1024 * 1024u64);
        assert_eq!(
            derivation_share_for(huge),
            Some(resolved(huge, 1).derivation_budget_bytes),
            "above the floor the two rules agree"
        );

        let tiny = Some(16 * 1024 * 1024u64);
        assert_eq!(derivation_share_for(tiny), Some(1_677_720));
        assert_eq!(
            resolved(tiny, 1).derivation_budget_bytes,
            brain_core::bounds::MIN_DERIVATION_BUDGET_BYTES,
            "the floor is what admission hands out"
        );
        assert!(
            derivation_share_for(tiny).expect("a sensed machine")
                < resolved(tiny, 1).derivation_budget_bytes,
            "below the floor the share is the only number that still responds \
             to the machine"
        );
    }

    /// An unsensed machine reports the absence of a number, not a zero and not
    /// a guess. A bound derived from it then lands on its own floor.
    #[test]
    fn an_unsensed_machine_has_no_share() {
        assert_eq!(derivation_share_for(None), None);
        assert_eq!(metadata_cache_share_for(None), None);
        assert_eq!(llm_cache_share_for(None), None);
        assert_eq!(text_writer_heap_share_for(None), None);
        assert_eq!(
            resolved(None, 1).derivation_budget_bytes,
            brain_core::bounds::MIN_DERIVATION_BUDGET_BYTES
        );
    }

    /// The probe reports the shard count it was given and the cores
    /// `available_parallelism` reports, which is what every shard's blocking
    /// pool is sized from: its share of the cores kept, twice the cores at
    /// most.
    #[test]
    fn the_probe_sizes_the_blocking_pools_from_the_cores_it_reports() {
        let cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .ok();
        let p = probe(available_memory_bytes(), fd_soft_limit(), None, 7);
        assert_eq!(p.shards, 7);
        assert_eq!(p.cores, cores);
        let bounds = brain_core::bounds::resolve(&p, &brain_core::bounds::Overrides::default());
        let cores = cores.unwrap_or(1);
        assert_eq!(bounds.blocking_lanes_min, cores.div_ceil(7));
        assert_eq!(bounds.blocking_lanes_ceiling, 2 * cores);
        assert_eq!(
            bounds.blocking_lanes(),
            brain_core::bounds::BlockingLanes::for_machine(p.cores, 7)
        );
        assert_eq!(p.available_memory_bytes, p.available_memory_bytes);
        assert_eq!(
            p.derivation_share_bytes,
            derivation_share_for(p.available_memory_bytes),
            "the probe applies this module's share rule and no other"
        );
    }

    /// Whatever this host senses, the table the probe resolves is one the
    /// process can run: every cross-bound invariant holds and the engine does
    /// not refuse to start on its own derivation.
    #[test]
    fn the_resolved_table_for_this_host_is_consistent() {
        let dir = tempfile::tempdir().unwrap();
        let flush = wal_flush_latency(dir.path());
        for shards in [1usize, 2, 9, 64] {
            let bounds = brain_core::bounds::resolve(
                &probe(available_memory_bytes(), fd_soft_limit(), flush, shards),
                &brain_core::bounds::Overrides::default(),
            );
            brain_core::bounds::check(&bounds)
                .expect("this host resolves a consistent sizing table");
            assert_eq!(bounds.shards, shards);
            assert!(bounds.requests_per_shard >= 2);
            assert!(bounds.classifier_batch >= 1);
            assert!(bounds.inflight_memories >= bounds.llm_fanout);
        }
    }

    #[test]
    fn a_high_shard_count_divides_a_modest_budget_down_to_the_floor() {
        let two_gib = 2 * GIB;
        assert_eq!(
            resolved(Some(two_gib), 64).metadata_page_cache_bytes,
            brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES
        );
        assert_eq!(
            resolved(Some(two_gib), 128).metadata_page_cache_bytes,
            brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES
        );
    }

    #[test]
    fn a_small_container_lands_on_the_floor_rather_than_on_nothing() {
        assert_eq!(
            resolved(Some(256 * MIB), 9).metadata_page_cache_bytes,
            brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES
        );
        assert_eq!(
            resolved(Some(128 * MIB), 9).metadata_page_cache_bytes,
            brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES
        );
        assert_eq!(
            resolved(Some(0), 1).metadata_page_cache_bytes,
            brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES
        );
    }

    #[test]
    fn an_unknown_machine_gets_the_floor_not_redbs_gibibyte() {
        // redb's own unconfigured default is 1 GiB. A process that could not
        // read its own limits is the last one that should claim it.
        assert_eq!(
            resolved(None, 1).metadata_page_cache_bytes,
            brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES
        );
        assert_eq!(
            resolved(None, 64).metadata_page_cache_bytes,
            brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES
        );
        const { assert!(brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES < 1024 * 1024 * 1024) };
        assert_eq!(
            resolved(None, 9).llm_page_cache_bytes,
            brain_core::bounds::MIN_LLM_PAGE_CACHE_BYTES
        );
    }

    #[test]
    fn a_shard_count_of_zero_does_not_divide_by_zero() {
        let eight_gib = 8 * 1024 * 1024 * 1024;
        assert_eq!(
            resolved(Some(eight_gib), 0).metadata_page_cache_bytes,
            resolved(Some(eight_gib), 1).metadata_page_cache_bytes,
            "an impossible shard count is read as the one shard that must exist"
        );
        assert_eq!(
            resolved(Some(eight_gib), 0).llm_page_cache_bytes,
            resolved(Some(eight_gib), 1).llm_page_cache_bytes
        );
    }

    #[test]
    fn an_implausible_ceiling_does_not_overflow_the_cache_size() {
        assert_eq!(
            metadata_cache_share_for(Some(u64::MAX)),
            Some((u64::MAX / 100) * REDB_CACHE_MEMORY_PERCENT / 4 * 3)
        );
        assert_eq!(
            llm_cache_share_for(Some(u64::MAX)),
            Some((u64::MAX / 100) * REDB_CACHE_MEMORY_PERCENT / 4),
        );
    }

    #[test]
    fn the_llm_response_cache_takes_the_smaller_share() {
        let eight_gib = 8 * 1024 * 1024 * 1024;
        assert!(llm_cache_share_for(Some(eight_gib)) < metadata_cache_share_for(Some(eight_gib)));
        assert_eq!(
            resolved(Some(eight_gib), 1).llm_page_cache_bytes,
            eight_gib / 100 * REDB_CACHE_MEMORY_PERCENT / 4
        );
    }

    /// The cue cache is sized by what the boot reserved for it, so the cache
    /// and the ledger cannot disagree about its bytes.
    #[test]
    fn boot_memory_reports_the_embedding_cache_grant() {
        use brain_core::CacheConsumer as C;
        let gib = 1024 * 1024 * 1024;
        let boot =
            reserve_boot_memory(Some(gib), &resolved(Some(gib), 2)).expect("a gibibyte fits");
        assert_eq!(boot.granted(C::EmbeddingCache), embed_cache_for(Some(gib)));
        assert_eq!(
            boot.granted(C::EmbeddingCache),
            boot.budget.reserved_by(C::EmbeddingCache)
        );
    }

    #[test]
    fn stats_scan_resources_each_shard_has_a_charged_envelope() {
        use brain_core::CacheConsumer::StatsRebuildScans;

        for shards in [1, 16] {
            let available = Some(8 * GIB);
            let bounds = resolved(available, shards);
            let boot = reserve_boot_memory(available, &bounds).expect("layout fits");
            let per_shard = bounds.stats_rebuild_scan_cache_bytes_per_store
                * bounds.stats_rebuild_scans_per_shard as u64;
            assert_eq!(boot.granted(StatsRebuildScans), per_shard * shards as u64);
            for shard in 0..shards {
                let envelope = boot
                    .runtime_envelope(shard, StatsRebuildScans)
                    .expect("shard has a scan envelope");
                assert_eq!(envelope.ceiling().bytes(), Some(per_shard));
                assert_eq!(envelope.reserved_bytes(), 0);
            }
        }
    }

    #[test]
    fn the_boot_space_graph_grant_matches_the_shards_shares() {
        use brain_core::CacheConsumer::SpaceGraphs;

        for gib in [32, 48, 64] {
            let available = Some(gib * GIB);
            let share = share_for(available, SPACE_GRAPH_MEMORY_PERCENT).expect("sensed");
            for shards in [1, 8, 16] {
                let bounds = resolved(available, shards);
                let boot = reserve_boot_memory(available, &bounds).expect("layout fits");
                let grant = boot.granted(SpaceGraphs);
                assert_eq!(
                    grant,
                    bounds.space_graph_cache_bytes_per_store * shards as u64,
                    "{gib} GiB with {shards} shards"
                );
                assert!(grant <= share);
            }
        }
    }

    #[test]
    fn redb_caches_sum_within_budget() {
        use brain_core::CacheConsumer as C;

        use brain_core::bounds::MAX_OPEN_NAMESPACE_STORES_PER_SHARD;
        use brain_metadata::{
            erasure_receipt::ReceiptLog, llm_credential::LlmCredentialDb, AidsCache, ApiKeyDb,
        };

        for (mib, shards) in [(512, 1), (8192, 1), (8192, 4), (8192, 16), (3072, 16)] {
            let available = Some(mib * MIB);
            // Two cores: the publication caches a shard keeps scale with its
            // blocking lanes, and the headroom asserted below is a small box's.
            let bounds = brain_core::bounds::resolve(
                &brain_core::bounds::Probe {
                    cores: Some(2),
                    ..probe(available, None, None, shards)
                },
                &brain_core::bounds::Overrides::default(),
            );
            let boot = reserve_boot_memory(available, &bounds).expect("layout fits");
            let registry =
                brain_core::bounds::space_registry_bounds(&bounds, bounds.requests_per_shard);
            let fields = [
                bounds.namespace_metadata_cache_bytes_per_store,
                bounds.shard_metadata_cache_bytes_per_store,
                bounds.space_records_cache_bytes_per_store,
                bounds.space_graph_cache_bytes_per_store,
                bounds.space_publication_cache_bytes_per_store,
                bounds.aids_cache_bytes_per_store,
                bounds.credentials_cache_bytes_per_store,
                bounds.llm_response_cache_bytes_per_store,
                bounds.api_keys_cache_bytes_per_store,
                bounds.erasure_receipts_cache_bytes_per_store,
                bounds.open_namespace_stores_per_shard as u64,
                bounds.stats_rebuild_scans_per_shard as u64,
                bounds.stats_rebuild_scan_cache_bytes_per_store,
            ];
            assert!(fields.into_iter().all(|value| value > 0));
            assert_eq!(
                bounds.space_records_cache_bytes_per_store,
                registry.slot_cache_bytes()
            );

            assert_eq!(
                bounds.shard_metadata_cache_bytes_per_store,
                bounds.metadata_page_cache_bytes
            );
            assert_eq!(
                bounds.aids_cache_bytes_per_store,
                AidsCache::CACHE_BYTES as u64
            );
            assert_eq!(
                bounds.credentials_cache_bytes_per_store,
                LlmCredentialDb::CACHE_BYTES as u64
            );
            assert_eq!(
                bounds.api_keys_cache_bytes_per_store,
                ApiKeyDb::CACHE_BYTES as u64
            );
            assert_eq!(
                bounds.erasure_receipts_cache_bytes_per_store,
                ReceiptLog::CACHE_BYTES as u64
            );

            if bounds.open_namespace_stores_per_shard < MAX_OPEN_NAMESPACE_STORES_PER_SHARD {
                let mut more = bounds;
                more.open_namespace_stores_per_shard += 1;
                let refusal = reserve_boot_memory(available, &more)
                    .expect_err("one more namespace exceeds the budget");
                assert!(
                    matches!(
                        refusal.consumer(),
                        C::NamespaceMetadataPageCaches
                            | C::AidsPageCaches
                            | C::LlmCredentialsPageCaches
                            | C::StatsRebuildScans
                    ),
                    "{refusal}"
                );
                if mib == 512 {
                    more.shard_metadata_cache_bytes_per_store =
                        brain_core::bounds::MIN_METADATA_PAGE_CACHE_BYTES;
                    more.metadata_page_cache_bytes = more.shard_metadata_cache_bytes_per_store;
                    reserve_boot_memory(available, &more).expect_err(
                        "the next namespace exceeds the share even at the metadata floor",
                    );
                    more.space_publication_cache_bytes_per_store = 1;
                    more.stats_rebuild_scan_cache_bytes_per_store = 1;
                    // Resident space records are paid from the same metadata
                    // share before namespace stores, so with both temporary
                    // charges reduced they still hold the extra namespace's
                    // headroom.
                    let refusal = reserve_boot_memory(available, &more)
                        .expect_err("resident records hold the extra namespace's headroom");
                    assert!(
                        matches!(
                            refusal.consumer(),
                            C::NamespaceMetadataPageCaches
                                | C::AidsPageCaches
                                | C::LlmCredentialsPageCaches
                        ),
                        "{refusal}"
                    );
                    more.space_records_cache_share_bytes = 0;
                    reserve_boot_memory(available, &more).expect(
                        "the extra namespace fits with the temporary charges reduced and resident records at their floor",
                    );
                }
            }

            let capacity = bounds.open_namespace_stores_per_shard as u64;
            let count = shards as u64;
            let records =
                bounds.space_records_cache_bytes_per_store * registry.max_resident() as u64;
            let publication_bytes =
                bounds.space_publication_cache_bytes_per_store * bounds.blocking_lanes_min as u64;
            let scan_bytes = bounds.stats_rebuild_scan_cache_bytes_per_store
                * bounds.stats_rebuild_scans_per_shard as u64;
            let metadata = bounds.api_keys_cache_bytes_per_store
                + bounds.erasure_receipts_cache_bytes_per_store
                + count
                    * (records
                        + bounds.shard_metadata_cache_bytes_per_store
                        + publication_bytes
                        + scan_bytes
                        + capacity
                            * (bounds.namespace_metadata_cache_bytes_per_store
                                + bounds.aids_cache_bytes_per_store
                                + bounds.credentials_cache_bytes_per_store));
            let responses = bounds.llm_response_cache_bytes_per_store * count;
            assert!(metadata + responses <= redb_cache_share_for(available).expect("sensed"));
            assert_eq!(
                boot.granted(C::SpaceGraphs),
                bounds.space_graph_cache_bytes_per_store * count
            );
            assert!(
                boot.granted(C::SpaceGraphs)
                    >= share_for(available, SPACE_GRAPH_MEMORY_PERCENT).expect("sensed") - count
            );
            assert_eq!(
                boot.granted(C::SpacePublicationPageCaches),
                publication_bytes * count
            );

            assert_eq!(boot.granted(C::StatsRebuildScans), scan_bytes * count);

            let global = boot.reserved_bytes();
            assert_eq!(
                global,
                metadata
                    + responses
                    + bounds.derivation_budget_bytes
                    + bounds.text_writer_heap_bytes * bounds.text_writers_per_shard as u64 * count
                    + embed_cache_for(available)
                    + (resident_space_bytes_per_shard(&bounds) - records) * count
                    + bounds.space_graph_cache_bytes_per_store * count,
            );
            for (consumer, per_store, slots) in [
                (
                    C::NamespaceMetadataPageCaches,
                    bounds.namespace_metadata_cache_bytes_per_store,
                    capacity,
                ),
                (
                    C::AidsPageCaches,
                    bounds.aids_cache_bytes_per_store,
                    capacity,
                ),
                (
                    C::LlmCredentialsPageCaches,
                    bounds.credentials_cache_bytes_per_store,
                    capacity,
                ),
                (
                    C::SpacePublicationPageCaches,
                    bounds.space_publication_cache_bytes_per_store,
                    bounds.blocking_lanes_min as u64,
                ),
                (
                    C::StatsRebuildScans,
                    bounds.stats_rebuild_scan_cache_bytes_per_store,
                    bounds.stats_rebuild_scans_per_shard as u64,
                ),
            ] {
                let envelope = boot.runtime_envelope(0, consumer).expect("shard envelope");
                let grants: Vec<_> = (0..slots)
                    .map(|_| envelope.reserve(consumer, per_store).expect("slot fits"))
                    .collect();
                let refusal = envelope.reserve(consumer, 1).expect_err("envelope is full");
                assert_eq!(refusal.consumer(), consumer);
                assert_eq!(refusal.available(), 0);
                if shards > 1 {
                    assert_eq!(
                        boot.runtime_envelope(1, consumer)
                            .expect("second shard")
                            .reserved_bytes(),
                        0
                    );
                }
                assert_eq!(boot.reserved_bytes(), global);
                drop(grants);
                assert_eq!(envelope.reserved_bytes(), 0);
            }
            assert_eq!(boot.reserved_bytes(), global);
            assert!(global <= mib * MIB);

            let process_budget = boot.budget.clone();
            let publication = boot
                .runtime_envelope(0, C::SpacePublicationPageCaches)
                .expect("publication envelope");
            let grant = publication
                .reserve(C::SpacePublicationPageCaches, 1)
                .expect("one byte fits");
            drop(boot);
            assert_eq!(process_budget.reserved_bytes(), publication_bytes);
            drop(grant);
            assert_eq!(process_budget.reserved_bytes(), 0);
        }

        let available = Some(8 * GIB);
        let mut invalid = resolved(available, 1);
        invalid.namespace_metadata_cache_bytes_per_store = u64::MAX;
        let refusal =
            reserve_boot_memory(available, &invalid).expect_err("namespace size overflows");
        assert_eq!(refusal.consumer(), C::NamespaceMetadataPageCaches);
        invalid = resolved(available, 1);
        invalid.space_publication_cache_bytes_per_store = 0;
        let refusal =
            reserve_boot_memory(available, &invalid).expect_err("zero publication envelope");
        assert_eq!(refusal.consumer(), C::SpacePublicationPageCaches);

        invalid = resolved(available, 1);
        invalid.stats_rebuild_scan_cache_bytes_per_store = metadata_cache_share_for(available)
            .expect("sensed")
            / invalid.stats_rebuild_scans_per_shard as u64;
        let refusal =
            reserve_boot_memory(available, &invalid).expect_err("scan caches exceed share");
        assert_eq!(refusal.consumer(), C::StatsRebuildScans);

        let small = Some(64 * MIB);
        let bounds = resolved(small, 1);
        assert_eq!(bounds.open_namespace_stores_per_shard, 1);
        let affordable = resolved(Some(8 * GIB), 16);
        assert!(affordable.open_namespace_stores_per_shard > 1);
        assert!(
            affordable.open_namespace_stores_per_shard
                < resolved(Some(8 * GIB), 1).open_namespace_stores_per_shard
        );
        let refusal = reserve_boot_memory(small, &bounds).expect_err("minimum layout does not fit");
        assert_eq!(refusal.consumer(), C::MetadataPageCaches);
        assert!(refusal.available() < refusal.requested());
    }

    /// A shard's publication envelope holds one cache per blocking lane it
    /// always keeps, not per lane its pool can grow to, so a small box with
    /// several shards still boots; publications beyond it wait for a cache.
    #[test]
    fn publication_envelope_holds_the_minimum_lanes_and_boots_one_gib_with_four_shards() {
        use brain_core::CacheConsumer as C;
        let available = Some(GIB);
        for cores in [4, 8, 16] {
            let bounds = brain_core::bounds::resolve(
                &brain_core::bounds::Probe {
                    cores: Some(cores),
                    ..probe(available, None, None, 4)
                },
                &brain_core::bounds::Overrides::default(),
            );
            assert_eq!(bounds.shards, 4);
            assert!(bounds.blocking_lanes_ceiling > bounds.blocking_lanes_min);
            let boot = reserve_boot_memory(available, &bounds)
                .unwrap_or_else(|refusal| panic!("{cores} cores at 1 GiB, 4 shards: {refusal}"));
            let per_cache = bounds.space_publication_cache_bytes_per_store;
            for shard in 0..bounds.shards {
                let envelope = boot
                    .runtime_envelope(shard, C::SpacePublicationPageCaches)
                    .expect("shard envelope");
                assert_eq!(
                    envelope.ceiling().bytes(),
                    Some(per_cache * bounds.blocking_lanes_min as u64)
                );
            }
            assert_eq!(
                boot.granted(C::SpacePublicationPageCaches),
                per_cache * bounds.blocking_lanes_min as u64 * bounds.shards as u64
            );
            assert!(boot.reserved_bytes() <= GIB);
        }
    }

    /// Every shard's resident spaces are reserved at the most its registry
    /// keeps: each space's page cache, segment indexes, per-store state and
    /// warm vector indexes, times the spaces a shard keeps, times the shards.
    #[test]
    fn every_shards_resident_spaces_are_reserved() {
        use brain_core::CacheConsumer as C;
        let bounds = resolved(Some(GIB), 4);
        let registry =
            brain_core::bounds::space_registry_bounds(&bounds, bounds.requests_per_shard);
        let per_space = registry.slot_charge_bytes() + registry.slot_store().warm_vector_bytes();
        let per_shard = resident_space_bytes_per_shard(&bounds);
        assert_eq!(per_shard, per_space * registry.max_resident() as u64);
        assert!(per_shard > 0, "a shard keeps at least its floor of spaces");
        let boot = reserve_boot_memory(Some(GIB), &bounds).expect("a gibibyte fits");
        assert_eq!(boot.granted(C::ResidentSpaces), per_shard * 4);
    }

    #[test]
    fn boot_refuses_a_space_graph_grant_that_exceeds_process_headroom() {
        let available = 8 * GIB;
        let mut bounds = resolved(Some(available), 1);
        bounds.space_graph_cache_bytes_per_store = available;
        let refusal = reserve_boot_memory(Some(available), &bounds)
            .expect_err("the graph grant exceeds process headroom");
        assert_eq!(refusal.consumer(), brain_core::CacheConsumer::SpaceGraphs);
        assert_eq!(refusal.requested(), available);
        assert!(refusal.available() < refusal.requested());
    }

    /// A machine that would not say what it has is sized on its floors and
    /// never refused: there is nothing to refuse against.
    #[test]
    fn an_unsensed_machine_reserves_without_refusing() {
        let bounds = resolved(None, 64);
        let boot = reserve_boot_memory(None, &bounds).expect("an unsensed ceiling grants");
        assert_eq!(boot.budget.headroom_bytes(), None);
        assert_eq!(boot.reserved_bytes(), boot.budget.reserved_bytes());
    }

    /// Every redb cache the machine sizes comes from one share, split three
    /// to one between the metadata and LLM response caches.
    #[test]
    fn the_metadata_and_llm_caches_split_one_redb_share() {
        let eight_gib = 8 * GIB;
        let redb = redb_cache_share_for(Some(eight_gib)).expect("sensed");
        assert_eq!(
            metadata_cache_share_for(Some(eight_gib)).expect("sensed")
                + llm_cache_share_for(Some(eight_gib)).expect("sensed"),
            redb
        );
        assert_eq!(redb_cache_share_for(None), None);
    }

    #[test]
    fn a_writer_heap_is_divided_across_every_writer_not_every_shard() {
        // 8 GiB, nine shards: 10% is ~819 MiB, and the eighteen writers those
        // shards hold divide it rather than the nine shards.
        let eight_gib = 8 * 1024 * 1024 * 1024;
        let per_writer = resolved(Some(eight_gib), 9).text_writer_heap_bytes;
        assert_eq!(per_writer, 47_721_858);
        let writers =
            9 * u64::try_from(brain_core::bounds::TEXT_WRITERS_PER_SHARD).expect("writer count");
        assert!(per_writer * writers <= eight_gib / 100 * TEXT_WRITER_HEAP_MEMORY_PERCENT);
    }

    #[test]
    fn the_writer_heap_bounds_are_the_ones_tantivy_imposes() {
        // Outside these, tantivy refuses to build the writer and the shard
        // indexes no text at all, so the bounds are the library's contract
        // rather than a judgement about working sets.
        const { assert!(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES >= 15_000_000) };
        assert!(brain_core::bounds::MAX_TEXT_WRITER_HEAP_BYTES < (u32::MAX as u64) - 1_000_000);
        const {
            assert!(
                brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES
                    < brain_core::bounds::MAX_TEXT_WRITER_HEAP_BYTES
            )
        };
    }

    #[test]
    fn a_small_container_cannot_divide_a_heap_below_what_tantivy_accepts() {
        // 512 MiB across nine shards leaves ~2.8 MiB a writer, and tantivy
        // refuses anything under 15 MB — a refused writer is a shard that
        // indexes no text at all, so the floor wins and the writers together
        // then promise more than the share.
        assert_eq!(
            resolved(Some(512 * MIB), 9).text_writer_heap_bytes,
            brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES
        );
        assert_eq!(
            resolved(None, 1).text_writer_heap_bytes,
            brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES
        );
        assert_eq!(
            resolved(Some(0), 1).text_writer_heap_bytes,
            brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES
        );
    }

    #[test]
    fn the_writer_floors_dominate_a_small_container() {
        // What a 512 MiB box actually promises at the default shard count for
        // a ten-core machine: the writer floors alone are over half of it.
        let half_gib = 512 * 1024 * 1024;
        let writers =
            9 * u64::try_from(brain_core::bounds::TEXT_WRITERS_PER_SHARD).expect("writer count");
        let heaps = resolved(Some(half_gib), 9).text_writer_heap_bytes * writers;
        assert_eq!(heaps, 270_000_000);
        assert!(
            heaps > half_gib / 2,
            "{heaps} of a {half_gib}-byte machine is the floor, not the share"
        );
    }

    #[test]
    fn a_large_machine_cannot_ask_tantivy_for_more_than_it_accepts() {
        // A terabyte with one shard divides to ~51 GiB a writer, past the
        // u32-addressed arena tantivy will build.
        let tib = 1024 * 1024 * 1024 * 1024;
        assert_eq!(
            resolved(Some(tib), 1).text_writer_heap_bytes,
            brain_core::bounds::MAX_TEXT_WRITER_HEAP_BYTES
        );
        assert_eq!(
            resolved(Some(u64::MAX), 1).text_writer_heap_bytes,
            brain_core::bounds::MAX_TEXT_WRITER_HEAP_BYTES
        );
    }

    #[test]
    fn a_shard_count_of_zero_still_yields_a_writer_heap() {
        assert_eq!(
            resolved(Some(8 * GIB), 0).text_writer_heap_bytes,
            resolved(Some(8 * GIB), 1).text_writer_heap_bytes,
            "an impossible shard count is read as the one shard that must exist"
        );
    }

    #[test]
    fn the_embedding_cache_is_one_share_however_many_shards_read_it() {
        let eight_gib = 8 * 1024 * 1024 * 1024;
        assert_eq!(
            embed_cache_for(Some(eight_gib)),
            eight_gib / 100 * EMBED_CACHE_MEMORY_PERCENT
        );
        assert_eq!(embed_cache_for(Some(512 * 1024 * 1024)), 26_843_545);
    }

    #[test]
    fn a_tiny_ceiling_still_yields_a_usable_embedding_cache() {
        assert_eq!(
            embed_cache_for(Some(16 * 1024 * 1024)),
            MIN_EMBED_CACHE_BYTES
        );
        assert_eq!(embed_cache_for(Some(0)), MIN_EMBED_CACHE_BYTES);
        assert_eq!(embed_cache_for(None), MIN_EMBED_CACHE_BYTES);
    }

    #[test]
    fn an_implausible_ceiling_does_not_overflow_the_embedding_cache() {
        assert_eq!(
            embed_cache_for(Some(u64::MAX)),
            (u64::MAX / 100) * EMBED_CACHE_MEMORY_PERCENT
        );
    }

    #[test]
    fn the_budget_never_exceeds_what_the_machine_has() {
        // Not compared against a second reading of the sensor: `MemAvailable`
        // moves, and a test that demanded two readings agree would fail for
        // the one reason this module is allowed to behave that way.
        let ceiling = available_memory_bytes().unwrap_or(0);
        assert!(
            resolved(Some(ceiling), 1).derivation_budget_bytes
                <= ceiling.max(brain_core::bounds::MIN_DERIVATION_BUDGET_BYTES),
            "budget {} over ceiling {ceiling}",
            resolved(Some(ceiling), 1).derivation_budget_bytes
        );
    }

    /// The tiers this host resolves must satisfy the invariants the install
    /// refuses to start on.
    #[test]
    fn the_runtime_tiers_this_host_resolves_are_consistent() {
        let shards = crate::config::shards_for_this_machine();
        let bounds = resolved(available_memory_bytes(), shards);
        brain_core::bounds::check(&bounds)
            .expect("resolved runtime tiers satisfy their invariants");
        assert!(
            bounds.runtime_threads_total >= brain_core::bounds::runtime_thread_floor_total(shards)
        );
    }

    #[test]
    fn one_forward_pass_gets_the_cores_its_shard_is_not_sharing() {
        // Fewer shards than cores: each pass may use the slice left over.
        assert_eq!(model_thread_width_for(Some(10), 2), 5);
        assert_eq!(model_thread_width_for(Some(10), 4), 2);
    }

    #[test]
    fn the_default_shard_count_leaves_one_core_per_pass() {
        // One shard per core less one is what an unpinned deployment sizes
        // itself to, and it is the shape production runs in.
        assert_eq!(model_thread_width_for(Some(10), 9), 1);
        assert_eq!(model_thread_width_for(Some(64), 63), 1);
    }

    #[test]
    fn a_shard_per_core_leaves_one_core_per_pass() {
        assert_eq!(model_thread_width_for(Some(10), 10), 1);
    }

    #[test]
    fn more_shards_than_cores_still_leaves_a_thread_to_run_on() {
        // Oversubscribed by shard count already; a width of zero would leave
        // no thread to embed on at all.
        assert_eq!(model_thread_width_for(Some(4), 10), 1);
        assert_eq!(model_thread_width_for(Some(1), 9), 1);
    }

    #[test]
    fn a_single_core_machine_runs_one_thread_wide() {
        assert_eq!(model_thread_width_for(Some(1), 1), 1);
    }

    #[test]
    fn an_unreadable_core_count_takes_the_narrow_side() {
        assert_eq!(model_thread_width_for(None, 1), 1);
        assert_eq!(model_thread_width_for(None, 9), 1);
    }

    #[test]
    fn a_shard_count_of_zero_does_not_divide_by_it() {
        assert_eq!(model_thread_width_for(Some(10), 0), 10);
    }

    /// However many blocking lanes a shard keeps, every concurrent schema
    /// validation can parse the embedded system schema.
    #[test]
    fn every_schema_validation_holds_the_system_schema_whatever_the_lanes() {
        let limit = NonZeroUsize::new(256).unwrap();
        let extractor = SchemaExtractorLimits {
            label_groups: limit,
            labels: limit,
            labels_per_group: limit,
            prompt_tokens: NonZeroUsize::new(32768).unwrap(),
        };
        for lanes in [1, 2, 16, 256] {
            let mut bounds = resolved(None, 1);
            bounds.blocking_lanes_min = lanes;
            bounds.blocking_lanes_ceiling = bounds.blocking_lanes_ceiling.max(lanes);
            let boot = reserve_boot_memory(None, &bounds).expect("layout fits");
            let (_, shards) = boot
                .schema_budget(extractor)
                .expect("the system schema fits")
                .into_parts();
            for shard in shards {
                let parser = shard.limits().parser();
                assert!(parser.max_document_bytes >= SYSTEM_SCHEMA_SOURCE.len());
                assert!(
                    parser.max_declaration_bytes
                        >= schema_declaration_bytes(SYSTEM_SCHEMA_SOURCE).unwrap()
                );
                parse_schema_with_limits(SYSTEM_SCHEMA_SOURCE, parser)
                    .expect("every validation parses the system schema");
                assert!(shard.validation_slots().get() <= lanes.saturating_sub(1).max(1));
            }
        }
    }
}
