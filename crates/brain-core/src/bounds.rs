//! What this box can afford.
//!
//! Every sizing value here answers one question: how much concurrency, how
//! many rows, how many bytes may be resident at once, given the cores, the
//! memory and the shard count this process actually runs with. The rule that
//! turns those three facts into a number lives in [`resolve`], which is a pure
//! function over a [`Probe`] and the operator's [`Overrides`] — no globals, no
//! sensing, no I/O. The process installs the result once at boot with
//! [`install`] and every consumer reads it with [`active`].
//!
//! A bound resolved here is reported at boot and served on the admin surface.
//! A sizing value that is never reported is a value nobody can tell is wrong:
//! an in-flight bound that left a thread idle, a batch width that forked 4×
//! across a `cfg` edge, a per-shard request bound that was never assigned, and
//! a clamp that could only ever return its ceiling all survived in this engine
//! because no startup output named them.
//!
//! The crate is platform-independent and is a dependency of every engine
//! crate, so the same rule serves Linux and non-Linux builds and no consumer
//! has to restate a literal that belongs to a different crate.
//!
//! # What does NOT belong here
//!
//! Semantic thresholds. A brute-force cutover that switches search algorithm,
//! a visit or scan budget that truncates a result set, a similarity floor, an
//! out-degree cap on similarity edges, the connection timeouts, and the
//! drop-versus-block choice on an event buffer all decide **what the answer
//! is**, not what the box can afford. Deriving any of them from the machine
//! would make the same query return a different answer on a different host,
//! which is the one failure this module must never introduce. They stay where
//! they are, as declared constants and operator config.
//!
//! The process-wide memory *shares* — which fraction of sensed memory the
//! derivation budget, the metadata page caches, the LLM response caches, the
//! lexical writer heaps and the embedding cache may each occupy — are owned by
//! the server's machine sensor, which also carries the compile-time assertion
//! that they sum to at most half of memory. This module consumes all of these
//! shares as probe inputs rather than restating the percentages.
//!
//! Four neighbouring values are deliberately not bounds and must not be folded
//! in: the engine's retrieval and precision configuration hold semantic
//! settings — language and numeric precision — that decide what the answer is
//! rather than what the box can afford; the provider runtime holds a live tokio
//! runtime and the product-quantization bootstrap a computed codebook, and
//! neither is a number this table could carry.

use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::time::Duration;

mod replay;

pub use replay::{
    checkpoint_interval, CheckpointInterval, CheckpointOverrun, ReplayRate, ReplayRateParts,
    DEFAULT_BOOT_REPLAY_BUDGET,
};

// ---------------------------------------------------------------------------
// Evidence
// ---------------------------------------------------------------------------

/// The fewest workers a runtime tier can serve on.
///
/// A tier with no worker never advances the work spawned onto it, and tokio's
/// `worker_threads` refuses zero. Every tier therefore holds one however
/// little headroom the shards leave, which is the one way this process runs
/// more threads than it has cores.
pub const MIN_RUNTIME_THREADS_PER_TIER: usize = 1;

/// The most workers the connection runtime is ever given.
///
/// The tier serves framing, TLS and op dispatch, all of which hand the request
/// to a shard and wait. Past a handful, extra workers buy simultaneous framing
/// that no measured load asks for and each costs a stack and a scheduler slot.
pub const MAX_CONN_WORKER_THREADS: usize = 8;

/// The most workers provider HTTP is ever given.
///
/// A provider call is seconds of waiting on a socket around milliseconds of
/// TLS and JSON decode, so threads here buy simultaneous decode, which nothing
/// is short of; concurrency in flight is bought by tasks, which are free. A
/// host with hundreds of cores and a small pinned shard count would otherwise
/// hand this runtime a thread per spare core for work that uses a fraction of
/// one.
pub const MAX_PROVIDER_WORKER_THREADS: usize = 8;

/// The most workers the bridge runtime is ever given.
///
/// The tier's whole work per call is a spawn onto the provider runtime and a
/// channel receive, so a second worker is what keeps one call's handoff from
/// queueing behind another's and nothing past that is reachable.
pub const MAX_BRIDGE_WORKER_THREADS: usize = 2;

/// Bytes one write record is budgeted at in the WAL group-commit batch.
///
/// The dominant write record is an encode payload: a 1024-element `f32` vector
/// contributes 4096 bytes, with the memory text, the response payload, inline
/// edges, a 32-byte record header and a footer on top. Four KiB is one page.
/// The figure sizes admission, not the record: a record larger than the budget
/// still commits, it only shares its batch with fewer others.
pub const WAL_RECORD_BUDGET_BYTES: usize = 4 * 1024;

/// Bytes one dispatched request is charged while it is in flight.
///
/// Measured on the space write fan-out harness: 512 concurrent 1,600-byte
/// ENCODEs raised process RSS by 30 MiB over the idle server, about 60 KiB
/// per request in flight (its decoded body, embedding, WAL record, response
/// and task state). Sixty-four KiB rounds that up to a power of two.
pub const REQUEST_DISPATCH_BYTES: u64 = 64 * 1024;

/// The share of available memory, as a divisor, that requests in flight may
/// hold across every shard.
pub const REQUEST_DISPATCH_SHARE_DIVISOR: u64 = 16;

/// Core time one admitted write costs to accept, every thread group included.
///
/// Measured on the space write fan-out harness at 1 to 12 shards: 0.3 to
/// 0.5 ms of core time per memory across the connection, shard and blocking
/// tiers. The low end is taken because the request lane is sized to keep a
/// shard's cores busy, and the fastest accepts need the most requests in
/// flight to do that; the memory share bounds the lane from above.
pub const ACCEPT_CPU_PER_REQUEST: Duration = Duration::from_micros(300);

/// The fewest requests one shard admits at once.
///
/// Two. One reproduces serial dispatch — every request waits for the one
/// before it to be durable — and zero admits no request at all and wedges the
/// shard.
pub const MIN_REQUESTS_PER_SHARD: usize = 2;

/// Memories per batched classifier forward pass past which the backbone has
/// no amortisation left to give back.
///
/// A batched pass over eight memories costs about what one memory costs alone
/// — measured at four to five times lower per-memory cost than one-at-a-time
/// on a CPU host. Past eight the pass pads every row to the longest row's
/// token count and the shared matmul returns nothing for the padding.
///
/// This is a property of the backbone, not of the box: a batched matmul over
/// eight rows is one larger matmul, not eight concurrent ones, so the cores a
/// shard may claim do not move it. What does move it is the micro-batch — a
/// pass cannot carry memories the batch does not contain.
pub const CLASSIFIER_GEMM_SATURATION: usize = 8;

/// The narrowest derivation fan-out the write path was measured to sustain.
///
/// Measured end to end on a one-shard box, 120 memories per run, with the
/// extractor and HyPE tiers issuing one provider call per memory:
///
/// | fan-out | drained | rate     |
/// |---------|---------|----------|
/// | 8       | 357 s   | 20 / min |
/// | 32      | 181 s   | 40 / min |
/// | 128     | —       | the WRITE path returned 503 on 9 of 120 |
///
/// Eight is the narrowest width in that table and is twice as slow as the
/// width above it, so it is a floor rather than a target. What failed at 128
/// is the shard's own request lane: derivation shares it with every request
/// the shard serves, and derivation throughput bought with write availability
/// is never the right trade. That lane is [`MachineBounds::requests_per_shard`],
/// which is why the fan-out ceiling is expressed in it and not as a literal.
pub const LLM_FANOUT_FLOOR: usize = 8;

/// Request-lane slots one derivation fan-out may occupy.
///
/// Two. At the fifteen-slot lane the table on [`LLM_FANOUT_FLOOR`] was
/// measured against, that gives thirty: its measured-good point, and more than
/// four times below the width that returned 503 on that lane.
pub const LLM_FANOUT_LANES: usize = 2;

/// Bytes one memory's preparation is budgeted at while its micro-batch is
/// resident.
///
/// A micro-batch holds, per memory, its own text, every neighbour's full text,
/// the candidate-predicate embeddings and the rendered vocabulary blocks. The
/// figure does not need to be accurate for one memory: it is multiplied by a
/// count to answer how many memories may be resident at once, and the real
/// cost of a batch is priced against the derivation budget a moment later.
pub const PER_MEMORY_PREP_BYTES: u64 = 64 * 1024;

/// The smallest derivation budget this process will admit against.
///
/// Two cases land here — sensing failed, and a tenth of the sensed ceiling
/// rounds towards nothing. A budget of zero stalls derivation permanently with
/// nothing for an operator to see, which is worse than admitting a few calls
/// under memory pressure. 8 MiB holds a handful of concurrent prompt-and-
/// response pairs.
pub const MIN_DERIVATION_BUDGET_BYTES: u64 = 8 * 1024 * 1024;

/// The smallest metadata page cache a shard will run with.
///
/// A cache below the B-tree's interior nodes turns every lookup into a file
/// read, and the metadata database is on the path of every read and every
/// write, so a shard that reached that state looks hung rather than slow. 4
/// MiB is a thousand 4 KiB pages against a database that defines 77 tables.
/// The floor wins over the share, so a small box overshoots the fraction
/// deliberately.
pub const MIN_METADATA_PAGE_CACHE_BYTES: u64 = 4 * 1024 * 1024;

/// The smallest LLM response page cache a shard will run with.
///
/// Smaller floor because a miss here is absorbed by a network call rather
/// than paid in a read a caller is waiting on.
pub const MIN_LLM_PAGE_CACHE_BYTES: u64 = 1024 * 1024;

const STATS_REBUILD_SCAN_CACHE_SHARE_DIVISOR: u64 = 64;
const MIN_STATS_REBUILD_SCAN_CACHE_BYTES: u64 = 1024 * 1024;
const MAX_STATS_REBUILD_SCANS_PER_SHARD: usize = 2;

const AIDS_CACHE_BYTES: u64 = 2 * 1024 * 1024;
const CREDENTIALS_CACHE_BYTES: u64 = 256 * 1024;
const API_KEYS_CACHE_BYTES: u64 = 8 * 1024 * 1024;
const ERASURE_RECEIPTS_CACHE_BYTES: u64 = 256 * 1024;
/// Maximum resident namespace slots per shard.
pub const MAX_OPEN_NAMESPACE_STORES_PER_SHARD: usize = 64;

/// The fewest distinct provider endpoints this process keeps a connection
/// pool for. A deployment serving a handful of tenant endpoints keeps every
/// one of them warm, so the smallest box still holds eight rather than
/// reconnecting per call.
pub const MIN_PROVIDER_TRANSPORTS: usize = 8;

/// The most distinct provider endpoints this process keeps a connection pool
/// for. Each pooled transport holds up to
/// [`SOCKETS_PER_PROVIDER_TRANSPORT`] idle sockets per host, and every one of
/// them is reserved out of the descriptor limit before resident spaces are
/// given a share.
pub const MAX_PROVIDER_TRANSPORTS: usize = 128;

/// The share of process-wide provider capacity one tenant may hold. A quarter,
/// so four saturating tenants are needed to fill the process and no single
/// tenant's slow endpoint can occupy it.
pub const TENANT_SHARE_DIVISOR: usize = 4;

/// Provider calls one tenant may have in flight however small the box. A
/// tenant that may hold none never completes a derivation stage.
pub const MIN_TENANT_LLM_CALLS: usize = 1;

/// Bytes one tenant is guaranteed in flight against its provider endpoint
/// however small the box.
///
/// A derivation payload is prompt text plus a response schema, and one MiB
/// holds a long memory text with a large schema, so a tenant on the smallest
/// admissible derivation budget still has one call in flight. The guarantee is
/// held by the smallest derivation budget rather than by a clamp: a tenant's
/// ceiling is a share of that budget, and the share of the floor already
/// clears this.
pub const MIN_TENANT_LLM_BUDGET_BYTES: u64 = 1024 * 1024;

/// Lexical index writers one shard holds at once.
///
/// A shard runs one text indexer over memory text and one over statement text,
/// each owning its writer for the life of the shard. A live rebuild quiesces
/// both indexers before it opens the writer it indexes through, so a rebuild
/// adds no third heap.
pub const TEXT_WRITERS_PER_SHARD: usize = 2;

/// The smallest lexical writer heap tantivy accepts.
///
/// tantivy refuses a budget under 15 MB and states that 12 MB of it is the
/// writer's baseline. A figure below this does not buy a smaller writer, it
/// buys none: the indexer logs the refusal and returns, and the shard then
/// serves lexical reads from an index nothing writes to. The floor is the
/// library's contract, so a share that divides below it is overridden and the
/// writers together then promise more than the share allows.
pub const MIN_TEXT_WRITER_HEAP_BYTES: u64 = 15_000_000;

/// The largest lexical writer heap tantivy accepts.
///
/// tantivy addresses its arena with a u32 and holds a 1 MB margin back for the
/// segment it is closing, so it refuses a budget at or above
/// `u32::MAX - 1_000_000`. A large machine running a small pinned shard count
/// divides the share past that ceiling, and a refused writer is the one
/// outcome worse than an undersized one.
pub const MAX_TEXT_WRITER_HEAP_BYTES: u64 = (u32::MAX as u64) - 1_000_000 - 1;

/// The descriptor soft limit a process that could not read its own is sized
/// against: what a container ships with when nothing raises it.
pub const DEFAULT_FD_SOFT_LIMIT: usize = 1024;

/// Descriptors the process holds whatever its shard count: standard streams,
/// the data-plane, admin and health listeners, every runtime's poller and
/// wakers, the shared key and log files.
pub const FD_RESERVE_PER_PROCESS: usize = 64;

/// Descriptors one shard holds outside its resident spaces: the WAL segment,
/// the metadata and LLM response databases, the lexical writers' open files,
/// and the io_uring ring with its eventfd.
pub const FD_RESERVE_PER_SHARD: usize = 16;

/// Idle sockets one pooled provider transport may keep per host.
pub const SOCKETS_PER_PROVIDER_TRANSPORT: usize = 4;

/// The share of the descriptors left after the reserve that resident spaces
/// may hold open, as a divisor: a quarter. Of the other three quarters,
/// [`CONNECTION_FD_DIVISOR`] decides the client connections' part; the rest
/// absorbs accept bursts and the lexical index readers.
pub const SEGMENT_HANDLE_FD_DIVISOR: usize = 4;

/// The share of the descriptors left after the reserve and the segment-handle
/// share that live client connections may hold, as a divisor: a half. The
/// other half holds a connection accepted past the cap for as long as it takes
/// to shed it, and the lexical index readers.
pub const CONNECTION_FD_DIVISOR: usize = 2;

/// The fewest live client connections the process accepts at once. Never
/// zero, because the connection gate reads a cap of zero as no cap at all.
pub const MIN_CONNECTIONS: usize = 4;

/// The most live client connections the process accepts at once, however high
/// the descriptor limit. Each live connection holds a reader task, a writer
/// task and a queue of outgoing frames, so the cap also bounds the memory the
/// connection tier can hold.
pub const MAX_CONNECTIONS: usize = 4096;

/// A forward pass carries memories from the micro-batch it was handed, so the
/// saturation point cannot exceed the narrowest fan-out the machine derives.
const _: () = assert!(
    CLASSIFIER_GEMM_SATURATION <= LLM_FANOUT_FLOOR,
    "a forward pass cannot carry more memories than a micro-batch holds"
);

const _: () = assert!(
    MIN_TEXT_WRITER_HEAP_BYTES < MAX_TEXT_WRITER_HEAP_BYTES,
    "a floor at or above the ceiling would leave no heap tantivy accepts"
);

const _: () = assert!(
    MIN_PROVIDER_TRANSPORTS <= MAX_PROVIDER_TRANSPORTS,
    "a floor above the ceiling would leave no transport count the pool accepts"
);

const _: () = assert!(
    MIN_DERIVATION_BUDGET_BYTES / TENANT_SHARE_DIVISOR as u64 >= MIN_TENANT_LLM_BUDGET_BYTES,
    "one tenant's share of the smallest derivation budget must still hold a \
     payload, or a tenant on a small box completes no stage"
);

const _: () = assert!(
    2 * MIN_TENANT_LLM_CALLS <= MIN_REQUESTS_PER_SHARD,
    "one tenant's floor must leave room for a second tenant inside the \
     narrowest request lane"
);

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// What the machine and the process layout report.
///
/// `None` on a sensed field means the machine would not say. A reading that
/// failed is carried as the absence of a number rather than smoothed over with
/// a plausible one, because every bound derived from it then lands on its
/// floor instead of on a guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Probe {
    /// Cores this process may run on.
    pub cores: Option<usize>,
    /// Memory this process may use, as the machine's own ceiling reports it.
    /// Carried for reporting; no bound divides it directly.
    pub available_memory_bytes: Option<u64>,
    /// Bytes derivation may hold in flight, before any floor is applied. The
    /// share rule belongs to the server's machine sensor; this is its result.
    pub derivation_share_bytes: Option<u64>,
    /// Bytes the metadata page caches may occupy, summed over every shard,
    /// before any floor. The share rule belongs to the server's machine
    /// sensor; this is its result.
    pub metadata_cache_share_bytes: Option<u64>,
    /// Bytes the LLM response page caches may occupy, summed over every shard,
    /// on the same terms.
    pub llm_cache_share_bytes: Option<u64>,
    /// Bytes the lexical index writer heaps may occupy, summed over every
    /// writer in the process, on the same terms.
    pub text_writer_heap_share_bytes: Option<u64>,
    /// Bytes the per-space record stores' page caches may occupy, summed over
    /// every shard, before any floor. The share rule belongs to the server's
    /// machine sensor; this is its result.
    pub space_records_cache_share_bytes: Option<u64>,
    /// Bytes available for the shards' memory ANN indexes across the process.
    pub space_graph_cache_share_bytes: u64,
    /// The process-wide embedding cache allocation.
    pub embedding_cache_bytes: u64,
    /// The process's soft limit on open file descriptors. Every descriptor
    /// budget is a share of it.
    pub fd_soft_limit: Option<usize>,
    /// How long one durable WAL flush took on the data directory's device,
    /// measured once at boot. The request lane holds enough requests to keep
    /// a shard's cores busy across it.
    pub wal_flush_latency: Option<Duration>,
    /// Shards this deployment runs. Every per-shard bound divides the
    /// process's cores and memory by it.
    pub shards: usize,
    /// Lexical index writers one shard holds. Every per-writer bound divides
    /// the process's share by this times the shard count.
    pub text_writers_per_shard: usize,
}

impl Probe {
    /// What a process that senses nothing reports: no memory reading and one
    /// shard. Cores are read from
    /// the host, which needs no cascade and no platform branch.
    ///
    /// This is what benchmarks, tooling and tests resolve against. A server
    /// replaces every field from its own sensing before it installs.
    #[must_use]
    pub fn unconfigured() -> Self {
        Self {
            cores: std::thread::available_parallelism()
                .ok()
                .map(NonZeroUsize::get),
            available_memory_bytes: None,
            derivation_share_bytes: None,
            metadata_cache_share_bytes: None,
            llm_cache_share_bytes: None,
            text_writer_heap_share_bytes: None,
            space_records_cache_share_bytes: None,
            space_graph_cache_share_bytes: 0,
            embedding_cache_bytes: 0,
            fd_soft_limit: None,
            wal_flush_latency: None,
            shards: 1,
            text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
        }
    }
}

/// The sizing values an operator owns outright.
///
/// Each is `None` until the operator sets it. A value outside the range its
/// sibling bounds allow is clamped by [`resolve`] and reported at the value
/// that took effect, never refused: the clamped figure is always one the
/// process can run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overrides {
    /// Provider calls one derivation micro-batch issues at once. Replaces what
    /// the derivation share would have allowed, and is still held to the
    /// shard's request lane and to the residency the write path was measured
    /// to tolerate.
    pub llm_fanout: Option<usize>,
    /// Ceiling on the memories one shard holds resident, counted at one
    /// memory's minimum preparation: lowers the shard's resident bytes to
    /// this many [`PER_MEMORY_PREP_BYTES`]. Never below one memory.
    pub inflight_memories_ceiling: Option<usize>,
    /// Ceiling on the bytes one shard's exact-space derivations hold in
    /// flight. Only lowers what the machine affords, never below one
    /// memory's preparation.
    pub derivation_preparation_bytes: Option<u64>,
}

// ---------------------------------------------------------------------------
// The resolved table
// ---------------------------------------------------------------------------

/// Every sizing value this process runs with.
///
/// Resolved once at boot and read everywhere. The machine facts are carried
/// alongside the derived values so one log line and one admin response say
/// both what was sensed and what it implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MachineBounds {
    /// Cores sensed, or `None` when the machine would not say.
    pub cores: Option<usize>,
    /// Memory sensed, or `None` when the machine would not say.
    pub available_memory_bytes: Option<u64>,
    /// Bytes derivation may hold in flight before any floor; `0` when memory
    /// could not be sensed.
    pub derivation_share_bytes: u64,
    /// Bytes derivation may hold in flight at once, across every shard. Never
    /// below [`MIN_DERIVATION_BUDGET_BYTES`].
    pub derivation_budget_bytes: u64,
    /// Bytes one shard's exact-space derivations may hold in flight: memory
    /// text, prompt and response buffers, and results waiting for ordered
    /// commit. Half of [`MachineBounds::derivation_budget_bytes`] divided
    /// across the shards, lowered by the operator's byte and memory
    /// ceilings, never below one memory's preparation. This is the shard's
    /// resident bound: a memory holds its bytes from load until its ordered
    /// commit settles, and provider calls are gated separately.
    pub derivation_preparation_bytes: u64,
    /// Shards this deployment runs.
    pub shards: usize,
    /// Cores one shard may claim. An unknown core count yields one.
    pub cores_per_shard: usize,
    /// Blocking lanes one shard keeps however idle it is, and the fewest its
    /// pool grows to on demand ([`BlockingLanes::min`]).
    pub blocking_lanes_min: usize,
    /// Blocking lanes one shard's pool can grow to when its work waits on
    /// the device ([`BlockingLanes::ceiling`]).
    pub blocking_lanes_ceiling: usize,
    /// Lexical index writers one shard holds.
    pub text_writers_per_shard: usize,
    /// Embedding forward passes one shard may have inside its model at once.
    /// A pass that runs on the calling thread holds a blocking lane for its
    /// whole duration, so a shard runs as many as the lanes it always keeps.
    pub embed_passes_per_shard: usize,
    /// The boot measurement of one durable WAL flush, in microseconds, or
    /// `None` when it could not be taken.
    pub wal_flush_latency_us: Option<u64>,
    /// The request lane derivation fan-out, provider transports and tenant
    /// call caps are sized against, per shard: the requests that keep the
    /// shard's cores busy across a WAL flush ([`requests_per_shard_for`]).
    pub requests_per_shard: usize,
    /// The most calls one provider key's adaptive window may grow to when
    /// the operator configured no ceiling for the key: the calls one tenant's
    /// byte share pays for at [`PER_MEMORY_PREP_BYTES`] each, never below the
    /// window a key starts at. A provider call holds no write lane, so the
    /// request lane does not bound it; the window finds the provider's own
    /// limit inside this ceiling.
    pub max_requests_in_flight: usize,
    /// Requests one shard dispatches at once: its slice of the request share
    /// of available memory at [`REQUEST_DISPATCH_BYTES`] each, never below
    /// [`MachineBounds::requests_per_shard`].
    pub dispatch_permits_per_shard: usize,
    /// [`MachineBounds::dispatch_permits_per_shard`] across every shard: the
    /// requests one connection may have in flight.
    pub max_dispatched_requests: usize,
    /// Memories in one batched classifier forward pass. Never more than the
    /// micro-batch it is handed.
    pub classifier_batch: usize,
    /// Provider calls one derivation micro-batch issues at once, which is also
    /// the micro-batch's width, at most. A micro-batch is narrowed further to
    /// its tenant's share of the provider key's adaptive window.
    pub llm_fanout: usize,
    /// The shard's resident bound in memories of the minimum size:
    /// [`MachineBounds::derivation_preparation_bytes`] over
    /// [`PER_MEMORY_PREP_BYTES`]. Admission is by bytes, so larger memories
    /// leave room for fewer.
    pub inflight_memories: usize,
    /// The memory ceiling the resident bytes were lowered to: the operator's,
    /// or what the shard's byte share affords when none was configured.
    pub inflight_memories_ceiling: usize,
    /// Distinct provider endpoints this process holds a connection pool for.
    /// A pool beyond this is evicted rather than kept, so the descriptors the
    /// transports occupy do not grow with the tenants that registered an
    /// endpoint.
    pub provider_transports_max: usize,
    /// The window a provider key starts at, before its callers' demand and
    /// the provider's answers move it, and the write-path embeds one tenant
    /// may have in flight. A quarter of the request lanes across every shard.
    pub tenant_llm_calls: usize,
    /// Bytes one tenant may hold in flight against its provider endpoint. A
    /// ceiling on one tenant's share of
    /// [`MachineBounds::derivation_budget_bytes`], not a budget of its own:
    /// every byte is still admitted against the one budget.
    pub tenant_llm_budget_bytes: u64,
    /// Bytes one shard's metadata page cache grows to before redb evicts.
    /// Per database, and every shard opens one.
    pub metadata_page_cache_bytes: u64,
    /// Cache limit in bytes for one resident namespace metadata database.
    pub namespace_metadata_cache_bytes_per_store: u64,
    /// Cache limit in bytes for one shard metadata database.
    pub shard_metadata_cache_bytes_per_store: u64,
    /// Cache limit in bytes for one resident space record database.
    pub space_records_cache_bytes_per_store: u64,
    /// Byte budget for one shard's memory ANN indexes.
    pub space_graph_cache_bytes_per_store: u64,
    /// Cache limit in bytes for one temporary space publication database.
    pub space_publication_cache_bytes_per_store: u64,
    /// Dedicated stats rebuild scan slots per shard, at least one.
    pub stats_rebuild_scans_per_shard: usize,
    /// Scratch database page cache bytes per active stats rebuild scan.
    pub stats_rebuild_scan_cache_bytes_per_store: u64,
    /// Cache limit in bytes for one resident namespace aid database.
    pub aids_cache_bytes_per_store: u64,
    /// Cache limit in bytes for one resident namespace LLM credential database.
    pub credentials_cache_bytes_per_store: u64,
    /// Cache limit in bytes for one shard LLM response database.
    pub llm_response_cache_bytes_per_store: u64,
    /// Cache limit in bytes for the process API key database.
    pub api_keys_cache_bytes_per_store: u64,
    /// Cache limit in bytes for the erasure receipt database during an append.
    pub erasure_receipts_cache_bytes_per_store: u64,
    /// Resident namespace slots per shard, each covering metadata, aids and credentials.
    pub open_namespace_stores_per_shard: usize,
    /// Bytes one shard's LLM response page cache grows to before redb evicts.
    pub llm_page_cache_bytes: u64,
    /// Bytes one lexical index writer buffers terms in before it closes a
    /// segment. Per writer, and a shard holds
    /// [`MachineBounds::text_writers_per_shard`] of them. Always a heap
    /// tantivy accepts.
    pub text_writer_heap_bytes: u64,
    /// Bytes one shard's resident space record stores may hold in page cache
    /// and per-store state, together. `0` when memory could not be sensed,
    /// which puts every bound derived from it on its floor.
    pub space_records_cache_share_bytes: u64,
    /// The descriptor soft limit sensed, or `None` when the machine would not
    /// say and [`DEFAULT_FD_SOFT_LIMIT`] was sized against instead.
    pub fd_soft_limit: Option<usize>,
    /// Descriptors held back from resident spaces and client connections: the
    /// process and per-shard reserves and every idle socket the provider
    /// transports may pool. A request's own socket is one of
    /// [`MachineBounds::max_connections`].
    pub fd_reserve: usize,
    /// Descriptors, across every shard, that resident spaces may hold open:
    /// each one's record store plus its segment handles. A
    /// [`SEGMENT_HANDLE_FD_DIVISOR`]th of what the limit leaves after
    /// [`MachineBounds::fd_reserve`].
    pub segment_handle_fd_share: usize,
    /// Live client connections the process accepts at once; a connection past
    /// it is shed at accept. A [`CONNECTION_FD_DIVISOR`]th of what the limit
    /// leaves after [`MachineBounds::fd_reserve`] and
    /// [`MachineBounds::segment_handle_fd_share`], between
    /// [`MIN_CONNECTIONS`] and [`MAX_CONNECTIONS`]. Never zero.
    pub max_connections: usize,
    /// Workers the connection runtime runs.
    pub conn_worker_threads: usize,
    /// Workers provider HTTP runs.
    pub provider_worker_threads: usize,
    /// Workers the glommio-to-tokio bridge runs.
    pub bridge_worker_threads: usize,
    /// Threads this process's runtime tiers run at once: one executor per
    /// shard plus every runtime's workers, capped at `usize::MAX`.
    pub runtime_threads_total: usize,
    /// Blocking threads this process's shard pools can run at once: every
    /// shard at its ceiling.
    ///
    /// Reported rather than counted against the cores: a lane exists only
    /// while its shard's work queues for one, and a pool adds a lane only
    /// while the process has CPU to spare or the work waits on the device.
    pub blocking_threads_total: usize,
}

impl MachineBounds {
    /// Size the shard's stats scan envelope.
    ///
    /// # Errors
    /// Refuses a zero or overflowing layout as a stats scan cache refusal.
    pub fn stats_rebuild_scan_cache_capacity(
        &self,
        budget: &crate::MemoryBudget,
    ) -> Result<std::num::NonZeroU64, crate::CacheRefusal> {
        budget.instance_capacity(
            crate::CacheConsumer::StatsRebuildScans,
            self.stats_rebuild_scan_cache_bytes_per_store,
            self.stats_rebuild_scans_per_shard as u64,
        )
    }
}

impl MachineBounds {
    /// The range each shard's blocking pool runs in: the same rule that
    /// resolved [`Self::blocking_lanes_min`] and [`Self::blocking_lanes_ceiling`].
    #[must_use]
    pub fn blocking_lanes(&self) -> BlockingLanes {
        BlockingLanes::for_machine(self.cores, self.shards)
    }

    /// Bytes shared by provider payloads and namespace-sweep preparation.
    /// The pool receives what remains after the exact-space reservation.
    #[must_use]
    pub fn derivation_provider_budget_bytes(&self) -> u64 {
        let exact_space_bytes = self
            .derivation_preparation_bytes
            .saturating_mul(self.shards.max(1) as u64);
        self.derivation_budget_bytes
            .saturating_sub(exact_space_bytes)
    }
}

impl Default for MachineBounds {
    /// What an unsensed, unconfigured process runs with.
    fn default() -> Self {
        resolve(&Probe::unconfigured(), &Overrides::default())
    }
}

/// A cross-bound invariant that does not hold.
///
/// Each variant names the two bounds that disagree and the values they
/// disagreed at, because the pair is what has to be argued, not either number
/// alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Violation {
    /// An embedding pass holds a blocking lane for its whole duration, so a
    /// shard runs no more passes than the lanes it always keeps: a surplus
    /// pass would wait for the pool to grow, amortise nothing, and delay the
    /// pass in front of it.
    #[error(
        "embed_passes_per_shard {passes} exceeds blocking_lanes_min {lanes}: \
         the surplus passes would queue inside the pool"
    )]
    EmbedPassesExceedPool { passes: usize, lanes: usize },
    /// A forward pass carries memories out of the micro-batch it was handed,
    /// so a pass wider than the batch is headroom no memory can fill and the
    /// last pass of every batch runs short.
    #[error(
        "classifier_batch {batch} exceeds llm_fanout {fanout}: a forward pass \
         cannot carry more memories than a micro-batch holds"
    )]
    ClassifierBatchExceedsFanout { batch: usize, fanout: usize },
    /// A micro-batch wider than the in-flight ceiling launches no micro-batch
    /// at all, and derivation stops making progress.
    #[error(
        "llm_fanout {fanout} exceeds inflight_memories {inflight}: no \
         micro-batch would ever launch"
    )]
    FanoutExceedsInflight { fanout: usize, inflight: usize },
    /// Derivation shares the shard's request lane with every request the shard
    /// serves. A fan-out past the lane's slots is the condition under which
    /// the write path was measured to return 503.
    #[error(
        "llm_fanout {fanout} exceeds {lanes} × requests_per_shard {per_shard}: \
         derivation would saturate the lane the write path dispatches on"
    )]
    FanoutExceedsLane {
        fanout: usize,
        lanes: usize,
        per_shard: usize,
    },
    /// A key's window starts at the tenant call count and grows to its
    /// ceiling, so a start above the ceiling is a window no key can hold.
    #[error(
        "tenant_llm_calls {start} exceeds max_requests_in_flight {ceiling}: a \
         provider key's window would start above its ceiling"
    )]
    StartWindowAboveCeiling { start: usize, ceiling: usize },
    /// A tenant's byte ceiling is a share of the one derivation budget, so a
    /// ceiling past half of it leaves no room for a second tenant.
    #[error(
        "tenant_llm_budget_bytes {tenant} exceeds half of \
         derivation_budget_bytes {budget}: one tenant could hold the budget \
         every other tenant's call draws on"
    )]
    TenantBudgetExceedsHalfTheBudget { tenant: u64, budget: u64 },
    /// Every request lane across the shards may be serving a distinct
    /// endpoint. Fewer pooled transports than that makes a pool eviction the
    /// normal case, and every call then pays a fresh handshake.
    #[error(
        "provider_transports_max {transports} is below the {wanted} endpoints \
         the {lanes} request lanes could be serving at once"
    )]
    TransportsBelowRequestLane {
        transports: usize,
        wanted: usize,
        lanes: usize,
    },
    /// A tier was given workers beyond its floor on a process that already
    /// runs more threads than it has cores. Nothing is pinned, so each surplus
    /// worker is one more runnable thread contending for the cores the shards
    /// are working on, and the scheduler settles that by preempting somebody.
    #[error(
        "runtime_threads_total {total} exceeds cores {cores} with a tier above its floor of {floor_total} threads: the surplus workers would preempt the shards"
    )]
    ThreadTiersExceedCores {
        total: usize,
        cores: usize,
        floor_total: usize,
    },
    /// The reported total and the tiers it is made of. A total that does not
    /// add up is a figure an operator would plan capacity against and a
    /// different number of threads actually running.
    #[error(
        "runtime_threads_total {total} is not the {tiers} threads its tiers run: one executor per shard plus every runtime's workers"
    )]
    ThreadTotalDisagreesWithTiers { total: usize, tiers: usize },
}

/// A descriptor limit too low for the shard count to run at all.
///
/// Every shard keeps at least [`MIN_RESIDENT_SPACES`] spaces resident, each
/// holding its record store and at least one segment handle. A limit whose
/// segment-handle share cannot hold that for every shard would run each one
/// past the process's descriptors, and the first open past the limit fails
/// as a space fault rather than as a sizing error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "descriptor soft limit {fd_soft_limit} leaves {segment_handle_fd_share} descriptors for \
     resident spaces after reserving {fd_reserve}, and {shards} shards need {needed}: raise \
     the open-files limit (--ulimit nofile on docker run, ulimits: nofile in compose, \
     LimitNOFILE in a systemd unit) or run fewer shards"
)]
pub struct DescriptorShortfall {
    /// The soft limit sized against: the sensed one, or
    /// [`DEFAULT_FD_SOFT_LIMIT`] when the machine would not say.
    pub fd_soft_limit: usize,
    /// Descriptors held back for everything other than resident spaces.
    pub fd_reserve: usize,
    /// Descriptors the limit leaves for resident spaces.
    pub segment_handle_fd_share: usize,
    /// Shards this deployment runs.
    pub shards: usize,
    /// Descriptors every shard at its residency and handle floors holds.
    pub needed: usize,
}

// ---------------------------------------------------------------------------
// The rule
// ---------------------------------------------------------------------------

/// The range one shard's blocking pool runs in, from the cores
/// `available_parallelism` reports (which honours the process's CPU quota and
/// affinity) and the shard count.
///
/// A shard keeps its share of the cores, rounded up, however idle it is. Above
/// that a pool grows only on measured demand: one core per lane while its jobs
/// run on the CPU, and one more lane per core for the share of each job's
/// time spent waiting on the device rather than running. Its ceiling is
/// therefore twice the cores, reached only by work that is all device wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockingLanes {
    min: usize,
    cores: usize,
}

impl BlockingLanes {
    /// The lanes of one of `shards` shards on a machine of `cores` cores. An
    /// unknown core count counts as one core.
    #[must_use]
    pub fn for_machine(cores: Option<usize>, shards: usize) -> Self {
        let cores = cores.unwrap_or(1).max(1);
        Self {
            min: cores.div_ceil(shards.max(1)),
            cores,
        }
    }

    /// Lanes the pool keeps however idle it is, and grants on demand without
    /// a measurement.
    #[must_use]
    pub fn min(self) -> usize {
        self.min
    }

    /// The cores the pool is sized from.
    #[must_use]
    pub fn cores(self) -> usize {
        self.cores
    }

    /// The most lanes the pool ever runs.
    #[must_use]
    pub fn ceiling(self) -> usize {
        self.cores.saturating_mul(2)
    }

    /// The most lanes the pool runs while its jobs spend `busy` of every
    /// `service` on a CPU: a lane per core, plus a core's worth of lanes for
    /// each job's share spent waiting. Never below [`Self::min`]; a pool that
    /// has measured nothing runs at most one lane per core.
    #[must_use]
    pub fn limit(self, busy: std::time::Duration, service: std::time::Duration) -> usize {
        let service = service.as_nanos();
        let waiting = service.saturating_sub(busy.as_nanos());
        let waiting_lanes = if service == 0 {
            0
        } else {
            usize::try_from((self.cores as u128 * waiting).div_ceil(service)).unwrap_or(self.cores)
        };
        self.cores
            .saturating_add(waiting_lanes)
            .clamp(self.min, self.ceiling())
    }
}

/// Requests one shard admits at once, by Little's law: the rate the shard's
/// cores accept at times how long an admitted request stays in flight.
///
/// The rate is `cores_per_shard` / [`ACCEPT_CPU_PER_REQUEST`]. A request stays
/// for its accept plus, at most, two WAL flushes: the group commit in progress
/// when its record arrives, then the one that carries it. Fewer requests than
/// that leave cores idle while records wait on the device; more only queue.
///
/// The flush term holds request memory while it waits on the device, so it is
/// granted only against a sensed memory share: `dispatch_slice` is the
/// requests one shard's slice of that share pays for, `None` when memory could
/// not be sensed. Without a share, or without a flush measurement, the lane is
/// one request per core. The share caps the lane, and the lane is never below
/// [`MIN_REQUESTS_PER_SHARD`].
#[must_use]
pub fn requests_per_shard_for(
    cores_per_shard: usize,
    wal_flush_latency: Option<Duration>,
    dispatch_slice: Option<usize>,
) -> usize {
    let flush = wal_flush_latency
        .filter(|_| dispatch_slice.is_some())
        .unwrap_or(Duration::ZERO);
    let accept = ACCEPT_CPU_PER_REQUEST.as_nanos();
    let residence = accept.saturating_add(flush.as_nanos().saturating_mul(2));
    let lane = (cores_per_shard.max(1) as u128)
        .saturating_mul(residence)
        .div_ceil(accept);
    let lane = usize::try_from(lane).unwrap_or(usize::MAX);
    dispatch_slice
        .map_or(lane, |slice| lane.min(slice))
        .max(MIN_REQUESTS_PER_SHARD)
}

/// Requests one shard's slice of
/// `available_memory_bytes / REQUEST_DISPATCH_SHARE_DIVISOR` pays for at
/// [`REQUEST_DISPATCH_BYTES`] each, or `None` when memory could not be sensed.
#[must_use]
pub fn dispatch_slice_for(available_memory_bytes: Option<u64>, shards: usize) -> Option<usize> {
    let share = available_memory_bytes? / REQUEST_DISPATCH_SHARE_DIVISOR;
    let per_shard = per_unit_share(Some(share), shards, 0) / REQUEST_DISPATCH_BYTES;
    Some(usize::try_from(per_shard).unwrap_or(usize::MAX))
}

/// Requests one shard dispatches at once: its slice of
/// `available_memory_bytes / REQUEST_DISPATCH_SHARE_DIVISOR` at
/// [`REQUEST_DISPATCH_BYTES`] each. Memory that could not be sensed, or a
/// slice that pays for fewer, lands on `floor`.
#[must_use]
pub fn dispatch_permits_for(
    available_memory_bytes: Option<u64>,
    shards: usize,
    floor: usize,
) -> usize {
    dispatch_slice_for(available_memory_bytes, shards)
        .unwrap_or(0)
        .max(floor)
        .max(MIN_REQUESTS_PER_SHARD)
}

/// Threads a process of `shards` shards runs when every runtime tier is on its
/// floor.
///
/// The one figure a process can exceed its cores by: on a machine whose shards
/// claim every core each tier still holds one worker, because a tier with none
/// never advances the work spawned onto it.
#[must_use]
pub fn runtime_thread_floor_total(shards: usize) -> usize {
    shards.saturating_add(3 * MIN_RUNTIME_THREADS_PER_TIER)
}

fn runtime_thread_total(shards: usize, connection: usize, provider: usize, bridge: usize) -> usize {
    shards
        .saturating_add(connection)
        .saturating_add(provider)
        .saturating_add(bridge)
}

/// One unit's slice of a process-wide share, never below `floor`.
///
/// An unknown ceiling lands on the floor rather than on a guess: a process
/// that could not read its own limit is the least entitled to assume a large
/// one. A cache that is too small costs latency an operator can measure, while
/// one that is too large costs an OOM kill that reads as a crash, so the
/// unknown case takes the loss that can be recovered from.
fn per_unit_share(share_bytes: Option<u64>, units: usize, floor: u64) -> u64 {
    let units = u64::try_from(units).unwrap_or(u64::MAX).max(1);
    share_bytes.unwrap_or(0).div_euclid(units).max(floor)
}

/// Turn what the machine reports and what the operator set into the sizing
/// values this process runs with.
///
/// Pure: the same probe and the same overrides give the same table on any
/// host, in any test, in any order. Nothing here reads or writes process
/// state — that is [`install`]'s job alone.
///
/// An operator value outside the range its siblings allow is clamped, and the
/// clamped figure is what the result reports. The result always satisfies
/// [`check`].
#[must_use]
pub fn resolve(probe: &Probe, overrides: &Overrides) -> MachineBounds {
    let shards = probe.shards.max(1);
    let cores_per_shard = probe.cores.map_or(1, |cores| cores / shards).max(1);
    let blocking_lanes = BlockingLanes::for_machine(probe.cores, shards);
    let blocking_lanes_min = blocking_lanes.min();
    let text_writers_per_shard = probe.text_writers_per_shard.max(1);
    let derivation_share_bytes = probe.derivation_share_bytes.unwrap_or(0);

    let requests_per_shard = requests_per_shard_for(
        cores_per_shard,
        probe.wal_flush_latency,
        dispatch_slice_for(probe.available_memory_bytes, shards),
    );

    // Memories the derivation share can hold prepared at once. Zero when
    // memory could not be sensed, which puts every bound derived from it on
    // its floor.
    let affordable =
        usize::try_from(derivation_share_bytes / PER_MEMORY_PREP_BYTES).unwrap_or(usize::MAX);

    let derivation_budget_bytes = derivation_share_bytes
        .max(MIN_DERIVATION_BUDGET_BYTES)
        .max((shards as u64).saturating_mul(2 * PER_MEMORY_PREP_BYTES));
    // A shard's resident bound is bytes: half the derivation budget split
    // across the shards, lowered by the operator's byte ceiling and by the
    // operator's memory ceiling counted at one memory's minimum preparation.
    let sensed_preparation_bytes = (derivation_budget_bytes / 2 / shards as u64)
        .min(overrides.derivation_preparation_bytes.unwrap_or(u64::MAX))
        .max(PER_MEMORY_PREP_BYTES);
    let inflight_memories_ceiling = overrides
        .inflight_memories_ceiling
        .unwrap_or_else(|| {
            usize::try_from(sensed_preparation_bytes / PER_MEMORY_PREP_BYTES).unwrap_or(usize::MAX)
        })
        .max(1);
    let derivation_preparation_bytes = sensed_preparation_bytes
        .min((inflight_memories_ceiling as u64).saturating_mul(PER_MEMORY_PREP_BYTES))
        .max(PER_MEMORY_PREP_BYTES);
    let inflight_memories = usize::try_from(derivation_preparation_bytes / PER_MEMORY_PREP_BYTES)
        .unwrap_or(usize::MAX)
        .max(1);

    // The lane is the limit and the measured floor is a preference, so the
    // ceilings are applied after it: a shard admitting two requests runs a
    // fan-out of four however wide the measurement would prefer. One
    // micro-batch is never wider than the shard's resident bound. At run
    // time a micro-batch is also never wider than its tenant's share of the
    // provider key's adaptive window, which a refusal halves.
    let llm_fanout = overrides
        .llm_fanout
        .unwrap_or_else(|| affordable.max(LLM_FANOUT_FLOOR))
        .max(1)
        .min(LLM_FANOUT_LANES.saturating_mul(requests_per_shard))
        .min(inflight_memories);

    // Cores no shard executor claims. Spent in the order the request path
    // needs them, each tier reserving the floor of every tier behind it, so a
    // tier served first can never leave the one behind it with nothing.
    let headroom = probe.cores.map_or(0, |cores| cores.saturating_sub(shards));
    let conn_worker_threads = headroom
        .saturating_sub(2 * MIN_RUNTIME_THREADS_PER_TIER)
        .clamp(MIN_RUNTIME_THREADS_PER_TIER, MAX_CONN_WORKER_THREADS);
    let provider_worker_threads = headroom
        .saturating_sub(conn_worker_threads + MIN_RUNTIME_THREADS_PER_TIER)
        .clamp(MIN_RUNTIME_THREADS_PER_TIER, MAX_PROVIDER_WORKER_THREADS);
    let bridge_worker_threads = headroom
        .saturating_sub(conn_worker_threads + provider_worker_threads)
        .clamp(MIN_RUNTIME_THREADS_PER_TIER, MAX_BRIDGE_WORKER_THREADS);
    let request_lanes = requests_per_shard.saturating_mul(shards);
    let dispatch_permits_per_shard =
        dispatch_permits_for(probe.available_memory_bytes, shards, requests_per_shard);
    let max_dispatched_requests = dispatch_permits_per_shard.saturating_mul(shards);

    // One warm endpoint transport per request lane: endpoints past the lanes
    // cannot all be serving.
    let provider_transports_max =
        request_lanes.clamp(MIN_PROVIDER_TRANSPORTS, MAX_PROVIDER_TRANSPORTS);
    // A key's window starts at a quarter of the lanes and grows from its
    // callers' demand. One call is held however narrow the lane, because a
    // tenant that may hold none completes no stage.
    let tenant_llm_calls = (request_lanes / TENANT_SHARE_DIVISOR).max(MIN_TENANT_LLM_CALLS);
    let tenant_llm_budget_bytes = derivation_budget_bytes / TENANT_SHARE_DIVISOR as u64;
    // Every call a key holds carries one memory's preparation, admitted
    // against its tenant's byte share, so the share pays for this many.
    let max_requests_in_flight = usize::try_from(tenant_llm_budget_bytes / PER_MEMORY_PREP_BYTES)
        .unwrap_or(usize::MAX)
        .max(tenant_llm_calls);
    let space_records_cache_share_bytes =
        per_unit_share(probe.space_records_cache_share_bytes, shards, 0);
    // The socket an admitted request arrived on is one of `max_connections`,
    // so the reserve holds only what no connection accounts for: the process,
    // every shard's own files, and the idle sockets each pooled provider
    // transport may keep.
    let fd_reserve = FD_RESERVE_PER_PROCESS
        .saturating_add(shards.saturating_mul(FD_RESERVE_PER_SHARD))
        .saturating_add(provider_transports_max.saturating_mul(SOCKETS_PER_PROVIDER_TRANSPORT));
    let fds_after_reserve = probe
        .fd_soft_limit
        .unwrap_or(DEFAULT_FD_SOFT_LIMIT)
        .saturating_sub(fd_reserve);
    let segment_handle_fd_share = fds_after_reserve / SEGMENT_HANDLE_FD_DIVISOR;
    let max_connections = ((fds_after_reserve - segment_handle_fd_share) / CONNECTION_FD_DIVISOR)
        .clamp(MIN_CONNECTIONS, MAX_CONNECTIONS);

    let slot = SlotSizing::solve(
        space_records_cache_share_bytes,
        shards,
        segment_handle_fd_share,
    );
    let shard_count = shards as u64;
    let scan_share = probe.metadata_cache_share_bytes.unwrap_or(0)
        / shard_count
        / STATS_REBUILD_SCAN_CACHE_SHARE_DIVISOR;
    let stats_rebuild_scans_per_shard = (scan_share / MIN_STATS_REBUILD_SCAN_CACHE_BYTES)
        .clamp(1, MAX_STATS_REBUILD_SCANS_PER_SHARD as u64)
        as usize;
    let stats_rebuild_scan_cache_bytes_per_store =
        (scan_share / stats_rebuild_scans_per_shard as u64).clamp(
            MIN_STATS_REBUILD_SCAN_CACHE_BYTES,
            MIN_METADATA_PAGE_CACHE_BYTES,
        );
    let scan_cache_bytes =
        stats_rebuild_scan_cache_bytes_per_store.checked_mul(stats_rebuild_scans_per_shard as u64);
    let publication_cache_bytes = slot.slot_cache_bytes.checked_mul(blocking_lanes_min as u64);
    let slot_records = slot.slot_cache_bytes.checked_mul(slot.max_resident as u64);
    let fixed_metadata = slot_records.and_then(|bytes| {
        bytes
            .checked_add(MIN_METADATA_PAGE_CACHE_BYTES)?
            .checked_add(publication_cache_bytes?)?
            .checked_add(scan_cache_bytes?)
    });
    let process_store_bytes = API_KEYS_CACHE_BYTES.checked_add(ERASURE_RECEIPTS_CACHE_BYTES);
    let metadata_for_namespaces = probe
        .metadata_cache_share_bytes
        .and_then(|share| share.checked_sub(process_store_bytes?))
        .and_then(|bytes| (bytes / shard_count).checked_sub(fixed_metadata?))
        .unwrap_or(0);
    let namespace_bytes = MIN_METADATA_PAGE_CACHE_BYTES
        .checked_add(AIDS_CACHE_BYTES)
        .and_then(|bytes| bytes.checked_add(CREDENTIALS_CACHE_BYTES));
    let space_graph_cache_bytes_per_store =
        (probe.space_graph_cache_share_bytes / shard_count).max(1);
    let llm_page_cache_bytes = per_unit_share(
        probe.llm_cache_share_bytes,
        shards,
        MIN_LLM_PAGE_CACHE_BYTES,
    );
    let text_writer_heap_bytes = per_unit_share(
        probe.text_writer_heap_share_bytes,
        shards.saturating_mul(text_writers_per_shard),
        MIN_TEXT_WRITER_HEAP_BYTES,
    )
    .min(MAX_TEXT_WRITER_HEAP_BYTES);

    let resident_space_bytes =
        slot_charge(slot.slot_cache_bytes, slot.segment_index_bytes_per_slot)
            .checked_add(warm_vector_bytes(warm_vector_rows(slot.slot_cache_bytes)));
    let global_for_namespaces = probe
        .available_memory_bytes
        .filter(|available| *available > 0)
        .map_or(u64::MAX, |available| {
            let fixed_shard_bytes = resident_space_bytes.and_then(|resident_space_bytes| {
                [
                    (MIN_METADATA_PAGE_CACHE_BYTES, 1),
                    (publication_cache_bytes?, 1),
                    (scan_cache_bytes?, 1),
                    (resident_space_bytes, slot.max_resident as u64),
                    (
                        statement_vector_bytes(slot.slot_cache_bytes),
                        slot.max_resident as u64,
                    ),
                    (
                        blocking_lanes_min.clamp(1, MAX_STATEMENT_EMBED_PERMITS) as u64
                            * STATEMENT_EMBED_PERMIT_BYTES,
                        1,
                    ),
                    (space_graph_cache_bytes_per_store, 1),
                    (llm_page_cache_bytes, 1),
                    (text_writer_heap_bytes, text_writers_per_shard as u64),
                ]
                .into_iter()
                .try_fold(0_u64, |sum, (bytes, instances)| {
                    sum.checked_add(bytes.checked_mul(instances)?)
                })
            });
            let process_bytes = [
                derivation_budget_bytes,
                probe.embedding_cache_bytes,
                API_KEYS_CACHE_BYTES,
                ERASURE_RECEIPTS_CACHE_BYTES,
            ]
            .into_iter()
            .try_fold(0_u64, u64::checked_add);
            process_bytes
                .and_then(|bytes| available.checked_sub(bytes))
                .and_then(|remaining| (remaining / shard_count).checked_sub(fixed_shard_bytes?))
                .unwrap_or(0)
        });
    // The boot reservation checks the one-slot minimum and names any class
    // that cannot fit.
    let namespace_headroom = metadata_for_namespaces.min(global_for_namespaces);
    let open_namespace_stores_per_shard = namespace_bytes
        .map_or(1, |bytes| namespace_headroom / bytes)
        .clamp(1, MAX_OPEN_NAMESPACE_STORES_PER_SHARD as u64)
        as usize;
    // The shard metadata store receives the headroom left after reserving namespace slots.
    let shard_metadata_cache_bytes_per_store = namespace_bytes
        .and_then(|bytes| bytes.checked_mul(open_namespace_stores_per_shard as u64))
        .and_then(|bytes| namespace_headroom.checked_sub(bytes))
        .and_then(|bytes| MIN_METADATA_PAGE_CACHE_BYTES.checked_add(bytes))
        .unwrap_or(MIN_METADATA_PAGE_CACHE_BYTES);

    MachineBounds {
        cores: probe.cores,
        available_memory_bytes: probe.available_memory_bytes,
        derivation_share_bytes,
        derivation_budget_bytes,
        derivation_preparation_bytes,
        shards,
        cores_per_shard,
        blocking_lanes_min,
        blocking_lanes_ceiling: blocking_lanes.ceiling(),
        text_writers_per_shard,
        embed_passes_per_shard: blocking_lanes_min,
        wal_flush_latency_us: probe
            .wal_flush_latency
            .map(|latency| u64::try_from(latency.as_micros()).unwrap_or(u64::MAX)),
        requests_per_shard,
        max_requests_in_flight,
        dispatch_permits_per_shard,
        max_dispatched_requests,
        classifier_batch: CLASSIFIER_GEMM_SATURATION.min(llm_fanout),
        llm_fanout,
        inflight_memories,
        inflight_memories_ceiling,
        provider_transports_max,
        tenant_llm_calls,
        tenant_llm_budget_bytes,
        metadata_page_cache_bytes: shard_metadata_cache_bytes_per_store,
        llm_page_cache_bytes,
        namespace_metadata_cache_bytes_per_store: MIN_METADATA_PAGE_CACHE_BYTES,
        shard_metadata_cache_bytes_per_store,
        space_records_cache_bytes_per_store: slot.slot_cache_bytes,
        space_graph_cache_bytes_per_store,
        space_publication_cache_bytes_per_store: slot.slot_cache_bytes,
        stats_rebuild_scans_per_shard,
        stats_rebuild_scan_cache_bytes_per_store,
        aids_cache_bytes_per_store: AIDS_CACHE_BYTES,
        credentials_cache_bytes_per_store: CREDENTIALS_CACHE_BYTES,
        llm_response_cache_bytes_per_store: llm_page_cache_bytes,
        api_keys_cache_bytes_per_store: API_KEYS_CACHE_BYTES,
        erasure_receipts_cache_bytes_per_store: ERASURE_RECEIPTS_CACHE_BYTES,
        open_namespace_stores_per_shard,
        text_writer_heap_bytes,
        space_records_cache_share_bytes,
        fd_soft_limit: probe.fd_soft_limit,
        fd_reserve,
        segment_handle_fd_share,
        max_connections,
        // The connection tier is served first because it is the only one on
        // every request's path; the other two carry work that is a socket wait.
        conn_worker_threads,
        provider_worker_threads,
        bridge_worker_threads,
        runtime_threads_total: runtime_thread_total(
            shards,
            conn_worker_threads,
            provider_worker_threads,
            bridge_worker_threads,
        ),
        blocking_threads_total: shards.saturating_mul(blocking_lanes.ceiling()),
    }
}

/// The cross-bound invariants, over values that depend on the machine.
///
/// Each one is a pair of bounds that cannot be argued separately. [`resolve`]
/// satisfies every one of them for any probe and any overrides, so a violation
/// reaching [`install`] means the resolver and these invariants disagree, and
/// [`install`] refuses rather than letting the process run on a bound that is
/// known to be wrong.
///
/// The one invariant that is not here is the sum of the process-wide memory
/// shares, which is checked at compile time by the server's machine sensor
/// that owns the percentages. The shard pools' blocking lanes are not in this
/// thread tally: a lane exists only while its shard's work queues for one.
pub fn check(bounds: &MachineBounds) -> Result<(), Violation> {
    if bounds.embed_passes_per_shard > bounds.blocking_lanes_min {
        return Err(Violation::EmbedPassesExceedPool {
            passes: bounds.embed_passes_per_shard,
            lanes: bounds.blocking_lanes_min,
        });
    }
    if bounds.classifier_batch > bounds.llm_fanout {
        return Err(Violation::ClassifierBatchExceedsFanout {
            batch: bounds.classifier_batch,
            fanout: bounds.llm_fanout,
        });
    }
    if bounds.llm_fanout > bounds.inflight_memories {
        return Err(Violation::FanoutExceedsInflight {
            fanout: bounds.llm_fanout,
            inflight: bounds.inflight_memories,
        });
    }
    if bounds.llm_fanout > LLM_FANOUT_LANES.saturating_mul(bounds.requests_per_shard) {
        return Err(Violation::FanoutExceedsLane {
            fanout: bounds.llm_fanout,
            lanes: LLM_FANOUT_LANES,
            per_shard: bounds.requests_per_shard,
        });
    }
    if bounds.tenant_llm_calls > bounds.max_requests_in_flight {
        return Err(Violation::StartWindowAboveCeiling {
            start: bounds.tenant_llm_calls,
            ceiling: bounds.max_requests_in_flight,
        });
    }
    if bounds.tenant_llm_budget_bytes.saturating_mul(2) > bounds.derivation_budget_bytes {
        return Err(Violation::TenantBudgetExceedsHalfTheBudget {
            tenant: bounds.tenant_llm_budget_bytes,
            budget: bounds.derivation_budget_bytes,
        });
    }
    let lanes = bounds.requests_per_shard.saturating_mul(bounds.shards);
    let wanted = lanes.min(MAX_PROVIDER_TRANSPORTS);
    if bounds.provider_transports_max < wanted {
        return Err(Violation::TransportsBelowRequestLane {
            transports: bounds.provider_transports_max,
            wanted,
            lanes,
        });
    }
    let tiers = runtime_thread_total(
        bounds.shards,
        bounds.conn_worker_threads,
        bounds.provider_worker_threads,
        bounds.bridge_worker_threads,
    );
    if bounds.runtime_threads_total != tiers {
        return Err(Violation::ThreadTotalDisagreesWithTiers {
            total: bounds.runtime_threads_total,
            tiers,
        });
    }
    if let Some(cores) = bounds.cores {
        let floor_total = runtime_thread_floor_total(bounds.shards);
        // A total past the cores is admitted only while every tier is on its
        // floor, and cores.max(floor_total) is exactly that condition.
        if bounds.runtime_threads_total > cores.max(floor_total) {
            return Err(Violation::ThreadTiersExceedCores {
                total: bounds.runtime_threads_total,
                cores,
                floor_total,
            });
        }
    }
    Ok(())
}

/// Whether the descriptor limit holds every shard at its residency floor.
///
/// Not one of [`check`]'s invariants: [`resolve`] cannot repair a limit the
/// machine imposes, so a table can be consistent and still not fit the
/// process it describes. Startup refuses on this before any shard opens a
/// file.
pub fn check_descriptors(bounds: &MachineBounds) -> Result<(), DescriptorShortfall> {
    let needed = bounds.shards.saturating_mul(MIN_SHARD_SLOT_FDS);
    if bounds.segment_handle_fd_share < needed {
        return Err(DescriptorShortfall {
            fd_soft_limit: bounds.fd_soft_limit.unwrap_or(DEFAULT_FD_SOFT_LIMIT),
            fd_reserve: bounds.fd_reserve,
            segment_handle_fd_share: bounds.segment_handle_fd_share,
            shards: bounds.shards,
            needed,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The per-space owner registry
// ---------------------------------------------------------------------------

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;

/// Readers a space serves beyond the shard's request lane: the extractor's
/// load, the link worker and the entity worker, with one to spare.
const SPACE_BACKGROUND_READERS: usize = 4;

/// The share of one shard's space record budget a single resident space's
/// page cache is sized at, as a divisor.
const SPACE_SLOT_CACHE_DIVISOR: u64 = 64;

/// The smallest page cache a resident space record store runs with.
const MIN_SPACE_SLOT_CACHE_BYTES: u64 = MIB;

/// The largest page cache a resident space record store runs with.
const MAX_SPACE_SLOT_CACHE_BYTES: u64 = 64 * MIB;

/// Bytes a resident space holds beyond its page cache: open table handles,
/// the published read state and its key caches.
const SPACE_SLOT_OVERHEAD_BYTES: u64 = 256 * KIB;

/// Fewest spaces a shard keeps resident. Two lets one space be served while
/// another opens.
const MIN_RESIDENT_SPACES: usize = 2;

/// Most spaces a shard keeps resident, however large its budget. Each holds
/// open files.
const MAX_RESIDENT_SPACES: usize = 1024;

/// Spaces one shard opens from cold at once.
const SPACE_COLD_OPENS: usize = 2;

/// Faulted spaces one shard remembers before it refuses to open more.
const MAX_FAULTED_SPACES: usize = 16;

/// Read payload keys one resident space caches.
const SPACE_READ_KEYS_PER_SLOT: usize = 64;

/// Write payload keys one resident space caches.
const SPACE_WRITE_KEYS_PER_SLOT: usize = 16;

/// The share of a resident space's page cache its segment offset indexes are
/// sized at, as a divisor: a quarter, so between 256 KiB and 16 MiB. The
/// indexes are charged to the slot beside its page cache.
const SEGMENT_INDEX_SLOT_DIVISOR: u64 = 4;

/// Descriptors a resident space's record store holds, outside its segments.
const SLOT_STORE_FDS: usize = 1;

/// Heap bytes one row of a resident space's warm vector index occupies: a
/// `VECTOR_DIM`-lane `f32` vector, a 16-byte key, 16-byte partition and model
/// tags, and a one-byte flag for whether the vector has a direction.
pub const WARM_VECTOR_ROW_BYTES: u64 = (crate::VECTOR_DIM * 4 + 16 + 16 + 16 + 1) as u64;

/// The fewest rows one warm vector index holds: one warming step, so the
/// smallest slot still completes the step it starts.
pub const MIN_WARM_VECTOR_ROWS: usize = 512;

/// Warm vector indexes one resident space holds: its memories and its
/// entities.
const WARM_VECTOR_INDEXES_PER_SLOT: u64 = 2;

/// Divisor that determines the statement vector budget from the slot cache.
pub const STATEMENT_VECTOR_SLOT_DIVISOR: u64 = 2;

/// Minimum row limit for a resident statement vector set.
pub const MIN_STATEMENT_VECTOR_ROWS: usize = 512;

/// Maximum row limit for a resident statement vector set.
pub const MAX_STATEMENT_VECTOR_ROWS: usize = 65_536;

/// Maximum concurrent statement embedding permits per shard.
pub const MAX_STATEMENT_EMBED_PERMITS: usize = 4;

/// Maximum statement vectors held per embedding record.
pub const MAX_STATEMENT_VECTORS_PER_RECORD: usize = 16;

/// Maximum text bytes held per statement in an embedding record.
pub const STATEMENT_EMBED_TEXT_MAX_BYTES: u64 = 8_192;

/// Maximum bytes charged to one in-flight statement embedding permit.
pub const STATEMENT_EMBED_PERMIT_BYTES: u64 = MAX_STATEMENT_VECTORS_PER_RECORD as u64
    * (STATEMENT_EMBED_TEXT_MAX_BYTES + 2 * crate::VECTOR_DIM as u64 * 4 + 64);

/// Per-shard limits for in-flight statement embeddings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatementVectorBounds {
    permits: NonZeroUsize,
}

impl StatementVectorBounds {
    /// Resolves the per-shard permit count from the blocking lanes a shard
    /// always keeps.
    #[must_use]
    pub fn for_machine(machine: &MachineBounds) -> Self {
        Self {
            permits: nonzero_usize(
                machine
                    .blocking_lanes_min
                    .clamp(1, MAX_STATEMENT_EMBED_PERMITS) as u64,
            ),
        }
    }

    /// Concurrent statement embedding permits per shard.
    #[must_use]
    pub fn permits(&self) -> NonZeroUsize {
        self.permits
    }

    /// Bytes charged to the shard's in-flight statement embedding window.
    #[must_use]
    pub fn window_bytes(&self) -> u64 {
        self.permits.get() as u64 * STATEMENT_EMBED_PERMIT_BYTES
    }
}

/// The fewest segment handles one resident space holds. With none, every
/// frame read reopens its segment.
const MIN_SEGMENT_HANDLES_PER_SLOT: usize = 1;

/// The most segment handles one resident space holds, however few spaces
/// share the descriptor budget.
const MAX_SEGMENT_HANDLES_PER_SLOT: usize = 64;

/// Descriptors one shard holds with its residency and every slot's handles
/// at their floors. [`check_descriptors`] refuses a share below this per
/// shard.
const MIN_SHARD_SLOT_FDS: usize =
    MIN_RESIDENT_SPACES * (SLOT_STORE_FDS + MIN_SEGMENT_HANDLES_PER_SLOT);

/// A table [`check_descriptors`] admits leaves at least
/// `SEGMENT_HANDLE_FD_DIVISOR × MIN_SHARD_SLOT_FDS` descriptors after the
/// reserve, so the connection floor is paid for by the limit and the reserve,
/// the segment-handle share and the connections together stay within it.
const _: () = assert!(
    (SEGMENT_HANDLE_FD_DIVISOR * MIN_SHARD_SLOT_FDS - MIN_SHARD_SLOT_FDS) / CONNECTION_FD_DIVISOR
        >= MIN_CONNECTIONS,
    "an admitted descriptor limit must pay for the connection floor"
);

const _: () = assert!(
    MIN_SPACE_SLOT_CACHE_BYTES / SEGMENT_INDEX_SLOT_DIVISOR > 0,
    "the smallest slot must still index a segment"
);

/// What one shard's per-space owner registry may hold and queue.
///
/// Derived from the shard's request lane and its slice of the space record
/// cache share by [`space_registry_bounds`], and nowhere else. Every value is
/// at or above its floor, so a registry built from it always admits a space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SpaceRegistryBounds {
    read_capacity: usize,
    slot_cache_bytes: u64,
    max_resident: usize,
    cold_opens: usize,
    open_waiters: usize,
    max_faulted: usize,
    read_keys_per_slot: usize,
    write_keys_per_slot: usize,
    segment_handles_per_slot: usize,
    segment_index_bytes_per_slot: u64,
}

impl SpaceRegistryBounds {
    /// Concurrent readers one space admits: every request the shard can
    /// dispatch plus the background readers, so a foreground read never finds
    /// the space at capacity.
    #[must_use]
    pub fn read_capacity(&self) -> usize {
        self.read_capacity
    }

    /// Bytes of page cache one resident space record store runs with.
    #[must_use]
    pub fn slot_cache_bytes(&self) -> u64 {
        self.slot_cache_bytes
    }

    /// Bytes one resident space is charged against the shard's budget: its
    /// page cache, its segment offset indexes and its per-store state.
    #[must_use]
    pub fn slot_charge_bytes(&self) -> u64 {
        slot_charge(self.slot_cache_bytes, self.segment_index_bytes_per_slot)
    }

    /// Segment file descriptors one resident space may hold open. Never zero.
    #[must_use]
    pub fn segment_handles_per_slot(&self) -> usize {
        self.segment_handles_per_slot
    }

    /// Bytes one resident space's segment offset indexes may occupy, inside
    /// its slot charge. A segment whose index would pass it is read without
    /// an index. Never zero.
    #[must_use]
    pub fn segment_index_bytes_per_slot(&self) -> u64 {
        self.segment_index_bytes_per_slot
    }

    /// Descriptors one resident space is charged: its record store plus its
    /// segment handles. Every shard's resident spaces together stay inside
    /// [`MachineBounds::segment_handle_fd_share`] on any table
    /// [`check_descriptors`] accepts.
    #[must_use]
    pub fn slot_fds(&self) -> usize {
        SLOT_STORE_FDS + self.segment_handles_per_slot
    }

    /// Spaces one shard keeps resident at once.
    #[must_use]
    pub fn max_resident(&self) -> usize {
        self.max_resident
    }

    /// Spaces one shard opens from cold at once.
    #[must_use]
    pub fn cold_opens(&self) -> usize {
        self.cold_opens
    }

    /// Requests that may wait for a cold open to finish: every request the
    /// shard dispatches.
    #[must_use]
    pub fn open_waiters(&self) -> usize {
        self.open_waiters
    }

    /// Faulted spaces one shard remembers.
    #[must_use]
    pub fn max_faulted(&self) -> usize {
        self.max_faulted
    }

    /// Read payload keys one resident space caches.
    #[must_use]
    pub fn read_keys_per_slot(&self) -> usize {
        self.read_keys_per_slot
    }

    /// Write payload keys one resident space caches.
    #[must_use]
    pub fn write_keys_per_slot(&self) -> usize {
        self.write_keys_per_slot
    }

    /// What each resident space's record store opens with.
    #[must_use]
    pub fn slot_store(&self) -> SlotStoreBounds {
        SlotStoreBounds {
            page_cache_bytes: nonzero_usize(self.slot_cache_bytes),
            segment_handles: NonZeroUsize::new(self.segment_handles_per_slot)
                .unwrap_or(NonZeroUsize::MIN),
            segment_index_bytes: nonzero_usize(self.segment_index_bytes_per_slot),
            read_keys: NonZeroUsize::new(self.read_keys_per_slot).unwrap_or(NonZeroUsize::MIN),
            warm_vector_rows: warm_vector_rows(self.slot_cache_bytes),
            statement_vector_bytes: statement_vector_bytes(self.slot_cache_bytes),
        }
    }

    /// Entries the registry's map holds at most: resident spaces, spaces
    /// opening, requests waiting on an open, and faulted spaces.
    #[must_use]
    pub fn map_entries(&self) -> usize {
        self.max_resident
            .saturating_add(self.cold_opens)
            .saturating_add(self.open_waiters)
            .saturating_add(self.max_faulted)
    }
}

/// What one resident space's record store opens with: its page cache, the
/// segment descriptors it may hold open, the bytes its segment offset indexes
/// may occupy, and the read payload keys it caches. Every value is nonzero.
///
/// Built once from resolved bounds by [`SpaceRegistryBounds::slot_store`] or
/// [`SlotStoreBounds::for_machine`] and handed to the store that opens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotStoreBounds {
    page_cache_bytes: NonZeroUsize,
    segment_handles: NonZeroUsize,
    segment_index_bytes: NonZeroUsize,
    read_keys: NonZeroUsize,
    warm_vector_rows: NonZeroUsize,
    statement_vector_bytes: u64,
}

impl SlotStoreBounds {
    /// The per-space store bounds every shard of `machine` opens with. They
    /// do not depend on a shard's request lane.
    #[must_use]
    pub fn for_machine(machine: &MachineBounds) -> Self {
        space_registry_bounds(machine, 0).slot_store()
    }

    /// The same segment and key bounds over a page cache of `bytes`.
    #[must_use]
    pub fn with_page_cache_bytes(self, bytes: NonZeroUsize) -> Self {
        Self {
            page_cache_bytes: bytes,
            ..self
        }
    }

    /// Bytes of page cache the record store opens with.
    #[must_use]
    pub fn page_cache_bytes(&self) -> NonZeroUsize {
        self.page_cache_bytes
    }

    /// Segment file descriptors the space holds open at most.
    #[must_use]
    pub fn segment_handles(&self) -> NonZeroUsize {
        self.segment_handles
    }

    /// Bytes the space's segment offset indexes occupy at most. A segment
    /// whose index would pass it is read without an index.
    #[must_use]
    pub fn segment_index_bytes(&self) -> NonZeroUsize {
        self.segment_index_bytes
    }

    /// Read payload keys the space caches.
    #[must_use]
    pub fn read_keys(&self) -> NonZeroUsize {
        self.read_keys
    }

    /// Rows each of the space's warm vector indexes holds at most. A space
    /// with more vectors than this is served without a warm index.
    #[must_use]
    pub fn warm_vector_rows(&self) -> NonZeroUsize {
        self.warm_vector_rows
    }

    /// Heap bytes the space's warm vector indexes occupy at most.
    #[must_use]
    pub fn warm_vector_bytes(&self) -> u64 {
        warm_vector_bytes(self.warm_vector_rows)
    }

    /// Bytes budgeted for the space's resident statement vectors.
    #[must_use]
    pub fn statement_vector_bytes(&self) -> u64 {
        self.statement_vector_bytes
    }

    /// Row limit for the space's statement vectors at the given width.
    #[must_use]
    pub fn statement_vector_rows(&self, width: u16) -> NonZeroUsize {
        statement_vector_rows(self.statement_vector_bytes, width)
    }
}

fn warm_vector_bytes(rows: NonZeroUsize) -> u64 {
    WARM_VECTOR_INDEXES_PER_SLOT
        .saturating_mul(rows.get() as u64)
        .saturating_mul(WARM_VECTOR_ROW_BYTES)
}

/// Rows per warm vector index for a slot whose page cache is
/// `slot_cache_bytes`: both indexes together fit one page cache's worth, and
/// each holds at least [`MIN_WARM_VECTOR_ROWS`]. The page cache is bounded,
/// so the rows are too.
fn warm_vector_rows(slot_cache_bytes: u64) -> NonZeroUsize {
    let rows = slot_cache_bytes / WARM_VECTOR_INDEXES_PER_SLOT / WARM_VECTOR_ROW_BYTES;
    let rows = usize::try_from(rows)
        .unwrap_or(usize::MAX)
        .max(MIN_WARM_VECTOR_ROWS);
    NonZeroUsize::new(rows).unwrap_or(NonZeroUsize::MIN)
}

/// Control bytes reserved after the last bucket of a statement vector index.
pub const STATEMENT_VECTOR_INDEX_PADDING: usize = 16;

/// Heap bytes for the statement vector index's buckets and control bytes.
pub fn statement_vector_index_bytes(buckets: usize) -> usize {
    if buckets == 0 {
        return 0;
    }
    buckets * (std::mem::size_of::<(crate::StatementId, u32)>() + 1)
        + STATEMENT_VECTOR_INDEX_PADDING
}

fn statement_vector_allocation(rows: usize, width: u16) -> u64 {
    let buckets = (rows * 8).div_ceil(7).next_power_of_two();
    let row_bytes = u64::from(width)
        + std::mem::size_of::<f32>() as u64
        + std::mem::size_of::<crate::StatementId>() as u64;
    rows as u64 * row_bytes + statement_vector_index_bytes(buckets) as u64
}

/// Bytes budgeted for resident statement vectors in one slot.
#[must_use]
pub fn statement_vector_bytes(slot_cache_bytes: u64) -> u64 {
    slot_cache_bytes / STATEMENT_VECTOR_SLOT_DIVISOR
}

/// Statement vector row limit for the budget and quantized width.
#[must_use]
pub fn statement_vector_rows(bytes: u64, width: u16) -> NonZeroUsize {
    let mut low = MIN_STATEMENT_VECTOR_ROWS;
    let mut high = MAX_STATEMENT_VECTOR_ROWS;
    while low < high {
        let rows = low + (high - low).div_ceil(2);
        if statement_vector_allocation(rows, width) <= bytes {
            low = rows;
        } else {
            high = rows - 1;
        }
    }
    NonZeroUsize::new(low).unwrap_or(NonZeroUsize::MIN)
}

impl Default for SlotStoreBounds {
    /// What an unsensed, unconfigured process opens each space with.
    fn default() -> Self {
        Self::for_machine(&MachineBounds::default())
    }
}

fn nonzero_usize(value: u64) -> NonZeroUsize {
    NonZeroUsize::new(usize::try_from(value).unwrap_or(usize::MAX)).unwrap_or(NonZeroUsize::MIN)
}

fn slot_charge(slot_cache_bytes: u64, segment_index_bytes: u64) -> u64 {
    slot_cache_bytes
        .saturating_add(segment_index_bytes)
        .saturating_add(SPACE_SLOT_OVERHEAD_BYTES)
}

/// What one resident space holds, and how many a shard keeps, from the
/// shard's space record budget and the shard count.
struct SlotSizing {
    slot_cache_bytes: u64,
    segment_index_bytes_per_slot: u64,
    segment_handles_per_slot: usize,
    max_resident: usize,
}

impl SlotSizing {
    /// Memory first: the page cache is a sixty-fourth of `share`, between
    /// 1 MiB and 64 MiB, the segment indexes a quarter of that, and the shard
    /// keeps as many spaces as `share` pays for at that charge, between 2 and
    /// 1024.
    ///
    /// Then descriptors: `shards × max_resident × slot_fds` stays within
    /// `fd_share`. Each shard's slice is divided among its resident spaces,
    /// one descriptor for the record store and the rest as segment handles, at
    /// least one and at most 64. When one handle per space does not fit, the
    /// shard keeps fewer spaces resident. A share too small for two spaces per
    /// shard is refused at startup by [`check_descriptors`].
    fn solve(share: u64, shards: usize, fd_share: usize) -> Self {
        let slot_cache_bytes = (share / SPACE_SLOT_CACHE_DIVISOR)
            .clamp(MIN_SPACE_SLOT_CACHE_BYTES, MAX_SPACE_SLOT_CACHE_BYTES);
        let segment_index_bytes_per_slot = slot_cache_bytes / SEGMENT_INDEX_SLOT_DIVISOR;
        let affordable = share / slot_charge(slot_cache_bytes, segment_index_bytes_per_slot);
        let memory_resident = usize::try_from(affordable).unwrap_or(usize::MAX);

        let shard_fds = fd_share / shards.max(1);
        let descriptor_resident = shard_fds / (SLOT_STORE_FDS + MIN_SEGMENT_HANDLES_PER_SLOT);
        let max_resident = memory_resident
            .min(descriptor_resident)
            .clamp(MIN_RESIDENT_SPACES, MAX_RESIDENT_SPACES);
        let segment_handles_per_slot = (shard_fds / max_resident)
            .saturating_sub(SLOT_STORE_FDS)
            .clamp(MIN_SEGMENT_HANDLES_PER_SLOT, MAX_SEGMENT_HANDLES_PER_SLOT);
        Self {
            slot_cache_bytes,
            segment_index_bytes_per_slot,
            segment_handles_per_slot,
            max_resident,
        }
    }
}

/// Size one shard's per-space owner registry.
///
/// `requests_in_flight` is the number of requests the shard dispatches at
/// once. The space record budget is the shard's slice of
/// [`MachineBounds::space_records_cache_share_bytes`], and the shard count is
/// [`MachineBounds::shards`]. Each resident space's page cache is a
/// sixty-fourth of the budget, between 1 MiB and 64 MiB, and its segment
/// indexes a quarter of that; the shard keeps as many spaces resident as the
/// budget pays for, between 2 and 1024, and no more than its slice of
/// [`MachineBounds::segment_handle_fd_share`] holds at
/// [`SpaceRegistryBounds::slot_fds`] each.
#[must_use]
pub fn space_registry_bounds(
    machine: &MachineBounds,
    requests_in_flight: usize,
) -> SpaceRegistryBounds {
    let slot = SlotSizing::solve(
        machine.space_records_cache_share_bytes,
        machine.shards,
        machine.segment_handle_fd_share,
    );
    let max_resident = slot.max_resident;
    SpaceRegistryBounds {
        read_capacity: requests_in_flight.saturating_add(SPACE_BACKGROUND_READERS),
        slot_cache_bytes: slot.slot_cache_bytes,
        max_resident,
        cold_opens: SPACE_COLD_OPENS,
        open_waiters: requests_in_flight.max(1),
        max_faulted: MAX_FAULTED_SPACES,
        read_keys_per_slot: SPACE_READ_KEYS_PER_SLOT,
        write_keys_per_slot: SPACE_WRITE_KEYS_PER_SLOT,
        segment_handles_per_slot: slot.segment_handles_per_slot,
        segment_index_bytes_per_slot: slot.segment_index_bytes_per_slot,
    }
}

// ---------------------------------------------------------------------------
// The process-wide value
// ---------------------------------------------------------------------------

static BOUNDS: OnceLock<MachineBounds> = OnceLock::new();

/// Install the sizing values this process runs with. First call wins.
///
/// Must run before any shard opens a file: every consumer reads the table
/// once, and a shard that read a different request lane would admit a
/// different number of requests than the process reports.
/// Returns whether this call was the one that installed the table, so a caller
/// that lost can log that its figures are not in force.
///
/// Refuses a table that fails [`check`]: a consumer reads its bound once, so a
/// known-inconsistent bound cannot be repaired while the process runs, and a
/// process that served writes against one would do so at a width the write
/// path was measured to fail at. The refusal lands before any shard has opened
/// a file, so nothing is half-initialised and no data is at risk.
///
/// # Panics
///
/// If `bounds` fails [`check`]. [`resolve`] satisfies every invariant for
/// every input, so this is reachable only from a table built by hand.
pub fn install(bounds: MachineBounds) -> bool {
    if let Err(violation) = check(&bounds) {
        panic!("refusing to start on inconsistent machine bounds: {violation}");
    }
    BOUNDS.set(bounds).is_ok()
}

/// The sizing values in force.
///
/// Fixed on first read for the life of the process: a bound that changed
/// underneath its consumers would stop describing what the process admits.
/// A process that never installed — a test, a benchmark, an offline tool —
/// reads [`MachineBounds::default`].
#[must_use]
pub fn active() -> &'static MachineBounds {
    BOUNDS.get_or_init(MachineBounds::default)
}

/// A shard checkpointing at the derived interval restarts within its boot
/// replay budget: the threshold's bytes plus one poll's worth of appends replay
/// in no more than the budget at the throughput the boots measured.
#[cfg(test)]
#[test]
fn checkpoint_interval_keeps_replay_under_the_boot_budget() {
    use std::time::Duration;

    let boots = [
        (3 * 1024 * 1024 * 1024_u64, Duration::from_millis(2_400)),
        (512 * 1024 * 1024, Duration::from_millis(700)),
        (64 * 1024 * 1024, Duration::from_millis(40)),
    ];
    let rate = boots[1..].iter().fold(
        ReplayRate::measured(boots[0].0, boots[0].1).unwrap(),
        |r, b| r.with_sample(b.0, b.1),
    );
    let floor = rate.floor_bytes_per_sec();
    assert!(floor > 0.0 && floor <= rate.mean_bytes_per_sec());

    for budget in [
        DEFAULT_BOOT_REPLAY_BUDGET,
        Duration::from_millis(1),
        Duration::from_secs(60),
    ] {
        let interval = checkpoint_interval(floor, budget, CheckpointOverrun::NONE);
        let worst_replay = interval.wal_bytes() as f64 / floor + interval.poll().as_secs_f64();
        assert!(
            worst_replay <= budget.as_secs_f64() * (1.0 + 1e-12),
            "a {budget:?} budget replays {worst_replay} s at the floor"
        );
        assert!(interval.wal_bytes() > 1);
        assert!(!interval.is_due(interval.wal_bytes() - 1));
        assert!(interval.is_due(interval.wal_bytes()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// These mirror the shares the server's machine sensor hands this module,
    /// so a probe can be written from a machine size.
    fn probe(memory_bytes: u64, cores: usize, shards: usize) -> Probe {
        Probe {
            cores: Some(cores),
            available_memory_bytes: Some(memory_bytes),
            derivation_share_bytes: Some(memory_bytes / 10),
            metadata_cache_share_bytes: Some(memory_bytes / 100 * 15),
            llm_cache_share_bytes: Some(memory_bytes / 100 * 5),
            text_writer_heap_share_bytes: Some(memory_bytes / 10),
            space_records_cache_share_bytes: Some(memory_bytes / 100 * 10),
            space_graph_cache_share_bytes: 0,
            embedding_cache_bytes: 0,
            fd_soft_limit: Some(DEFAULT_FD_SOFT_LIMIT),
            wal_flush_latency: Some(MEASURED_WAL_FLUSH),
            shards,
            text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
        }
    }

    /// The mean in-process `fdatasync` time measured at one shard on the
    /// write-throughput harness; reference probes pin it so their tables
    /// compare like with like.
    const MEASURED_WAL_FLUSH: Duration = Duration::from_micros(330);

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn statement_vector_rows_clamp_to_bounds() {
        for width in [64, 256, 1024] {
            let bytes = statement_vector_bytes(8 * MIB);
            assert_eq!(bytes, 4 * MIB);
            let rows = statement_vector_rows(bytes, width).get();
            assert!(statement_vector_allocation(rows, width) <= bytes);
            assert!(statement_vector_allocation(rows + 1, width) > bytes);

            let before_jump = 1024 * 7 / 8;
            let jump_budget = statement_vector_allocation(before_jump + 1, width);
            assert_eq!(
                statement_vector_rows(jump_budget - 1, width).get(),
                before_jump
            );
            assert_eq!(
                statement_vector_rows(jump_budget, width).get(),
                before_jump + 1
            );
            assert_eq!(
                statement_vector_rows(0, width).get(),
                MIN_STATEMENT_VECTOR_ROWS
            );
            assert_eq!(
                statement_vector_rows(u64::MAX, width).get(),
                MAX_STATEMENT_VECTOR_ROWS
            );
        }
        assert_eq!(statement_vector_bytes(u64::MAX), u64::MAX / 2);
    }

    #[test]
    fn statement_vector_headroom_at_four_shares() {
        for share in [GIB, 2 * GIB, 4 * GIB, 8 * GIB] {
            let mut input = probe(share * 8, 2, 1);
            input.space_records_cache_share_bytes = Some(share);
            input.metadata_cache_share_bytes = Some(share * 8);
            let machine = resolve(&input, &Overrides::default());
            let slot = space_registry_bounds(&machine, machine.requests_per_shard);
            let old_fixed = MIN_METADATA_PAGE_CACHE_BYTES
                + slot.slot_cache_bytes() * machine.blocking_lanes_min as u64
                + machine.stats_rebuild_scan_cache_bytes_per_store
                    * machine.stats_rebuild_scans_per_shard as u64
                + (slot.slot_charge_bytes() + slot.slot_store().warm_vector_bytes())
                    * slot.max_resident() as u64
                + machine.space_graph_cache_bytes_per_store
                + machine.llm_page_cache_bytes
                + machine.text_writer_heap_bytes * machine.text_writers_per_shard as u64;
            let available = share * 8
                - machine.derivation_budget_bytes
                - input.embedding_cache_bytes
                - API_KEYS_CACHE_BYTES
                - ERASURE_RECEIPTS_CACHE_BYTES;
            let old_headroom = available.checked_sub(old_fixed).unwrap();
            let charge = slot.slot_store().statement_vector_bytes() * slot.max_resident() as u64
                + StatementVectorBounds::for_machine(&machine).window_bytes();
            let metadata_headroom = share * 8
                - API_KEYS_CACHE_BYTES
                - ERASURE_RECEIPTS_CACHE_BYTES
                - MIN_METADATA_PAGE_CACHE_BYTES
                - slot.slot_cache_bytes()
                    * (slot.max_resident() + machine.blocking_lanes_min) as u64
                - machine.stats_rebuild_scan_cache_bytes_per_store
                    * machine.stats_rebuild_scans_per_shard as u64;
            assert!(metadata_headroom >= old_headroom, "share {share}");
            let new_headroom = machine.shard_metadata_cache_bytes_per_store
                - MIN_METADATA_PAGE_CACHE_BYTES
                + machine.open_namespace_stores_per_shard as u64
                    * (MIN_METADATA_PAGE_CACHE_BYTES + AIDS_CACHE_BYTES + CREDENTIALS_CACHE_BYTES);
            assert!(new_headroom > 0, "share {share}");
            assert_eq!(old_headroom - new_headroom, charge, "share {share}");
        }
    }

    #[test]
    fn the_space_graph_share_is_granted_once() {
        let overrides = Overrides::default();
        let namespace_room = |machine: &MachineBounds| {
            machine.shard_metadata_cache_bytes_per_store - MIN_METADATA_PAGE_CACHE_BYTES
                + machine.open_namespace_stores_per_shard as u64
                    * (MIN_METADATA_PAGE_CACHE_BYTES + AIDS_CACHE_BYTES + CREDENTIALS_CACHE_BYTES)
        };
        for shards in [1, 2, 8, 16] {
            let count = shards as u64;
            let available = 8 * GIB * count;
            let share = 64 * MIB * count + count - 1;
            let input = Probe {
                // The global ceiling determines namespace room for both grants.
                metadata_cache_share_bytes: Some(available),
                space_graph_cache_share_bytes: share,
                ..probe(available, 2, shards)
            };

            for share in [0, count - 1, count, share] {
                let machine = resolve(
                    &Probe {
                        space_graph_cache_share_bytes: share,
                        ..input
                    },
                    &overrides,
                );
                let grant = machine.space_graph_cache_bytes_per_store;
                assert_eq!(
                    grant,
                    (share / count).max(1),
                    "{share} bytes, {shards} shards"
                );
                assert!(grant * count <= share.max(count));
            }

            let before = resolve(&input, &overrides);
            let delta = MIB;
            let after = resolve(
                &Probe {
                    space_graph_cache_share_bytes: share + delta * count,
                    ..input
                },
                &overrides,
            );
            assert_eq!(
                namespace_room(&before),
                namespace_room(&after) + delta,
                "{shards} shards"
            );
        }
    }

    #[test]
    fn a_small_container_and_a_large_host_resolve_to_different_tables() {
        let small = resolve(&probe(512 * MIB, 2, 1), &Overrides::default());
        let large = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        assert_ne!(
            small, large,
            "a 512 MiB two-core box and a 24 GiB ten-core box must not run the \
             same table"
        );
        assert_eq!(small.cores_per_shard, 2);
        assert_eq!(large.cores_per_shard, 1);
        assert_eq!(small.max_requests_in_flight, 204);
        assert_eq!(large.max_requests_in_flight, 9830);
    }

    /// A provider call holds no write lane, so a key's ceiling is what its
    /// tenant's byte share pays for, and a slower WAL device, which widens the
    /// request lane, moves the starting window but never the ceiling.
    #[test]
    fn a_provider_keys_ceiling_is_its_tenant_byte_share_not_the_request_lane() {
        for (memory, cores, shards) in [
            (512 * MIB, 2usize, 1usize),
            (8 * GIB, 4, 1),
            (16 * GIB, 8, 4),
            (24 * GIB, 10, 9),
        ] {
            let b = resolve(&probe(memory, cores, shards), &Overrides::default());
            let paid = usize::try_from(b.tenant_llm_budget_bytes / PER_MEMORY_PREP_BYTES).unwrap();
            assert_eq!(b.max_requests_in_flight, paid.max(b.tenant_llm_calls));
            assert!(
                b.max_requests_in_flight > b.requests_per_shard * b.shards,
                "the ceiling {} is not the {} request lanes",
                b.max_requests_in_flight,
                b.requests_per_shard * b.shards
            );
            check(&b).expect("the provider ceiling resolves consistently");
        }
        let base = resolve(&probe(16 * GIB, 8, 4), &Overrides::default());
        let wide = resolve(
            &Probe {
                wal_flush_latency: Some(MEASURED_WAL_FLUSH * 4),
                ..probe(16 * GIB, 8, 4)
            },
            &Overrides::default(),
        );
        assert!(wide.tenant_llm_calls > base.tenant_llm_calls);
        assert_eq!(wide.max_requests_in_flight, base.max_requests_in_flight);
    }

    /// Many shards start a key's window wide, and the ceiling never falls
    /// below that start however small the byte share.
    #[test]
    fn the_provider_ceiling_never_falls_below_the_starting_window() {
        let b = resolve(
            &Probe {
                derivation_share_bytes: Some(0),
                ..probe(8 * GIB, 64, 64)
            },
            &Overrides::default(),
        );
        assert!(b.tenant_llm_budget_bytes / PER_MEMORY_PREP_BYTES < b.tenant_llm_calls as u64);
        assert_eq!(b.max_requests_in_flight, b.tenant_llm_calls);
        check(&b).expect("a start at the ceiling resolves consistently");
    }

    #[test]
    fn one_core_and_one_shard_still_amortises_the_forward_pass() {
        // A batched pass is one larger matmul, not one per core, so the
        // amortisation the backbone gives back does not depend on having
        // cores to spare.
        let bounds = resolve(&probe(512 * MIB, 1, 1), &Overrides::default());
        assert_eq!(bounds.cores_per_shard, 1);
        assert_eq!(bounds.classifier_batch, CLASSIFIER_GEMM_SATURATION);
        assert!(
            bounds.llm_fanout >= 1,
            "derivation must still make progress"
        );
        check(&bounds).expect("the degenerate machine resolves consistently");
    }

    /// The shipped shard count is one per core less one, so on every machine
    /// with three cores or more a shard may claim exactly one core. A pass
    /// width read off that number would be 1 on every real deployment and
    /// would discard the four-to-five-fold amortisation the backbone was
    /// measured to give back.
    #[test]
    fn the_forward_pass_width_does_not_follow_the_cores_a_shard_claims() {
        for (cores, shards) in [(4usize, 3usize), (10, 9), (128, 127)] {
            let bounds = resolve(&probe(8 * GIB, cores, shards), &Overrides::default());
            assert_eq!(bounds.cores_per_shard, 1);
            assert_eq!(
                bounds.classifier_batch, CLASSIFIER_GEMM_SATURATION,
                "{cores} cores over {shards} shards must still batch the pass"
            );
        }
    }

    #[test]
    fn a_machine_that_reports_nothing_lands_on_every_floor() {
        let bounds = resolve(
            &Probe {
                cores: None,
                available_memory_bytes: None,
                derivation_share_bytes: None,
                metadata_cache_share_bytes: None,
                llm_cache_share_bytes: None,
                text_writer_heap_share_bytes: None,
                space_records_cache_share_bytes: None,
                space_graph_cache_share_bytes: 0,
                embedding_cache_bytes: 0,
                fd_soft_limit: None,
                wal_flush_latency: None,
                shards: 1,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(bounds.cores_per_shard, 1);
        assert_eq!(bounds.derivation_share_bytes, 0);
        assert_eq!(bounds.requests_per_shard, MIN_REQUESTS_PER_SHARD);
        assert_eq!(
            bounds.llm_fanout,
            LLM_FANOUT_FLOOR.min(LLM_FANOUT_LANES * MIN_REQUESTS_PER_SHARD),
            "an unsensed machine runs the fan-out its narrowest lane admits"
        );
        assert_eq!(
            bounds.inflight_memories as u64,
            bounds.derivation_preparation_bytes / PER_MEMORY_PREP_BYTES,
            "an unsensed machine holds what the floor derivation budget pays for"
        );
        assert!(bounds.inflight_memories >= bounds.llm_fanout);
        check(&bounds).expect("an unsensed machine resolves consistently");
    }

    #[test]
    fn more_shards_than_cores_still_runs_the_pipeline() {
        // A classifier batch of zero would admit no memory at all.
        let bounds = resolve(&probe(8 * GIB, 2, 9), &Overrides::default());
        assert_eq!(bounds.cores_per_shard, 1);
        assert!(bounds.classifier_batch >= 1);
        check(&bounds).expect("an oversubscribed machine resolves consistently");
    }

    #[test]
    fn zero_shards_is_read_as_the_one_shard_that_must_exist() {
        let bounds = resolve(&probe(8 * GIB, 4, 0), &Overrides::default());
        assert_eq!(bounds.shards, 1);
        assert_eq!(bounds.cores_per_shard, 4);
        assert_eq!(
            bounds.tenant_llm_calls,
            bounds.requests_per_shard / TENANT_SHARE_DIVISOR
        );
    }

    #[test]
    fn resolving_touches_no_process_state() {
        // Two probes resolved in the opposite order give the same two tables:
        // nothing either call installed can decide the other's answer.
        let a = resolve(&probe(512 * MIB, 2, 1), &Overrides::default());
        let b = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        let b_again = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        let a_again = resolve(&probe(512 * MIB, 2, 1), &Overrides::default());
        assert_eq!(a, a_again);
        assert_eq!(b, b_again);
    }

    // -----------------------------------------------------------------
    // The measurement table
    // -----------------------------------------------------------------

    #[test]
    fn the_reference_lane_reproduces_the_measured_good_fanout() {
        // The table on LLM_FANOUT_FLOOR measures 8 at 20/min, 32 at 40/min,
        // and 503s at 128. On four cores at the measured flush the resolved
        // fan-out must sit near the 32 point and nowhere near 128.
        let bounds = resolve(&probe(8 * GIB, 4, 1), &Overrides::default());
        assert_eq!(bounds.requests_per_shard, 13);
        assert_eq!(bounds.llm_fanout, 26);
        assert!(
            bounds.llm_fanout > LLM_FANOUT_FLOOR,
            "the resolved fan-out must beat the measured 20/min width"
        );
        assert!(
            bounds.llm_fanout * 4 <= 128,
            "the resolved fan-out must stay a factor of four below the width \
             that returned 503"
        );
    }

    #[test]
    fn the_classifier_batch_never_passes_the_gemm_saturation_point() {
        // A batched pass over eight memories costs what one costs alone;
        // past that the pass pays for padding. However many cores a shard
        // claims, the batch stops at the saturation point.
        let bounds = resolve(&probe(24 * GIB, 128, 1), &Overrides::default());
        assert_eq!(bounds.cores_per_shard, 128);
        assert!(bounds.llm_fanout > CLASSIFIER_GEMM_SATURATION);
        assert_eq!(bounds.classifier_batch, CLASSIFIER_GEMM_SATURATION);
    }

    /// A narrowed fan-out narrows the pass with it: a pass cannot carry
    /// memories the micro-batch does not contain.
    #[test]
    fn a_narrow_micro_batch_narrows_the_forward_pass() {
        let bounds = resolve(
            &probe(24 * GIB, 10, 1),
            &Overrides {
                llm_fanout: Some(3),
                ..Overrides::default()
            },
        );
        assert_eq!(bounds.llm_fanout, 3);
        assert_eq!(bounds.classifier_batch, 3);
        check(&bounds).expect("a narrowed pass resolves consistently");
    }

    // -----------------------------------------------------------------
    // The operator's knob
    // -----------------------------------------------------------------

    #[test]
    fn a_slower_wal_flush_widens_the_request_lane() {
        let base = resolve(&probe(8 * GIB, 4, 1), &Overrides::default());
        let slower = resolve(
            &Probe {
                wal_flush_latency: Some(MEASURED_WAL_FLUSH * 2),
                ..probe(8 * GIB, 4, 1)
            },
            &Overrides::default(),
        );
        assert_eq!(base.requests_per_shard, 13);
        assert_eq!(
            slower.requests_per_shard, 22,
            "a request waits out twice the flush, so the lane covers it"
        );
        assert_eq!(slower.provider_transports_max, 22);
        assert!(
            slower.llm_fanout > base.llm_fanout,
            "a wider lane admits a wider fan-out"
        );
    }

    #[test]
    fn a_memory_share_below_two_requests_still_admits_two() {
        let bounds = resolve(&probe(MIB, 4, 1), &Overrides::default());
        assert_eq!(
            bounds.requests_per_shard, 2,
            "one request reproduces serial dispatch and zero wedges the shard"
        );
        assert_eq!(
            bounds.llm_fanout, 4,
            "the lane is the limit; the measured fan-out floor is a preference"
        );
        assert_eq!(
            bounds.classifier_batch, 4,
            "a pass cannot carry more memories than the batch holds"
        );
        check(&bounds).expect("a clamped lane resolves consistently");
    }

    #[test]
    fn a_machine_with_no_memory_share_cannot_wedge_the_shard() {
        let bounds = resolve(&probe(0, 4, 1), &Overrides::default());
        assert!(bounds.requests_per_shard >= 2);
        assert!(bounds.llm_fanout >= 1);
        assert!(bounds.inflight_memories >= bounds.llm_fanout);
    }

    #[test]
    fn an_operator_may_narrow_the_fanout_past_the_measured_floor() {
        // The floor is what the machine's own derivation will not go below.
        // An operator who asks for less is answered, because the width that
        // suits their provider and their box is theirs to pick.
        let bounds = resolve(
            &probe(24 * GIB, 10, 1),
            &Overrides {
                llm_fanout: Some(4),
                ..Overrides::default()
            },
        );
        assert_eq!(bounds.llm_fanout, 4);
        assert!(bounds.inflight_memories >= 4);
        check(&bounds).expect("a narrowed fan-out resolves consistently");
    }

    #[test]
    fn an_overridden_fanout_is_still_held_to_the_request_lane() {
        // Derivation shares the lane with every request the shard serves, and
        // the 503s were measured at a width that saturated it. An operator
        // cannot opt out of that.
        let bounds = resolve(
            &probe(24 * GIB, 10, 1),
            &Overrides {
                llm_fanout: Some(4096),
                ..Overrides::default()
            },
        );
        assert_eq!(
            bounds.llm_fanout,
            LLM_FANOUT_LANES * bounds.requests_per_shard
        );
        assert!(bounds.llm_fanout < 128);
        check(&bounds).expect("a clamped fan-out resolves consistently");
    }

    #[test]
    fn an_overridden_fanout_of_zero_cannot_stall_derivation() {
        let bounds = resolve(
            &probe(24 * GIB, 10, 1),
            &Overrides {
                llm_fanout: Some(0),
                ..Overrides::default()
            },
        );
        assert_eq!(bounds.llm_fanout, 1, "a cycle must still launch a batch");
        assert!(bounds.inflight_memories >= 1);
    }

    // -----------------------------------------------------------------
    // Memory
    // -----------------------------------------------------------------

    /// An unsensed machine gives every store the floor that keeps it
    /// observable and able to serve reads.
    #[test]
    fn a_machine_that_reports_nothing_sizes_every_store_at_its_floor() {
        let bounds = resolve(
            &Probe {
                cores: None,
                available_memory_bytes: None,
                derivation_share_bytes: None,
                metadata_cache_share_bytes: None,
                llm_cache_share_bytes: None,
                text_writer_heap_share_bytes: None,
                space_records_cache_share_bytes: None,
                space_graph_cache_share_bytes: 0,
                embedding_cache_bytes: 0,
                fd_soft_limit: None,
                wal_flush_latency: None,
                shards: 9,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(bounds.derivation_budget_bytes, MIN_DERIVATION_BUDGET_BYTES);
        assert_eq!(
            bounds.metadata_page_cache_bytes,
            MIN_METADATA_PAGE_CACHE_BYTES
        );
        assert_eq!(bounds.llm_page_cache_bytes, MIN_LLM_PAGE_CACHE_BYTES);
        assert_eq!(bounds.text_writer_heap_bytes, MIN_TEXT_WRITER_HEAP_BYTES);
    }

    /// Each store receives its share after the process-wide share is divided
    /// across every shard and every lexical writer that opens it.
    #[test]
    fn the_stores_divide_their_share_across_the_shards_that_open_them() {
        let memory = 24 * GIB;
        let shards = 9;
        let bounds = resolve(&probe(memory, 10, shards), &Overrides::default());
        assert!(bounds.metadata_page_cache_bytes < (memory / 100 * 15) / shards as u64);
        assert_eq!(
            bounds.llm_page_cache_bytes,
            (memory / 100 * 5) / shards as u64
        );
        assert_eq!(
            bounds.text_writer_heap_bytes,
            (memory / 10) / (shards * TEXT_WRITERS_PER_SHARD) as u64
        );
    }

    /// The fixed shard database receives the metadata share left by the other stores.
    #[test]
    fn stats_rebuild_scan_bounds_leave_the_remaining_metadata_share() {
        let memory = 24 * GIB;
        let bounds = resolve(&probe(memory, 10, 1), &Overrides::default());
        let slot = space_registry_bounds(&bounds, bounds.requests_per_shard);
        let namespace_bytes = bounds.namespace_metadata_cache_bytes_per_store
            + bounds.aids_cache_bytes_per_store
            + bounds.credentials_cache_bytes_per_store;
        assert_eq!(
            bounds.metadata_page_cache_bytes
                + bounds.api_keys_cache_bytes_per_store
                + bounds.erasure_receipts_cache_bytes_per_store
                + bounds.space_publication_cache_bytes_per_store * bounds.blocking_lanes_min as u64
                + bounds.stats_rebuild_scan_cache_bytes_per_store
                    * bounds.stats_rebuild_scans_per_shard as u64
                + bounds.space_records_cache_bytes_per_store * slot.max_resident() as u64
                + namespace_bytes * bounds.open_namespace_stores_per_shard as u64,
            memory / 100 * 15
        );
    }

    #[test]
    fn stats_rebuild_scan_bounds_scale_with_metadata_share() {
        let small = resolve(&probe(512 * MIB, 10, 16), &Overrides::default());
        assert_eq!(small.stats_rebuild_scans_per_shard, 1);
        assert_eq!(small.stats_rebuild_scan_cache_bytes_per_store, MIB);

        let large = resolve(&probe(24 * GIB, 10, 1), &Overrides::default());
        assert_eq!(large.stats_rebuild_scans_per_shard, 2);
        assert_eq!(large.stats_rebuild_scan_cache_bytes_per_store, 4 * MIB);
    }

    #[test]
    fn stats_rebuild_scan_bounds_refuse_overflow() {
        let mut bounds = resolve(&probe(24 * GIB, 10, 1), &Overrides::default());
        let budget = crate::MemoryBudget::from_sensed(None);
        bounds.stats_rebuild_scan_cache_bytes_per_store = u64::MAX;
        let refusal = bounds
            .stats_rebuild_scan_cache_capacity(&budget)
            .unwrap_err();
        assert_eq!(refusal.consumer(), crate::CacheConsumer::StatsRebuildScans);
        assert_eq!(refusal.requested(), u64::MAX);

        bounds.stats_rebuild_scans_per_shard = 0;
        let refusal = bounds
            .stats_rebuild_scan_cache_capacity(&budget)
            .unwrap_err();
        assert_eq!(refusal.consumer(), crate::CacheConsumer::StatsRebuildScans);
        assert_eq!(refusal.requested(), 0);
    }

    /// The writer clamp stays within the range tantivy accepts on every
    /// machine size and pinned shard count.
    #[test]
    fn a_writer_heap_is_always_one_tantivy_accepts() {
        // Outside that range tantivy refuses the writer and the shard indexes
        // nothing, so the clamp is the library's contract and not a
        // preference.
        for (memory, shards) in [
            (512 * MIB, 1usize),
            (512 * MIB, 9),
            (24 * GIB, 9),
            (64 * 1024 * GIB, 1),
        ] {
            let bounds = resolve(&probe(memory, 10, shards), &Overrides::default());
            assert!(bounds.text_writer_heap_bytes >= MIN_TEXT_WRITER_HEAP_BYTES);
            assert!(bounds.text_writer_heap_bytes <= MAX_TEXT_WRITER_HEAP_BYTES);
        }
    }

    /// A zero writer count is clamped to the one writer every shard must hold.
    #[test]
    fn a_zero_writer_count_is_read_as_the_one_writer_that_must_exist() {
        let bounds = resolve(
            &Probe {
                text_writers_per_shard: 0,
                ..probe(24 * GIB, 10, 9)
            },
            &Overrides::default(),
        );
        assert_eq!(bounds.text_writers_per_shard, 1);
        assert!(bounds.text_writer_heap_bytes >= MIN_TEXT_WRITER_HEAP_BYTES);
        assert!(bounds.text_writer_heap_bytes <= MAX_TEXT_WRITER_HEAP_BYTES);
    }

    /// A derivation share above its floor is carried through as the budget.
    #[test]
    fn the_derivation_budget_is_the_share_when_the_share_clears_the_floor() {
        let bounds = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        assert_eq!(bounds.derivation_budget_bytes, 24 * GIB / 10);
        assert!(bounds.derivation_budget_bytes > MIN_DERIVATION_BUDGET_BYTES);
    }

    #[test]
    fn a_derivation_share_too_small_for_a_micro_batch_narrows_the_fanout() {
        // One memory's preparation is budgeted at PER_MEMORY_PREP_BYTES, so a
        // share under eight of them cannot hold the narrowest measured
        // micro-batch and the fan-out follows the memory down.
        let bounds = resolve(
            &Probe {
                cores: Some(4),
                available_memory_bytes: Some(4 * MIB),
                derivation_share_bytes: Some(3 * PER_MEMORY_PREP_BYTES),
                metadata_cache_share_bytes: None,
                llm_cache_share_bytes: None,
                text_writer_heap_share_bytes: None,
                space_records_cache_share_bytes: None,
                space_graph_cache_share_bytes: 0,
                embedding_cache_bytes: 0,
                fd_soft_limit: None,
                wal_flush_latency: None,
                shards: 1,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(
            bounds.llm_fanout, LLM_FANOUT_FLOOR,
            "the fan-out floor holds derivation to a width that still makes \
             progress"
        );
        assert_eq!(
            bounds.derivation_preparation_bytes,
            MIN_DERIVATION_BUDGET_BYTES / 2,
            "a share under the floor budget is held at the floor"
        );
        assert!(bounds.inflight_memories >= bounds.llm_fanout);
    }

    #[test]
    fn the_resident_bound_is_the_shards_preparation_bytes_in_minimum_memories() {
        // No measured memory count caps residency: a shard holds what its
        // byte share of the derivation budget pays for, so it grows with the
        // sensed memory and shrinks with the shard count.
        for (memory, shards) in [(24 * GIB, 1), (24 * GIB, 4), (16 * GIB, 4), (256 * MIB, 2)] {
            let bounds = resolve(&probe(memory, 16, shards), &Overrides::default());
            assert_eq!(
                bounds.inflight_memories as u64,
                bounds.derivation_preparation_bytes / PER_MEMORY_PREP_BYTES,
            );
            assert_eq!(bounds.inflight_memories_ceiling, bounds.inflight_memories);
            check(&bounds).unwrap();
        }
        let wide = resolve(&probe(24 * GIB, 16, 4), &Overrides::default());
        let narrow = resolve(&probe(12 * GIB, 16, 4), &Overrides::default());
        assert!(wide.inflight_memories > 1000, "{}", wide.inflight_memories);
        assert!(narrow.inflight_memories * 2 <= wide.inflight_memories + 1);
    }

    #[test]
    fn the_memory_ceiling_lowers_the_resident_bytes() {
        for (configured, effective) in [(0, 1), (3, 3), (128, 128)] {
            let bounds = resolve(
                &probe(24 * GIB, 10, 1),
                &Overrides {
                    inflight_memories_ceiling: Some(configured),
                    ..Overrides::default()
                },
            );
            assert_eq!(bounds.inflight_memories_ceiling, effective);
            assert_eq!(bounds.inflight_memories, effective);
            assert_eq!(
                bounds.derivation_preparation_bytes,
                effective as u64 * PER_MEMORY_PREP_BYTES
            );
            assert!(bounds.llm_fanout <= effective);
            check(&bounds).unwrap();
        }
    }

    #[test]
    fn exact_space_preparation_bytes_share_the_derivation_byte_budget() {
        let mut machine = probe(24 * GIB, 16, 8);
        machine.derivation_share_bytes = Some(MIN_DERIVATION_BUDGET_BYTES);
        let bounds = resolve(&machine, &Overrides::default());
        let preparation = bounds.derivation_preparation_bytes * bounds.shards as u64;
        assert_eq!(preparation, bounds.derivation_budget_bytes / 2);
        assert_eq!(
            preparation + bounds.derivation_provider_budget_bytes(),
            bounds.derivation_budget_bytes,
        );
    }

    #[test]
    fn exact_space_preparation_bytes_scale_with_the_sensed_memory() {
        let per_shard = |memory| {
            resolve(&probe(memory, 16, 4), &Overrides::default()).derivation_preparation_bytes
        };
        assert_eq!(per_shard(40 * GIB), 2 * per_shard(20 * GIB));
        assert_eq!(per_shard(20 * GIB), 256 * MIB);
        assert!(per_shard(256 * MIB) >= PER_MEMORY_PREP_BYTES);
    }

    #[test]
    fn exact_space_preparation_bytes_ceiling_only_lowers_the_sensed_share() {
        let with = |ceiling| {
            resolve(
                &probe(20 * GIB, 16, 4),
                &Overrides {
                    derivation_preparation_bytes: Some(ceiling),
                    ..Overrides::default()
                },
            )
        };
        let sensed = resolve(&probe(20 * GIB, 16, 4), &Overrides::default());
        assert_eq!(with(64 * MIB).derivation_preparation_bytes, 64 * MIB);
        assert_eq!(
            with(64 * MIB).derivation_provider_budget_bytes(),
            sensed.derivation_budget_bytes - 4 * 64 * MIB,
            "bytes the exact-space share gives up return to the shared pool"
        );
        assert_eq!(
            with(u64::MAX).derivation_preparation_bytes,
            sensed.derivation_preparation_bytes
        );
        assert_eq!(with(1).derivation_preparation_bytes, PER_MEMORY_PREP_BYTES);
    }

    // -----------------------------------------------------------------
    // Siblings
    // -----------------------------------------------------------------

    /// A pass holds a lane for its whole duration, so a shard runs as many
    /// passes as the lanes it always keeps: its share of the cores.
    #[test]
    fn the_embed_bound_is_the_lanes_a_shard_always_keeps() {
        for (cores, shards, lanes) in [(4usize, 1usize, 4usize), (16, 4, 4), (15, 14, 2), (8, 3, 3)]
        {
            let bounds = resolve(&probe(8 * GIB, cores, shards), &Overrides::default());
            assert_eq!(
                bounds.blocking_lanes_min, lanes,
                "{cores} cores, {shards} shards"
            );
            assert_eq!(bounds.embed_passes_per_shard, lanes);
            assert_eq!(bounds.blocking_lanes_ceiling, 2 * cores);
        }
    }

    /// A pool runs one lane per core while its jobs run on the CPU, adds a
    /// core's worth of lanes for each job's share spent waiting, and never
    /// leaves the range the machine gives it.
    #[test]
    fn blocking_lanes_follow_the_measured_waiting_share() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        let lanes = BlockingLanes::for_machine(Some(8), 4);
        assert_eq!((lanes.min(), lanes.cores(), lanes.ceiling()), (2, 8, 16));
        assert_eq!(lanes.limit(ms(0), ms(0)), 8, "nothing measured yet");
        assert_eq!(lanes.limit(ms(10), ms(10)), 8, "all CPU");
        assert_eq!(lanes.limit(ms(5), ms(10)), 12, "half waiting");
        assert_eq!(lanes.limit(ms(1), ms(10)), 16);
        assert_eq!(lanes.limit(ms(0), ms(10)), 16, "all device wait");
        assert_eq!(lanes.limit(ms(20), ms(10)), 8, "CPU beyond wall time");
        let unsensed = BlockingLanes::for_machine(None, 4);
        assert_eq!(
            (
                unsensed.min(),
                unsensed.limit(ms(0), ms(10)),
                unsensed.ceiling()
            ),
            (1, 2, 2)
        );
    }

    #[test]
    fn an_unsensed_core_count_still_admits_one_pass() {
        let bounds = resolve(
            &Probe {
                cores: None,
                ..probe(8 * GIB, 4, 1)
            },
            &Overrides::default(),
        );
        assert_eq!(bounds.embed_passes_per_shard, 1);
        assert_eq!(bounds.blocking_lanes_min, 1);
        assert_eq!(bounds.blocking_lanes_ceiling, 2);
    }

    /// Every sensed core count leaves a table whose runtime tiers fit the
    /// cores, except for the unavoidable floor every tier requires.
    #[test]
    fn the_runtime_tiers_fit_the_cores_the_shards_leave() {
        for cores in 1usize..=256 {
            let shards = cores.saturating_sub(1).max(1);
            let bounds = resolve(&probe(24 * GIB, cores, shards), &Overrides::default());
            check(&bounds).expect("the runtime tiers resolve consistently");
            assert!(bounds.runtime_threads_total <= cores.max(runtime_thread_floor_total(shards)));
        }
    }

    /// Spare cores are handed to the three runtime tiers up to their shipped
    /// ceilings after every tier has reserved its floor.
    #[test]
    fn a_pinned_shard_count_hands_the_spare_cores_to_the_tiers() {
        let bounds = resolve(&probe(24 * GIB, 64, 4), &Overrides::default());
        assert_eq!(bounds.conn_worker_threads, MAX_CONN_WORKER_THREADS);
        assert_eq!(bounds.provider_worker_threads, MAX_PROVIDER_WORKER_THREADS);
        assert_eq!(bounds.bridge_worker_threads, MAX_BRIDGE_WORKER_THREADS);
        assert_eq!(bounds.runtime_threads_total, 4 + 8 + 8 + 2);
    }

    /// A tier with no worker never advances its work, so even a process whose
    /// shards claim every core serves every tier at its floor.
    #[test]
    fn a_machine_whose_shards_claim_every_core_still_serves_every_tier() {
        let bounds = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        assert_eq!(bounds.conn_worker_threads, MIN_RUNTIME_THREADS_PER_TIER);
        assert_eq!(bounds.provider_worker_threads, MIN_RUNTIME_THREADS_PER_TIER);
        assert_eq!(bounds.bridge_worker_threads, MIN_RUNTIME_THREADS_PER_TIER);
        assert_eq!(bounds.runtime_threads_total, 12);
        assert_eq!(bounds.runtime_threads_total, runtime_thread_floor_total(9));
        check(&bounds).expect("the floor is admitted when shards claim every core");
    }

    /// The connection tier receives headroom before the two tiers whose work
    /// is a socket wait.
    #[test]
    fn the_connection_tier_is_served_before_the_two_that_wait_on_a_socket() {
        let bounds = resolve(&probe(24 * GIB, 10, 1), &Overrides::default());
        assert_eq!(bounds.conn_worker_threads, 7);
        assert_eq!(bounds.provider_worker_threads, 1);
        assert_eq!(bounds.bridge_worker_threads, 1);
        assert_eq!(bounds.runtime_threads_total, 10);
    }

    /// An unsensed core count leaves every runtime tier at the worker floor.
    #[test]
    fn an_unsensed_core_count_puts_every_tier_on_its_floor() {
        let bounds = resolve(
            &Probe {
                cores: None,
                available_memory_bytes: None,
                derivation_share_bytes: None,
                metadata_cache_share_bytes: None,
                llm_cache_share_bytes: None,
                text_writer_heap_share_bytes: None,
                space_records_cache_share_bytes: None,
                space_graph_cache_share_bytes: 0,
                embedding_cache_bytes: 0,
                fd_soft_limit: None,
                wal_flush_latency: None,
                shards: 1,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(bounds.conn_worker_threads, MIN_RUNTIME_THREADS_PER_TIER);
        assert_eq!(bounds.provider_worker_threads, MIN_RUNTIME_THREADS_PER_TIER);
        assert_eq!(bounds.bridge_worker_threads, MIN_RUNTIME_THREADS_PER_TIER);
        check(&bounds).expect("an unsensed core count resolves consistently");
    }

    // -----------------------------------------------------------------
    // Every assert fires when violated
    // -----------------------------------------------------------------

    fn consistent() -> MachineBounds {
        resolve(&probe(8 * GIB, 4, 1), &Overrides::default())
    }

    #[test]
    fn a_consistent_table_passes_every_invariant() {
        check(&consistent()).expect("the resolver satisfies its own invariants");
    }

    #[test]
    fn more_passes_than_lanes_is_refused() {
        let mut b = consistent();
        b.embed_passes_per_shard = b.blocking_lanes_min + 1;
        assert_eq!(
            check(&b),
            Err(Violation::EmbedPassesExceedPool {
                passes: b.blocking_lanes_min + 1,
                lanes: b.blocking_lanes_min,
            })
        );
    }

    #[test]
    fn a_forward_pass_wider_than_the_micro_batch_is_refused() {
        let mut b = consistent();
        b.classifier_batch = b.llm_fanout + 1;
        assert_eq!(
            check(&b),
            Err(Violation::ClassifierBatchExceedsFanout {
                batch: b.llm_fanout + 1,
                fanout: b.llm_fanout,
            })
        );
    }

    #[test]
    fn a_fanout_that_cannot_fit_in_flight_is_refused() {
        let mut b = consistent();
        b.inflight_memories = b.llm_fanout - 1;
        assert_eq!(
            check(&b),
            Err(Violation::FanoutExceedsInflight {
                fanout: b.llm_fanout,
                inflight: b.llm_fanout - 1,
            })
        );
    }

    #[test]
    fn a_fanout_past_the_request_lane_is_refused() {
        let mut b = consistent();
        b.llm_fanout = LLM_FANOUT_LANES * b.requests_per_shard + 1;
        b.inflight_memories = b.llm_fanout;
        assert_eq!(
            check(&b),
            Err(Violation::FanoutExceedsLane {
                fanout: b.llm_fanout,
                lanes: LLM_FANOUT_LANES,
                per_shard: b.requests_per_shard,
            })
        );
    }

    /// A tier above its floor is refused when the process is already
    /// oversubscribed by the unavoidable runtime floors.
    #[test]
    fn a_tier_above_its_floor_on_an_oversubscribed_process_is_refused() {
        let mut b = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        b.conn_worker_threads = 2;
        b.runtime_threads_total = 13;
        assert_eq!(
            check(&b),
            Err(Violation::ThreadTiersExceedCores {
                total: 13,
                cores: 10,
                floor_total: 12,
            })
        );
    }

    /// A reported total that does not add up to its tiers is refused because
    /// it is the capacity figure an operator would plan against.
    #[test]
    fn a_total_that_does_not_add_up_is_refused() {
        let mut b = consistent();
        b.runtime_threads_total += 1;
        let tiers =
            b.shards + b.conn_worker_threads + b.provider_worker_threads + b.bridge_worker_threads;
        assert_eq!(
            check(&b),
            Err(Violation::ThreadTotalDisagreesWithTiers {
                total: tiers + 1,
                tiers,
            })
        );
    }

    /// A lane exists only while its shard's work queues for one, so the
    /// blocking pools are reported for the operator rather than counted
    /// against a core.
    #[test]
    fn the_blocking_pools_are_reported_but_not_counted_against_the_cores() {
        let bounds = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        assert_eq!(bounds.blocking_threads_total, 9 * 20);
        assert!(bounds.blocking_threads_total > bounds.cores.unwrap());
        check(&bounds).expect("blocking pools are not in the runtime tally");
    }

    #[test]
    fn a_violation_names_both_bounds_and_both_values() {
        let rendered = Violation::FanoutExceedsLane {
            fanout: 128,
            lanes: 2,
            per_shard: 15,
        }
        .to_string();
        assert!(rendered.contains("128"), "{rendered}");
        assert!(rendered.contains("15"), "{rendered}");
        assert!(rendered.contains("llm_fanout"), "{rendered}");
        assert!(rendered.contains("requests_per_shard"), "{rendered}");
    }

    #[test]
    #[should_panic(expected = "refusing to start on inconsistent machine bounds")]
    fn installing_an_inconsistent_table_refuses_to_start() {
        let mut b = consistent();
        b.embed_passes_per_shard = b.blocking_lanes_min + 1;
        install(b);
    }

    // -----------------------------------------------------------------
    // Reporting
    // -----------------------------------------------------------------

    #[test]
    fn stats_rebuild_scan_bounds_report_every_resolved_field() {
        // A sizing value that is not reported is one nobody can tell is
        // wrong, which is how all four of this module's predecessors
        // survived. The admin surface serves this serialization.
        let b = resolve(&probe(8 * GIB, 4, 1), &Overrides::default());
        let json = serde_json::to_value(b).expect("bounds serialize");
        assert_eq!(
            json["stats_rebuild_scans_per_shard"].as_u64(),
            Some(b.stats_rebuild_scans_per_shard as u64)
        );
        assert_eq!(
            json["stats_rebuild_scan_cache_bytes_per_store"].as_u64(),
            Some(b.stats_rebuild_scan_cache_bytes_per_store)
        );
        for field in [
            "cores",
            "available_memory_bytes",
            "derivation_share_bytes",
            "derivation_budget_bytes",
            "derivation_preparation_bytes",
            "shards",
            "cores_per_shard",
            "blocking_lanes_min",
            "blocking_lanes_ceiling",
            "text_writers_per_shard",
            "embed_passes_per_shard",
            "wal_flush_latency_us",
            "requests_per_shard",
            "max_requests_in_flight",
            "dispatch_permits_per_shard",
            "max_dispatched_requests",
            "classifier_batch",
            "llm_fanout",
            "inflight_memories",
            "inflight_memories_ceiling",
            "provider_transports_max",
            "tenant_llm_calls",
            "tenant_llm_budget_bytes",
            "metadata_page_cache_bytes",
            "llm_page_cache_bytes",
            "namespace_metadata_cache_bytes_per_store",
            "shard_metadata_cache_bytes_per_store",
            "space_records_cache_bytes_per_store",
            "space_graph_cache_bytes_per_store",
            "space_publication_cache_bytes_per_store",
            "stats_rebuild_scans_per_shard",
            "stats_rebuild_scan_cache_bytes_per_store",
            "aids_cache_bytes_per_store",
            "credentials_cache_bytes_per_store",
            "llm_response_cache_bytes_per_store",
            "api_keys_cache_bytes_per_store",
            "erasure_receipts_cache_bytes_per_store",
            "open_namespace_stores_per_shard",
            "text_writer_heap_bytes",
            "space_records_cache_share_bytes",
            "fd_soft_limit",
            "fd_reserve",
            "segment_handle_fd_share",
            "max_connections",
            "conn_worker_threads",
            "provider_worker_threads",
            "bridge_worker_threads",
            "runtime_threads_total",
            "blocking_threads_total",
        ] {
            assert!(json.get(field).is_some(), "{field} is not reported");
        }
        assert_eq!(
            json.as_object().expect("an object").len(),
            49,
            "a field added to the table must be added to the report"
        );
    }

    #[test]
    fn the_request_lane_rule_is_the_one_the_shard_reads() {
        let ms = Duration::from_millis;
        // One core accepting at 0.3 ms across a 1.5 ms flush, waited out
        // twice: 0.3 + 3.0 ms in flight at 1/0.3 per ms is eleven requests.
        assert_eq!(
            requests_per_shard_for(1, Some(ms(1) + ms(1) / 2), Some(64)),
            11
        );
        assert_eq!(
            requests_per_shard_for(4, Some(ms(1) + ms(1) / 2), Some(64)),
            44
        );
        assert_eq!(
            requests_per_shard_for(4, Some(ms(1) + ms(1) / 2), Some(20)),
            20
        );
        assert_eq!(requests_per_shard_for(4, None, Some(64)), 4);
        assert_eq!(requests_per_shard_for(4, Some(ms(1)), None), 4);
        assert_eq!(
            requests_per_shard_for(1, None, None),
            MIN_REQUESTS_PER_SHARD
        );
        assert_eq!(
            requests_per_shard_for(0, Some(ms(1)), Some(0)),
            MIN_REQUESTS_PER_SHARD
        );
        let input = probe(8 * GIB, 4, 1);
        assert_eq!(
            requests_per_shard_for(
                4,
                input.wal_flush_latency,
                dispatch_slice_for(input.available_memory_bytes, 1)
            ),
            resolve(&input, &Overrides::default()).requests_per_shard,
        );
    }

    proptest::proptest! {
        /// The request lane admits at least two requests, never holds more
        /// requests in flight than the memory share pays for, holds one
        /// request per core whenever the share pays for it, and never narrows
        /// as the cores grow.
        #[test]
        fn the_request_lane_is_positive_within_the_memory_share_and_grows_with_cores(
            cores in 1usize..512,
            shards in 1usize..64,
            memory in proptest::option::of(0u64..(1 << 42)),
            flush_us in proptest::option::of(0u64..100_000),
        ) {
            let at = |cores: usize| {
                resolve(
                    &Probe {
                        available_memory_bytes: memory,
                        wal_flush_latency: flush_us.map(Duration::from_micros),
                        ..probe(memory.unwrap_or(0), cores, shards)
                    },
                    &Overrides::default(),
                )
            };
            let b = at(cores);
            let wider = at(cores * 2);
            let slice = dispatch_slice_for(memory, shards);
            proptest::prop_assert!(b.requests_per_shard >= MIN_REQUESTS_PER_SHARD);
            if let (Some(slice), Some(memory)) = (slice, memory) {
                if slice >= MIN_REQUESTS_PER_SHARD {
                    proptest::prop_assert!(b.requests_per_shard <= slice);
                    proptest::prop_assert!(
                        (b.requests_per_shard * b.shards) as u64 * REQUEST_DISPATCH_BYTES
                            <= memory / REQUEST_DISPATCH_SHARE_DIVISOR
                    );
                }
            }
            proptest::prop_assert!(
                b.requests_per_shard
                    >= b.cores_per_shard.min(slice.unwrap_or(usize::MAX))
            );
            proptest::prop_assert!(wider.requests_per_shard >= b.requests_per_shard);
            proptest::prop_assert!(b.dispatch_permits_per_shard >= b.requests_per_shard);
            proptest::prop_assert_eq!(check(&b), Ok(()));
        }
    }

    // -----------------------------------------------------------------
    // The hosted provider pool
    // -----------------------------------------------------------------

    #[test]
    fn the_pool_caps_resolve_against_the_two_reference_machines() {
        // Two cores at the measured flush keep 7 requests in flight; the pool
        // keeps its floor of endpoints warm.
        let small = resolve(&probe(512 * MIB, 2, 1), &Overrides::default());
        assert_eq!(small.requests_per_shard, 7);
        assert_eq!(small.provider_transports_max, MIN_PROVIDER_TRANSPORTS);
        assert_eq!(small.tenant_llm_calls, 1);
        assert_eq!(small.tenant_llm_budget_bytes, 13_421_772);

        // Nine one-core shards keep 4 each: 36 lanes.
        let large = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        assert_eq!(large.requests_per_shard, 4);
        assert_eq!(large.provider_transports_max, 36);
        assert_eq!(large.tenant_llm_calls, 9);
        assert_eq!(large.tenant_llm_budget_bytes, 644_245_094);
    }

    #[test]
    fn no_single_tenant_can_hold_the_whole_process() {
        for (memory, cores, shards) in [
            (512 * MIB, 2usize, 1usize),
            (8 * GIB, 4, 1),
            (24 * GIB, 10, 9),
            (128 * GIB, 64, 63),
        ] {
            let b = resolve(&probe(memory, cores, shards), &Overrides::default());
            assert!(
                b.tenant_llm_calls <= b.max_requests_in_flight,
                "a key's window starts at {} under its ceiling {}",
                b.tenant_llm_calls,
                b.max_requests_in_flight
            );
            assert!(
                b.tenant_llm_budget_bytes * 2 <= b.derivation_budget_bytes,
                "one tenant may hold {} of {} bytes",
                b.tenant_llm_budget_bytes,
                b.derivation_budget_bytes
            );
            check(&b).expect("the tenant caps resolve consistently");
        }
    }

    #[test]
    fn the_narrowest_lane_still_admits_one_call_per_tenant() {
        let b = resolve(
            &Probe {
                wal_flush_latency: None,
                ..probe(512 * MIB, 1, 1)
            },
            &Overrides::default(),
        );
        assert_eq!(b.requests_per_shard, 2);
        assert_eq!(
            b.tenant_llm_calls, MIN_TENANT_LLM_CALLS,
            "a tenant that may hold no call never completes a stage"
        );
        assert!(b.tenant_llm_budget_bytes >= MIN_TENANT_LLM_BUDGET_BYTES);
        assert_eq!(
            b.provider_transports_max, MIN_PROVIDER_TRANSPORTS,
            "a lane narrower than the floor still keeps every endpoint warm"
        );
        check(&b).expect("the narrowest lane resolves consistently");
    }

    #[test]
    fn an_unsensed_machine_lands_on_the_pool_floors() {
        let b = resolve(
            &Probe {
                cores: None,
                available_memory_bytes: None,
                derivation_share_bytes: None,
                metadata_cache_share_bytes: None,
                llm_cache_share_bytes: None,
                text_writer_heap_share_bytes: None,
                space_records_cache_share_bytes: None,
                space_graph_cache_share_bytes: 0,
                embedding_cache_bytes: 0,
                fd_soft_limit: None,
                wal_flush_latency: None,
                shards: 1,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(b.derivation_budget_bytes, MIN_DERIVATION_BUDGET_BYTES);
        assert_eq!(
            b.tenant_llm_budget_bytes,
            MIN_DERIVATION_BUDGET_BYTES / TENANT_SHARE_DIVISOR as u64
        );
        assert_eq!(b.provider_transports_max, MIN_PROVIDER_TRANSPORTS);
        check(&b).expect("an unsensed machine resolves consistently");
    }

    #[test]
    fn a_starting_window_above_the_provider_ceiling_is_refused() {
        let mut b = consistent();
        b.tenant_llm_calls = b.max_requests_in_flight + 1;
        assert_eq!(
            check(&b),
            Err(Violation::StartWindowAboveCeiling {
                start: b.max_requests_in_flight + 1,
                ceiling: b.max_requests_in_flight,
            })
        );
    }

    #[test]
    fn a_tenant_byte_ceiling_past_half_the_budget_is_refused() {
        let mut b = consistent();
        b.tenant_llm_budget_bytes = b.derivation_budget_bytes / 2 + 1;
        assert_eq!(
            check(&b),
            Err(Violation::TenantBudgetExceedsHalfTheBudget {
                tenant: b.derivation_budget_bytes / 2 + 1,
                budget: b.derivation_budget_bytes,
            })
        );
    }

    #[test]
    fn fewer_transports_than_the_request_lane_is_refused() {
        let mut b = consistent();
        let lanes = b.requests_per_shard * b.shards;
        let wanted = lanes.min(MAX_PROVIDER_TRANSPORTS);
        b.provider_transports_max = wanted - 1;
        assert_eq!(
            check(&b),
            Err(Violation::TransportsBelowRequestLane {
                transports: wanted - 1,
                wanted,
                lanes,
            })
        );
    }

    // -----------------------------------------------------------------
    // The per-space owner registry
    // -----------------------------------------------------------------

    fn space_registry_at(share_bytes: u64, requests_in_flight: usize) -> SpaceRegistryBounds {
        let machine = MachineBounds {
            space_records_cache_share_bytes: share_bytes,
            ..consistent()
        };
        space_registry_bounds(&machine, requests_in_flight)
    }

    #[test]
    fn space_registry_divides_the_shard_share_across_the_machine_shards() {
        let memory = 24 * GIB;
        let bounds = resolve(&probe(memory, 10, 9), &Overrides::default());
        assert_eq!(
            bounds.space_records_cache_share_bytes,
            (memory / 100 * 10) / 9
        );
    }

    #[test]
    fn space_registry_an_unsensed_machine_lands_on_every_floor() {
        let machine = resolve(
            &Probe {
                space_records_cache_share_bytes: None,
                space_graph_cache_share_bytes: 0,
                embedding_cache_bytes: 0,
                ..probe(8 * GIB, 4, 1)
            },
            &Overrides::default(),
        );
        assert_eq!(machine.space_records_cache_share_bytes, 0);
        let b = space_registry_bounds(&machine, machine.requests_per_shard);
        assert_eq!(b.slot_cache_bytes(), MIN_SPACE_SLOT_CACHE_BYTES);
        assert_eq!(b.max_resident(), MIN_RESIDENT_SPACES);
    }

    #[test]
    fn space_registry_the_request_lane_sizes_the_space_lane_and_readers() {
        // Fifteen dispatch permits: every permit may wait for a cold open, and
        // every permit plus the four background readers may read one space at
        // once.
        let b = space_registry_at(GIB, 15);
        assert_eq!(b.open_waiters(), 15);
        assert_eq!(b.read_capacity(), 19);
        assert_eq!(b.cold_opens(), 2);
        assert_eq!(b.max_faulted(), 16);
        assert_eq!(b.read_keys_per_slot(), 64);
        assert_eq!(b.write_keys_per_slot(), 16);
    }

    #[test]
    fn space_registry_waiters_and_readers_follow_the_dispatch_lane() {
        assert_eq!(space_registry_at(GIB, 0).open_waiters(), 1);
        assert_eq!(space_registry_at(GIB, 30).open_waiters(), 30);
        assert_eq!(space_registry_at(GIB, 8192).open_waiters(), 8192);
        assert_eq!(space_registry_at(GIB, 0).read_capacity(), 4);
        assert_eq!(
            space_registry_at(GIB, usize::MAX).read_capacity(),
            usize::MAX
        );
    }

    #[test]
    fn space_registry_slot_cache_is_a_sixty_fourth_of_the_share_within_bounds() {
        assert_eq!(space_registry_at(0, 15).slot_cache_bytes(), MIB);
        assert_eq!(space_registry_at(32 * MIB, 15).slot_cache_bytes(), MIB);
        assert_eq!(space_registry_at(128 * MIB, 15).slot_cache_bytes(), 2 * MIB);
        assert_eq!(space_registry_at(GIB, 15).slot_cache_bytes(), 16 * MIB);
        assert_eq!(space_registry_at(4 * GIB, 15).slot_cache_bytes(), 64 * MIB);
        assert_eq!(space_registry_at(u64::MAX, 15).slot_cache_bytes(), 64 * MIB);
    }

    #[test]
    fn space_registry_residency_is_what_the_share_pays_for_within_bounds() {
        // 1 GiB pays for 1024 MiB / (16 MiB + 4 MiB + 256 KiB) = 50 spaces.
        let b = space_registry_at(GIB, 15);
        assert_eq!(b.slot_charge_bytes(), 16 * MIB + 4 * MIB + 256 * 1024);
        assert_eq!(b.max_resident(), 50);
        assert!(b.max_resident() as u64 * b.slot_charge_bytes() <= GIB);

        // A share too small for two spaces still keeps two resident.
        let tiny = space_registry_at(MIB, 15);
        assert_eq!(tiny.max_resident(), 2);

        // At the 64 MiB cache ceiling one shard's descriptor slice binds: the
        // default limit less a 132-descriptor reserve (13 pooled transports),
        // quartered, is 223 descriptors at two per space.
        let huge = space_registry_at(1024 * GIB, 15);
        assert_eq!(huge.slot_cache_bytes(), 64 * MIB);
        assert_eq!(huge.max_resident(), 111);
        assert_eq!(huge.segment_handles_per_slot(), 1);
        assert_eq!(space_registry_at(u64::MAX, 15).max_resident(), 111);
    }

    #[test]
    fn dispatch_permits_are_the_shards_slice_of_the_request_share_of_memory() {
        // 8 GiB / 16 = 512 MiB for requests in flight, at 64 KiB each.
        assert_eq!(dispatch_permits_for(Some(8 * GIB), 1, 15), 8192);
        assert_eq!(dispatch_permits_for(Some(8 * GIB), 4, 15), 2048);
        // Memory that could not be sensed, or too little, keeps the lane.
        assert_eq!(dispatch_permits_for(None, 4, 15), 15);
        assert_eq!(dispatch_permits_for(Some(16 * MIB), 1, 15), 16);
        assert_eq!(dispatch_permits_for(Some(MIB), 1, 15), 15);
        assert_eq!(dispatch_permits_for(None, 1, 0), 2);
        let resolved = resolve(&probe(8 * GIB, 4, 4), &Overrides::default());
        assert_eq!(
            resolved.dispatch_permits_per_shard,
            dispatch_permits_for(Some(8 * GIB), 4, resolved.requests_per_shard)
        );
        assert_eq!(
            resolved.max_dispatched_requests,
            resolved.dispatch_permits_per_shard * 4
        );
    }

    #[test]
    fn space_registry_map_entries_counts_every_kind_of_entry() {
        let b = space_registry_at(GIB, 15);
        assert_eq!(b.map_entries(), 50 + 2 + 15 + 16);
    }

    #[test]
    fn space_registry_reports_every_field() {
        let json = serde_json::to_value(space_registry_at(GIB, 15)).expect("bounds serialize");
        for field in [
            "read_capacity",
            "slot_cache_bytes",
            "max_resident",
            "cold_opens",
            "open_waiters",
            "max_faulted",
            "read_keys_per_slot",
            "write_keys_per_slot",
            "segment_handles_per_slot",
            "segment_index_bytes_per_slot",
        ] {
            assert!(json.get(field).is_some(), "{field} is not reported");
        }
        assert_eq!(
            json.as_object().expect("an object").len(),
            10,
            "a field added to the registry bounds must be added to the report"
        );
    }

    /// Descriptor limits the grid is held over: the container default, a
    /// raised login limit, and two server-sized ones.
    const GRID_FD_LIMITS: [usize; 4] = [DEFAULT_FD_SOFT_LIMIT, 4096, 65_536, 1 << 20];

    fn probe_with_fds(memory_bytes: u64, shards: usize, fds: usize) -> Probe {
        Probe {
            fd_soft_limit: Some(fds),
            ..probe(memory_bytes, 64, shards)
        }
    }

    /// Every machine the descriptor invariant is held over: 1 to 64 shards,
    /// 2 to 64 GiB, at every limit in [`GRID_FD_LIMITS`] that
    /// [`check_descriptors`] admits.
    fn registry_grid() -> impl Iterator<Item = (usize, u64, MachineBounds, SpaceRegistryBounds)> {
        (1..=64usize).flat_map(|shards| {
            GRID_FD_LIMITS.into_iter().flat_map(move |fds| {
                [2u64, 3, 4, 8, 12, 16, 24, 32, 48, 64]
                    .into_iter()
                    .filter_map(move |gib| {
                        let machine = resolve(
                            &probe_with_fds(gib * GIB, shards, fds),
                            &Overrides::default(),
                        );
                        check_descriptors(&machine).ok()?;
                        let b = space_registry_bounds(&machine, machine.requests_per_shard);
                        Some((shards, gib, machine, b))
                    })
            })
        })
    }

    #[test]
    fn slot_fds_every_shard_resident_together_stay_inside_the_fd_share() {
        let mut held_over = 0;
        for (shards, gib, machine, b) in registry_grid() {
            let held = shards * b.max_resident() * b.slot_fds();
            assert!(
                held <= machine.segment_handle_fd_share,
                "{shards} shards on {gib} GiB at {:?} descriptors hold {held}: \
                 {} resident at {} each",
                machine.fd_soft_limit,
                b.max_resident(),
                b.slot_fds()
            );
            assert_eq!(b.slot_fds(), 1 + b.segment_handles_per_slot());
            held_over += 1;
        }
        // Every shard count fits a server-sized limit, so the grid is not
        // vacuous at the top of its range.
        assert!(held_over >= 64 * 10 * 2, "only {held_over} machines fit");
    }

    #[test]
    fn fd_share_the_share_follows_the_sensed_limit() {
        let at = |fds: usize| resolve(&probe_with_fds(16 * GIB, 1, fds), &Overrides::default());
        let small = at(DEFAULT_FD_SOFT_LIMIT);
        let large = at(65_536);
        assert_eq!(small.fd_reserve, large.fd_reserve);
        assert_eq!(
            small.segment_handle_fd_share,
            (DEFAULT_FD_SOFT_LIMIT - small.fd_reserve) / SEGMENT_HANDLE_FD_DIVISOR
        );
        assert_eq!(
            large.segment_handle_fd_share,
            (65_536 - large.fd_reserve) / SEGMENT_HANDLE_FD_DIVISOR
        );
        assert_eq!(large.fd_soft_limit, Some(65_536));

        // The larger share buys segment handles, not just a larger number.
        let small_slots = space_registry_bounds(&small, small.requests_per_shard);
        let large_slots = space_registry_bounds(&large, large.requests_per_shard);
        assert!(
            large_slots.segment_handles_per_slot() > small_slots.segment_handles_per_slot(),
            "{} handles at 64 Ki descriptors, {} at 1 Ki",
            large_slots.segment_handles_per_slot(),
            small_slots.segment_handles_per_slot()
        );

        // A limit that does not cover the reserve leaves nothing, never an
        // underflow.
        assert_eq!(at(10).segment_handle_fd_share, 0);
        assert_eq!(at(usize::MAX).fd_soft_limit, Some(usize::MAX));
    }

    #[test]
    fn fd_share_the_reserve_is_taken_before_the_share() {
        // One 64-core shard at the measured flush admits 205 requests and
        // pools the transport ceiling, so it holds 64 + 16 + 128 × 4
        // descriptors outside its resident spaces and client connections. The
        // requests it admits hold sockets counted in `max_connections`, not
        // here.
        let one = resolve(&probe_with_fds(8 * GIB, 1, 4096), &Overrides::default());
        assert_eq!(one.requests_per_shard, 205);
        assert_eq!(one.provider_transports_max, MAX_PROVIDER_TRANSPORTS);
        assert_eq!(one.fd_reserve, 592);
        assert_eq!(one.segment_handle_fd_share, (4096 - 592) / 4);

        // The reserve grows with the shards and the transports they pool.
        let eight = resolve(&probe_with_fds(8 * GIB, 8, 4096), &Overrides::default());
        assert_eq!(
            eight.fd_reserve,
            FD_RESERVE_PER_PROCESS
                + 8 * FD_RESERVE_PER_SHARD
                + eight.provider_transports_max * SOCKETS_PER_PROVIDER_TRANSPORT
        );
        assert_eq!(eight.fd_reserve, 64 + 8 * 16 + 128 * 4);
        assert!(eight.fd_reserve > one.fd_reserve);
    }

    #[test]
    fn fd_share_an_unsensed_machine_is_sized_against_the_default_limit() {
        let sensed = resolve(
            &probe_with_fds(8 * GIB, 2, DEFAULT_FD_SOFT_LIMIT),
            &Overrides::default(),
        );
        let unsensed = resolve(
            &Probe {
                fd_soft_limit: None,
                ..probe(8 * GIB, 64, 2)
            },
            &Overrides::default(),
        );
        assert_eq!(unsensed.fd_soft_limit, None);
        assert_eq!(unsensed.fd_reserve, sensed.fd_reserve);
        assert_eq!(
            unsensed.segment_handle_fd_share,
            sensed.segment_handle_fd_share
        );
        assert!(unsensed.segment_handle_fd_share > 0);
        check_descriptors(&MachineBounds::default())
            .expect("an unconfigured process fits the default limit");
    }

    #[test]
    fn fd_share_a_limit_too_low_for_the_shards_is_refused() {
        // Fourteen shards reserve 64 + 14 × 16 + 128 × 4 = 800, leaving a
        // share of 56: exactly the 14 × 4 they need. Fifteen reserve 816 and
        // leave 52 against the 60 they need.
        let fits = resolve(
            &probe_with_fds(8 * GIB, 14, DEFAULT_FD_SOFT_LIMIT),
            &Overrides::default(),
        );
        assert_eq!(fits.fd_reserve, 800);
        assert_eq!(fits.segment_handle_fd_share, 14 * MIN_SHARD_SLOT_FDS);
        check_descriptors(&fits).expect("fourteen shards fit the default limit");

        let over = resolve(
            &probe_with_fds(8 * GIB, 15, DEFAULT_FD_SOFT_LIMIT),
            &Overrides::default(),
        );
        assert_eq!(over.fd_reserve, 816);
        assert_eq!(over.segment_handle_fd_share, 52);
        let refusal = check_descriptors(&over).expect_err("fifteen shards do not");
        assert_eq!(
            refusal,
            DescriptorShortfall {
                fd_soft_limit: DEFAULT_FD_SOFT_LIMIT,
                fd_reserve: over.fd_reserve,
                segment_handle_fd_share: over.segment_handle_fd_share,
                shards: 15,
                needed: 15 * MIN_SHARD_SLOT_FDS,
            }
        );
        let message = refusal.to_string();
        assert!(message.contains("descriptor soft limit 1024"), "{message}");
        assert!(message.contains("15 shards need 60"), "{message}");

        // The same fifteen shards boot once the limit is raised.
        let raised = resolve(&probe_with_fds(8 * GIB, 15, 4096), &Overrides::default());
        check_descriptors(&raised).expect("fifteen shards fit a raised limit");
    }

    #[test]
    fn fd_share_the_connection_cap_follows_the_limit() {
        let at = |fds: usize| resolve(&probe_with_fds(16 * GIB, 1, fds), &Overrides::default());
        let small = at(DEFAULT_FD_SOFT_LIMIT);
        let after = DEFAULT_FD_SOFT_LIMIT - small.fd_reserve;
        assert_eq!(
            small.max_connections,
            (after - small.segment_handle_fd_share) / CONNECTION_FD_DIVISOR
        );
        assert_eq!(small.max_connections, (1024 - 592 - 108) / 2);

        // A raised limit buys connections up to the ceiling and no further.
        let raised = at(4096);
        assert!(raised.max_connections > small.max_connections);
        assert_eq!(raised.max_connections, (4096 - 592 - 876) / 2);
        assert_eq!(at(65_536).max_connections, MAX_CONNECTIONS);
        assert_eq!(at(usize::MAX).max_connections, MAX_CONNECTIONS);

        // A limit that does not cover the reserve still leaves the floor,
        // never the zero the gate would read as no cap.
        assert_eq!(at(10).max_connections, MIN_CONNECTIONS);
        assert_eq!(
            MachineBounds::default().max_connections,
            resolve(
                &Probe {
                    fd_soft_limit: Some(DEFAULT_FD_SOFT_LIMIT),
                    ..Probe::unconfigured()
                },
                &Overrides::default()
            )
            .max_connections
        );
    }

    #[test]
    fn fd_share_reserve_share_and_connections_stay_inside_the_limit() {
        let mut held_over = 0;
        for shards in 1..=64usize {
            for fds in GRID_FD_LIMITS {
                let machine = resolve(&probe_with_fds(8 * GIB, shards, fds), &Overrides::default());
                if check_descriptors(&machine).is_err() {
                    continue;
                }
                let held =
                    machine.fd_reserve + machine.segment_handle_fd_share + machine.max_connections;
                assert!(
                    held <= fds,
                    "{shards} shards at {fds} descriptors hold {held}: reserve {}, share {}, \
                     connections {}",
                    machine.fd_reserve,
                    machine.segment_handle_fd_share,
                    machine.max_connections
                );
                assert!(machine.max_connections >= MIN_CONNECTIONS);
                held_over += 1;
            }
        }
        // Every shard count fits the two server-sized limits.
        assert!(held_over >= 64 * 2, "only {held_over} machines fit");
    }

    #[test]
    fn slot_fds_no_registry_value_is_ever_zero() {
        for (shards, gib, _, b) in registry_grid() {
            let at = format!("{shards} shards on {gib} GiB");
            assert!(b.max_resident() >= MIN_RESIDENT_SPACES, "{at}");
            assert!(b.segment_handles_per_slot() >= 1, "{at}");
            assert!(b.segment_index_bytes_per_slot() > 0, "{at}");
            assert!(b.slot_cache_bytes() > 0, "{at}");
            assert!(b.open_waiters() >= 1, "{at}");
            assert!(b.read_capacity() >= 1, "{at}");
        }
        let unsensed = space_registry_at(0, 0);
        assert_eq!(unsensed.max_resident(), MIN_RESIDENT_SPACES);
        assert_eq!(
            unsensed.segment_handles_per_slot(),
            MAX_SEGMENT_HANDLES_PER_SLOT
        );
        assert_eq!(unsensed.segment_index_bytes_per_slot(), 256 * 1024);
    }

    #[test]
    fn slot_fds_the_handle_floor_lowers_residency_rather_than_the_limit() {
        // 16 GiB on 8 shards at 1728 descriptors: the reserve is 704, so the
        // share is 256 and a shard's 32 hold only 16 spaces at two each,
        // though the memory pays for 48.
        let machine = resolve(&probe_with_fds(16 * GIB, 8, 1728), &Overrides::default());
        assert_eq!(machine.fd_reserve, 704);
        assert_eq!(machine.segment_handle_fd_share, 256);
        let memory_only = machine.space_records_cache_share_bytes
            / slot_charge(
                (machine.space_records_cache_share_bytes / SPACE_SLOT_CACHE_DIVISOR)
                    .clamp(MIN_SPACE_SLOT_CACHE_BYTES, MAX_SPACE_SLOT_CACHE_BYTES),
                (machine.space_records_cache_share_bytes / SPACE_SLOT_CACHE_DIVISOR)
                    .clamp(MIN_SPACE_SLOT_CACHE_BYTES, MAX_SPACE_SLOT_CACHE_BYTES)
                    / SEGMENT_INDEX_SLOT_DIVISOR,
            );
        let b = space_registry_bounds(&machine, machine.requests_per_shard);
        assert!(memory_only > 16, "memory pays for {memory_only}");
        assert_eq!(b.max_resident(), 16);
        assert_eq!(b.segment_handles_per_slot(), 1);
        assert_eq!(b.slot_fds(), 2);

        // One shard on the same memory keeps what memory pays for and spends
        // the spare descriptors on segment handles: 389 over 50 spaces, once
        // the limit covers its 592-descriptor reserve.
        let one = resolve(&probe_with_fds(16 * GIB, 1, 2148), &Overrides::default());
        assert_eq!(one.segment_handle_fd_share, 389);
        let b = space_registry_bounds(&one, one.requests_per_shard);
        assert_eq!(b.max_resident(), 50);
        assert_eq!(b.segment_handles_per_slot(), 6);
    }

    #[test]
    fn space_registry_segment_indexes_are_charged_to_the_slot() {
        let a = resolve(&probe(16 * GIB, 8, 2), &Overrides::default());
        let slots = space_registry_bounds(&a, a.requests_per_shard);
        assert_eq!(
            slots.segment_index_bytes_per_slot(),
            slots.slot_cache_bytes() / 4
        );
        assert_eq!(
            slots.slot_charge_bytes(),
            slots.slot_cache_bytes() + slots.segment_index_bytes_per_slot() + 256 * 1024
        );
        assert!(
            slots.max_resident() as u64 * slots.slot_charge_bytes()
                <= a.space_records_cache_share_bytes
        );
    }

    #[test]
    fn slot_store_carries_the_registry_slot_values() {
        for (shards, gib) in [(1, 2), (1, 64), (8, 16), (32, 8), (64, 64)] {
            let machine = resolve(&probe(gib * GIB, 64, shards), &Overrides::default());
            let b = space_registry_bounds(&machine, machine.requests_per_shard);
            let store = b.slot_store();
            assert_eq!(store.page_cache_bytes().get() as u64, b.slot_cache_bytes());
            assert_eq!(store.segment_handles().get(), b.segment_handles_per_slot());
            assert_eq!(
                store.segment_index_bytes().get() as u64,
                b.segment_index_bytes_per_slot()
            );
            assert_eq!(store.read_keys().get(), b.read_keys_per_slot());
            assert_eq!(SlotStoreBounds::for_machine(&machine), store);
            assert_eq!(space_registry_bounds(&machine, 1).slot_store(), store);
        }
    }

    #[test]
    fn slot_store_warm_vector_rows_fit_one_page_cache_within_bounds() {
        assert_eq!(WARM_VECTOR_ROW_BYTES, 4145);
        let store_at = |share| space_registry_at(share, 15).slot_store();
        for share in [0, MIB, 64 * MIB, GIB, 4 * GIB, 64 * GIB, u64::MAX] {
            let store = store_at(share);
            let page_cache = store.page_cache_bytes().get() as u64;
            let rows = store.warm_vector_rows().get();
            let derived =
                (page_cache / WARM_VECTOR_INDEXES_PER_SLOT / WARM_VECTOR_ROW_BYTES) as usize;
            assert_eq!(rows, derived.max(MIN_WARM_VECTOR_ROWS), "share {share}");
            assert!(rows >= MIN_WARM_VECTOR_ROWS, "share {share}");
            if derived >= MIN_WARM_VECTOR_ROWS {
                assert!(
                    rows as u64 * WARM_VECTOR_INDEXES_PER_SLOT * WARM_VECTOR_ROW_BYTES
                        <= page_cache,
                    "share {share}"
                );
            }
            assert_eq!(
                store.warm_vector_bytes(),
                warm_vector_bytes(store.warm_vector_rows())
            );
        }
        assert_eq!(store_at(0).warm_vector_rows().get(), MIN_WARM_VECTOR_ROWS);
        assert_eq!(store_at(GIB).warm_vector_rows().get(), 2023);
        assert_eq!(
            store_at(u64::MAX).warm_vector_rows().get(),
            (MAX_SPACE_SLOT_CACHE_BYTES / WARM_VECTOR_INDEXES_PER_SLOT / WARM_VECTOR_ROW_BYTES)
                as usize
        );
        let store = store_at(GIB);
        assert!(store.warm_vector_bytes() <= store.page_cache_bytes().get() as u64);
        let owner = store.with_page_cache_bytes(NonZeroUsize::MIN);
        assert_eq!(owner.warm_vector_rows(), store.warm_vector_rows());
    }

    #[test]
    fn slot_store_page_cache_override_keeps_the_segment_bounds() {
        let store =
            SlotStoreBounds::for_machine(&resolve(&probe(16 * GIB, 8, 2), &Overrides::default()));
        let cache = NonZeroUsize::new(3 * 1024 * 1024).unwrap();
        let owner = store.with_page_cache_bytes(cache);
        assert_eq!(owner.page_cache_bytes(), cache);
        assert_eq!(owner.segment_handles(), store.segment_handles());
        assert_eq!(owner.segment_index_bytes(), store.segment_index_bytes());
        assert_eq!(owner.read_keys(), store.read_keys());
        assert_eq!(
            SlotStoreBounds::default(),
            SlotStoreBounds::for_machine(&MachineBounds::default())
        );
    }
}
