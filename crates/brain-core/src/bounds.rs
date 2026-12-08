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

use std::sync::OnceLock;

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

/// The group-commit batch budget a shard runs with when the operator sets
/// none.
///
/// Fifteen write records. The machine does not inform this figure: a shard is
/// one executor thread writing to one segment through one fsync stream, so
/// neither cores nor memory move the point at which batching stops paying.
/// What an operator buys by raising it is throughput against commit latency,
/// which is why it is an override rather than a derivation.
pub const DEFAULT_WAL_BATCH_BYTES: usize = 60 * 1024;

/// The smallest group-commit batch budget a shard will run with.
///
/// Two write records. One reproduces serial dispatch — every request waits for
/// the one before it to be durable — and zero admits no request at all and
/// wedges the shard.
pub const MIN_WAL_BATCH_BYTES: usize = 2 * WAL_RECORD_BUDGET_BYTES;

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
/// Two. At the shipped fifteen-slot lane that gives thirty, which is the
/// measured-good point of the table on [`LLM_FANOUT_FLOOR`] and more than four
/// times below the width that returned 503.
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

/// Memories whose preparation may be resident at once on one shard, whatever
/// the machine would allow.
///
/// Half the width that returned 503 in the table on [`LLM_FANOUT_FLOOR`].
/// Everything a derivation cycle overlaps shares the shard's single request
/// lane, so the cap is counted in memories rather than in batches.
pub const MEASURED_SAFE_INFLIGHT_MEMORIES: usize = 64;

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

/// The fewest distinct provider endpoints this process keeps a connection
/// pool for. A deployment serving a handful of tenant endpoints keeps every
/// one of them warm, so the smallest box still holds eight rather than
/// reconnecting per call.
pub const MIN_PROVIDER_TRANSPORTS: usize = 8;

/// The most distinct provider endpoints this process keeps a connection pool
/// for. Each pooled transport holds up to four idle sockets per host, so 128
/// endpoints occupy 512 descriptors — half the 1024-descriptor soft limit a
/// container ships with, leaving the rest to the shards' data files and
/// io_uring rings.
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

/// The descriptor soft limit every descriptor budget is written against.
///
/// A container ships with 1024 and the process does not read the real limit,
/// so a host that grants more is simply under-used and one that grants less is
/// not handled here.
pub const ASSUMED_FD_SOFT_LIMIT: usize = 1024;

/// Descriptors, across every shard, that resident vector segments may hold
/// open: a quarter of [`ASSUMED_FD_SOFT_LIMIT`]. The provider transports take
/// up to half and the rest is left to the data files and io_uring rings.
pub const SEGMENT_HANDLE_FD_SHARE: usize = ASSUMED_FD_SOFT_LIMIT / 4;

/// The fewest segment handles one resident space holds.
///
/// A space with none reopens its segment for every frame it reads. Four covers
/// the segments a space rotates through while it is read, so the floor wins
/// over the descriptor share when a process runs more shards than the share
/// divides into.
pub const MIN_SEGMENT_HANDLES_PER_RESIDENT: usize = 4;

/// The most segment handles one resident space holds, however few shards share
/// the descriptor budget.
pub const MAX_SEGMENT_HANDLES_PER_RESIDENT: usize = 64;

/// The smallest byte budget for one resident space's segment offset indexes.
///
/// One MiB. A budget of zero would index no segment and send every read down
/// the unindexed path.
pub const MIN_SEGMENT_INDEX_BYTES: u64 = 1024 * 1024;

/// The largest byte budget for one resident space's segment offset indexes.
pub const MAX_SEGMENT_INDEX_BYTES: u64 = 256 * 1024 * 1024;

/// The fraction of a shard's per-space share that segment offset indexes may
/// occupy, as a divisor: a sixteenth. The indexes ride inside the per-space
/// share the machine sensor already reserves, so no new slice of memory is
/// promised.
pub const SEGMENT_INDEX_SHARE_DIVISOR: u64 = 16;

/// A fan-out that does not fit inside the in-flight ceiling launches no
/// micro-batch at all, so the ceiling can never be the narrower of the two.
const _: () = assert!(
    LLM_FANOUT_FLOOR <= MEASURED_SAFE_INFLIGHT_MEMORIES,
    "the in-flight ceiling must admit at least one micro-batch at the \
     narrowest measured fan-out"
);

/// A forward pass carries memories from the micro-batch it was handed, so the
/// saturation point cannot exceed the narrowest fan-out the machine derives.
const _: () = assert!(
    CLASSIFIER_GEMM_SATURATION <= LLM_FANOUT_FLOOR,
    "a forward pass cannot carry more memories than a micro-batch holds"
);

/// The smallest group-commit batch must still admit the two requests a shard
/// needs to dispatch concurrently.
const _: () = assert!(
    MIN_WAL_BATCH_BYTES / WAL_RECORD_BUDGET_BYTES >= 2,
    "a shard admitting fewer than two requests at once reproduces serial \
     dispatch"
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
    2 * MIN_TENANT_LLM_CALLS <= MIN_WAL_BATCH_BYTES / WAL_RECORD_BUDGET_BYTES,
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
    /// Bytes the per-space HNSW graphs on one shard may occupy, before any
    /// floor. The share rule belongs to the server's machine sensor; this is
    /// its result.
    pub space_graph_share_bytes: Option<u64>,
    /// Bytes the per-space record stores' page caches may occupy, summed over
    /// every shard, before any floor. The share rule belongs to the server's
    /// machine sensor; this is its result.
    pub space_records_cache_share_bytes: Option<u64>,
    /// Shards this deployment runs. Every per-shard bound divides the
    /// process's cores and memory by it.
    pub shards: usize,
    /// Blocking threads one shard's executor runs. Offloaded work — an embed,
    /// a classifier pass, a lexical commit — occupies one for its whole
    /// duration.
    pub blocking_pool_width: usize,
    /// Lexical index writers one shard holds. Every per-writer bound divides
    /// the process's share by this times the shard count.
    pub text_writers_per_shard: usize,
}

impl Probe {
    /// What a process that senses nothing reports: no memory reading, one
    /// shard, and glommio's own one-thread blocking pool. Cores are read from
    /// the host, which needs no cascade and no platform branch.
    ///
    /// This is what benchmarks, tooling and tests resolve against. A server
    /// replaces every field from its own sensing before it installs.
    #[must_use]
    pub fn unconfigured() -> Self {
        Self {
            cores: std::thread::available_parallelism()
                .ok()
                .map(std::num::NonZeroUsize::get),
            available_memory_bytes: None,
            derivation_share_bytes: None,
            metadata_cache_share_bytes: None,
            llm_cache_share_bytes: None,
            text_writer_heap_share_bytes: None,
            space_graph_share_bytes: None,
            space_records_cache_share_bytes: None,
            shards: 1,
            blocking_pool_width: 1,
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
    /// Bytes the WAL group-commit batch may accumulate before it flushes.
    /// Trades commit latency for write throughput, and sets how many requests
    /// a shard admits at once.
    pub wal_batch_bytes: Option<usize>,
    /// Provider calls one derivation micro-batch issues at once. Replaces what
    /// the derivation share would have allowed, and is still held to the
    /// shard's request lane and to the residency the write path was measured
    /// to tolerate.
    pub llm_fanout: Option<usize>,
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
    /// Shards this deployment runs.
    pub shards: usize,
    /// Cores one shard may claim. An unknown core count yields one.
    pub cores_per_shard: usize,
    /// Blocking threads one shard's executor runs.
    pub blocking_pool_width: usize,
    /// Lexical index writers one shard holds.
    pub text_writers_per_shard: usize,
    /// Embedding forward passes one shard may have inside its model at once.
    /// A pass that runs on the calling thread holds a blocking lane for its
    /// whole duration, so a shard may run as many as it has lanes.
    pub embed_passes_per_shard: usize,
    /// Bytes the WAL group-commit batch accumulates before it flushes.
    pub wal_batch_bytes: usize,
    /// Requests one shard admits and dispatches at once.
    pub requests_per_shard: usize,
    /// Requests this process admits at once, across every shard.
    pub max_requests_in_flight: usize,
    /// Memories in one batched classifier forward pass. Never more than the
    /// micro-batch it is handed.
    pub classifier_batch: usize,
    /// Provider calls one derivation micro-batch issues at once, which is also
    /// the micro-batch's width.
    pub llm_fanout: usize,
    /// Memories whose preparation may be resident at once on one shard, across
    /// every overlapping micro-batch of a derivation cycle.
    pub inflight_memories: usize,
    /// Distinct provider endpoints this process holds a connection pool for.
    /// A pool beyond this is evicted rather than kept, so the descriptors the
    /// transports occupy do not grow with the tenants that registered an
    /// endpoint.
    pub provider_transports_max: usize,
    /// Provider calls one tenant may have in flight at once, per shape. A
    /// tenant's derivation calls and its write-path embeds hold separate
    /// slots, so the two shapes together are twice this and still at most
    /// half of [`MachineBounds::max_requests_in_flight`]. A tenant at the cap
    /// waits for its own calls rather than occupying capacity another
    /// tenant's write needs.
    pub tenant_llm_calls: usize,
    /// Bytes one tenant may hold in flight against its provider endpoint. A
    /// ceiling on one tenant's share of
    /// [`MachineBounds::derivation_budget_bytes`], not a budget of its own:
    /// every byte is still admitted against the one budget.
    pub tenant_llm_budget_bytes: u64,
    /// Bytes one shard's metadata page cache grows to before redb evicts.
    /// Per database, and every shard opens one.
    pub metadata_page_cache_bytes: u64,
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
    /// Workers the connection runtime runs.
    pub conn_worker_threads: usize,
    /// Workers provider HTTP runs.
    pub provider_worker_threads: usize,
    /// Workers the glommio-to-tokio bridge runs.
    pub bridge_worker_threads: usize,
    /// Threads this process's runtime tiers run at once: one executor per
    /// shard plus every runtime's workers.
    pub runtime_threads_total: usize,
    /// Blocking threads this process's shard executors run at once.
    ///
    /// Reported rather than counted against the cores: a lane is parked until
    /// a shard offloads to it, and the width exists so one multi-second item
    /// cannot monopolise the pool. What bounds the work inside those lanes is
    /// [`MachineBounds::embed_passes_per_shard`], which is held to the pool's
    /// own width.
    pub blocking_threads_total: usize,
    /// Segment file descriptors one resident space may hold open, counted in
    /// handles. Every shard holds one resident space, so the shards together
    /// stay inside [`SEGMENT_HANDLE_FD_SHARE`] unless the floor wins. Never
    /// zero.
    pub segment_handles_per_resident: usize,
    /// Bytes one resident space's segment offset indexes may occupy. A segment
    /// whose index would pass it is read without an index. Never zero.
    pub segment_index_bytes: u64,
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
    /// shard cannot run more passes than it has lanes: the surplus queues
    /// inside the pool, amortises nothing, and delays the pass in front of it.
    #[error(
        "embed_passes_per_shard {passes} exceeds blocking_pool_width {width}: \
         the surplus passes would queue inside the pool"
    )]
    EmbedPassesExceedPool { passes: usize, width: usize },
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
    /// A tenant at its in-flight cap must still leave room for another
    /// tenant's write, so one tenant can never hold more than half the
    /// requests the process admits.
    #[error(
        "tenant_llm_calls {tenant} exceeds half of max_requests_in_flight \
         {in_flight}: one tenant could occupy the capacity every other \
         tenant's write needs"
    )]
    TenantCallsExceedHalfTheLane { tenant: usize, in_flight: usize },
    /// A tenant's byte ceiling is a share of the one derivation budget, so a
    /// ceiling past half of it leaves no room for a second tenant.
    #[error(
        "tenant_llm_budget_bytes {tenant} exceeds half of \
         derivation_budget_bytes {budget}: one tenant could hold the budget \
         every other tenant's call draws on"
    )]
    TenantBudgetExceedsHalfTheBudget { tenant: u64, budget: u64 },
    /// Every request the process admits may be in flight against a distinct
    /// endpoint. Fewer pooled transports than that makes a pool eviction the
    /// normal case, and every call then pays a fresh handshake.
    #[error(
        "provider_transports_max {transports} is below the {wanted} endpoints \
         max_requests_in_flight {in_flight} could be serving at once"
    )]
    TransportsBelowRequestLane {
        transports: usize,
        wanted: usize,
        in_flight: usize,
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

// ---------------------------------------------------------------------------
// The rule
// ---------------------------------------------------------------------------

/// Requests one shard admits at once, given its group-commit batch budget.
///
/// A request is admitted only if its write record fits in the batch the shard
/// is accumulating, so the batch budget is what decides the lane's width.
/// Never below two: one reproduces serial dispatch and zero wedges the shard.
#[must_use]
pub fn requests_per_shard_for(wal_batch_bytes: usize) -> usize {
    (wal_batch_bytes / WAL_RECORD_BUDGET_BYTES).max(2)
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
    let blocking_pool_width = probe.blocking_pool_width.max(1);
    let text_writers_per_shard = probe.text_writers_per_shard.max(1);
    let derivation_share_bytes = probe.derivation_share_bytes.unwrap_or(0);

    let wal_batch_bytes = overrides
        .wal_batch_bytes
        .unwrap_or(DEFAULT_WAL_BATCH_BYTES)
        .max(MIN_WAL_BATCH_BYTES);
    let requests_per_shard = requests_per_shard_for(wal_batch_bytes);

    // Memories the derivation share can hold prepared at once. Zero when
    // memory could not be sensed, which puts every bound derived from it on
    // its floor.
    let affordable =
        usize::try_from(derivation_share_bytes / PER_MEMORY_PREP_BYTES).unwrap_or(usize::MAX);

    // The lane is the limit and the measured floor is a preference, so the
    // ceilings are applied after it: a shard admitting two requests runs a
    // fan-out of four however wide the measurement would prefer. One
    // micro-batch is never wider than the residency the shard was measured to
    // tolerate, whatever an operator widens the lane to.
    let llm_fanout = overrides
        .llm_fanout
        .unwrap_or_else(|| affordable.max(LLM_FANOUT_FLOOR))
        .max(1)
        .min(LLM_FANOUT_LANES.saturating_mul(requests_per_shard))
        .min(MEASURED_SAFE_INFLIGHT_MEMORIES);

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
    let derivation_budget_bytes = derivation_share_bytes.max(MIN_DERIVATION_BUDGET_BYTES);
    let max_requests_in_flight = requests_per_shard.saturating_mul(shards);

    // A transport earns its sockets only while a call is in flight on it, and
    // the process admits `max_requests_in_flight` at once, so endpoints past
    // the lane cannot all be serving.
    let provider_transports_max =
        max_requests_in_flight.clamp(MIN_PROVIDER_TRANSPORTS, MAX_PROVIDER_TRANSPORTS);
    // A quarter of the process each, so four saturating tenants are needed to
    // fill it and a second tenant always fits beside the first. One call is
    // held however narrow the lane, because a tenant that may hold none
    // completes no stage.
    let tenant_llm_calls =
        (max_requests_in_flight / TENANT_SHARE_DIVISOR).max(MIN_TENANT_LLM_CALLS);
    let tenant_llm_budget_bytes = derivation_budget_bytes / TENANT_SHARE_DIVISOR as u64;

    MachineBounds {
        cores: probe.cores,
        available_memory_bytes: probe.available_memory_bytes,
        derivation_share_bytes,
        derivation_budget_bytes,
        shards,
        cores_per_shard,
        blocking_pool_width,
        text_writers_per_shard,
        embed_passes_per_shard: blocking_pool_width,
        wal_batch_bytes,
        requests_per_shard,
        max_requests_in_flight,
        classifier_batch: CLASSIFIER_GEMM_SATURATION.min(llm_fanout),
        llm_fanout,
        // A cycle must be able to launch at least one micro-batch, so the
        // in-flight ceiling never falls below the fan-out it has to admit.
        inflight_memories: affordable
            .min(MEASURED_SAFE_INFLIGHT_MEMORIES)
            .max(llm_fanout),
        provider_transports_max,
        tenant_llm_calls,
        tenant_llm_budget_bytes,
        // Per database and per writer. Each divides the process-wide share,
        // so whatever the shard count the stores together ask for the share
        // and no more — except where a floor wins, which a box too small for
        // the fraction overshoots deliberately.
        metadata_page_cache_bytes: per_unit_share(
            probe.metadata_cache_share_bytes,
            shards,
            MIN_METADATA_PAGE_CACHE_BYTES,
        ),
        llm_page_cache_bytes: per_unit_share(
            probe.llm_cache_share_bytes,
            shards,
            MIN_LLM_PAGE_CACHE_BYTES,
        ),
        text_writer_heap_bytes: per_unit_share(
            probe.text_writer_heap_share_bytes,
            shards.saturating_mul(text_writers_per_shard),
            MIN_TEXT_WRITER_HEAP_BYTES,
        )
        .min(MAX_TEXT_WRITER_HEAP_BYTES),
        space_records_cache_share_bytes: per_unit_share(
            probe.space_records_cache_share_bytes,
            shards,
            0,
        ),
        // The connection tier is served first because it is the only one on
        // every request's path; the other two carry work that is a socket wait.
        conn_worker_threads,
        provider_worker_threads,
        bridge_worker_threads,
        runtime_threads_total: shards
            + conn_worker_threads
            + provider_worker_threads
            + bridge_worker_threads,
        blocking_threads_total: shards.saturating_mul(blocking_pool_width),
        segment_handles_per_resident: (SEGMENT_HANDLE_FD_SHARE / shards).clamp(
            MIN_SEGMENT_HANDLES_PER_RESIDENT,
            MAX_SEGMENT_HANDLES_PER_RESIDENT,
        ),
        // The share is per process; one resident space per shard divides it.
        segment_index_bytes: (per_unit_share(probe.space_graph_share_bytes, shards, 0)
            / SEGMENT_INDEX_SHARE_DIVISOR)
            .clamp(MIN_SEGMENT_INDEX_BYTES, MAX_SEGMENT_INDEX_BYTES),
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
/// that owns the percentages. The shard executors' blocking pools are not in
/// this thread tally: a lane is parked until a shard offloads to it.
pub fn check(bounds: &MachineBounds) -> Result<(), Violation> {
    if bounds.embed_passes_per_shard > bounds.blocking_pool_width {
        return Err(Violation::EmbedPassesExceedPool {
            passes: bounds.embed_passes_per_shard,
            width: bounds.blocking_pool_width,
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
    if bounds.tenant_llm_calls.saturating_mul(2) > bounds.max_requests_in_flight {
        return Err(Violation::TenantCallsExceedHalfTheLane {
            tenant: bounds.tenant_llm_calls,
            in_flight: bounds.max_requests_in_flight,
        });
    }
    if bounds.tenant_llm_budget_bytes.saturating_mul(2) > bounds.derivation_budget_bytes {
        return Err(Violation::TenantBudgetExceedsHalfTheBudget {
            tenant: bounds.tenant_llm_budget_bytes,
            budget: bounds.derivation_budget_bytes,
        });
    }
    let wanted = bounds.max_requests_in_flight.min(MAX_PROVIDER_TRANSPORTS);
    if bounds.provider_transports_max < wanted {
        return Err(Violation::TransportsBelowRequestLane {
            transports: bounds.provider_transports_max,
            wanted,
            in_flight: bounds.max_requests_in_flight,
        });
    }
    let tiers = bounds.shards
        + bounds.conn_worker_threads
        + bounds.provider_worker_threads
        + bounds.bridge_worker_threads;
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

// ---------------------------------------------------------------------------
// The per-space owner registry
// ---------------------------------------------------------------------------

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;

/// Fewest foreground jobs one space's write lane queues. One would turn every
/// second writer to a space into a busy answer.
const MIN_SPACE_LANE_DEPTH: usize = 2;

/// Most foreground jobs one space's write lane queues, however wide the
/// shard's request lane.
const MAX_SPACE_LANE_DEPTH: usize = 64;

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

/// Most spaces one shard replays at once during recovery.
const MAX_REPLAY_SPACES: usize = 8;

/// Read payload keys one resident space caches.
const SPACE_READ_KEYS_PER_SLOT: usize = 64;

/// Write payload keys one resident space caches.
const SPACE_WRITE_KEYS_PER_SLOT: usize = 16;

/// How long a foreground write may wait in a space's lane before it is
/// answered with backpressure.
const SPACE_LANE_MAX_WAIT_MS: u64 = 2_000;

/// What one shard's per-space owner registry may hold and queue.
///
/// Derived from the shard's request lane and its slice of the space record
/// cache share by [`space_registry_bounds`], and nowhere else. Every value is
/// at or above its floor, so a registry built from it always admits a space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SpaceRegistryBounds {
    lane_depth: usize,
    lane_max_wait_ms: u64,
    read_capacity: usize,
    slot_cache_bytes: u64,
    max_resident: usize,
    cold_opens: usize,
    open_waiters: usize,
    max_faulted: usize,
    replay_slots: usize,
    read_keys_per_slot: usize,
    write_keys_per_slot: usize,
}

impl SpaceRegistryBounds {
    /// Foreground jobs one space's write lane queues. About half the shard's
    /// request lane, so one hot space leaves the rest free for other spaces.
    #[must_use]
    pub fn lane_depth(&self) -> usize {
        self.lane_depth
    }

    /// Milliseconds a foreground write may wait in a space's lane before it is
    /// answered with backpressure.
    #[must_use]
    pub fn lane_max_wait_ms(&self) -> u64 {
        self.lane_max_wait_ms
    }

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
    /// page cache plus its per-store state.
    #[must_use]
    pub fn slot_charge_bytes(&self) -> u64 {
        self.slot_cache_bytes + SPACE_SLOT_OVERHEAD_BYTES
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

    /// Requests that may wait for a cold open to finish. One lane's worth.
    #[must_use]
    pub fn open_waiters(&self) -> usize {
        self.open_waiters
    }

    /// Faulted spaces one shard remembers.
    #[must_use]
    pub fn max_faulted(&self) -> usize {
        self.max_faulted
    }

    /// Spaces one shard replays at once during recovery. Never more than it
    /// may keep resident.
    #[must_use]
    pub fn replay_slots(&self) -> usize {
        self.replay_slots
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

/// Size one shard's per-space owner registry.
///
/// `requests_in_flight` is the number of requests the shard dispatches at
/// once. The space record budget is the shard's slice of
/// [`MachineBounds::space_records_cache_share_bytes`]: each resident space's
/// page cache is a sixty-fourth of it, between 1 MiB and 64 MiB, and the shard
/// keeps as many spaces resident as the budget pays for at that cache plus
/// 256 KiB of per-store state, between 2 and 1024.
#[must_use]
pub fn space_registry_bounds(
    machine: &MachineBounds,
    requests_in_flight: usize,
) -> SpaceRegistryBounds {
    let share = machine.space_records_cache_share_bytes;
    let lane_depth = (requests_in_flight / 2).clamp(MIN_SPACE_LANE_DEPTH, MAX_SPACE_LANE_DEPTH);
    let slot_cache_bytes = (share / SPACE_SLOT_CACHE_DIVISOR)
        .clamp(MIN_SPACE_SLOT_CACHE_BYTES, MAX_SPACE_SLOT_CACHE_BYTES);
    let affordable = share / (slot_cache_bytes + SPACE_SLOT_OVERHEAD_BYTES);
    let max_resident = usize::try_from(affordable)
        .unwrap_or(usize::MAX)
        .clamp(MIN_RESIDENT_SPACES, MAX_RESIDENT_SPACES);
    SpaceRegistryBounds {
        lane_depth,
        lane_max_wait_ms: SPACE_LANE_MAX_WAIT_MS,
        read_capacity: requests_in_flight.saturating_add(SPACE_BACKGROUND_READERS),
        slot_cache_bytes,
        max_resident,
        cold_opens: SPACE_COLD_OPENS,
        open_waiters: lane_depth,
        max_faulted: MAX_FAULTED_SPACES,
        replay_slots: MAX_REPLAY_SPACES.min(max_resident),
        read_keys_per_slot: SPACE_READ_KEYS_PER_SLOT,
        write_keys_per_slot: SPACE_WRITE_KEYS_PER_SLOT,
    }
}

// ---------------------------------------------------------------------------
// The process-wide value
// ---------------------------------------------------------------------------

static BOUNDS: OnceLock<MachineBounds> = OnceLock::new();

/// Install the sizing values this process runs with. First call wins.
///
/// Must run before any shard opens a file: every consumer reads the table
/// once, and a shard that opened its WAL against a different batch budget
/// would admit a different number of requests than the process reports.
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
            space_graph_share_bytes: Some(memory_bytes / 100 * 5),
            space_records_cache_share_bytes: Some(memory_bytes / 100 * 10),
            shards,
            blocking_pool_width: 2,
            text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
        }
    }

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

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
        assert_eq!(small.max_requests_in_flight, 15);
        assert_eq!(large.max_requests_in_flight, 135);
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
                space_graph_share_bytes: None,
                space_records_cache_share_bytes: None,
                shards: 1,
                blocking_pool_width: 1,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(bounds.cores_per_shard, 1);
        assert_eq!(bounds.derivation_share_bytes, 0);
        assert_eq!(
            bounds.llm_fanout, LLM_FANOUT_FLOOR,
            "an unsensed machine runs the narrowest measured-good fan-out"
        );
        assert_eq!(
            bounds.inflight_memories, LLM_FANOUT_FLOOR,
            "exactly one micro-batch is resident, which is what guarantees \
             progress"
        );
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
        assert_eq!(bounds.max_requests_in_flight, bounds.requests_per_shard);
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
    fn the_default_lane_reproduces_the_measured_good_fanout() {
        // The table on LLM_FANOUT_FLOOR measures 8 at 20/min, 32 at 40/min,
        // and 503s at 128. At the shipped group-commit budget the resolved
        // fan-out must sit at the 32 point and nowhere near 128.
        let bounds = resolve(&probe(8 * GIB, 4, 1), &Overrides::default());
        assert_eq!(bounds.requests_per_shard, 15);
        assert_eq!(bounds.llm_fanout, 30);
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
    fn the_fanout_never_reaches_the_width_that_returned_503() {
        // Walk the lane from its floor to a budget far past anything an
        // operator would set, and no resolved fan-out may reach 128.
        for kib in [8usize, 60, 256, 1024, 8192] {
            let bounds = resolve(
                &probe(24 * GIB, 10, 1),
                &Overrides {
                    wal_batch_bytes: Some(kib * 1024),
                    ..Overrides::default()
                },
            );
            assert!(
                bounds.llm_fanout < 128,
                "a {kib} KiB group-commit budget resolved a fan-out of {} , \
                 which is the width the write path returned 503 at",
                bounds.llm_fanout
            );
        }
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
    fn the_request_lane_follows_an_overridden_group_commit_budget() {
        let base = resolve(&probe(8 * GIB, 4, 1), &Overrides::default());
        let doubled = resolve(
            &probe(8 * GIB, 4, 1),
            &Overrides {
                wal_batch_bytes: Some(DEFAULT_WAL_BATCH_BYTES * 2),
                ..Overrides::default()
            },
        );
        assert_eq!(base.requests_per_shard, 15);
        assert_eq!(
            doubled.requests_per_shard, 30,
            "doubling the commit budget must double the lane"
        );
        assert_eq!(doubled.max_requests_in_flight, 30);
        assert!(
            doubled.llm_fanout > base.llm_fanout,
            "a wider lane admits a wider fan-out"
        );
    }

    #[test]
    fn an_override_below_the_floor_is_clamped_to_two_requests() {
        let bounds = resolve(
            &probe(8 * GIB, 4, 1),
            &Overrides {
                wal_batch_bytes: Some(1),
                ..Overrides::default()
            },
        );
        assert_eq!(bounds.wal_batch_bytes, MIN_WAL_BATCH_BYTES);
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
        check(&bounds).expect("a clamped override resolves consistently");
    }

    #[test]
    fn a_zero_override_cannot_wedge_the_shard() {
        let bounds = resolve(
            &probe(8 * GIB, 4, 1),
            &Overrides {
                wal_batch_bytes: Some(0),
                ..Overrides::default()
            },
        );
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
                space_graph_share_bytes: None,
                space_records_cache_share_bytes: None,
                shards: 9,
                blocking_pool_width: 1,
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
        assert_eq!(
            bounds.metadata_page_cache_bytes,
            (memory / 100 * 15) / shards as u64
        );
        assert_eq!(
            bounds.llm_page_cache_bytes,
            (memory / 100 * 5) / shards as u64
        );
        assert_eq!(
            bounds.text_writer_heap_bytes,
            (memory / 10) / (shards * TEXT_WRITERS_PER_SHARD) as u64
        );
    }

    /// One shard opening the only database keeps the whole cache share.
    #[test]
    fn one_shard_takes_the_whole_store_share() {
        let memory = 24 * GIB;
        let bounds = resolve(&probe(memory, 10, 1), &Overrides::default());
        assert_eq!(bounds.metadata_page_cache_bytes, memory / 100 * 15);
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
                space_graph_share_bytes: None,
                space_records_cache_share_bytes: None,
                shards: 1,
                blocking_pool_width: 2,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(
            bounds.llm_fanout, LLM_FANOUT_FLOOR,
            "the fan-out floor holds derivation to a width that still makes \
             progress"
        );
        assert_eq!(bounds.inflight_memories, LLM_FANOUT_FLOOR);
    }

    #[test]
    fn the_inflight_ceiling_responds_to_the_share_between_its_bounds() {
        // Between one micro-batch's worth of share and the measured-safe cap,
        // the in-flight ceiling is the memory and nothing else.
        let share = 40 * PER_MEMORY_PREP_BYTES;
        let bounds = resolve(
            &Probe {
                cores: Some(4),
                available_memory_bytes: Some(share * 10),
                derivation_share_bytes: Some(share),
                metadata_cache_share_bytes: None,
                llm_cache_share_bytes: None,
                text_writer_heap_share_bytes: None,
                space_graph_share_bytes: None,
                space_records_cache_share_bytes: None,
                shards: 1,
                blocking_pool_width: 2,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(
            bounds.inflight_memories, 40,
            "the ceiling must bind on the share, not on its own cap"
        );
        assert!(bounds.inflight_memories < MEASURED_SAFE_INFLIGHT_MEMORIES);
    }

    #[test]
    fn the_inflight_ceiling_stops_at_the_measured_safe_width() {
        let bounds = resolve(&probe(24 * GIB, 10, 1), &Overrides::default());
        assert_eq!(bounds.inflight_memories, MEASURED_SAFE_INFLIGHT_MEMORIES);
    }

    // -----------------------------------------------------------------
    // Siblings
    // -----------------------------------------------------------------

    #[test]
    fn the_embed_bound_is_the_pool_width_the_executor_was_built_with() {
        for width in [1usize, 2, 4] {
            let bounds = resolve(
                &Probe {
                    blocking_pool_width: width,
                    ..probe(8 * GIB, 4, 1)
                },
                &Overrides::default(),
            );
            assert_eq!(
                bounds.embed_passes_per_shard, width,
                "a pass holds a lane for its whole duration, so every lane may \
                 hold one"
            );
        }
    }

    #[test]
    fn a_pool_width_of_zero_still_admits_one_pass() {
        let bounds = resolve(
            &Probe {
                blocking_pool_width: 0,
                ..probe(8 * GIB, 4, 1)
            },
            &Overrides::default(),
        );
        assert_eq!(bounds.embed_passes_per_shard, 1);
        assert_eq!(bounds.blocking_pool_width, 1);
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
                space_graph_share_bytes: None,
                space_records_cache_share_bytes: None,
                shards: 1,
                blocking_pool_width: 1,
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
        b.embed_passes_per_shard = b.blocking_pool_width + 1;
        assert_eq!(
            check(&b),
            Err(Violation::EmbedPassesExceedPool {
                passes: b.blocking_pool_width + 1,
                width: b.blocking_pool_width,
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

    /// A lane is parked until a shard offloads to it, so the blocking pool is
    /// reported for the operator rather than counted against a core.
    #[test]
    fn the_blocking_pools_are_reported_but_not_counted_against_the_cores() {
        let bounds = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        assert_eq!(bounds.blocking_threads_total, 18);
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
        b.embed_passes_per_shard = b.blocking_pool_width + 1;
        install(b);
    }

    // -----------------------------------------------------------------
    // Reporting
    // -----------------------------------------------------------------

    #[test]
    fn every_resolved_field_is_reported() {
        // A sizing value that is not reported is one nobody can tell is
        // wrong, which is how all four of this module's predecessors
        // survived. The admin surface serves this serialization.
        let b = resolve(&probe(8 * GIB, 4, 1), &Overrides::default());
        let json = serde_json::to_value(b).expect("bounds serialize");
        for field in [
            "cores",
            "available_memory_bytes",
            "derivation_share_bytes",
            "derivation_budget_bytes",
            "shards",
            "cores_per_shard",
            "blocking_pool_width",
            "text_writers_per_shard",
            "embed_passes_per_shard",
            "wal_batch_bytes",
            "requests_per_shard",
            "max_requests_in_flight",
            "classifier_batch",
            "llm_fanout",
            "inflight_memories",
            "provider_transports_max",
            "tenant_llm_calls",
            "tenant_llm_budget_bytes",
            "metadata_page_cache_bytes",
            "llm_page_cache_bytes",
            "text_writer_heap_bytes",
            "space_records_cache_share_bytes",
            "conn_worker_threads",
            "provider_worker_threads",
            "bridge_worker_threads",
            "runtime_threads_total",
            "blocking_threads_total",
            "segment_handles_per_resident",
            "segment_index_bytes",
        ] {
            assert!(json.get(field).is_some(), "{field} is not reported");
        }
        assert_eq!(
            json.as_object().expect("an object").len(),
            29,
            "a field added to the table must be added to the report"
        );
    }

    #[test]
    fn the_request_lane_rule_is_the_one_the_shard_reads() {
        assert_eq!(requests_per_shard_for(DEFAULT_WAL_BATCH_BYTES), 15);
        assert_eq!(requests_per_shard_for(MIN_WAL_BATCH_BYTES), 2);
        assert_eq!(requests_per_shard_for(0), 2);
        assert_eq!(requests_per_shard_for(DEFAULT_WAL_BATCH_BYTES * 2), 30);
        assert_eq!(
            requests_per_shard_for(
                resolve(&probe(8 * GIB, 4, 1), &Overrides::default()).wal_batch_bytes
            ),
            resolve(&probe(8 * GIB, 4, 1), &Overrides::default()).requests_per_shard,
        );
    }

    // -----------------------------------------------------------------
    // The hosted provider pool
    // -----------------------------------------------------------------

    #[test]
    fn the_pool_caps_resolve_against_the_two_reference_machines() {
        let small = resolve(&probe(512 * MIB, 2, 1), &Overrides::default());
        assert_eq!(small.provider_transports_max, 15);
        assert_eq!(small.tenant_llm_calls, 3);
        assert_eq!(small.tenant_llm_budget_bytes, 13_421_772);

        let large = resolve(&probe(24 * GIB, 10, 9), &Overrides::default());
        assert_eq!(large.provider_transports_max, MAX_PROVIDER_TRANSPORTS);
        assert_eq!(large.tenant_llm_calls, 33);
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
                b.tenant_llm_calls * 2 <= b.max_requests_in_flight,
                "one tenant may hold {} of {} requests",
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
            &probe(512 * MIB, 1, 1),
            &Overrides {
                wal_batch_bytes: Some(0),
                llm_fanout: None,
            },
        );
        assert_eq!(b.max_requests_in_flight, 2);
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
                space_graph_share_bytes: None,
                space_records_cache_share_bytes: None,
                shards: 1,
                blocking_pool_width: 1,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(b.derivation_budget_bytes, MIN_DERIVATION_BUDGET_BYTES);
        assert_eq!(
            b.tenant_llm_budget_bytes,
            MIN_DERIVATION_BUDGET_BYTES / TENANT_SHARE_DIVISOR as u64
        );
        assert_eq!(b.provider_transports_max, 15);
        check(&b).expect("an unsensed machine resolves consistently");
    }

    #[test]
    fn a_tenant_cap_past_half_the_lane_is_refused() {
        let mut b = consistent();
        b.tenant_llm_calls = b.max_requests_in_flight / 2 + 1;
        assert_eq!(
            check(&b),
            Err(Violation::TenantCallsExceedHalfTheLane {
                tenant: b.max_requests_in_flight / 2 + 1,
                in_flight: b.max_requests_in_flight,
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
        let wanted = b.max_requests_in_flight.min(MAX_PROVIDER_TRANSPORTS);
        b.provider_transports_max = wanted - 1;
        assert_eq!(
            check(&b),
            Err(Violation::TransportsBelowRequestLane {
                transports: wanted - 1,
                wanted,
                in_flight: b.max_requests_in_flight,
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
                ..probe(8 * GIB, 4, 1)
            },
            &Overrides::default(),
        );
        assert_eq!(machine.space_records_cache_share_bytes, 0);
        let b = space_registry_bounds(&machine, machine.requests_per_shard);
        assert_eq!(b.slot_cache_bytes(), MIN_SPACE_SLOT_CACHE_BYTES);
        assert_eq!(b.max_resident(), MIN_RESIDENT_SPACES);
        assert_eq!(b.replay_slots(), MIN_RESIDENT_SPACES);
    }

    #[test]
    fn space_registry_the_default_lane_sizes_the_space_lane_and_readers() {
        // Fifteen dispatch permits: a hot space may queue seven, and every
        // permit plus the four background readers may read one space at once.
        let b = space_registry_at(GIB, requests_per_shard_for(DEFAULT_WAL_BATCH_BYTES));
        assert_eq!(b.lane_depth(), 7);
        assert_eq!(b.open_waiters(), 7);
        assert_eq!(b.read_capacity(), 19);
        assert_eq!(b.lane_max_wait_ms(), 2_000);
        assert_eq!(b.cold_opens(), 2);
        assert_eq!(b.max_faulted(), 16);
        assert_eq!(b.read_keys_per_slot(), 64);
        assert_eq!(b.write_keys_per_slot(), 16);
    }

    #[test]
    fn space_registry_lane_depth_is_held_between_its_floor_and_cap() {
        assert_eq!(space_registry_at(GIB, 0).lane_depth(), 2);
        assert_eq!(space_registry_at(GIB, 2).lane_depth(), 2);
        assert_eq!(space_registry_at(GIB, 5).lane_depth(), 2);
        assert_eq!(space_registry_at(GIB, 30).lane_depth(), 15);
        assert_eq!(space_registry_at(GIB, 128).lane_depth(), 64);
        assert_eq!(space_registry_at(GIB, 4096).lane_depth(), 64);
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
        // 1 GiB pays for 1024 MiB / (16 MiB + 256 KiB) = 63 spaces.
        let b = space_registry_at(GIB, 15);
        assert_eq!(b.slot_charge_bytes(), 16 * MIB + 256 * 1024);
        assert_eq!(b.max_resident(), 63);
        assert!(b.max_resident() as u64 * b.slot_charge_bytes() <= GIB);
        assert_eq!(b.replay_slots(), 8);

        // A share too small for two spaces still keeps two resident.
        let tiny = space_registry_at(MIB, 15);
        assert_eq!(tiny.max_resident(), 2);
        assert_eq!(tiny.replay_slots(), 2);

        // At the 64 MiB cache ceiling the residency cap binds.
        let huge = space_registry_at(1024 * GIB, 15);
        assert_eq!(huge.slot_cache_bytes(), 64 * MIB);
        assert_eq!(huge.max_resident(), 1024);
        assert_eq!(space_registry_at(u64::MAX, 15).max_resident(), 1024);
    }

    #[test]
    fn space_registry_replay_never_exceeds_residency() {
        for share in [0, MIB, 3 * MIB, 8 * MIB, 64 * MIB, GIB, u64::MAX] {
            let b = space_registry_at(share, 15);
            assert!(b.replay_slots() <= b.max_resident(), "share {share}");
            assert!(b.replay_slots() >= 1, "share {share}");
        }
    }

    #[test]
    fn space_registry_map_entries_counts_every_kind_of_entry() {
        let b = space_registry_at(GIB, 15);
        assert_eq!(b.map_entries(), 63 + 2 + 7 + 16);
    }

    #[test]
    fn segment_handles_scale_with_shards_and_stay_inside_the_fd_share() {
        let few = resolve(&probe(8 * GIB, 4, 4), &Overrides::default());
        let many = resolve(&probe(8 * GIB, 64, 32), &Overrides::default());
        assert!(few.segment_handles_per_resident > many.segment_handles_per_resident);
        for shards in 1..=(SEGMENT_HANDLE_FD_SHARE / MIN_SEGMENT_HANDLES_PER_RESIDENT) {
            let b = resolve(&probe(8 * GIB, 64, shards), &Overrides::default());
            assert!(
                b.segment_handles_per_resident * shards <= SEGMENT_HANDLE_FD_SHARE,
                "{shards} shards hold {} handles each",
                b.segment_handles_per_resident
            );
            assert!(b.segment_handles_per_resident <= MAX_SEGMENT_HANDLES_PER_RESIDENT);
        }
    }

    #[test]
    fn segment_index_bytes_scale_with_the_budget() {
        let small = resolve(&probe(2 * GIB, 4, 1), &Overrides::default());
        let large = resolve(&probe(64 * GIB, 4, 1), &Overrides::default());
        assert!(large.segment_index_bytes > small.segment_index_bytes);
        let sharded = resolve(&probe(64 * GIB, 4, 8), &Overrides::default());
        assert!(sharded.segment_index_bytes < large.segment_index_bytes);
        assert!(large.segment_index_bytes <= MAX_SEGMENT_INDEX_BYTES);
    }

    #[test]
    fn segment_handle_bounds_never_zero() {
        let unsensed = resolve(
            &Probe {
                cores: None,
                available_memory_bytes: None,
                derivation_share_bytes: None,
                metadata_cache_share_bytes: None,
                llm_cache_share_bytes: None,
                text_writer_heap_share_bytes: None,
                space_graph_share_bytes: None,
                space_records_cache_share_bytes: None,
                shards: 0,
                blocking_pool_width: 1,
                text_writers_per_shard: TEXT_WRITERS_PER_SHARD,
            },
            &Overrides::default(),
        );
        assert_eq!(
            unsensed.segment_handles_per_resident,
            MAX_SEGMENT_HANDLES_PER_RESIDENT
        );
        assert_eq!(unsensed.segment_index_bytes, MIN_SEGMENT_INDEX_BYTES);
        let crowded = resolve(&probe(8 * GIB, 4, 4096), &Overrides::default());
        assert_eq!(
            crowded.segment_handles_per_resident,
            MIN_SEGMENT_HANDLES_PER_RESIDENT
        );
        assert_eq!(crowded.segment_index_bytes, MIN_SEGMENT_INDEX_BYTES);
    }
}
