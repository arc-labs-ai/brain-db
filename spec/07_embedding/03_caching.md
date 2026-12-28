# 07.03 The Cue Cache

The cue cache stores vectors that embedding operations produce. RECALL can
reuse eligible vectors through a local lookup. PLAN and REASON may request
fresh embeddings for text inputs.

## 1. The cache

`CueCache` owns a bounded, striped LRU of normalized vectors. Its
`ScopedCues` view implements `Dispatcher` for an effective namespace, space
and credential epoch. A lookup takes the lock for one stripe. Cache
statistics use atomics.

Rows carry no insertion timestamp, so the age-based eviction described in
§6a cannot use their age.

## 2. Scoped cache key

The scoped cue cache derives a 32-byte keyed digest over the effective
namespace and space, credential identity, model fingerprint, retrieval role
and exact text. The credential epoch must be live for lookup or insertion.
A provider with symmetric query and passage embeddings uses its passage
cache key for query lookups. With asymmetric embeddings, the query lookup
uses the distinct query role.

Keys contain the digest of those inputs. The cache stores the resulting
vector without storing the cue text.

## 3. Cache hits

The lookup computes the scoped key and checks the credential epoch under
the relevant cache stripe's lock. A hit promotes the entry within the
stripe, increments the hit counter and returns the vector. The model
fingerprint is part of the key, so an entry from a different vector space
cannot satisfy the lookup.

## 4. Cache misses

RECALL uses `Dispatcher::cached_query`. A miss records the cache outcome and
starts local lexical and structured discovery without a semantic vector.
The read neither sends an embedding request nor inserts a cache row.

An operation using the dispatching `embed` or `embed_query` can fill the
cache after a miss:

1. Count the miss.
2. Run the inner dispatcher's full pipeline: shape the request, await the round trip, check the row, normalize it.
3. `push` the result into the cache, which both inserts and reports a capacity-driven eviction, before returning.

`push` is used rather than `put` precisely so evictions can be counted: `put` would return the old value on a same-key overwrite, which is not an eviction. The eviction counter skips the case where the returned key equals the inserted one.

For a dispatching operation a miss can incur an endpoint round trip
([`02_inference_pipeline.md`](02_inference_pipeline.md) §18) and a billed call.

An error from the inner dispatcher leaves **no row**. A provider fault is not cached as a result, so the next call for that text reaches the endpoint again rather than being refused from a stored failure.

## 5. Cache size

**The budget is bytes, derived from the machine, and there is no configuration key.** `machine::embed_cache_for` (`crates/brain-server/src/machine.rs:302`) takes a share of the memory the machine reports available, floored at `MIN_EMBED_CACHE_BYTES` = 4 MiB; `CachingDispatcher::new` divides that budget by `ENTRY_BYTES` and holds that many entries. `brain_embed::entries_for_bytes` is how a caller that wants an exact entry count asks for exactly the bytes it needs, and the figure the process settled on is logged at startup.

`ENTRY_BYTES` (`crates/brain-embed/src/dispatcher/cache.rs:68`) is the key, the value and the LRU's own per-entry bookkeeping: 16 bytes of key, a `CachedEmbedding` of 1024 lanes plus a 16-byte fingerprint, and four pointer-sized links plus a byte. At 1024 lanes that is a little over 4 KiB per entry, so a 4 MiB floor holds roughly a thousand cues and a 64 MiB share roughly sixteen thousand.

The budget is bytes rather than rows because rows are not what runs a machine out of memory, and because the width is a compile-time constant — a count would have had to be re-chosen the moment the width moved.

**A budget under one entry disables the cache**, which is a passthrough rather than an error. No configuration can produce that: the floor is 4 MiB and no key reaches it, so the passthrough mode is unreachable in a deployment — see §13.

The store shares a single process-wide capacity budget across shards. A
shard can reuse an entry populated by another shard when their effective
scopes and input keys match.

## 6. Eviction policy: LRU

When the cache is full and a new entry is inserted, the least-recently-used entry is evicted.

LRU is the right policy for this workload:

- Hot queries get repeatedly accessed; they stay in the cache.
- Cold queries age out.
- New queries displace older queries.

Brain considered:

- **LFU** (least-frequently-used) — could keep hot-but-old entries. More bookkeeping; marginal gain for Brain's workload.
- **Random eviction** — simpler. Slightly worse hit rate.
- **2Q / ARC** — adaptive policies. More complex; marginal gain.

LRU's simplicity wins.

## 6a. Age-based eviction is not wired

A worker exists for it and does nothing. `WorkerKind::EmbedderCacheEvict` runs on the cadence `[workers] embedder_cache_eviction_interval_sec` sets and is meant to prune entries older than a 7-day threshold, but it is registered against `DisabledCacheEvictionSource` — a no-op whose every call returns `Disabled`, which the worker converts to "zero pruned" and moves on (`crates/brain-server/src/shard/mod.rs:4204`).

Two things are missing behind that seam, and both are in this layer:

- `CachingDispatcher` exposes no `prune_older_than`, and its entries carry no insertion time to compare against (§1).
- The `Dispatcher` trait exposes query lookup but carries no age-based
  eviction operation for the worker.

The practical effect: capacity is the only thing that ever removes an entry. A cached vector for a cue nobody asks for again survives until 10,000 newer cues have displaced it.

## 7. Implementation: lru crate

Brain uses the [`lru`](https://github.com/jeromefroe/lru-rs) crate. It provides a HashMap-backed LRU with O(1) put, get, and eviction.

The process-wide store shares capacity across shards. A striped lookup
reuses entries only within the scope and credential represented by its key.

## 8. The fingerprint check

The model fingerprint identifies the query vector space in the cache key.
A different fingerprint yields a different key. A dispatching operation may
insert a fresh vector under its own fingerprint, while RECALL continues
through its local retrieval lanes if the matching key has no eligible row.

## 9. Cache invalidation on model change

A model change requires a restart, and a restart drops the cache entirely — it is in-memory and nothing persists it. That is the whole of cache invalidation in a shipped deployment. What the cache cannot absorb is an endpoint that changed beneath a running process: the fingerprint is derived from the space measured at boot, so a drifted endpoint's new rows are cached under the old fingerprint and read back as hits ([`07_failure_modes.md`](07_failure_modes.md) §15).

`CachingDispatcher::clear` is used by tests.

## 10. Cache stats

The cache maintains four counters, readable through `CachingDispatcher::stats` as a `CacheStats` snapshot:

- **`hits`** — lookups satisfied from the cache.
- **`misses`** — lookups without an eligible entry, including cache-only RECALL misses.
- **`evictions`** — capacity-driven removals, excluding same-key overwrites.
- **`size`** — current entry count, read under the lock.

`CacheStats::hit_rate()` derives `hits / (hits + misses)` as lifetime totals — not a rolling window — and returns `None` when the cache has done no work.

Cache hits, misses, evictions and entry counts are reported by operator and
tenant credential billing class. A cache-only miss contributes to the miss
count without an endpoint call.

## 11. What's not cached

RECALL reads cached query vectors through `cached_query`. PLAN and REASON
can use dispatching query embeddings for their text inputs. Single-text
embedding can also cache entity canonical names and worker-side results.

What's not cached:

- **`ENCODE` memory text.** `embed_batch` is a pure pass-through — the cache is neither consulted nor populated by it. Since `ENCODE` goes through the shard's batch window ([`04_batching_gpu.md`](04_batching_gpu.md) §3), which always calls `embed_batch`, a passage embed never touches the cache even for a batch of one. Re-encoding identical text pays the endpoint again; what collapses a true duplicate is the content-hash dedup check, which runs *before* the embed ([`00_purpose.md`](00_purpose.md) §4.1).
- **Stored vectors** — those live in redb and, after a restart's replay, in the arena. The page cache handles the arena's hot/cold management.
- **Request bodies and responses** — the cue cache stores no HTTP responses.

## 12. Cache poisoning

The scoped lookup separates entries by the request scope, credential, model
fingerprint and retrieval role. The credential epoch limits entry reuse
across credential changes. The startup probe checks the endpoint's vector
space and rejects visibly unstable providers
([`02_inference_pipeline.md`](02_inference_pipeline.md) §24).

## 13. The case against caching

Some workloads see almost no cache hit rate:

- An agent that processes a continuous stream of unique queries.
- A research workload encoding diverse content.
- A system test with synthetic random text.

With few repeats, most lookups miss. Dispatching operations can populate
cold entries that later evict. On a cache-only miss, RECALL continues with
local retrieval and adds no entry.

**There is no knob to switch it off.** `CachingDispatcher::new` treats a budget under one entry as "disabled, pure passthrough", but the budget is derived from the machine with a 4 MiB floor and no configuration key reaches it (§5), so the passthrough mode is unreachable in a deployment. For a workload with no repeats the cost is one hash, one lock acquisition and one insert per embed, against a network round trip — which is why nothing has been done about it.

## 14. The case for caching beyond cues

Could the cache extend beyond cues — e.g., to cache RECALL results?

- **RECALL result caching** would be useful for repeated identical queries, but RECALL results depend on the current state (memories may have been added or removed). Cache invalidation becomes complex.
- **Plan caching** — already done at the planner layer (separate from the embedding cache). See [12. Query Optimizer](../12_query_optimizer/00_purpose.md) §Plan Cache.

Currently only cue text is cached. Other caching is deferred.

---

*Continue to [`04_batching_gpu.md`](04_batching_gpu.md) for GPU batching.*
