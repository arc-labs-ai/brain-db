# 07.03 The Cue Cache

A round trip to the embedding endpoint is the embedding layer's expensive operation, and it is billed. Repeated cues (e.g., similar queries from the same agent) shouldn't pay for it twice. This file specifies the LRU cache that absorbs repeats.

## 1. The cache

A least-recently-used cache keyed by a hash of the text and its retrieval role, with normalized vectors as values. It is a decorator: `CachingDispatcher<D>` wraps any `Dispatcher` and implements `Dispatcher` itself, so callers see only the trait (`crates/brain-embed/src/dispatcher/cache.rs:116-126`).

```rust
pub struct CachingDispatcher<D: Dispatcher> {
    inner: D,
    /// `None` when the budget does not cover one entry — pure passthrough.
    state: Option<Arc<Mutex<LruCache<[u8; 16], CachedEmbedding>>>>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
}

#[derive(Clone, Copy)]
struct CachedEmbedding {
    vector: [f32; VECTOR_DIM],
    fingerprint: [u8; 16],
}
```

An entry carries **no timestamp**. There is nowhere to read an insertion time from, which is why the age-based prune of §6a cannot be implemented against this type as it stands.

The map is behind a `parking_lot::Mutex`; the three counters are atomics so an observer never contends the lock.

## 2. Cache key: text hash plus retrieval role

Cache keys are 16-byte hashes of the input text and the side of retrieval it was embedded for, not the text itself. The role is part of the key because a provider may answer the same text differently on each side — a retrieval prefix in the text, or a request field the text never carries — so a cached vector belongs to one side and never satisfies the other (`crates/brain-embed/src/fingerprint.rs:145`).

The hash function: [BLAKE3](https://github.com/BLAKE3-team/BLAKE3), truncated to 16 bytes.

Why hash:

- **Compact.** 16 bytes per key vs potentially kilobytes of text.
- **Fast comparison.** Hashmap lookup compares 16 bytes; full-text comparison is O(text length).
- **Privacy.** The cache holds hashes, not original text — useful for memory dumps and logs.

Why BLAKE3:

- Faster than SHA-256 on modern CPUs.
- Cryptographically strong (collision-resistant).
- Pure Rust implementation; no FFI.

The 16-byte truncation keeps keys compact. Collision probability at this length is ~10^-19 per pair; for any realistic cache size (~10^6 entries), the probability of a collision in the cache is essentially zero.

## 3. Cache hits

When a cue cache hit occurs:

1. Compute the text hash.
2. `peek` the cache — which deliberately does *not* bump recency.
3. Compare the entry's fingerprint against the inner dispatcher's current fingerprint.
4. On a match, promote the key to most-recently-used, count a hit, and return the vector.

Splitting `peek` from the promotion is what keeps a fingerprint mismatch from counting as a use: a stale entry must not stay resident because something kept asking for it.

A fingerprint mismatch falls through to the miss path. The stale entry is **not** deleted there and then (§8).

Cache-hit latency is a BLAKE3 of the text plus one map lookup under the mutex — orders of magnitude below a round trip, and the figure that matters is the one it avoids. It also avoids the call's tokens.

## 4. Cache misses

When a cue cache miss occurs:

1. Count the miss.
2. Run the inner dispatcher's full pipeline: shape the request, await the round trip, check the row, normalize it.
3. `push` the result into the cache, which both inserts and reports a capacity-driven eviction, before returning.

`push` is used rather than `put` precisely so evictions can be counted: `put` would return the old value on a same-key overwrite, which is not an eviction. The eviction counter skips the case where the returned key equals the inserted one.

Cache-miss latency is the round trip ([`02_inference_pipeline.md`](02_inference_pipeline.md) §18), and a billed call.

An error from the inner dispatcher leaves **no row**. A provider fault is not cached as a result, so the next call for that text reaches the endpoint again rather than being refused from a stored failure.

## 5. Cache size

**The budget is bytes, derived from the machine, and there is no configuration key.** `machine::embed_cache_for` (`crates/brain-server/src/machine.rs:302`) takes a share of the memory the machine reports available, floored at `MIN_EMBED_CACHE_BYTES` = 4 MiB; `CachingDispatcher::new` divides that budget by `ENTRY_BYTES` and holds that many entries. `brain_embed::entries_for_bytes` is how a caller that wants an exact entry count asks for exactly the bytes it needs, and the figure the process settled on is logged at startup.

`ENTRY_BYTES` (`crates/brain-embed/src/dispatcher/cache.rs:68`) is the key, the value and the LRU's own per-entry bookkeeping: 16 bytes of key, a `CachedEmbedding` of 1024 lanes plus a 16-byte fingerprint, and four pointer-sized links plus a byte. At 1024 lanes that is a little over 4 KiB per entry, so a 4 MiB floor holds roughly a thousand cues and a 64 MiB share roughly sixteen thousand.

The budget is bytes rather than rows because rows are not what runs a machine out of memory, and because the width is a compile-time constant — a count would have had to be re-chosen the moment the width moved.

**A budget under one entry disables the cache**, which is a passthrough rather than an error. No configuration can produce that: the floor is 4 MiB and no key reaches it, so the passthrough mode is unreachable in a deployment — see §13.

**One cache per process, not per shard.** `build_api_dispatcher` probes the endpoint once, wraps the dispatcher in one `CachingDispatcher`, and clones the resulting `Arc<dyn Dispatcher>` into every shard's executor (`crates/brain-server/src/lib.rs:533-656`). So the budget is a process-wide one that every shard shares, and the mutex is the one piece of cross-core coordination on the single-text embed path. It is also what makes the cache worth more than a per-shard one would be: a cue embeds to the same vector whichever shard the request routed to, so a hot cue is warm for every shard after one call.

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
- A shard reaches the embedder as `Arc<dyn Dispatcher>`, and the trait has no cache surface, so there is no path from the worker to the cache even if the method existed.

The practical effect: capacity is the only thing that ever removes an entry. A cached vector for a cue nobody asks for again survives until 10,000 newer cues have displaced it.

## 7. Implementation: lru crate

Brain uses the [`lru`](https://github.com/jeromefroe/lru-rs) crate. It provides a HashMap-backed LRU with O(1) put, get, and eviction.

The cache is **process-wide** (§5): one instance behind one mutex, shared by every shard. That choice trades a little lock contention for a hot set that no shard has to warm up on its own — a cue embeds to the same vector regardless of which shard the request routed to, since vectors are per-text and carry no scope.

## 8. The fingerprint check

Every cache entry carries the fingerprint of the model that produced it, and the lookup compares it against the inner dispatcher's current fingerprint. A mismatch is treated as a miss, and the miss path then overwrites the entry with a fresh vector under the current fingerprint.

Stale entries are **not** proactively removed. Removing them would mean scanning the whole map on a fingerprint change, and a fingerprint cannot change within a process's lifetime anyway (the vector space is settled once at startup and the fingerprint derived from it — [`02_inference_pipeline.md`](02_inference_pipeline.md) §21). The check is defence against a composition that mixes fingerprints, not against a running model change.

## 9. Cache invalidation on model change

A model change requires a restart, and a restart drops the cache entirely — it is in-memory and nothing persists it. That is the whole of cache invalidation in a shipped deployment. What the cache cannot absorb is an endpoint that changed beneath a running process: the fingerprint is derived from the space measured at boot, so a drifted endpoint's new rows are cached under the old fingerprint and read back as hits ([`07_failure_modes.md`](07_failure_modes.md) §15).

`CachingDispatcher::clear` exists for tests and for a future migration path; **nothing in the server calls it**.

## 10. Cache stats

The cache maintains four counters, readable through `CachingDispatcher::stats` as a `CacheStats` snapshot:

- **`hits`** — lookups satisfied from the cache.
- **`misses`** — lookups that went to the endpoint, fingerprint mismatches included. Every miss is a billed call, which makes the hit rate an unobservable cost figure as well as an unobservable latency one.
- **`evictions`** — capacity-driven removals, excluding same-key overwrites.
- **`size`** — current entry count, read under the lock.

`CacheStats::hit_rate()` derives `hits / (hits + misses)` as lifetime totals — not a rolling window — and returns `None` when the cache has done no work.

**None of this is exposed.** No `brain_` metric series carries embedder cache numbers, and no admin surface reads `stats()`; the only caller in the tree is `brain-embed`'s own test suite. An operator cannot observe the hit rate today.

## 11. What's not cached

The cache covers the **single-text** path: `Dispatcher::embed` and the `embed_query` that delegates to it. That is `RECALL` / `PLAN` / `REASON` cues, entity canonical names, and the worker-side single embeds.

What's not cached:

- **`ENCODE` memory text.** `embed_batch` is a pure pass-through — the cache is neither consulted nor populated by it. Since `ENCODE` goes through the shard's batch window ([`04_batching_gpu.md`](04_batching_gpu.md) §3), which always calls `embed_batch`, a passage embed never touches the cache even for a batch of one. Re-encoding identical text pays the endpoint again; what collapses a true duplicate is the content-hash dedup check, which runs *before* the embed ([`00_purpose.md`](00_purpose.md) §4.1).
- **Stored vectors** — those live in redb and, after a restart's replay, in the arena. The page cache handles the arena's hot/cold management.
- **Request bodies and responses** — nothing holds an HTTP-level cache. The only cache is this one, keyed on text and role rather than on bytes.

## 12. Cache poisoning

The cache could be poisoned if two requests with the same key resolved to different vectors. This doesn't happen because:

- The key is `BLAKE3(text)[..16]` and nothing else — no per-request state, no space, no session.
- The endpoint is assumed deterministic, and the startup probe refuses one that visibly is not ([`02_inference_pipeline.md`](02_inference_pipeline.md) §24).
- The retrieval role is part of the key, so a query and a passage over the same surface text are different keys rather than a collision ([`02_inference_pipeline.md`](02_inference_pipeline.md) §9).

The cache is shared across every space and every shard in the process. That is deliberate — a vector is a function of text alone — and it is not a privacy leak in itself: the cache holds hashes and vectors, never the text. It does mean a cache hit is observable as a latency difference, so a text's *presence* in the cache is not a secret.

## 13. The case against caching

Some workloads see almost no cache hit rate:

- An agent that processes a continuous stream of unique queries.
- A research workload encoding diverse content.
- A system test with synthetic random text.

For these, the cache is overhead — every query misses, the cache fills with cold entries that get evicted on the next query. Brain's behavior is correct (the cache returns no useful answers; the full inference path runs every time), just not helpful.

**There is no knob to switch it off.** `CachingDispatcher::new` treats a budget under one entry as "disabled, pure passthrough", but the budget is derived from the machine with a 4 MiB floor and no configuration key reaches it (§5), so the passthrough mode is unreachable in a deployment. For a workload with no repeats the cost is one hash, one lock acquisition and one insert per embed, against a network round trip — which is why nothing has been done about it.

## 14. The case for caching beyond cues

Could the cache extend beyond cues — e.g., to cache RECALL results?

- **RECALL result caching** would be useful for repeated identical queries, but RECALL results depend on the current state (memories may have been added or removed). Cache invalidation becomes complex.
- **Plan caching** — already done at the planner layer (separate from the embedding cache). See [12. Query Optimizer](../12_query_optimizer/00_purpose.md) §Plan Cache.

Currently only cue text is cached. Other caching is deferred.

---

*Continue to [`04_batching_gpu.md`](04_batching_gpu.md) for GPU batching.*
