# 07.03 The Cue Cache

Embedding inference is the embedding layer's expensive operation. Repeated cues (e.g., similar queries from the same agent) shouldn't pay the inference cost twice. This file specifies the LRU cache that absorbs repeats.

## 1. The cache

A least-recently-used cache keyed by text hash, with normalized vectors as values. It is a decorator: `CachingDispatcher<D>` wraps any `Dispatcher` and implements `Dispatcher` itself, so callers see only the trait (`crates/brain-embed/src/dispatcher/cache.rs:76-84`).

```rust
pub struct CachingDispatcher<D: Dispatcher> {
    inner: D,
    /// `None` when built with capacity 0 — pure pass-through.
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

## 2. Cache key: text hash

Cache keys are 16-byte hashes of the input text, not the text itself.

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

Cache-hit latency is a BLAKE3 of the text plus one map lookup under the mutex — orders of magnitude below a forward pass, and the figure that matters is the one it avoids.

## 4. Cache misses

When a cue cache miss occurs:

1. Count the miss.
2. Run the inner dispatcher's full pipeline (tokenize → infer → pool → normalize).
3. `push` the result into the cache, which both inserts and reports a capacity-driven eviction, before returning.

`push` is used rather than `put` precisely so evictions can be counted: `put` would return the old value on a same-key overwrite, which is not an eviction. The eviction counter skips the case where the returned key equals the inserted one.

Cache-miss latency is the forward pass ([`02_inference_pipeline.md`](02_inference_pipeline.md) §18).

## 5. Cache size

The capacity comes from `[embedder] cache_size`, and the shipped configurations set **10,000**.

At 384 × 4 bytes per vector + 16 bytes of key + 16 bytes of fingerprint plus the LRU's own links, an entry is a little over 1.5 KiB. 10,000 entries is roughly 16 MiB.

That is small beside the model's ~130 MiB resident weights. The cache is a small cost in memory and a large win in latency for repeated cues.

**The capacity must be ≥ 1.** Boot validation refuses `cache_size = 0` with `embedder.cache_size must be >= 1`, so the cache cannot be switched off from configuration — see §13.

**One cache per process, not per shard.** `build_dispatcher` loads the model once, wraps it in one `CachingDispatcher`, and clones the resulting `Arc<dyn Dispatcher>` into every shard's executor (`crates/brain-server/src/lib.rs:431-454`). So `cache_size` is a process-wide budget that every shard shares, and the mutex is the one piece of cross-core coordination on the single-text embed path.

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

Stale entries are **not** proactively removed. Removing them would mean scanning the whole map on a fingerprint change, and a fingerprint cannot change within a process's lifetime anyway (the model is loaded once at startup and never swapped — [`02_inference_pipeline.md`](02_inference_pipeline.md) §22). The check is defence against a composition that mixes fingerprints, not against a running model change.

## 9. Cache invalidation on model change

A model change requires a restart, and a restart drops the cache entirely — it is in-memory and nothing persists it. That is the whole of cache invalidation in a shipped deployment.

`CachingDispatcher::clear` exists for tests and for a future migration path; **nothing in the server calls it**.

## 10. Cache stats

The cache maintains four counters, readable through `CachingDispatcher::stats` as a `CacheStats` snapshot:

- **`hits`** — lookups satisfied from the cache.
- **`misses`** — lookups that went to the model, fingerprint mismatches included.
- **`evictions`** — capacity-driven removals, excluding same-key overwrites.
- **`size`** — current entry count, read under the lock.

`CacheStats::hit_rate()` derives `hits / (hits + misses)` as lifetime totals — not a rolling window — and returns `None` when the cache has done no work.

**None of this is exposed.** No `brain_` metric series carries embedder cache numbers, and no admin surface reads `stats()`; the only caller in the tree is `brain-embed`'s own test suite. An operator cannot observe the hit rate today.

## 11. What's not cached

The cache covers the **single-text** path: `Dispatcher::embed` and the `embed_query` that delegates to it. That is `RECALL` / `PLAN` / `REASON` cues, entity canonical names, and the worker-side single embeds.

What's not cached:

- **`ENCODE` memory text.** `embed_batch` is a pure pass-through — the cache is neither consulted nor populated by it. Since `ENCODE` goes through the shard's batch window ([`04_batching_gpu.md`](04_batching_gpu.md) §3), which always calls `embed_batch`, a passage embed never touches the cache even for a batch of one. Re-encoding identical text pays the model again; what collapses a true duplicate is the content-hash dedup check, which runs *before* the embed ([`00_purpose.md`](00_purpose.md) §4.1).
- **Stored vectors** — those live in redb and, after a restart's replay, in the arena. The page cache handles the arena's hot/cold management.
- **Tokenizations** — re-tokenizing on a miss is a rounding error beside the forward pass.
- **Inference activations** — intermediate model state; caching them doesn't help.

## 12. Cache poisoning

The cache could be poisoned if two requests with the same key resolved to different vectors. This doesn't happen because:

- The key is `BLAKE3(text)[..16]` and nothing else — no per-request state, no space, no session.
- The model is deterministic within a process ([`02_inference_pipeline.md`](02_inference_pipeline.md) §24).
- The query prefix is applied *before* the key is computed, so a query and a passage over the same surface text are different keys rather than a collision ([`02_inference_pipeline.md`](02_inference_pipeline.md) §12a).

The cache is shared across every space and every shard in the process. That is deliberate — a vector is a function of text alone — and it is not a privacy leak in itself: the cache holds hashes and vectors, never the text. It does mean a cache hit is observable as a latency difference, so a text's *presence* in the cache is not a secret.

## 13. The case against caching

Some workloads see almost no cache hit rate:

- An agent that processes a continuous stream of unique queries.
- A research workload encoding diverse content.
- A system test with synthetic random text.

For these, the cache is overhead — every query misses, the cache fills with cold entries that get evicted on the next query. Brain's behavior is correct (the cache returns no useful answers; the full inference path runs every time), just not helpful.

**There is no knob to switch it off.** `CachingDispatcher::new` treats a capacity of 0 as "disabled, pure pass-through", but boot validation refuses `cache_size = 0` before that constructor is ever reached, so the pass-through mode is unreachable from configuration. The smallest cache an operator can configure is one entry. For a workload with no repeats the cost is one hash, one lock acquisition and one insert per embed, against a forward pass — which is why nothing has been done about it.

## 14. The case for caching beyond cues

Could the cache extend beyond cues — e.g., to cache RECALL results?

- **RECALL result caching** would be useful for repeated identical queries, but RECALL results depend on the current state (memories may have been added or removed). Cache invalidation becomes complex.
- **Plan caching** — already done at the planner layer (separate from the embedding cache). See [12. Query Optimizer](../12_query_optimizer/00_purpose.md) §Plan Cache.

Currently only cue text is cached. Other caching is deferred.

---

*Continue to [`04_batching_gpu.md`](04_batching_gpu.md) for GPU batching.*
