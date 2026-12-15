# 09.05 Filtering

How Brain restricts ANN search to a subset of memories, and what the closed set of filters is.

## 1. The filter set is closed

`SemanticFilters` is the whole vocabulary the vector lane admits. For a memory-scoped search the fields that bind are:

- **`namespace_id`** — the tenant wall. Unconditional: a row from another namespace never surfaces, and there is no escape that widens recall across tenants.
- **Lifecycle** — exact-space RECALL uses `state` to select current, superseded, or restorable soft-forgotten rows.
- **`space_ids`** — a set; empty admits every space on the shard.
- **`memory_kind`** — one of Episodic, Semantic, Consolidated.
- **`created_at_ms`** — an inclusive range over the row's creation time in milliseconds.
- **`session_ids`** — a set of session ids; empty admits every session.

Statement-scoped searches additionally carry `statement_kind`, `predicate_id`, `confidence_bucket` and `extracted_at_ms`. Naming one of those on a memory-scoped search is a `QueryParseFailed` refusal, not a silently ignored field — and the reverse holds for `memory_kind` on a statement scope.

**What is not in this filter set.** There is no model-fingerprint filter anywhere: a memory's `embedding_model_fp` is stored on its row and in its arena slot, but no read path compares it to anything — cross-model exclusion is not implemented as a search filter.

There is also no MemoryId-range filter, and there cannot be one keyed on time: a `MemoryId` packs `shard_id`, `slot_id` and `version` with no timestamp in it. Time filtering goes through `created_at_ms` against the row, which is a real field.

`RECALL` does carry a `salience_floor`, and `age_bound_unix_nanos` as an event-time lower bound — but neither reaches this lane. They are applied by the recall handler against the rows it has already retrieved, so they trim the answer rather than narrowing the graph walk.

## 2. Filtering happens inside the search loop

HNSW cannot evaluate a predicate during graph traversal, so the filter is applied to each neighbour the graph returns, inside the loop that also drops tombstones and takes the top K:

```rust
pub fn search<F>(&self, query: &[f32; VECTOR_DIM], k: usize, ef: Option<usize>, filter: F)
    -> Vec<(MemoryId, f32)>
where
    F: Fn(MemoryId) -> bool,
```

The over-fetch exists so tombstones and the filter can both take candidates without the search under-returning. The multiplier is a **fixed constant**, `OVER_FACTOR = 2`, that doubles on each retry; nothing estimates selectivity and nothing sets a per-filter multiplier.

The beam is sized to the fetch, not to `k`: `ef_eff = max(ef, fetch_k)`, capped at `ef_search_max`. Asking the graph for `OVER_FACTOR · k` neighbours from a `k`-wide beam is a request it cannot honestly answer.

## 3. The closure reads one redb row per candidate

The retriever opens one read transaction and one `memories` table handle, then builds a closure over it. Per candidate the closure does a point lookup and runs the predicate in a fixed order, bailing on the first refusal:

1. `namespace_id` mismatch → refuse. The tenant wall is first and unconditional.
2. Tombstoned row → admit under `state=forgotten` before the restore deadline and refuse otherwise.
3. `space_filter` non-empty and the row's space is not in it → refuse.
4. `kinds` is nonempty and omits the row's kind → refuse. Exact-space RECALL also checks `speaker`, `entity` and `state` before ranking.
5. `created_range` set and the row's creation millisecond falls outside → refuse.
6. `session_filter` non-empty and the row's session is not in it → refuse.

A candidate whose row cannot be read at all is refused. One transaction serves the whole search, including the companion HyPE probe, which runs the same predicate over its own hits.

Cost is bounded by HNSW visits rather than by corpus size, which is what makes a per-visit redb read affordable: it is sublinear in the shard.

## 4. The session filter costs nothing extra

The closure already reads the full `MemoryMetadata` row for the space, kind and created-at checks, so `session_id` is a field it already has in hand. There is no inverted session index in the metadata store and none is needed on this path.

On the lexical side, session **is** an indexed field: `memory_text.tantivy/`'s schema carries `session` as `INDEXED | FAST`, so the lexical lane narrows by session as a term filter before scoring (see [`../10_metadata/06_tantivy_layout.md`](../10_metadata/06_tantivy_layout.md) §2).

## 5. Escalation and bailout

When fewer than `k` candidates survive, the loop widens rather than giving up:

```
loop {
    fetch_k = min(k * fetch_multiplier, total_nodes)
    ef_eff  = min(max(ef, fetch_k), ef_search_max)
    results = graph.search(query, fetch_k, ef_eff)
                   .filter(not tombstoned)
                   .filter(caller's closure)
                   .take(k)
    if results.len() >= k { break }
    if fetch_k >= total_nodes && ef_eff >= ef_search_max {
        // log bailout; return a short list
        break
    }
    if fetch_k < total_nodes   { fetch_multiplier *= 2 }
    if ef_eff  < ef_search_max { ef = min(ef * 2, ef_search_max) }
}
```

`ef_search_max` is **500 and fixed in the binary** — deliberately not a config key, because letting a deployment raise it would let a large `k` turn one read into an unbounded scan. When both the fetch and the beam saturate, the search logs a bailout at DEBUG and returns whatever it found, even if fewer than K.

## 6. The space_id filter

Every memory belongs to a space, and many spaces coexist on a shard. `space_ids` is a soft filter: empty admits the whole shard, which is why the namespace wall above it is the one that cannot be omitted.

A query naming exactly **one** space takes a different lane entirely when that space is small: an exact-cosine scan of only that space's vectors, gated at `SPACE_BRUTEFORCE_MAX = 20_000` memories ([`02_hnsw_operations.md`](02_hnsw_operations.md) §24). A sparse tenant on a crowded shard is the case a filtered graph walk serves badly, because the beam fills with other spaces' neighbours before it reaches the caller's.

## 7. Composition is AND, and there is no OR

Every field that is set must pass; evaluation stops at the first refusal (§3). There is no OR form and no custom-matcher escape hatch — `memory_kind` is a single `Option<MemoryKind>`, so "Episodic OR Semantic" is expressed by leaving it `None` and filtering downstream, not inside the lane.

## 8. Filter caching

Per query, the single read transaction is the cache: a candidate's row is read once and the whole predicate runs off it.

Across queries, nothing is cached. Metadata changes under a cache — salience moves on every decay tick and every access boost — and the invalidation is not worth its complexity. The only cache in the read path is the cue cache in the embedding layer ([07.03 Caching](../07_embedding/03_caching.md)), which maps text to vectors, not ids to filter verdicts.

## 9. No filter is skipped as a fast path

There is no `is_minimal()` branch that bypasses the closure. `search_all` exists and passes `|_| true`, but the retriever does not use it: it always builds the closure, because the namespace wall and the tombstone gate are part of it and neither is optional on a served query.

What a loose filter buys is not a skipped stage but a cheap one — the first predicate passes, the rest are set-membership checks on a row already in hand, and the over-fetch rarely has to escalate.

---

*Continue to [`06_persistence.md`](06_persistence.md) for index persistence and recovery.*

