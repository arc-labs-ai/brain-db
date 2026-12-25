# 09.05 Filtering

How Brain restricts vector search to a subset of memories. The first part covers an exact space's tiers ([`00_purpose.md §2`](00_purpose.md)); the rest covers the shard-level retriever over the namespace store, which no exact-space read reaches.

## The tiers of an exact space

### F1. The space is the scope

An exact-space recall reads one authorized space generation (`QueryScope`, `crates/brain-planner/src/query/scope.rs:6-20`). There is no namespace or space filter inside the lane: the generation's vector frames, its RAM ANN and its disk IVF hold only that space's rows, so another space's row cannot be a candidate.

### F2. A filtered read never probes an index

The RAM ANN holds the generation's current rows only. The recall binds its row predicate as `Filtered` when it names any of `kinds`, `speaker`, `entity`, a `state` other than current, a `salience_floor` above zero, `age_bound_unix_nanos`, `as_of_record_time_unix_nanos` or `session_filter` (`crates/brain-ops/src/handlers/recall.rs:563-568`, `:619-634`). A `Filtered` read plans with `with_filtered_rows` (`crates/brain-planner/src/query/lower.rs:509-516`), and such a read never probes the index and never asks for one (`crates/brain-planner/src/query/vector_access.rs:131-137`, `:316-330`): a probe's beam cannot stand for the rows a predicate admits. It runs `exact`, or `exact-bounded` when the scan does not fit its deadline share ([`00_purpose.md §3`](00_purpose.md)).

An unfiltered read may run `ann`; there is no over-fetch multiplier and no escalation loop. The planned beam is widened by the index's tombstoned share instead ([`02_hnsw_operations.md` R3](02_hnsw_operations.md)).

### F3. Every candidate passes the predicate on its row

Whatever the path, each candidate is re-read from the query's `MEMORIES_TABLE` snapshot and admitted only when its row passes (`recall.rs:1362-1373`):

1. `as_of_record_time_unix_nanos` set and the row was ingested after it → refuse.
2. `session_filter` set and omits the row's session → refuse.
3. The row's lifecycle does not match `state` (current: active and not superseded; superseded: active and superseded; forgotten: within its restore deadline), or the row is hard-forgotten → refuse.
4. `kinds` non-empty and omits the row's kind → refuse.

`speaker` and `entity` bind the recall's eligibility set, and `salience_floor` is applied by the executor (`recall.rs:1300-1304`). A row the predicate refuses is never scored, so a filtered read's candidates are exact over the rows it admits.

## The shard-level retriever

## 1. The filter set is closed

`SemanticFilters` is the whole vocabulary the vector lane admits. For a memory-scoped search the fields that bind are:

- **`namespace_id`** — the tenant wall. Unconditional: a row from another namespace never surfaces, and there is no escape that widens recall across tenants.
- **Lifecycle** — exact-space RECALL uses `state` to select current, superseded, or restorable soft-forgotten rows.
- **`space_ids`** — a set; empty admits every space on the shard.
- **`memory_kind`** — one of Episodic, Semantic, Consolidated.
- **`created_at_ms`** — an inclusive range of Unix-millisecond buckets for the
  row's Brain acceptance stamp. The row stores `ingested_at` in Unix nanoseconds.
- **`session_ids`** — a set of session ids; empty admits every session.

Statement-scoped searches additionally carry `statement_kind`, `predicate_id`, `confidence_bucket` and `extracted_at_ms`. Naming one of those on a memory-scoped search is a `QueryParseFailed` refusal, not a silently ignored field — and the reverse holds for `memory_kind` on a statement scope.

**What is not in this filter set.** There is no model-fingerprint filter anywhere: a memory's `embedding_model_fp` is stored on its row and in its arena slot, but no read path compares it to anything — cross-model exclusion is not implemented as a search filter.

A `MemoryId` packs `shard_id`, `slot_id` and `version`. Time filtering uses
the row's `ingested_at` field.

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
5. `created_range` set and the row's ingestion millisecond falls outside → refuse.
6. `session_filter` non-empty and the row's session is not in it → refuse.

A candidate whose row cannot be read at all is refused. One transaction serves the whole search, including the companion HyPE probe, which runs the same predicate over its own hits.

Cost is bounded by HNSW visits rather than by corpus size, which is what makes a per-visit redb read affordable: it is sublinear in the shard.

## 4. The session filter costs nothing extra

The closure already reads the full `MemoryMetadata` row for the space, kind and ingestion-time checks, so it has `session_id` in hand.

On the lexical side, session **is** an indexed field: `memory_text.tantivy/`'s schema carries `session` as `INDEXED | FAST`, so the lexical lane narrows by session as a term filter before scoring (see [`../10_metadata/06_tantivy_layout.md`](../10_metadata/06_tantivy_layout.md) §2).

## 5. Escalation and bailout

When fewer than `k` candidates survive, or the `k`th hit's score ties with the score of the last neighbour in the window, the loop widens rather than giving up:

```
ceiling = min(live_nodes, ef_search_max)
window  = min(max(ef_eff, 2 * k), ceiling)
limit   = min(ceiling + tombstoned + hidden, total_nodes)
loop {
    if window >= total_nodes {
        candidates = every stored point, exact cosine,
                     descending score, ties by ascending id
    } else {
        candidates = graph.search(query, window, window)
    }
    results = candidates
                .filter(not tombstoned, not hidden)
                .filter(caller's closure)   // each candidate asked once, at most `ceiling` asked
                .sort(descending score, ties by ascending id)
    if results.len() >= k && results[k-1].score != boundary_score { break }
    if window == limit || closure_calls == ceiling { break }   // short list
    window = if window < ceiling { ceiling } else { min(window * 2, limit) }
}
return results.take(k)
```

`boundary_score` is the score of the last neighbour of a full graph window and is absent for a covering pass, so a window covering the index scores every point exactly and stops as soon as it holds `k` hits.

`ef_search_max` is **500 and fixed in the binary** — deliberately not a config key, because letting a deployment raise it would let a large `k` turn one read into an unbounded scan. When the window reaches its limit or the closure has been asked about `ceiling` candidates, the search returns whatever it found, even if fewer than K, and logs its admission checks and traversals at DEBUG.

## 6. The space_id filter

Every memory belongs to a space, and many spaces coexist on a shard. `space_ids` is a soft filter: empty admits the whole shard, which is why the namespace wall above it is the one that cannot be omitted.

For a memory query naming exactly **one** space on the shard read path, an empty scope returns no hits. A nonempty scope is routed by its scan cost (`SpaceLane::choose`, `crates/brain-ops/src/index/semantic_retriever.rs:152-166`):

- At most `SPACE_BRUTEFORCE_MAX = 20_000` rows (live plus unreclaimed tombstones, `semantic_retriever.rs:146-150`), the retriever scans the space's stored vectors for exact cosine scores ([`02_hnsw_operations.md`](02_hnsw_operations.md) §24).
- Above the cap, the retriever walks the shared shard graph with the space filter.

A sparse tenant on a crowded shard is the case a filtered shard-wide walk serves badly, because the beam fills with other spaces' neighbours before it reaches the caller's.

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

