# 12.02 Per-Operation Planning

How the planner builds execution plans for each core operation: RECALL, ENCODE, PLAN/REASON, and FORGET. Each section describes the request shape, plan structure, key decisions (ef_search, sharding, traversal depth), and latency profile.

## RECALL Planning

How the planner builds an execution plan for a RECALL request.

### 1. The RECALL request shape

The planner consumes the wire request as-is; the authoritative field list is in
[04. Wire Protocol](../04_wire_protocol/05_frame_layouts.md) §3. The inputs that
change the plan are:

| Input | Effect on the plan |
|---|---|
| `cue_text` | the embedding step; also mined for subject candidates and temporal expressions |
| `subject_name` | adds an explicit subject candidate to the grounded overlay |
| `scope` | `Space` → one shard; `Namespace` → fan out across every shard |
| `txn_id` | selects the txn path (read-your-writes over the pending buffer) instead of the retrieval path |
| `max_results` | caps the member count; also sizes the candidate pool and therefore the beam |
| `kind_filter` / `session_filter` / `salience_floor` / `age_bound` / `confidence_threshold` | the filter chain; selectivity feeds the beam choice |
| `as_of_record_time_unix_nanos` | the bi-temporal resolution point, and the recency reference |
| `include_text` / `include_edges` / `include_graph` | post-ranking fetch steps; no effect on retrieval |
| `trace` | retains the per-stage data the pipeline computes anyway |

There is no `consistency` input and no `k` separate from `max_results`: a read is
either inside a transaction or it is not, and the member count is capped by one
field.

### 2. Routing

Routing depends on the request's `scope`:

- **`Space` (the default)** — one shard, resolved by `shard_for_space`: an
  operator override pin if one exists, otherwise `BLAKE3(space_id) % shard_count`.
  A space's data lives on exactly one shard; multi-shard spaces are deferred
  past v1, so there is no extras list to chain.
- **`Namespace`** — fan out to **every** shard. Each shard widens its scope
  filter from `(namespace, space)` to `namespace_id` alone, and the merged pool
  is shaped once rather than per shard. The fan-out spans every space in the
  caller's own namespace and never another tenant's.

```rust
fn resolve_shards(scope: RecallScope, space_id: SpaceId) -> Vec<ShardId> {
    match scope {
        RecallScope::Space     => vec![routing.shard_for_space(space_id)],
        RecallScope::Namespace => (0..shard_count).collect(),
    }
}
```

### 3. Per-shard sub-plan

For each shard:

```rust
struct ShardSearchStep {
    shard_id: ShardId,
    embedding_step: EmbeddingStep,    // Shared across shards (reuse same embedding)
    ann_search: AnnSearchStep,
    metadata_lookup: MetadataLookupStep,
    filter_apply: FilterStep,
}
```

The embedding step is shared — Brain embeds the cue once, then uses the same vector across shards.

### 4. Picking ef_search

Brain's HNSW search ([09. HNSW operations](../09_indexing/02_hnsw_operations.md)) takes an `ef` parameter — the beam width. Bigger ef = better recall but slower.

**RECALL's `ef` is resolved in the retriever, not by the planner.** The whole
decision lives in one function, from two inputs that answer different
questions:

```rust
// brain-ops: index/semantic_retriever.rs
fn resolve_probe_ef(configured_ef, top_k, occupancy, ef_factor) -> usize {
    let floor = configured_ef.max(top_k.saturating_mul(ef_factor));
    if !ef_occupancy_enabled() {
        return floor.min(SEMANTIC_EF_SEARCH_MAX);   // 500
    }
    occupancy
        .min(SEMANTIC_EF_SEARCH_MAX)
        .max(floor)
        .max(top_k)
        .min(SEMANTIC_EF_SEARCH_MAX)
}
```

- **`ef_factor` — how many results are being asked for.** `[hnsw] ef_factor`,
  validated to `1..=16`, read off the index rather than re-declared at the call
  site. It **defaults to 1**, so the floor is `max(ef_search, k)`; at the
  shipped defaults `ef_search` and `DEFAULT_TOP_K` are both 64, which makes the
  beam equal `k` exactly. The factor raises read cost in proportion to `k`, so
  the default does not move until a retrieval-only recall evaluation measures
  what it buys. Past `k * ef_factor > 500` it stops having any effect — at
  `k = 64` that is `ef_factor = 8`, so nine of the sixteen accepted values are
  the same setting.
- **Occupancy scaling — how large the haystack is.** `[retrieval]
  ef_occupancy_scaling`, **off by default**. When on, `ef` rises toward live
  occupancy so a small index is searched exhaustively (exact recall at tiny
  *N*, no phantom neighbours), never below `top_k`, and capped at 500 so a huge
  index pays a bounded cost.

At the shipped defaults: K=10 gives `ef = max(64, 10) = 64`; K=100 gives
`ef = max(64, 100) = 100`, and 500 once `ef_factor >= 5`.

**Filter selectivity does not enter this decision.** There is no selectivity
estimate on the RECALL path: `[retrieval]`-era filters are applied during the
walk and after it (§6), not by widening the beam.

**The cost model's `pick_ef` is a different function with different callers.**
`brain_planner::cost::pick_ef(k, selectivity, ctx)` starts at
`default_ef_search`, biases to >= 100 above a million memories, by `k * 4` when
`k > 50`, by `(1 + tombstone_ratio * 5)`, and by `1 / selectivity` below 0.5,
capping at `max_ef_search`. Nothing on the RECALL path calls it. Its only live
callers are PATH planning (fixed `k = 10`) and REASON planning (`k = 20`).

### 5. The over_factor

`brain_planner::cost::over_factor(selectivity)` is
`clamp(1 / selectivity, 1.0, 8.0)` over a floored selectivity. **RECALL does
not use it.** The memory lane asks HNSW for the beam resolved in §4 and applies
the filter in and after the walk; its live caller is PATH planning, which sizes
a traversal's candidate count with it.

One lane does over-fetch, for an unrelated reason. The statement HNSW is shared
by every tenant on the shard and has no filtered search, so the statement probe
fetches `top_k * 4`, clamped to `[top_k, 500]`, and keeps only live rows in the
caller's namespace (and space, when one is set). Without the over-fetch a
foreign tenant's statements fill top-k and crowd the caller's own candidates
out before the tenant wall is applied.

> **`RecallPlan` is not on the serving path.** `AnnSearchStep.ef` is documented
> as "picked by the cost model's `pick_ef`" and `candidates_to_request` as
> `k * over_factor`, but nothing constructs a `RecallPlan` outside
> `explain.rs`'s `Display` impl and its tests, and `ExecutionPlan::Recall`
> appears nowhere else either. RECALL is planned and executed inside
> `brain_ops::handlers::recall`. The plan structs survive as the shape EXPLAIN
> renders; §1-§3 above describe that shape, not a stage a request passes
> through.

### 6. Filter pre/post

There are exactly five filter rules, and they are the request's own gates:

```rust
enum FilterRule {
    KindIn(Vec<MemoryKind>),
    SessionIn(Vec<SessionId>),
    SalienceFloor(f32),
    AgeBound { not_older_than_unix_nanos: u64 },
    ConfidenceFloor(f32),
}

enum FilterStage {
    PreFilter,    // during the walk / before candidate gathering
    PostFilter,   // after candidate gathering
}
```

Tombstones are not a rule: the index skips a tombstoned slot itself, so no
filter has to express it. There is no fingerprint filter — the `fingerprints`
table is the write path's content-dedup probe, not a read filter. And there is
**no pre-filter on the write path** at all.

On the serving path the rules are applied during and after the walk by the
retrievers and the recall handler; the `FilterStage` split is the shape EXPLAIN
renders (§5).

### 7. Confidence threshold

The wire field is `confidence_threshold`, and it gates on a member's
**confidence**, not on its similarity score. `salience_floor` is its sibling.

Neither is clamped. Every value in `[0, 1]` is meaningful for a probability
gate, so a value outside it cannot express an intent — above 1 nothing passes
and the caller gets an answer indistinguishable from "nothing matched", below 0
it admits everything the floor existed to exclude. `validate_probability`
therefore **refuses** both out-of-range
(`crates/brain-ops/src/handlers/recall.rs:345`, applied at `:366-367`), which
names the caller's mistake instead of answering a question they did not ask.

`max_results` is the opposite case and is clamped, not refused (§01 §3).

The `RecallPlan` step structs spell the same gate `MergeStep.confidence_min`;
that is the EXPLAIN shape (§5), not the wire name.

### 8. Fan-out for a namespace-scoped recall

A `Namespace`-scoped recall runs `recall_gather_namespace` on **every** shard
in parallel, each widening its scope filter to the namespace alone, and the
connection layer merges the partials.

### 9. How the per-shard pools are sized and merged

Each shard is asked for the same candidate-pool budget it would use alone:
`RECALL_CANDIDATE_POOL` (`crates/brain-ops/src/handlers/recall.rs:73`), which
is `MAX_RECALL_RESULTS` = 1000. The budget is deliberately decoupled from
`max_results`, so no shard pre-truncates its pool to the caller's answer cap.

The merge is **Reciprocal-Rank Fusion over within-shard ranks**
(`merge_recall_pools`, `recall.rs:590`), and the merged pool is truncated back
to `RECALL_CANDIDATE_POOL` (`:617`). A within-shard rank is the one signal that
is comparable across shards: a cosine from one shard's index and a cosine from
another's are not on a common scale, and fusing them by raw score would let the
shard with the tighter score distribution win on arithmetic rather than on
relevance. The cross-shard pass uses `CROSS_SHARD_RRF_K = 60.0` and is
**unweighted** — a separate constant from the adaptive `k` the per-lane fusion
picks.

There is no `K * sqrt(N)` sizing and no per-shard over-fetch factor. The pool
budget is the same number on every shard, and the band that decides the answer
runs once, over the merged pool.

### 10. Read-your-writes

There is no `consistency` input and no wait-for-LSN step. Read-your-writes is a
property of being **inside a transaction**: a RECALL carrying a `txn_id` runs
the txn path, which overlays the transaction's pending buffer on the committed
snapshot.

That overlay is also why the txn path is a different plan rather than a flag on
the normal one: the lexical and graph retrievers do not see the pending buffer,
so a request that must observe uncommitted writes cannot be served by the fused
retrieval path at all.

Outside a transaction, a write is visible to a subsequent read once its ack has
landed; the derivation stages that follow it (edges, extraction, HyPE) settle
asynchronously and are observable through `SUBSCRIBE`, not by blocking the
read.

### 11. The text-include decision

**`include_text` is not a decision.** `normalize_recall_request` sets it to
`true` on every request (`crates/brain-ops/src/handlers/recall.rs:375`), so the
text fetch always runs and a caller cannot opt out. A grounded answer is about
what the memories say, and a caller holding ids alone cannot check the answer
against them.

The fetch reads the metadata store's `texts` table for the surviving members in
one read transaction. The `RecallPlan` step it corresponds to is
`TextFetchStep { memory_ids, parallel }` — again the EXPLAIN shape, where it is
still `Option`al (§5).

### 12. The plan shape EXPLAIN renders

This is the full `RecallPlan` (`crates/brain-planner/src/plan/recall.rs:12-18`),
exactly six fields — and `shards` is always length 1:

```rust
pub struct RecallPlan {
    pub embedding: EmbeddingStep,          // { text, cache_lookup }
    pub shards: Vec<ShardSearchStep>,      // { shard_id, ann_search, metadata_lookup, filter_apply }
    pub merge: MergeStep,                  // { sort_by, final_top, confidence_min }
    pub text_fetch: Option<TextFetchStep>, // { memory_ids, parallel }
    pub response: ResponseStep,            // { include_text, include_metadata }
    pub estimated_cost_ms: f32,
}
```

There is no `graph_fetch` step and no `include_edges` / `include_graph` field on
the plan: the graph and edge enrichments are post-ranking fetches in the recall
handler, not planned stages. `AnnSearchStep` carries `ef`,
`candidates_to_request` and a `pre_filter: Vec<FilterRule>`, which is where the
"picked by `pick_ef`" and "`k * over_factor`" comments live — neither function
is called on the serving path (§4, §5).

### 13. Plan validity

The bounds `PlannerConfig` carries for a recall are `max_ef_search` = 500 and
`max_candidates_per_search` = 1000, and the cost model clamps against both.
They bound the plan struct EXPLAIN renders. What a live RECALL is actually
validated against is `normalize_recall_request`: the two probability gates are
refused out of range (§7) and `max_results` is clamped into
`[DEFAULT_RECALL_RESULTS, MAX_RECALL_RESULTS]`.

### 14. Plan caching

For very-hot RECALL patterns (e.g., a chatbot's "recent session" RECALL), plan
caching could amortize the planning cost.

Not implemented, and not planned. The planning budget is a target of under
100 µs, so a cache would save tens of microseconds at best.

### 15. The "explain plan" facility

Two data-plane opcodes, not an admin operation: `QUERY_EXPLAIN` returns the
plan without executing it, and `QUERY_TRACE` returns what an executed query
actually did. Useful for:

- Verifying the planner's choices.
- Estimating costs before running expensive queries.

The output is human-readable plan text, structured for tooling — rendered by
`brain_planner::explain`, which is also the only remaining consumer of the
RECALL plan structs (§5).

## ENCODE Planning

How the planner builds an execution plan for an ENCODE request.

### 1. The ENCODE request shape

The wire request is deliberately small (`crates/brain-protocol/src/ops/memory.rs:63`):

```rust
pub struct EncodeRequest {
    pub text: String,
    pub session_id: WireSessionId,
    pub request_id: WireUuid,              // required; the idempotency key
    pub txn_id: Option<WireUuid>,
    pub occurred_at_unix_nanos: Option<u64>,  // event time, distinct from write time
    pub act_as: Option<ActAs>,
    pub wait: WaitMode,                    // Ack (default) | Derived
    pub allow_duplicates: bool,            // opt out of content dedup
}
```

Four things a caller might expect are **not** on it. There is no `space_id` —
the space comes from the authenticated connection's scope. There is no `kind`
and no `salience_initial`: both are router policy, not client input, and the
planner fills `DEFAULT_ENCODE_KIND` / `DEFAULT_ENCODE_SALIENCE`. There is no
user-metadata map. And there are **no edges**: edges are a server concern,
wired post-commit by the auto-edge and temporal-edge workers, so a text ENCODE
never carries them.

The admin/bulk-import vector-direct path is the one encode that still takes an
explicit kind, salience and edge list; §15 covers the checks that go with it.

### 2. Routing

ENCODE is space-scoped: the new memory belongs to the requesting space's shard.

```rust
fn resolve_shard(space_id: SpaceId) -> ShardId {
    router.shard_for(space_id)
}
```

Multi-shard spaces are deferred past v1: a space's data lives on exactly one shard, so there is no per-encode shard selection.

### 3. The encode plan structure

```rust
pub struct EncodePlan {
    pub shard: ShardId,
    pub idempotency_check: IdempotencyCheckStep,
    pub embedding: EmbeddingStep,
    pub context_resolution: ContextResolutionStep,
    pub allocation: SlotAllocationStep,
    pub wal_append: WalAppendStep,          // { kind, salience_initial, fsync }
    pub apply: ApplyStep,                   // { arena_write, metadata_write, hnsw_insert }
    pub edges: Vec<EdgeStep>,
    pub response: EncodeResponseStep,
    pub estimated_cost_ms: f32,
    pub deduplicate: bool,
}
```

`plan_encode_inner` always emits `edges: Vec::new()` — the write router decides
edges and ENCODE never carries them — and `deduplicate: !req.allow_duplicates`,
since content dedup is a database policy that is on unless the caller opts out.

The plan describes the encode pipeline as a sequence of steps. The ENCODE
handler does not execute it: it binds the plan to `_` and does the work itself
(see [01. Planner](01_planner.md) §3).

### 4. Phase 1: Idempotency check

Before doing work, check if this RequestId has been seen:

```rust
fn idempotency_check(req: &EncodeRequest) -> Either<EncodeResponse, ()> {
    let cached = idempotency.get(&req.request_id);
    match cached {
        Some(entry) => Left(entry.cached_response),  // Replay
        None => Right(()),                            // Proceed
    }
}
```

If a cached response exists, return it; skip the rest of the plan. If not, proceed.

This check runs in a brief read transaction.

### 5. Phase 2: Embedding

Embed the text:

```rust
struct EmbeddingStep {
    text: String,
    cache_lookup: true,    // Check the cue cache
}
```

The embedder ([07. Embedding Layer](../07_embedding/00_purpose.md)) is called. May hit the cache (~10% hit rate) or compute fresh (~5-10 ms).

### 6. Phase 3: Session resolution

```rust
pub enum ContextResolutionStep {
    Explicit(SessionId),
    GetOrCreate { space_id: SpaceId, name: String },
}
```

The wire carries a `session_id`, so `plan_encode_inner` always emits
`Explicit`. The `GetOrCreate` arm exists for callers that resolve a session by
name; no ENCODE plan takes it.

A session the encode names but that does not exist yet is created in the same
write transaction as the memory.

### 7. Phase 4: Slot allocation

Allocate a slot in the arena ([08. Arena](../08_storage/01_arena.md) § Byte-Level Layout):

```rust
struct SlotAllocationStep {
    arena_grow_if_needed: bool,    // Yes; arena grows if at capacity
}
```

Allocation is a fast atomic operation. If the arena is near-full, growth is triggered (asynchronous; doesn't block this encode).

### 8. Phase 5: WAL append

Append the encode record to the WAL:

```rust
struct WalAppendStep {
    record: EncodeRecord {
        memory_id: MemoryId,    // Constructed from slot_id + version
        space_id: SpaceId,
        session_id: SessionId,
        text_bytes: Vec<u8>,
        vector: [f32; 384],     // 1.5 KB
        kind: MemoryKind,
        salience_initial: f32,
        edges: Vec<EdgeSpec>,
        request_id: RequestId,
    },
    fsync: true,    // Group commit
}
```

The WAL append is the durability barrier. After fsync, the encode is durable.

### 9. Phase 6: Apply

Apply the durable record to in-memory state:

```rust
struct ApplyStep {
    arena_write: bool,         // Write the vector to the slot
    metadata_write: bool,      // Insert into memories, texts tables
    hnsw_insert: bool,         // Insert into HNSW
}
```

Each sub-step happens after the durability barrier:

- Arena write: memcpy the vector to the slot. ~0.001 ms.
- Metadata write: insert in redb (in a write transaction). ~0.5 ms.
- HNSW insert: add node to the in-memory HNSW. ~0.1-1 ms.

### 10. Phase 7: Edges

`EncodePlan.edges` is always empty on this path. Edges arrive after the ack,
from the auto-edge and temporal-edge derivation stages, each of which runs as a
post-ack stage and is observable through `SUBSCRIBE` or the encode trace. A
client that wants an explicit edge issues `LINK`.

The `EdgeStep` shape the plan carries is therefore reached only by the
vector-direct import path, which does accept an edge list.

### 11. Phase 8: Response

Build the response:

```rust
struct ResponseStep {
    memory_id: MemoryId,
    persistent_id: bool,         // Yes; client uses this for future references
    edge_results: Vec<EdgeResult>,
}
```

The response confirms the encode and returns the new MemoryId.

### 12. The edge cap

`PlannerConfig::max_edges_per_encode` is 64 and a request over it is **refused**,
not split. The check lives in `validate_vector_direct`
(`crates/brain-planner/src/planner/encode.rs:160`), so it bounds the
vector-direct import path — the only encode that carries an edge list. A text
ENCODE has no edges to cap.

### 13. Plan size

A typical EncodePlan is ~500 bytes. Each step is small.

For very large texts (~1 MB), the plan size is dominated by the text itself (passed by reference, not copy, so still small).

### 14. Special encode cases

#### 14.1 Re-embedding

There is no `MIGRATE_OF` field and no migration-flavoured ENCODE: the symbol
does not exist in the tree. A model migration is not expressed as a request on
this path. See [07. Migration](../07_embedding/06_migration.md) for how a
re-embed is actually driven.

#### 14.2 Bulk encode

There is **no `ENCODE_BATCH` opcode**. Bulk import brackets the encodes in a
transaction instead — `TXN_BEGIN`, *n* × `ENCODE`, `TXN_COMMIT` — which is
where the batching the old design wanted actually happens:

- one WAL group commit for the bracket, rather than one per memory;
- one metadata write transaction;
- the embedder's own per-shard window, which collects the waiting writes of
  concurrent requests into one forward pass (it is assembled where the shard
  can see what is in flight, not behind the dispatcher).

So the amortisation is real, but it comes from the writer and the embed window,
not from a frame that carries *n* requests.

#### 14.3 Implicit session

If `session` is unspecified:

```rust
let session_id = metadata.get_or_create_context(space_id, "_default");
```

Default sessions are reserved for this purpose ([10. Substrate Tables](../10_metadata/03_substrate_tables.md) § Sessions Table).

### 15. Plan validation

For a text ENCODE the planner runs exactly one check, `validate_text`
(`crates/brain-planner/src/planner/encode.rs:54`): the text must carry actual
content and fit the size cap. "Non-empty" is a `trim()` test, not a byte test,
because a single space otherwise travelled the whole write path — embedded,
persisted, indexed and linked — producing a memory that can be recalled and
cannot say anything. The trim is Unicode-aware, so non-breaking and ideographic
spaces are rejected too.

The remaining checks belong to `validate_vector_direct` and apply only to the
vector-direct import path, which carries the fields they are about
(`encode.rs:138-178`):

- the kind is not `Consolidated` — consolidated memories are produced by
  background workers, not by a direct encode;
- `salience_hint` is in `[0, 1]`;
- the edge list is within `max_edges_per_encode` and every edge weight is
  finite.

**The planner does not check quotas.** It has no access to a space's registry
row; that wiring is deferred (`crates/brain-planner/src/context.rs:7`).

The cost model's budget check runs after validation: an estimate above
`cost_budget_ms` returns `PlanError::QueryTooExpensive` and no work is done.

### 16. The encode latency

Design targets, not measurements. For a typical encode (no batching):

| Phase | Latency |
|---|---|
| Idempotency check | 5-10 µs |
| Embedding (cache hit) | 5 µs |
| Embedding (cache miss) | 5-10 ms |
| Session resolution | 5 µs |
| Slot allocation | 1 µs |
| WAL append + fsync | 0.5 ms (group commit) |
| Apply (arena, metadata, HNSW) | 1-2 ms |
| Response | 50 µs |
| **Total (cache miss)** | **~7-13 ms** |
| **Total (cache hit)** | **~2-3 ms** |

Embedding dominates the no-cache case.

### 17. Edges are always later

There is no in-encode edge path to compare against. A client that wants an
explicit edge issues `LINK` after the ack; everything else is derived
post-commit by the auto-edge and temporal-edge stages.

## PLAN and REASON Planning

How the planner builds plans for the higher-level operations.

### 1. Higher-level vs lower-level

ENCODE, RECALL, FORGET, LINK are direct operations on Brain's primitives. PLAN and REASON are higher-level — they compose multiple primitive operations.

- **PLAN**: given a goal, find a sequence of memories that connect to it via the graph.
- **REASON**: given a query, find supporting and contradicting memories.

These don't introduce new primitive types of work; they orchestrate RECALL and graph traversal.

In a [transaction](../05_operations/04_transactions.md#5-operation-semantics-within-a-transaction),
text ENCODE, LINK, UNLINK, and FORGET are buffered until `TXN_COMMIT`. Only
RECALL sees pending writes. A transactional `ENCODE_VECTOR_DIRECT` request
returns `InvalidRequest`.

### 2. The PLAN request shape

```rust
pub struct PlanRequest {
    pub start: PlanState,
    pub goal: PlanState,
    pub budget: PlanBudget,
    pub strategy_hint: Option<PlanStrategy>,
    pub session_filter: Option<Vec<WireSessionId>>,
    pub request_id: Option<WireUuid>,
    pub txn_id: Option<WireUuid>,
    pub trace: bool,
    pub act_as: Option<ActAs>,
}

pub enum PlanState {
    ByMemoryId(WireMemoryId),
    ByText(String),
    ByVector { offset: u32, dim: u16 },
}

pub struct PlanBudget {
    pub max_steps: u32,
    pub max_wall_time_ms: u32,
    pub max_branches_explored: u32,
}

pub enum PlanStrategy { Auto, AStar, Mcts, AttractorRollout }
```

With a valid transaction scope, PLAN with `txn_id` returns `InvalidRequest`
with the message “this transaction operation has no exact-generation WAL
representation”.

Both endpoints are specified the same three ways — by memory id, by text, or by
a vector carried in the frame's trailing bytes. An endpoint given `ByText` is
embedded and recalled; one given `ByMemoryId` is not. The depth and width
bounds ride in `budget`, not as top-level fields, and `edge_kinds` is not a
request input at all — the traversal's edge set is decided by the planner.

The semantics: "starting from memories near `start`, traverse the graph,
returning paths to memories near `goal`".

### 3. The PLAN execution

The planner builds a multi-step plan:

```rust
pub struct PathPlan {
    pub start: PlanState,
    pub goal: PlanState,
    pub budget: PlanBudget,
    pub strategy: PlanStrategy,
    pub starting_recall: Option<RecallSubStep>,
    pub goal_recall: Option<RecallSubStep>,
    pub traversal: TraversalStep,   // { edge_kinds, max_depth, bidirectional, max_paths }
    pub scoring: ScoringStep,
    pub response: EvidenceResponseStep,
    pub estimated_cost_ms: f32,
}
```

The type is `PathPlan`, not `PlanPlan` — `ExecutionPlan::Plan(PlanPlan)` would
read as a plan of a plan.

Both recall sub-steps are `Option`: an endpoint given `ByMemoryId` needs no
recall, so its slot is `None`. Each is a `RecallSubStep`, the same step shape a
standalone `RecallPlan` carries, reused inside a higher-level plan.

The handler hands this plan to `execute_path_stream`
(`crates/brain-ops/src/handlers/plan.rs:43`).

### 4. PLAN traversal

The traversal step:

```rust
fn traverse(
    starts: Vec<MemoryId>,
    goals: Vec<MemoryId>,
    edge_kinds: Vec<EdgeKind>,
    max_depth: usize,
) -> Vec<Path> {
    // Bidirectional BFS:
    //   forward from starts (following edges in their direction)
    //   backward from goals (following edges against their direction)
    //   intersect to find paths
    
    let mut forward_frontier = starts.clone();
    let mut backward_frontier = goals.clone();
    let mut found_paths = Vec::new();

    for depth in 0..max_depth {
        let next_forward = expand_frontier(forward_frontier, edge_kinds, Direction::Forward);
        let next_backward = expand_frontier(backward_frontier, edge_kinds, Direction::Backward);

        // Check intersection
        for memory in next_forward.intersect(&next_backward) {
            found_paths.push(reconstruct_path(starts, memory, goals));
        }
        if !found_paths.is_empty() && depth >= 1 {
            break;
        }

        forward_frontier = next_forward;
        backward_frontier = next_backward;
    }
    found_paths
}
```

The traversal uses the metadata store's `edges` and `edges_reverse` tables for graph queries.

### 5. Bidirectional BFS

For typical agent graphs (many memories, sparse connectivity), bidirectional BFS is much more efficient than unidirectional. Each direction explores `b^(d/2)` nodes (branching factor `b`, total depth `d`), versus `b^d` for unidirectional.

For typical graphs with `b ≈ 8` and `d ≈ 4`, that's 64+64 = 128 nodes vs 4096. ~30× savings.

### 6. Path scoring

Multiple paths may exist between starts and goals. Brain scores them:

```rust
fn score_path(path: &Path) -> f32 {
    let length_score = 1.0 / (path.length as f32);
    let edge_score = path.edges.iter().map(|e| e.weight).product();
    let salience_score = path.memories.iter().map(|m| m.salience).product().powf(1.0 / path.memories.len() as f32);
    
    length_score * edge_score * salience_score
}
```

Higher score = more useful path. Brain returns the top N paths.

### 7. Search vs traversal

The starting and goal RECALLs use HNSW for vector similarity. The traversal uses the metadata's edge tables for graph hops.

These are different storage layers:
- HNSW: in-memory vector index.
- Edge tables: redb B-trees.

The planner orchestrates the alternation: vector similarity at the boundaries, graph hops in the middle.

### 8. The REASON request shape

```rust
pub struct ReasonRequest {
    pub observation: ObservationInput,     // ByMemoryId | ByText
    pub depth: u32,
    pub confidence_threshold: f32,
    pub session_filter: Option<Vec<WireSessionId>>,
    pub max_inferences: u32,
    pub budget_wall_time_ms: u32,
    pub request_id: Option<WireUuid>,
    pub txn_id: Option<WireUuid>,
    pub trace: bool,
    pub act_as: Option<ActAs>,
}
```

With a valid transaction scope, REASON with `txn_id` returns `InvalidRequest`
with the message “this transaction operation has no exact-generation WAL
representation”.

There is one evidence cap, `max_inferences`, not a separate supporting and
contradicting cap. The plan's `AggregationStep` does carry
`max_supporting` / `max_contradicting`, derived from it.

REASON returns:
- Memories supporting the observation (traversed along SUPPORTS / DERIVED_FROM
  edges from the base recall).
- Memories contradicting it (traversed along CONTRADICTS edges).

Every surviving item is then re-ranked by the VSA structural-fit nudge, bounded
to ±20 % and never a filter ([06. VSA algebra](06_vsa_algebra.md) §6).

### 9. The REASON execution

```rust
pub struct ReasonPlan {
    pub observation: ObservationInput,
    pub depth: u32,
    pub confidence_threshold: f32,
    pub max_inferences: u32,
    pub budget_wall_time_ms: u32,
    pub embedding: Option<EmbeddingStep>,
    pub base_recall: Option<RecallSubStep>,
    pub supports_traversal: TraversalStep,      // SUPPORTS / DERIVED_FROM
    pub contradicts_traversal: TraversalStep,   // CONTRADICTS
    pub aggregation: AggregationStep,           // { max_supporting, max_contradicting, include_aggregate_confidence }
    pub response: EvidenceResponseStep,
    pub estimated_cost_ms: f32,
}
```

The embedding and base-recall slots are `Option` for the same reason as PLAN's:
an observation given `ByMemoryId` needs neither.

The handler hands this plan to `execute_reason_stream`
(`crates/brain-ops/src/handlers/reason.rs:55`). The two traversals run after
the base recall.

### 10. The "explainable" response

REASON streams frames, and each frame carries inference steps rather than two
flat evidence lists:

```rust
pub struct ReasonResponseFrame {
    pub inferences: Vec<InferenceStep>,
    pub is_final: bool,
    pub reason_status: Option<ReasonStatus>,
    pub trace: Option<ReasonTrace>,      // only when `trace = true`
}

pub struct InferenceStep {
    pub step_index: u32,
    pub claim: String,
    pub supporting_memories: Vec<WireMemoryId>,
    pub contradicting_memories: Vec<WireMemoryId>,
    pub confidence: f32,
    pub inference_kind: InferenceKind,
}
```

Support and contradiction are per-step id lists, so a step says what backs it
and what argues against it rather than leaving the caller to pair two lists.
`inference_kind` names how the step was reached; `AnalogicalInference` is
emitted when the VSA structural-fit nudge materially reshaped that step's
result.

This shape makes the reasoning interpretable — agents can show their work.

### 11. Cost considerations

Design targets, not measurements, and the same figures the cost model's
coefficients were chosen against. PLAN and REASON do more work than RECALL:

| Operation | Typical latency |
|---|---|
| RECALL (K=10) | 10-15 ms |
| PLAN (max_depth=4) | 30-100 ms |
| REASON (default) | 30-50 ms |

The latency is mostly graph traversal. For deep traversals (max_depth > 5), latency grows quickly. The planner caps depth conservatively.

### 12. Caching of intermediate results

For PLAN and REASON, intermediate results (e.g., the starting RECALL's outputs) might be useful in subsequent calls. Brain doesn't cache them — each call is independent.

If a workload makes many PLAN/REASON calls with the same starting state, an external caching layer can amortize.

### 13. The response-size caps

- PLAN: `budget.max_steps` bounds the traversal depth and
  `budget.max_branches_explored` its width; `PlannerConfig::max_plan_results`
  (100) bounds what comes back.
- REASON: `max_inferences` bounds the evidence items.

These caps protect against pathological queries — a goal connected to thousands
of paths — and against a response that cannot be framed. A `trace = true` PLAN
response carries one explored node per branch with that node's full untruncated
memory text, so at a high branch ceiling a worst-case trace can exceed the
16 MiB frame cap and be rejected on the egress path. The frame-size check is
what enforces the byte bound; an operator who wants it guaranteed up front
lowers `max_branches_explored`.

### 14. Plan validity

The bounds live in `PlannerConfig` and are compile-time defaults — there is no
TOML section that overrides them:

- `max_traversal_depth` = 10.
- `max_plan_results` = 100.
- `max_branches_explored` = 32, which is the width the hosted surface runs:
  `brain-edge`'s HTTP plan body defaults `max_branches` to 32 and `brain-mcp`
  sets no default of its own, so every request arriving over those paths is at
  or under the bound.

An over-budget PLAN request is **rejected, not clamped**. The cost model only
bounds the product `depth * branches`, which would otherwise leave tens of
thousands of branches reachable at depth 1 — far past anything a caller needs,
and cheap enough to be a resource-exhaustion lever.

### 15. The trace facility

The opt-in field is `trace: bool`, not `explain`. With it set, the response
carries the intermediate recall results, the explored nodes in both traversal
directions, and the per-item scoring breakdown — including
`ReasonTraceScoreBreakdown.analogical_fit`, the VSA nudge's term, which is
reported in trace mode only. It increases response size considerably (§13).

Reads take `trace`; writes take `wait`. The two are never both on one op: on a
read there is no async stage to wait for, so `trace` is a pure observability
toggle with no timing effect.

### 16. The "no result" path

If the traversal finds no paths (PLAN) or no evidence (REASON), the response is empty (or a partial/uncertain answer). This isn't an error — it just means Brain has nothing to offer.

For workloads that need confident answers, the response includes a `confidence` score the agent can threshold on.

## FORGET Planning

How the planner builds an execution plan for a FORGET request.

### 1. The FORGET request shape

**FORGET takes exactly one memory id.**

```rust
pub struct ForgetRequest {
    pub memory_id: WireMemoryId,
    pub mode: ForgetMode,                 // Soft | Hard
    pub request_id: WireUuid,             // required
    pub txn_id: Option<WireUuid>,
    pub act_as: Option<ActAs>,
}

pub enum ForgetMode {
    Soft = 0,    // tombstone; the slot is retired after the grace window
    Hard = 1,    // tombstone, and zero the vector and text now
}
```

There is no target enum, no id list and no filter target. A batch or filter
target needs a wire bump and does not exist
(`crates/brain-planner/src/plan/forget.rs:3-5`). A caller that wants to forget
many memories issues many FORGETs, or deletes the session, which cascades a
whole session's memories and graph rows in one op.

### 2. The plan

One memory, one shard, one plan:

```rust
pub struct ForgetPlan {
    pub shard: ShardId,
    pub memory_id: MemoryId,
    pub mode: ForgetMode,
    pub idempotency_check: IdempotencyCheckStep,
    pub wal_append: ForgetWalStep,        // { fsync, mode }
    pub apply: ForgetApplyStep,
    pub response: ForgetResponseStep,
    pub estimated_cost_ms: f32,
}

pub struct ForgetApplyStep {
    pub arena_tombstone: bool,            // always true
    pub metadata_commit: bool,            // always true
    pub hnsw_mark_removed: bool,          // always true
    pub arena_zero_vector: bool,          // mode == Hard
    pub text_zero: bool,                  // mode == Hard
}
```

The mode is the only branch in the plan: a hard forget sets the two zeroing
flags, a soft one does not.

Unlike ENCODE, FORGET's handler uses the plan it is given on one of its two
call sites and discards it on the other
([01. Planner](01_planner.md) §3).

### 3. Hard forget specifics

A hard forget tombstones the memory and removes its sealed text, vector and artifact rows in the same redb transaction. It also marks a matching occupied arena slot. The arena contains metadata only.

The WAL record carries the mode, so recovery repeats payload deletion and metadata marking.

### 4. The idempotency check

Before doing work, check the idempotency table. If the `request_id` has been
seen, the cached response is replayed; otherwise the forget proceeds. Same as
for ENCODE.

`request_id` is the one field the planner validates: a nil id is refused with
`PlanError::InvalidParameters { field: "request_id" }`
(`crates/brain-planner/src/planner/forget.rs:54-62`). There is no other
plan-time check.

### 5. Shard routing

The `MemoryId` encodes its shard in its low two bytes
([02. Memory](../02_data_model/02_memory.md)), so routing is O(1) and there is
nothing to group: one request names one memory, which belongs to one shard.
There is no cross-shard fan-out on this path.

### 6. The per-memory error tolerance

A memory id that is already tombstoned, or was never written, is a **no-op**:
Brain logs it and answers success. The response says what happened.

This is what makes FORGET idempotent beyond its `request_id`: re-forgetting a
tombstoned memory changes nothing and is not an error.

### 7. Cascading edge handling

When a memory is forgotten, what happens to its edges?

The forget cascade removes the memory's **adjacent** edges — `EDGES_OUT` where
the memory is the source, `EDGES_IN` where it is the target — plus the
statements it was the sole evidence for. Edges that point *at* it from the
other direction survive the cascade; the edge-scrub worker is what collects
those. Until it runs, a traversal that reaches one sees it leading to a
tombstoned memory and skips it.

The memory's HNSW node is marked tombstoned when the FORGET commits, so the
semantic lane already excludes it; the node itself is dropped from the graph at
the next HNSW maintenance rebuild.

### 8. Cascade options

A future option:

- **Cascade forget**: forgetting memory M also forgets memories that DERIVED_FROM M.
- **Restrict forget**: if memory M has incoming DERIVED_FROM edges, forgetting M is rejected (would orphan derived memories).

Both are nuanced semantics that need careful design. Brain does not impose them currently; deletes are unconstrained from Brain's perspective.

### 9. Step ordering

The WAL fsync comes first; nothing is mutated before the record is durable.

```
1. WAL fsync of the FORGET record.
2. Arena slot tombstoned (and zeroed, on a hard forget).
3. Metadata commit (the memory's flags updated, forgot_at set).
4. HNSW node marked removed.
5. Acknowledge.
```

The plan describes each step; the writer task enforces the order at execution
time. If a crash happens after step 1 and before step 4, recovery replays the
WAL record and re-applies the remaining steps.

### 10. The grace period and slot retirement

A soft FORGET starts a grace period. Once
`tombstoned_at_unix_nanos + grace_period` has passed — the default grace is
**7 days** (`crates/brain-workers/src/workers/slot_reclaim.rs:62`) — the slot
reclamation worker deletes the redb rows a soft forget deferred: the memory
row, its text, its vector and its derived graph rows.

The **slot id is retired, not recycled.** Nothing is returned to a free list
and no later memory is given that slot. An id that was once a memory never
names a different one.

Reclaim is a separate operation, not part of the original FORGET's plan.

### 11. The forget latency

Design targets, not measurements. For a single FORGET:

| Phase | Latency |
|---|---|
| Idempotency check | 5-10 µs |
| WAL append + fsync | 0.3 ms (group commit) |
| Arena tombstone | 0.001 ms |
| Metadata commit | 0.5 ms |
| HNSW mark removed | 0.1 ms |
| Response | 50 µs |
| **Total** | **~1 ms** |

Hard forget adds the arena write for the zeroing. Negligible.

### 12. Plan size

`ForgetPlan` is `Copy` and fixed-size — one memory id, one mode, a handful of
booleans.

### 13. Plan validation

The planner checks one thing: that `request_id` is set (§4). Ownership is not a
plan-time check — the handler resolves the memory inside the caller's scope, so
a memory the caller's space does not own is not found rather than refused. A
memory id that is already tombstoned or was never written is a no-op (§6), not
an error.

---

*Continue to [`03_cost_estimation.md`](03_cost_estimation.md) for cost estimation.*
