# 12.03 Cost Estimation

The planner uses cost estimates to pick parameters (ef_search, over_factor) and to detect overly-expensive requests. This file specifies the cost model.

## 1. The cost unit

**Time is the only unit the planner tracks** — milliseconds of estimated
latency. CPU, allocated bytes and disk I/O are not modelled and nothing in the
planner reads them.

The model is pure functions with no I/O and no state
(`crates/brain-planner/src/cost.rs:1-15`), and its coefficients are
crate-private `const f32` values.

## 2. The cost model components

For each operation:

| Operation | Cost |
|---|---|
| Embed (cache hit) | 5 µs |
| Embed (cache miss) | 7.5 ms (fixed) |
| HNSW search (1M, ef=64) | 1-2 ms |
| HNSW search (10M, ef=64) | 3-5 ms |
| Metadata point lookup | 1-10 µs |
| Metadata range scan (100 rows) | 30-50 µs |
| WAL append + fsync (group) | 0.3 ms |
| Arena read | 0.001 ms |
| Arena write | 0.001 ms |
| HNSW insert | 0.5-2 ms |
| Cross-shard serialisation, per shard | 0.1 ms |
| Cross-shard merge | 0.05 ms |
| VSA bind/unbind pair, per evidence item | 0.01 ms |
| VSA codebook cosine-rank, per evidence item | 5 ms |

These are **hand-tuned constants**, not calibrated measurements. There is no
calibration pass, no startup probe and no learned coefficient: if one is wrong,
the constant is edited and the formulas stay as they are. `Embed (cache miss)`
is a single fixed `EMBED_CACHE_MISS_MS = 7.5` — the midpoint of the 5-10 ms
band, not a per-machine estimate — and the `Network round-trip` row is the
**cross-shard** per-shard serialisation term, not an intra-shard cost.

The table above is the read path's set. ENCODE carries its own phase
coefficients (idempotency probe, context resolve, slot alloc, metadata write,
per-edge, response), and REASON adds the VSA analogical-fit pair (§ below).

## 3. Per-step cost formulas

```rust
pub fn cost_recall(k: usize, selectivity: f32, cache_hit: bool, ctx: &PlannerContext) -> f32 {
    let n = ctx.stats.memory_count;
    let ef = pick_ef(k, selectivity, ctx);
    let factor = over_factor(selectivity);
    let candidates = ((k as f32 * factor) as usize)
        .min(ctx.config.max_candidates_per_search);

    let mut ms = embedding_cost(cache_hit);          // 0.005 hit / 7.5 miss
    ms += ann_search_cost(n, ef);
    ms += (k as f32) * metadata_point_lookup_cost(); // 0.005 each
    if selectivity < 1.0 {
        // one metadata fetch per candidate to evaluate the rule
        ms += (candidates as f32) * metadata_point_lookup_cost();
    }
    ms
}

pub fn ann_search_cost(memory_count: u64, ef: usize) -> f32 {
    // 0.05 ms baseline + 0.001 ms per (ef * log2(n))
    let log_n = if memory_count <= 1 { 0.0 } else { (memory_count as f32).log2() };
    0.05 + (ef as f32) * log_n * 0.001
}
```

`cache_hit` is passed in by the caller, not predicted — there is no
`cache_likely_hit` heuristic. `memory_count <= 1` short-circuits the log term,
since `log2(0)` is undefined and `log2(1)` is zero: either reading yields the
baseline.

The formulas choose parameters and bound a request. They do not predict
latency, and nothing compares them against a measured one.

## 4. Cost-based ef_search

The planner picks ef_search to balance quality and cost:

Five biases over a baseline, applied in order, then a cap:

```rust
pub fn pick_ef(k: usize, selectivity: f32, ctx: &PlannerContext) -> usize {
    let mut ef = ctx.config.default_ef_search;          // 64
    if ctx.stats.memory_count > 1_000_000 { ef = ef.max(100); }
    if k > 50 { ef = ef.max(k * 4); }
    let ratio = ctx.stats.tombstone_ratio.clamp(0.0, 1.0);
    if ratio > 0.0 { ef = (ef as f32 * (1.0 + ratio * 5.0)) as usize; }
    let s = selectivity.clamp(SELECTIVITY_FLOOR, 1.0);
    if s < 0.5 { ef = (ef as f32 / s) as usize; }
    ef.min(ctx.config.max_ef_search)                    // 500
}
```

There is no target-recall figure in the model. The tombstone bias fires at
**any** non-zero ratio, not above a 0.1 threshold. And `k > 50` raising the
floor to `k * 4` is a bias the earlier shape of this section omitted.

**Nothing on the RECALL path calls this.** Its live callers are PATH planning
(fixed `k = 10`) and REASON planning (`k = 20`); a RECALL's beam is resolved in
the semantic retriever (§02 §4). Both stats it reads are zero in every
deployment (§10), so in practice the first and third biases never fire and
`pick_ef` returns `default_ef_search` adjusted only by `k` and selectivity.

Brain runs no cost minimization — these are fixed rules.

## 5. Over-budget detection

If the estimated cost exceeds a threshold, the planner takes precautions:

```rust
pub fn check_budget(estimated_cost_ms: f32, ctx: &PlannerContext) -> Result<(), PlanError> {
    let budget = ctx.config.cost_budget_ms;              // 1000.0
    if estimated_cost_ms > budget {
        return Err(PlanError::QueryTooExpensive { estimated_ms: estimated_cost_ms, budget_ms: budget });
    }
    if estimated_cost_ms > BUDGET_WARN_MS {              // 100.0, hardcoded
        tracing::warn!(target: "brain_planner::budget", ..);
    }
    Ok(())
}
```

The refusal carries both numbers, so a caller is told what it asked for and
what the ceiling was.

The 1-second cap protects against pathological queries — a REASON at high depth
and width. **It is not configurable.** `cost_budget_ms` is a field on
`PlannerConfig` with a compile-time default of `1000.0`; no TOML section
deserializes into that struct and nothing overrides it at startup, so every
deployment runs the default. The 100 ms warn threshold is a hardcoded constant.

The budget is denominated in **milliseconds of estimated query latency** — Brain's own CPU for one request. It is unrelated to an extractor's declared `cost_budget`, which names a sum of money and is not enforced at all ([03.02](../03_schema/02_ast.md) §5a).

## 6. Cost vs request configuration

Some request parameters can be lowered to make queries faster:

- Lower `max_results` → fewer metadata lookups in the estimate.
- Lower `budget.max_steps` / `depth` (PLAN / REASON) → less traversal.
- A more selective filter → a lower selectivity, which raises `ef` and the
  per-candidate post-filter term rather than lowering them.

The planner doesn't lower client-supplied parameters automatically. If a query is too expensive, the planner errors out rather than silently degrading.

## 7. Per-shard cost variation

Different shards have different costs:

- Shard with 1M memories: HNSW search ~1 ms.
- Shard with 10M memories: HNSW search ~5 ms.
- Heavily-tombstoned shard: search needs higher ef.

The planner consults per-shard stats when estimating.

## 8. Cross-shard cost

Cross-shard queries:

The model's function covers the **overhead only** — the caller adds the
per-shard cost itself:

```rust
pub fn cross_shard_overhead(n_shards: usize) -> f32 {
    CROSS_SHARD_MERGE_MS                              // 0.05
        + (n_shards as f32) * CROSS_SHARD_PER_SHARD_SERIALISATION_MS   // 0.1 each
}
```

For 2 shards: 0.25 ms on top of the per-shard cost, which runs in parallel.

## 9. The "cheap fast path" detection

Some requests are cheap enough that the planner skips estimation:

```rust
pub fn is_simple_recall(k: usize, no_filter: bool, eventual_consistency: bool) -> bool {
    k <= 20 && no_filter && eventual_consistency
}
```

The predicate takes unpacked scalars rather than a wire type, so the cost model
stays free of wire types; the caller does the unpacking. The saving it buys is
a target, not a measurement.

## 10. Statistics maintenance

Per-shard statistics:

```rust
pub struct ShardStats {
    pub memory_count: u64,
    pub tombstone_count: u64,
    pub tombstone_ratio: f32,          // tombstone_count / (memory_count + tombstone_count)
    pub last_rebuild_at_unix_nanos: u64,
    pub avg_search_latency_ms: f32,
    pub avg_encode_latency_ms: f32,
}
```

**Nothing populates this struct.** Every `OpsContext` carries
`PlannerContext::default()`, which is `PlannerConfig::default()` plus an
all-zero `ShardStats`; `OpsContext::with_planner_context` — the only way to
substitute one — has no call site anywhere in the tree. So in every deployment
`memory_count` is 0 and `tombstone_ratio` is 0.0.

The consequences are worth stating plainly: `ann_search_cost` always returns
its 0.05 ms baseline, and two of `pick_ef`'s five biases can never fire. The
model's remaining live inputs are the request's own `k` and its estimated filter
selectivity.

Wiring these from the observability layer
([17. Observability](../17_observability/00_purpose.md)) is unfinished work, not
a running mechanism.

## 11. Cost estimation accuracy

**Unmeasured.** No estimate has ever been compared against an observed latency,
so there is no accuracy figure to quote — and with `ShardStats` at zero (§10)
the estimate cannot track index size at all.

What the model is for is bounding a request against a fixed ceiling and
refusing the pathological ones. Treating its output as a latency prediction,
for capacity planning or for an SLO, reads a number the model does not claim to
produce.

## 12. The cost is not exposed to clients

Clients don't see cost estimates. Brain's response is just the answer. (For debugging, the data-plane `QUERY_EXPLAIN` returns the plan including its cost estimate, and `QUERY_TRACE` returns what the executed query did.)

## 13. Estimated vs actual

Nothing logs an estimate against the latency that followed it, and nothing
records a discrepancy. Two things are emitted:

- A `warn` on `brain_planner::budget` when an estimate exceeds 100 ms (§5).
- `estimated_cost_ms` on the plan EXPLAIN renders (§12).

An operator who wants the comparison makes it themselves, from an EXPLAIN and
an observed call.

## 14. Changing a coefficient

The coefficients are hardcoded `const f32` values in
`crates/brain-planner/src/cost.rs`. Changing one is a code edit and a rebuild —
there is no pricing file, no config section and no tuning loop. Automatic
coefficient tuning from observed-versus-estimated data would need the logging
in §13 to exist first.

## 15. The simplicity priority

The cost model is intentionally simple. Alternatives Brain could pursue:

- Run mini-benchmarks at startup to calibrate.
- Track per-query patterns and predict from history.
- Use ML to predict cost.

Brain does not, because:

- Simple rules are predictable; their failure modes are understandable.
- Mini-benchmarks add startup time.
- ML predictions can fail unexpectedly.

The simple rules are good enough.

---

*Continue to [`04_executor.md`](04_executor.md) for the executor.*
