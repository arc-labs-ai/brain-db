# Space layout: per-space vs shared index (measured 2026-11-30)

> **These are measurements**, unlike the targets in
> [`02_performance_targets.md`](02_performance_targets.md). Single workstation,
> single run each; treat differences under ~20% as noise.

## Setup

- Apple M5 Pro host, `brain-dev` container (15 vCPU), `--release`.
- 1024-dim vectors, clustered (64 centres + noise, normalised), so graph
  recall is not flattered by uniform random data.
- 60 timed queries per row after 5 warm-up queries, top-k = 10, ef_search = 64
  (the shipped default). Recall@10 is measured against an exact top-10 over
  the same rows.
- **Baseline** = `3bd85093`, the last commit with the shard-wide memory HNSW.
  **HEAD** = `1bef828e` (per-space stores, per-space graphs, resident view).
- Latency is the in-process `BrainSemanticRetriever::retrieve` call: no
  wire, no planner, no embedding.

## Old vs new

| Workload | Baseline p50 / p95 | HEAD p50 / p95 | Recall@10 (old → new) |
|---|---|---|---|
| One space, 2k memories (exact tier) | 19.6 / 25.9 ms | **0.64 / 0.86 ms** | 1.000 → 1.000 |
| One space, 30k memories (graph tier, warmed) | 2.6 / 3.8 ms | 3.0 / 5.3 ms | 0.995 → 0.995 |
| Namespace-wide, 50 spaces × 500 | **0.75 / 1.75 ms** | 8.5 / 9.5 ms | 0.995 → 1.000 |
| One space 2k + KB 5k (`include_kb` semantic lane) | n/a | 3.0 / 3.4 ms | — → 1.000 |

What moved, and why:

1. **Single-space exact reads: ~30× faster.** The baseline opened (AEAD)
   every candidate's sealed vector per query, which costs about 10 µs per
   candidate. HEAD scans the resident view that was decrypted when the space
   was activated (`700ccb70`). The "AEAD over a 4 KiB vector" row in the
   architecture doc (4.5 µs/candidate; 106 ms at 20k) describes the baseline
   and is now out of date.
2. **Single-space graph tier: about the same** (+15% p50, inside noise for
   one run).
3. **Namespace-wide: a regression of ~11× p50.** The baseline answered with
   one search of the shard-wide graph. HEAD runs one exact scan per space
   (50 × 500 = 25k vectors in total). That is above the 5 ms p50 target for
   `SemanticRetriever` in `02_performance_targets.md`. Tuning the tier does
   not help: every space here is far below any sensible threshold. Fixing it
   is a design choice (fan out in parallel, a per-namespace graph, or capping
   the spaces a namespace-wide query visits), not a tuning one.
4. **KB fusion** costs about one more exact scan of the KB's size.

## Tier crossover: exact scan vs graph

Same rows, both paths, measured at each N.
"Space" = a space's resident view scanned exactly vs its persisted adjacency
graph (`AdjacencyGraph::search`). "Pool" = a `PointPool` in exact mode vs the
same pool after its warm-built graph covers it (entity, HyPE, statement and
statement-question lanes).

| N vectors | Space exact p50 | Space graph p50 (recall) | Pool exact p50 | Pool graph p50 (recall) |
|---|---|---|---|---|
| 500 | 0.225 ms | 0.230 ms (1.000) | 0.245 ms | 0.340 ms (1.000) |
| 1,000 | 0.45 ms | 0.34 ms (1.000) | 0.50 ms | 0.54 ms (1.000) |
| 2,000 | 0.91 ms | 0.43 ms (1.000) | 1.01 ms | 0.71 ms (1.000) |
| 5,000 | 2.3 ms | 0.38 ms (1.000) | 2.5 ms | 0.69 ms (1.000) |
| 10,000 | 4.5 ms | 0.37 ms (1.000) | 5.3 ms | 0.66 ms (1.000) |
| 20,000 | 9.1 ms | 0.44 ms (0.995) | 10–15 ms | 0.71 ms (0.997) |
| 40,000 | 18–28 ms | 1.0 ms (0.980) | 21–30 ms | 0.9 ms (0.995) |
| 80,000 | 36–55 ms | 2.0 ms (0.933) | 41–63 ms | 2.3 ms (0.843) |

Ranges are the spread between two runs; large exact scans were the noisiest.
The exact scan costs ~0.45 µs per vector. A graph search has a floor of
~0.35 ms. **On latency alone, the space graph ties at ~500 and wins from
~1,000; the pool graph wins from ~2,000.**

Caveat: these crossover columns time the two search kernels directly. On the
end-to-end path the retriever adds its own costs, which differ by tier. The
2k exact scan above measured 0.64 ms end to end, against 0.91 ms for the
kernel alone. The 30k graph query measured 3.0 ms end to end, against
0.4–1.0 ms for the kernel. So the end-to-end crossover lies somewhat above
the kernel crossover.

## Recommendation: keep both tiers at 20,000

`SPACE_BRUTEFORCE_MAX` and `POOL_EXACT_MAX` stay at **20,000**, even though
the latency crossover is ~1,000–2,000. The tier is not a latency-only choice:

- **RAM.** A graph is resident per space, and that memory is charged against
  the namespace's resident budget (§8c). More graphs mean more evictions and
  more activations.
- **Build work.** Every space above the tier needs a warm-pass build
  (~1.1 ms per vector), plus rebuilds after deltas and erasure.
- **Recall.** The exact scan is recall 1.0 by construction. The graph is
  approximate (0.995 at 20k here, and worse on harder corpora). The doc's
  tuning table names "recall loss and eager aid cost" as the price of a tier
  that is too low.

**The cost of keeping 20,000** is latency at the top of the tier: an exact
scan of 20,000 vectors is ~9 ms p50 for a space and ~10–15 ms for a pool.
Its p95 (9.4 ms for a space) sits well under the 25 ms p99 target (p99 was
not measured), but the p50 misses the 5 ms target. The typical
space (~500 memories) sits at the crossover anyway, where the two paths cost
the same.

**When to lower it.** Where per-space RAM is cheap (resident budgets well
above working sets, eviction rare), lowering the space tier toward ~2,000 and
the pool tier toward ~5,000 buys up to ~20× on large-space latency with no
measured recall loss at those sizes. Before doing so, measure the end-to-end
crossover (see the caveat above) and check eviction rates under the new graph
footprint.

## Other findings

- **Graph recall degrades with size at ef_search = 64:** 0.933 (space) and
  0.843 (pool) at 80k. Spaces that large need ef scaled with N.
- The doc links the tier to eager vs lazy aid generation (§4a), but no code
  reads `SPACE_BRUTEFORCE_MAX` for aids today.

## Reproduce

The crossover:

```
cargo test --release -p brain-index --lib point_pool::tests::crossover \
  -- --ignored --nocapture --test-threads 1
```

This takes ~12 minutes; the 80k row dominates. The old-vs-new workload table
came from a scratch harness run against both commits. It is not kept in the
tree.
