# 19.04 Benchmark Methodology

How Brain's benchmarks are meant to be run — the conditions a measurement has to satisfy before a number from it means anything.

> **This is the method, not a record of runs.** The reference-hardware harness this file describes — dataset generator, workload driver, warm-up and measurement phases — **does not ship**. What ships is a set of Criterion benches an operator runs by hand (§17). So no figure in [`02_performance_targets.md`](02_performance_targets.md) or [`03_recall_quality.md`](03_recall_quality.md) was produced by this method; they are the criteria a run under it would be judged against.

## 1. The reference environment

All published benchmarks use:

- **Hardware**: 16-core x86_64, 64 GB RAM, 1 TB NVMe SSD.
- **OS**: Ubuntu 24.04 LTS.
- **Kernel**: 6.6 LTS.
- **CPU governor**: performance (not powersave).
- **Hugepages**: disabled (irrelevant for file-backed mmap).
- **NUMA**: single node (avoid cross-node memory access).

Variations from this are noted.

## 2. The data generation

A standardized synthetic dataset:

- 1M memories per shard.
- Each memory: 1 KB of text.
- Vector embeddings: 384-dim, derived from the text via the production embedder (BGE-small-en-v1.5), not synthesised. A harness that planted random vectors would measure the index and skip the single most expensive stage of a text write.
- A registered LLM provider credential on the benchmark namespace. ENCODE is refused without one, so the harness issues an `LLM_CREDENTIAL_PUT` during setup; mock-provider runs register a key pointed at the mock endpoint.
- Edges: 5 per memory on average (Pareto distribution: most have few, some have many).

A dataset generator for this does not ship. The requirement it would have to meet is determinism from a seed — and that requirement cannot be met for the *derived* index, because LLM extraction runs on the write path: two ingests of the same seeded corpus produce different statements, entity resolutions and HyPE questions. The vectors and the memory rows are reproducible; the graph built from them is not. A recall figure must therefore name its ingest (see [`03_recall_quality.md`](03_recall_quality.md), head note).

## 3. The workload generator

**Not shipped.** No load-driving process exists in this repo. The requirements it would have to meet:

- Configurable RPS, mix, concurrency.
- Latencies recorded as histograms.
- Per-operation and aggregate stats.
- Running on separate hardware, so the driver does not contend with Brain for the cores being measured.

## 4. The "warm-up" phase

Before measurement:

- 5 minutes of full target load.
- Caches warm up.
- Allocator settles.
- HNSW search heuristics establish.

Cold-start results are reported separately (interesting but not the primary number).

## 5. The "measurement" phase

10 minutes at steady-state load:

- Record latency distributions.
- Record throughput.
- Record resource utilization (CPU, RAM, disk, network).

10 minutes is long enough for:
- Stable percentiles.
- Background work to occur.
- Outlier requests to appear in tail percentiles.

## 6. The "cool-down" optional phase

After measurement:
- Stop load.
- Verify the node returns to idle baseline.
- Capture any background work.

This phase isn't measured but ensures Brain is healthy.

## 7. The repeat count

Each benchmark runs at least 3 times:
- Use median across runs.
- Report standard deviation.

Single runs are noisy; multiple runs catch outliers.

## 8. The "isolation" practice

During benchmarks:
- No other workloads on the machine.
- No background tasks (cron, etc.).
- Network: dedicated.

Contention from outside corrupts results.

## 9. The ramp-up tests

For finding the "knee":

- Start at 1K ops/sec.
- Increase by 1K every 10 seconds.
- Continue until p99 latency exceeds target.
- The crossover is the sustainable throughput.

This identifies Brain's capacity ceiling.

## 10. The "burst" tests

Beyond steady-state:

- Apply a burst (5× sustained for 10 seconds).
- Measure latency during and after.
- Verify recovery to steady state.

Tests Brain's burst tolerance.

## 11. The "long-running" tests

For stability:

- 48-hour continuous load.
- Verify:
  - No memory growth.
  - No latency drift.
  - No errors accumulating.

Catches issues that take time to manifest.

## 12. The "chaos" tests

What exists is a set of Rust integration tests, not failure injection during a load run: `crates/brain-storage/tests/random_kill.rs`, `bit_flip.rs` and `io_fault.rs`, `crates/brain-metadata/tests/recovery_chaos.rs` and `schema_apply_chaos.rs`, and `crates/brain-server/tests/recall_chaos.rs`. They run in the ordinary workspace sweep. See [`../18_failure_recovery/07_chaos_testing.md`](../18_failure_recovery/07_chaos_testing.md) for what each covers and what is not covered.

Injecting those failures *while a load run is in flight* is the part this file would add, and it needs the workload generator of §3. It has not been done.

## 13. The instrumentation

A benchmark run captures Brain's own `/metrics` output alongside the driver's numbers: the `brain_*` counters and histograms, plus host resource usage. Scraping it into Prometheus or to files is the operator's choice; Brain exposes the endpoint and nothing more.

Two families a benchmark must not build on, because they are deferred and never emitted: `brain_hnsw_recall_estimate` and `brain_embedder_duration_ms` (with `brain_hnsw_search_visits` and `brain_executor_latency_ms`). A panel over any of them shows no data (`crates/brain-server/src/metrics/mod.rs:31-40`). Embedder timing in particular has to come from the driver, not from Brain.

## 14. Per-operation isolation

For per-operation throughput:

- Test ENCODE only.
- Test RECALL only.
- Etc.

For mixed:
- Test the realistic mix.

Both are useful: per-op for bottleneck analysis, mix for real-world.

## 15. The data scale tests

Repeat key benchmarks at different scales:
- 100K memories.
- 1M memories.
- 10M memories.

Identify scaling characteristics:
- Linear (good).
- Sub-linear (great, indicates good cache effects).
- Super-linear (bad, investigate).

## 16. The reporting format

Results report in this shape. **The numbers below are placeholders showing the format — they are not a result, and no `encode_throughput` run exists:**

```
Benchmark: encode_throughput
Environment: 16-core, 64 GB, NVMe
Data: 1M memories
Run 1: <ops/sec>, p99 <ms>
Run 2: <ops/sec>, p99 <ms>
Run 3: <ops/sec>, p99 <ms>
Median: <ops/sec>, p99 <ms>
Std dev: <percent>
Status: <pass/fail> (target: ≥ 5,000 ops/sec)
```

The environment and data lines are not decoration: without them a figure cannot be compared to anything.

## 17. The CI integration

**No performance target is enforced anywhere, by anything.** This is the single most important thing to know before reading a number in this chapter.

The perf workflow (`.github/workflows/perf-bench.yml`) is **manual dispatch only** — it carries no schedule, so nothing runs it nightly or on any other cadence. It runs two benches on a cloud runner:

- `relation_traverse` (brain-planner) — reports p50s for traversal depths 1–3 and the memory-anchored substrate walk, over a 1000-entity / 5000-relation fixture.
- `lexical_retrieve` (brain-index) — reports p50s for single-term, multi-term-plus-filter and statement-scope queries over a 10K-document corpus.

**Neither bench asserts a latency bound.** Both report their p50s and leave regression detection to Criterion's machine-local baselines; a step fails only if a bench panics or the job times out. The workflow says so itself, and so does each bench's own module doc. The reason is scale and hardware: the §19.02 §2.4 traversal targets are specified at 1M relations per shard and the §2.9 lexical targets at 100K memories / 1M statements, both on the §1 reference hardware, while these harnesses run roughly 10K-scale fixtures on a shared runner. A millisecond bound asserted there would describe the runner, not the implementation.

`just prod-bench` runs the same pair locally, and is documented in the justfile in the same terms: these benches report p50 measurements for an operator to read.

What CI *does* gate, per commit and per PR: `cargo fmt`, the lockfile-versus-manifest check, a workspace build with `--all-targets`, the test sweep plus doctests, clippy with warnings as errors, the doc build with warnings as errors, a release-build smoke for `brain-server`, miri on `brain-storage --lib`, and `cargo audit`. Benches are compile-checked by the build step and never executed.

Two consequences:
- **Reading the numbers is a person's job.** Comparing a dispatched run against a Criterion baseline *on the machine that produced it* is the only signal; a comparison across runners says nothing.
- **Two paths of the many in §19.02 are covered at all.** Every other latency and throughput figure there has no harness. The two chosen are the portable ones: index and traversal work is CPU-and-redb bound, where a shared runner gives a stable enough baseline to compare against.

## 18. The "comparison" benchmarks

**Not shipped.** There is no comparative harness against Pinecone, Weaviate, pgvector or any other system, no comparison dataset, and no recorded comparison result. Running one needs the workload generator of §3, driving each system through its own API over the same corpus.

## 19. The "real production" check

A design goal, not a practice in place: before a release, exercise deployments that look like real ones — a partner's workload, a staging environment carrying real shapes of data, or a synthetic scenario built to match one. CI covers correctness on any box; a realistic workload is what validates the performance criteria, and nothing currently supplies one.

## 20. The "publish everything" principle

A figure is only worth publishing with the things that let a reader reproduce it: the hardware spec, the harness code, the dataset, and the full configuration. A result published without them cannot be checked, and an unreproducible performance claim is the failure mode this chapter exists to prevent — the targets in §19.02 have been mistaken for measured, customer-facing numbers more than once.

---

*Continue to [`05_acceptance_test_suite.md`](05_acceptance_test_suite.md) for the test suite.*
