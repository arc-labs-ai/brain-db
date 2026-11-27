# 19. Benchmarks + Acceptance Criteria

> **TL;DR.** The acceptance criteria for v1.0. **Every number in this chapter is a target or an acceptance criterion, never a measurement.** No latency percentile anywhere in it has been measured on any path — there is no measured p99 for any Brain operation — and no throughput, resource or recall figure below is an observed result unless the text says so in those words. The v1.0 lock gate is [`06_complete_acceptance.md`](06_complete_acceptance.md), which locks on the **functional** and **operational** criteria and holds the performance criteria advisory. The intended measurement shape is a 70/25/5 workload mix on reference hardware (16-core x86_64, 64 GB RAM, NVMe SSD) at 100K/1M/10M memory scales with cold-start and warm-up phases; the harness that would produce it on that hardware does not ship.

> **Reading rule.** A target states what Brain must achieve when someone measures it. Quoting one as a measured, customer-facing number is a misreading this chapter has suffered repeatedly, so each table restates the qualifier at its own head rather than relying on an intro paragraph.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Brain implementers; QA teams |
| Voice | Hybrid (rationale + normative) |
| Depends on | All earlier specs |
| Referenced by | — |

## What this spec defines

The performance and correctness criteria Brain v1 must meet. Both numerical targets (throughput, latency) and qualitative criteria (correctness, recoverability).

This document specifies what Brain v1 must do — the criteria for "this is done".

## What this document covers

- Correctness criteria (Brain behaves as specified).
- Performance targets (latency, throughput, resources).
- Recall quality (the HNSW returns useful results).
- Durability criteria (no data loss for committed operations).
- Benchmark methodology (how to measure).
- An acceptance test suite (executable specification).

## What this document does not cover

- **The architecture and behavior.** Defined in earlier specs.
- **Operational concerns.** Defined in [17. Observability](../17_observability/00_purpose.md).

## 1. Why a benchmark spec

Without explicit targets:

- "Done" is subjective.
- Performance regressions go undetected.
- Different teams measure differently.

This spec sets concrete targets so claims can be checked.

## 2. The two kinds of criteria

- **MUST**: required for v1 release. Not meeting one of these blocks release.
- **SHOULD**: aspirational targets. Should aim for; failing one isn't a release blocker but is a known gap.

## 3. The "v1 scope"

Brain is a single-node server. Clustering and replication are **not shipped and not planned**, so every criterion here is stated for one machine, and there is no second set of criteria waiting on a distributed mode.

## 4. The reference hardware

Benchmarks run on:

- **Standard**: 16-core x86_64 (e.g., AWS c6i.8xlarge), 64 GB RAM, NVMe SSD.
- **Small**: 4-core, 16 GB RAM, NVMe SSD (for "minimum viable" testing).
- **Large**: 64-core, 256 GB RAM, NVMe SSD (for "high-end" testing).

Targets reference the standard. Other hardware scales proportionally (with caveats).

## 5. The "real workload" definition

Benchmarks use a realistic workload mix:

- 70% RECALL (cue-based search).
- 25% ENCODE (new memories).
- 3% LINK / UNLINK (edges).
- 2% other (PLAN, REASON, FORGET).

This matches typical AI agent workloads.

## 6. The data shape

Memories:
- Average text size: 1 KB (typical for a chat exchange or knowledge bullet).
- Vector dimension: **1024** lanes, L2-normalised — `brain_core::VECTOR_DIM` (`crates/brain-core/src/lib.rs:24`). The engine stores one width and refuses any other where it enters, so the dimension is a property of the build and not a benchmark choice. The model is the configured endpoint's; what the endpoint is asked for is this width.
- Text length: no cap applies on this side. How a text divides into tokens is the endpoint's business, and a text past the endpoint's own limit is refused by it rather than truncated here, so a 1 KB average sits well inside any endpoint's limit.
- Salience: distributed [0.1, 1.0].
- Edges: average 5 per memory, distributed (some have 0, some 50).

Dimension affects sealed redb payload size and HNSW vector residency: 1024
f32 lanes use 4096 plaintext bytes before sealing. Arena slots remain exactly
64 metadata bytes regardless of vector width or text length; include its
4096-byte header when reporting file size.

**Brain embeds server-side, through one configured endpoint.** It does not take vectors from the client on the default path, so a benchmark's write latency includes an HTTP round trip it does not control and its write throughput is bounded by that endpoint's rate limit as much as by the engine. A benchmark that wants to measure the engine rather than the endpoint supplies its own `Dispatcher`, as the harnesses do; a benchmark that reports end-to-end write latency must say which endpoint it measured.

## 7. The dataset sizes

Tested at scales:
- 100K memories per shard.
- 1M memories per shard.
- 10M memories per shard.

The 1M case is the primary target. 100K verifies "small case works"; 10M verifies "large case scales".

## 8. The "before benchmarking" prep

Each benchmark run:
- Cold-start the node.
- Warm-up phase (5 minutes of mixed load) to establish caches.
- Measurement phase (10 minutes for steady-state).

Cold-start results are reported separately if relevant.

## 9. The "regression catching"

The intended practice, run by hand against a release candidate — no automation enforces it:

- Compare to the previous release on the same machine.
- A p99 latency rise above 20% is worth investigating.
- A throughput drop above 10% is worth investigating.

What ships instead is narrower: two Criterion benches, `relation_traverse` and `lexical_retrieve`, dispatched manually and read by an operator against a machine-local baseline. Neither asserts a bound. See [`04_benchmark_methodology.md`](04_benchmark_methodology.md) §17.

## 10. The "first principles" justification

Where the targets look aggressive, each is reasoned from a device or model property rather than picked:

- p99 latency 25 ms for RECALL: within reach of the embedder forward pass plus an HNSW search.
- Throughput 10K ops/s/shard: the order of NVMe random-read rates (~50K IOPS).
- HNSW recall > 95%: ordinary HNSW behaviour at the shipped parameters.

These are the reasons the targets are plausible. None of the three has been measured on reference hardware.

## 11. The "publish honest numbers" principle

Any published benchmark result must carry the hardware used, the workload generator, the dataset and the full configuration, so a reader can reproduce it. A figure published without them is a figure nobody can check.

The corollary binds this chapter: **nothing here may be republished as a measured number.** These are the criteria a measurement would be judged against. There is no measured result set to publish.

## 12. The "comparison to alternatives"

**Not shipped.** There is no comparative benchmark against Pinecone, Weaviate, Milvus, pgvector or any other system — no harness, no dataset, no recorded result. A comparison would need a workload generator driving each system's own API over the same corpus, which does not exist in this repo.

Stated as a design goal: if a comparison is published, it reports where Brain is faster, where it is competitive and where the alternative is better, under the disclosure rules of §11.

## 13. The acceptance "gates"

[`06_complete_acceptance.md`](06_complete_acceptance.md) is the v1.0 gate and is authoritative on which of these block a release. It splits them:

```
LOCK GATES (hardware-independent, run in CI on any box):
  Correctness   — the workspace test sweep plus doctests pass.
  Durability    — no data loss for committed writes under the crash tests.
  Operational   — shutdown, recovery, rebuild, backfill, metrics, audit.

ADVISORY (reference hardware; measured post-lock, never a blocker):
  Latency       — per-operation percentile targets at 1M memories.
  Throughput    — per-shard sustained targets at 1M memories.
  Recall        — recall@K targets at default parameters.
  Resource      — CPU / RAM / disk budgets.
```

A miss on an advisory criterion is a tuning follow-up. The reason is stated in §06: a gate nobody can reproduce is not a gate, and several of the performance figures are per-core model-inference costs that move with ISA and clock.

## 14. The "known limitations" disclosure

Brain v1 does not claim:
- Sub-millisecond p99 latency.
- 100K+ ops/s/shard throughput for a text ENCODE. That path pays one embedder forward pass per request, so its per-shard ceiling is a per-core model-inference rate.
- Cross-shard transactions.
- Clustering, replication or failover. **Not shipped, and not planned** — Brain is a single-node server, and there is no embedded mode either.

## 15. The "test, then deploy"

Acceptance tests run pre-release. Pre-deployment, operators run their own tests:

- Their workload.
- Their hardware.
- Their data.

Brain's tests provide a baseline; operators verify for their environment.

## 16. The "ongoing measurement"

Benchmarks aren't just for release. In production:

- Per-deployment metrics (per [17. Observability](../17_observability/00_purpose.md)).
- Compare against benchmark targets.
- Investigate divergences.

Production should match benchmark performance, modulo workload differences.

## 17. The "what counts as v1"

V1 is:
- Single-node.
- The five cognitive primitives — `ENCODE`, `RECALL`, `PLAN`, `REASON`, `FORGET`.
- All documented features.
- The functional and operational lock gates of [`06_complete_acceptance.md`](06_complete_acceptance.md), passing.

Anything beyond is v1.x.

---

*Continue to [`01_correctness_and_durability.md`](01_correctness_and_durability.md) for correctness criteria.*
