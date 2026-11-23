# 19.03 Recall Quality

The accuracy and quality criteria for RECALL — the core operation that makes Brain useful.

> **Every recall figure in this file is a target, not a measured result.** Brain carries no recall measurement: the sampled recall estimator is not wired, so `brain_hnsw_recall_estimate` is never emitted and the worker stamps a constant (§8).
>
> **A recall measurement is also not reproducible across ingests.** LLM extraction is part of the write path, so two ingests of the same corpus produce different derived indexes — different statements, different entity resolutions, different HyPE questions. Reads over a fixed index are exact and repeatable (§16); the index itself is not. Any recall-quality figure must name the ingest it came from, and two figures from two ingests of the same corpus are not comparable.

## 1. The metric

Recall@K: of the true top-K results (computed by exhaustive search), how many does Brain's HNSW return?

Formula:

```
recall@K = |HNSW_top_K ∩ exhaustive_top_K| / K
```

If HNSW returns the perfect set: recall = 1.0. If it misses 2 out of 10: recall = 0.8.

## 2. The targets

> **Targets awaiting measurement, not observed results.**

| Metric | Target |
|---|---|
| Recall@10 (default settings) | ≥ 0.95 |
| Recall@10 (tuned for higher) | ≥ 0.99 |
| Recall@100 | ≥ 0.90 |
| Recall@1 | ≥ 0.97 (top-1 should almost always be correct) |

These are benchmark-time targets, verified by measuring against an exhaustive baseline during a benchmark run. They are **advisory for v1.0** — [`06_complete_acceptance.md`](06_complete_acceptance.md) locks on the functional and operational criteria, not on these.

## 3. The conditions

Targets apply at:
- 1M memories per shard.
- Default memory-HNSW parameters: `M=16`, `ef_construction=200`, `ef_search=64`, with per-query `ef_search` overrides capped at 500 (`crates/brain-index/src/params.rs:28-30,86-110`).
- Mix of fresh and aged data.

The statement corpus is tuned differently — `M=32`, `ef_search=128` — because statement renderings cluster more tightly than memory prose; see [`../13_retrievers/03_semantic_retriever.md`](../13_retrievers/03_semantic_retriever.md) §1. Recall targets in this section are stated for the memory corpus.

A single-space query may not touch the HNSW at all: a space at or below 20 000 live memories is served by an exact per-space scan whose recall is 1.0 by construction (see [`../20_tenancy/00_purpose.md`](../20_tenancy/00_purpose.md) §6). The approximate-recall targets below describe the shared-index path, which is what a large space or a namespace-wide read uses.

## 4. The data dependence

Recall varies with data:
- Well-clustered data: high recall easy.
- Uniformly random data: harder to achieve high recall.

Brain's targets assume realistic data: AI agent memories with some structure.

For pathological cases (e.g., near-orthogonal vectors), recall may be lower. Such cases are documented but not the primary target.

## 5. The "ef_search" tuning

ef_search trades recall for latency.

> **The table is the expected shape of that trade-off — every cell is an estimate, not a measurement.** No row has been measured on any Brain corpus.

| ef_search | Expected recall@10 | Expected latency |
|---|---|---|
| 32 | ~0.92 | ~2 ms |
| 64 (default) | ~0.95 | ~3-5 ms |
| 128 | ~0.98 | ~6-10 ms |
| 256 | ~0.99 | ~12-20 ms |

Brain ships with `[hnsw] ef_search = 64`, and a per-query override is clamped to `[k, ef_search_max]` with `ef_search_max = 500`. An operator tuning this measures on their own corpus; the shipped `[hnsw] ef_factor` note says as much, recording that a small-corpus A/B moved one hand-authored set and did nothing for a larger generated one.

## 6. The "M" trade-off

M (max edges per node) trades index size for quality.

> **Estimates, not measurements.** The recall column is ordinary HNSW behaviour at these parameters, not a figure measured on a Brain corpus.

| M | Expected recall@10 | Index size |
|---|---|---|
| 8 | ~0.93 | small |
| 16 (default) | ~0.95 | medium |
| 32 | ~0.97 | large |
| 64 | ~0.98 | very large |

`m` is validated into `4..=64`, so those are the ends of the range. M=16 is the shipped balance: larger M for higher recall, smaller for memory savings.

## 7. The "post-rebuild" recall

Right after a fresh build:
- Target recall: ~0.95-0.97 at default settings. Expected, not measured.
- This is the "best case" Brain offers.

After many tombstones accumulate:
- Recall drops over time.
- The maintenance worker rebuilds, but **on tombstone ratio, not on recall** — see §8.

The maintenance worker wakes every 5 minutes, collects index statistics, and decides one of three actions (`crates/brain-workers/src/workers/hnsw_maint.rs:1-11,67-98`):

| Condition | Action |
|---|---|
| tombstone ratio > 0.30 | full rebuild |
| recall estimate < 0.90 | full rebuild |
| tombstone ratio > 0.15 **or** recall estimate < 0.93 | schedule a rebuild soon |
| otherwise | nothing |

A runtime rebuild streams the surviving `(MemoryId, vector)` pairs **from redb**, folds in the live pending buffer so no concurrent write is lost, and publishes the result as a new epoch in one atomic swap.

The substrate matters: it joins `MEMORIES_TABLE` for membership and tombstone state with the per-memory artifact bundle for the durable write-time vector. **It is not the arena.** The arena is written only by WAL recovery at startup, so a live encode never reaches it and a runtime rebuild from the arena would silently drop every same-run memory (`crates/brain-server/src/shard/adapters.rs:179-193`). The arena is the substrate for exactly one rebuild — the memory HNSW's at boot, where the arena *is* the freshly-replayed image of every durable memory (`crates/brain-server/src/shard/mod.rs:3924-3940`). Every other derived index rebuilds from redb at boot and on demand alike (`crates/brain-server/src/shard/rebuild.rs:1-21`).

## 8. The recall-degradation check

The intended check is a sampled one: take a set of cues, run each against both the HNSW and an exhaustive scan, and report the overlap as `brain_hnsw_recall_estimate`.

**It is not wired.** Query-sample logging does not exist, the worker stamps `recall_estimate = 1.0` unconditionally, and `brain_hnsw_recall_estimate` is a deferred metric family that `/metrics` does not carry (`crates/brain-workers/src/workers/hnsw_maint.rs:14-17,52-55,211`; `crates/brain-server/src/metrics/mod.rs:31-36`).

Two consequences, and both matter when reading the targets in §2:

- **The recall-based rebuild thresholds in §7 never fire.** A constant 1.0 never falls below 0.90 or 0.93. In practice the **tombstone ratio is the only trigger** — which is a reasonable proxy, since tombstone accumulation is the mechanism by which recall decays, but it is a proxy and not the measurement. An index degraded for any other reason is not detected. The thresholds are kept, not deleted: they are the live decision function, unit-tested as a pure function, and they begin to act the moment sampling is wired.
- **Recall@K in §2 is not self-monitored in production.** Those are benchmark-time targets, verified by measuring against an exhaustive baseline during a benchmark run. A deployment that wants continuous recall assurance has to sample externally; Brain does not currently tell it when recall has slipped.

## 9. The "above 1M" recall

Expected at larger scales, as targets:
- 10M memories: recall ~0.92-0.94 at default settings.
- 100M memories: recall depends heavily on data structure; may need larger M.

Acceptance is at 1M. Larger scales are supported with possible tuning.

## 10. The "filtered search" recall

When filters are applied (e.g., agent ID):
- HNSW may filter post-search (fast, but reduces recall if many candidates filtered).
- Or pre-search (slower).

Brain's default: post-filter for typical filter selectivity (~10-50% pass).

For very low selectivity (e.g., 1% pass), recall may be artificially low. Operators tune ef_search higher in such cases.

## 11. The "exact-match" recall

For the original text used during ENCODE:
- RECALL with that exact text should return the memory.
- Similarity should be ≥ 0.99 (essentially 1.0, modulo numerical precision).

This is the "smoke test" — can Brain find what it stored?

The check to run: encode 1000 memories; query each with its original text; verify each returns the correct top-1. Allow for the lexical group commit — a query racing it can rank the fresh memory out of the returned set even though it is in the semantic index (see [`01_correctness_and_durability.md`](01_correctness_and_durability.md) §7 of Durability Criteria).

## 12. The "near-duplicate" detection

Two memories with very similar text (paraphrases, slight edits):
- Should be highly ranked relative to dissimilar memories.

Tested: encode pairs of paraphrases; query with one of each pair; verify both rank in top-K.

## 13. The "semantic match" quality

Beyond exact and near-duplicate:
- Conceptually similar but textually different memories should be highly ranked.

This depends on the embedding model's quality, not just HNSW. Brain embeds with BGE-small-en-v1.5 at 384 dimensions, and the upper bound on semantic match quality is the model, not the index.

One model-specific detail is load-bearing for short queries: BGE is an asymmetric-retrieval model, so a query is embedded with a prefix that a stored passage is not (`crates/brain-embed/src/dispatcher/cpu.rs:66-70`). Skipping that prefix degrades short-query recall badly, and because query and passage embeddings of the same surface text are then distinct, they also occupy independent cache rows.

## 14. The "long tail" cases

Some queries have:
- No good match in the data.
- Many equally-mediocre matches.

Brain returns its best K, even if all are weak. Application logic decides if results are "good enough" via the similarity score.

## 15. The score interpretation

Cosine similarity score in [-1, 1]:
- > 0.9: very similar.
- 0.7 - 0.9: similar.
- 0.5 - 0.7: somewhat related.
- < 0.5: weak relationship.

Applications threshold based on these. Brain doesn't filter by score; that's application logic.

## 16. The "consistent ranking" property

Within a single Brain state:
- The same query returns the same results in the same order.
- Subject to no concurrent state changes.

For repeated queries: deterministic. (HNSW's randomness is at build time, not search time.)

## 17. The "recall after FORGET" semantics

When memory M is FORGOTTEN:
- It shouldn't appear in subsequent queries.
- Tombstone logic enforces this.

If M does appear (post-FORGET): bug.

Tested: FORGET 100 memories; verify they don't appear in queries.

## 18. The "quality regression" guarding

**No recall-quality check runs in CI.** CI runs the workspace test sweep, doctests, clippy, the doc build, miri on the storage layer and `cargo audit`. There is no job that builds an index over a fixed dataset, computes recall over a query set and compares it to a baseline, so a recall regression in the HNSW or the embedder is not caught automatically.

The intended check, as a design goal: build the index from a fixed dataset, compute recall on a held query set, compare to the previous release, and investigate a drop above 1% absolute. Two things have to land first — a fixed dataset that survives the reproducibility problem in the note at the head of this file, and the sampled estimator of §8.

What does exist is narrower and worth not confusing with this: the high-selectivity recall probe (`crates/brain-ops/tests/recall_probe.rs`), whose job is to compare the shared-index arm against the exact per-space arm, not to track recall release over release. Its light smoke arm runs in the normal sweep.

## 19. Quality vs Performance

The defaults (M=16, ef_search=64) are chosen to balance two targets:
- Recall ≥ 0.95.
- Latency p99 ≤ 25 ms.

Neither has been measured; the balance is a design choice, not a measured optimum.

Tuning goes one way or the other:
- For higher recall: more memory and longer search.
- For lower latency: lower recall.

Operators choose based on their needs.

## 20. The "honesty" about recall limits

HNSW is approximate:
- 0.95 recall means 5% of answers might miss the true top-K.
- For most agent applications: acceptable.

For applications that need 100% recall:
- Use exhaustive search (slow).
- Or, use HNSW for candidates + exhaustive re-rank.

Brain provides HNSW; for niche requirements, applications layer on top.

---

*Continue to [`04_benchmark_methodology.md`](04_benchmark_methodology.md) for benchmark methodology.*
