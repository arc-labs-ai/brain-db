# 09.07 Product Quantization

> **TL;DR. Product quantization is not in Brain's read path.** Every HNSW
> corpus in every shard runs at full precision, scoring exact cosine, and no
> search, insert, rebuild, snapshot or admin operation touches a PQ code. What
> exists is `crates/brain-index/src/pq/` — a complete, compiled, tested
> implementation of PQ training, encoding, ADC/SDC distance and re-ranking that
> **nothing outside its own module calls.** `IndexParams` has no `pq` field, the
> published `MainEpoch` has no codebook, and the snapshot format
> (`format_version = 3`) carries no codebook sibling. This file specifies the
> module that exists and is explicit about the integration that does not.

## Status

| Field | Value |
|---|---|
| Status | **Not shipped.** Module compiled, never invoked on any production path |
| Audience | Implementers who would wire PQ in; readers deciding whether PQ explains a memory figure (it does not) |
| Voice | Normative about what exists; roadmap clearly labelled as such |
| Depends on | [09.00 Purpose](00_purpose.md), [09.01 HNSW Basics](01_hnsw_basics.md), [09.03 HNSW Lifecycle](03_hnsw_lifecycle.md), [09.04 Concurrency](04_concurrency.md) |
| Referenced by | [01.07 Wedges & Roadmap](../01_architecture/07_wedges_and_roadmap.md) (the IVF+PQ wedge remains open) |

## 1. What is absent

An operator or a capacity planner needs this list before anything else in the
file, because each item is somewhere PQ would have to appear and does not:

- **No configuration.** There is no `[pq]` section, no `pq` key under `[hnsw]`,
  and no `pq` field on `IndexParams` — whose fields are exactly `m`,
  `ef_construction`, `ef_search`, `ef_search_max`, `ef_factor`. The config
  structs use `deny_unknown_fields`, so inventing a key is a boot failure.
- **No PQ in a published generation.** `MainEpoch` holds an `HnswIndex` and an
  `epoch_id`. There is nowhere for a codebook or an SDC table to live across a
  generation swap.
- **No PQ in the graph payload.** The memory index is `Hnsw<f32, DistCosine>`.
  Nodes carry full-precision vectors and `HnswIndex::search` returns exact
  cosine similarity; its own contract states the score needs no re-rank.
- **No PQ in a snapshot.** The wrapper's `format_version` is `3` —
  full-precision HNSW, two `hnsw_rs` siblings and no codebook file, with
  cross-file BLAKE3 over those two only ([`03_hnsw_lifecycle.md`](03_hnsw_lifecycle.md) §5.1).
- **No activation surface.** `/v1/rebuild?index=` accepts `memory_hnsw`,
  `entity_hnsw`, `hype_hnsw`, `statement_question_hnsw`, `all`,
  `tantivy_memory` and `tantivy_statement`. There is no codebook-rebuild
  target and no PQ toggle on any wire verb.
- **No recall gate and no revert.** Nothing samples recall anywhere in the
  engine — the maintenance worker stamps `recall_estimate = 1.0` because
  query-sample logging is not wired — so there is no mechanism that could
  detect PQ recall loss or revert a corpus on it.

**Consequence for capacity planning.** Per-vector residency is the
full-precision figure: a sealed redb `memory_vectors` row and `hnsw_rs`'s
per-node `Vec<f32>` copy. Arena capacity adds 64 metadata bytes per slot,
not another vector. PQ reduces none of these allocations today.

## 2. What exists

`crates/brain-index/src/pq/` is a closed, self-contained module. Its public
surface, re-exported from the crate root:

| Item | Module | What it is |
|---|---|---|
| `PqParams`, `PqParamsError` | `pq::params` | Knobs and their validation |
| `PQ_BITS_V1`, `PQ_CENTROIDS_PER_SUBSPACE` | `pq::params` | `8` and `256` |
| `MIN_TRAINING_SAMPLE`, `MAX_TRAINING_SAMPLE` | `pq::params` | `4_096` and `1_048_576` |
| `Codebook`, `CodebookError` | `pq::codebook` | The trained quantiser, with `serialize` / `deserialize` over a magic + version header |
| `train`, `KmeansError` | `pq::kmeans` | Deterministic k-means++ trainer |
| `encode`, `encode_batch`, `EncodeError` | `pq::encode` | Vector → `[u8; m]` code |
| `adc`, `sdc`, `Lut`, `LutGuard`, `SdcTable`, `PqDist`, `install_search_lut` | `pq::distance` | The two distance kernels and the thread-local LUT installation |
| `bootstrap_codebook`, `BOOTSTRAP_M` | `pq::bootstrap` | A process-global codebook trained once, lazily, from a fixed-seed synthetic sample |
| `rerank` | `pq::rerank` | Exact-cosine re-rank of ADC candidates against a caller-supplied vector lookup |

Every one of these is reachable only from the module's own unit tests. A grep
for any of them across `crates/` outside `pq/` and the crate's `lib.rs`
re-export list returns nothing.

## 3. Parameters

`PqParams::default_v1()`:

| Field | Default | Validated range | Notes |
|---|---|---|---|
| `m` | 8 | must divide `VECTOR_DIM` (384) evenly, non-zero | 384 / 8 = 48-dim subspaces |
| `bits` | 8 | **only** 8 | 256 centroids per subspace; a `[u8; m]` code. `bits = 4` is rejected |
| `training_sample` | 65_536 | 4_096 ..= 1_048_576 | |
| `kmeans_iters` | 25 | 5 ..= 100 | Lloyd iterations; the bound is on total passes, not converged ones |
| `rerank_factor` | 4 | 1 ..= 16 | Over-fetch factor `K′ = rerank_factor · K` |

`PqParams` is a free-standing struct. Nothing in the engine holds one.

## 4. Codebook training

A codebook is `m` subspace codebooks of `2^bits` centroids each, every centroid
`D/m` floats wide: `m × 2^bits × (D/m) × 4` bytes. At the defaults that is
`8 × 256 × 48 × 4 = 393_216` bytes.

`train(sample, params, seed)` runs, per subspace `s ∈ [0, m)`:

1. Slice each sample vector to its `s`-th `D/m`-wide chunk.
2. k-means++ seeding: one point drawn from the sample, then each further
   centroid drawn with probability weighted by squared distance to the nearest
   already-chosen centroid.
3. `kmeans_iters` Lloyd iterations: assign each point to its nearest centroid,
   recompute each centroid as the mean of its assignments.
4. A centroid that receives zero assignments is re-seeded from the point
   furthest from any centroid, inside the same iteration.

**Determinism** comes from the `seed` argument, not from the sample's contents.
The trainer derives one SplitMix64 stream per subspace by mixing the caller's
seed with the subspace index, so the same `(sample, seed)` pair always yields
the same codebook. Two shards training on different samples produce different
codebooks, and codebooks are not interchangeable between them.

`bootstrap_codebook()` is the one caller-free entry point: it trains once per
process, lazily, at `BOOTSTRAP_M = 8` against a synthetic sample generated from
a fixed seed, so every process in a deployment would observe the same cold-start
codebook. It is a `OnceLock`; nothing in the shard reads it.

## 5. Encoding

```
for s in 0..m:
    chunk = v[s*(D/m)..(s+1)*(D/m)]
    c[s] = argmin_k ||chunk - codebook[s][k]||²
```

`O(2^bits · D)` per vector — 98 304 multiplies at the defaults. `encode_batch`
amortises the setup across a slice of vectors.

## 6. Distance computation

### 6.1 Asymmetric Distance Computation (ADC)

Query full-precision, target a PQ code. Higher recall than SDC because the
query side carries no quantisation error.

`Lut` is built once per query, before traversal:

```
for s in 0..m:
    chunk_q = query[s*(D/m)..(s+1)*(D/m)]
    for k in 0..2^bits:
        LUT[s][k] = ||chunk_q - codebook[s][k]||²
```

`m · 2^bits · 4` bytes = 8 KiB at the defaults.

`adc(LUT, code)` is then `m` table lookups and `m` adds — `O(m)` per candidate
instead of `O(D)`. `install_search_lut` installs a `Lut` into a thread-local and
returns a `LutGuard`; `PqDist` is the `hnsw_rs` `Distance` impl that reads it.

### 6.2 Symmetric Distance Computation (SDC)

Both endpoints are codes — the shape graph construction would need, since an
inserter has no full-precision query. `SdcTable` precomputes
`SDC[s][i][j] = ||codebook[s][i] - codebook[s][j]||²`, `m · (2^bits)² · 4`
bytes = 2 MiB at the defaults. `sdc(table, code_a, code_b)` sums `m` lookups.

SDC carries quantisation error on both sides. For graph construction that is
tolerable — the graph is approximate by nature and construction error is
dominated by `ef_construction`'s breadth.

### 6.3 Re-rank

`rerank(candidates, query, k, arena_lookup)` takes ADC-ordered candidates,
resolves each id through the caller's lookup closure, scores exact cosine (a
plain dot product, since BGE output is L2-normalised), re-sorts descending and
truncates to `k`. A lookup returning `None` drops that candidate silently, so
the result may be shorter than `k`.

The closure is the module's only dependency on vector storage.

## 7. What wiring PQ in would require

Roadmap, not a specification of behaviour — none of this is built, and no
sequencing is committed:

1. A `pq` field on `IndexParams`, a `[hnsw]` key to populate it, and
   validation that rejects it where a corpus cannot support it.
2. A codebook and `SdcTable` carried on the published generation, so a reader
   observing a new graph observes the matching quantiser in the same
   `ArcSwap::store`.
3. A codebook field in the snapshot wrapper and a `format_version` bump, since
   version 3 states there is no codebook sibling.
4. A rebuild target that trains and re-encodes a corpus, reachable from
   `/v1/rebuild?index=`.
5. A recall evaluation. Nothing measures recall today, so there is no baseline
   to compare a PQ corpus against and no signal that could gate activation.

## 8. What this file does not cover

- **Pure IVF** (coarse cells, no graph). Still in the wedge backlog (§01.07).
- **Multi-codebook variants** (residual PQ, optimised PQ). Not implemented in
  any form.
- **A PQ wire or admin surface.** None exists to document.

---

*Continues from [`06_persistence.md`](06_persistence.md); continue to
[`08_failure_modes.md`](08_failure_modes.md). The architectural
wedge this file does **not** resolve is in
[`01_architecture/07_wedges_and_roadmap.md`](../01_architecture/07_wedges_and_roadmap.md)
under "IVF + Product Quantization on top of HNSW".*
