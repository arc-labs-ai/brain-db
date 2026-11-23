# 07. Embedding Layer

> **TL;DR.** Brain owns the embedding model. Clients send text; the server runs BGE-small-en-v1.5 via candle on the CPU to produce 384-dim L2-normalized vectors, pooled from `[CLS]`. Tokenization, inference, normalization, and an LRU cue cache live here, plus the model fingerprint stamped on every stored vector. Server-owned embedding gives deterministic recall, cue caching, and per-deployment model lock-in that BYO-vector designs cannot match. The CPU model forward pass dominates request latency. A model migration is specified in this chapter and **not built**: nothing re-embeds a stored corpus, and nothing filters a query's candidates by fingerprint.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Implementers of the embedding layer; client implementers needing to understand model semantics |
| Voice | Hybrid (rationale + normative) |
| Depends on | [01. System Architecture](../01_architecture/00_purpose.md), [02. Data Model](../02_data_model/00_purpose.md) |
| Referenced by | [08. Storage](../08_storage/00_purpose.md), [05. Operations](../05_operations/00_purpose.md), [18. Failure Recovery](../18_failure_recovery/00_purpose.md) |

## What this spec defines

Layer L2 of the architecture (see [01.04](../01_architecture/04_layers.md)) — the component responsible for converting text into vectors, and the only layer that does machine learning work. It defines:

- The chosen model (`bge-small-en-v1.5`) and the alternatives considered.
- The tokenization pipeline.
- The inference path. CPU is the only device the loader accepts.
- The LRU cache that absorbs repeated cues.
- The model fingerprint and how it propagates through the data model.
- The model migration procedure — a design, not a shipped capability.

The embedding layer is Brain's most ML-native component. The choices here have outsized impact on the system's quality and operational characteristics.

## What this document covers

- Why Brain owns embedding, rather than accepting pre-computed vectors. ([§ 4 below](#4-why-brain-owns-embedding))
- The chosen model and the alternatives rejected. ([`01_model_choice.md`](01_model_choice.md))
- Tokenization and its bounds. ([`02_inference_pipeline.md`](02_inference_pipeline.md))
- The inference path. ([`02_inference_pipeline.md`](02_inference_pipeline.md))
- L2 normalization and what it gives Brain. ([`02_inference_pipeline.md`](02_inference_pipeline.md))
- The LRU cache that absorbs repeated cues. ([`03_caching.md`](03_caching.md))
- The per-shard CPU batch window, and the GPU path that does not ship. ([`04_batching_gpu.md`](04_batching_gpu.md))
- The model fingerprint as a versioning mechanism. ([`05_fingerprinting.md`](05_fingerprinting.md))
- The model migration design. ([`06_migration.md`](06_migration.md))

## What this document does not cover

- **The vector storage layout.** Defined in [08. Storage](../08_storage/00_purpose.md).
- **How vectors are searched.** Defined in [09. Indexing](../09_indexing/00_purpose.md).
- **How vectors are used in operations.** Defined in [05. Operations](../05_operations/00_purpose.md).
- **The wire-protocol shape of ENCODE.** Defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md) §07.

## 1. The role of the embedding layer

Brain accepts text from agents and stores memories that can be queried by similarity. To enable similarity search, text must be mapped to a vector space where distance approximates semantic relatedness. This is the embedding layer's job.

The pipeline:

```
text → tokenizer → token_ids → model → [CLS] row → L2 normalize → vector
```

Every memory that is admitted goes through this pipeline — ENCODE refuses a namespace with no registered LLM provider credential before the embed runs, so the embedding layer is never reached for those writes. Every cue for `RECALL`/`PLAN`/`REASON` goes through it too. The layer is on the hot path for nearly every operation.

## 2. Latency budget

CPU inference dominates request latency. The shape of the budget:

- Tokenization: well under a millisecond.
- Model forward pass: the whole of the cost, and hardware-dependent. On aarch64 Linux with ten CPUs exposed, one 9-word text measured 16.8 ms at an intra-op width of one, and a roughly 500-token text about 652 ms ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19).
- L2 normalization: a 384-element pass, negligible.

Cache hits skip the model entirely: a BLAKE3 hash plus one LRU lookup under a mutex.

Every latency percentile in this chapter is a **design target**. No p99 has been measured. Whatever the deployment's forward-pass cost turns out to be, it is the dominant component: optimizations here move the user-perceived needle and optimizations elsewhere are noise by comparison.

## 3. The interface

The embedding layer's public interface is the `Dispatcher` trait (`crates/brain-embed/src/dispatcher/cpu.rs:34-63`). Every method is **synchronous** — the forward pass is pure compute, and callers that must not block a reactor go through the off-reactor helpers in `crates/brain-ops/src/embedding.rs` instead:

```rust
pub trait Dispatcher: Send + Sync {
    /// Embed a passage (a vector that goes into the index).
    fn embed(&self, text: &str) -> Result<[f32; VECTOR_DIM], EmbedError>;

    /// Embed a caller-supplied batch in one forward pass.
    fn embed_batch(&self, texts: &[&str]) -> Result<Vec<[f32; VECTOR_DIM]>, EmbedError>;

    /// Embed a query: the BGE retrieval prefix, then `embed`.
    /// Default-implemented; see 02 §12a.
    fn embed_query(&self, text: &str) -> Result<[f32; VECTOR_DIM], EmbedError> { /* … */ }

    /// The active model's 16-byte fingerprint.
    fn fingerprint(&self) -> [u8; 16];
}
```

The trait abstracts model identity from callers: nothing outside this layer knows which model is in use, except through the fingerprint. It carries no `dim()` accessor — the dimensionality is the crate constant `VECTOR_DIM`, and the return type pins it.

Two implementations ship: `CpuDispatcher`, a pass-through to the model, and `CachingDispatcher`, the LRU decorator wrapped around it ([`03_caching.md`](03_caching.md)). A shard holds `CachingDispatcher<CpuDispatcher>` behind `Arc<dyn Dispatcher>`.

## 4. Why Brain owns embedding

[01.04 §L2](../01_architecture/04_layers.md#l2-embedding-layer) summarizes this; here's the long version.

Server-owned embedding gives Brain capabilities that are difficult or impossible if the client supplied vectors:

### 4.1 Deduplication on the server's own view of the text

`ENCODE` with `deduplicate = true` collapses a repeat onto the existing memory. The test is **exact**: BLAKE3 of the text, scoped to `(space, session)`, looked up in the `fingerprints` table before the embed runs at all (`crates/brain-ops/src/handlers/encode.rs:200-221`). There is no near-duplicate vector comparison on the write path — a cosine threshold against stored vectors would be a different feature, and it is not built. What server-owned embedding buys here is that the server sees the text, so it can hash it; with client-supplied vectors it has nothing to hash.

### 4.2 Re-embedding on model upgrade is possible in principle

Because the server holds both the model and the stored text, re-embedding a corpus is a thing it *could* do, where a BYO-vector design would have to ask every client to re-encode. Brain does not do it: no migration operation exists ([`06_migration.md`](06_migration.md)).

### 4.3 Cue caching

Brain caches embedded cues. Repeated `RECALL` / `PLAN` / `REASON` cues skip inference entirely. Client-supplied vectors don't get this benefit. The cache covers the single-text path only; `ENCODE` goes through the shard's batch window, which bypasses it ([`03_caching.md`](03_caching.md) §11).

### 4.4 Per-deployment model lock-in

The operator chooses the model. Agents using Brain get the operator's choice; they don't have to coordinate model versions or worry about cross-model incompatibility within a deployment.

### 4.5 Embedding correctness

Brain verifies that vectors are well-formed (correct dimensionality, finite, normalized). With client-supplied vectors, ill-formed inputs would be Brain's problem to detect or tolerate.

### 4.6 The cost

Brain has to host an ML inference workload. This is non-trivial:

- The model has weights (typically 30–500 MiB) that need to be loaded and resident.
- Inference uses CPU or GPU, both of which need to be available.
- The model's quality directly affects retrieval quality; choosing the model is a decision with cognitive consequences.

Brain accepts this cost. The capabilities §4.1–4.5 outweigh the operational complexity.

Two of those costs are concrete numbers rather than estimates: the weights are read in full at startup (`candle_core::safetensors::load`, a one-time ~130 MiB allocation, chosen over the mmap'd loader so the crate keeps `#![forbid(unsafe_code)]`), and inference is CPU-only — `Device::Cuda(_)` is refused at load.

## 5. The escape hatch

For deployments that genuinely need to bring their own vectors — domain-specific or multi-modal models that the operator can't or doesn't want to host — Brain provides `ENCODE_VECTOR_DIRECT`. The protocol carries a vector along with a model fingerprint; Brain stores it as-is.

This is detailed in [04. Wire Protocol](../04_wire_protocol/00_purpose.md) §07.4. It exists to support domain-specific or multi-modal vectors the operator cannot host inside Brain; it is not the default path.

## 6. Position in the architecture

The embedding layer sits between the connection layer (L1) and the planner (L3):

- Receives text from L1 as part of `ENCODE`, `RECALL`, `PLAN`, `REASON` requests.
- Returns the vector plus the model fingerprint.
- The planner / executors below use the vector for ANN search, attractor dynamics, etc.

The layer has its own configuration, its own error space, and its own observability. It's a clean module, replaceable in principle (e.g., for a different model family) without changing the layers above or below it.

---

*Continue to [`01_model_choice.md`](01_model_choice.md) for the model selection rationale.*
