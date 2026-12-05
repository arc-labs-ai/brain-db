# 07. Embedding Layer

> **TL;DR.** Brain owns the embedding model by owning the endpoint that serves it. Clients send text; the deployment embeds it through one configured OpenAI-compatible endpoint, asked for `brain_core::VECTOR_DIM` = 1024 lanes, and every row that comes back is checked and L2-normalized before it is stored. Request shaping, the width and finiteness contract, normalization and an LRU cue cache live here, plus the model fingerprint stamped on every stored vector. Server-owned embedding gives deterministic recall, cue caching, and per-deployment model lock-in that BYO-vector designs cannot match. A network round trip dominates request latency. A model migration is specified in this chapter and **not built**: nothing re-embeds a stored corpus, and nothing filters a query's candidates by fingerprint.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Implementers of the embedding layer; client implementers needing to understand model semantics |
| Voice | Hybrid (rationale + normative) |
| Depends on | [01. System Architecture](../01_architecture/00_purpose.md), [02. Data Model](../02_data_model/00_purpose.md) |
| Referenced by | [08. Storage](../08_storage/00_purpose.md), [05. Operations](../05_operations/00_purpose.md), [18. Failure Recovery](../18_failure_recovery/00_purpose.md) |

## What this spec defines

Layer L2 of the architecture (see [01.04](../01_architecture/04_layers.md)) — the component responsible for converting text into vectors, and the only layer whose work is a model's. It defines:

- The configured endpoint, what a deployment is bound to once it has one, and the alternatives considered.
- The request the endpoint is sent and the contract its answer must satisfy.
- The width and the normalization every stored vector carries.
- The LRU cache that absorbs repeated cues.
- The model fingerprint and how it propagates through the data model.
- The model migration procedure — a design, not a shipped capability.

The embedding layer is Brain's one dependency on a model it does not run. The choices here have outsized impact on the system's quality and operational characteristics.

## What this document covers

- Why Brain owns embedding, rather than accepting pre-computed vectors. ([§ 4 below](#4-why-brain-owns-embedding))
- The configured endpoint and the alternatives rejected. ([`01_model_choice.md`](01_model_choice.md))
- The request, the response contract and what a row must satisfy. ([`02_inference_pipeline.md`](02_inference_pipeline.md))
- L2 normalization and what it gives Brain. ([`02_inference_pipeline.md`](02_inference_pipeline.md))
- The LRU cache that absorbs repeated cues. ([`03_caching.md`](03_caching.md))
- The per-shard batch window, and the batching a provider's own array limit permits. ([`04_batching_gpu.md`](04_batching_gpu.md))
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
text → request body → endpoint → row → width + finiteness check → L2 normalize → vector
```

Every memory that is admitted goes through this pipeline — ENCODE refuses a namespace with no registered LLM provider credential before the embed runs, so the embedding layer is never reached for those writes. Every cue for `RECALL`/`PLAN`/`REASON` goes through it too. The layer is on the hot path for nearly every operation.

## 2. Latency budget

A network round trip dominates request latency. The shape of the budget:

- Request shaping and response decode: well under a millisecond. The response is asked for as base64 of raw little-endian floats, so a row's decode is a byte copy rather than 1024 float parses ([`02_inference_pipeline.md`](02_inference_pipeline.md) §2).
- The round trip: the whole of the cost, and a property of the endpoint and the path to it. One live boot's startup probe measured **538 ms** ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19).
- L2 normalization: a 1024-element pass, negligible.

Cache hits skip the endpoint entirely: a BLAKE3 hash plus one LRU lookup under a mutex. They also skip the endpoint's bill.

Every latency percentile in this chapter is a **design target**. No p99 has been measured. Whatever the deployment's round trip turns out to be, it is the dominant component: optimizations that avoid a round trip move the user-perceived needle and optimizations elsewhere are noise by comparison.

## 3. The interface

The embedding layer's public interface is the `Dispatcher` trait (`crates/brain-embed/src/dispatcher/surface.rs:52-145`). Every method is **asynchronous** — a pass is a request parked on a socket — and returns a boxed `Send` future, so a provider lives behind the one `Arc<dyn Dispatcher>` a shard holds and its future may be polled on whichever thread the caller chooses:

```rust
pub trait Dispatcher: Send + Sync {
    /// Embed a passage (a vector that goes into the index).
    fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a>;

    /// Embed a caller-supplied batch.
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a>;

    /// What this provider's model requires in front of a retrieval query,
    /// or the empty string when it requires nothing.
    fn query_prefix(&self) -> &str;

    /// Embed a query: this provider's own prefix, then `embed`.
    /// Default-implemented; see 02 §12a.
    fn embed_query<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> { /* … */ }

    /// How many of one shard's batches this provider may have open at once.
    fn max_concurrent_passes(&self) -> usize { /* … */ }

    /// Whether a pass occupies the thread that polls it for its duration.
    fn occupies_calling_thread(&self) -> bool { true }

    /// The active model's 16-byte fingerprint.
    fn fingerprint(&self) -> [u8; 16];
}
```

The trait abstracts model identity from callers: nothing outside this layer knows which model is in use, except through the fingerprint. It carries no `dim()` accessor — the dimensionality is the crate constant `VECTOR_DIM`, and the return type pins it.

Two implementations ship: `ApiDispatcher<OpenAiEmbeddings>` (`crates/brain-llm/src/embedding/dispatcher.rs:235`), which shapes the request and holds the endpoint's answer to the numeric contract, and `CachingDispatcher`, the LRU decorator wrapped around it ([`03_caching.md`](03_caching.md)). A shard holds `CachingDispatcher<ApiDispatcher<OpenAiEmbeddings>>` behind `Arc<dyn Dispatcher>`, built once per process by `build_api_dispatcher` (`crates/brain-server/src/lib.rs:533`).

`occupies_calling_thread` is what separates the two kinds of pass a caller must handle. A pass that runs a model on the calling CPU holds that thread for its whole duration and is handed to a blocking lane; a pass that is a request parked on a socket is awaited on the caller's own reactor and takes no lane. `ApiDispatcher` answers `false`. The default is `true`, because a provider that waits but is treated as blocking is merely slower than it could be, while one that occupies the thread and is treated as waiting stalls the shard's whole reactor for every pass ([`04_batching_gpu.md`](04_batching_gpu.md) §3.5).

## 4. Why Brain owns embedding

[01.04 §L2](../01_architecture/04_layers.md#l2-embedding-layer) summarizes this; here's the long version.

Server-owned embedding means the deployment decides which model every vector comes from, and the server sees the text. It gives Brain capabilities that are difficult or impossible if the client supplied vectors:

### 4.1 Deduplication on the server's own view of the text

`ENCODE` with `deduplicate = true` collapses a repeat onto the existing memory. The test is **exact**: BLAKE3 of the text, scoped to `(space, session)`, looked up in the `fingerprints` table before the embed runs at all (`crates/brain-ops/src/handlers/encode.rs:199-223`). There is no near-duplicate vector comparison on the write path — a cosine threshold against stored vectors would be a different feature, and it is not built. What server-owned embedding buys here is that the server sees the text, so it can hash it; with client-supplied vectors it has nothing to hash. It is also the one check that runs **before** the round trip, so a true duplicate costs no tokens.

### 4.2 Re-embedding on model upgrade is possible in principle

Because the server holds the text and knows the endpoint, re-embedding a corpus is a thing it *could* do, where a BYO-vector design would have to ask every client to re-encode. Brain does not do it: no migration operation exists ([`06_migration.md`](06_migration.md)).

### 4.3 Cue caching

Brain caches embedded cues. Repeated `RECALL` / `PLAN` / `REASON` cues skip the endpoint entirely — and skip its bill. Client-supplied vectors don't get this benefit. The cache covers the single-text path only; `ENCODE` goes through the shard's batch window, which bypasses it ([`03_caching.md`](03_caching.md) §11).

### 4.4 Per-deployment model lock-in

The operator chooses the endpoint, and the arena binds the vector space its rows live in on first boot. Agents using Brain get the operator's choice; they don't have to coordinate model versions or worry about cross-model incompatibility within a deployment. The binding is enforced rather than documented: a vector whose fingerprint is not the arena's is refused ([`05_fingerprinting.md`](05_fingerprinting.md) §6).

### 4.5 Embedding correctness

Brain verifies that vectors are well-formed — correct width, finite, and of a magnitude an embedding can have — and normalizes every row that passes (`crates/brain-llm/src/embedding/dispatcher.rs:186-212`). With client-supplied vectors, ill-formed inputs would be Brain's problem to detect or tolerate. With an endpoint's rows it is still Brain's problem, and this is where it is solved: an endpoint's promise about its own output is not taken on trust.

### 4.6 The cost

Brain's writes depend on a service it does not run. This is non-trivial:

- **Every write is a billed call** and every write waits for a round trip before its ack. The cue cache absorbs repeated reads; nothing absorbs writes.
- **A provider fault is a write failure.** There is no local fallback, and a fallback to another model would write vectors the arena refuses ([`07_failure_modes.md`](07_failure_modes.md) §1).
- **The model's quality directly affects retrieval quality**, and it is the endpoint's quality, not a property of this repository.
- **Text leaves the deployment.** Every memory's text and every cue is sent to the configured host. An air-gapped deployment points `base_url` at a local vLLM or Ollama; there is no other arrangement.

Brain accepts this cost. The capabilities §4.1–4.5 outweigh the operational complexity, and the endpoint is configuration, so a deployment that must not egress chooses a host that does not.

## 5. The escape hatch

For deployments that genuinely need to bring their own vectors — domain-specific or multi-modal models that no endpoint serves them — Brain provides `ENCODE_VECTOR_DIRECT`. The protocol carries a vector along with a model fingerprint; Brain validates it and stores it as-is.

This is detailed in [04. Wire Protocol](../04_wire_protocol/00_purpose.md) §07.4. It exists to support domain-specific or multi-modal vectors no configured endpoint can produce; it is not the default path, and the vector must still be 1024 lanes on the unit sphere under the fingerprint the shard's embedder reports.

## 6. Position in the architecture

The embedding layer sits between the connection layer (L1) and the planner (L3):

- Receives text from L1 as part of `ENCODE`, `RECALL`, `PLAN`, `REASON` requests.
- Returns the vector plus the model fingerprint.
- The planner / executors below use the vector for ANN search, attractor dynamics, etc.

The layer has its own configuration, its own error space, and its own observability. It's a clean module, replaceable in principle (e.g., for a different endpoint or provider wire shape) without changing the layers above or below it.

---

*Continue to [`01_model_choice.md`](01_model_choice.md) for the model selection rationale.*
