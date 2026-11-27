# 07.01 Model Choice

Brain embeds through **one configured OpenAI-compatible endpoint**. The model is the endpoint's; what this engine fixes is the width, the normalization and the space a deployment is bound to. This file documents the choice of that arrangement, the model the shipped configurations name, and the alternatives rejected.

## 1. The chosen arrangement

`[embedder]` names a `base_url`, a `model` id as that host spells it, and the width to answer in. The shipped configurations name [`text-embedding-3-small`](https://platform.openai.com/docs/guides/embeddings) at `https://api.openai.com/v1`, asked for 1024 lanes.

Properties the engine holds every deployment to, whatever the endpoint:

| Property | Value |
|---|---|
| Output dimensionality | 1024 — `brain_core::VECTOR_DIM` ([§ 4](#4-why-1024-lanes)) |
| Output dtype | `f32` |
| Output normalization | L2, applied here. A row's magnitude is checked and the row is re-normalized before it leaves the dispatcher; the endpoint's promise about its own output is not taken on trust |
| Row encoding | base64 of raw little-endian `f32`, or a decimal JSON array. Both are read; a row in neither shape is a decode failure |
| Inputs per request | the provider's own array limit. `OpenAiEmbeddings` reports 2048 and a wider batch is split rather than refused |
| Request timeout | 30 s, compiled in. An embed is on the write path ahead of the ack, so this is what a client waits before being told the write failed |
| Round-trip latency | a property of the endpoint and the path to it, measured per deployment, not a contract ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19) |

Properties that are the endpoint's and not this engine's: the tokenizer, the maximum input length, the architecture, the precision the kernel runs at, and the retrieval quality. None of them is configurable here and none is asserted here.

## 2. The selection criteria

Choosing an embedding model is choosing a long-term commitment. The model's vectors live in storage for as long as the data does; switching is expensive ([§ 8](#8-the-cost-of-switching)). The criteria:

### 2.1 Quality

The model has to produce embeddings useful for retrieval. The measurement basis:

- **MTEB (Massive Text Embedding Benchmark)** retrieval scores. `text-embedding-3-small` ranks competitively against models an order of magnitude larger, and holds most of its quality when its native 1536 lanes are truncated ([§ 4](#4-why-1024-lanes)).
- **Spot-checks on agent-style queries** ("recall what I said about budgets", "find similar issues") — qualitative agreement with human judgment.

An operator who wants another model points `base_url` and `model` at a host that serves it, within the limits of [§ 7](#7-what-a-replacement-must-satisfy).

### 2.2 Latency

Embeddings are on the hot path, and the round trip is the whole of the embedding layer's cost. The levers are the cue cache, which removes the round trip for a repeated cue, and the batch window, which puts the writes a shard already has waiting into one request ([`04_batching_gpu.md`](04_batching_gpu.md) §3). Neither lever helps a first write of unique text: it pays a round trip.

The latency a deployment gets is its own measurement. [`02_inference_pipeline.md`](02_inference_pipeline.md) §19 carries the reference figure and the reason it varies with the host and the path.

### 2.3 Resource footprint

No weights are resident. The engine holds a connection pool, the cue cache and one 16-byte fingerprint; the model's memory is the endpoint's problem. What a deployment sizes instead is the cue cache, which is derived from the machine rather than configured (`crates/brain-server/src/machine.rs`), and the endpoint's rate limit against its own write rate.

### 2.4 Cost per write

The footprint moved from memory to the bill. Every `ENCODE` is a billed call: the cue cache covers the single-text read path only, and `ENCODE` embeds through the batch window, which is an uncached pass-through ([`03_caching.md`](03_caching.md) §11). The one thing that removes a write's call is the content-hash dedup check, which runs before the embed ([`00_purpose.md`](00_purpose.md) §4.1).

### 2.5 Licensing and terms

Nothing is redistributed, so no model licence binds this repository. What binds a deployment is the endpoint's terms, including whether the host may train on what is sent to it — a question about the operator's chosen host, which this spec cannot answer for them.

### 2.6 Where the text goes

Every memory's text and every cue is sent to the configured host. A deployment that must not egress names a `base_url` that does not leave its network: `base_url` accepts `http` against `localhost`, `127.0.0.1`, `[::1]` or a `.localhost` name precisely so a local vLLM or Ollama is reachable without a certificate. Every other host must be `https`, and a credential is never sent in cleartext.

## 3. The alternatives considered

### 3.1 A narrower or wider width from the same model

`text-embedding-3-small` answers natively at 1536 lanes, `-large` at 3072, and both truncate to a width asked for. 256, 512 and the native widths are all available.

**Rejected because:**

- A narrower width loses retrieval quality for storage the arena is already sized for.
- A wider width multiplies the arena, the HNSW graph and the `memory_vectors` rows without a matching gain.

**Neither can be configured in.** 1024 is not a default, it is a constant: `VECTOR_DIM` (`crates/brain-core/src/lib.rs:24`) is the width the dispatcher asserts on every row, the arena header's recorded `vector_dim`, and the 4096 plaintext bytes of a sealed redb vector (`crates/brain-storage/src/arena/slot.rs:50-56`). `[embedder] dimensions` must equal it and is refused at load otherwise, naming both. An endpoint that ignores the width it was asked for is caught by the startup probe; one that answers another width on a later call fails that embed with `EmbedError::OutputDimMismatch`. Changing the width means changing the dimension everywhere, which is the "different-dim migration" of [`06_migration.md`](06_migration.md) §5 — and nothing implements it.

### 3.2 A model run on the shard's own CPU

A small BERT-family retrieval encoder — `bge-small-en-v1.5` is the canonical choice — loaded from disk and run through `candle` on the thread that polls the embed.

What it buys is real and is what §2.4 and §2.6 pay for: no egress, no provider account, no per-write bill, and a latency floor set by a CPU rather than by a network.

**Rejected because:**

- **The forward pass is the request.** A CPU pass is uninterruptible work that holds a blocking lane for its whole duration, so a shard's embed concurrency is the width of its blocking pool — one thread, pinned to the shard's own core. Throughput then scales only by adding shards, and every shard pays the resident weights. A hosted pass parks on a socket and occupies no lane, so a shard's bound is how many round trips the provider will tolerate, not how many cores it was given.
- **The model is the ceiling.** A model small enough to run on one core per shard is a model near the bottom of the quality range, and the deployment cannot trade money for retrieval quality without a rebuild. With an endpoint, the model is a configuration line.
- **The weights are an operational dependency with no fallback.** The server cannot start without them, so they must ship inside the image or arrive on a mounted volume. A `base_url` is a line of configuration; 130 MiB of weights is a release artifact, a licence to redistribute, and a volume that was mounted at the wrong path.
- **Air-gapping does not require it.** The argument for a local model is usually that text must not leave the deployment, and `base_url` already answers that: a local vLLM or Ollama is reached over the loopback with no certificate (§2.6), serving whatever model the operator chose, at whatever scale they provisioned for it.

A deployment that wants the local arrangement anyway builds it the same way it would build any other provider: an `EmbeddingProvider` whose pass runs on the calling thread, reporting `occupies_calling_thread() == true` so the helpers in `brain-ops::embedding` hand it a blocking lane. The `Dispatcher` trait is shaped for exactly that ([`00_purpose.md`](00_purpose.md) §3), and nothing above this layer would change.

### 3.3 A client-side model via ENCODE_VECTOR_DIRECT

Let the application embed and submit the vector.

**Rejected as the default because:** the server never sees a vector's text, which costs the content-hash dedup check, the cue cache, and any prospect of re-embedding. It remains available as the escape hatch for vectors no endpoint can produce ([§ 9](#9-the-non-default-path-external-models-via-encode_vector_direct)).

### 3.4 Domain-specific models

For specialized deployments (legal, medical, code), domain-tuned models exist. Brain is not in any of those domains by default.

**Rejected as the default because:**

- Brain is general-purpose.
- Operators with domain needs name an endpoint that serves the domain model — the same `[embedder]` table, a different `base_url` and `model`.
- Multi-modal models (CLIP family) handle image/text but don't fit the agent-text use case as well, and reach a deployment through `ENCODE_VECTOR_DIRECT` rather than through `[embedder]`.

### 3.5 Custom / fine-tuned models

Brain does not train or fine-tune a model in-project.

**Rejected because:**

- Building a custom model would be a multi-month project.
- An off-the-shelf retrieval model is already very good, and the quality decision is now a configuration line rather than a build.
- An operator with a fine-tune serves it from a host that answers the OpenAI embeddings shape and names it in `[embedder]`.

## 4. Why 1024 lanes

The width is the engine's, not the model's: `VECTOR_DIM = 1024` is asserted on every row the dispatcher accepts, recorded in the arena header, and determines the 4096 plaintext bytes of a sealed redb vector. Arena slots are 64-byte metadata records independent of this width. 1024 lanes × 4 bytes = 4 KiB per vector.

For Brain's purposes:

- **Storage:** 4 KiB per memory's vector. 1M memories = 4 GiB arena.
- **HNSW computational cost:** dot product over 1024 lanes = 1024 fused multiply-add ops. With AVX2 (8 floats per instruction), ~128 instructions. SIMD-friendly.
- **HNSW index size:** at typical M=16, ~16 edges/node × 8 bytes/edge ≈ 130 bytes overhead per node, plus per-vector metadata. Total overhead ~150 bytes/memory.

1024 hits a sweet spot against a model family that truncates gracefully: it keeps nearly all of `text-embedding-3-small`'s retrieval quality while asking the endpoint for two thirds of its native 1536 lanes, which is two thirds of the arena, of the graph's distance work, and of the response bytes.

What the other widths of the same family would cost:

- 512 lanes: half the storage and compute, a measurable retrieval loss.
- 1536 lanes (`-small` native): 1.5× storage, 1.5× compute, marginally better retrieval.
- 3072 lanes (`-large` native): 3× storage, 3× compute, better retrieval, a higher bill per call.

The engine admits only one width (§3.1).

## 5. The model fingerprint

Every memory carries the fingerprint of the model that produced its vector. The fingerprint is detailed in [`05_fingerprinting.md`](05_fingerprinting.md). Summary: for a hosted model it is a 16-byte BLAKE3-derived identifier over the **measured vector space**, the width and the normalize flag — not over the model's name or its host, because a proxy may serve the same model under another name and the same name may be served by another model.

The fingerprint is **enforced**. A shard's arena holds one of them; a vector-bearing write carrying any other is refused before the WAL append, and a cue embedded by any other model is refused before any index is read. Pointing a populated deployment at another model therefore produces named refusals rather than cross-model similarity noise — and the refusal happens earlier still, at the startup probe, which compares the endpoint's answer against the recorded rows and refuses the boot. [`05_fingerprinting.md`](05_fingerprinting.md) §6 is the full account.

## 6. The output is normalized

Endpoints generally return vectors that are already near unit norm, and some promise it. Brain re-normalizes every row to exactly unit L2 norm before storage and indexing regardless. After normalization:

- Cosine similarity = dot product.
- All vectors live on the unit sphere in 1024-dim space.
- Distance computations are simpler and faster.

[`02_inference_pipeline.md`](02_inference_pipeline.md) details this, including the magnitude band that catches a row which decoded into the wrong numbers rather than a row the endpoint got wrong.

## 7. What a replacement must satisfy

The embedding layer's interface lets operators point at any host they like — within hard limits. A replacement endpoint must:

- **Answer the OpenAI embeddings shape** at `POST <base_url>/embeddings`: a JSON body carrying `model`, `input`, `dimensions` and `encoding_format`, answered with a `data` array of rows carrying `index`. The protocol, not the vendor: OpenAI, a forwarding or rate-limiting proxy, a gateway, vLLM and Ollama all answer it.
- **Answer in 1024 lanes.** Any other width fails every embed with `OutputDimMismatch` (§3.1), and the startup probe refuses the boot rather than letting the first write find out.
- **Answer in rows of plausible magnitude.** A row whose pre-normalization norm is outside `[1e-3, 1e3]` is refused as a decode failure, because a four-byte float read in the wrong byte order lands in the denormal range or around 1e38 and would otherwise normalize to a plausible-looking unit vector.
- **Be reachable over `https`**, or over `http` on the loopback. A redirect is never followed with the credential attached.
- **Answer in the vector space this deployment already bound**, if it holds data. A space is measured, never declared ([`05_fingerprinting.md`](05_fingerprinting.md) §3).

Within those limits a multilingual model, a domain fine-tune or a self-hosted open-weights model is a real option; a model that answers only at 1536 lanes is not.

The configuration is `[embedder]`, and it has exactly these keys:

```toml
[embedder]
kind       = "openai"
base_url   = "https://api.openai.com/v1"
model      = "text-embedding-3-small"
dimensions = 1024
key_env    = "BRAIN_EMBED_OPENAI_KEY"
# key_file = "/run/secrets/embed-key"   # or the key's file, not both
```

`kind`, `base_url` and `model` are **required**, and exactly one of `key_env` and `key_file` must be set. `dimensions` defaults to `VECTOR_DIM`, and any other value is refused at boot naming both widths. The section is `deny_unknown_fields`, so an invented key is a parse failure at boot rather than a value nothing reads. `kind` has one accepted value: a deployment naming another is refused with the endpoint it must declare instead and with what a data set already bound to a space has to do. Nothing about batching is configurable: the request-path window's width and its timer-free behaviour are compiled in ([`04_batching_gpu.md`](04_batching_gpu.md) §3), and the cue cache's budget is derived from the machine rather than configured ([`03_caching.md`](03_caching.md) §5).

**The table holds no credential.** `key_env` is the name of an environment variable; `key_file` is a path whose entire contents are the key, trailing whitespace trimmed — the shape a container secret arrives in. Neither is key material, so a leaked config file leaks neither, and `GET /v1/config`, which serializes this table, has nothing to redact.

**A key is bound to the `base_url` it was first used with.** The pairing is recorded in the data directory as the host and a salted digest, never the key. Editing a `base_url` in place under an unchanged key is refused at startup, naming both hosts, rather than sending the old credential somewhere new.

**The vector space is not a key.** There is no `vector_space` field, and an operator cannot assert one; §5 and [`05_fingerprinting.md`](05_fingerprinting.md) §3 are the mechanism that replaces it.

## 8. The cost of switching

Once a deployment has written memories, switching the model has no supported path. There is no re-embedding operation on either plane ([`06_migration.md`](06_migration.md)), and nothing marks a stored vector as stale.

What a swap actually produces, and where:

- **At boot.** The startup probe measures the endpoint's rows and compares them against the ones this deployment recorded. A model answering in another space refuses the boot, naming both spaces and the cosine that separated them. This is the common case and it is caught before a vector moves.
- **Past the boot.** Were a second model's vectors to reach the store, every memory would keep the vector the old model wrote and the fingerprint that names it, every vector-bearing write would be refused ahead of the WAL append, and every semantic query would fail its lane. Reads, lexical recall and the graph lanes keep working.

So the model choice is a one-way commitment for the life of a corpus. The way to change it is to re-ingest into a fresh data set. What is *not* a switch is moving the same model to another host: the new endpoint is probed, and when its rows compare as the same space the fingerprint does not move — the same model behind a proxy, on another kernel, or at bfloat16 precision is one space ([`05_fingerprinting.md`](05_fingerprinting.md) §4).

## 9. The non-default path: external models via ENCODE_VECTOR_DIRECT

For deployments that want a model no endpoint serves them (e.g., a multi-modal model, a fine-tuned domain model behind no HTTP surface), the protocol exposes `ENCODE_VECTOR_DIRECT` ([04. Wire Protocol](../04_wire_protocol/00_purpose.md) §7.4). The client computes the vector externally and submits it with a fingerprint identifying the model.

This bypasses the embedding layer entirely. Brain validates the vector and stores it as-is; it makes no request for such a write.

The validation is three checks, in order (`crates/brain-ops/src/handlers/encode_vector_direct.rs:65-94`): the length must equal `VECTOR_DIM`, every element must be finite, and the L2 norm must sit inside the unit-norm tolerance. A vector failing any of them is refused rather than normalized — a non-normalized vector would silently mis-rank against the stored set, and fixing a caller's vector hides the caller's bug. The submitted `model_fingerprint` must also be the shard's embedder's, so a vector from elsewhere still lands in the one space the arena holds.

Use cases:

- Multi-modal: image + text embeddings, run client-side and projected to 1024 lanes.
- Domain-specific: a fine-tuned model the operator cannot serve over HTTP.
- Multilingual: a model no reachable endpoint offers.

Each of those must still produce a **1024-lane unit vector**, because that is what the store holds.

Consequences the caller owns:

- **Embedding consistency.** The fingerprint is checked against the shard's own and recorded, but nothing verifies that the supplied vector actually came from the model that fingerprint names, so vectors from two different models under one fingerprint are indistinguishable to Brain.
- **No cue caching.** The server never sees the source text, so there is nothing to key a cache on.
- **No server-side re-embedding**, for the same reason — though the server cannot do that for its own vectors either (§8).

For most agent applications, the default path — server-owned embedding through the configured endpoint — is the right choice.

---

*Continue to [`02_inference_pipeline.md`](02_inference_pipeline.md) for the request and the response contract.*
