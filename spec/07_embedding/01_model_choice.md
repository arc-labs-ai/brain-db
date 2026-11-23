# 07.01 Model Choice

Brain ships with **`bge-small-en-v1.5`** as its default embedding model. This file documents the choice and the alternatives rejected.

## 1. The chosen model

[`bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) from BAAI's [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) project.

Properties:

| Property | Value |
|---|---|
| Output dimensionality | 384 |
| Output dtype | `f32` |
| Output normalization | L2 (Brain applies it; the model emits roughly-normalized vectors that Brain re-normalizes for safety) |
| Maximum input length | 512 tokens |
| Tokenizer | BERT WordPiece, English vocab |
| License | MIT |
| Parameters | ~33 million |
| Model size on disk | ~130 MiB. FP32 `model.safetensors` is the only format the loader accepts; it does not quantize |
| Inference device | CPU only. `Device::Cuda(_)` is refused at load ([`02_inference_pipeline.md`](02_inference_pipeline.md) §14.2) |
| Inference latency | hardware-dependent and measured per deployment, not a contract ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19) |

## 2. The selection criteria

Choosing an embedding model is choosing a long-term commitment. The model's vectors live in storage for as long as the data does; switching is expensive ([§ 8](#8-the-cost-of-switching)). The criteria:

### 2.1 Quality

The model has to produce embeddings useful for retrieval. The measurement basis:

- **MTEB (Massive Text Embedding Benchmark)** retrieval scores. `bge-small-en-v1.5` ranks well above its size class and competitive with models 5× larger.
- **Spot-checks on agent-style queries** ("recall what I said about budgets", "find similar issues") — qualitative agreement with human judgment.

### 2.2 Latency

Embeddings are on the hot path, and the forward pass is the whole of the embedding layer's cost. A smaller model is the only lever that moves it on CPU: there is no GPU path and no quantization. The 33M-parameter model is the smallest in the family whose retrieval quality was acceptable.

The latency a deployment gets is its own measurement. [`02_inference_pipeline.md`](02_inference_pipeline.md) §19 carries the reference figures and the reason they vary by an order of magnitude with text length.

### 2.3 Resource footprint

130 MiB of FP32 weights are read into memory at startup and stay resident for the process lifetime; they are shared across every shard through one `Arc<ModelHandle>`. A larger model multiplies that resident set and the per-call activation working set with it. Neither fits in any CPU's last-level cache, so the saving is in memory bandwidth and in the arithmetic, not in cache residency.

### 2.4 License

MIT. Brain can ship it. Many models have non-commercial licenses or research-only restrictions; those are non-starters.

### 2.5 English coverage

The first deployment target is English. `bge-small-en-v1.5` is English-only — no waste capacity on languages Brain does not use.

### 2.6 Maintenance

The BAAI team maintains the model and ships periodic improvements within the version family. Brain benefits from their work without operating it directly.

## 3. The alternatives considered

### 3.1 Larger BGE variants

`bge-base-en-v1.5` (768 dim, ~110M params) and `bge-large-en-v1.5` (1024 dim, ~335M params) are the larger siblings. They produce slightly better retrieval quality.

**Rejected because:**

- Larger vectors mean more storage. 768 dim × 4 bytes = 3 KiB per slot, doubling arena size. 1024 dim × 4 bytes = 4 KiB per slot.
- Higher inference latency.
- Marginal quality improvement; retrieval quality is bottlenecked at the data side (what the agent encoded), not the model side.

**Neither can be configured in.** 384 is not a default, it is a constant: `VECTOR_DIM` (`crates/brain-embed/src/model/forward.rs:24`) is the output dimension the forward pass asserts, the arena's `VECTOR_DIM_V1` the header must carry, and the slot geometry's `1536` vector bytes. A model directory whose hidden size is 768 loads and then fails every embed with `EmbedError::OutputDimMismatch { expected: 384, got: 768 }`. Changing the family means changing the dimension everywhere, which is the "different-dim migration" of [`06_migration.md`](06_migration.md) §5 — and nothing implements it.

### 3.2 OpenAI's text-embedding-3-small

OpenAI's hosted embedding model. 1536 dim, high quality.

**Rejected because:**

- Hosted only. Brain's design is local-first; calling out to a third party for every embed is a non-starter on latency, on cost, and on operator-control.
- Not portable. Air-gapped deployments can't use it.
- Vendor lock-in.

If an operator wants to use it, the `ENCODE_VECTOR_DIRECT` escape hatch lets the application embed externally and submit vectors. That's a valid pattern; just not the default.

### 3.3 Sentence Transformers / MiniLM

`all-MiniLM-L6-v2` is a popular small embedding model. Comparable size to `bge-small`, slightly weaker on retrieval benchmarks.

**Rejected because:**

- BGE outperforms it on MTEB by a meaningful margin.
- Apache 2.0 license is fine, but BGE's MIT is equivalent.
- BGE is more actively maintained.

### 3.4 Domain-specific models

For specialized deployments (legal, medical, code), domain-tuned models exist. Brain is not in any of those domains by default.

**Rejected because:**

- Brain is general-purpose.
- Operators with domain needs can configure a different model.
- Multi-modal models (CLIP family) handle image/text but don't fit the agent-text use case as well.

### 3.5 Custom / fine-tuned models

Brain does not ship a model trained or fine-tuned in-project.

**Rejected because:**

- Building a custom model would be a multi-month project.
- The off-the-shelf BGE is already very good.
- Operators who want a custom model can plug it in via the embedding-layer configuration.

## 4. Why 384 dimensions

The dimensionality is the model's, and the engine pins it: `VECTOR_DIM = 384` is asserted on every forward pass, written into the arena header as `VECTOR_DIM_V1`, and fixes the 1536 vector bytes of a 1600-byte slot. 384 dim × 4 bytes = 1.5 KiB per vector.

For Brain's purposes:

- **Storage:** 1.5 KiB per memory's vector. 1M memories = 1.5 GiB arena.
- **HNSW computational cost:** dot product over 384 dims = 384 fused multiply-add ops. With AVX2 (8 floats per instruction), ~48 instructions. SIMD-friendly.
- **HNSW index size:** at typical M=16, ~16 edges/node × 8 bytes/edge ≈ 130 bytes overhead per node, plus per-vector metadata. Total overhead ~150 bytes/memory.

384 hits a sweet spot: rich enough to capture semantic distinctions, small enough to keep the working set hot in cache.

What the larger variants in the same family would cost, had the dimension not been pinned:

- 768 dim (BGE-base): 2× storage, 2× compute, marginally better retrieval.
- 1024 dim (BGE-large): 2.7× storage, 2.7× compute, slightly better retrieval.

Brain uses the smallest variant, and the engine admits only its width (§3.1).

## 5. The model fingerprint

Every memory carries the fingerprint of the model that produced its vector. The fingerprint is detailed in [`05_fingerprinting.md`](05_fingerprinting.md). Summary: it's a 16-byte BLAKE3-derived identifier that uniquely identifies a (model, version, configuration) tuple.

The fingerprint is **enforced**. A shard's arena holds one of them; a vector-bearing write carrying any other is refused before the WAL append, and a cue embedded by any other model is refused before any index is read. A model swap on a populated shard therefore produces named refusals rather than cross-model similarity noise. [`05_fingerprinting.md`](05_fingerprinting.md) §6 is the full account.

## 6. The output is normalized

The model produces vectors that are roughly unit-norm. Brain re-normalizes them to exactly unit L2 norm before storage and indexing. After normalization:

- Cosine similarity = dot product.
- All vectors live on the unit sphere in 384-dim space.
- Distance computations are simpler and faster.

[§ 02_inference_pipeline.md](02_inference_pipeline.md) details this.

## 7. The model is configuration-replaceable

While `bge-small-en-v1.5` is the default, the embedding layer's interface lets operators point the loader at a different model directory — within hard limits. A replacement must be:

- **BERT-shaped**, parsed by `candle_transformers`' `Config` from its own `config.json`.
- **384-dimensional** in its last hidden state. Any other width fails every embed with `OutputDimMismatch` (§3.1).
- **safetensors-only.** `pytorch_model.bin` is refused outright.
- **`[CLS]`-poolable.** Brain takes `last_hidden_state[:, 0]` and applies no pooler MLP; a model trained for mean-pooling will load and produce worse vectors silently.

Within those limits a multilingual 384-dim BERT is a real option; a larger BGE variant is not.

The configuration knob is `[embedder] model`, and it takes a **model name**, not a path:

```toml
[embedder]
model = "bge-small-en-v1.5"
cache_size = 10000
```

Both keys are **required**. `EmbedderConfig` carries no field defaults and the section is `deny_unknown_fields`, so an omitted key is a parse failure at boot and an invented key is too. `cache_size` is the LRU capacity ([`03_caching.md`](03_caching.md) §5), and it must be ≥ 1 — a zero is refused at boot with `embedder.cache_size must be >= 1`, so the cache cannot be turned off from configuration. Nothing about batching is configurable: the request-path batch window's width and its timer-free behaviour are compiled in ([`04_batching_gpu.md`](04_batching_gpu.md) §3).

The on-disk directory — the one holding `config.json`, `tokenizer.json` and `model.safetensors` — is resolved through a four-step cascade, first match wins:

1. `BRAIN_EMBED_MODEL_DIR`, if set. Must be absolute; a relative value is a configuration error rather than a path resolved against an unpredictable cwd.
2. `[embedder] model` itself, if it starts with `/` — an absolute path literal.
3. `$XDG_DATA_HOME/brain/models/<model>`.
4. `~/.local/share/brain/models/<model>`.

The env override exists so a developer can point at a local checkout without editing TOML; the XDG default is what makes a first run work with no configuration at all. The published container image sets the env var to the bundled copy at `/opt/brain/models/bge-small-en-v1.5` — the model ships **in the image**, so there is no download, no volume and no egress at startup. The GLiNER classifier model ships the same way.

Resolution is path-only: whether the directory exists is the loader's business, which is why a missing model is a clear load failure rather than a config parse error.

The model is loaded at startup. Different weights, a different `config.json` or a different `tokenizer.json` all produce a different fingerprint.

## 8. The cost of switching

Once a deployment has written memories, switching the model has no supported path. There is no re-embedding operation on either plane ([`06_migration.md`](06_migration.md)), and nothing marks a stored vector as stale.

What a swap actually produces:

- **Old vectors stay.** Every memory keeps the vector the old model wrote and the fingerprint that names it.
- **New cues are embedded by the new model.** Nothing filters the old vectors out, so similarity is computed across two different geometries and the scores are noise.
- **Recall quality degrades silently.** No error, no metric, no log line distinguishes this from an ordinary poor result.

So the model choice is a one-way commitment for the life of a corpus. The way to change it is to re-ingest into a fresh data set. The default is conservative for that reason: `bge-small-en-v1.5` works well across many deployments, and the cost of being wrong is a re-ingest.

## 9. The non-default path: external models via ENCODE_VECTOR_DIRECT

For deployments that want a model Brain doesn't host (e.g., a multi-modal model, a fine-tuned domain model), the protocol exposes `ENCODE_VECTOR_DIRECT` ([04. Wire Protocol](../04_wire_protocol/00_purpose.md) §7.4). The client computes the vector externally and submits it with a fingerprint identifying the model.

This bypasses the embedding layer entirely. Brain validates the vector and stores it as-is; it runs no inference for such a write.

The validation is three checks, in order (`crates/brain-ops/src/handlers/encode_vector_direct.rs:64-93`): the length must equal `VECTOR_DIM`, every element must be finite, and the L2 norm must sit inside the unit-norm tolerance. A vector failing any of them is refused rather than normalized — a non-normalized vector would silently mis-rank against the stored set, and fixing a caller's vector hides the caller's bug.

Use cases:

- Multi-modal: image + text embeddings, run client-side and projected to 384 dimensions.
- Domain-specific: a fine-tuned model the operator cannot host.
- Multilingual: a model Brain doesn't ship.

Each of those must still produce a **384-dimensional unit vector**, because that is what the store holds.

Consequences the caller owns:

- **Embedding consistency.** The supplied fingerprint is recorded, not checked against a registry and not used to exclude anything, so vectors from two different models under one fingerprint are indistinguishable to Brain.
- **No cue caching.** The server never sees the source text, so there is nothing to key a cache on.
- **No server-side re-embedding**, for the same reason — though the server cannot do that for its own vectors either (§8).

For most agent applications, the default path (server-owned embedding with `bge-small-en-v1.5`) is the right choice.

---

*Continue to [`02_inference_pipeline.md`](02_inference_pipeline.md) for the tokenizer.*
