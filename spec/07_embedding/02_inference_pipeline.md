# 07.02 Inference Pipeline

Tokenization, model inference, and L2 normalization — the three stages that turn raw text into a stored, query-ready 384-dim unit vector.

## Tokenization

Before text can be embedded, it must be tokenized.

### 1. The tokenizer

`bge-small-en-v1.5` uses the BERT WordPiece tokenizer with the English vocabulary.

- **Vocabulary size:** 30,522 tokens (the standard BERT-base-uncased vocab).
- **Special tokens:** `[CLS]`, `[SEP]`, `[UNK]`, `[PAD]`, `[MASK]`.
- **Casing:** uncased (the model was trained on lowercased text).
- **Implementation:** [HuggingFace `tokenizers`](https://github.com/huggingface/tokenizers), Rust crate.

### 2. The pipeline

Text → tokens:

1. **Normalize** — Unicode NFC normalization, strip accents, lowercase.
2. **Pre-tokenize** — split on whitespace and punctuation.
3. **WordPiece encode** — break each pre-token into vocabulary subwords. `"unaffordable"` → `["un", "##afford", "##able"]`.
4. **Add special tokens** — prepend `[CLS]`, append `[SEP]`.
5. **Truncate** — if longer than `max_length`, keep the first `max_length` ids and overwrite the last with `[SEP]`.
6. **Pad** — pad to the longest row in the batch (capped at `max_length`) using `[PAD]`, and build the attention mask alongside.
7. **Output** — token_ids, attention_mask, token_type_ids (always zeros for single-segment inputs).

Steps 1–4 produce a logical sequence; steps 5–6 prepare it for the model.

### 3. The maximum length

The model's training maximum is **512 tokens**. Inputs longer than this are truncated.

For a typical English text:

- 1 token ≈ 0.75 words (rough average).
- 512 tokens ≈ 380 words ≈ 2,000–3,000 characters.

Longer inputs are truncated to 512 tokens. The truncation is right-side (later tokens dropped), which preserves the beginning of the text. For agent memories, this is usually correct — the most-relevant content tends to be near the start (a topic statement, a name, a key fact).

The truncation behavior:

- The cap is a hard limit; longer inputs lose tail content.
- The original text is stored in full; only the embedded vector is computed from the truncated portion.
- The last kept token is overwritten with `[SEP]`, so the model still sees its sentinel. Truncation keeps the first 512 ids and replaces the last one, rather than keeping 511 and appending.
- Truncation is **logged, not reported**. A `WARN` at target `brain_embed::truncation` names the row index and the pre-truncation length. `Tokenized` carries a `truncated_flags` vector, but no wire field surfaces it — a client cannot tell from the response that its text was truncated.

### 4. Long-text strategies

For texts longer than 512 tokens, the agent has options:

#### 4.1 Truncation (default)

The server truncates and embeds. The vector represents the first ~2,000 characters; the stored text is intact.

#### 4.2 Application-level chunking

The agent splits the long text into chunks before encoding. Each chunk becomes a separate memory. Edges (`PART_OF`) link them to a parent memory representing the whole.

This is recommended for content the agent expects to query later — chunking gives finer-grained recall.

#### 4.3 Application-level summarization

The agent generates a summary (perhaps via the LLM) and encodes the summary as a memory; the full text is stored elsewhere or as an attached resource.

This is recommended for content that's primarily about its gist rather than its details.

Brain doesn't auto-chunk or auto-summarize; that's the application's responsibility. Auto-chunking would impose semantic decisions (where to split) that Brain is not in a position to make correctly.

### 5. Handling unknown characters

WordPiece's `[UNK]` token represents anything the vocabulary can't break down. This typically means:

- Characters outside the model's training distribution (uncommon scripts, emojis).
- Compound rare words.

The model has been trained to handle some `[UNK]` tokens; performance degrades gracefully. For typical agent text (English with occasional unusual content), unknown tokens are rare and not consequential.

If a deployment regularly encodes content with many `[UNK]`s, that's a signal to consider a different model (multilingual BGE, or a model with a richer vocabulary).

### 6. Performance

Tokenization is fast — the HuggingFace `tokenizers` crate is native Rust with no FFI and no interpreter in the path. Against a transformer forward pass it is a rounding error. Worth getting right, not worth optimizing further.

One thing it must not do is mutate shared state: Brain never calls `with_truncation` or `with_padding` on the shared tokenizer at encode time. It calls a no-limit `encode_batch_char_offsets`, then truncates and pads by hand. That is what keeps the tokenizer read-only and therefore safely shared across every shard without a lock (§8).

### 7. Tokenizer configuration

The tokenizer is loaded from a `tokenizer.json` in the model directory, whose path is resolved by the cascade in [`01_model_choice.md`](01_model_choice.md) §7:

```
<model dir>/
├── tokenizer.json       # tokenizer config + vocab
├── config.json          # model config
├── model.safetensors    # the weights — the only accepted format (§23)
```

All three are required; the loader refuses a directory missing any of them.

`tokenizer.json` is loaded at startup and held for the process lifetime. Its bytes also feed the model fingerprint, so a tokenizer change produces a different fingerprint even with identical weights. Tokenizer state is read-only and shared across all embedding calls.

### 8. Threading

The HuggingFace tokenizer is thread-safe for encoding. Multiple Glommio executors on different cores can call it concurrently without coordination. There's no per-tokenizer mutex; the tokenizer's internal state is purely read-only at encode time.

### 9. Pre-tokenization considerations

Some preprocessing decisions matter for retrieval quality:

#### 9.1 Lowercasing

The model is uncased; the tokenizer lowercases automatically. Case is not preserved in the vector.

The original text retains case (Brain stores text verbatim). If the agent later wants to display the memory, it sees the original case. Search, however, is case-insensitive at the model level — `"Brain"` and `"brain"` produce identical vectors.

#### 9.2 Whitespace

Multiple consecutive whitespace characters are collapsed to single spaces by the pre-tokenizer. Leading and trailing whitespace is stripped.

#### 9.3 Punctuation

Standard ASCII punctuation is split as separate tokens. Unicode punctuation may be `[UNK]` depending on the character.

#### 9.4 Numbers

Numbers are tokenized as digit sequences. Long numbers may be split into pieces (`"1234567"` → `["1234", "##567"]`).

### 10. The role of [CLS]

BERT-family models output a representation per input token. Two conventions exist for collapsing them into one sentence vector: take the `[CLS]` token's row, or mean-pool across all non-padding tokens.

For `bge-small-en-v1.5` the correct choice is `[CLS]`, and there is **no pooler MLP** — `last_hidden_state[:, 0]` *is* the embedding. `candle_transformers`' `BertModel` returns the hidden states without applying `BertPooler`, so taking sequence position 0 is the whole of the pooling step. Mean-pooling this model is a quality regression, not an equivalent.

`forward_pooled` therefore narrows the `(batch, seq, hidden)` output to position 0 and squeezes, then validates and normalizes each row (`crates/brain-embed/src/model/forward.rs:62-137`). A pooled row carrying NaN or Inf, or whose pre-normalization norm is below `1e-8`, is refused rather than stored.

The attention mask is passed into the forward pass. Without it the model attends to `[PAD]` positions and contaminates the `[CLS]` row of every short text in a mixed-length batch — which is exactly what the request-path batch window produces.

### 11. Token-level introspection

Tokenization details are not exposed to clients. The wire protocol carries text, not tokens. Clients can't ask "how was this tokenized?" through the API.

Inspecting how a specific text tokenizes would be operationally useful for understanding why a query did or didn't match expected content. `ADMIN_TOKENIZE` (`0x006A`) was allocated for it and is **a number only** — no request body, no dispatch arm — so there is no way to ask the server this today.

### 12. Vocabulary versioning

The tokenizer's vocabulary is part of the model. Different model versions may have different vocabularies. When the operator changes the model, the tokenizer changes too — and the model fingerprint covers this (the fingerprint hashes the tokenizer config along with the model weights).

A mid-flight tokenizer change (without a model change) is not supported. The tokenizer is loaded at startup and immutable.

### 12a. Asymmetric retrieval — query vs passage

`bge-small-en-v1.5` was trained as an **asymmetric retrieval** model: stored passages are embedded raw, but query text is prepended with a fixed retrieval prefix before tokenization. Skipping the prefix is the single biggest recall-quality regression a deployment can take on short queries ("who is X", "where is Y") — the un-prefixed query vector points at a generic factual centroid rather than a "what looks like a useful passage for this query" centroid.

The prefix is:

```
Represent this sentence for searching relevant passages:
```

(with a trailing space — the prefix is concatenated directly, no separator token).

Brain applies this asymmetry through a dispatcher-level split:

| Code path | Method | Why |
|---|---|---|
| ENCODE memory text | `Dispatcher::embed_batch`, via the shard's batch window | passage — stored vector |
| Entity-create canonical name | `Dispatcher::embed` | passage — stored vector (the resolver's embedding rung, tier 4 of six, looks up by passage similarity) |
| RECALL cue, PLAN cue, REASON cue | `Dispatcher::embed_query` | query — looked up against passage vectors |
| Retrieval SemanticRetriever query | `Dispatcher::embed_query` | query |
| Statement embed worker | `Dispatcher::embed` | passage — stored vector |

`embed_query` is a default-implemented trait method that concatenates the prefix and forwards to `embed`. Implementations may override the default (for example, a multilingual deployment swapping to a model whose prefix differs, or to no prefix). The model fingerprint covers the choice of model but **not** the prefix; a deployment that overrides the prefix and then changes back without rebuilding the index will see degraded recall until the cue cache cycles. (Operator-visible knob; not a correctness invariant.)

Cue-cache impact: the cache of [`03_caching.md`](03_caching.md) is keyed on the input text. The prefix is applied **before** the cache lookup, so query and passage entries for the same surface text are independent cache rows. No new cache machinery is needed. The `ENCODE` row above is the exception for a different reason: the batch path is an uncached pass-through, so a passage embed never reaches the cache at all.

## Inference

The model forward pass — the step that converts token IDs into a vector.

### 13. The framework: candle

[HuggingFace candle](https://github.com/huggingface/candle) is used for inference.

From the candle README: "candle is a minimalist ML framework for Rust with a focus on performance (including GPU support) and ease of use."

Why candle:

- **Pure Rust.** No Python bindings, no FFI to Torch or TensorFlow. Fits cleanly with deployment as a single Rust binary.
- **CPU and GPU support.** Same code path, different devices.
- **HuggingFace ecosystem.** First-class support for HuggingFace model formats (safetensors, GGUF) and tokenizers.
- **Active development.** Actively maintained by HuggingFace.

Alternatives considered:

- **PyTorch via [tch-rs](https://github.com/LaurentMazare/tch-rs).** Mature but pulls in libtorch (large C++ dependency).
- **ONNX Runtime via [ort](https://github.com/pykeio/ort).** Good performance, but ONNX as an exchange format adds an extra step.
- **Building inference from scratch.** Not a feasible amount of work.

Candle is the cleanest fit for the "Rust binary, no other runtime dependencies" deployment story.

### 14. Device selection

The embedding layer supports two devices:

#### 14.1 CPU

The default. Inference uses candle's optimized CPU kernels. On modern x86_64 with AVX2:

- Per-text inference: 5–10 ms.
- Concurrent inference across cores: scales on the **shard** axis — one in-flight embed per shard, each confined to its shard's core — until memory bandwidth saturates. Measured 2.2× from 4 shards to 9 on a 10-CPU box (§19). Splitting a single forward pass wider does not add throughput and costs some; §19 has the numbers and the reason.

Candle's own kernels do the work. The dependency is plain `candle-core` / `candle-nn` / `candle-transformers` with **no features enabled**, so neither candle's `mkl` nor its `accelerate` BLAS backend is compiled in. A deployment that wants a vendor BLAS has to enable that feature and rebuild; there is no runtime switch.

#### 14.2 GPU

**Not available.** `EmbedderConfig::device` is a forward-compatibility slot: the loader checks it first, before any file I/O, and anything other than `Device::Cpu` — `Device::Cuda(_)` included — is refused with `EmbedError::UnsupportedDevice`. There is no CUDA feature to compile in and no configuration that dispatches a forward pass to a GPU.

The design below, and [`04_batching_gpu.md`](04_batching_gpu.md) in full, describe the shape the GPU path takes when it lands. What a GPU would buy is throughput — there is no device to measure, so no figure is quoted — at the cost of:

- Additional memory (GPU VRAM for weights and activations).
- Latency floor for single-item inference (slightly higher than CPU due to kernel launch overhead).
- Operational complexity (drivers, monitoring, GPU sharing if multi-tenant).

GPU is most useful for high-throughput workloads with batching. See [`04_batching_gpu.md`](04_batching_gpu.md).

### 15. The forward pass

For `bge-small-en-v1.5`, the forward pass:

1. **Embeddings layer** — token IDs → 384-dim embeddings, plus position embeddings.
2. **Transformer encoder** — 6 layers of multi-head self-attention + feed-forward, with the attention mask applied.
3. **Pooling** — take the `[CLS]` token's row of the last hidden state. There is **no projection layer after it** (§10); the row is the embedding.
4. **Validation** — reject the row if any element is non-finite.
5. **Normalization** — L2, in place (see the L2 Normalization section below).

The model's weights:

- ~33 million parameters total.
- ~130 MiB at FP32 precision.

FP32 is the only precision the loader accepts (§17). Brain does not quantize the weights and ships no quantized artifact.

### 16. Memory layout

The model's weights are loaded into memory at startup and stay resident. Loading takes 100–500 ms depending on disk speed.

The model's activations (intermediate tensors during the forward pass) are allocated per-call. Candle handles this.

For a batched pass, the activations scale with the batch's row count **times the longest row's token count**, because every row is padded to that length. This is why the request-path window is capped at 32 texts (§19) rather than left unbounded.

### 17. Precision

The model runs in **FP32, and only FP32**. `EmbedderConfig` carries a `dtype` slot, but the loader validates it before doing any I/O and any value other than `DType::F32` is refused with `EmbedError::UnsupportedDevice`. FP16 and INT8 are forward-compatibility slots, not paths a deployment can select.

The trade-offs that would motivate them:

- **FP32:** baseline. ~130 MiB weights, full precision.
- **FP16:** 65 MiB weights, ~half the memory, slight accuracy loss (typically negligible for embedding tasks).
- **INT8:** 33 MiB weights, more accuracy loss but still acceptable for embedding.

Both are future work. The precision a deployment gets is FP32.

### 18. Latency profile

The forward pass is the whole of a single inference's cost; tokenization and normalization are rounding error beside it. The pass's cost is **not a fixed figure** and is strongly superlinear in sequence length.

Reference measurements, `bge-small-en-v1.5` on aarch64 Linux in the devcontainer with 10 CPUs exposed:

| Input | Intra-op width | Measured |
|---|---|---|
| 9-word text | 1 | 16.8 ms |
| 9-word text | 10 | ~51 ms |
| ~500-token text | 1 | ~652 ms |

Those are measurements of one machine, not a contract. Variability depends on:

- **Sequence length.** Attention is quadratic in it, and a batch pays for its longest row.
- **Intra-op width.** Wider is slower here, not faster (§19).
- **CPU contention.** Every shard embeds on its own core; a shard competing with work placed on that core slows down.

**No p99 has ever been measured.** Every percentile named anywhere in this chapter is a design target. Size the write path by measuring the deployment ([`../08_storage/03_write_path.md`](../08_storage/03_write_path.md) §14).

### 19. Concurrency

Multiple Glommio executors can call inference concurrently. Each call leaves its shard's reactor through `glommio::executor().spawn_blocking` and runs on that executor's blocking pool — one thread whose CPU set is the shard's own pinned CPU. The reactor stays schedulable while the model runs, and the call still runs on the shard's core, so an embed never takes core time from another shard. The model's weights are shared across all callers via `Arc<Model>`; the activations are per-call.

The offload is the contract, not an optimisation. A caller with no reactor to protect wants the dispatcher directly; the off-reactor helpers refuse loudly rather than quietly blocking the calling thread for the duration of a forward pass.

#### Intra-op width is one number, settled once at startup

**Parallelism comes from shards, not from splitting one forward pass.** Two independent consumers decide how wide a pass fans out, and both read the same environment variable:

- **Candle** picks the matmul split count itself through `get_num_threads`, which consults `RAYON_NUM_THREADS` and otherwise falls back to the host's core count. It exposes no setter, so no in-process call can narrow the split any other way.
- **Rayon**, whose pool the gemm layer hands the pieces to. A pool built with no explicit width reads the same variable.

Aiming both at one number is the mechanism. The server writes `RAYON_NUM_THREADS` exactly once, before the model loads and before any shard spawns (`crates/brain-server/src/machine.rs:255-275`), to `available_parallelism() / shard_count`, floored at 1. That is the cores a single pass may claim given the shards competing for them — one at the default shard count of one per core less one, five for two shards on ten cores. A machine whose core count cannot be read lands on 1.

Why one shared number rather than two settings: measured on 10 cores, one shard, `ENCODE` through the real dispatch path, with the Rayon width and candle's split varied independently — 10 and 10 gave a p50 of 46.0 ms, 10 and 1 gave 26.4 ms, 1 and 10 gave 30.2 ms, and 1 and 1 gave 20.7 ms. Narrowing either half alone leaves most of the difference unclaimed, and two settings that can disagree is the slowest arrangement of the four.

The write is the process's **only** environment mutation and happens while it is still single-threaded, so no thread can be reading the variable as it changes. Both consumers latch it: a Rayon pool fixes its width when it is built and never consults the variable again.

The pool itself is **thread-local to the blocking thread** (`crates/brain-ops/src/embedding.rs:49-53`), not one per process. `install()` runs the closure on the pool's workers and blocks the caller, so a process-global single-worker pool would funnel every shard's embeds through one worker and serialize embedding across the whole process. Per-thread pools keep shards independent; each is built on that thread's first embed and reused. Building it lazily is also why the variable must be written before a shard first embeds.

There is **no operator knob**. No `[embedder]` key reaches the width, and `RAYON_NUM_THREADS` set in the deployment's environment is overwritten at startup.

#### What the width is worth

Measured by the process-oriented contention harness (`crates/brain-server/benches/embed_contention.rs`) on a 10-CPU box. Because the width is derived from the machine and the shard count rather than configured, there is no width to sweep in production; the harness reports the width the derivation produced alongside what it measured.

Isolated embedding throughput, embeds per second across all shards:

| Shards | width 1 | width 2 | width 4 | width 8 |
|---|---|---|---|---|
| 4 | 266 | 258 | 235 | 203 |
| 9 | 586 | 573 | 551 | — |

Throughput **falls** as intra-op width rises. Widening the split does not buy speed; it buys cache and scheduler interference on cores another shard is already using. Going from 4 shards to 9 raises throughput 2.2× at width 1 — the shard axis is where the scaling is.

Shard-side scheduling latency is unaffected by a concurrent embed: p95 inflation between the isolated and contended phases measures **1.00–1.02**. Moving the forward pass off the reactor is what buys that, and keeping its fan-out on the shard's own core is what keeps it there.

The harness probe is a multiply-accumulate sweep over a resident 384-float buffer, shaped like an HNSW distance computation. It shows whether embedding work takes CPU from a shard reactor; it models neither redb page-cache pressure, Tantivy I/O, nor memory-bandwidth contention.

#### CPU inference *is* batched, on the request path

Where throughput comes from on a loaded shard is not a wider split — it is collecting the texts already waiting on that shard into one forward pass. `ENCODE` goes through a per-shard batch window that does exactly that (`crates/brain-ops/src/embedding.rs:204-233`), capped at 32 texts, with **one batch inside the model at a time**. A full thirty-two-text pass costs about three quarters of what its rows cost separately, and per-text cost is flat from about eight rows on, so collecting the waiting texts buys a bounded saving — a fraction of a pass, not a multiple of the throughput.

The window is **adaptive without a timer**: a batch is exactly what arrived during the previous forward pass. A lone request under no load collects a batch of one and waits on nothing; a saturated shard turns most of each pass into extra rows instead of extra passes. [`04_batching_gpu.md`](04_batching_gpu.md) §3 specifies the mechanism.

Only `ENCODE` uses it. `RECALL` / `PLAN` / `REASON` cues, entity canonical names and the worker-side embeds take the single-text path, where the cue cache is what absorbs repeats.

A GPU would widen the same idea much further ([`04_batching_gpu.md`](04_batching_gpu.md) §1–§2), and that path is not available (§14.2).

### 20. Inference errors

`EmbedError` is one flat enum covering load and inference. The inference-time variants are:

- `TokenizationFailed` — the tokenizer could not encode (missing vocab, internal error).
- `TensorBuild` — building one of the BERT input tensors from the token ids failed. Kept distinct from a forward-pass failure because it happens at tensor-construction time.
- `NumericFailure` — the forward pass returned a pathological vector: NaN, Inf, or a norm too near zero to normalize. Detected after inference by the norm check; the embedding is rejected rather than stored, and logged for investigation.
- `OutputDimMismatch { expected, got }` — the model's output dimension is not `VECTOR_DIM` (384). Almost always means the model directory points at a non-BGE-small model.
- `BatchFailed` — this text shared a forward pass with others and that pass failed, or the pass returned a different number of rows than the batch had texts. One pass is one fate: the underlying error cannot be handed to more than one requester, so every request in the batch receives this variant carrying the original message. The row-count mismatch fails the whole batch deliberately — pairing rows to requesters by position when the counts disagree is the silent corruption this path must never produce.

There is no queue-depth rejection at the embedding-layer entry and no `ServiceUnavailable`. Concurrency is bounded structurally instead: one batch inside the model per shard, on that shard's blocking thread, confined to that shard's core (§19). Texts past that wait in the shard's embed queue and join the next batch. A saturated shard slows down; it does not shed embeds.

Load-time variants (`ModelPathInvalid`, `ConfigRead` / `ConfigParse`, `TokenizerRead` / `TokenizerParse`, `WeightsMissing`, `WeightsLoad`, `WeightsHash`, `UnsupportedDevice`, `WarmupFailed`) all fail shard spawn rather than degrading it.

### 21. Loading the model

At startup:

0. Validate `device` and `dtype` — CPU and FP32 respectively — **before any I/O**, so a misconfigured deployment fails on the configuration rather than after reading a hundred megabytes of weights.
1. Read `config.json` for model architecture parameters.
2. Read `tokenizer.json` for the tokenizer (raw bytes for the fingerprint, and the tokenizer instance, from the same path).
3. Load weights from `model.safetensors`. Nothing else is accepted (§23).
4. Compute the model fingerprint — BLAKE3 over `config.json`, `tokenizer.json`, the weights' own BLAKE3, the vector dimension and the normalize flag ([`05_fingerprinting.md`](05_fingerprinting.md) §3). The weights file is stream-hashed in 64 KiB chunks so hashing does not need a second copy in memory.
5. Build the model on CPU from the safetensors tensors.
6. Run warm-up inferences — `warmup_iters`, default 3 — on a minimal `[CLS] [SEP]` input, discarding the result.

Startup is dominated by step 3's full-file weight read and step 6's passes. Every step fails shard spawn rather than degrading it.

The loader also runs a friendly pre-check one layer up: before it is called, the three required files are existence-checked by name so a missing file is reported as a path rather than as a candle diagnostic (`crates/brain-server/src/lib.rs:441-446`).

The model is loaded **once per process**, not once per shard, and shared through `Arc<ModelHandle>`.

### 22. Reload and hot-swap

Model reload (changing the active model) is not supported on a running server. To change the model:

1. Re-embed all stored memories with the new model. (Specified in [`06_migration.md`](06_migration.md), and **not built** — there is no migration operation on either plane.)
2. Update the configuration to point to the new model.
3. Restart the server.

A future major version may support hot-swap: the new model is loaded alongside the old, queries route based on the memory's fingerprint, migration runs in the background. This is non-trivial and deferred.

### 23. Disk format

**`model.safetensors` is the only accepted weight format.** A model directory without it fails to load with `EmbedError::WeightsMissing`, whose message says so outright: *"model.safetensors missing; pickle (.bin) weights are refused."*

- **safetensors** is HuggingFace's modern weight format. Memory-mapped friendly, no arbitrary code execution risk on load.
- **pytorch_model.bin** is the older PyTorch pickle format, and loading it executes arbitrary code from the file. There is no flag, path or warning-level acceptance for it. A refusal an operator can opt out of is not a mitigation, so there is nothing to opt out of: a PyTorch-trained model is converted to safetensors out of band before it reaches Brain.

The weights file's bytes are hashed into the model fingerprint at load, which is what ties every stored vector to the exact weights that produced it ([`05_fingerprinting.md`](05_fingerprinting.md)).

### 24. Deterministic inference

For a given input on a given machine, the model is deterministic — repeated inference produces the same vector. The cue cache depends on this, and so does the boot-time entity-HNSW fallback, which re-embeds canonical names and expects to reproduce the vector that was indexed.

Caveats:

- **Different CPU instruction sets** (AVX-512 vs AVX2, x86_64 vs aarch64) may produce slightly different outputs from different summation orders. Cosine similarity changes in the 6th–8th decimal place.
- **A different intra-op width** changes how a matmul is split and therefore the summation order, with the same magnitude of effect. The width is derived from the machine and the shard count (§19), so it is stable for a given deployment but not across deployments.

Brain makes no bit-identity promise across machines. It does promise determinism within one process, which is the property the cache and the rebuild paths rely on.

## L2 Normalization

After the model produces a 384-dim vector, it is normalized to unit L2 norm.

### 25. The operation

For a vector `v = [v_0, v_1, ..., v_383]`:

```
norm = sqrt(sum(v_i² for i in 0..384))
v_normalized = v / norm
```

After normalization:

```
||v_normalized||₂ = 1.0  (within floating-point precision)
```

### 26. Why normalize

#### 26.1 Cosine similarity = dot product

For two unit vectors `a` and `b`:

```
cos_sim(a, b) = (a · b) / (||a|| · ||b||)
              = (a · b) / (1 · 1)
              = a · b
```

The dot product of unit vectors is the cosine similarity. Storing only normalized vectors means similarity is a single SIMD-friendly fused-multiply-add chain — no division at query time, no per-vector norm precomputation.

#### 26.2 Numerical stability

Normalized vectors stay bounded. Intermediate computations (in HNSW search, in attractor dynamics) are easier to reason about when all vectors live on the unit sphere.

#### 26.3 Geometric uniformity

All vectors have the same magnitude. Distance and similarity computations are uniform across the space. Without normalization, vectors with larger magnitudes would dominate similarity scores.

### 27. The model's output

`bge-small-en-v1.5` produces vectors that are *approximately* unit-norm. The model is trained with a normalization-aware loss, so its outputs naturally cluster near the unit sphere.

But "approximately" isn't good enough. The norm typically falls in [0.95, 1.05]. Re-normalization to exactly unit-norm is applied; the dot-product simplification depends on it.

### 28. Implementation

`l2_normalize_in_place` (`crates/brain-embed/src/model/forward.rs:44-55`) normalizes in place and returns the **pre-normalization** norm, so the caller — not the helper — decides whether to reject:

```rust
pub fn l2_normalize_in_place(v: &mut [f32; VECTOR_DIM]) -> f32 {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm < ZERO_NORM_EPS {
        return norm;          // contents untouched; caller must check
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    norm
}
```

`ZERO_NORM_EPS` is `1e-8`. Below it the contents are left exactly as they were and the small norm is returned; `forward_pooled` turns that into `NumericFailure` (§20) rather than storing a vector it could not normalize.

This is a plain scalar loop. There is no hand-written SIMD variant and no architecture-specific path — the compiler's auto-vectorization is the whole of the optimization, and at 384 elements against a transformer forward pass the cost does not justify more.

### 29. Where normalization sits

Normalization happens **after pooling**, inside `forward_pooled`, on the `[CLS]` row. There is no projection layer to sit before or after (§10) — pooling is the last thing the model does and normalization is the first thing Brain does.

That placement is the single point where a vector enters Brain's storage and indexing, which is what makes the unit-norm invariant checkable: every stored vector and every query vector passed through this one function, or through `ENCODE_VECTOR_DIRECT`'s validation (§30).

### 30. Validation on input

For `ENCODE_VECTOR_DIRECT` (clients submitting their own vectors), the handler runs three checks before anything else happens, in this order (`crates/brain-ops/src/handlers/encode_vector_direct.rs:64-93`):

1. **Dimension.** `vector.len()` must equal `VECTOR_DIM`. The error names both the supplied and the server's dimension.
2. **Finiteness.** Every element must be finite; a vector containing NaN or Inf is refused with a message saying so.
3. **Unit norm.** The L2 norm must lie inside the unit-norm tolerance. The error carries the computed norm so the caller can see how far off its pipeline is.

A zero vector fails check 3, since its norm is 0.

All three are **validation refusals**, not a distinct error family: there is no `InvalidVector` type in the engine, and no per-check error name a client can match on. The refusal arrives as a validation-category error with the message above.

Client vectors are **not** auto-normalized. A non-unit vector is a bug in the caller's pipeline, and a vector normalized on the caller's behalf would rank against the stored set as though it had always been right, hiding the bug. Refusing catches it on the first write.

### 31. There is no validation on read

A vector read from the arena or from redb is used as it stands. Nothing recomputes its norm, nothing recomputes its slot CRC, and nothing re-embeds it:

- **On the search path**, by design — a norm check per candidate would cost more than the distance computation it guards.
- **In the background**, because no worker does it. None of the 29 `WorkerKind` variants scans arena slots or vectors; `EdgeScrub` walks the edge tables, not the arena. A slot's `metadata_crc32c` is written on every slot write and verified by nothing on a running server.

The consequence is stated plainly in [`../08_storage/07_failure_modes.md`](../08_storage/07_failure_modes.md) §5: a bit flip in a stored vector is not detected.

### 32. NaN and Inf

A non-finite element is refused at both entry points and nowhere else:

- **From the model**: `forward_pooled` scans the pooled row before normalizing and returns `NumericFailure` naming the offending row and element index (§20). Dividing by a NaN norm is never reached.
- **From clients**: `ENCODE_VECTOR_DIRECT`'s check 2 (§30).

### 33. Zero vectors

A zero vector has zero norm and is undefined under normalization. It is refused at both entry points:

- **From the model**: the pre-normalization norm comes back below `ZERO_NORM_EPS` (`1e-8`), the contents are left untouched, and `forward_pooled` returns `NumericFailure` naming the norm. The vector is not stored.
- **From clients**: it fails the unit-norm check (§30).

In practice a well-trained model never emits an exact zero vector for a reasonable input; the guard exists so that if one ever does, the failure is loud rather than a division by zero propagated into the index.

### 34. Norm drift over operations

Some downstream operations (attractor dynamics, VSA bind/bundle) may produce intermediate vectors that aren't unit-norm. This is fine — the operations re-normalize their outputs before using them as queries or storing them.

The invariant: *stored* vectors and *query* vectors are unit-norm. *Intermediate* computations may temporarily produce non-unit vectors.

### 35. Cosine vs Euclidean

Cosine similarity is used throughout. For unit vectors:

```
euclidean_dist(a, b)² = ||a - b||²
                     = ||a||² - 2(a·b) + ||b||²
                     = 1 - 2(a·b) + 1
                     = 2 - 2(a·b)
```

So Euclidean distance² = 2 - 2 × dot product. Sorting by Euclidean distance ascending is equivalent to sorting by dot product descending. The choice between cosine and Euclidean is purely cosmetic for unit vectors.

Cosine similarity (dot product) is used directly. HNSW's hnsw_rs supports it natively.

---

*Continue to [`03_caching.md`](03_caching.md) for the cue cache.*
