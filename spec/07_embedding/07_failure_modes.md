# 07.07 Embedding Layer Failure Modes

What can go wrong in the embedding layer and how Brain responds.

## 1. Model file missing or corrupted

**Failure mode.** At startup, Brain can't find the model files at the configured path, or the files fail integrity checks.

**Detection.** Startup checks, in order:

- A pre-check for the existence of all three files by name (`config.json`, `tokenizer.json`, `model.safetensors`), which reports the missing path rather than letting candle produce a diagnostic that does not name it.
- Parsing: `config.json` must deserialize as a BERT config, `tokenizer.json` as a tokenizer.
- Weight loading: candle's safetensors reader fails on a malformed file, and `BertModel::load` fails if the tensors do not match the config's shapes.

There is **no integrity check against a stored expected hash.** The weights are BLAKE3-hashed at load, but that hash feeds the model fingerprint ([`05_fingerprinting.md`](05_fingerprinting.md) §3) and is compared against nothing. Corrupted weights that still parse and still have the right shapes load successfully, with a different fingerprint and silently wrong vectors.

**Response.** The shard fails to spawn. The error names the failing file.

**Operator action.** Restore from backup or re-download the model. Verify file permissions.

## 2. Inference NaN / Inf

**Failure mode.** The model produces a vector containing NaN or Inf elements. This is rare with well-trained models and reasonable inputs but can occur with:

- Pathological input text (extremely long after tokenization, or specific adversarial inputs).
- Numerical instability in the model (very rare for production models).
- Hardware faults (cosmic ray bit flips, memory errors).

**Detection.** A post-pooling, pre-normalization scan of the row for a non-finite element (`crates/brain-embed/src/model/forward.rs:119-124`). The check runs on every embed, so it is not a sampling.

**Response.** The embed fails with `EmbedError::NumericFailure`, whose message names the batch row and the element index. The bad vector is never stored. Through the batch window the variant a requester actually receives is `BatchFailed`, carrying this message ([`02_inference_pipeline.md`](02_inference_pipeline.md) §20). The operation fails; the text itself is not logged.

**Client action.** Treat as a transient error; retry once. If reproducible, escalate — likely indicates a bug or hardware issue.

## 3. Inference takes much longer than expected

**Failure mode.** The model's forward pass runs far past what the deployment usually measures — a saturated core, or a long input.

**Response.** It runs to completion. There is **no per-inference timeout** and no timeout error: a forward pass is pure compute with no I/O to hang on, so a slow one is slow rather than stuck, and cancelling it would discard work that was about to finish while leaving the condition that caused the slowness untouched. The pass is on the shard's blocking thread, so the shard's reactor stays schedulable throughout ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19).

The delay is **not** confined to one operation. On the `ENCODE` path a pass carries a whole batch, every row padded to the longest row's token count, so one 500-token text makes every other text in its batch wait for a 500-token pass ([`04_batching_gpu.md`](04_batching_gpu.md) §7). Texts queued behind it wait for the pass to return before the next batch forms.

**Detection.** Latency, not an error — the operation's own p99 and `brain_extractor_cycle_duration_seconds` for worker-side embeds. A truly pathological input is bounded another way: sequences are truncated at the model's maximum (§5), so there is no unbounded-length case to time out.

**Operator action.** Treat it as saturation, not as a fault: check whether the shard's CPU is contended, then scale out on the shard axis.

## 4. Tokenization produces only special tokens

**Failure mode.** The input text contributes no real tokens — it is whitespace only, or every character falls outside the vocabulary.

**Detection.** None. There is **no zero-token check** and no `EmptyTextAfterTokenization` error. An empty string tokenizes to `[CLS] [SEP]`, two tokens, which the model embeds successfully into a perfectly valid unit vector.

**Response.** The embed succeeds and stores a vector representing "nothing". `ENCODE` refuses empty text one layer up, in request validation, so the pathological case reaching the model is text that is non-empty but tokenizes to nothing useful — and that is stored like any other.

**Client action.** Validate input text before encoding. A text that is all whitespace or all out-of-vocabulary will be accepted, and its vector will match other such texts closely.

## 5. Tokenization exceeds maximum

**Failure mode.** The input text tokenizes to more than 512 tokens. Not a failure — Brain truncates and proceeds.

**Detection.** The pre-truncation length is compared against `MAX_TOKEN_LENGTH`.

**Response.** The embed succeeds over the first 512 tokens, with the last one overwritten by `[SEP]`. A `WARN` at target `brain_embed::truncation` records the row and the pre-truncation length. **Nothing is returned to the client**: `truncated_flags` is populated on the internal `Tokenized` struct and no wire field carries it, so a caller cannot tell that its tail was dropped.

**Client action.** For long content, chunk before encoding ([`02_inference_pipeline.md`](02_inference_pipeline.md) §4.2), or accept the truncation if the lead is what matters. Watch the server log, since the response will not say.

> **§6 and §7 describe the GPU path, which does not exist.** The model loader refuses any device other than `Device::Cpu` with `EmbedError::UnsupportedDevice` before it does any I/O, so neither failure mode can occur. **No error named in them exists, and no configuration key named in them exists** — `[embedder]` is `deny_unknown_fields`, so writing one is a boot failure. They are kept as the shape of that path's failure handling. See [`02_inference_pipeline.md`](02_inference_pipeline.md) §14.2 and [`04_batching_gpu.md`](04_batching_gpu.md) §8.

## 6. GPU OOM (design only)

**Failure mode.** GPU memory is insufficient for the requested batch.

**Detection.** A CUDA OOM error during inference.

**Response.** The decision the design has to make is whether the batch re-routes to CPU or fails. Either way it needs a policy switch, a per-device memory budget, and a batch-width bound tied to that budget. None of the three exists.

**Operator action.** Would be: narrow the batch, allocate more device memory, or run a smaller model.

## 7. GPU driver / CUDA error (design only)

**Failure mode.** A CUDA call fails for a reason other than OOM — driver crash, hardware error, kernel mismatch.

**Detection.** A CUDA error from candle's GPU path.

**Response.** The design shape is a circuit breaker: fail the batch, route subsequent work to CPU, and probe periodically for recovery. Brain has exactly one circuit-breaker-shaped mechanism today, the WAL's terminal fault latch ([`../08_storage/07_failure_modes.md`](../08_storage/07_failure_modes.md) §2), and it is deliberately *not* self-clearing — a GPU breaker that retries would be a different policy and would have to be argued for separately.

**Operator action.** Would be: investigate the device.

## 8. A bad cached vector

**Failure mode.** A cached vector holds incorrect data, from a software bug or a hardware fault.

**Detection.** **None.** The cache validates nothing on a hit — not the norm, not finiteness, not a checksum. It compares the entry's model fingerprint and returns the vector. A cached vector is trusted absolutely for as long as it is resident.

**Response.** None. Queries using it produce poor results until capacity displaces it, which may be never for a rarely-used cue ([`03_caching.md`](03_caching.md) §6a: nothing ages entries out).

**Mitigation.** Restart the process. The cache is in-memory and nothing persists it, so a restart is a complete flush — and it is the only flush, since `CachingDispatcher::clear` has no caller in the server.

## 9. Model load is slow

**Failure mode.** Loading the model takes much longer than expected.

**Detection.** **None.** There is no startup timeout, no load-phase timer, and no `ModelLoadTimeout`. The load reads ~130 MiB of weights in full and runs the warm-up passes; if the storage is slow, shard spawn simply takes longer.

**Response.** Spawn waits. A shard does not serve until its model is loaded, so slow storage shows up as a slow start, not as a degraded shard.

**Operator action.** Common causes:

- Slow disk, or the model on a network filesystem.
- Contention with another process reading the same files.

Move the model to local fast storage. In the published container image the model ships inside the image at `/opt/brain/models/bge-small-en-v1.5`, which is what removes this case from a default deployment — there is no download and no egress at boot.

## 10. Mismatched config / weights

**Failure mode.** `config.json` and the weights are inconsistent — the config declares shapes the tensors do not have.

**Detection.** `BertModel::load` fails on the shape mismatch during model construction.

**Response.** Shard spawn fails with `EmbedError::WeightsLoad`, carrying candle's own message. There is no distinct `ModelConfigMismatch` variant — the config-versus-weights case and a corrupt-tensor case arrive as the same variant with different text.

A **consistent but wrong** model is the dangerous case and is not caught here: a correctly-formed BERT whose hidden size is not 384 loads fine and fails every embed afterwards with `OutputDimMismatch` ([`02_inference_pipeline.md`](02_inference_pipeline.md) §20).

**Operator action.** Verify the model directory holds a consistent set of files, and that the model is 384-dimensional.

## 11. Changing the model without migrating

**Failure mode.** The operator changes the model on a populated shard.

**Detection.** Shard spawn compares the loaded model against the fingerprint the arena holds and logs the mismatch at `ERROR`, naming both ([`05_fingerprinting.md`](05_fingerprinting.md) §6). No metric carries a fingerprint distribution — there are no embedder metric series at all.

**Response.** The shard starts and keeps serving reads, lexical recall and the graph lanes. Every vector-bearing write is refused with `WriterError::InvalidRequest`, before the WAL append. Every semantic query is refused with `EmbedderFingerprintMismatch`, so RECALL fuses its remaining lanes and reports the semantic lane as failed rather than ranking cross-geometry scores. The failure presents as named refusals, not as quietly worse recall.

**Operator action.** There is no migration to run ([`06_migration.md`](06_migration.md)). Put the original model directory back — the arena still holds its fingerprint, so writes and semantic recall resume on restart — or re-ingest the corpus into a fresh data set under the new one.

## 12. Weights absent or in an unsupported format

**Failure mode.** The model directory has no `model.safetensors` — it holds a `pytorch_model.bin`, a custom format, or nothing.

**Detection.** The loader looks for `model.safetensors` by name.

**Response.** Shard spawn fails with `EmbedError::WeightsMissing`, whose message names the directory and states that pickle (`.bin`) weights are refused.

**Operator action.** Convert the model to safetensors. HuggingFace provides conversion tools; the conversion is offline and produces an equivalent file with no execution risk.

## 13. Pickle weights

**Failure mode.** The operator points the model directory at `pytorch_model.bin`, a format whose load executes arbitrary code from the file.

**Response.** It does not load. There is no warning-and-proceed path and no configuration option that permits it — a refusal an operator can switch off is not a mitigation. The failure is §12's `WeightsMissing`: from the loader's point of view, a directory with only pickle weights is a directory with no weights.

**Operator action.** Convert to safetensors before the model reaches Brain.

## 14. Concurrent embedding load

**Failure mode.** More embedding work arrives than the shard can keep up with.

**Response.** Nothing is rejected. There is no depth limit and no overload error — concurrency is bounded structurally rather than by admission control. Each shard runs **one batch** inside the model at a time, on its own blocking thread ([`02_inference_pipeline.md`](02_inference_pipeline.md) §19).

There *is* an embed queue, and it is unbounded: a shard's thread-local `EMBED_QUEUE` holds every text waiting on a vector ([`04_batching_gpu.md`](04_batching_gpu.md) §3). What bounds it in practice is upstream — a shard admits at most fifteen concurrent requests at the default WAL batch budget, so no more than that many can be waiting. Nothing in the queue itself would stop growing if that bound were raised.

Load arriving while a pass runs does not open new passes; it **widens the next batch**, which is where the throughput comes from. A saturated shard slows down instead of shedding embeds.

**What this costs.** Latency, visibly: a shard under embedding load serves its own ENCODEs more slowly. What it does not cost is a shard's neighbours — measured p95 scheduling-latency inflation from a concurrent embed is 1.00–1.02 (§19) — or correctness, since no embed is ever dropped for load.

**Operator action.** Scale out. Throughput scales on the shard axis (2.2× from 4 shards to 9 on a 10-CPU box), not by widening one forward pass.

## 15. Determinism violations

**Failure mode.** The same input produces different vectors on different invocations. This shouldn't happen but could if:

- The model has non-deterministic operations (rare; some attention mechanisms can have it).
- A random seed is changing across calls.

**Detection.** Brain doesn't actively detect this. It would manifest as poor cache hit rates and subtle quality issues.

**Response.** None automatic.

**Operator action.** Verify the model is deterministic (compare vectors across multiple inferences of the same text). If non-deterministic, switch to a different model or a different inference framework.

## 16. Out-of-distribution inputs

**Failure mode.** The agent encodes content very different from the model's training distribution. Vectors may be poorly-distributed in vector space, leading to bad similarity scores.

**Detection.** Brain doesn't detect this directly. Symptoms include poor recall quality and unusual confidence calibration.

**Response.** None automatic.

**Mitigation.** Choose a model that matches the deployment's content distribution. For specialized domains, a domain-specific model.
