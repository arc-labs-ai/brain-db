# 07.05 Model Fingerprinting

A **model fingerprint** is a 16-byte identifier for a (model, version, configuration) tuple. It propagates through the system: every memory carries the fingerprint of the model that produced its vector. This file specifies the fingerprint, where it is recorded, and — the part that matters most — where it is *not* acted on.

> **The fingerprint is enforced.** It is computed at load, bound into the arena header, stamped on every memory row, carried in every `ENCODE` WAL record, and compared by the cue cache. A vector-bearing write whose fingerprint is not the one the shard's arena holds is refused before the WAL append; a cue embedded by any other model is refused before any index is read. §6 is the full account.

## 1. Why fingerprint

When the embedding model changes, vectors produced by the new model are not comparable to vectors produced by the old. A query embedded with the new model and compared against an old-model memory by dot product produces noise — the geometry of the two vector spaces is different.

Tagging every vector with its source model is the prerequisite for doing something about that: it is what makes a mixed corpus *identifiable*. Without the tag, a shard holding two models' vectors would be indistinguishable from one holding a single model's, and there would be nothing for a migration to iterate over and nothing for a diagnostic to count.

A shard's arena holds exactly one fingerprint, so what the tag changes is whether a write or a query is served at all (§6).

## 2. The fingerprint format

```
ModelFingerprint = [u8; 16]
```

A 16-byte value derived from a canonical encoding of the model's identity.

## 3. Computation

`compute_fingerprint` (`crates/brain-embed/src/fingerprint.rs:41-63`) hashes five labelled components and truncates:

```text
BLAKE3(  b"config.json:"    + config_bytes
       + b"tokenizer.json:" + tokenizer_bytes
       + b"weights:"        + BLAKE3(weights_file)   // 32 bytes, untruncated
       + b"vector_dim:"     + vector_dim.to_le_bytes()
       + b"normalize:"      + [normalize as u8]
      )[..16]
```

Two details of the construction are load-bearing:

- **The weights are hashed separately** into their full 32-byte BLAKE3, and those 32 bytes are what the outer hasher consumes — not the file's bytes. The file is stream-hashed in 64 KiB chunks (`blake3_hash_file`), so fingerprinting ~130 MiB of weights needs no second copy in memory.
- **Each component is preceded by a literal label.** Without them, moving a byte from the end of `config.json` to the start of `tokenizer.json` would leave the digest unchanged.

Every component matters:

- **`config.json`** — the model architecture (layers, hidden dim, attention heads).
- **`tokenizer.json`** — the vocabulary and the tokenization rules.
- **Weights** — any tampering or version difference.
- **`vector_dim`** — always 384 (`VECTOR_DIM`).
- **`normalize`** — always `true`; Brain always L2-normalizes.

Different weights, a different architecture config, or a different tokenizer all produce different fingerprints. A test pins the byte ordering against a known digest, so a change to the field order, the separators or the dim encoding fails the build rather than silently orphaning every stored vector.

## 4. The fingerprint is stable

For a given model directory, the fingerprint is deterministic. The same directory always produces the same fingerprint.

Across different machines, the same fingerprint means the same model. Operators can compare fingerprints across deployments to confirm they're using the same model without comparing weight bytes directly.

## 5. The fingerprint travels with vectors

Every memory's metadata row carries its `embedding_model_fp`, a `[u8; 16]` field stamped at encode time from `Dispatcher::fingerprint()`. It reaches three places:

- The **`memories` row** in redb (`crates/brain-metadata/src/tables/memory.rs`).
- The **`ENCODE` WAL record**, so replay rebuilds the row with the model that actually wrote it rather than the one running at recovery time.
- The **arena slot's metadata**, as `embedding_model_fp_short` — the same 16 bytes, written when replay fills the slot.

It is also echoed back to the client on the `ENCODE` response.

The arena header carries one more, `embedding_model_fp_active`: the single model the shard's vectors belong to. It is zero on create and bound by `ArenaFile::bind_embedding_model` at the first startup that loads an embedding model — header write, CRC refresh, `msync` of the header page. A populated arena keeps the model it already holds; a differing offer is reported to the caller, never adopted. This field is the authority both enforcement points compare against.

## 6. Cross-model refusal

A shard holds one embedding model, and both sides of the vector path refuse any other. The refusal is at the write, not at the read, because the damage is not only in the scores: HNSW edges **built** from cross-model distances degrade navigability for the same-model vectors around them, and no query-time filter repairs a graph — only a rebuild does. A vector from another model must therefore never enter the index.

**At insert.** `RealWriterHandle::submit` compares each `UpsertMemory` phase's `embedding_model_fp` against the model the shard's arena holds and returns `WriterError::InvalidRequest` on a difference. The check runs as step 0, ahead of the WAL append, the HNSW side effects and the redb transaction, so a refused write leaves no record for recovery to replay and reaches neither the graph nor the arena.

**At query.** `BrainSemanticRetriever::retrieve` compares its embedder's fingerprint against the model the shard's indexes were built with and returns `SemanticError::EmbedderFingerprintMismatch` (`brain_index::ensure_embedder_match`) before the cue is embedded and before any index is read. The retrieval executor records the semantic lane as a failure and fuses the remaining lanes, so a cross-model cue contributes no scores at all rather than noise — and the lane's message names both fingerprints in the RECALL trace.

Both points are seeded from `embedding_model_fp_active` at shard spawn. A writer or a retriever built without a shard behind it — unit-test fixtures and mocks — has no model to enforce and enforces nothing.

So a model swap on a populated shard no longer degrades recall silently. Every vector-bearing write and every semantic query is refused, naming the two fingerprints; reads, lexical recall and the graph lanes keep working. Shard spawn logs the mismatch at `ERROR`.

The **cue cache** also treats a cached entry whose fingerprint differs from the inner dispatcher's as a miss ([`03_caching.md`](03_caching.md) §8). That is within-process hygiene: the fingerprint cannot change while a process runs.

A `STALE` flag bit exists on the memory row (bit 3, documented as "vector is stale; model fingerprint changed, not re-embedded"). Nothing in the engine ever **sets** it. One path clears it — `apply_update_embedding`, on the `MIGRATE_EMBEDDING` record no producer writes.

## 7. What a model swap actually looks like

Swap the model directory and restart:

- Every existing memory keeps its old-model vector and the old fingerprint.
- The arena still holds the old fingerprint; the swap does not change it.
- Shard spawn logs the mismatch at `ERROR` and the shard starts.
- Every `ENCODE` is refused with `WriterError::InvalidRequest` naming both fingerprints.
- Every semantic query is refused with `EmbedderFingerprintMismatch`; RECALL falls back to its lexical and graph lanes and reports the semantic lane as failed.

There is no re-embedding pass to run: [`06_migration.md`](06_migration.md) specifies one and nothing implements it. The way out is to restore the original model directory, or to re-ingest into a fresh data set.

## 8. There is no fingerprint registry

A shard holds one model, in one place: `embedding_model_fp_active` in its arena header. There is no per-shard set of fingerprints to keep, because a second fingerprint cannot enter — §6 refuses it at the write.

`ADMIN_REGISTER_MODEL` (`0x006B`) and `ADMIN_RETIRE_FINGERPRINT` (`0x006D`) are allocated opcode numbers with no request body and no dispatch arm, and nothing for a handler to act on: a model becomes a shard's model by being the one loaded when its arena was empty, not by being registered.

An operator reading a shard's model reads the arena header, or the `shard embedding model` line the spawn path logs.

## 9. Multiple models in one shard

The storage format tolerates it — a vector and its fingerprint are stored together, and the slot geometry only requires that every vector be 384-dimensional — but the engine does not let it arise. The write path refuses a vector whose fingerprint is not the arena's (§6), so a shard reaches a mixed state only from vectors written before that refusal existed.

What is **not** supported:

- **Filtering by fingerprint.** A query is refused outright, not narrowed; there is no per-candidate fingerprint filter, and a shard that needs one is a shard that was already mixed.
- **Querying with a non-current fingerprint.** A query is embedded by whichever model the process loaded; there is no way to ask for another.
- **Converting old vectors.** No re-embedding operation exists.

## 10. Fingerprint comparison

Comparison is a plain `==` on `[u8; 16]`. There is no `ModelFingerprint` newtype and no constant-time comparison: the fingerprint is not a secret, it is derived from files the operator placed on disk, and a timing side channel on it reveals nothing a client could not compute itself.

## 11. The fingerprint on `ENCODE_VECTOR_DIRECT`

The client supplies both the vector and a fingerprint. Brain validates the **vector** — dimension, finiteness, unit norm ([`02_inference_pipeline.md`](02_inference_pipeline.md) §30) — and records the fingerprint as given.

It also refuses a `model_fingerprint` that is not the shard's currently-loaded embedder's, with `InvalidRequest` naming both (`crates/brain-ops/src/handlers/encode_vector_direct.rs`). What it cannot check is that the submitted vector actually came from the model the fingerprint names: two different models under one fingerprint are indistinguishable to Brain.

The dimension check is against the server's own `VECTOR_DIM`, not against anything the fingerprint claims — there is nowhere a fingerprint's dimension is recorded.

## 12. The fingerprint and consolidation

A `Consolidated` memory the consolidation worker produces is embedded by the running model, so it carries the current fingerprint; the source memories it summarised may carry others. The worker does not read source fingerprints, does not skip a source for having a different one, and does not re-embed anything.

In a default deployment the question does not arise: `[summarizer] backend = "disabled"` in the shipped image, and a backend needs a `--features summarizer-llm` or `summarizer-ollama` build, so **no `Consolidated` memory is ever produced**.

## 13. Truncation collision risk

The fingerprint is 16 bytes truncated from BLAKE3's full 32-byte output. Truncation collision probability:

- For 2 distinct models: 2^-128 (negligible).
- For 10,000 known models: ~10^-31 (still negligible).

The truncation is safe for Brain's use case. If a stronger guarantee is ever needed, the full 32-byte BLAKE3 hash is available; the storage format would just need to carry 32 bytes.

## 14. The fingerprint vs the model name

The fingerprint is a *content-addressed* identifier. The model name (`"bge-small-en-v1.5"`) is a *human-readable* label.

These are separate:

- Two builds of the same model name might have different fingerprints (e.g., different tokenizer revisions).
- Two different model names might (in theory) share a fingerprint if they're byte-identical (won't happen in practice).

Brain uses the fingerprint for correctness; the model name is for human convenience (logs, stats displays, configuration).

---

*Continue to [`06_migration.md`](06_migration.md) for the migration procedure.*
