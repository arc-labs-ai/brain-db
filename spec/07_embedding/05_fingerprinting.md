# 07.05 Model Fingerprinting

A **model fingerprint** is a 16-byte identifier for a (model, version, configuration) tuple. It propagates through the system: every memory carries the fingerprint of the model that produced its vector. This file specifies the fingerprint, where it is recorded, and — the part that matters most — where it is *not* acted on.

> **The fingerprint is enforced.** It is computed at startup from the name of the deployment's vector space — the recorded one, or on a first boot the one its configuration declares — before any request reaches the endpoint, bound into the arena header, stamped on every memory row, carried in every `ENCODE` WAL record, and compared by the cue cache. A vector-bearing write whose fingerprint is not the one the shard's arena holds is refused before the WAL append; a cue embedded by any other model is refused before any index is read. §6 is the full account.

## 1. Why fingerprint

When the embedding model changes, vectors produced by the new model are not comparable to vectors produced by the old. A query embedded with the new model and compared against an old-model memory by dot product produces noise — the geometry of the two vector spaces is different.

Each vector carries its source model fingerprint. Reads and writes use it to enforce the arena’s model binding, and diagnostics use it to identify mixed model output.

A shard's arena holds exactly one fingerprint, so what the tag changes is whether a write or a query is served at all (§6).

## 2. The fingerprint format

```
ModelFingerprint = [u8; 16]
```

A 16-byte value derived from a canonical encoding of the model's identity. For a model served over an endpoint that identity is the measured vector space (§3); for a model read from disk it is the model's own bytes (§3.2).

## 3. Computation

A deployment embeds through an endpoint, and an endpoint has no `config.json`, no `tokenizer.json` and no weights file. What identifies its model instead is the **vector space its rows live in**, measured from the rows themselves. `compute_api_fingerprint` (`crates/brain-embed/src/fingerprint.rs:96`) hashes that space, the stored width and the normalize flag, and truncates:

```text
BLAKE3(  b"api:"
       + b"vector_space:"   + (identity.len() as u64).to_le_bytes() + identity
       + b"vector_dim:"     + vector_dim.to_le_bytes()
       + b"normalize:"      + [normalize as u8]
      )[..16]
```

Three details of the construction are load-bearing:

- **Neither the model id nor the host is hashed.** A proxy may expose the same model under another name, and the same name may be served by another model, so neither identifies a space. Only the rows do.
- **`vector_space` is length-prefixed**, so no identity hashes the bytes another one does.
- **The `api:` domain tag** keeps this key space separate from the on-disk one below, so no model served over an endpoint can collide with a model read from a directory.

Every component matters:

- **`vector_space`** — the name of the stored reference set the arena bound (§3.1). It is where the model's identity actually lives: two endpoints whose rows compare as one space share a fingerprint, and an endpoint answering another space settles the embedder gate to `Mismatch` (§7), which refuses every embed.
- **`vector_dim`** — always `VECTOR_DIM`. A model asked for a different width answers in a different vector space, so it is a different fingerprint and an arena bound to the old one refuses it.
- **`normalize`** — always `true`; Brain always L2-normalizes before storing, whatever the endpoint returned ([`02_inference_pipeline.md`](02_inference_pipeline.md) §27).

A test pins the byte ordering against a known digest, so a change to the field order, the separators or the dim encoding fails the build rather than silently orphaning every stored vector.

### 3.1 How a vector space is named

`VectorSpaceReference::measure` (`crates/brain-llm/src/embedding/identity.rs:171`) reduces one probe response to the space its rows live in: the endpoint's answers to the three frozen `IDENTITY_PROBE_INPUTS`, each L2-normalised, because that is the vector Brain stores — an endpoint serving a model's rows at another scale serves the same space. `VectorSpaceReference::identity` names a measured answer as `measured:` plus thirty-two lowercase hexadecimal digits, which a mismatch refusal prints. The deployment's space is named before it is measured: `VectorSpaceIdentity::declared` is `declared:` plus thirty-two lowercase hexadecimal digits of a BLAKE3 digest over the configured model and width, so every shard binds its arena at boot without waiting for the endpoint. The first probe records that name beside the rows it measured, and every later boot reads the name back verbatim; the arena's sixteen bytes are derived from it. A recorded value that is not exactly the `declared:` form is refused rather than taken.

Two endpoints are compared by **cosine against their stored rows**, never by comparing these names: a name identifies the set an arena bound, not an answer. `IDENTITY_COSINE_FLOOR` = 0.9999 is the floor two rows must clear to belong to one space, and it is **frozen** — changing it changes which endpoints a bound deployment accepts. It was chosen against measurements: bf16 rounding of every lane costs about 1.9e-6 of cosine, so the floor accepts it with 52× headroom, while a related model rotated 10% away loses 5.7e-3 and an unrelated model's row lands in cosine `[-0.16, 0.21]`.

### 3.2 The on-disk construction

`compute_fingerprint` (`crates/brain-embed/src/fingerprint.rs:44`) is the corresponding construction for a model whose bytes are on disk, hashing `config.json`, `tokenizer.json`, the weights' own full 32-byte BLAKE3, the width and the normalize flag, each behind a literal label so that moving a byte from the end of one component to the start of the next changes the digest. It exists because the two key spaces have to be provably disjoint: the `api:` tag of §3 means nothing unless there is an untagged construction it is separated from, and a stored fingerprint cannot be re-derived later to find out which kind it was.

## 4. The fingerprint is stable

For a given vector space, the fingerprint is deterministic. The same recorded identity, width and normalize flag always produce the same sixteen bytes.

What it is stable **across** is the thing it was designed for: a deployment may move its endpoint behind a proxy, onto another host, onto a kernel of another precision, or onto another batch shape, and as long as the new endpoint's rows compare as the same space, the fingerprint does not move and nothing is re-embedded. A silent precision upgrade at a vendor is therefore not an outage.

What it is **not** is proof across deployments. Two deployments configured with the same model and width declare the same name, but each holds its endpoint to its own measured rows; the name tells an operator which space *this* data set was declared for, and the record's rows are what the endpoint is actually held to.

## 5. The fingerprint travels with vectors

Every memory's metadata row carries its `embedding_model_fp`, a `[u8; 16]` field stamped at encode time from `Dispatcher::fingerprint()`. It reaches three places:

- The **`memories` row** in redb (`crates/brain-metadata/src/tables/memory.rs`).
- The **`ENCODE` WAL record**, so replay rebuilds the row with the model that actually wrote it rather than the one running at recovery time.
- The **arena slot's metadata**, as `embedding_model_fp_short` — the same 16 bytes, written when replay fills the slot.

It is also echoed back to the client on the `ENCODE` response.

The arena header carries one more, `embedding_model_fp_active`: the single model the shard's vectors belong to. It is zero on create and bound by `ArenaFile::bind_embedding_model` (`crates/brain-storage/src/arena/file.rs:487`) at the first startup, from the space's name — header write, CRC refresh, `msync` of the header page. A populated arena keeps the model it already holds; a differing offer is reported to the caller, never adopted. This field is the authority both enforcement points compare against.

## 6. Cross-model refusal

A shard holds one embedding model, and both sides of the vector path refuse any other. The refusal is at the write, not at the read, because the damage is not only in the scores: HNSW edges **built** from cross-model distances degrade navigability for the same-model vectors around them, and no query-time filter repairs a graph — only a rebuild does. A vector from another model must therefore never enter the index.

**At insert.** `RealWriterHandle::submit` compares each `UpsertMemory` phase's `embedding_model_fp` against the model the shard's arena holds and returns `WriterError::InvalidRequest` on a difference. The check runs as step 0, ahead of the WAL append, the HNSW side effects and the redb transaction, so a refused write leaves no record for recovery to replay and reaches neither the graph nor the arena.

**At query.** `BrainSemanticRetriever::retrieve` compares its embedder's fingerprint against the model the shard's indexes were built with and returns `SemanticError::EmbedderFingerprintMismatch` (`brain_index::ensure_embedder_match`) before the cue is embedded and before any index is read. The retrieval executor records the semantic lane as a failure and fuses the remaining lanes, so a cross-model cue contributes no scores at all rather than noise — and the lane's message names both fingerprints in the RECALL trace.

Both points are seeded from `embedding_model_fp_active` at shard spawn. A writer or a retriever built without a shard behind it — unit-test fixtures and mocks — has no model to enforce and enforces nothing.

So a model swap on a populated shard no longer degrades recall silently. Every vector-bearing write and every semantic query is refused, naming the two fingerprints; reads, lexical recall and the graph lanes keep working. Shard spawn logs the mismatch at `ERROR`.

The **cue cache** also treats a cached entry whose fingerprint differs from the inner dispatcher's as a miss ([`03_caching.md`](03_caching.md) §8). That is within-process hygiene: the fingerprint is derived once, from the space the startup probe settled, and cannot change while a process runs.

## 7. What a model swap actually looks like

Point `[embedder]` at an endpoint serving another model and restart. The boot is not refused: it binds the recorded name and serves while a background probe measures the endpoint. The probe compares the endpoint's rows against the ones this deployment recorded and settles the **embedder gate** to `Mismatch`, logging at `ERROR` the space the arena holds, the space the endpoint serves and the cosine that separated them ([`07_failure_modes.md`](07_failure_modes.md)). From then on, for the life of the process:

- every embed of the operator endpoint is refused before a request is sent, so no vector from the other space is written; writes are still acknowledged and their embedding stays queued, and the settled watermark does not pass them;
- RECALL is refused with `VectorSpaceMismatch` (0x00A2), naming both spaces.

A deployment therefore cannot reach the state below by configuration alone.

Were a second model's vectors to reach the store anyway:

- Every existing memory keeps its old-model vector and the old fingerprint.
- The arena still holds the old fingerprint; nothing changes it.
- Shard spawn logs the mismatch at `ERROR` and the shard starts.
- Every `ENCODE` is refused with `WriterError::InvalidRequest` naming both fingerprints.
- Every semantic query is refused with `EmbedderFingerprintMismatch`; RECALL falls back to its lexical and graph lanes and reports the semantic lane as failed.

Restore the bound endpoint or [reset the store and ingest](06_model_cutover.md) for the target model.

What is **not** a swap is moving the same model to another host. The new endpoint is probed, its rows compare as the same space, the recorded name is kept, and nothing is re-embedded (§4). A new key from the new host is required, because a key is bound to the `base_url` it was first used with.

## 8. There is no fingerprint registry

A shard holds one model, in one place: `embedding_model_fp_active` in its arena header. There is no per-shard set of fingerprints to keep, because a second fingerprint cannot enter — §6 refuses it at the write.

The space's name establishes a shard's model fingerprint when its arena is empty.

The recorded space sits beside the arena, in the data directory, as `vector_space.toml`: provider, model, width, the name and the measured reference rows, ending in a BLAKE3 checksum line. It is written to a temporary file, fsynced, renamed over the record and the directory fsynced; a record that is torn, fails its checksum or does not decode refuses the boot and is never replaced. It is not a registry either: it holds one space, and a probe that measures another settles the gate to `Mismatch` rather than adding a second.

An operator reading a shard's model reads the arena header, or the `shard embedding model` line the spawn path logs.

## 9. Multiple models in one shard

The storage format tolerates it — a vector and its fingerprint are stored together, and the slot geometry only requires that every vector be `VECTOR_DIM` lanes — but the engine does not let it arise. The write path refuses a vector whose fingerprint is not the arena's (§6), so a shard reaches a mixed state only from vectors written before that refusal existed.

What is **not** supported:

- **Filtering by fingerprint.** A query is refused outright, not narrowed; there is no per-candidate fingerprint filter, and a shard that needs one is a shard that was already mixed.
- **Querying with a non-current fingerprint.** A query is embedded through the endpoint the process configured; there is no way to ask for another.
- **Converting old vectors.** No re-embedding operation exists.

## 10. Fingerprint comparison

Comparison is a plain `==` on `[u8; 16]`. There is no `ModelFingerprint` newtype and no constant-time comparison: the fingerprint is not a secret, it is derived from files the operator placed on disk, and a timing side channel on it reveals nothing a client could not compute itself.

## 11. The fingerprint on `ENCODE_VECTOR_DIRECT`

The client supplies both the vector and a fingerprint. Brain validates the **vector** — dimension, finiteness, unit norm ([`02_inference_pipeline.md`](02_inference_pipeline.md) §30) — and records the fingerprint as given.

It also refuses a `model_fingerprint` that is not the shard's own embedder's, with `InvalidRequest` naming both (`crates/brain-ops/src/handlers/encode_vector_direct.rs:96-99`). What it cannot check is that the submitted vector actually came from the model the fingerprint names: two different models under one fingerprint are indistinguishable to Brain.

The dimension check is against the server's own `VECTOR_DIM`, not against anything the fingerprint claims — there is nowhere a fingerprint's dimension is recorded.

## 12. The fingerprint and consolidation

A `Consolidated` memory the consolidation worker produces is embedded through the configured endpoint, so it carries the current fingerprint; the source memories it summarised may carry others. The worker does not read source fingerprints, does not skip a source for having a different one, and does not re-embed anything.

In a default deployment the question does not arise: `[summarizer] backend = "disabled"` in the shipped image, and a backend needs a `--features summarizer-llm` or `summarizer-ollama` build, so **no `Consolidated` memory is ever produced**.

## 13. Truncation collision risk

The fingerprint is 16 bytes truncated from BLAKE3's full 32-byte output. Truncation collision probability:

- For 2 distinct models: 2^-128 (negligible).
- For 10,000 known models: ~10^-31 (still negligible).

The truncation is safe for Brain's use case. If a stronger guarantee is ever needed, the full 32-byte BLAKE3 hash is available; the storage format would just need to carry 32 bytes.

## 14. The fingerprint vs the model name

The fingerprint names the vector space the rows were measured into. `[embedder] model` (`"text-embedding-3-small"`) is the id the configured host spells that model with — a *human-readable* label, and a label the endpoint owns rather than Brain.

These are separate, and deliberately so:

- **The same name may be served by another model.** A proxy, a gateway or a self-hosted alias can answer `"text-embedding-3-small"` with whatever it likes. The name is therefore not evidence of anything, which is why §3 does not hash it.
- **The same model may be served under another name.** Moving to a proxy that renames it is not a model change, and must not orphan a vector.
- **One model's rows may differ in their low bits** across kernels and precisions and still be one space (§4).

Brain uses the fingerprint for correctness; the model name is for human convenience (logs, stats displays, configuration).

---

*Continue to [`06_model_cutover.md`](06_model_cutover.md) for the model cutover procedure.*
