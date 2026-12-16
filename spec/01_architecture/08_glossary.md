# 01.08 Glossary

Terms defined here are used consistently across the entire specification series. If a term is used in a sense different from this glossary, the using doc is wrong, not this one. The glossary is normative.

The same glossary is hosted in [`../00_overview/01_glossary.md`](../00_overview/01_glossary.md) for cross-spec reference; the two files MUST stay in sync.

---

**`act_as`.** The per-request effective-identity selector carried by every tenant-scoped request. It names the `(namespace, space)` an op runs *as*, on behalf of the authenticated connection principal, and is honored only when that principal holds `can_act_as` and the namespace is inside its `may_act` allowlist. Absent (the common case) the op runs as the key-bound identity.

**Active.** A memory's lifecycle state when it is queryable and not tombstoned. The default state for an encoded memory, and it holds until `FORGET` is invoked. Nothing else removes a memory.

**Agent.** An LLM-driven application that connects to Brain. "Agent" is the client role, not a storage scope — what Brain stores data under is a **space**.

**Answered-question graph.** The internal graph of one space generation that links each HyPE question to the in-space entities it names (`asks_about`) and to the memory that answers it (`answered_by`), with an inverted index entity → questions bounded per entity. RECALL's question-subject lane walks it from the cue's entities. It is derived, replayed from the derivation record, erased with its memory, and never part of the public relation or edge model.

**ArcSwap.** The atomic pointer swap Brain publishes new state through — the vector index's generations and hot-reloadable configuration. A load is a cheap read with no lock, and the displaced value's lifetime is its own `Arc` refcount. See [arc-swap](https://github.com/vorner/arc-swap).

**Arena.** The memory-mapped flat file holding the at-rest vector image for a shard. One slot per memory; fixed-size slots; mmap'd with `MAP_SHARED`. Written by log replay at startup, not by the live write path — a memory's write-time vector lives in the metadata store, which is its durable home and the only one. Read in production exactly once per restart, to rebuild the vector index. A hard `FORGET` is the one live write that reaches it, zeroing the slot so the embedding is not recoverable from the file. See [08. Storage: Arena & WAL](../08_storage/00_purpose.md).

**Background worker.** A task performing maintenance or derivation work — decay, consolidation, index maintenance, snapshots, extraction. Workers share the shard's single Glommio executor with the request path; a shard cannot be split across threads because its ops context is `!Send`. What separates them is priority, not cores: workers run in their own task queue with fewer scheduler shares, so they get whatever CPU the request path is not using and yield when it needs it. See [15. Background Workers](../15_background_workers/00_purpose.md).

**bge-small-en-v1.5.** The embedding model Brain ships with. From BAAI's [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) project. 384-dim `f32` vectors, 512-token context, English-only, MIT-licensed.

**BLAKE3.** A fast cryptographic hash function used for content fingerprinting (text deduplication) and model fingerprinting. See [BLAKE3 specification](https://github.com/BLAKE3-team/BLAKE3).

**Brain.** This system. The memory database.

**CRC32C.** The checksum on every wire frame header, frame payload, arena slot and WAL record. It comes from the `crc32c` crate, which uses the hardware CRC instructions SSE 4.2 provides on x86_64 and the ARMv8 CRC32 extension provides on ARM64.

**Credential store.** Where a namespace's LLM provider key lives, sealed, and the **only** way an LLM call in Brain is paid for. A deployment holds no provider credential of its own — not in config, not in an environment variable, not at all — so there is no deployment-wide key that could stand in for a tenant's. A namespace registers its own over the wire; Brain seals it under a key-encryption key, and opens it only for the duration of an outbound provider call. No required configuration to start: a shard boots with an empty store. A namespace with no registered key is refused at ENCODE with `LlmCredentialMissing` rather than storing a memory Brain cannot ground, so registering one is the first thing a tenant does.

**bytemuck.** A Rust crate for safe bit-cast operations between types of the same memory layout. Used for zero-copy conversion between `&[u8]` and `&[f32]` when reading vectors.

**candle.** HuggingFace's Rust ML framework. Brain uses candle for embedding-model inference. See [candle](https://github.com/huggingface/candle).

**Checkpoint.** A point in time at which the in-memory state has been fully persisted to disk (arena msync'd, metadata flushed) and the `last_checkpoint_lsn` advances. Lets the WAL retention worker delete sealed segments below that LSN.

**Cluster.** A design term only. A deployment is a single process serving its own shards: no second node, no router in front of it, no followers, no failover. Where the spec describes cluster topology it is describing a sketch, not behaviour a caller can rely on.

**Cognitive operation.** One of the five primitives (`ENCODE`, `RECALL`, `PLAN`, `REASON`, `FORGET`) plus the supporting operations. Brain's external interface.

**Confidence.** Two unrelated things wear this name, and a caller must not read one as the other.

- On a `RECALL` hit, the surfaced `confidence` field is the cosine similarity between the cue vector and the hit. It is not a calibrated probability: nothing in Brain maps it onto a likelihood that the hit is the one the caller wanted. The `confidence_threshold` request field is **not** applied to it — it is applied as a salience floor.
- On a **statement**, confidence is the noisy-OR aggregate over the statement's evidence, `1 − Π (1 − cᵢ · decay(ageᵢ, kind))`, in [0, 1]. See [02. Data Model](../02_data_model/07_statement.md).

**Connection.** The duration of a single client connection's authenticated state. Identified by `connection_id` from the WELCOME frame and bound to one `(namespace, space_id)` for its lifetime. Named "connection" rather than "session" precisely because `session` is taken by the memory-grouping tier above.

**Consolidated memory.** A memory of `kind = Consolidated`, produced by the background consolidation worker by clustering and summarizing related episodic memories. A default deployment produces none — see *Consolidation*.

**Consolidation.** The background process that compresses similar episodic memories into semantic summaries. The "sleep" analogue from cognitive science. It needs a summarization backend, and a deployment that has none runs the worker as a no-op: the shipped configuration sets the summarizer backend to disabled, and a backend requires a build with the corresponding feature. **A stock deployment therefore never produces a `Consolidated` memory.** Detailed in [15. Background Workers](../15_background_workers/00_purpose.md).

**Cue.** The input to `RECALL`, `PLAN`, or `REASON`. Typically text that Brain embeds into a query vector.

**Decay.** The background process that exponentially lowers salience over time, modeling the Ebbinghaus forgetting curve. It is recomputed as a closed form from the memory's immutable initial salience and creation time, so it is idempotent and restart-safe. It clamps at a floor and **never removes anything**: a decayed memory stays queryable at the floor indefinitely.

**Edge.** A directed, typed link between two memories. Nine edge types: `CAUSED`, `FOLLOWED_BY`, `DERIVED_FROM`, `SIMILAR_TO`, `CONTRADICTS`, `SUPPORTS`, `REFERENCES`, `PART_OF`, `SUPERSEDES`.

**Embedding.** The act of converting text to a vector. The result is a 384-dim `f32` vector (for `bge-small-en-v1.5`). Brain owns embedding; clients send text, vectors are internal.

**Embedding layer.** Layer L2 of the architecture. Owns the embedding model, tokenizer, inference, batching, and caching. Detailed in [07. Embedding Layer](../07_embedding/00_purpose.md).

**Episodic memory.** A memory of `kind = Episodic`. A specific event the agent observed, tied to time and place. 30-day salience half-life. **`ENCODE` carries no `kind` field, so every memory a client writes through it is Episodic** — the write router decides the kind, not the caller.

**Epoch.** A **published generation** of the vector index, not an interval in a reclamation protocol. Each flush builds a whole new index and publishes it atomically behind an `ArcSwap`, carrying an `epoch_id` one greater than the generation it displaced. A reader loads the current generation and holds it for the whole search, so it never observes a half-published index; the displaced generation is freed when the last reader's `Arc` drops. No reader pins, no deferred-destroy queue, no grace period. See [14. Concurrency + Publication Model](../14_concurrency/00_purpose.md).

**Execution engine.** Layer L4 of the architecture. The implementation of execution strategies (ANN, attractor, graph, VSA algebra) selected by the planner.

**Forgetting curve.** The exponential decay of memory retention over time, named for [Hermann Ebbinghaus's 1885 work](https://en.wikipedia.org/wiki/Forgetting_curve). The functional form Brain uses for salience decay.

**Glommio.** The Rust thread-per-core async runtime Brain uses. From DataDog. Built on `io_uring`. Linux-only. See [Glommio](https://github.com/DataDog/glommio).

**HNSW (Hierarchical Navigable Small World).** The approximate-nearest-neighbor algorithm Brain uses for vector search. Multi-layer graph; greedy descent for queries. A shard carries five independent HNSW corpora — memory, entity, statement, HyPE question, statement question — each with its own parameters. The index holds its own copy of each vector rather than referencing the arena. Introduced in [Malkov & Yashunin's 2016/2018 paper](https://arxiv.org/abs/1603.09320).

**Hot path.** The code path executed for an in-flight client request. Optimized for latency and zero allocations. Distinguished from background work, which is allowed to be slower.

**HyPE (Hypothetical Prompt Embeddings).** The questions a memory answers, proposed by the same compose call that derives its assertions (no extra model call): at most three per memory, each citing the source span that answers it. Each question is a generated-question search document of its memory, lexically indexed, and its embedding (the space's read embedder, reduced and quantized at the statement-vector width) is stored in the memory's space generation keyed back to the memory. RECALL matches the cue against the resident question vectors in the answered-question lane, so a question-shaped cue reaches a statement-shaped memory that shares no word with it. The derivation record carries the questions and their vectors, so WAL replay rebuilds them; a hard FORGET erases them with the memory's other derived documents.

**Idempotency horizon.** The time window during which a `request_id` is retained for deduplication. Default 24 hours across all operations (`ENCODE`, `FORGET`, and the typed-graph entity / statement / relation creates and queries). Retries within the horizon are deduplicated; retries beyond it may be treated as new operations.

**`io_uring`.** The modern Linux async I/O interface, kernel 5.1+. Brain uses io_uring for both wire-protocol I/O and storage I/O. See [liburing](https://github.com/axboe/liburing).

**LSN (Log Sequence Number).** A per-shard monotonic identifier for WAL records. Used for replay ordering, idempotency, subscription resumption, and checkpoint advancement.

**Memory.** A single stored unit: vector + metadata + edges. The unit of storage in Brain. Identified by `MemoryId`.

**Memory ID (`memory_id`).** The public identifier of a memory. 128 bits encoding shard_id (16 bits), slot_id (48 bits), version (32 bits), reserved (32 bits). Opaque to clients.

**Memory kind.** One of `Episodic`, `Semantic`, or `Consolidated` — a closed set of three. It sets the salience half-life: 30 days, 365 days, 90 days respectively. Only `ENCODE_VECTOR_DIRECT` lets a caller name a kind; plain `ENCODE` always writes Episodic, and `Consolidated` has no caller-reachable path at all.

**Metadata store.** The redb-backed B-tree holding non-vector memory data: salience, session, timestamps, edge lists, sessions. Per-shard. See [10. Metadata + Graph Store](../10_metadata/00_purpose.md).

**Model fingerprint.** A 16-byte BLAKE3-derived identifier for an embedding model. Tagged on every memory; used to detect cross-model query attempts.

**Namespace.** The tenant boundary — an organization, product, or environment. Resolved from the API key at AUTH and interned to a `NamespaceId` (`u32`). A hard wall: nothing, including `act_as`, reads or writes across it.

**Page cache.** The Linux kernel's filesystem-backed cache. Brain's arena lives in the page cache via mmap; the OS handles working-set vs cold-set transitions automatically.

**Planner.** Layer L3 of the architecture. The pure function from `(operation, query, stats)` to `execution plan`. Selects strategies; doesn't execute.

**Plan (verb / noun).** Verb: the cognitive primitive of searching for a path from start to goal. Noun: the result of `PLAN`, a sequence of memory references.

**Recall (verb / noun).** Verb: the cognitive primitive of retrieving memories similar to a cue. Noun: the result, a list of memories with scores.

**Reclaimed.** A memory's terminal lifecycle state: its grace window has passed and the reclamation worker has deleted its row and its content. The slot id is retired rather than recycled, so the handle resolves to nothing rather than to a later occupant.

**redb.** The Rust embedded ACID key-value store Brain uses for metadata. Copy-on-write B-trees; pure Rust. See [redb](https://github.com/cberner/redb).

**Reflink.** Block-level copy-on-write between files. Supported on btrfs and xfs (with `mkfs.xfs -m reflink=1`). Used for instant snapshots.

**Request ID (`request_id`).** A 16-byte client-supplied identifier for idempotency. Required on `ENCODE` and `FORGET`. UUIDv7 recommended.

**Reservation.** The third synchronous phase of a write, between embedding and persistence: the writer claims the ids the write will occupy — the slot and the LSN range — before anything is persisted under them. Every id field then travels inside the write phase rather than being allocated mid-commit, so a failed write releases a reservation instead of leaving a half-named row behind.

**rkyv.** The serialization framework Brain uses for internal on-disk storage: redb values, WAL records, arena slots. Wire payloads use CBOR instead (see [04](../04_wire_protocol/00_purpose.md)). rkyv supports zero-copy access, but **Brain's read paths do not use it** — a metadata read deserializes the stored bytes into an owned value. Do not plan around a redb read being free. See [rkyv](https://github.com/rkyv/rkyv).

**Salience.** A numeric score in [0, 1] representing how important a memory is. Drives decay and consolidation; influences ranking in `RECALL`. Updated on access; decayed by background workers.

**Semantic memory.** A memory of `kind = Semantic`, with a 365-day salience half-life. Stable knowledge rather than a single observation. Reachable only through `ENCODE_VECTOR_DIRECT`, which carries a `kind` field and a client-supplied vector; **nothing promotes an episodic memory to semantic** — there is no reclassification path.

**Session.** A grouping of memories within a space — a conversation, a run, a task. **Soft grouping, never an isolation boundary**: that is the space's job. Used as an optional filter on `RECALL`. Each memory belongs to exactly one session; the default session is `session_id = 0`.

**Session ID (`session_id`).** A 64-bit integer, space-scoped, identifying a session. **Chosen by the client**, opaque to Brain — there is no server-side allocator and no name→id resolution.

**Shard.** A unit of horizontal scaling. One space's data lives in exactly one shard. Identified by 16-bit runtime `shard_id` (in MemoryIds) and a stable UUIDv7 `shard_uuid` (in storage). See [16. Sharding](../16_sharding/00_purpose.md).

**Shard ID (`shard_id`).** Two senses depending on context:
- **Wire/MemoryId sense:** 16-bit runtime identifier mapping to a shard.
- **Storage sense:** UUIDv7 identifying a shard persistently across cluster reorganizations.

**Slot.** A fixed-size cell in the arena holding one vector and its flags. Identified by `slot_id`.

**Slot ID (`slot_id`).** 48-bit internal handle for a slot. Always paired with `version` when used to identify a memory externally.

**Snapshot.** A point-in-time copy of an arena, WAL, and metadata, suitable for backup or replication. Created via reflink (where supported) or full file copy.

**Space.** The isolation unit inside a namespace — one end-user, or one purpose. A hard wall: no read or write crosses it. Selected per request by the `act_as` slot, or bound to the connection's API key.

**Space ID (`space_id`).** The 16-byte storage id of a space, derived in two UUIDv5 steps that fold the namespace into the seed: `UUIDv5(UUIDv5(BRAIN_ROOT_NAMESPACE_UUID, namespace), space_string)`. The same space string under two namespaces therefore resolves to disjoint ids, so isolation holds at the id level and not only at the row-scope prefix. The derivation is one-way and **frozen** — pinned by a golden test, because changing the root UUID or the folding order re-keys every space in every deployment — and non-invertible, so the `spaces` registry row is the only place the original string survives. Used as the routing key for sharding: `shard_id = BLAKE3(space_id) % shard_count`.

**SIMD.** Brain vectorises one kernel and no more: the L2-norm and cosine used by the brute-force semantic retrieval lane, over 8-wide `f32` lanes via the portable `wide` crate (384 dimensions divide evenly into 48 full lanes). The HNSW distance kernel is a plain scalar loop. There are no hand-written intrinsics and no runtime CPU-feature detection, so no deployment gets a different kernel than another.

**Stage.** One async derivation step of a write: `AutoEdge`, `TemporalEdge`, or `Extractor`. Each reports a `StageOutcome` — `Ok`, `Empty` (ran, found nothing), or `Failed` (could not run) — through a `StageCompleted` subscription event and the encode trace.

**Stream ID (`stream_id`).** 32-bit identifier for a logical request/response stream within a connection, client-allocated and enforced by the server: a connection-level opcode (`HELLO`, `AUTH`, `PING`, `PONG`, `BYE`, …) must ride on `stream_id = 0`, and a client-initiated op stream must be odd and non-zero. A frame that breaks either rule is refused with `BadFrame`. `ERROR` is exempt — the server emits it either on `stream_id = 0` for a handshake failure or on the offending op's stream.

**Tokenizer.** The component that converts text to a sequence of token IDs for the embedding model. Brain uses HuggingFace [`tokenizers`](https://github.com/huggingface/tokenizers) with the BERT WordPiece vocab.

**Tombstone.** A marker indicating a memory has been forgotten but not yet reclaimed. Hidden from queries; a soft forget stays recoverable for the whole grace window.

**Transaction (`txn`).** A grouping of multiple operations that commit atomically. Identified by `txn_id`. Supports rollback before commit. See [05. Operations](../05_operations/00_purpose.md) §Transactions.

**Transparent Huge Pages (THP).** Linux kernel feature for using 2 MiB pages instead of 4 KiB pages, reducing TLB pressure. **Does NOT apply to Brain's arena** because THP doesn't work on regular file-backed mmaps (only anonymous and tmpfs/shmem).

**UUID v7.** A time-ordered UUID format from [RFC 9562](https://datatracker.ietf.org/doc/rfc9562/). Brain uses UUIDv7 for `request_id`, entity ids minted by the resolver, and shard storage UUIDs. **Not for `space_id`**, which is a UUIDv5 derived from the namespace and the space string — see *Space ID*.

**Vector.** A 384-dim array of `f32` produced by the embedding model. L2-normalized. Its durable home is the metadata store; the arena holds a parallel at-rest copy.

**Vector arena.** See *Arena*.

**Version (slot version).** A 32-bit monotonic counter on a slot. Increments on each reuse after `FORGET`. Lets external `MemoryId` references detect that the slot's content has changed.

**VSA (Vector Symbolic Architecture).** A family of techniques for representing structured information in high-dimensional vectors, using algebraic operations like bind, bundle and unbind. Brain uses it in two separate spaces. Centroid bundling runs in the 384-dim embedding space, so its result is directly comparable against stored memory vectors. The HRR algebra — bind, bundle, unbind — runs at **512 dimensions** and backs the analogical-fit pass `REASON` applies to its evidence triples. That pass is a **bounded re-rank**: it reorders and tags steps, and surfaces no candidate of its own. Its codebook is built fresh per call from a fixed seed, so repeated reasoning over an unchanged corpus is reproducible.

**WAL (Write-Ahead Log).** Per-shard append-only log of state mutations. The durability barrier for `ENCODE` and `FORGET`. Source of truth for crash recovery. See [08. Storage: Arena & WAL](../08_storage/00_purpose.md).

**Working set.** The set of memories currently resident in the page cache. Determined by access patterns. Brain's mmap-based design lets the OS manage the working set automatically.

---

*Continue to [02. Data Model](../02_data_model/00_purpose.md) for the four record types this architecture stores.*
