# 01.04 The Architectural Layers

Brain is a single Rust binary that exposes a binary protocol over TCP. Internally, it is organized into seven layers. Each layer has a defined interface to the layers above and below; cross-layer access is explicitly forbidden.

This file presents the layers in summary, with cross-references to the detail specs that fully document each one. Each section here should be enough to understand the layer's role, responsibilities, and key dependencies — but not its byte-level details.

## The full diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                            CLIENTS                                   │
│   Client (any language; speaks the wire protocol directly)          │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
                           Custom binary protocol over TCP
                           CBOR (structured), little-endian f32 (vectors)
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│  L1 │ CONNECTION LAYER  (glommio, thread-per-core, io_uring)         │
│     │   • One runtime per CPU core, no work-stealing                  │
│     │   • Each core owns its connections + its slice of agent state   │
│     │   • Auth, session establishment, frame parsing                  │
│     │   • Backpressure and flow control                               │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│  L2 │ EMBEDDING LAYER  (one configured OpenAI-compatible endpoint)    │
│     │   • Request shaping, batching, the row contract                  │
│     │   • 1024 lanes, L2-normalised before storage                     │
│     │   • LRU cue cache keyed on text hash + retrieval role            │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│  L3 │ QUERY PLANNER                                                   │
│     │   • Pure function: (op, query, stats) → execution plan          │
│     │   • Strategy selection: schemaless | retrieval (default)     │
│     │   • Plan caching for repeated query shapes                      │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│  L4 │ EXECUTION ENGINE                                                │
│     │   ┌─────────┐ ┌─────────┐ ┌────────┐ ┌──────────────┐          │
│     │   │ ANN     │ │ Lexical │ │ Graph  │ │ VSA algebra  │          │
│     │   │ (HNSW)  │ │(tantivy)│ │ walk   │ │ (bind/bundle)│          │
│     │   └─────────┘ └─────────┘ └────────┘ └──────────────┘          │
│     │   Lock-free read path. Single-writer-per-shard discipline.     │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│  L5 │ STORAGE LAYER                                                   │
│     │   ┌──────────────┐  ┌────────────────┐  ┌─────────────────┐   │
│     │   │ Vector Arena │  │ Episodic WAL   │  │ Metadata + Graph│   │
│     │   │ mmap'd f32   │  │ append-only    │  │ redb (B-tree)   │   │
│     │   └──────────────┘  └────────────────┘  └─────────────────┘   │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│  L6 │ BACKGROUND WORKERS                                              │
│     │   • Decay, consolidation, index maintenance, snapshot           │
│     │   • On dedicated cores, never on request-serving cores         │
└──────────────────────────────────┬──────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────┐
│  L7 │ SHARDING + CLUSTERING                                           │
│     │   • Hash(space_id) → shard. Per-shard isolation.               │
│     │   • Stateless router for cross-node queries.                   │
│     │   • Horizontal scaling = add nodes, rebalance shards.          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## L1: Connection Layer

**Implemented on:** [Glommio](https://github.com/DataDog/glommio).

**Detail spec:** This document, [`02_background.md`](02_background.md) §6 covers the runtime choice. The connection layer's specifics are in [04. Wire Protocol](../04_wire_protocol/00_purpose.md).

### Responsibilities

- TCP accept loop on the address `[server] listen_addr` names. It is **required** — there is no default port, so a config that omits it does not start. The shipped configurations bind `127.0.0.1:9090` for development and `0.0.0.0:8080` in the container.
- Optional TLS termination via [rustls](https://github.com/rustls/rustls).
- Connection establishment: protocol version check, authentication, namespace selection. Token authentication is the only method the server advertises.
- Frame parsing (binary-protocol; 32-byte header, CBOR-decoded bodies).
- Dispatch into the embedding layer or the planner depending on opcode.
- Backpressure: when downstream queues fill, the read loop awaits, the TCP window narrows, and the client experiences flow control end-to-end with no application-level signaling.

### Key design choice: thread-per-core, no work-stealing

Each CPU core runs an independent Glommio executor. There is no shared scheduling state and no work-stealing. A new TCP connection is bound to the core that accepted it and stays there for its lifetime, unless explicitly migrated.

This is the most consequential architectural decision for tail latency. It means:

- No cross-core synchronization on the request path.
- State that's owned by core 5 stays in core 5's L1/L2 cache.
- Adding cores scales linearly until you hit memory bandwidth (typically ~64 cores per node before NUMA pain).
- Scheduling is predictable: a connection's work happens on its assigned core, never elsewhere.

### Latency contribution

Approximately 1–2 µs per request on the warm path (frame parse + dispatch + frame build). This is below the noise floor of every other layer.

### Per-shard affinity

A shard is owned by one **executor**, not by one core. The executor is `Placement::Unbound` — the OS schedules it on whatever core is free, and no configuration key asks for a pinned shard. There is no CPU-pinning path and no NUMA affinity anywhere in the engine. What thread-per-core buys here is that a shard's state never migrates between executors, not that it sits on a fixed core.

Within the connection layer, when a frame arrives, it is routed to the executor that owns the target shard. This may not be the executor that received the connection; if it isn't, the frame is forwarded over a single-producer, single-consumer queue. Brain accepts this one cross-executor hop because:

- It's the only cross-executor handoff on the request path.
- It happens at the front of the request, before any expensive work.
- It's a single atomic write plus a wakeup, with no shared data structures.

The alternative — routing connections to shard-owning executors at accept time — requires the client to know the shard layout, which complicates the protocol.

---

## L2: Embedding Layer

**Implemented on:** one OpenAI-compatible embeddings endpoint, declared in `[embedder]` and reached over HTTP. The protocol, not the vendor: OpenAI, a forwarding or rate-limiting proxy, a gateway, vLLM and Ollama all answer it.

**Model:** the endpoint's. The shipped configurations name `text-embedding-3-small` at 1024 lanes; what this engine fixes is the width, the normalization, and the vector space a deployment is bound to.

**Detail spec:** [07. Embedding Layer](../07_embedding/00_purpose.md).

### Responsibilities

- Shaping the request — the model id, the inputs whole, the width asked for, and base64 rows.
- Holding the answer to a contract: 1024 lanes, every lane finite, a magnitude an embedding can have.
- L2 normalization of every row before it is stored (so cosine similarity becomes dot product).
- LRU caching keyed on a hash of the input text and its retrieval role — repeated cues skip the endpoint, and its bill, entirely.
- Binding the deployment to the vector space the endpoint's own rows measure into, on first boot, and refusing a boot against any other.

### Why this layer exists

Brain owns embedding by owning the endpoint. We argued in [`01_problem.md`](01_problem.md) §4.2 that Brain should take text, not pre-computed vectors, because embedding ownership is what enables:

- **Deduplication** by content hash, before the embed — which also means a duplicate write costs no tokens.
- **Automatic re-embedding** when the model is upgraded, since the server holds the text.
- **Caching** keyed on text rather than on caller-computed hashes.
- **Per-deployment model lock-in** — operators choose the endpoint, agents don't, and the arena enforces the choice.

The cost is that writes depend on a service Brain does not run: every write is a billed call that waits for a round trip before its ack, a provider fault is a write failure with no fallback, and every memory's text leaves the deployment unless `base_url` names a host inside it. Brain accepts this; [07.00](../07_embedding/00_purpose.md) §4.6 is the full account.

### Latency contribution

This layer dominates request latency, and what dominates it is a network round trip rather than compute. No model runs in this process on an embed's behalf.

One startup probe against the shipped configuration's endpoint measured **538 ms**. That is one path at one moment, not a contract; the figure is a property of the endpoint and the egress between.

The figures below are **engineering estimates, not measurements** — no percentile of this layer has been measured:

- Cache hit: a hashmap lookup, effectively free.
- Cache miss: the round trip, plus a billed call.

In a workload with high cue diversity (most cues are distinct), embedding is expected to dominate request latency — and the bill.

---

## L3: Query Planner

**Detail spec:** [12. Query Optimizer](../12_query_optimizer/00_purpose.md).

### Responsibilities

The query planner is a **pure function** from `(operation, query parameters, current shard statistics) → execution plan`. The plan is a typed Rust enum, not a string; there is no SQL-like text parsing.

For `RECALL`, the planner chooses among:

- **Retrieval** (default) — runs ANN, lexical (tantivy), and memory-edge graph retrievers in parallel and fuses ranks via RRF.
- **Schemaless** — pure ANN over the memory HNSW, no fusion. Selected automatically when the request carries a `txn_id`: read-your-writes requires the per-txn buffer overlay, which the lexical and graph retrievers (working off committed indexes) cannot see. Not selectable from the wire — RECALL is one verb. A shard with an unwired retriever refuses to spawn, so the planner never picks substrate as a degraded fallback at query time.

For `PLAN`, the planner chooses among A* and MCTS. For `REASON`, the planner constructs an inference DAG.

### Strategy selection inputs

The planner sees:

- The operation type (`RECALL`, `PLAN`, etc.).
- The query parameters (cue, filters, top_k, budget, hints).
- Current shard statistics (memory count, salience distribution, recent load).

It does not see the actual data; the plan is structural, not value-dependent.

### Planning is not cached

**Every query is planned from scratch.** There is no plan cache: no keyed store of plans by query shape, nothing to warm, nothing to invalidate. Planning is a pure function of the routing decision and the request, so two identical requests against identical statistics produce identical plans without one being remembered.

What the plan does carry is an `estimated_cost_ms`, surfaced through `EXPLAIN`. It is a **diagnostic, not admission control**: nothing degrades a plan to fewer retrievers or a narrower pool on the strength of its own estimate. A query the planner expects to be slow is planned and run as asked.

### What the planner is not

The planner does not execute the plan. It produces the plan and hands it off to the execution engine. Keeping these separated lets us evolve them independently — the planner gets smarter without changing the executor's interface.

---

## L4: Execution Engine

**Detail spec:** [12. Query Optimizer](../12_query_optimizer/00_purpose.md) §3 onward.

### Responsibilities

The execution engine consists of four parallel implementations, one per execution strategy:

#### Vector executor

Wraps the HNSW index. The hot loop is a dot product against each candidate vector — a plain scalar loop over the 1024 lanes; only the brute-force retrieval lane uses explicit 8-wide SIMD. Reads are lock-free because the index is never mutated in place beneath them: a flush builds a whole new generation and publishes it atomically behind an [`ArcSwap`](https://github.com/vorner/arc-swap), so a reader loads one generation and searches it to completion. Writes are funneled through a single writer per shard.

The vector executor is Brain's vector arm of every `RECALL` — it always contributes to the retrieval fusion, and is the sole contributor for the transactional substrate path (the only case where the lexical and graph retrievers are skipped). See [09. Indexing](../09_indexing/00_purpose.md).

#### Lexical executor

Wraps the tantivy text index. Returns BM25-ranked memory ids for the cue's tokenized form. One of the three retrievers fused by the retrieval path.

#### Graph executor

Traverses the typed-edge graph in `redb`-backed metadata storage. Used during `PLAN`, `REASON`, and as the third RECALL retriever (memory-edge graph walks; entity-anchored graph traversal when a schema is declared).

#### VSA algebra

Implements bind, bundle, and unbind operations from Vector Symbolic Architectures. Used during `REASON` to manipulate compositional representations.

### Allocation discipline on the hot path

Keeping allocation off the hot path matters for tail latency — allocation jitter is a common cause of tail-latency spikes in async services. What Brain actually does about it is a set of local habits, **not a per-core buffer pool**: there is no pre-warmed scratch arena per core, and nothing guarantees zero allocations after startup.

The discipline that does hold:

- `SmallVec` and similar stack-allocating structures for short collections — a statement's inline evidence list is capped at eight for exactly this reason.
- Sizing a collection up front where the length is known before the loop, rather than growing it.
- Ids reserved before the write phase begins, so nothing is allocated mid-commit.

This is a goal held by review, not an invariant enforced by the type system or by a test.

### The single-writer-per-shard discipline

Within a shard, all writes (ENCODE, FORGET, salience updates, edge additions) happen on the shard's own core, on its own Glommio executor. That is what removes write-write contention and the need for locks on most data structures: the shard's thread is the only mutator of the shard's state.

The discipline is structural rather than a queue. A shard dispatches requests concurrently — each one is detached onto the local executor with `spawn_local`, under a permit bound derived from the WAL group-commit batch — so reads and the waiting parts of writes overlap, and a shard is not idle while one request is in an fsync. Writes nonetheless serialize against each other, because a redb write transaction contains no `await` and is therefore atomic on a single-threaded executor. No lock enforces it; the absence of a yield point does.

Readers run concurrently with each other and with a write, and they need no coordination with the writer at all: the writer publishes a new generation rather than editing the one readers hold. The displaced generation's memory is returned when the last reader's `Arc` drops — exactly, by refcount, with no reclamation protocol, no reader pins and no grace period to wait out.

Deletion follows the same shape. A forgotten memory's node **stays in the graph** and is filtered out at search time against a tombstone bitmap, so nothing is freed per node; the space comes back only when the generation is next replaced.

Normative text, including the permit derivation and the yield-point rules the serialization depends on: [14. Concurrency](../14_concurrency/00_purpose.md).

---

## L5: Storage Layer

**Detail specs:** [08. Storage: Arena & WAL](../08_storage/00_purpose.md) and [10. Metadata + Graph Store](../10_metadata/00_purpose.md).

### Three coordinated stores per shard

#### Vector arena

A memory-mapped flat file (`mmap` with `MAP_SHARED`), one slot per memory at fixed alignment. A slot read is a cast over the mapped bytes rather than a parse. In production the arena is read exactly once per restart, to rebuild the vector index: the live write path never writes it, and a memory's write-time vector lives in the metadata store, which is its durable home.

Slot size for our 1024-lane `f32` vectors is 4160 bytes (4096 vector + 64 metadata), 64-byte aligned, behind a 4096-byte file header.

The arena is a **boot-time image, not a live mirror**. Exactly one path puts a vector into a slot: WAL replay during recovery. A live `ENCODE` writes no vector into the arena — the write-time vector's durable home is the `memory_vectors` table in redb. So the arena is authoritative for the set of memories that were durable at the last start, and stale for everything written since. Any consumer that needs the complete live set — the HNSW maintenance worker, the admin index-rebuild route — reads redb; only boot recovery's own rebuild may read the arena, because at that instant the arena is the freshly-replayed image of every durable memory. The one live mutation is in the other direction: a hard `FORGET` zeroes the slot at rest once its write commits, guarded by a slot-version check so a slot already reclaimed by a newer memory is left alone.

#### Episodic WAL

An append-only log of every state-mutating operation. Durability is `write_at` followed by `fdatasync`, both through `io_uring` on the shard's own executor — the WAL uses a buffered file and **not** `O_DIRECT`, and not `pwritev2(RWF_DSYNC)`, which the typed file API does not expose. Group commit batches concurrent appends into one flush. Per-shard WAL means group commits are localized; no cross-shard fsync coupling. A failed flush is sticky for the process lifetime: every pending and subsequent append fails until the shard restarts.

The WAL is the source of truth for crash recovery. Every other store (arena, metadata) can be reconstructed from the WAL.

#### Metadata + graph

[redb](https://github.com/cberner/redb), a "simple, portable, high-performance, ACID, embedded key-value store" with copy-on-write B-trees. Holds salience, session, timestamps, edge lists.

redb gives us:

- ACID transactions for the metadata side of operations.
- Copy-on-write B-trees, so readers see consistent snapshots without locking.
- Pure Rust, no C dependency.

### Coordination between stores

The stores are coordinated through the WAL. The sequence on `ENCODE`:

1. Reserve a fresh `MemoryId` from the shard's monotonic slot counter. Nothing is written yet; an id that is never committed is simply skipped.
2. Write the WAL record(s) describing the encode (slot_id, vector, metadata) and fsync them via group commit.
3. Insert the vector into the memory HNSW. This runs before the redb transaction opens, so a failed insert abandons the encode before any metadata commits.
4. Open **one** redb write transaction, apply every phase of the write into it (the memory row, its text, its vector), and stamp the idempotency row inside the same transaction.
5. Commit that transaction.
6. Publish the resulting events and advance the shard's committed watermark.

**The ack barrier is step 5, not step 2.** The WAL fsync is an earlier barrier that makes the record recoverable; the client's acknowledgement is released after the redb commit, so a caller holding an ack is guaranteed the memory row, its text and its vector are durably queryable — not merely replayable. Because the phase applies and the idempotency stamp share one transaction, "applied but not stamped" is unreachable: either both commit or neither.

A reader that sees the new memory_id sees all of: the vector in redb, the metadata in redb, the edges in the graph. If the WAL record is durable, recovery can reconstruct everything else; if it isn't durable, the operation is treated as never having happened.

### Storage-layer latency

The storage layer is fast on the warm path:

- WAL group commit: ~50–500 µs (dominated by NVMe fsync latency).
- Arena slot read: ~50 ns (page cache hit) to ~10–100 µs (page cache miss, NVMe read) — paid during recovery and by the boot rebuild, not by a live `ENCODE`.
- Arena slot write: <1 µs (memcpy into mmap'd region) — paid once per record by WAL replay.
- Metadata read: <10 µs (redb point lookup, copy-on-write B-tree).
- Metadata write: 5–20 µs (redb transaction). The write-time vector lands here, so this is the per-encode vector-persistence cost.

For a typical `RECALL`, the storage layer contributes ~5–50 µs total — well below the 5–10 ms embedding cost.

---

## L6: Background Workers

**Detail spec:** [15. Background Workers](../15_background_workers/00_purpose.md).

### Four classes of background work

All running on cores reserved away from the request-serving pool.

#### Decay worker

Periodically scans memories and lowers their salience according to the [Ebbinghaus forgetting curve](https://en.wikipedia.org/wiki/Forgetting_curve). The new value is recomputed as a closed form from the memory's immutable initial salience and creation time, so the pass is idempotent and restart-safe. It clamps at a floor and **removes nothing** — no threshold makes a memory eligible for deletion.

#### Consolidation worker

Periodically compresses similar episodic memories into semantic summaries — the "sleep" analogue from cognitive science. Unlike decay, consolidation creates new memories. The agent observes its memory becoming more abstract over time as repeated experiences are summarized into general patterns.

#### Index maintenance worker

Rebuilds parts of the HNSW index when the topology degrades. ANN indexes get worse over time as nodes are added and (especially) removed; periodic maintenance keeps recall quality high. Heuristics for when to rebuild are in [09. Indexing](../09_indexing/00_purpose.md).

#### Snapshot worker

Takes consistent backups via reflink-based file copies (where available) and metadata snapshots. Snapshots are the basis for cold backup, replication, and disaster recovery.

### Why these are background

These operations are intentionally low-priority. They can be paused entirely under load. A Brain server under heavy request load may defer its decay sweep for hours; this is acceptable because decay is a slow process anyway.

The discipline: foreground (request-serving) cores never call into background workers, and background workers only access shard state via well-defined snapshot reads (no live writes that could race with the foreground writer).

---

## L7: Sharding

**Detail spec:** [16. Sharding](../16_sharding/00_purpose.md).

### Shard model

Horizontal scaling is shard-based. Each space's memory is owned by exactly one shard, identified by `hash(space_id) % shard_count`. Within a shard, all the space's data — vectors, metadata, edges, WAL — is colocated.

Shards are the unit of:

- Storage placement (one shard's arena and WAL live together on one node).
- Concurrency isolation (a shard's writer task is separate from every other shard).
- Load balancing (when shards are rebalanced across nodes, all of their state moves together).

### Cluster topology

**This layer is single-node today.** A deployment is one process serving all its own shards: there is no second node, no router in front of it, no followers and no failover. What follows describes the shape a multi-node layer would take, and a caller must not plan around it.

A cluster would be a set of nodes plus a stateless router. The router would accept client connections and forward each to the node hosting the target shard, holding no state beyond the current shard-to-node mapping.

Nodes do not communicate with each other on the request path. Each node serves its assigned shards independently. This is a deliberate constraint: it keeps the per-request critical path short and avoids cross-node coordination overhead.

### Rebalancing

Moving a shard from one node to another (during scale-out, scale-in, or load balancing) is a background operation. It involves:

1. Snapshotting the source shard.
2. Streaming the snapshot to the destination.
3. Catching up via WAL replay.
4. Switching the routing table.
5. Acknowledging the cutover.

Specified in [16. Sharding](../16_sharding/00_purpose.md).

### What's deferred

**Replication** is intentionally deferred from v1. The first version assumes a single replica per shard; loss of a node means loss of its spaces until restored from snapshot. Replication is slated for a future revision.

**Cross-region active-active** is out of scope. The architecture supports cross-region disaster recovery via snapshot replication, but not active-active across regions.

---

## Inter-layer communication

A few rules govern how layers interact:

1. **Strictly downward calls.** Layer L_n calls only into L_(n+1) and below. L_4 doesn't call back up into L_3.
2. **No skipping.** L_2 doesn't call directly into L_5; it goes through the planner.
3. **Async boundaries.** Each layer's interface is async. Layers below may yield (await) to the runtime; the layer above is unaware of the suspension.
4. **No shared mutable state across layers.** Mutable state (for example, the salience update queue) is owned by exactly one layer; other layers communicate via channels or read-only references.
5. **Errors propagate up.** A failure in L_5 (storage error) becomes an error result in L_4, propagated through L_3 and L_2 unchanged, surfaced to the client by L_1.

These rules are enforced socially (code review) rather than by the compiler. The compiler enforces module boundaries; the rules add semantic discipline on top.

---

## What's not a layer

Three things conspicuously absent from the layer diagram:

**Authentication and authorization.** These cut across layers — auth is established at L_1, but every layer respects the authenticated `space_id`. They're documented in [17. Observability](../17_observability/00_purpose.md).

**Observability (metrics, tracing, logs).** Every layer emits its own observability data; there's no central observability layer. Conventions are in [17. Observability](../17_observability/00_purpose.md).

**Configuration.** Every layer reads from the same configuration system (`figment`-based) at startup. Configuration changes typically require a restart; live reconfiguration is out of scope for v1.

---

*Continue to [`05_hardware_and_targets.md`](05_hardware_and_targets.md) for the hardware envelope.*
