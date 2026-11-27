# 01.03 The Five Cognitive Primitives

Every interaction between an agent and Brain is one of five **cognitive primitives**, plus a small set of supporting operations. These map roughly onto operations a brain performs, though we make no biological claim — the names are evocative shorthand for well-defined operations.

The primitives are introduced briefly here, with their conceptual shape and basic latency expectations. Their exact semantics, parameters, and edge cases are specified in [05. Operations](../05_operations/00_purpose.md).

The five primitives:

1. [`ENCODE`](#1-encode) — store a memory.
2. [`RECALL`](#2-recall) — retrieve memories similar to a cue.
3. [`PLAN`](#3-plan) — search for a path through memory from start to goal.
4. [`REASON`](#4-reason) — explain an observation in terms of stored memories.
5. [`FORGET`](#5-forget) — remove a memory.

The supporting operations:

6. [Connection management](#6-supporting-operations-connection) — `HELLO`, `WELCOME`, `AUTH`, `PING`, `BYE`.
7. [Subscription](#7-subscribe) — push notifications for memory events.
8. [Transactional grouping](#8-transactional-grouping) — `TXN_BEGIN`, `TXN_COMMIT`, `TXN_ABORT`.
9. [Admin operations](#9-admin-operations) — snapshot, restore, integrity check, stats.

---

## 1. ENCODE

**Form:** `ENCODE(text, session, salience_hint?, request_id) → memory_id`

The agent commits a piece of content to memory.

### 1.1 What Brain does

1. Tokenizes the text and runs the embedding model to produce a 384-dim `f32` vector.
2. L2-normalizes the vector (so cosine similarity is the same as dot product).
3. Reserves a fresh `memory_id` from the shard's monotonic slot counter. Reserving writes nothing; an id whose write never commits is simply skipped.
4. Writes a WAL record and group-commits it — the recoverability barrier.
5. Inserts the vector into the HNSW index.
6. Stores the memory row, its text, its vector and the idempotency stamp in one redb transaction, and commits — the acknowledgement barrier.
7. Returns the `memory_id`.

The vector's durable home on this path is redb, not the vector arena; see [`04_layers.md`](04_layers.md) §L5 for why the arena is a boot-time image rather than a live mirror.

### 1.2 Idempotency

The `request_id` is a client-supplied 16-byte identifier (UUIDv7 recommended) used for idempotency. Retrying an `ENCODE` with the same `request_id` is a no-op: the server returns the existing `memory_id` without re-encoding.

The idempotency horizon is **24 hours**, and it is a constant rather than a knob — one window for every operation, substrate and typed-graph alike. The write path stamps that TTL on every row; what an operator can tune is `workers.idempotency_cleanup_interval_sec`, how often expired rows are swept, not how long a row is honoured. Retries delayed beyond the horizon may be treated as new operations. The record is durable: the idempotency row commits in the same transaction as the write it describes, so a restart between the two is unreachable and a replay after it still returns the original response. A small in-memory cache fronts the table to keep same-shard replays cheap; a miss there falls through to the durable row. Bulk eviction of expired rows is a background worker's job. See [08. Storage: Arena & WAL](../08_storage/00_purpose.md) §4.4.2 for the deduplication mechanism.

### 1.3 Salience hint

The optional `salience_hint` lets the agent signal importance. It's a number in [-1, +1]; positive values raise initial salience, negative values lower it. The actual initial salience is computed from a combination of the hint, the embedding's surprise (distance from the centroid of recent memories), and configured constants. See [02. Data Model](../02_data_model/00_purpose.md) §6 for the formula.

### 1.4 Latency

`ENCODE` is the only primitive that mutates persistent state on the hot path. Latency budget:

- Embedding inference: 5–10 ms (CPU), <1 ms (GPU, batched).
- WAL append (group-committed): 0.05–0.5 ms.
- Slot-id reservation: <0.001 ms (one atomic bump; no I/O).
- HNSW insert: 0.1–1 ms (scales with `log(N)`).
- Metadata write: 0.005–0.02 ms — the memory row, its text and its vector, in one transaction.

Total p50: ~12 ms (CPU), ~3 ms (GPU). p99: ~25 ms (CPU), ~8 ms (GPU). Embedding dominates; everything else is in the noise.

### 1.5 Position in the architecture

`ENCODE` is the **only** primitive that takes the write path through the storage layer. All other primitives are reads (or, in the case of `RECALL`, read-mostly: salience updates are an asynchronous side effect that doesn't block the response).

This is intentional: by concentrating mutations into one well-defined primitive, the read path can be lock-free and Brain can scale reads independently from writes.

---

## 2. RECALL

**Form:** `RECALL(cue_text, session?, top_k, confidence?, age_bound?, filters?) → [(memory_id, content, score, metadata)]`

The agent asks for memories relevant to a cue.

### 2.1 What Brain does

1. Embeds the cue text.
2. Asks the planner which strategy to use:
   - **Retrieval** (default) — ANN + lexical + memory-edge graph fused via RRF.
   - **Schemaless** — fast vector-only similarity.
3. Executes the strategy.
4. Filters by session, age, kind, and other criteria.
5. Computes confidence scores.
6. Returns the top-k results, ranked.
7. Asynchronously updates salience for accessed memories (fire-and-forget).

### 2.2 Strategy selection

The planner's strategy choice is invisible to the client. The agent says "recall things similar to this cue"; Brain decides which path to run. This is the SQL-like abstraction: declarative query, the planner picks the algorithm.

For RECALL specifically there are exactly two paths and one selection rule: a request carrying a `txn_id` runs Brain path so read-your-writes works against the per-txn buffer overlay; every other request runs the retrieval path (semantic + lexical + memory-edge graph, fused via RRF). The selection is server-side; no wire field controls it.

### 2.3 Confidence calibration

Raw similarity scores from HNSW are uncalibrated — a 0.85 cosine similarity could be "highly confident" or "barely above noise" depending on the score distribution for this query. Brain calibrates these into a `confidence` value in [0, 1] using the local neighborhood's score distribution.

The `min_confidence` parameter filters results below the threshold. Default: 0.0 (no filter); typical value for "definitely relevant": 0.7.

### 2.4 Streaming

`RECALL` is streamed: results arrive one frame at a time, sharing a stream_id, with the last frame marked end-of-stream. This lets clients start processing top results before the full top-k is computed.

For small `top_k` (≤ 10), Brain may emit all results in a single frame. Clients present both cases with the same async-iterator interface.

### 2.5 Latency

Cost composition (CPU):

- Embedding the cue — the dominant term, and the only one above a millisecond. A cue cache hit removes it outright (<0.001 ms).
- Strategy selection: <0.001 ms.
- HNSW search: 0.1–1 ms.
- Filtering and ranking: 0.005–0.05 ms.
- Response framing: 0.005–0.02 ms.

No total is quoted here, because the dominant term does not carry across deployments: a single-text BGE-small pass is set by the host's CPU, by the cue's token count — attention is quadratic in it — and by the intra-op width the machine derives from `cores ÷ shards`, which is one thread per shard at the default shard count. The measured reference figures and the harness that produces them are in [`../07_embedding/02_inference_pipeline.md`](../07_embedding/02_inference_pipeline.md) §18–§19; every percentile named for this path elsewhere in the spec is a design target, not a measurement. The cue cache is the one lever that changes the composition rather than the constant.

### 2.6 Position in the architecture

`RECALL` is the most frequent operation. It must be cheap, predictable, and lock-free on the read path. No allocations after warmup; no waiting for writes. The architecture's read-path optimizations exist primarily for `RECALL`.

---

## 3. PLAN

**Form:** `PLAN(start_state, goal_state, budget?) → stream of plan steps`

The agent asks Brain to construct a path from a start state to a goal, using its memory as the world model.

### 3.1 What Brain does

1. Resolves start and goal states (which may be referenced by memory_id or by text — text gets embedded).
2. Asks the planner which search algorithm to use:
   - **A*** — heuristic search with admissible heuristic from vector distance.
   - **MCTS** — Monte Carlo Tree Search for stochastic domains.
3. Runs the search with budget enforcement.
4. Streams plan steps as they're discovered.
5. Emits a terminal frame when goal is reached, budget is exhausted, or no path is found.

### 3.2 Streaming behavior

Intermediate plan steps stream back to the client as they're discovered. The client may cut off the search by sending a cancel frame. Long plans that don't fit in a single response don't block the agent's progress — it can start executing the first steps while later steps are still being computed.

### 3.3 Budget enforcement

The optional `budget` parameter constrains:

- `max_steps` — maximum plan length.
- `max_wall_time_ms` — wall-clock limit on search.
- `max_branches_explored` — search-space size limit.

When the budget is exhausted, `PLAN` returns whatever partial plan has been found, with a status indicating budget exhaustion rather than goal reached.

### 3.4 Latency

`PLAN` is heavier than `RECALL`. Latency is workload-dependent:

- Simple plans (few steps, dense memory graph): 10–50 ms.
- Complex plans (long horizon, sparse graph): 100 ms – seconds.
- Pathological cases (no path exists, must exhaust budget): up to budget limit.

The streaming nature reduces perceived latency: the agent sees the first step quickly even when the full plan takes a second to compute.

### 3.5 Position in the architecture

`PLAN` exercises the graph store, the vector index (for heuristic estimates), and the attractor dynamics. It is the most complex primitive in terms of execution variety, and the planner's strategy choice is most consequential here.

---

## 4. REASON

**Form:** `REASON(observation, depth?) → stream of inference steps`

The agent presents an observation and asks Brain why — what stored memories causally explain the observation, what predictions Brain makes, what evidence supports each conclusion.

### 4.1 What Brain does

Operationally, `REASON` is graph traversal over causal/temporal edges combined with vector-space algebra. The execution:

1. Embeds the observation.
2. Finds memories closely related to the observation (similarity).
3. Walks `CAUSED` and `SUPPORTS` edges backward to find candidate explanations.
4. Walks `CONTRADICTS` edges to find rebuttals.
5. Scores candidate explanations by combination of similarity and graph evidence.
6. Streams inference steps as they're constructed.

Each inference step includes a claim, supporting memories, contradicting memories, and a confidence score.

### 4.2 The maturity caveat

`REASON` is the **least mature** of the five primitives. The first version supports limited inference patterns:

- Causal explanation ("why did X happen?").
- Evidence accumulation ("what supports / contradicts this claim?").
- Analogical inference — live: an automatic internal re-rank nudge on the
  evidence-accumulation walk's results, not a separate client-facing
  pattern or request flag. For each evidence item that survives the
  confidence-floor cut, Brain bridges the item's memory to the statement it
  was extracted into (subject/predicate/object, via the same
  memory→statement lookup RECALL's graph enrichment already uses) and runs
  the VSA `analogy_query` against the observation's own triple to score
  structural fit — an "Alice works_at Acme" / "Bob works_at ?" shaped pair
  gets a boost; a different predicate stays neutral. The result multiplies
  the item's score by a factor bounded to `[0.8, 1.2]` (±20%). Because this
  runs strictly after the confidence-floor cut, analogical fit can only
  re-rank evidence that's already included — it can never by itself move an
  item across the confidence-floor inclusion boundary. Items with no
  resolvable triple get the neutral factor `1.0`. The wire value
  `InferenceKind::AnalogicalInference` is emitted only when the nudge
  materially reshapes a step's aggregate confidence versus its
  evidence-only baseline; otherwise the step is tagged
  `EvidenceAccumulation` as before. See
  [12. Query Optimizer](../12_query_optimizer/06_vsa_algebra.md) §5–6 for
  the algebra and [05. Operations](../05_operations/00_purpose.md) §REASON
  for the full scoring pipeline.

Future iterations expand the operator set. Brain's architecture supports arbitrary inference DAGs; v1 limits the patterns to what we can confidently calibrate.

### 4.3 Latency

Comparable to `PLAN`: workload-dependent, typically 50 ms – seconds. Streamed for the same reasons as `PLAN`.

### 4.4 Position in the architecture

`REASON` is where Vector Symbolic Architectures (VSA) algebra earns its keep. Bind, bundle, and unbind operations let Brain manipulate compositional representations — "memory A combined with role B" — without losing structure. See [05. Operations](../05_operations/00_purpose.md) §REASON for the algebra.

---

## 5. FORGET

**Form:** `FORGET(memory_id, request_id, mode) → ack`

The agent explicitly removes a memory.

### 5.1 Modes

The `mode` parameter selects between two semantics:

**Soft forget** — the memory is tombstoned: hidden from queries, but its content is kept and the forget stays reversible for a grace window (seven days by default). Reversing it is an admin-plane operation; it is refused only if the forget was hard or the window has closed. When the window closes, a reclamation worker deletes the memory for good. Soft forget is the default.

**Hard forget** — the text, the stored embedding and the derived graph are deleted at once, the memory's at-rest vector copy is zeroed, and an irreversibility flag goes on the row so no restore can resurrect it. Used for compliance scenarios (GDPR right-to-erasure, removal of secrets accidentally encoded). Hard forget is destructive and cannot be undone.

### 5.2 What Brain does

For both modes:

1. Validates that the `memory_id` exists and is owned by the requesting agent. Ownership is checked inside the write transaction against the row's own space id, so a memory belonging to another tenant is indistinguishable from a missing one.
2. Writes a `FORGET` record to the WAL.
3. Tombstones the memory's node in the HNSW index, and drops its lexical-index and hypothetical-question rows.
4. Stamps the tombstone on the memory row in redb, clears its active flag, removes its timeline-index entry, and evicts its deduplication fingerprint — all in one transaction.
5. Acknowledges to the client.

The slot itself is not reclaimed at this point: reclamation is a later, separate step that runs once the grace period passes.

Hard forget adds the irreversibility and the purge. It sets a hard-forgotten flag on the row — which is what lets a restore refuse to resurrect the memory — and, in the same transaction, drops the memory's stored text, its derived-graph artifacts and its stored embedding. Once the write commits, the arena slot holding that memory's at-rest vector copy is zeroed, under a slot-version check so a slot already reclaimed by a newer memory is left untouched; WAL replay re-zeroes it, so the guarantee survives a crash before writeback.

### 5.3 Idempotency

Like `ENCODE`, `FORGET` carries a `request_id` for idempotent retry. Retrying `FORGET` for an already-forgotten memory returns success with `was_already_forgotten = true`.

### 5.4 Edges and forgetting

When a memory is forgotten, its outgoing edges are gone (they're owned by the source memory). Edges to a tombstoned memory are filtered during traversal. Reclamation then deletes the edge-index rows adjacent to the memory — its outgoing entries and the incoming entries that name it as a target. Dangling entries in the other direction are left to the edge-scrub worker, so edge cleanup finishes asynchronously rather than at the instant of reclamation.

### 5.5 Decay vs FORGET

`FORGET` is explicit, agent-initiated removal, and it is the **only** thing that removes a memory. There is also a *passive* form of forgetting — **decay** — handled by background workers without agent intervention. Decay lowers salience over time according to the Ebbinghaus forgetting curve, but it clamps at a floor and deletes nothing: a decayed memory stays queryable at the floor indefinitely. No threshold makes a memory eligible for removal, and consolidation never retires its sources.

Decay is not a cognitive primitive — the agent doesn't trigger it — but it is part of Brain's behavior. Documented in [15. Background Workers](../15_background_workers/00_purpose.md).

### 5.6 Latency

`FORGET` is fast: ~1–5 ms. It's a write, but a small one — no embedding to compute, just a WAL record and metadata update.

---

## 6. Supporting Operations: Connection

These operations manage the client-server connection. They're not cognitive primitives, but the protocol can't function without them.

- **`HELLO`** (client → server) — first frame after TCP and TLS. Declares client identity, protocol version range, requested features.
- **`WELCOME`** (server → client) — confirms the session, returns server identity, negotiated protocol version, session_id.
- **`AUTH`** (client → server) — authentication credentials (token, mTLS, etc.).
- **`AUTH_OK`** (server → client) — confirms auth, binds the session to an `space_id`.
- **`PING` / `PONG`** (bidirectional) — liveness check, RTT measurement, keepalive against load balancers.
- **`BYE`** (bidirectional) — graceful close.

The complete handshake is specified in [04. Wire Protocol](../04_wire_protocol/00_purpose.md) §10.

---

## 7. SUBSCRIBE

**Form:** `SUBSCRIBE(filter, include_history?, from_lsn?) → stream of events`

The agent registers interest in events matching a filter; Brain pushes notifications when matching memories are encoded or modified.

### 7.1 Use cases

- **Reactive agents** — wake up when relevant new information arrives.
- **Cross-session continuity** — when one session of an agent encodes new memories, another session is notified.
- **Audit / observability** — external systems can tail the memory stream for compliance or analysis.
- **Write-pipeline progress** — pairing `ENCODE`'s `wait: ack` mode (§1.4) with a memory-id-scoped subscription to watch one write's asynchronous derivation complete live. See [05. Operations](../05_operations/02_write_pipeline.md) §17e.

### 7.2 Filters

A subscription's filter can specify:

- Sessions to include.
- Memory kinds (Episodic / Semantic / Consolidated).
- Similarity threshold to a reference memory.
- Specific memory ids to include — the narrowest dimension, useful for watching a single write's derivation (see §7.1).

Multiple subscriptions per connection are allowed; each has its own stream_id.

### 7.3 Resumption

The optional `from_lsn` parameter resumes a subscription from a specific LSN (Log Sequence Number). A client whose connection drops can reconnect with the LSN of the last event it received and continue from there, as long as the WAL hasn't been retention-truncated past that point. See [08. Storage: Arena & WAL](../08_storage/00_purpose.md) §4.2.9.

---

## 8. Transactional Grouping

The agent groups multiple operations into a single atomic unit.

- **`TXN_BEGIN`** (client → server) — opens a transaction with a client-supplied `txn_id`.
- **`TXN_COMMIT`** (client → server) — commits all operations in the transaction.
- **`TXN_ABORT`** (client → server) — rolls back all operations in the transaction.

### 8.1 Semantics

Operations within a transaction carry the `txn_id`. Brain buffers them; on `TXN_COMMIT`, all operations are applied atomically (all succeed or all fail). On `TXN_ABORT` or connection drop before commit, none of the operations take effect.

### 8.2 Use cases

- **Episode learning** — an agent processes a multi-turn interaction and learns several things from it. If the episode is later determined to be invalid (the user said "ignore that"), the entire batch can be rolled back.
- **Atomic relationship establishment** — encoding two memories and the edges between them, where partial application would be wrong.
- **Bulk import** — initial ingest of an agent's known facts.

### 8.3 Limits

- Maximum operations per transaction: 1000 (configurable).
- Maximum transaction wall time: 60 seconds (configurable).
- A transaction that exceeds either limit is auto-aborted.

Transactions are local to a single shard. Cross-shard transactions are not supported in v1.

---

## 9. Admin Operations

A small set of operations for administrative use, never on the agent's hot path.

**Administration is a separate plane.** The wire protocol reserves opcodes for the substrate admin operations — statistics, snapshot and restore, integrity check, embedding re-encode, operator session create and rename, move-memory, reclassify, tombstone listing, backfill — and then **refuses all of them**: a client that sends one is answered with an error saying administration is served over the HTTP admin listener. The refusal is uniform across that set, so holding the admin permission bit on a wire connection reaches none of them.

The admin operations served on the wire are the merge-review trio — `ADMIN_LIST_MERGE_PROPOSALS` (`0x0170` / `0x01F0`), `ADMIN_APPROVE_MERGE` (`0x0171` / `0x01F1`) and `ADMIN_REJECT_MERGE` (`0x0172` / `0x01F2`) — and the pending-contradiction listing (`0x0178` / `0x01F8`). All four are admin-gated like the rest but answered inline. Each decides or reads a shard's own reconciliation state — the entity-ambiguity queue and the contradiction audit — rather than acting on the deployment, which is why they sit with the typed-graph opcodes and not behind the admin listener.

The reason to split them off rather than gate them is that the two surfaces want different shapes. An agent's connection is long-lived, authenticated once, and carries cognitive operations; an operator's request is a one-shot, externally routable call that belongs behind whatever already fronts the deployment's operational endpoints. Keeping them on one socket would mean one authorization surface protecting two very different blast radii.

The administrative surface covers snapshot and restore, index rebuilds, extraction backfill, worker control, configuration read and reload, audit query and export, API-key and space management, per-memory restore, shard listing and creation, and runtime diagnostics. The routes, their permission model, and the authorization boundary are specified in [17. Observability](../17_observability/00_purpose.md).

Re-embedding every memory under a new model is **not** currently part of that surface. An opcode is reserved for it, but it is refused on the wire like the rest and has no route on the admin listener, so there is no path to invoke it; the model-fingerprint machinery that such an operation would drive is described in [07. Embedding Layer](../07_embedding/00_purpose.md).

---

## 10. Summary table

| Primitive | Direction | Streaming | Mutates | Typical latency (CPU) |
|---|---|:-:|:-:|---|
| `ENCODE` | Write | No | Yes | ~12 ms |
| `RECALL` | Read | Yes | Salience only | ~8 ms |
| `PLAN` | Read | Yes | No | 10–1000 ms |
| `REASON` | Read | Yes | No | 50–1000 ms |
| `FORGET` | Write | No | Yes | ~3 ms |
| `SUBSCRIBE` | Read | Yes | No | ~1 ms (setup) |
| `TXN_*` | Both | No | Yes (on commit) | ~5 ms |
| `ADMIN_*` | — | — | — | Refused on the wire; the operator plane is HTTP (`05.06`). `ADMIN_LIST_PENDING_CONTRADICTIONS` is the exception |

---

*Continue to [`04_layers.md`](04_layers.md) for the architectural layers that implement these primitives.*
