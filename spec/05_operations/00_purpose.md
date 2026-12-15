# 05. Operations

> **TL;DR.** The semantic contract of every public operation. Five core verbs (ENCODE, RECALL, PLAN, REASON, FORGET) plus LINK/UNLINK, the enumeration and inspection reads (MEMORY_LIST, MEMORY_INSPECT, GRAPH_FETCH), the space/session ops, TXN_*, SUBSCRIBE and MATERIALIZE_PROCEDURAL. Each is declarative — agents say what they want, Brain decides how. Per-operation atomicity, durability after ack, idempotency by RequestId, per-shard linearizability, and a write whose own memory is in the index before the ack returns. What is eventual is what the write *derives*, and each derivation announces its own completion. This section defines the meaning; the wire protocol defines the bytes.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | client implementers; agent integrators |
| Voice | Hybrid (rationale + normative) |
| Depends on | [02. Data Model](../02_data_model/00_purpose.md), [12. Query Optimizer](../12_query_optimizer/00_purpose.md) |
| Referenced by | [06. Client Interface](../06_sdk/00_purpose.md) |

## What this spec defines

The semantics of Brain's cognitive primitives — the high-level operations that agents call to interact with their memory.

These are:

- **ENCODE** — store a memory.
- **RECALL** — the primary read: ask the memory a question and get the answer, shaped by cardinality (Single / Many / None) rather than returned as a ranked candidate list.
- **PLAN** — find paths through the graph from a starting state to a goal.
- **REASON** — find supporting and contradicting memories for a query.
- **FORGET** — delete a memory.
- **LINK** / **UNLINK** — create or remove edges between memories.
- **MEMORY_LIST** — enumerate what is stored, paginated, without ranking.
- **MEMORY_INSPECT** — one memory's write-artifact bundle, with assertion and receipt pages when traced.
- **GRAPH_FETCH** — paginated export of the typed graph.
- **MATERIALIZE_PROCEDURAL** — render the subject's current textual preferences as one system-prompt block.
- **SPACE_CREATE / SPACE_LIST / SPACE_DELETE**, **SESSION_CREATE / SESSION_LIST / SESSION_DELETE** — tenancy, on the data plane.
- **TXN_BEGIN** / **TXN_COMMIT** / **TXN_ABORT** — transactional bracket.
- **SUBSCRIBE** — stream changes to memories.
- **The admin plane** — operational primitives (snapshots, stats, maintenance triggers), served as HTTP routes on the operator's listener rather than as wire opcodes. The twelve `ADMIN_*` request numbers that remain in the wire table are refused.

This document specifies what each cognitive operation **means** — not how Brain implements it, but what the agent gets when it calls one.

## What this document covers

- The semantic contract of each primitive.
- The shape of inputs and outputs.
- The consistency guarantees.
- The error conditions.
- The relationships between primitives (e.g., ENCODE then RECALL).

## What this document does not cover

- **Wire-level details.** Defined in [04. Wire Protocol](../04_wire_protocol/00_purpose.md).
- **Implementation.** Defined in [12. Query Optimizer](../12_query_optimizer/00_purpose.md) and the storage docs.
- **Client ergonomics.** The client author's concern; see [06. Client Interface](../06_sdk/00_purpose.md).

## 1. The "five primitives" framing

Brain's value proposition centers on five cognitive primitives:

- **ENCODE** — write memory.
- **RECALL** — read by relevance, fusing three retrievers (semantic, lexical, graph).
- **PLAN** — connect via the graph from a state to a goal.
- **REASON** — find evidence for and against.
- **FORGET** — delete.

These map roughly onto cognitive science vocabulary, though Brain doesn't claim to model human cognition. They're useful abstractions for agents.

In addition to the five core primitives, Brain provides:

- **LINK / UNLINK** — direct edge manipulation.
- **MEMORY_LIST / MEMORY_INSPECT / GRAPH_FETCH** — enumeration and inspection reads that do not run the retrieval pipeline.
- **MATERIALIZE_PROCEDURAL** — the procedural-memory render.
- **SPACE_* / SESSION_*** — tenancy ops.
- **TXN_*** — transactional brackets across multiple operations.
- **SUBSCRIBE** — change streams.
- **The admin plane** — administrative operations, over HTTP.

## 2. The "declarative" framing

Each primitive is declarative: the agent says **what** it wants, Brain decides **how**. The agent doesn't need to know about HNSW parameters, ef_search values, or write-ahead logs.

This is similar to SQL vs. low-level B-tree manipulation. Brain provides primitives at the level of intent.

## 3. The "five-line agent" goal

A primitive should be callable in a single line of agent code. For example:

```
memory_id = brain.encode(text="The user said hi", session="conversation_42")
results = brain.recall("user greeting")
brain.forget(memory_id)
```

No setup, no configuration, no parameters that the agent cares about. The write router decides the mechanical choices — the memory's kind, its salience, which edges get wired — server-side; a client says what to remember, not how to file it.

## 4. The agent perspective

From an agent's perspective:

- **ENCODE returns on the durable ack** with a stable identifier, and the memory's vector is already in the index.
- **RECALL is interactive**, and returns an answer shaped by cardinality rather than a ranked candidate list. Every latency figure in this chapter is a design target; none has been measured as a percentile.
- **PLAN and REASON take a bit longer** but are still interactive.
- **FORGET returns quickly**; the slot's reclamation waits out the grace window.
- **LINK is fast** and fits into the same write transactions as ENCODE.
- **TXN_* brackets** are for agents that need atomic groups of operations.
- **SUBSCRIBE** is for agents that want to react to memory changes.

## 5. Brain's promises

For each operation, Brain promises:

- **Atomicity** — within a single operation, all sub-steps either complete or none do.
- **Durability** — after acknowledgment, the operation survives crashes.
- **Idempotency** — for state-mutating ops, the same RequestId returns the same result.
- **The written memory is in the index on ack** — the HNSW insert happens inside the write submission, before the ack. There is no publication lag to wait out and no read flag to set.
- **What a write derives is eventual, and says so** — the lexical index entry rides a group commit, and the four post-ack derivation stages each publish a `StageCompleted` event. A caller waits for a named stage, never for a generic watermark.

## 6. The semantic boundaries

Each primitive has clear semantic boundaries. Brain doesn't:

- Magically infer what the agent meant beyond what was specified.
- Apply session-aware modifications (e.g., automatic translation).
- Filter results based on undocumented criteria.

Determinism and explicitness are preferred over cleverness.

## 7. The consistency story

Brain provides:

- **Per-shard linearizability for writes.** Within a shard, writes happen in a clear order — the order their redb write transactions commit.
- **The write's own memory is searchable on ack.** There is no `consistency` argument and no read-after-write mode: a read has nothing to wait for on the path such a flag was designed for.
- **Derived state is eventual and self-announcing.** See [`07_consistency.md`](07_consistency.md) §3 for what lags and how long.

For cross-shard operations, ordering is per-shard; cross-shard ordering isn't enforced (would require global timestamps). The only reads that span shards are namespace-wide RECALLs, which are rank-merged and carry no ordering semantics.

## 8. The transactions story

A transaction (TXN_BEGIN/COMMIT) groups operations atomically:

- All operations succeed together, or none do.
- Reads within the transaction see a consistent snapshot.
- Other clients don't see intermediate states.

Limitations:

- Single-shard only. Cross-shard transactions aren't supported.
- Bounded duration. `TXN_BEGIN` carries `timeout_seconds`: 30 s when unset, clamped to 1–300 s. A transaction that outlives it expires and is aborted.
- At most 1000 buffered operations per transaction.

## 9. The subscribe story

SUBSCRIBE delivers changes:

- Each change is a record (memory encoded/forgotten/reclaimed/kind-changed, an edge added/removed/superseded, a typed-graph change, or one write stage completing).
- Records arrive in WAL order (per shard) — strictly on replay; on the live tail a record arriving out of order ends the stream with `ERROR(Overloaded)` instead of being silently reordered.
- Filters narrow the stream by session, memory kind, memory id, or similarity to a reference memory. The `spaces` dimension is not a narrowing filter — it must name the caller's own effective space, and it is required.

Useful for: live agent dashboards, downstream consumers, audit logs.

## 10. The admin story

Admin operations are typically:

- Single-shot (return a result; no streaming).
- Privileged (require admin auth).
- Rare (called by operators, not agents).

Examples: `GET /metrics`, `POST /v1/rebuild-ann`, `POST /v1/snapshots`. They are HTTP routes on the operator's listener, not wire opcodes — see [`06_admin.md`](06_admin.md).

## 11. The compositional story

Agents typically compose primitives:

```
memory = brain.encode("...")
related = brain.recall("...")
brain.link(memory, EdgeKind::SIMILAR_TO, related[0].id)
```

Brain doesn't have higher-level operations like "encode-and-link". The composition is at the agent level. This keeps the primitive set small.

Text `ENCODE` carries no edge list: a client says what to remember, and the write router wires the edges it derives. `ENCODE_VECTOR_DIRECT` — the raw-vector variant, where the caller already owns the mechanical decisions — is the one write that accepts inline `edges`.

## 12. The "non-magical" rule

Brain's primitives don't:

- Pre-fetch related data the agent didn't ask for.
- Suggest related operations.
- Return a candidate list for the agent to re-rank.

What Brain *does* decide for itself is the mechanical part of a write. The router stamps the memory's kind and salience; the write path generates HyPE questions through the owning namespace's LLM credential on **every** write and the extractor's LLM tier runs over the text. Those are not opt-in — a namespace with no credential is refused at admission with `LlmCredentialMissing` rather than storing a memory with nothing indexed against it. The cost is the tenant's, billed to the tenant's own key; see [`02_write_pipeline.md`](02_write_pipeline.md) §17a-i.

## 13. The trade-off space

Each primitive has design trade-offs:

| Primitive | Trade-off | Exposed as |
|---|---|---|
| ENCODE | Latency vs throughput (WAL group commit) | not a request field |
| ENCODE | Ack-now vs the whole derivation timeline | `wait` (`ack` / `derived`) |
| RECALL | Recall vs latency (`ef_search`, pool width) | not a request field — the planner derives both |
| PLAN | Depth and breadth vs cost | `budget.max_steps`, `budget.max_branches_explored`, `budget.max_wall_time_ms` |
| REASON | Coverage vs latency | `depth`, `max_inferences`, `budget_wall_time_ms` |
| FORGET | Soft vs hard (recoverability vs erasure) | `mode` |

Where a trade-off is not a request field, it is not a knob an operator tunes either: the planner derives the retrieval pool from the query, and the embedder's intra-op width from the machine.

## 14. The "small primitive set" virtue

Brain's cognitive surface is around a dozen primitives, each documented in this
chapter. The full wire verb set is larger — the typed-graph, schema and tenancy
families each carry their own ops — and is enumerated once, in
[04. Wire Protocol](../04_wire_protocol/03_opcodes.md).

A small set:

- Is easy to learn.
- Composes well.
- Has clear semantics.
- Is stable across versions.

Brain resists the urge to add primitives. New use cases should be expressible as compositions of existing primitives. If a use case really needs a new primitive, that's a major version event.

---

*Continue to [`01_semantics_overview.md`](01_semantics_overview.md) for the big-picture semantics.*
