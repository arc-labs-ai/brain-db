# 05.01 Semantics Overview

The big-picture semantics of Brain's operations.

## 1. The agent-substrate contract

An agent talks to Brain over a connection. Each operation is a request-response interaction (or a long-lived stream for SUBSCRIBE).

The agent:
- Sends requests with text-level inputs (cue text, memory text, etc.) and metadata.
- Receives responses with stable identifiers and structured results.

Brain:
- Embeds text into vectors as needed.
- Stores, indexes, and retrieves.
- Returns deterministic, well-defined results.

The contract is at the level of **what** the agent wants, not **how** Brain accomplishes it.

## 2. Identity guarantees

Every memory has a stable, unique `MemoryId` — a packed 128-bit value, not a
UUID: bytes 0..2 the `shard_id`, 2..8 the `slot_id`, 8..12 a `version`, the
remainder reserved and zero (`crates/brain-core/src/ids.rs:152-206`).

- Returned at ENCODE.
- Stable across the memory's lifetime (until reclaimed after FORGET + grace).
- Persists across restarts.
- Unique within Brain by construction: slot ids are minted from a monotonic counter and **retired, never recycled**, and the `version` byte-range holds a high-water mark above any slot that has been reclaimed, so a reused `MemoryId` is not representable.

Agents can store MemoryIds and refer to them in future operations.

## 3. Time and ordering

Memory text contains only the utterance. Citations address UTF-8 byte spans
within that text. The optional `source_context` holds structured `said_at`,
speaker, listener, document, attachments and locale as separate fields.

- **Source time** (`said_at`) is when the utterance was said or recorded by its
  source. It can be a civil date-time or an instant with an optional offset.
  Both carry the source's stated precision. If the source supplies no time,
  `said_at` is absent.
- **Event time** belongs to each extracted assertion. A memory can contain
  several assertions with different event times. Recall can project the
  promoting assertion's resolved interval and provenance as `event_time` on
  a hit or exchange member.
- **Record time** (`created_at_unix_nanos` on native recall results) is the
  server's timestamp for the memory write.

RECALL can add a recency boost for memory hits when the query has an explicit
time filter, a temporal cue recognized by the router or an as-of record time.
Age runs from the start of the `said_at` precision interval to
`as_of_record_time_unix_nanos` when supplied, or to the server's current time
otherwise. Absent, civil or otherwise unresolvable source times contribute
zero boost.

## 4. Embedding determinism

Given the same text and the same model, Brain produces the same vector. So:

- ENCODE("hello") → vector V₁.
- ENCODE("hello") → vector V₁ (same).
- RECALL("hello") finds memories with vector V₁ exactly.

Brain doesn't deliberately introduce randomness. Embedding is deterministic.

When the model is upgraded, vectors change. Memory metadata records the model fingerprint, and a shard only ever compares memories carrying its current one. Cross-model cosine is not meaningful, so this is not a filter the caller opts into and there is no flag to relax it.

## 5. The "what's similar?" question

RECALL answers: "which memories answer this cue?" — and it answers it with three
retrievers, not one. The semantic lane is HNSW over the cue's vector; a lexical
lane and a graph lane run alongside it, and their ranked lists are fused. There
is no temporal retriever. See [`03_read_pipeline.md`](03_read_pipeline.md) §1.

`MemoryResult.similarity_score` is `1 - cosine_distance`, range [-1, 1]; higher
= more similar. It is provenance, not the ranking — the member's position comes
from `fused_score`.

The semantic lane is approximate where it walks the shared HNSW graph, and exact
where it does not: a freshly-written vector is served out of a pending buffer at
exact cosine until a flush folds it into the graph, and the memory lane may
exact-scan a small tenant's own vectors instead of walking the graph at all.
Both switches are the engine's, not the caller's — there is no "exact search"
request flag. No recall@K figure has been measured; do not quote one.

## 6. The "what's connected?" question

PLAN and REASON answer relationship questions:

- PLAN: "from state A, can I reach goal B following these edge types?"
- REASON: "what supports / contradicts query Q?"

These traverse the metadata's edge graph. Edges are explicit (created via LINK) or auto-derived (e.g., DERIVED_FROM from consolidation).

## 7. The "delete" story

FORGET marks a memory as inactive:

- The memory disappears from RECALL results.
- The memory's MemoryId can no longer be used in queries (it returns "not found").
- The vector and text are eventually reclaimed.

Soft FORGET: a 7-day grace period before reclamation. Allows recovery if the FORGET was a mistake.

Hard FORGET: the text row, the write-artifact bundle and the durable embedding row are deleted immediately, and the arena slot's floats are zeroed. Reclamation of the remaining row still happens after grace, but the content is gone at once and no undo log is written — a hard forget cannot be restored.

## 8. The "edges" story

Edges are explicit relationships:

- LINK creates an edge.
- UNLINK removes one.
- Edges have a kind (CAUSED, FOLLOWED_BY, etc.) and a weight.

Edges enable graph queries. PLAN and REASON traverse them.

Some edges are derived by the write path rather than requested. Both of these
run on **every** write, as post-ack stages that announce their own completion:
- `SimilarTo`: from a k-NN probe of the new vector (`AutoEdges` lifecycle obligation).
- `FollowedBy`: from event-time succession: each memory is linked from its predecessor and to its successor on its subject's event-time timeline, `derived_by` 3 (known order) or 7 (equal within precision); thread links are `CONTINUED_BY`, from assertion links (`TemporalEdges` lifecycle obligation).

`DerivedFrom` links a `Consolidated` memory to its sources. The consolidation
worker is its only producer, and it summarizes only for a namespace that
registered an LLM credential, so a namespace without one has no `Consolidated`
memory and no `DerivedFrom` edge.

## 9. The "transaction" story

TXN_BEGIN / TXN_COMMIT bracket multiple operations atomically:

```
brain.txn_begin(txn_id)
brain.encode("first thing", txn=txn_id)
brain.encode("second thing", txn=txn_id)
brain.link(first_id, EdgeKind::FOLLOWED_BY, second_id, txn=txn_id)
brain.txn_commit(txn_id)
```

If TXN_COMMIT succeeds, all three operations are durable. If it fails (or TXN_ABORT is called), none are.

Transactions are single-shard. Cross-shard atomicity isn't supported.

## 10. The consistency model

A write's own memory is searchable by text at acknowledgement. Meaning
reads can find it after its embedding lands. Reads have no `consistency`
argument.

What lags is what the write **derives**. The lexical index entry rides a group
commit — whichever of `[index] tantivy_commit_n` (256 writes) or
`tantivy_commit_ms` (1 s) trips first — and because its arrival changes how RRF
fuses the lanes, a fresh memory is returned by the very next RECALL **47 times
out of 57**, not always. A caller that needs the derived state follows the
write's lifecycle events through `Settled` or `Halted`. See
[the consistency model](07_consistency.md#3-what-remains-eventual-and-for-how-long).

## 11. The "best-effort" caveat

Some operations are best-effort:

- Salience updates (decay, access boosts) are batched and applied eventually.
- Edge counts (denormalized) may temporarily drift from actual counts.

These don't affect correctness — exact counts are recomputable. They affect what an agent observes if it reads them between updates.

Planner shard statistics are not on this list: no worker collects them, and the planner runs on the all-zero
`ShardStats::default()` ([cost estimation §10](../12_query_optimizer/03_cost_estimation.md#10-statistics-maintenance)).

## 12. The error model

Operations fail with structured errors. The wire names, from `ErrorCodeWire`:

- `InvalidArgument` (0x0040) — the request is malformed.
- `MemoryNotFound` (0x0050) / `ContextNotFound` (0x0051) — the referenced memory or session doesn't exist.
- `RateLimited` (0x0073) — the caller is being shed for rate.
- `PermissionDenied` (0x0030) — the credential doesn't allow this operation, this space, or this namespace.
- `IdempotencyConflict` (0x0060) — the same RequestId arrived with a different request body.
- `Overloaded` (0x0091) — the shard is shedding load.
- `Internal` (0x0080) — an engine-side bug or unrecoverable state.

Every code falls in one of ten categories (Protocol, Authentication,
Authorization, Validation, NotFound, Conflict, ResourceExhausted, Internal,
Unavailable, OperatorIntervention), and the category plus a retry hint is what
tells a client whether to try again. The full set is enumerated once, in
[04.07 Error Handling](../04_wire_protocol/07_error_handling.md); this chapter
names codes, it does not define them.

## 13. The streaming model

SUBSCRIBE is the only **long-lived** stream. It opens a connection that delivers
change events for as long as the client holds it:

- The client provides filters.
- Brain streams events that match.
- Events are delivered in WAL order (per shard): strictly on replay, and on the live tail an event arriving out of order ends the stream with `ERROR(Overloaded)` rather than being reordered.

Flow control is one number, `max_inflight`: the server stops sending once that
many events are unacknowledged. There is no batch size and no idle timeout.

PLAN and REASON also answer in several frames rather than one — a frame per
scored path or inference step, closed by a frame with `is_final: true` — but
each is a bounded response to one request, not a subscription.

## 14. The schema-stability promise

Brain's data model is stable within a major version:

- Field names and types don't change.
- New fields can be added (with defaults).
- New error codes can be added.

Major version bumps may include breaking changes; documented in [03.05 Schema Versioning](../03_schema/05_versioning.md).

## 15. The "extension hooks" story

Brain doesn't have a plugin system. Agents that want custom logic do it on their side:

- Agents do their own filtering of RECALL results.
- Agents create their own auto-edges by listening to SUBSCRIBE.
- Agents trigger consolidation by running their own logic and ENCODE-ing the summary.

This keeps Brain simple. Custom logic lives in the agent layer.

## 16. The "vendor lock-in" story

Brain stores text and vectors. Both are recoverable:

- Text is in the metadata store, readable back through `MEMORY_LIST` (paginated enumeration), `MEMORY_INSPECT` (one memory) or a SUBSCRIBE replay. No admin route exports it.
- Vectors can be re-derived from the text if the embedder is available.

So agents using Brain aren't locked in. The data is plain-text and portable.

The MemoryIds, sessions, and edges are Brain-specific, but they map directly to the underlying memories. An export-import flow can preserve them in a different system.

---

*Continue to [`02_write_pipeline.md`](02_write_pipeline.md) for ENCODE details.*
