# 02.05 Edges

An **edge** is a typed, directed link between two memories. Brain ships eight built-in edge kinds, and the set is fixed. This file specifies what edges are, how they're stored, the eight kinds and their semantics, and how edges are created.

Memory-to-memory edges are one label family in a **unified edge store** that also holds mention edges (`Memory → Entity`) and typed entity relations (`Entity → Entity`). The label is an `EdgeKindRef`:

```rust
enum EdgeKindRef {
    Builtin(EdgeKind),        // the eight below — Memory → Memory
    Mentions,                 // Memory → Entity
    Typed(RelationTypeId),    // Entity → Entity; see 08_relation.md
}
```

Tags 3 through 255 are reserved. Everything in this file concerns the `Builtin` family; the storage it shares with the other two is §6.

## 1. The edge record

```rust
struct Edge {
    source: MemoryId,              // 16 bytes
    target: MemoryId,              // 16 bytes
    kind: EdgeKind,                // 1 byte
    weight: f32,                   // 4 bytes; in [0.0, 1.0]
    origin: EdgeOrigin,            // 1 byte; Explicit | AutoDerived
    created_at_unix_nanos: u64,    // 8 bytes
}
```

That is the logical record. On disk the triple `(source, kind, target)` is the **key** and only the remaining fields are the value:

```rust
struct EdgeData {
    weight: f32,
    origin: u8,                    // Explicit | AutoDerived
    derived_by: u8,                // which deriver wrote it, when auto-derived
    created_at_unix_nanos: u64,
    annotation: Option<String>,
}
```

`derived_by` names the worker — the temporal deriver, the causal deriver, and so on — so a consumer of the change feed can tell an auto-derived edge's provenance apart. `annotation` is optional free text carried on the row.

### 1.1 Direction

Edges are directed: `source → target`. The direction matters semantically. A `CAUSED` edge from M1 to M2 means "M1 caused M2", not "M2 caused M1".

### 1.2 Weight

Each edge carries a weight in [0, 1]. The interpretation is kind-specific:

- For `SIMILAR_TO` — the cosine similarity at edge creation time.
- For `CAUSED` — the agent's confidence in the causal claim.
- For `SUPPORTS` / `CONTRADICTS` — the strength of the supporting/contradicting relationship.

For other kinds, weight typically defaults to 1.0 (the edge either exists or doesn't).

### 1.3 Origin

The `origin` field marks whether an edge was:

- **Explicit** — created by the agent via an explicit `LINK` operation or as part of `ENCODE`.
- **AutoDerived** — written by one of the derivers in §9 (`SIMILAR_TO` from the auto-edge deriver, `FOLLOWED_BY` from the temporal one, and so on). The `derived_by` byte beside it records which.

The distinction is informational: an auto-derived edge can be reproduced from the write it came from, an explicit one cannot. Nothing in the engine treats the two differently on the FORGET or cleanup paths.

## 2. The nine edge kinds

The fixed set of edge types:

| Kind | Numeric | Symmetric | Semantics |
|---|---|---|---|
| `CAUSED` | 0 | no | Source caused target (causal precedence) |
| `FOLLOWED_BY` | 1 | no | Source temporally precedes target (no causal claim) |
| `DERIVED_FROM` | 2 | no | Source was derived from target; a consolidated memory derives from episodic ones |
| `SIMILAR_TO` | 3 | **yes** | Source and target are semantically similar |
| `CONTRADICTS` | 4 | **yes** | Source and target contradict |
| `SUPPORTS` | 5 | no | Source supports/evidences target's claim |
| `REFERENCES` | 6 | no | Source references target (citation, link) |
| `PART_OF` | 7 | no | Source is a part of (sub-component of) target |
| `SUPERSEDES` | 8 | no | Source states a newer value of a fact target stated |
| `CONTINUED_BY` | 9 | no | Target is the next memory of source's thread (same subject, fact or relation), across sessions and time gaps |

The numeric values start at **0**, and they are the on-disk and on-wire encoding.

A symmetric kind is stored **both ways**: a logical `A ↔ B` writes `(A, K, B)` and `(B, K, A)`, each mirrored into the reverse table, for four physical rows. A self-edge skips the mirror, since the row is its own reverse. Auto-mirroring applies to these `Builtin` kinds only — a symmetric *typed relation* is canonicalised at the relation layer instead ([`08_relation.md`](08_relation.md)).

Each is detailed below.

### 2.1 CAUSED

`source` caused `target` to occur or be true.

**Use cases.**
- "Email arrived" → `CAUSED` → "Decided to take a break".
- "Deployment ran" → `CAUSED` → "Service crashed".

**Direction.** The cause is the source; the effect is the target.

**Weight.** The confidence in the causal claim.

**Auto-derivation.** Auto-derived by the **causal-edge deriver**, which projects extractor-produced causal statements down onto memories. When the extractor commits a statement whose predicate is in the configured whitelist — `brain:led_to`, `brain:caused_by`, `brain:triggered`, `brain:because_of`, `brain:resulted_in` by default — and whose confidence clears `min_confidence` (default 0.6), it hands the statement id to the deriver. The deriver walks the statement's evidence for the effect side, walks the by-subject index at the object entity to find cause-side statements, intersects *their* evidence for the cause side, caps the fan-out, and writes `Caused` edges from cause memory to effect memory.

The whitelist is resolved by qname on the first cycle and cached. A deployment that declares no causal vocabulary resolves an empty set, and the deriver drains its queue and skips every entry — so on a substrate-only deployment this kind is explicit-only in practice, not by rule.

**Used by.** `REASON` (causal explanation), `PLAN` (forward chaining from current state).

### 2.2 FOLLOWED_BY

`source` temporally precedes `target`. No causal claim.

**Use cases.**
- Sequential events in a conversation.
- Timeline reconstruction.

**Direction.** The earlier event is the source; the later is the target.

**Weight.** A linear decay over the event-time gap between the two memories, floored at `weight_min` (default 0.1) — adjacent events weigh more than ones at the far edge of the window.

**Auto-derivation.** Auto-derived by the **succession stage of the space link pipeline**, its one writer. Order follows **event time**: the instant the memory's source states (`source.created_at`), known to the span its precision covers, or — when the source states none — the memory's arrival instant, exact to the nanosecond. Arrival is the definition of event time for such a memory, not a fallback. Order and adjacency never depend on the order memories were written, linked or replayed in.

Each space keeps an event-time succession index keyed `(namespace, space, subject, lane, session, event instant, encode LSN, memory)`, with two lanes per subject: the space-wide lane and the memory's session lane. The link record carries the temporal policy; applying it places each memory in the same transaction that commits the record, with one ordered lookup for each neighbour in the policy's lane:

- the predecessor gains a link to the new memory and the new memory a link to its successor;
- the link the predecessor and successor held to each other, no longer an adjacency, is retired;
- a memory written after a later event (a 9 March note arriving after a 20 March one) therefore lands between its neighbours.

Placement costs O(log n) whatever the timeline holds. Replaying a record is an exact repeat, and placing an already placed memory rewrites the same links.

Two gates shape it:

- **The window.** Neighbours whose event instants lie more than `window_seconds` apart (default 1800 — thirty minutes, which covers the natural pauses inside one conversational session) earn no edge.
- **The session.** Cross-session is off by default (`cross_session = false`), because "what happened next" is a within-conversation question; chaining the last message of one conversation to the first of the next manufactures a sequence that did not exist. With `cross_session = true` links follow the space-wide lane. Cross-space and cross-subject never link at all.

Edges of other writers never block succession: however many outgoing `FollowedBy` edges a client gave the predecessor, its timeline successor is linked. An existing client edge between two neighbours is left as the client wrote it.

**Ordering mark.** Neighbours whose event times are equal at the coarser of their precisions — two chat messages stamped only `2026-03-09`, or two readings at the same nanosecond — are still linked, ordered by encode LSN, and the link carries `derived_by = 7` (within precision): the two are neighbours, but neither is known to have happened before the other. A link between events that do not overlap carries `derived_by = 3` (known order).

**FORGET.** Tombstoning a memory takes it off the index in the same transaction: its index rows and its own succession links go, and its predecessor is linked to its successor under the policy the space's links were last placed under. A restore queues the memory to be placed again. A purge removes the space's index rows.

**Thread continuation (`CONTINUED_BY`).** Thread links are `CONTINUED_BY` edges, never `FOLLOWED_BY`: they say what two memories are about, not that they are neighbours on a timeline. Publishing a memory's assertion set links the memories that continue one thread, whatever session or time gap separates them. Two memories continue one thread when a fact of each states the same predicate of the same subject entity (one `(subject, predicate)` statement cell), or relates the same two entities under the same relation type. Within each thread key the memory follows its nearest earlier memory and is followed by its nearest later one, ordered by when each memory's fact holds — event time, then validity start, then the memory's ingestion time — with ties broken by memory id, so arrival order never decides direction. A memory contributes at most 8 thread keys, and placing one key reads at most 64 statements or relations. These edges carry `derived_by = 6` (assertion links); each publication of the memory's assertion set first removes the links its previous set implied. An earlier memory arriving between two linked ones adds its own two edges and leaves the existing edge between them.

**Used by.** Timeline queries, narrative reconstruction.

### 2.3 DERIVED_FROM

`source` is derived from `target`. The target is the input or origin.

**Use cases.**
- A consolidated memory derives from the episodic memories it summarizes.
- A semantic memory derives from a sequence of episodic observations.
- An agent's inference derives from the supporting evidence.

**Direction.** The new derivation is the source; the originals are targets. A consolidated memory has multiple `DERIVED_FROM` edges, one per source episodic memory.

**Auto-derivation.** The only edge kind the consolidation worker writes, and the only one it writes at all. Every consolidated memory carries at least one `DERIVED_FROM` edge. A default deployment produces no consolidated memories ([`02_memory.md`](02_memory.md) §11.3), so this kind is explicit-only until an operator builds with a summarizer backend.

**Used by.** Provenance queries, "what evidence supports this?", `REASON`.

### 2.4 SIMILAR_TO

`source` is semantically similar to `target`.

**Use cases.**
- Pre-computed similarity for fast graph traversal.
- Cluster identification.

**Direction.** Symmetric, and stored both ways — the store mirrors the row rather than leaving symmetry to the reader.

**Weight.** The cosine similarity at edge creation time, in [0, 1]. (Negative similarity is treated as 0; Brain does not represent it as a weight.)

**Auto-derivation.** Auto-derived by the **auto-edge deriver** after every ENCODE, not by a periodic scan. The writer pushes `(memory_id, vector)` into a per-shard channel once the write has committed and the HNSW insert has landed; the deriver drains it in bounded batches on its cycle (default 100 ms), runs an HNSW k-nearest-neighbour search per drained memory, and writes an edge for each neighbour clearing the cosine floor.

Defaults: `similarity_threshold = 0.85`, `top_k = 5` neighbours per memory, `ef_search = 64`. Re-draining the same memory is safe — the link overwrites the existing row — and a memory forgotten between the enqueue and the drain produces no edges, because the deriver re-checks the tombstone.

This deriver is why the graph retriever is not a no-op on a deployment that never calls `LINK`.

**Used by.** `RECALL` (graph-aware re-ranking), `REASON` (analogy).

### 2.5 CONTRADICTS

`source` contradicts `target`.

**Use cases.**
- "User says X" / Earlier "User said not-X".
- Conflicting evidence.

**Direction.** Symmetric, and stored both ways. `A CONTRADICTS B` and `B CONTRADICTS A` are the same logical edge; the store writes both physical directions so a traversal from either end finds it without the reader knowing about symmetry.

**Weight.** Strength of contradiction.

**Auto-derivation.** Not auto-derived. Detecting contradiction requires natural-language understanding beyond what Brain does.

**Used by.** `REASON` (rebuttal generation), conflict identification.

### 2.6 SUPPORTS

`source` supports/evidences `target`.

**Use cases.**
- Evidence for a claim.
- Citations.

**Direction.** The evidence is the source; the claim is the target.

**Weight.** Strength of the supporting relationship.

**Auto-derivation.** Not auto-derived. Like `CONTRADICTS`, requires semantic understanding.

**Used by.** `REASON` (claim evaluation).

### 2.7 REFERENCES

`source` mentions or references `target`.

**Use cases.**
- A memory mentions another memory.
- Cross-referencing.

**Direction.** The referrer is the source; the referent is the target.

**Weight.** Typically 1.0.

**Auto-derivation.** Not auto-derived. The agent provides reference edges when it observes one memory pointing at another.

**Used by.** Graph traversal and provenance walks.

### 2.8 PART_OF

`source` is part of (a sub-component of) `target`.

**Use cases.**
- A specific observation is part of a larger grouping the client maintains.
- A fact is part of a knowledge cluster the client assembled.

**Direction.** The part is the source; the whole is the target.

**Weight.** Typically 1.0.

**Auto-derivation.** None. `PART_OF` is **explicit-only**: no worker writes it. Brain has no notion of an "episode" — nothing identifies one, and no row groups memories under a parent. A client that wants hierarchy builds it with `LINK`.

**Used by.** Hierarchical retrieval a client has constructed for itself.

### 2.9 SUPERSEDES

`source` states a newer value of a fact that `target` stated, so the target's value no longer holds.

**Use cases.**
- "Sensor T-12 now reads 36.1 C" supersedes "Sensor T-12 read 37.5 C".
- "Acme cut the renewal to $45,000" supersedes "Acme renewed at $48,000".

**Direction.** The newer memory is the source; the memory whose value it displaced is the target. The direction follows when each value holds, not arrival order: an earlier value arriving after a later one is the target.

**Weight.** 1.0.

**Auto-derivation.** Written when a memory's assertion set is published: a statement that displaces another memory's statement in its `(subject, predicate)` cell, a statement recorded already displaced by another memory's, a statement scheduled to take its cell over from another memory's at a later start (the earlier value stays current until then), and a relation that supersedes another memory's relation each link the two memories, with `derived_by = 6`. Forgetting either memory removes the edge; republishing the newer memory's assertion set replaces it. MEMORY_RELATED lists the pair in `supersedes` and `superseded_by`.

**Used by.** Update history, MEMORY_RELATED, graph export.

## 3. Why this set, this size

The set is small (9 types). Brain considered:

- **Smaller** (3–4 types). Loses too much expressiveness; agents would have to encode edge semantics into separate fields.
- **Larger** (15–20+ types). Each new type has cost: more code paths, more test cases, more user confusion. The marginal value of more types beyond eight wasn't clear.

The chosen eight cover:

- Time/causality: `CAUSED`, `FOLLOWED_BY`, `CONTINUED_BY`.
- Provenance: `DERIVED_FROM`.
- Similarity: `SIMILAR_TO`.
- Logical: `CONTRADICTS`, `SUPPORTS`.
- Structural: `REFERENCES`, `PART_OF`.
- Revision: `SUPERSEDES`.

The set of memory-to-memory kinds is fixed, and the expansion lever is elsewhere: a user declares a `relation_type` and gets a `Typed` edge between **entities** ([`08_relation.md`](08_relation.md)), sharing the same store. User-defined *memory-to-memory* kinds are not expressible.

## 4. Edge cardinality

A memory has:

- **Outgoing edges:** owned by the source memory. Stored alongside the memory.
- **Incoming edges:** discoverable via the edge index but not stored on the target.

Practical limits:

- There is **no cap** on a memory's outgoing or incoming edge count. The auto-derivers bound what they write per memory (`top_k = 5` similarity neighbours, one temporal predecessor, a capped causal fan-out), so the degree a deployment reaches is bounded by its derivers and its clients' `LINK` calls, not by a refusal.

A memory-to-memory edge is **not** a multi-edge. `(source, kind, target)` is the storage key for the `Builtin` family, so writing the same triple twice overwrites the first row rather than adding a second; the re-confirmation keeps the newer weight and timestamp. Only a `Typed` relation can repeat between the same pair, because its key carries a `RelationId` to tell the instances apart.

## 5. Edge identity

A memory-to-memory edge has no separate id. It **is** its key:

```
(source: NodeRef, kind: EdgeKindRef, target: NodeRef, disambiguator: [u8; 16])
```

The disambiguator is all-zero for `Builtin` and `Mentions` labels, and carries the `RelationId` for `Typed`. That is what lets several typed relations of one type share a `(from, to)` pair while keeping the builtin key a single row per triple.

Clients never name an edge directly; they see edges as part of memory records or graph-traversal results, with `(source, kind, target)` identifying each.

## 6. Edge persistence

Edges live in the metadata store ([10. Metadata + Graph Store](../10_metadata/00_purpose.md) §4), in **one table pair shared by every edge in Brain** — substrate memory edges, mention edges and typed relations alike. Both endpoints are a `NodeRef` (17 bytes: a tag plus the id), so the same structure holds `Memory → Memory`, `Memory → Entity` and `Entity → Entity`.

- **Forward**, keyed `(from, kind, to, disambiguator)`.
- **Reverse**, keyed `(to, kind, from, disambiguator)`.

Neither is a pointer index into the other: both store the full `EdgeData`. The duplication costs under 64 bytes per edge and makes an incoming-edge scan one contiguous range read instead of a range read plus a point lookup per hit — worth roughly a halving of latency on a high-fan-in node.

The key layout is 51 to 55 bytes, the variation being the label's own 1-to-5-byte encoding. Because `from` leads the forward key, both `all edges out of X` and `all edges out of X with label L` are prefix scans.

One store for all three families is what makes graph traversal a single BFS, and gives recovery, the change feed and the FORGET cascade one structure to work over instead of three.

## 7. Edge lifecycle

### 7.1 Creation

Edges are created in three ways:

- **Explicit at encode.** The `ENCODE` operation can carry a list of `(target_id, kind, weight)` tuples; Brain creates the corresponding outgoing edges.
- **Explicit via `LINK`.** A separate operation adds edges to existing memories. (See [05. Operations](../05_operations/00_purpose.md) §LINK.)
- **Auto-derived.** Background workers add `SIMILAR_TO`, `FOLLOWED_BY`, `DERIVED_FROM`, `PART_OF` edges based on patterns.

### 7.2 Mutation

An edge row is replaced rather than patched. Because `(source, kind, target)` is the key, re-linking the same triple overwrites the row: the new weight, origin, `derived_by` and timestamp win. That is what makes the derivers idempotent — re-draining a memory rewrites the same edges rather than multiplying them — and it is also how an agent's explicit `LINK` takes over a connection a deriver had written, and the reverse.

### 7.3 Removal

Edges are removed:

- When the source or target memory is forgotten and reclaimed (the edge no longer makes sense).
- When the agent explicitly issues an `UNLINK` operation.

Edges with a forgotten source are removed eagerly; edges with a forgotten target are detected lazily during traversal and filtered out.

## 8. Cascading on FORGET

When a memory is forgotten:

- **Outgoing edges** (owned by the forgotten memory) are removed.
- **Incoming edges** (from other memories pointing at this one) are *not* removed at forget time; they are filtered out during traversal. Reclamation then deletes the by-target index entries that name the memory. Entries pointing at it from the other direction — another memory's outgoing row whose target is the reclaimed memory — are left to the edge-scrub worker, so the cleanup completes asynchronously rather than at the instant of reclamation.

Why the asymmetry: the forgotten memory's own edge rows are colocated and cheap to remove, while finding every row elsewhere that happens to name it is a scan. Deferring that scan to a sweeper keeps the forget itself bounded, and traversal filtering means a surviving stale row is never observable.

## 9. Edge auto-derivation rules

Five of the nine kinds have a deriver, and each is a **separate worker fed from the write path**, not a periodic scan. Each drains a per-shard channel the writer pushed into after commit, batches what it finds into a single `Write` of `Link` phases, and submits it through the unified write path — so every derived edge is WAL-durable, replayed on recovery, and published on the subscribe bus beside explicit ones. A full channel drops the enqueue with a warning; the encode itself never fails for a deriver's backpressure.

| Kind | Deriver | Fed by | Config section |
|---|---|---|---|
| `SIMILAR_TO` | auto-edge | ENCODE, after the HNSW insert | `[workers.auto_edge]` |
| `FOLLOWED_BY` | succession stage of the space link pipeline | the link record, in the transaction that applies it | `[workers.succession]` |
| `CAUSED` | causal-edge | the extractor, after a causal statement commits | `[workers.causal_edge]` |
| `DERIVED_FROM` | consolidation | its own clustering pass | `[workers] consolidation_interval_sec` |
| `SUPERSEDES`, `CONTINUED_BY` | assertion links | publication of a memory's assertion set, in the same transaction | none |

`[workers.auto_edge]`, `[workers.succession]` and `[workers.causal_edge]` each have an `enabled` switch defaulting true. Setting it false removes the auto-edge or causal-edge worker and its channel entirely; for `FOLLOWED_BY` it settles the link record's temporal stage `Disabled` and places nothing.

`CONTRADICTS`, `SUPPORTS`, `REFERENCES` and `PART_OF` have **no deriver** and are explicit-only. Detecting contradiction or support would need semantic judgement Brain does not make on the write path, and there is no episode concept for `PART_OF` to hang off.

### 9.1 SIMILAR_TO derivation

Per drained memory, one HNSW k-nearest-neighbour search; an edge per neighbour clearing `similarity_threshold` (default 0.85), up to `top_k` of them (default 5, the worker over-fetching by one to skip the memory itself). The search uses `ef_search` (default 64), and the cycle drains at most `batch_size` memories (default 256) to cap search bursts. More edges accelerate graph-aware traversal and cost storage; the defaults target the "useful for navigation" middle.

### 9.2 FOLLOWED_BY derivation

Two ordered lookups of the event-time succession index per placed memory, finding its predecessor and successor in the policy's lane; links within `window_seconds` (default 1800). The weight decays linearly over the event-time gap, floored at `weight_min`. See §2.2 for the gates, the ordering mark and FORGET.

### 9.3 CAUSED derivation

Fed by the extractor rather than by ENCODE: a committed statement whose predicate is in `whitelist_qnames` and whose confidence clears `min_confidence` (default 0.6) is handed over, and the deriver projects it onto cause-memory → effect-memory edges. See §2.1.

### 9.4 DERIVED_FROM derivation

Every consolidated memory gets one `DERIVED_FROM` edge per source memory, written by the consolidation worker in the same pass that creates it. Without them provenance is lost. A default deployment creates no consolidated memories, so it creates none of these either.

## 10. Edge queries

Common edge query patterns, exposed via the planner / executor:

- "What memories did M cause?" → traverse outgoing `CAUSED`.
- "What memories caused M?" → traverse incoming `CAUSED`.
- "What's similar to M?" → traverse `SIMILAR_TO` (cheap; pre-computed).
- "What is M part of?" → traverse outgoing `PART_OF`, for whatever hierarchy the client linked.
- "What evidence supports M?" → traverse incoming `SUPPORTS`.
- "What contradicts M?" → traverse incoming `CONTRADICTS`.

These are not opcodes in the wire protocol; they're access patterns the operations dispatch through. See [05. Operations](../05_operations/00_purpose.md) for which operations use which patterns.

