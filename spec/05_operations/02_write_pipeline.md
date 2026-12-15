# 05.02 Write Pipeline

The write-side cognitive primitives: ENCODE (store), FORGET (delete), and LINK / UNLINK (relate). These share the single write path, whose four synchronous phases are `validate` → `embed` → `reserve` → `persist`; the ack is inside `persist`, at the WAL fsync. MATERIALIZE_PROCEDURAL (render a space's procedural memory) is documented at the end of this file: it is a structured read — no WAL record — but conceptually belongs with the per-primitive surface and is grouped here for that reason.

Every latency number in this file is a **design target**. No percentile in this
chapter has been measured; the only measured figures are the reference embedding
timings in §11, which are labelled as such.

## ENCODE

The ENCODE primitive: store a memory.

Delegated ENCODE requires a non-empty `act_as.subject` naming the contributing
end user. A missing subject returns `InvalidArgument` (0x0040) with
`details.field = "act_as.subject"`. Direct ENCODE uses the credential identity
as the contributor.

### 1. Semantic contract

```
ENCODE(text, session_id, request_id, occurred_at?, wait?, allow_duplicates?, act_as?)
  → EncodeResponse
```

The request expresses **intent only**: what to remember, which session it
belongs to, and when its content happened. The write router decides everything
mechanical — the memory's kind, its salience, whether the write deduplicates,
which edges get wired. A client cannot dictate that machinery, and there is no
request field through which to try.

Brain, in order:

1. **`validate`** — checks the text and the session, applies router policy (kind, salience), peeks the idempotency table.
2. **`embed`** — BGE-small → the 384-dimension vector.
3. **`reserve`** — mints the version-stamped `MemoryId` from the shard's slot counter.
4. **`persist`** — appends and **fsyncs the WAL** (the ack barrier), inserts the memory's HNSW point, commits the redb metadata row.

After the response, the memory is durable and its vector is in the semantic
index. What the write *derives* — the lexical index entry and the three post-ack
stages — is still settling; see §6 and §17a.

### 2. The arguments

#### text

The content to encode. UTF-8. Must contain at least one non-whitespace
character — the check is `trim().is_empty()`, so a lone space, a non-breaking
space and an ideographic space are all refused — and at most `MAX_TEXT_BYTES`
= 1 MiB (`crates/brain-planner/src/planner/encode.rs:31,115-131`).

The text is what's embedded; it determines the vector and thus where the memory
sits in the similarity space.

For text longer than the model's input window, the embedder truncates. The full
text is still stored; only the embedding is truncated.

#### speaker

Optional turn author. Validate and normalize it before embedding or reserving storage. The WAL carries the sealed speaker into the memory row, including on replay. Lexical indexing includes the name and extraction uses it as the reporter and to resolve first-person roles. Narrated actors retain their own identity.

#### session_id

The session the memory is filed under, as a resolved `SessionId`. There is no
name-resolution step and no auto-create on this field: a caller that wants a
named session calls `SESSION_CREATE` (idempotent, `act_as`-aware, carries an
optional `title`) and passes the id it gets back.

#### occurred_at_unix_nanos

Optional. The client's event time — see below.

#### wait

`ack` (the default) or `derived`. The one completion knob for writes. §17.

#### allow_duplicates

Default `false`. Opt **out** of content dedup — see §4a.

#### act_as

Optional effective identity. Under `act_as` both the idempotency key and the
shard-routing key are the effective `(namespace, space_id)`; see §4.

#### request_id

Required. A `RequestId` for idempotency. The same RequestId returns the original response for retries.

#### The space is not a request field

A memory's owning space comes from the connection's AUTH-time identity (or the
`act_as` target), never from the request body. `EncodeResponse.space_id` echoes
what the row was attributed to so a client can verify routing.

#### Kind, salience and edges are not request fields either

The router stamps the kind and the salience; the auto-edge and temporal-edge
stages wire the edges. `EncodeResponse` reports all three back
(`kind`, `salience`, `auto_edges_added` / `edges_out_count`).

`ENCODE_VECTOR_DIRECT` — the raw-vector variant for bulk import, where the
caller already owns the mechanical decisions — is the one write that *does*
carry `kind`, `salience_hint` and an inline `edges` list (at most
`max_edges_per_encode` = 64, each weight finite). It refuses
`kind: Consolidated` with an invalid-argument error, because only the
consolidation worker writes that kind.

#### Content deduplication (text ENCODE)

Text `ENCODE` deduplicates by default. Before allocating a slot, Brain consults the scoped session fingerprint index. The fingerprint covers the text and the normalized speaker when supplied. On a hit the existing `MemoryId` is returned and no new slot or WAL record is created.

This is distinct from `request_id` idempotency (§4), which dedupes exact *replays* by request identity; content dedup dedupes by *content identity*. Genuine near-duplicates that are **not** byte-identical (paraphrases, the same fact re-stated) are not collapsed here.

Two fields, opposite polarity, because the two paths have opposite defaults.
Text `ENCODE` carries `allow_duplicates: bool` (default `false`, so dedup is
**on**): set it when the same text is a genuinely distinct observation that must
coexist — the same fact re-stated at a different `occurred_at`.
`ENCODE_VECTOR_DIRECT` carries `deduplicate: bool` (default `false`, so dedup is
**off**), because a caller supplying raw vectors owns the "is this a duplicate"
decision.

#### occurred_at_unix_nanos

Optional, default `None`. The client's **event time** — when the memory's content actually happened — distinct from `created_at` (the server write time stamped during commit). Stored verbatim on the memory row, carried durably through the WAL so it survives recovery, and echoed back on `RECALL` as `MemoryResult.occurred_at_unix_nanos`. It does not affect dedup, slot allocation, or ranking in this slice; it is a recorded fact about the memory's timeline. See [`../02_data_model/02_memory.md`](../02_data_model/02_memory.md) §2 (`created_at` vs `occurred_at`). `ENCODE_VECTOR_DIRECT` has no such field.

### 3. The response

```rust
struct EncodeResponse {
    memory_id: MemoryId,
    was_deduplicated: bool,           // Fingerprint dedup hit (§4a)
    salience: f32,                    // Server-stamped salience
    auto_edges_added: u32,            // Derived edges that landed
    lsn: u64,                         // WAL position; chain `subscribe --start-lsn lsn+1`
    space_id: SpaceId,                // The space the row was attributed to
    session_id: SessionId,            // Echoes the request
    kind: MemoryKind,                 // What the router stamped
    created_at_unix_nanos: u64,       // Server write time
    edges_out_count: u32,             // Outgoing edges that survived
    embedding_model_fp: [u8; 16],     // The model that produced this vector
    pending_stages: Vec<StageKind>,   // The background stages this write queued
    has_active_schema: bool,          // Whether a user schema is declared for this write's scope
    trace: Option<EncodeTrace>,       // Populated only under `wait: derived` (§17)
}
```

The MemoryId is the agent's primary handle. Stable. Use it to refer to this memory in all future operations.

`lsn` plus `pending_stages` is the pair a client follows the write's derivation
with: the LSN says where to resume a subscription, the stage list says how many
`StageCompleted` events to expect. `has_active_schema` separates the two reasons
an extractor stage can report zero statements — no schema declares a matching
predicate (a deployment story) versus a schema is declared and this text had
nothing matching (a per-memory story).

`was_deduplicated` is `true` when Brain found a matching content fingerprint — always-on for text `ENCODE`, opt-in (`deduplicate = true`) for `ENCODE_VECTOR_DIRECT` (see §4a and [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §"Fingerprint deduplication"). Idempotency-replay does not set this flag — replay is transparent to the caller and returns whatever the original response carried.

### 4. Idempotency

If the same RequestId is sent twice (e.g., due to network retry):

- Brain returns the original response.
- No duplicate memory is created.
- No additional WAL record is written.

This is Brain's commitment: at-most-once execution per RequestId, with replay-safe responses. Idempotency replay is **transparent** — `was_deduplicated` reports whatever the original response carried, not whether the wire-level replay occurred.

**Under `act_as` the key is the effective identity, not the connection principal.** When a request carries the `act_as` field (a trusted service principal running the op on behalf of a tenant agent; defined in [`../04_wire_protocol/04_handshake.md`](../04_wire_protocol/04_handshake.md) §"Per-request identity (`act_as`)"), both the idempotency key **and** the shard-routing key MUST be scoped by the **effective** `(namespace, space_id)` — the identity named in `act_as` — never by the connection principal. This is a load-bearing safety rule, not an optimization. The idempotency key is otherwise the bare 16-byte RequestId: a single service principal issuing ops for many tenants over one shared connection could reuse a RequestId across distinct effective identities, and a bare-RequestId key would then **collide across tenants** — serving one tenant's cached acknowledgement to another. Because the idempotency pool and the connection are shared, the leak is invisible at the wire. Keying on the effective `(namespace_id, space_id)` + RequestId, and routing to the shard by the effective agent, makes the collision impossible: two tenants reusing one RequestId land on disjoint keys.

### 4a. Fingerprint deduplication

A distinct mechanism from §4 idempotency. Idempotency dedupes by *request identity* (same `RequestId`); fingerprint dedup dedupes by *content identity* (same `BLAKE3(text)` under the same `space_id` + `session_id`).

On for every text `ENCODE` unless the request sets `allow_duplicates = true`. On a hit:

- Brain returns the existing `MemoryId` for the matched memory.
- No new slot is allocated, no WAL record is written, no HNSW node is inserted.
- `EncodeResponse.was_deduplicated = true`.

On a miss (or with `allow_duplicates = true`): the normal allocation path runs, the new memory's fingerprint is inserted into the per-`(shard, space_id, session_id)` index, and `was_deduplicated = false`.

Only **Active** memories can dedup. Tombstoned and reclaimed memories are evicted from the fingerprint index in the same write transaction as the FORGET / reclamation, so a dedup lookup never returns a memory that RECALL would not find.

Full design: [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §"Fingerprint deduplication".

### 5. The "what gets stored" question

After ENCODE, Brain has:

- The sealed vector row in redb.
- The text (in the `texts` table).
- The metadata (in the `memories` table).
- Edges (in the edge tables).
- A WAL record describing the encode.

The text and vector together let Brain serve future queries. The metadata describes what the memory is.

#### Session exchange publication

Applying a new explicitly sessioned memory advances the generation's session
ordinal, creates its exchange when an eligible previous turn exists, and
completes the previous turn's exchange. Applying the same WAL in order
reproduces the ordinals and membership. Exchange membership and reverse
postings commit with the memory in redb. FORGET invalidates every exchange
containing the forgotten source in its own write transaction. An affected
anchor can retain its other immediate neighbour, if present. Exchange
materialization uses stored metadata and makes no model calls.

### 6. The "what gets searched" question

After ENCODE, the new memory's vector is **in the semantic index before the ack
returns**. The HNSW insert runs inside the write submission, before the metadata
commit and before the ack
(`crates/brain-ops/src/writer/submit.rs:339-349`), and the index serves the fresh
vector out of a pending buffer at exact cosine until a later flush folds it into
the main graph. There is no publication lag and nothing to opt into.

**That is not the same as "the next RECALL returns it."** RECALL fuses three
lanes, and the lexical lane's entry for the new memory rides a group commit —
whichever of `[index] tantivy_commit_n` (256 writes) or `tantivy_commit_ms`
(1 s) trips first. Until it lands, the lane contributes nothing for this memory,
and when it lands it changes how RRF ranks the whole pool. Measured against a
single ENCODE followed immediately by a RECALL, the fresh memory comes back on
the **first** call **47 times out of 57**. State that figure; do not promise
immediate recall visibility.

What is also not yet visible is the rest of what the write **derives**: the
auto-edge / temporal-edge / extractor stages. Those announce themselves —
see §17e and [`07_consistency.md`](07_consistency.md) §3.

### 7. Failure modes

#### `InvalidArgument` (0x0040)

Whitespace-only text, text over 1 MiB, or a malformed session reference. The
encode fails; no memory is created.

#### `EmbeddingError` (0x0083)

The embedder couldn't produce a vector (model unavailable, inference fault). The
encode fails; no memory is created.

#### `LlmCredentialMissing` (0x0066)

The owning namespace has no usable LLM provider credential. The extractor's LLM
tier needs one, so the write is refused **at admission** rather than storing a
memory that can never be grounded. Category `Conflict`; terminal, not
retryable. A credential that could not be *resolved* is the other case: the
write lands, and the extractor stage reports `Failed` with a reason.

#### `IdempotencyConflict` (0x0060)

The same `RequestId` arrived with a different request body. §4.

#### `OutOfSlots` (0x0070) / `OutOfDisk` (0x0071)

The shard cannot allocate. Category `ResourceExhausted`.

#### `RateLimited` (0x0073)

The shard is shedding. Brain enforces no per-space quota of its own — the
engine's internal quota condition maps to this wire code, and a deployment's own
limits are applied in front of it (06_admin §10).

#### What is *not* a failure mode

There is no per-session memory cap, so no `ContextLimitReached`. There is no
edge list on a text `ENCODE`, so neither a bad-target nor a too-many-edges
refusal is reachable from this op; both belong to `ENCODE_VECTOR_DIRECT`, where
an edge whose target is missing is dropped silently and the surviving count is
reported in `edges_out_count`.

### 8. Sessions carry no write defaults

A session is a grouping, not a template. It holds an optional `title` and
nothing a write inherits: no default kind, no default salience, no metadata
defaults. Two memories in the same session can be stamped different kinds,
because the router reads the text, not the session.

There is nothing for a write to inherit *and* nothing for it to override — the
request has no `kind` field to put an override in.

### 9. Sessions are created explicitly

`ENCODE` takes a resolved `SessionId`, so there is no name for it to create a
session from. `SESSION_CREATE` is the op that makes one: a tenant-facing wire
op, `act_as`-aware, idempotent, and carrying an optional `title`. A client
creates the session once and reuses the id.

Session 0 is the space's default session and always exists, so a client with no
session structure of its own has an id to pass without calling anything.

### 10. The "small text" case

For very short texts (a few words), the embedding is still meaningful but less informative. RECALL on short cues is also less precise.

The minimum is one non-whitespace character: a lone space is refused, a lone
letter is accepted. Above that the agent decides what's worth encoding.

### 11. Reference latency measurements

There is no hardware-independent latency promise for text ENCODE. The latency
is dominated by CPU embedding, whose cost depends on the model and on the
machine. As a reference measurement, `bge-small-en-v1.5` (BERT, 33M parameters,
f32, 127 MB, 384 dimensions) took 16.8 ms for a 9-word text at an intra-op
width of one, and about 51 ms for the same text at a width of 10, on aarch64
Linux in the devcontainer with 10 CPUs exposed. A roughly 500-token text took
about 652 ms.

The forward pass is offloaded off the shard's reactor through
`glommio::executor().spawn_blocking`. That executor's blocking pool is a single
thread pinned to the shard's own CPU, so the reactor is free to run other tasks
while the model runs, but the embed and the reactor share one core. The offload
buys a thread, not a core.

Shards are the unit of parallelism, so widening the intra-op split inside one
embed only steals cores from other shards. Measured in isolation on a 10-CPU
box, 4 shards sustained 266, 258, 235 and 203 embeds per second at intra-op
widths of 1, 2, 4 and 8; 9 shards sustained 586, 573 and 551 at widths of 1, 2
and 4 — throughput falls as the width rises. The width is derived from the
machine; it is not an operator knob.

The offload keeps the shard responsive while an embed runs: a probe measured
alongside a saturating embed load showed a p95 inflation of 1.00-1.02 across
every arm.

These are reference measurements, not SLOs; measure the deployment hardware
when setting operational expectations. Cache hits avoid inference and have a
different, local cost.

There is **no batch-encode opcode**: one `ENCODE` carries one text. What is
batched is the WAL fsync — concurrent writes fold into one `fdatasync` through
group commit — so throughput rises with concurrency, not with batch size, and
the embedding cost above is paid per memory either way.

### 12. The "encode-and-recall" loop

A common pattern:

```
brain.encode("first thing", request_id=1)
brain.encode("second thing", request_id=2)
results = brain.recall("things")
```

There is no consistency argument to pass and no window in which a write is
lost: both memories are committed and both vectors are in the index. Whether the
recall *returns* them on its first call is a ranking question, not a durability
one — the lexical lane's entries may not have group-committed yet, which is why
the measured figure is 47 of 57 rather than 57 of 57 (§6). A loop that must see
its own write either retries the recall or waits for the write's stages.

If the recall depends on what those writes *derived* — the entities extracted from them, or the edges between them — wait for the stages instead: `wait: derived` on the encode, or a `memory_ids`-scoped SUBSCRIBE (§17e).

### 13. Space and session ownership

A memory belongs to exactly one space and one session. Cross-space relationships are not expressible at all — a space is a hard wall. Cross-session relationships within one space need explicit edges, which may span sessions freely.

This means a memory can't be "shared" between spaces — each agent has its own memory store. If a single piece of text is relevant to multiple agents, each encodes its own copy.

This is a deliberate design. Cross-agent memory sharing has complex semantics (who can update what, who can forget) and isn't a use case Brain optimizes for.

### 14. `Consolidated` is not reachable from a client write

The three memory kinds are a closed set: `Episodic`, `Semantic`, `Consolidated`.
The router stamps one of the first two on every text `ENCODE`; `Consolidated` is
the consolidation worker's kind and nothing else writes it. A client cannot ask
for it, because `ENCODE` carries no `kind` field at all —
`ENCODE_VECTOR_DIRECT`, which does, refuses it with an invalid-argument error.

In the shipped image nothing produces it either:
`[summarizer] backend = "disabled"`, and a backend needs a `summarizer-llm` or
`summarizer-ollama` build. A client that wants a summary memory writes it as an
ordinary memory and links it.

### 15. The encode is a "single-write commit"

ENCODE is one atomic operation. After it succeeds:

- The memory exists.
- All specified edges (that were valid) exist.
- The metadata is current.

If the encode fails, none of these exist (partial state isn't visible to other clients).

### 16. The "encode fails partway" guarantee

If Brain crashes between WAL fsync and the ack:

- The memory is durable (in the WAL).
- Brain's in-memory state may be incomplete.
- On recovery, the WAL is replayed; the memory becomes fully visible.
- The client may see a network error; on retry with the same RequestId, the cached response is returned.

So the agent never sees a half-encoded memory.

### 17. The ENCODE write-analysis trace (`wait = derived`)

ENCODE completion is governed by a single argument, `EncodeRequest.wait`
([`WaitMode`]) — the one write knob (see the API convention below). It has two
values:

- **`ack`** (the default, omitted from the wire map): the handler returns as
  soon as the WAL record is durable — the synchronous ack. The async derivation
  runs in the background and flows through SUBSCRIBE; the response carries `lsn`
  + `pending_stages` and `trace` is `None`. The hot path pays nothing: no
  timestamps, no bus receiver, no drain wait.
- **`derived`**: the handler blocks until the async derivation completes, then
  returns a populated `EncodeTrace` — the full per-stage timeline **plus the
  concrete output each stage produced** (embedding vector, stored record,
  analyzed keyword terms, entities / statements / relations / graph), so a caller inspects *what was built* at every step, not
  just how long it took. Bounded by the shard's trace drain window; a stalled
  worker can't hang the call (stragglers → `Timeout`, still land in
  `MEMORY_INSPECT`).

**API convention — `wait` for writes, `trace` for reads.** A write's completion
timing and its observability payload are one decision: the only reason to wait
for async derivation is to observe it, and the only way to observe it is to
wait — so writes carry a single `wait` enum (its payload follows its timing). A
read (RECALL / PLAN / REASON) is fully synchronous with nothing to wait for, so
it carries `trace: bool`, a pure observability toggle with no timing effect. No
op carries both.

#### 17a. The pipeline the trace describes — synchronous then asynchronous

The write is two phases split by the **acknowledgement barrier** (WAL fsync).
Everything up to and including `persist` is synchronous — the handler blocks and
the client's `EncodeResponse` is not sent until it completes. Everything after is
asynchronous derivation, enqueued post-commit and settled by per-shard workers;
it is observable live on SUBSCRIBE keyed by the write's `lsn`.

**Synchronous phases** (in execution order):

| Phase | What it does | Stage output (`artifact`) |
|---|---|---|
| `validate` | Input validation + router policy (kind, salience); idempotency peek. | — |
| `embed` | BGE-small → the 384-dim vector (the memory's semantic key). | the embedding `vector` |
| `reserve` | Allocates the arena slot + mints the version-stamped `MemoryId`. | (id in `detail`) |
| `persist` | Writes the vector to the arena, **fsyncs the WAL** (the ack barrier), commits the redb metadata row, inserts the memory HNSW point. | the redb `record` (id, kind, salience, created/occurred time, vector dim, text length, lsn) |

**Asynchronous stages** (post-ack; the three first-class `StageKind`s that emit
`StageCompleted` events):

| Stage | `StageKind` | What it does | Stage output (`artifact`) |
|---|---|---|---|
| `auto_edge` | `AutoEdge` | HNSW k-NN of the new vector → `SimilarTo` edges. | edges (in `graph`) |
| `temporal_edge` | `TemporalEdge` | Session adjacency → `FollowedBy` edges. | edges (in `graph`) |
| `extractor` | `Extractor` | Three-tier pipeline (pattern → classifier → LLM): entities, statements, relations → the typed graph; statement-text indexing. | the knowledge `graph` (nodes + edges), plus the `keyword_fields` (analyzed text-index terms) |

One derivation runs asynchronously but is **not** a `StageKind` (it does not
emit `StageCompleted`): the `memory_text` tantivy index upsert. Its output
isn't captured as a stage artifact.

See [04. Wire Protocol](../04_wire_protocol/05_frame_layouts.md) §43.2 for
the `StageCompleted` payload shapes and §17e below for the live-progress
pattern built on top of them.

**Every stage reports an outcome, and `Empty` is not `Failed`.** A stage that
ran and found nothing to write, and a stage that could not run at all, both
produce zero counts; the counts alone cannot tell them apart, and the
difference is the whole story — the first is a property of this memory's
content, the second is a broken or unconfigured deployment. Each
`StageCompleted` therefore carries a `StageOutcome` (`Ok` / `Empty` /
`Failed`) alongside its payload, and a failed stage carries the reason in
`error_message`. This is how a client learns that extraction was skipped
because the namespace's LLM credential could not be resolved rather than
because the text yielded nothing.

#### 17b. The per-stage artifact contract

Each `EncodeTraceStage` carries an optional `artifact: EncodeStageArtifact` — a
per-stage output bag; every field is optional and a stage populates only what it
generated:

```rust
struct EncodeStageArtifact {
    vector: Vec<f32>,                       // embed → the full embedding
    record: Option<EncodeStageRecord>,      // persist → the redb row
    keyword_fields: Vec<EncodeStageKeywordField>, // text index → analyzed terms per field
    graph: Option<EncodeStageGraph>,        // extractor → nodes + edges (renderable graph)
}

struct EncodeStageRecord {                  // the durable metadata row
    memory_id: [u8; 16], kind: u8, salience: f32,
    created_at_unix_nanos: u64, occurred_at_unix_nanos: u64,
    vector_dim: u32, text_len: u32, lsn: u64,
}
struct EncodeStageKeywordField { field: String, terms: Vec<String> }
struct EncodeStageGraph { nodes: Vec<EncodeGraphNode>, edges: Vec<EncodeGraphEdge> }
struct EncodeGraphNode { id: [u8;16], name: String, kind: String, type_qname: String }
struct EncodeGraphEdge { source: [u8;16], target: [u8;16], predicate: String, kind: String, confidence: f32 }
```

The top-level `EncodeTrace.artifacts` still carries the resolved
entities/statements/relations/indexes/dedup summary (unchanged); the per-stage
`artifact` is the finer-grained "what this step emitted" view layered on top.

#### 17c. The synchronous drain window

With `wait: derived` the handler, after the durable ack, waits up to the shard's
`encode_trace_drain_window` (an `OpsContext` field, 35 s by default — not a TOML
key) for this write's async stages to publish their `StageCompleted` events,
then resolves the artifacts they produced and returns the whole timeline in one
response. A stage that does not finish inside the window is recorded with status
`Timeout` (its `StageCompleted` still arrives on SUBSCRIBE later). The wait is
additive convenience for the opted-in caller; the async stages run identically
whether or not anyone asked for the timeline.

#### 17d. Durable per-memory inspection (`MEMORY_INSPECT`)

Inspection assembles the durable Record, Keywords, Graph and Questions
sections from `memory_artifact_sections` (`ARTIFACT_SECTIONS_TABLE`). The
17-byte key is the memory ID followed by a section byte. Sections are
independently sealed and can be published separately. Inspection re-tokenizes
text for its returned keywords and reads the stored embedding separately
when requested.
([Section writer](../../crates/brain-metadata/src/tables/memory_payload.rs#L1265),
[inspect projection](../../crates/brain-ops/src/handlers/memory_inspect.rs#L312).)

Question-vector publication is tracked internally as `QuestionVectors`
(persisted byte 7). Settlement accepts it as a successor of extraction
completion when a revision has questions to publish. The seven-value
`ReportedStage` projects it as extraction in pipeline summaries, status
counts, list and detail rows, failures and lifecycle subscriptions.
([Settlement stage and projection](../../crates/brain-metadata/src/space_settlement.rs#L84),
[successor validation](../../crates/brain-metadata/src/space_settlement.rs#L1165).)

#### 17e. The recommended live-progress pattern (`wait: ack` + scoped SUBSCRIBE)

A client wanting genuine per-stage progress on a write — not the batched,
post-hoc view `wait: derived` gives, and without paying its blocking cost —
combines two calls instead of leaning on `wait` alone:

1. `ENCODE` with `wait: ack` (the default). The handler returns as soon as
   the WAL record is durable, with `memory_id` and `lsn` in hand, before any
   async stage has even started.
2. Immediately `SUBSCRIBE` with `filter.memory_ids: [that memory_id]` (no
   other filter dimension is needed — the stream only ever concerns this one
   write). Each of the three async stages (`auto_edge`, `temporal_edge`,
   `extractor`) publishes its own `StageCompleted` event (§43.2 of
   [04. Wire Protocol](../04_wire_protocol/05_frame_layouts.md)) onto the
   same event bus the instant it commits; the client renders each as it
   arrives instead of waiting for all of them. Because the three stages are
   independent background workers, they do **not** complete in a fixed
   order — a client MUST NOT assume `auto_edge` → `temporal_edge` →
   `extractor` sequencing.
3. The client considers the write's derivation complete once it has received
   a `StageCompleted` for every `StageKind` in `pending_stages`, or applies its own bounded
   timeout as a safety cap. A stage that doesn't report within the timeout
   should be surfaced honestly as "unknown" / "timed out" — never silently
   marked complete.

If the connection is a shared service-principal pool (one credential, many
tenants), scope the SUBSCRIBE the same way any other op does: pass `act_as`
(see [04. Wire Protocol](../04_wire_protocol/04_handshake.md) §10a and
[05_subscribe.md](05_subscribe.md) §22) naming the effective
`(namespace, space_id)` the subscription should observe.

This is a general-purpose pattern, not tied to any particular client — any
caller that wants live write-pipeline observability without the blocking
cost of `wait: derived` should use it.

## FORGET

The FORGET primitive: delete a memory.

### 1. Semantic contract

```
FORGET(memory_id, mode, request_id, txn_id?, act_as?) → ForgetResponse
```

**One memory per call.** `FORGET` names a single `MemoryId`; there is no id
list, no filter form and no bulk mode. A caller forgetting many memories issues
many calls. The two bulk teardowns that do exist are different operations:
`SESSION_DELETE` (cascades one session's memories and their graph rows) and
`SPACE_DELETE` (cascades a whole space).

Brain:

1. Marks the memory as tombstoned, and marks its id in the index's tombstone set so the very next search filters it.
2. In `Hard` mode, deletes the text row, the write-artifact bundle and the durable embedding row, and marks matching arena metadata.
3. After the grace window, the slot-reclamation worker deletes the row, its adjacent edges, its text and its write-artifact bundle, and retires the slot.

After FORGET succeeds, the memory is invisible to future RECALL, PLAN, and REASON.

### 2. The arguments

#### memory_id

The one memory to forget, as a `MemoryId`. A memory owned by another tenant, and
a memory that never existed, are the same observation: an id never leaks
cross-tenant.

#### mode

Either `Soft` or `Hard`:

- **Soft** (default): tombstone the memory; data remains for the grace period (default 7 days), then is reclaimed.
- **Hard**: tombstone AND immediately zero the vector and text.

Soft is the default — it allows undo within the grace period.

Hard is for compliance use cases (right-to-be-forgotten, sensitive data deletion).

#### request_id

Required. Provides idempotency.

### 3. The response

```rust
struct ForgetResponse {
    memory_id: MemoryId,
    was_already_forgotten: bool,     // The memory was tombstoned before this call
    edges_removed: u32,              // Adjacent edges torn down
    restore_until: Option<u64>,      // Unix nanoseconds, null for hard forget
}
```

A soft FORGET returns the server-computed `restore_until`. The same
restore deadline governs the forgotten row, census, cascade, reclamation
and RESTORE admission.

### 4. Idempotency

If the same RequestId is sent twice, Brain replays the original response. No double-forget.

Forgetting an already-forgotten memory is a no-op, reported as
`was_already_forgotten = true`; not an error.

### 5. The "soft forget" lifecycle

```
soft FORGET → tombstoned (active = false)
              ↓ (grace window, 7 days by default)
              reclaimed — row, text, adjacent edges and artifact bundle deleted
              ↓
              slot retired: its id is never minted again
```

During the grace period:
- The memory doesn't appear in search results.
- The memory's MemoryId returns "not found" if queried directly (or returns the tombstoned record with `active=false`, depending on the operation).
- An authorized caller can recover the memory with native RESTORE before `restore_until`.

After grace:
- The metadata row, the stored text, the adjacent edges and the write-artifact bundle are deleted.
- The slot is **retired, not freed.** Slot ids are minted from a monotonic counter and never reused; reclamation records the slot's next version in `SLOT_VERSIONS` so that even after a restart re-seeds the counter from the surviving high-water mark, the reclaimed id cannot be handed out again.
- The MemoryId is permanently invalid, and no future memory can collide with it.
- The memory's HNSW node is already excluded (it was tombstoned when the FORGET committed); the node itself is dropped from the graph at the next HNSW maintenance rebuild. Reclamation does not touch the index.

### 6. The "hard forget" lifecycle

```
hard FORGET → tombstoned
            + text row, artifact bundle and memory_vectors row deleted
            + arena slot's 384 floats zeroed
              ↓ (grace window, 7 days by default)
              reclaimed — remaining row and adjacent edges deleted, slot retired
```

The data is gone immediately. The grace window controls row teardown,
and RESTORE returns `hard_forgotten` while the hard tombstone is retained.

Hard forget is irreversible. Use carefully.

### 7. The cascading question

When a memory is forgotten, what happens to:

#### Edges

Edges referencing the forgotten memory become "stale":

- Outgoing edges: tombstoned (the source is gone).
- Incoming edges: tombstoned.

Tombstoned edges are eventually cleaned up by maintenance workers.

Queries during the cleanup window may see edges that lead nowhere — they skip them.

#### Memories that DERIVED_FROM the forgotten

These keep existing. The DERIVED_FROM edge becomes a dangling reference (the source is gone). The derived memory stands on its own; only its provenance is lost.

Brain considered cascading FORGET (also forget memories DERIVED_FROM the target). Rejected — it's surprising semantics. The agent must request explicit cascade if desired.

#### Consolidations

Consolidated memories aren't auto-forgotten when their sources are. The Consolidated stands as its own memory.

### 8. There is no filter forget

`FORGET` takes one id. There is no `ForgetFilter`, no salience predicate and no
session predicate on this op, so "forget everything below salience 0.1" is not
expressible as a single call — and salience decays on a schedule the caller does
not control, which is why it is not a deletion criterion.

A caller that wants a salience-shaped sweep enumerates with `MEMORY_LIST`
(which does carry a salience range filter) and forgets the ids it chooses, one
call each.

### 9. The "session delete" pattern

To delete an entire session, use `SESSION_DELETE`. It is the only op that does
this: it cascades the session's memories and their graph rows, soft by default
with the usual grace (`hard = true` zeroes immediately), reports
`memories_forgotten`, and refuses the default session 0.

There is nothing to pair it with — no per-session `FORGET` sweep to run first,
and nothing on the admin plane that deletes a session.

### 10. The "agent delete" pattern

Deleting a space is the wire op `SPACE_DELETE` (0x0072), not an admin HTTP
route; the admin plane registers no `/v1/spaces` route and answers 404.

```
SPACE_DELETE(request_id, act_as?) → { space, existed, memories_forgotten }
```

The request carries no space name: it erases the caller's own space, resolved
from the API key or from `act_as`. The key needs the `FORGET` permission; no
admin secret is involved. The erase is hard and is committed through the shard's
writer, with the WAL record durable before the ack. The response echoes the
space string, `existed` (false when the space had no registry row to remove)
and the number of memories forgotten. The response is sent after the erase is
committed, and the request has only `request_id` and `act_as`, so there is no
`force` flag. `SPACE_CREATE` refuses to re-create a
deleted space name with `StateConflict`.

### 11. Latency

Design targets, not measurements — no FORGET percentile has been measured:

- p50 target: ~1 ms.
- p99 target: ~5 ms.

Cost is dominated by the WAL fsync, so it does not scale with the memory's size.
`FORGET` takes one id per call, so there is no batch figure to quote: forgetting
*n* memories costs *n* calls, each paying its own round trip and sharing the
shard's group commit.

### 12. The "dangling reference" semantic

After FORGET, an agent that holds the MemoryId externally:

- Can't RECALL it (it's tombstoned, and the index filters the id from the very next search).
- Can't LINK to or from it (it's not a valid endpoint).
- Receives `MemoryNotFound` from `MEMORY_INSPECT`.

There is no client op that changes a memory's kind: `KindChanged` is a
background-worker event, and the matching WAL record has no wire opcode behind
it. The agent should treat held MemoryIds as potentially-stale and check with
`MEMORY_INSPECT` before using one.

### 13. The "undo" facility

Native RESTORE requires FORGET on the memory's exact (namespace, space)
and the original subject. A soft tombstone before its deadline can be
restored by undoing the soft-forget cascade. A successful transition
returns `restored` and publishes a restored notice. An active memory returns
`already_active`. A retained tombstone returns `hard_forgotten` after a
hard forget or `restore_window_closed` when its soft deadline has been
reached, even if reclaim has yet to run. An absent or foreign row returns
`MemoryNotFound`.

See [keyed RESTORE and REEXTRACT retries](#keyed-restore-and-reextract-retries)
for replay. See the [restore handler](../../crates/brain-server/src/shard/space_operations/admin.rs#L135)
and [native restore coverage](../../crates/brain-server/tests/memories_restore.rs#L61).

### 14. Failure modes

#### `MemoryNotFound` (0x0050)

The MemoryId doesn't exist on this shard — it never did, it belongs to another
tenant, or it was reclaimed past grace. The three are deliberately
indistinguishable, so an id cannot be used to probe for another tenant's data.

#### `IdempotencyConflict` (0x0060)

The same `RequestId` arrived with a different `(memory_id, mode)` pair.

#### `InvalidArgument` (0x0040)

A malformed id or an out-of-range mode.

#### What is *not* a failure mode

A memory already tombstoned is not an error — the response reports
`was_already_forgotten = true`. There is no cross-client lock to conflict on
either: a transaction's buffered writes are private until its commit, and
commits serialize structurally on the shard's executor (see
[`04_transactions.md`](04_transactions.md) §8), so a FORGET never waits on
another client's transaction.

### 15. The privacy guarantee

Hard FORGET deletes the sealed TEXTS, artifact and MEMORY_VECTORS rows in
the same transaction as its hard tombstone. Soft FORGET retains those rows
during grace. After commit, a matching occupied arena slot is marked
TOMBSTONED and HARD_FORGOTTEN; the arena holds metadata only.

Row deletion is not an in-place overwrite or a guarantee of physical erasure
from old snapshots, WAL segments or database pages. Encryption-key erasure
and snapshot retention have their own contracts. Replay copies or removes
sealed payloads and never writes a plaintext embedding into the arena.

### 16. The reclamation timing

The `memory.forget_grace` setting is in whole seconds and defaults to
seven days. The server resolves it at startup and reports it in the memory
configuration summary. A periodic reclaim can remove eligible rows after
the deadline. Restore is refused at or after the instant of soft forget plus the
configured grace, including when reclamation has yet to run.

See the [memory configuration](../../crates/brain-server/src/config/mod.rs#L207)
and [restore deadline fixture](../../crates/brain-server/tests/memories_restore.rs#L157).

### 17. A stale MemoryId cannot point at someone else's memory

A held id never comes to mean a different memory, because slot ids are retired
rather than recycled: an `ENCODE` mints a fresh slot from a monotonic counter,
and reclamation writes a `SLOT_VERSIONS` high-water row above the slot it just
freed so that a restart re-seeding the counter cannot hand the id out again.

A FORGET against a reclaimed id is therefore `MemoryNotFound`, permanently — not
a hit on whatever memory inherited the slot. The version field in the id is what
makes that true even in the one case the row itself is gone.

### 18. The audit trail

FORGET operations are logged in the WAL (and visible in SUBSCRIBE). Operators can audit who forgot what when.

This is essential for compliance — "show me all forgets in the last 30 days".

### 19. The "forget for compliance" workflow

A typical right-to-be-forgotten flow:

```
1. Identify memories: brain.recall("user X's data", filter=...)
2. Hard forget: brain.forget(memory_ids, mode=Hard)
3. Verify: brain.recall("user X's data") returns empty
4. Audit log entry confirms.
```

Brain's hard forget zeros the bytes; the audit log preserves the forget event itself (the memory's text is gone, but the fact that something was forgotten remains).

### 20. Limits and caps

`FORGET` carries one id, so the per-request cap is one memory. Brain enforces no
per-space rate limit of its own — a deployment's own limiter sits in front of it,
and the engine's shed condition surfaces as `RateLimited` (0x0073).

What bounds a bulk deletion is therefore the caller's own call rate, plus the two
cascade ops that delete a whole session (`SESSION_DELETE`) or a whole space
(`SPACE_DELETE`) in one request.

## MEMORY_SUPERSEDE and REEXTRACT

MEMORY_SUPERSEDE requires ENCODE and FORGET and writes the replacement,
marks the predecessor superseded, and records the two chain directions in
one durable transaction. RECALL's default `state: current` excludes the
superseded predecessor, and `state: superseded` returns it. A
committed replacement publishes the normal encoded event and a superseded
journal notice. Replay with the same idempotency key returns the committed
result. Concurrent requests with distinct keys compete for the predecessor.
Only one can replace it, and the loser receives `already_superseded`.
A forgotten predecessor returns `forgotten`.

ENCODE and MEMORY_SUPERSEDE record the authenticated connection principal's
key ID and optional opaque `client_request_id` from the request envelope.
The ID is 1–128 UTF-8 bytes. The memory detail source carries those values
when present, plus the session ID and ordinal.

See the [supersede handler](../../crates/brain-server/src/shard/space_operations/encode.rs#L330),
[source attribution](../../crates/brain-server/src/shard/space_operations/encode.rs#L916),
[ENCODE request fixture](../../crates/brain-protocol/tests/conformance/corpus/req_encode.json),
[supersede request fixture](../../crates/brain-protocol/tests/conformance/corpus/req_memory_supersede.json),
and [native race and replay case](../../crates/brain-server/tests/memories_lifecycle.rs#L216).

REEXTRACT requires ENCODE and the memory's subject in the effective space. A failed
or skipped extraction can return `queued` and the durable write LSN for
the retry. A memory with committed extraction returns `already_extracted`
and its write LSN. An already queued retry returns `queued` with its existing
write LSN. A forgotten memory returns `forgotten`. Queue admission
and the retry's durable state commit together. Follow the retry on
[SUBSCRIBE](05_subscribe.md#3-lifecycle-events). Backfill classifies candidates
per memory, so an already-extracted or forgotten candidate can be skipped
while other candidates are queued.

See the [re-extract handler](../../crates/brain-server/src/shard/space_operations/admin.rs#L185),
[response fixture](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_reextract.json)
and [backfill abort and retry case](../../crates/brain-workers/tests/backfill.rs#L236).

### Keyed RESTORE and REEXTRACT retries

The operation key is the request identity: the envelope's
`idempotency_key`, or the server request ID when the key is absent. The
request is the memory ID and the effective subject in the exact
(namespace, space).

- The same key with the same request returns the recorded response with
  `replayed=true` in the receipt and changes nothing.
- The same key with a different request is refused with
  `IdempotencyConflict`. A key whose recorded response is no longer held is
  refused the same way.
- No-effect answers are recorded too: `already_active`,
  `already_extracted` and an already queued `queued` replay as first
  answered.
- The recorded response commits in the same durable transaction as the
  effect, and expires with that transaction's receipt. The space retains
  at most 4096 transaction receipts, lowest LSN evicted first.
- Bulk re-extract selectors and an operator restore without a caller
  record no response. Each run classifies the memories again.

See the [replay check](../../crates/brain-server/src/shard/space_operations/admin.rs#L128),
[response store](../../crates/brain-metadata/src/space_txn_receipt.rs#L111)
and [native replay case](../../crates/brain-server/src/shard/space_operations/admin.rs#L981).

## LINK and UNLINK

LINK creates an edge between two memories. UNLINK removes one.

### 1. LINK semantic contract

```
LINK(source, target, kind, weight, request_id, txn_id?, act_as?) → LinkResponse
```

Brain:

1. Validates that source and target exist and belong to the caller's space.
2. Inserts the edge into `edges` and `edges_reverse`.
3. Updates the denormalised edge counts on both endpoints.
4. Writes a WAL record and fsyncs it.

After LINK the edge row is committed. PLAN and REASON traverse committed rows,
but the graph retriever's view of a brand-new edge lags its commit — see
[`07_consistency.md`](07_consistency.md) §8.

### 2. The arguments

#### source

The MemoryId at the source of the edge.

#### target

The MemoryId at the target of the edge.

#### kind

One of the eight edge kinds:

- `CAUSED` — source led to target (causal precedence).
- `FOLLOWED_BY` — source then target (temporal sequence).
- `DERIVED_FROM` — target was derived from source.
- `SIMILAR_TO` — semantic similarity (often auto-derived).
- `CONTRADICTS` — they oppose each other.
- `SUPPORTS` — source supports target's claim.
- `REFERENCES` — source mentions target.
- `PART_OF` — source is part of target.

#### weight

f32 in [0, 1] for every kind except `Contradicts`, whose range is [-1, 1].

Higher weight = higher confidence in the relationship.

#### request_id

Required. Idempotency.

#### An edge carries no metadata

`LinkRequest` has no metadata map, and neither does the stored edge. An edge is
exactly `(source, kind, target, weight)` plus its origin. Annotations about a
relationship belong on the typed graph — a `Statement` or a typed `Relation`,
which do carry structured attributes and are queryable — not on a memory edge.

### 3. The response

```rust
struct LinkResponse {
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
    weight: f32,
    created_at_unix_nanos: u64,
    already_existed: bool,       // true when LINK overwrote an existing edge's weight
}
```

There is **no edge id**. An edge is identified by its `(source, kind, target)`
triple and nothing else — that triple is the storage key — so the response
echoes the triple rather than minting a handle. A second LINK on the same triple
overwrites the first's weight and reports `already_existed = true`.

### 4. UNLINK semantic contract

```
UNLINK(source, target, kind, request_id) → UnlinkResponse
```

Brain:

1. Removes the edge from `edges` and `edges_reverse`.
2. Decrements the denormalised edge counts.
3. Writes a WAL record and fsyncs it.

### 5. UNLINK arguments

Same identifying triple as LINK: source, target, kind. The triple uniquely identifies the edge.

```rust
struct UnlinkResponse {
    removed: bool,         // True if edge existed and was removed
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
}
```

If the edge doesn't exist, `removed: false` and no error. UNLINK is idempotent — re-unlinking a non-existent edge is a no-op.

### 6. Edge uniqueness

Each (source, kind, target) triple has at most one edge. Re-LINK overwrites:

```
brain.link(A, B, CAUSED, weight=0.5)    // creates
brain.link(A, B, CAUSED, weight=0.8)    // updates weight to 0.8
```

`EdgeKind` is a **closed set of eight** — there is no way to coin a ninth, so
"use a different kind" only works while one of the eight is still unused between
that pair. An application that genuinely needs several parallel relationships
between the same two things models them on the typed graph, where relation types
are an open, tenant-declared vocabulary.

### 7. Edge direction

Edges are directed. `LINK(A, B, CAUSED)` is different from `LINK(B, A, CAUSED)`:

- The first says A caused B.
- The second says B caused A.

Some edge kinds have implicit reverse semantics (e.g., A CAUSED B implies B was caused-by A), but the storage is directed. PLAN and REASON consider both directions during traversal.

For SIMILAR_TO (which is symmetric), the convention is to LINK in one direction (typically lower-ID → higher-ID). Brain doesn't enforce this; it's an agent convention.

### 8. Edge weight semantics

The weight is a hint:

- 1.0: strong / certain.
- 0.5: moderate.
- 0.1: weak.

Used in:
- PLAN's path scoring.
- REASON's evidence scoring.
- Maintenance heuristics (low-weight edges may be pruned over time; not currently implemented).

The weight is opaque to Brain beyond these uses. Agents are free to use it as they see fit.

### 9. Edge-creation patterns

#### Derived by the write

The usual case needs no call at all: the `AutoEdge` and `TemporalEdge` stages
wire `SimilarTo` and `FollowedBy` on every write, and the extractor stage builds
the typed graph. `EncodeResponse.auto_edges_added` reports how many landed.

#### Post-encode LINK

```
memory_id = brain.encode(text)
brain.link(memory_id, related_id, kind=SimilarTo)
```

Two operations, and the only way for a client to assert a memory edge. The LINK
can be at any time after both memories exist.

#### Inline, on the raw-vector path only

```
brain.encode_vector_direct(text, vector, kind=Semantic, salience_hint=0.5, edges=[
    (parent_id, DerivedFrom, 1.0),
    (topic_id,  PartOf,      1.0),
])
```

Up to `max_edges_per_encode` = 64, atomic with that encode, each weight finite.
A text `ENCODE` has no `edges` field, so this form is not available to it (§2).

### 10. Failure modes

#### `MemoryNotFound` (0x0050)

Source or target doesn't exist, is tombstoned, or belongs to another tenant. The
three are indistinguishable by design. Because a memory belongs to exactly one
space and a space is a hard wall, this is also the answer when the two endpoints
would straddle a space boundary — there is no separate cross-space code, because
there is no way to name a memory outside your own space in the first place.

#### `InvalidArgument` (0x0040)

A `kind` outside the eight enumerated values, or a `weight` outside its range
for that kind.

#### `IdempotencyConflict` (0x0060)

The same `RequestId` arrived with a different triple or weight.

#### There is no per-memory edge cap

Nothing refuses a LINK for the source already having many edges. A hub with a
large fan-out is a performance property — `include_edges` and the graph lane both
scale with it — not a refusal.

### 11. Edge counts and observability

Each memory has denormalized edge counts:

- `edges_out_count`: edges where this memory is source.
- `edges_in_count`: edges where this memory is target.

Updated on every LINK / UNLINK. Useful for:
- Quickly answering "how connected is this memory?"
- Identifying highly-linked hubs.
- Dashboards.

The counts may temporarily drift due to crash-recovery edge cases. Periodic maintenance reconciles.

### 12. Auto-derived edges

Some edges are created by Brain, not the agent. Both of the post-ack edge stages
run on **every** write — there is no flag to disable either:

- `SimilarTo`, from a k-NN probe of the new memory's vector (`StageCompleted(AutoEdge)`).
- `FollowedBy`, from session adjacency (`StageCompleted(TemporalEdge)`).

`DerivedFrom` links a `Consolidated` memory to its sources. The consolidation
worker is its only producer, and the shipped image disables the summarizer
backend, so a default deployment writes none.

Every derived edge carries `origin: AutoDerived`; an agent's own LINK carries
`origin: Explicit`. The origin is the only thing that distinguishes them —
`EdgeOrigin` has exactly those two values.

UNLINK removes a derived edge like any other. The stage may write it again on a
later write whose k-NN probe or session adjacency still finds the same pair.

### 13. Latency

Design targets, not measurements:

- p50 target: ~1-2 ms.
- p99 target: ~5-10 ms.

Cost is dominated by the WAL fsync. There is no way to batch edges into a text
`ENCODE` — that field exists only on `ENCODE_VECTOR_DIRECT` — so a run of LINKs
is a run of calls, amortised by the shard's group commit rather than by one
request carrying many edges.

### 14. Throughput

Target, not a measurement: ~5K-10K LINK/UNLINKs per second per shard, bounded by
the WAL group commit that folds concurrent writes into one `fdatasync`.

Because the group commit is what amortises the fsync, concurrency is the
throughput lever: many LINKs in flight at once cost close to one fsync between
them. Serialising them — one call, wait, next call — pays a full fsync each
time.

An application building a knowledge graph should be writing the **typed** graph
(`RELATION_CREATE`, `STATEMENT_CREATE`) rather than memory edges; the extractor
stage builds most of it from the text already.

### 15. Where an edge annotation goes instead

A memory edge holds no annotation — there is no metadata field on the request or
on the stored row (§2). An application that wants to say *why* two memories are
related, or to carry structured attributes on the relationship, writes it on the
typed graph:

```
STATEMENT_CREATE   subject=<entity>  predicate=<qname>  object=<value|entity>
RELATION_CREATE    from=<entity>     type=<qname>       to=<entity>
```

Those rows are queryable, carry confidence and bi-temporal validity, and are
what `include_graph` returns beside a recalled memory. A memory edge stays what
it is: a weighted, kinded pointer between two memories.

### 16. Edge weight updates

Edges are last-write-wins. Updating an edge's weight overwrites its stored value.

### 17. The "transaction-bracketed" LINK pattern

For consistency, multiple LINKs can be in a single transaction:

```
txn = brain.txn_begin()
brain.link(A, B, CAUSED, txn=txn)
brain.link(B, C, CAUSED, txn=txn)
brain.txn_commit(txn)
```

Either both succeed or neither. Useful when a graph fragment must appear atomically.

Detailed in [`04_transactions.md`](04_transactions.md).

### 18. The "delete-then-relink" pattern

To change an edge's weight, you can either:

1. LINK again (overwrites): `brain.link(A, B, CAUSED, weight=0.7)`.
2. UNLINK then LINK (more explicit but two ops).

The first is recommended.

### 19. The "link or no-op" idempotency

LINK with the same (source, kind, target) and same RequestId:

- First call: creates the edge, `already_existed = false`.
- Retry with same RequestId: replays the original response.
- Re-LINK with a different RequestId but the same triple: overwrites the weight, `already_existed = true`.

The third case is the "ensure this edge exists" pattern, and
`already_existed` is how the caller learns which of the two happened without
reading first.

### 20. The "edges as first-class memories" question

Should edges be queryable like memories? E.g., "find all CAUSED edges with weight > 0.8".

Memory edges are not first-class queryables. A memory's own edges come back
through `RECALL`'s `include_edges` (one range scan per result, both directions)
or `MEMORY_INSPECT`; `MemoryResult` also carries `edges_out_count` and
`edges_in_count` unconditionally, so connectivity is readable without asking for
the edges themselves. There is no cross-cutting "find all CAUSED edges with
weight > 0.8" query and no edge-query opcode.

The typed graph is where cross-cutting relationship queries live:
`RELATION_LIST_FROM` / `RELATION_LIST_TO`, `RELATION_TRAVERSE`, `STATEMENT_LIST`
and `GRAPH_FETCH` all query relationships
directly.

## MATERIALIZE_PROCEDURAL

The MATERIALIZE_PROCEDURAL primitive: render an agent's procedural memory into a single system-prompt block.

### 1. Semantic contract

```
MATERIALIZE_PROCEDURAL(space_id, session_filter?, top_k, min_confidence,
                       categories, request_id, act_as?)
  → MaterializeProceduralResponse {
      system_block: String,          // the rendered Markdown block
      statement_ids: Vec<[u8; 16]>,  // the statements that contributed, in render order
      total_candidates: u32,         // active candidates before the top_k cap
      trimmed_by_budget: bool,       // true when total_candidates > the effective top_k
    }
```

Procedural memory in Brain is not a separate data type — it is the set of `Statement{kind: Preference}` rows whose `subject` entity is the space itself and whose `predicate` is one of the five `brain:behavior_*` predicates (see [`../03_schema/06_system_schema.md`](../03_schema/06_system_schema.md) §"behavior_*"). MATERIALIZE_PROCEDURAL is the read path that turns those statements into a system-prompt-shaped block the agent re-injects at conversation start.

### 2. The arguments

#### space_id

The space whose procedural memory is being materialised. All-zeros means "the
authenticated caller's own space", which is the normal call. The op reads only
Preferences whose `subject` entity is that space id and whose predicate is one
of the five `behavior_*` names.

#### categories

Optional. The `behavior_*` suffixes to include — `"tone"`, `"style"`,
`"prefers"`, `"avoids"`, `"constraint"`. Empty means all five. At most 32
entries, each 1 byte to `CATEGORY_MAX_BYTES`.

Use cases:
- A coding agent might materialise only `tone` + `style` for a code-generation flow.
- A scheduling agent might materialise only `avoids` + `constraint`.

#### top_k

Cap on statements rendered. `0` means the default, 20; the hard maximum is 100,
and a larger value is refused rather than clamped.

#### min_confidence

Drop statements below this calibrated confidence. Must be a number in [0, 1];
`NaN` is refused. `0.0` (the default) applies no floor.

#### session_filter

Optional. Restrict to statements whose evidence touches one of these sessions.
At most 1024 entries, matching the bound RECALL applies to the same field.

#### request_id

Required, and carried for uniformity with the rest of the surface. The op is a
read: it writes no idempotency row and **there is no response cache**, so two
calls with the same RequestId each re-read the statement set.

### 3. The response

`system_block` is a single Markdown string ready to inject as a system message.
It opens with a heading and a one-line instruction to the model, then up to
three sections — the five predicates collapse into exactly three, and a section
with no rows is omitted entirely:

| Section | Predicates |
|---|---|
| `## Tone & style` | `behavior_tone`, `behavior_style` |
| `## Preferences` | `behavior_prefers` |
| `## Constraints` | `behavior_avoids`, `behavior_constraint` |

Each row is the statement's rendered object text followed by its confidence to
two decimals. The block closes with a provenance footer naming the first five
statement ids in render order, so a caller can debug surprising behaviour
without going to the audit log:

```
# Learned behaviors (procedural memory)

The following are behaviors the space has learned over prior sessions.
They are sorted by confidence; ignore any that seem inconsistent with the current request.

## Tone & style

- async-first communication (0.91)
- terse explanations over verbose ones (0.84)

## Constraints

- never modify .env files without confirmation (0.97)

(generated from 3 active procedural statements; ids for audit: 1a2b3c4d, 5e6f7a8b, 9c0d1e2f)
```

`statement_ids` is the full id list in render order, so the footer's five-id
sample is never the only provenance a caller has. `total_candidates` is the
active-statement count **before** the `top_k` cap, and `trimmed_by_budget` is
`true` exactly when the cap dropped some — together they say "you are seeing 20
of 34" without the caller inferring it.

There is **no fingerprint and no generation timestamp.** The response carries
neither a BLAKE3 hash of the statement set nor a `generated_at`; a caller that
wants to detect change hashes `statement_ids` itself.

### 4. Code path

1. Validate `top_k` (≤ 100), `min_confidence` (a number in [0, 1]), `categories` (≤ 32 entries) and `session_filter` (≤ 1024 entries).
2. Resolve the space: all-zeros means the authenticated caller's own.
3. Resolve the `behavior_*` predicate ids from the registry, narrowed by `categories`. Each lookup is scoped to `DeclScope::base("brain")` — the seeded system namespace, not the caller's.
4. For each resolved predicate, list `kind: Preference` statements on the narrow `STATEMENTS_BY_SUBJECT_TABLE` index with `current_only`, skipping tombstoned and superseded rows and any row whose evidence misses the `session_filter`.
5. Record `total_candidates` from the union, then sort **confidence descending**, tie-broken by `extracted_at_unix_nanos` descending — newer evidence wins.
6. Truncate to the effective `top_k`.
7. Project each surviving row's predicate name and object text. A statement whose object is not text is dropped rather than rendered as an opaque placeholder.
8. Render the three sections and the provenance footer.

The op is a structured read: one `rtxn`, no WAL record, no idempotency-table
write, no extractor call — and no response cache. Every call re-reads.

### 5. Why this is a separate primitive

A client could do this themselves by issuing a `STATEMENT_LIST` with the right filters and rendering the result. MATERIALIZE_PROCEDURAL exists because:

1. **The renderer is opinionated.** The three-section split, the confidence annotation and the instruction line are the server's, so the block reads the same across spaces and across clients.
2. **The predicate scope is the server's.** The five `behavior_*` names resolve against the seeded `brain:` namespace, and the caller does not get to name a predicate as procedural. A client composing this from `STATEMENT_LIST` would have to hard-code that set and would drift from the system schema.
3. **The ordering and the trim are the server's.** Confidence-descending with a newer-evidence tie-break, capped, with `total_candidates` and `trimmed_by_budget` reported — a client-side renderer would have to re-derive all of it from raw rows.

### 6. Latency promise

One `rtxn`, at most five registry lookups and one narrow index listing per
resolved predicate, over a typically-small set (a few dozen preferences per
space). p99 **target**: ~5 ms. No percentile has been measured.

### 7. Consistency

Returns whatever the current statement set says at op time. Procedural memory is the agent's standing instructions: a preference extracted moments ago may not be in the block yet, because extraction is asynchronous, and that is tolerable here in a way it would not be for a direct read.

If an ENCODE that produces a new `behavior_*` Preference is in flight, the materialised block may not include it until the next call. This is acceptable; procedural memory is consulted at conversation start, not on every turn.

### 8. Worked example

```
agent-001 ENCODE "I prefer short answers"
  → extractor produces Statement{
      kind: Preference, subject: agent-001,
      predicate: brain:behavior_style, object: "short answers"
    }

agent-001 MATERIALIZE_PROCEDURAL
  → MaterializeProceduralResponse {
      system_block: "# Learned behaviors (procedural memory)\n…\n## Tone & style\n\n- short answers (0.80)\n…",
      statement_ids: [<that statement's id>],
      total_candidates: 1,
      trimmed_by_budget: false,
    }
```

Note the lag: the Preference does not exist until the **extractor** stage of
that ENCODE commits, so a MATERIALIZE_PROCEDURAL issued straight after the
encode's ack sees the old block. §7 explains why that is tolerable here.

The agent re-injects `system_block` at the start of its next conversation; the
model now knows the preference without the agent re-fetching individual
statements.

### 9. Failure modes

#### `InvalidArgument` (0x0040)

`top_k` above 100, a `min_confidence` that is `NaN` or outside [0, 1], more than
32 categories, an empty or oversized category string, or a `session_filter`
above 1024 entries. These are the op's only refusals.

#### An unknown space is not an error

There is no `AgentNotFound` code and no such check. A `space_id` with no
procedural statements against it — because it is empty, or because it does not
exist — reads as the empty block with `total_candidates = 0`. The two are
deliberately indistinguishable: distinguishing them would let a caller probe
which spaces exist.

#### Unseeded procedural predicates

Not a failure mode, and not conditioned on the caller's namespace. The five `behavior_*` predicates resolve against the seeded `brain:` system namespace — `DeclScope::base("brain")` — so whether the caller's own namespace has declared a schema has no bearing on this op. A predicate the registry has no row for is skipped and logged at debug; when none of the five resolve, the op returns the empty block below with `total_candidates = 0`. No space can hold a procedural statement under a predicate that was never registered, so there is nothing here for an error to protect.

There is no `SchemaNotDeclared` code: it is not a member of `ErrorCodeWire` and no branch of the write path raises one. The schema gate is per-type and per-read-transaction, keyed on the active schema version for the scope the caller writes into. With a version active, a qname that scope does not declare is rejected — `PredicateNotInSchema` (0x004B) on `STATEMENT_CREATE`, `RelationTypeNotInSchema` (0x004C) on `RELATION_CREATE`, both category `Validation` and both with no retry hint. With no version active the gate falls through to an implicit intern: the qname is created and the write is accepted, because there is no contract to hold it to. A namespace that has never had a schema is a state the server writes into normally, not one it refuses. See [`../04_wire_protocol/07_error_handling.md`](../04_wire_protocol/07_error_handling.md) §3.10.2.

#### The empty block

No matching preferences is not an error and not a distinct code. The response is
`system_block` = the heading plus
`(no procedural statements stored for this space yet)`, an empty
`statement_ids`, `total_candidates = 0` and `trimmed_by_budget = false`.

### 10. Wire shape

Opcode `0x0164` (request) / `0x01E4` (response). Typed-graph namespace. See [`../04_wire_protocol/03_opcodes.md`](../04_wire_protocol/03_opcodes.md) for the opcode table and [`../04_wire_protocol/08_typed_graph_frames.md`](../04_wire_protocol/08_typed_graph_frames.md) for the request/response shape.

---

*Continue to [`03_read_pipeline.md`](03_read_pipeline.md) for RECALL, PLAN, and REASON.*

## Exact-space source organization

Generation derivation validates the source, canonicalizes normalized entity
names, and records accepted claims, questions and edges. The synced derivation
WAL record precedes the transaction that writes the claims, source ranges, type
memberships and relationship search records. Live apply and replay derive the
same record IDs and evidence links from that WAL content. The lexical publisher
indexes the resulting documents within the generation. The statement-vector
worker consumes the question text through its existing batch queue. When a
source is forgotten, source evidence withdrawal and lexical removal use that
source's generation and ID.

### Occurrence publication

Extraction puts source-local assertions and role bindings in the sealed
derivation body. The generation applies the WAL member before acknowledging
its publication. The derivation transaction writes assertions, validated
links, role postings and distinct counts with the derivation receipt.
A repeat of that member returns its receipt.

The search projection sends bounded occurrence text and question keys through
the source-memory statement document and embedding paths. FORGET removes the
source assertions, link dependencies and count contributions in the owner
transaction. Independently supported reports whose canonical source is
withdrawn regain source-local identities.
