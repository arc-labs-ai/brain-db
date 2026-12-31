# 05.02 Write Pipeline

The write-side cognitive primitives are ENCODE (store), FORGET (delete), and
LINK / UNLINK (relate). ENCODE's synchronous phases are `validate` → `reserve`
→ `persist`. The ack follows WAL sync and owner apply; no embedder or model call
precedes it. The memory's embedding is the first post-ack stage (§3a).
MATERIALIZE_PROCEDURAL is a structured read documented below.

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
ENCODE(text, session_id, request_id, source_context?, wait?, allow_duplicates?, act_as?)
  → EncodeResponse
```

The request expresses **intent only**: what to remember, which session it
belongs to, and any known context of the utterance. The write router decides everything
mechanical — the memory's kind, its salience, whether the write deduplicates,
which edges get wired. A client cannot dictate that machinery, and there is no
request field through which to try.

Brain, in order:

1. **`validate`** checks the text, source context and session, applies router policy (kind, salience), and peeks the idempotency table.
2. **`reserve`** — mints the version-stamped `MemoryId` from the shard's slot counter.
3. **`persist`** appends the WAL record (group-committed with the other writes in flight), and once it is synced commits the memory row, its sealed text, its lexical posting, its settlement obligations and its queue rows in the owner transaction.

After the response, the memory is durable and readable by text. Its meaning
(vector), similarity and temporal links and its facts are derived after the
ack: the embedding stage (§3a), then the link and extraction stages. The space's
settled watermark stays below the write until every one of them has settled;
see §6 and §17a.

### 2. The arguments

#### text

The content to encode. UTF-8. Must contain at least one non-whitespace
character — the check is `trim().is_empty()`, so a lone space, a non-breaking
space and an ideographic space are all refused — and at most `MAX_TEXT_BYTES`
= 1 MiB (`crates/brain-planner/src/planner/encode.rs:31,115-131`).

The utterance supplies the stored text, embedding input, keyword input and
byte offsets for citations.

For text longer than the model's input window, the embedder truncates. The full
text is still stored; only the embedding is truncated.

#### source_context

Optional for both `ENCODE` and `ENCODE_VECTOR_DIRECT`. It carries optional
`said_at`, speaker, listener, document, attachments and BCP-47 locale. Validate
it before embedding or reserving storage. The owner seals it beside the
utterance with the memory's exact-space and subject scope and restores it from
the WAL on replay. Headers, speaker names supplied as context and attachment
captions stay outside the utterance and its lexical input.

`said_at` preserves a civil date-time or an absolute instant at its supplied
precision, with the zone when known. A zone-free wall clock stays civil and
missing said-at stays absent. The server's recorded-at clock is for auditing.
Assertion event time and validity come from structured, cited evidence.
A state holds from the start of the period its time places it in, a start
whose year the time inferred included ("as of March 1" → the coming March 1),
unless the calendar unit that start names holds the reference instant ("as of
today", "from today until Friday"), when it holds from the reference instant.
An open period's start stands ("since Monday" said on Thursday holds from
Monday). The period's end closes the state, a stated property value included,
only when the time states an end (an interval with a dated end, or an anchor
that bounds it from above such as "until" or "before"); a state dated to a day
("as of today") stays open past that day, and a range that only bounds when a
value held (`unknown_within_range`) ends nothing. An `actual` time is degraded
only when its start lies after the memory's creation time; a period that has
started and runs on keeps its stated end. A value holding from the reference
instant with no end ends where a piece of the memory stating the same value of
the same property of the same subject, with the same polarity, continues it:
one starting no later than a day after it ("until Friday", composed as today
and a scheduled piece to Friday). A fact whose cited time is the value its
statement states ("the deadline is March 3") is never dated by that time: it
holds from the earliest dated start the memory's other facts give the same
subject, else from the reference instant.
The active schema can bind typed source identities for the reporter or an
assertion role. The reporter and the actors described by the utterance are
separate roles.

#### session_id

The session the memory is filed under, as a resolved `SessionId`. There is no
name-resolution step and no auto-create on this field: a caller that wants a
named session calls `SESSION_CREATE` (idempotent, `act_as`-aware, carries an
optional `title`) and passes the id it gets back.

#### wait

`ack` (the default) or `derived`. The one completion knob for writes. §17.

#### allow_duplicates

Default `false`. When `true` the write skips the content-dedup lookup and always allocates a new memory; its fingerprint is still stored — see §4a.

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

The router stamps the kind and the salience; the auto-edge and succession
stages of the space link pipeline wire the edges. `EncodeResponse` reports all three back
(`kind`, `salience`, `auto_edges_added` / `edges_out_count`).

`ENCODE_VECTOR_DIRECT` — the raw-vector variant for bulk import, where the
caller already owns the mechanical decisions — is the one write that *does*
carry `kind`, `salience_hint` and an inline `edges` list (at most
`max_edges_per_encode` = 64, each weight finite). It refuses
`kind: Consolidated` with an invalid-argument error, because only the
consolidation worker writes that kind.

#### Content deduplication (text ENCODE)

Text `ENCODE` deduplicates by default. Before allocating a slot, Brain consults the fingerprint index of the write's `(space, subject)`. The fingerprint covers the text and the normalized creator when the source context names one. On a hit the existing `MemoryId` is returned and no new slot or WAL record is created.

This is distinct from `request_id` idempotency (§4), which dedupes exact *replays* by request identity; content dedup dedupes by *content identity*. Genuine near-duplicates that are **not** byte-identical (paraphrases, the same fact re-stated) are not collapsed here.

Two fields, opposite polarity, because the two paths have opposite defaults.
Text `ENCODE` carries `allow_duplicates: bool` (default `false`, so dedup is
**on**): set it when the same text is a genuinely distinct observation that must
coexist, such as identical utterances with different source times.
`allow_duplicates` only skips the lookup: every native `ENCODE`, including an
`allow_duplicates` write and an `ENCODE` inside a transaction, stores its
fingerprint, so a later `ENCODE` of the same text finds the newest memory for
that text and creator.
`ENCODE_VECTOR_DIRECT` carries `deduplicate: bool` (default `false`, so dedup is
**off**), because a caller supplying raw vectors owns the "is this a duplicate"
decision.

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
    pending_stages: Vec<StageKind>,   // The background stages this write queued, `Embedding` first
    has_active_schema: bool,          // Whether a user schema is declared for this write's scope
    trace: Option<EncodeTrace>,       // Populated only under `wait: derived` (§17)
    processing_lag: u64,              // Memories of the space queued for embedding and extraction at the ack
}
```

The MemoryId is the agent's primary handle. Stable. Use it to refer to this memory in all future operations.

`pending_stages` lists the background stages the write queued. Match the
response's `lsn` to lifecycle `write_lsn` to follow the write's progress.
`has_active_schema` separates the two reasons an extractor stage can report
zero statements — no schema declares a matching
predicate (a deployment story) versus a schema is declared and this text had
nothing matching (a per-memory story).

`was_deduplicated` is `true` when Brain found a matching content fingerprint — for text `ENCODE` unless it sets `allow_duplicates`, and for `ENCODE_VECTOR_DIRECT` only when it sets `deduplicate = true` (see §4a and [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §6 "Text deduplication"). Idempotency-replay does not set this flag — replay is transparent to the caller and returns whatever the original response carried.

### 3a. Embedding after the acknowledgement

The ENCODE record carries no vector, and its effects promise the `Embedding`
stage. The owner commits the memory into the generation's embedding queue in
the same transaction as its row, and opens the write's `Embedding` obligation.
One embedding task per shard drains the queues of the spaces that hold work in
batches of at most 32 memories: one embedder call per batch, one derived-vector
WAL record per batch (a memory-vector body of the derived-vector record kind).
Applying that record stores each still-queued, still-active memory's vector as
its frame, completes its `Embedding` obligation and queues its link work, since
similarity edges read the vector. A memory that left the space before it was
embedded leaves the queue with its obligation skipped. Replay applies the same
rule, so a record applied twice changes nothing the second time.

Until its embedding lands a memory is found by text but not by meaning, and
has no similarity or temporal edges. Extraction does not wait for it. The
embedding's progress is reported in the lifecycle journal (`Embedding`).

### 3b. Flow control by processing lag

A space's processing lag is the number of entries in its embedding and
extraction queues (a fresh memory sits in both), measured after every commit. Its budget comes from
the disk that holds the queues: the free bytes of the data volume divided by
64 KiB per queued write, within 1 024 ..= 1 000 000.

Extraction is also held to the space's own pace. Once its extraction queue
has been seen draining, the space may hold no more extraction entries than
600 s of work at its measured drain rate (four provider read-idle bounds of
150 s), and never fewer than the memories the shard's extraction holds
resident at once. A space whose extraction was never seen draining keeps the
disk budget alone. The budget the space lags against is the smaller of the
two, with its embedding entries counted on top of its extraction budget.

- Lag within budget is not an error: the write is admitted at once.
- Above the budget the write waits for the space to drain, up to its deadline
  (30 s when the request names none).
- At the deadline the write is refused `Overloaded` with cause
  `processing_lag` and a `retry_after_ms` estimated from how fast the space has
  been draining (100 ms ..= 60 s). Nothing was read or written.

Each ack reports `processing_lag`; SPACE_STATUS reports `processing_lag`,
`processing_lag_budget` (the space's effective budget above) and
`embedding_pending`.

### 3c. Derived commits and client writes

Writes to one space apply in admission order through one pipeline: ENCODEs
are staged, their records submitted together and group-synced, and applied in
LSN order. A derivation batch or a memory-vector batch enters the same pipeline
behind the ENCODEs in flight without draining them, because it reads only
memories applied before it was asked for. Two derived commits never stage
together: the second stages after the first applied, so a member that re-reads
its offered cells sees every earlier member's commit ([offered cells](../02_data_model/07_statement.md)).

### 4. Idempotency

If the same RequestId is sent twice (e.g., due to network retry):

- Brain returns the original response.
- No duplicate memory is created.
- No additional WAL record is written.

This is Brain's commitment: at-most-once execution per RequestId, with replay-safe responses. Idempotency replay is **transparent** — `was_deduplicated` reports whatever the original response carried, not whether the wire-level replay occurred.

**Under `act_as` the key is the effective identity, not the connection principal.** When a request carries the `act_as` field (a trusted service principal running the op on behalf of a tenant agent; defined in [`../04_wire_protocol/04_handshake.md`](../04_wire_protocol/04_handshake.md) §"Per-request identity (`act_as`)"), both the idempotency key **and** the shard-routing key MUST be scoped by the **effective** `(namespace, space_id)` — the identity named in `act_as` — never by the connection principal. This is a load-bearing safety rule, not an optimization. The idempotency key is otherwise the bare 16-byte RequestId: a single service principal issuing ops for many tenants over one shared connection could reuse a RequestId across distinct effective identities, and a bare-RequestId key would then **collide across tenants** — serving one tenant's cached acknowledgement to another. Because the idempotency pool and the connection are shared, the leak is invisible at the wire. Keying on the effective `(namespace_id, space_id)` + RequestId, and routing to the shard by the effective agent, makes the collision impossible: two tenants reusing one RequestId land on disjoint keys.

### 4a. Fingerprint deduplication

A distinct mechanism from §4 idempotency. Idempotency dedupes by *request identity* (same `RequestId`); fingerprint dedup dedupes by *content identity* (the same text, and the same normalized creator when one is named, under the same `(space, subject)`).

On for every text `ENCODE` unless the request sets `allow_duplicates = true`. On a hit:

- Brain returns the existing `MemoryId` for the matched memory.
- No new slot is allocated, no WAL record is written, and no embedding or vector write is queued.
- `EncodeResponse.was_deduplicated = true`.

On a miss, or with `allow_duplicates = true` (which skips the lookup): the normal allocation path runs, the new memory's fingerprint is inserted into the `(space, subject)` index, replacing any entry for the same text and creator, and `was_deduplicated = false`. Every native `ENCODE` stores its fingerprint, transaction writes included, so the index names the newest memory for a text and creator.

Only **Active** memories can dedup. Tombstoned and reclaimed memories are evicted from the fingerprint index in the same write transaction as the FORGET / reclamation, so a dedup lookup never returns a memory that RECALL would not find.

Full design: [`../10_metadata/03_substrate_tables.md`](../10_metadata/03_substrate_tables.md) §6 "Text deduplication".

### 5. The "what gets stored" question

After ENCODE, Brain has:

- The text (in the `texts` table).
- The memory in its space's embed queue. Its vector is written later by the
  memory-vector write: a sealed row in the space's vector frames and a pointer
  in redb ([08.03 §7](../08_storage/03_write_path.md)).
- The memory metadata, sealed source context and pending derivation work.
- Edges (in the edge tables).
- A WAL record describing the encode.

The text, and the vector once it is written, let Brain serve future queries. The metadata describes what the memory is.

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

ENCODE acknowledges **before** its embedding. The ack lists `Embedding` among
the pending stages; the memory enters the semantic lane when its memory-vector
record commits ([08.03 §7, §9](../08_storage/03_write_path.md)). From then on
the exact scan reads it from the committed pointers. A RAM ANN or disk IVF
that has not admitted it yet can only miss it, never return a stale row,
because every candidate is re-read and scored exactly
([09.00 §1](../09_indexing/00_purpose.md)).

**So "the next RECALL returns it" is not promised.** RECALL fuses several
lanes: the semantic lane holds the memory once its vector commits, and the
lexical lane once the lexical index's own commit lands. Until a lane holds it,
that lane contributes nothing for this memory, and when it lands it changes how
RRF ranks the whole pool. A caller that needs every lane waits for the space's
settled watermark to pass the write's LSN. No first-call visibility figure has
been measured.

What is also not yet visible is the rest of what the write **derives**: the
auto-edge / succession / extractor stages. Those announce themselves —
see §17e and [`07_consistency.md`](07_consistency.md) §3.

### 7. Failure modes

#### `InvalidArgument` (0x0040)

Whitespace-only text, text over 1 MiB, a malformed session reference, or
invalid source context. The request fails before the memory is created.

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

The worker writes it only for a namespace that registered an LLM credential. A
client that wants a summary memory writes it as an ordinary memory and links
it.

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

- **`ack`** (the default, omitted from the wire map): the handler returns after
  the source WAL record is durable and the owner commits it. The async derivation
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

**API convention — `wait` for writes, `trace` for reads.** On ENCODE,
`wait: ack` returns the durable acknowledgement and `wait: derived` also
returns a bounded encode trace. A read (RECALL / PLAN / REASON) has a
`trace: bool` observability toggle with no timing effect.

#### 17a. The pipeline the trace describes — synchronous then asynchronous

The write has two phases separated by the durable source commit.
Everything up to and including `persist` is synchronous — the handler blocks and
the client's `EncodeResponse` is not sent until it completes. Everything after is
asynchronous derivation, enqueued post-commit and settled by per-shard workers;
it is observable live on SUBSCRIBE keyed by the write's `lsn`.

**Synchronous phases** (in execution order):

| Phase | What it does | Stage output (`artifact`) |
|---|---|---|
| `validate` | Input validation + router policy (kind, salience); idempotency peek. | — |
| `reserve` | Allocates the arena slot + mints the version-stamped `MemoryId`. | (id in `detail`) |
| `persist` | Syncs the source WAL and commits the sealed source record, its lexical posting and its queued work in redb. | the redb `record` (id, kind, salience, recorded-at, optional said-at, vector dim 0, text length, lsn) |

**Asynchronous stages** (post-ack) include embedding (§3a) and the stages
below. SUBSCRIBE reports their progress through the lifecycle journal.

| Stage | `StageKind` | What it does | Stage output (`artifact`) |
|---|---|---|---|
| `auto_edge` | `AutoEdge` | Nearest same-subject memories of the new vector in the generation's resident memory index, kept when the space's similarity calibration judges them related → `SimilarTo` edges. | edges (in `graph`) |
| `temporal_edge` | `TemporalEdge` | Event-time adjacency on the subject's timeline (the stated source time, else arrival) → `FollowedBy` edges, placed by the space link pipeline. | edges (in `graph`) |
| `extractor` | `Extractor` | Detect, compose and admit a canonical assertion set. The exact-space owner commits it with receipts, projections and settlement. | the knowledge `graph` (nodes + qualified relation edges), plus the `keyword_fields` (analyzed text-index terms) |

Compose locates each fact's quote in its compose window. For its role,
circumstance and time quotes, Brain searches the fact span, then the compose
window, then the memory. It searches exact matches across those scopes first
and repeats the search with normalized text if needed. The first matching
scope must contain exactly one occurrence. Otherwise the fact receives
`quote_ambiguous` at the authored quote field.

Admission evaluates a fact on its own evidence and required fields. If a fact
link has a missing, rejected or invalid target, Brain keeps an independently
valid fact and discards the link. The admission receipt records
`invalid_fact_link` at the authored link field. The same rule applies when
proposition links are authored child-to-parent with `content_of`. Admission
nests a successfully linked proposition that fills its parent's content or
condition, and a proposition that fills the reason of a nested parent. A
proposition that fills the reason of an asserted parent stays asserted, with
its own statement and occurrence. When the last nesting link is lost, an
independently valid composed proposition is published on its own. Explicitly
nested native candidates retain their nesting, and their reasons are nested
with them.
Multiple cited propositions may fill content alongside a literal content
filler. A required reference, such as an assertion time anchor, still has to
resolve for its fact to be admitted.

The asynchronous `memory_text` Tantivy index upsert has no `StageKind` or
trace stage artifact.

See [write progress](../04_wire_protocol/05_frame_layouts.md#432-write-progress)
for the journal frame and §17e for the subscription pattern.

Completed work can report zero results. The encode trace reports an errored
stage as `EncodeTraceStageStatus::Failed` with the reason in `detail`. The
lifecycle journal records `Failed{stage, cause}` and ends the failed attempt
with `Halted` once the remaining work drains.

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
    created_at_unix_nanos: u64, said_at: Option<SourceTime>,
    vector_dim: u32, text_len: u32, lsn: u64,
}
struct EncodeStageKeywordField { field: String, terms: Vec<String> }
struct EncodeStageGraph { nodes: Vec<EncodeGraphNode>, edges: Vec<EncodeGraphEdge> }
struct EncodeGraphNode { id: [u8;16], name: String, kind: String, type_qname: String }
struct EncodeGraphEdge { source: [u8;16], target: [u8;16], predicate: String, kind: String, confidence: f32 }
```

Relation entries in the trace graph retain polarity and modality. The
top-level `EncodeTrace.artifacts` summarizes the resolved entities,
statements, relations, indexes and deduplication result.

#### 17c. The synchronous drain window

With `wait: derived` the handler waits after the durable ack, up to the
shard's `encode_trace_drain_window` (an `OpsContext` field, 35 s by default),
for this write's async stages. It resolves their artifacts and returns the
timeline in one response. A stage that exceeds the window is recorded as
`Timeout`. Its progress remains available on SUBSCRIBE through the
lifecycle journal.

#### 17d. Durable per-memory inspection (`MEMORY_INSPECT`)

Inspection assembles the durable Record, Keywords, Graph and Questions
sections from `memory_artifact_sections` (`ARTIFACT_SECTIONS_TABLE`). The
17-byte key is the memory ID followed by a section byte. Sections are
independently sealed and can be published separately: Record and Keywords
commit on this write's ack transaction, the owner publishes the Graph section
with the extractor's assertion set, and the edge workers publish their
memory-edge artifacts separately. Inspection re-tokenizes text for its
returned keywords and reads the stored embedding separately when requested.
([Section writer](../../crates/brain-metadata/src/tables/memory_payload.rs#L1265),
[inspect projection](../../crates/brain-ops/src/handlers/memory_inspect.rs#L312).)

Traced `MEMORY_INSPECT` reads a page of canonical assertion rows and a page
of each sealed receipt collection from the authorized owner snapshot. Each
page carries the collection total and a continuation when more rows are
available. A completed empty set has a generation and receipt. Pending work
with no published assertion set or terminal failure has no assertion view.

Recent source revisions can expose live derivation timing in traced
inspection. Queue wait starts at the durable extraction enqueue time.
End-to-end starts when the owner returns the write acknowledgement and ends
when the write's last settlement obligation commits or the ledger marks the
write failed. Consolidation has its own queue and timing. The live timings are
bounded by the shard's diagnostic retention and may overlap when work runs
concurrently.

#### 17e. The recommended live-progress pattern (`wait: ack` + scoped SUBSCRIBE)

Follow a write's progress from its durable acknowledgement.

1. `ENCODE` with `wait: ack` (the default). After durable owner apply the
   handler returns `memory_id`, `lsn` and `pending_stages`.
2. `SUBSCRIBE` with the effective space and `filter.memory_ids: [that memory_id]`.
   Use `from_cursor` to resume after a saved position, or `include_history: true`
   to read retained progress that may have committed before the stream opened.
3. Match lifecycle `write_lsn` to the response's `lsn` and stop on `Settled`
   or `Halted`. Stages can interleave, and one stage can have several
   obligations. A client timeout leaves the result unknown.

If the connection is a shared service-principal pool (one credential, many
tenants), scope the SUBSCRIBE the same way any other op does: pass `act_as`
(see [04. Wire Protocol](../04_wire_protocol/04_handshake.md) §10a and
[SUBSCRIBE authorization](05_subscribe.md#1-authorization-and-filters)) naming the effective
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
- The memory is already excluded from every vector path: the re-read of each candidate refuses it, a RAM ANN tombstoned it when the FORGET committed, and a disk IVF counted it dead in its list. Reclamation adds nothing to that; the disk list's bytes are reclaimed by its compaction ([09.06 §5](../09_indexing/06_persistence.md)).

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
reached, even if reclaim has yet to run. A memory the space has reclaimed
also returns `restore_window_closed`: its row is gone, but the space's slot
records that it retired the memory, and reclaim runs only past grace. A
memory the space never held, or another space's, returns `MemoryNotFound`.

See [keyed RESTORE and REEXTRACT retries](#keyed-restore-and-reextract-retries)
for replay. See the [restore handler](../../crates/brain-server/src/shard/space_operations/admin.rs#L135)
and [native restore coverage](../../crates/brain-server/tests/memories_restore.rs#L61).

### 14. Failure modes

#### `MemoryNotFound` (0x0050)

The MemoryId doesn't exist on this shard — it never did, it belongs to another
tenant, or it was reclaimed past grace. The three are deliberately
indistinguishable, so an id cannot be used to probe for another tenant's data.
RESTORE in the memory's own space is the one exception: it answers
`restore_window_closed` for a memory that space reclaimed.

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

One of the nine edge kinds:

- `CAUSED` — source led to target (causal precedence).
- `FOLLOWED_BY` — source then target (temporal sequence).
- `DERIVED_FROM` — target was derived from source.
- `SIMILAR_TO` — semantic similarity (often auto-derived).
- `CONTRADICTS` — they oppose each other.
- `SUPPORTS` — source supports target's claim.
- `REFERENCES` — source mentions target.
- `PART_OF` — source is part of target.
- `SUPERSEDES` — source states a newer value of a fact target stated.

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

The usual case needs no call at all: the `AutoEdge` stage and the `TemporalEdge`
stage (event-time succession) wire `SimilarTo` and `FollowedBy` on every write, and the extractor stage builds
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

- `SimilarTo`, from a k-NN probe of the new memory's vector (`AutoEdges` obligation).
- `FollowedBy`, from event-time succession: each memory is linked from its predecessor and to its successor on its subject's event-time timeline, `derived_by` 3 (known order) or 7 (equal within precision); thread links are `CONTINUED_BY`, from assertion links (`TemporalEdges` obligation).

`DerivedFrom` links a `Consolidated` memory to its sources. The consolidation
worker is its only producer, and it writes one only for a namespace that
registered an LLM credential.

Every derived edge carries `origin: AutoDerived`; an agent's own LINK carries
`origin: Explicit`. The origin is the only thing that distinguishes them —
`EdgeOrigin` has exactly those two values.

UNLINK removes a derived edge like any other. The stage may write it again on a
later write whose k-NN probe still finds the same pair, or whose succession
placement still finds the two neighbours.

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

Write a procedure with `STATEMENT_CREATE` using kind `Preference`, an entity
subject, a text object, and evidence from the calling space. The exact-space
owner resolves the predicate against the active user schema. An undeclared
user-qualified name with a nonempty text object is stored as an open
preference with its cited evidence. User-declared kinds and constraints
govern matching declarations.

`MATERIALIZE_PROCEDURAL` renders the subject's current textual preferences
from the calling space in a single Markdown block. A zero `space_id` uses the
calling space ID as the subject. A nonzero value selects a subject entity in
the same scope.

| Argument | Semantics |
|---|---|
| `categories` | Local or qualified predicate names compared with ASCII case folding, for example `formatting` or `writing:formatting`. Empty selects every category. At most 32 nonempty entries within the category byte limit. |
| `top_k` | Maximum rows rendered. Zero defaults to 20. Values above 100 are refused. |
| `min_confidence` | Inclusive floor in [0, 1]. |
| `session_filter` | Omit or send null. A supplied list is refused because sessions belong to evidence memories. |

The block lists matching preferences by descending confidence, followed by
descending extraction time and statement ID for ties. A `Procedures` section
contains each text and its confidence. The footer names up to five contributing
statement IDs. `statement_ids` contains every rendered ID in order.
`total_candidates` counts matching textual preferences before the cap.
`trimmed_by_budget` is true when that count exceeds the effective cap.
An empty result returns the standard empty heading and an empty ID list.

Each request reads one exact-space snapshot. The operation uses opcode
`0x0164` for the request and `0x01E4` for the response.

---

*Continue to [`03_read_pipeline.md`](03_read_pipeline.md) for RECALL, PLAN, and REASON.*

## Exact-space source organization

### Write-time extraction stages

An extraction attempt captures one source revision and the exact-space active
schema, which composes the system declarations with the space's uploaded schema.
Each stage uses that snapshot.

1. **Segment** finds sentence boundaries and presents offsets in Unicode code
   points. A memory within `extractors.llm.compose_window_tokens` is one compose
   unit. Larger memories use sentence-aligned units and keep the full memory
   as context.
2. **Detect** runs the classifier off the owner executor alongside compose.
   Referent, temporal and measurement findings have checked spans, labels and
   scores. A span lying wholly inside a temporal or measurement finding is a
   value: a referent finding it covers is discarded, whatever the scores, so
   a clock time, date, duration, amount or reading never becomes an entity.
   Ready findings can be supplied as optional hints. A classifier
   failure, capacity refusal or unfinished job is recorded in the detect receipt.
3. **Compose** streams one schema-constrained reply per unit. The system prompt
   and response schema form the stable prefix, followed by the source envelope and
   full memory. The task, window and optional hints follow the memory. Facts carry
   source quotes, predicate senses, roles, circumstances, time, attribution, basis
   and links. A role filler quoting words that denote one identifiable referent
   also carries the composer's `name` for that referent, without the
   surrounding words ("Our team standup" → `team standup`, "Patient's
   lisinopril" → `lisinopril`), in any language. A definite description of
   one particular individual the memory is about is named by its plainest
   noun phrase, spelled the same way whenever it recurs ("The defendant" →
   `defendant`), so later memories that only describe the individual reach
   the same entity. A participant the text implies without quoting carries
   the name the memory uses for it; a participant the memory does not name
   is left out, never filled with a placeholder or a note. `source.who` is
   null for the creator's own statement when the creator is unknown. The same reply proposes up to
   three questions the memory answers, each with a verbatim answer quote
   (HyPE), and lists the proper names the memory mentions, each spelled exactly
   as written with a kind from the active referent labels (`name_kinds` in the
   task). Every whole-word occurrence of a listed name inside the unit is a
   marked name; a name not found is dropped and never refuses the facts. A
   role's `name` says which referent the role holds; the `names` list carries
   the kind of each proper name and every name the roles do not hold.
4. **Locate and validate** resolves exact quotes first and Unicode-normalized
   equivalents second. Missing or ambiguous quotes produce typed rejections.
   Schema, calendar, duration and modality checks run per fact. A repair of a
   JSON-encoded field is recorded. A participant value given without a quote
   (subject, object, recipient, participant, origin, destination or location)
   stays uncited only when it names a source agent (creator, segment creator
   or primary audience) or resolves a role the fact also quotes; one the
   memory spells is cited at its first whole-word occurrence (inside the
   fact's quote first, letter case aside); anything else names nothing the
   source says and is left out with the repair `ungrounded_value` at
   `facts[i].roles[j].value` ("Patient (inferred)", "unknown tenant"). A fact
   with no relay is the creator's own statement: a null `who`, or one that is
   no source agent and that the memory never spells, is attributed to the
   creator whether or not the source context names the creator. A fact an
   affirmed fact of the memory links to with `corrects` or `instead_of` is the
   value it rules out or replaces: it is kept with polarity `negative`, and
   one composed `positive` carries the repair `replaced_value_denied` at
   `facts[i].polarity` ("Give 5 ml instead of 10 ml" never stores 10 ml as
   given). A time that arrives in ISO weekday form (`XXXX-WXX-D`) is dated by the
   fact's modality, as a yearless date is (the compose contract does not ask for it): an
   `actual` fact takes the latest such day before the reference day, a plan, rule or
   forecast the next one after it — never the reference day itself ("was serviced on
   Friday", written on a Friday → the Friday before). A fact whose value is itself a time (a scheduled time, a deadline,
   an opening hour) gives it in `value_time` (`{value, precision, quote}`,
   required and nullable), and `time` says when the fact holds: "starting
   Monday the pharmacy opens at 08:00" → `value_time` `T08:00`, `time` the
   coming Monday. It is validated as an `actual` time without a reference, so a
   yearless date keeps no year (`XXXX-03-03`), and is stored as the `value`
   time qualifier, which is the statement's value. A time of day reads in one
   form (`Thh:mm`, seconds only when not zero), so "7:30", "07:30" and
   "10 Uhr"/"10:00" compare equal.
   A repeating time is never one of its occurrences. `time` and `value_time`
   each carry a nullable `rule`, an RFC 5545 §3.3.10 recurrence rule
   ("the first Monday of each month" → `FREQ=MONTHLY;BYDAY=1MO`), and a fact
   whose recurrence is `recurring` or whose time has a rule keeps it as a typed,
   checked rule in canonical form (parts in a fixed order, sorted lists,
   `INTERVAL=1` left out). Such a time names no single calendar day: an unplaced
   day is never dated from the reference time and instead names its rule
   (`XXXX-WXX-2` → `FREQ=WEEKLY;BYDAY=TU`, `XXXX-XX-15` → monthly, `XXXX-03-03`
   → yearly), and a calendar day given as its value is dropped with the repair
   `time_recurring_point` (a design review "on the first Monday of each month"
   never stores the day it was written). A time of day, a month or year, and
   the period the repetition holds over (`2027-01-04/..`) stay as its value. A
   rule that is not RFC 5545 is dropped with the repair
   `time_invalid_recurrence` at its `rule` and the time keeps its value. No next occurrence is
   computed: a repeating time without a period resolves to no bounds, so no
   time filter reads it as an event on any one day.
5. **Recover uncovered mentions** makes one additional request when detections
   remain outside the evidence of the accepted facts. Results use the same
   validation and merge by evidence, predicate sense and fact fields.
6. **Ground entities** links quoted and resolved participant values to
   referent findings and to marked names that no finding covers, and keeps
   every other referent inside a fact's evidence as a `referent` qualifier.
   A named role links to the referent (finding or marked name) inside its
   quote that spells the name, taking its label, or to the source identity of
   that name; otherwise it stays a named referent cited by its quote, which the
   owner resolves by name in the space and creates when the name is new.
   Referents inside a quote that do not spell its referent stay the fact's
   referent qualifiers and never replace it. A role or qualifier that repeats
   the fact's own time expression, or its `value_time` quote, is stored as
   that typed time, and one whose
   text is an amount with a unit, in a slot that holds quantities, is stored as
   a typed quantity; neither is grounded nor named.
   The owner resolves grounded names and types against the space; a marked
   name that names no entity creates one. It records a distinct resolved
   spelling as a bounded alias mention with the source memory and cited span.
   A conflicting spelling enters the existing entity merge review.
   At admission the owner also reaches entities the space already knows: a
   participant, place or qualifier value whose cited text is the name or an
   alias of exactly one live entity (or one this admission resolved) becomes
   that entity; a role whose finding or name did not resolve is bound the
   same way by its cited text or its composer's name. Inside each fact's
   quote the longest span of at most
   eight letter-or-digit runs that names such an entity, and that no filler
   of the fact already links, becomes a `referent` qualifier. Known-name
   matching never creates an entity.
   Every word of the memory that mixes letters and digits ("INC-2041",
   "QX7PLM") and that no entity slot cites becomes a `referent` qualifier of
   the fact whose quote holds it, else of the nearest stand-alone fact, with
   the composer's listed kind for it or `thing`, within the role budget and
   once per distinct identifier. A word is no identifier when the memory makes
   it a value: digits followed by letters only ("4K", "10am", "5mg"), a word
   inside a cited or detected quantity or time, a word of a property name, or
   a word a property or quantity fact quotes outside its fillers ("Patient's
   SpO2 was 91%"); nor when it is already cited or resolved as an entity name.
   A referent known only by descriptions (every role naming it quotes more
   words than the name, and no listed name, naming fact, bare quote or
   detected span spells it; or a detected span heading a description the
   composer left unnamed, whose quote holds no other referent) needs name
   evidence to carry a kind: a person; a digit in the name; a word of the name
   written away from a sentence start with an uppercase letter beside
   lowercase ones or as a single capital (an all-capital acronym is none);
   another referent's name inside it; or, for a name the composer gave, two or
   more words. Without evidence the slot carries no kind (a declared type is
   kept), so it binds an entity the space already holds by that name and
   creates none ("the contract", "the ladder").
   An entity's kind comes from a declaration (the source's `creator_kind`
   for its creator), else from the kind an admitted fact's composer gives
   the referent (a listed name's kind, a role name's kind, or the kind it
   proposes for a detected span), else it is unknown. A detector label is
   never a kind: a span only the detector labels, or a source agent whose
   name only the detector spells, carries no kind, and a new entity still
   needs typed evidence (a kind, a declared entity type or a source agent),
   so such a span binds an entity the space holds and creates none unless
   its label declares an entity type. The kind is the label key
   (`person`, `organization`, `place`, `thing` or a user label); it is not
   a declared type. It takes part in identity only to keep a person apart
   from a non-person spelled alike: within one memory a spelling whose cited
   spans the composer gives a person and a non-person kind is two referents ("Georgia moved to
   Georgia"); across memories a mention of one side never binds an entity of
   the other. The second entity's identity tag is its spelling qualified by
   its kind, and the plain spelling is an alias of both, so a mention with no
   kind that names both stays unresolved. Other kinds never split a name (an
   organization and its premises stay one entity).
   A person's or an organization's name no entity holds binds the one
   entity of the same kind whose name holds it as a part: any of a person's
   name words in order ("Margaret" for "Margaret Okonkwo"), an
   organization's leading words ("Brightline" for "Brightline Logistics"),
   searched over a bounded trigram candidate set. When several entities hold
   it, a new entity is created and each is recorded as its merge proposal.
   A detected name that the composer names by another referent's name
   ("Robert Mensah, whom everyone calls Bobby": the quote "Bobby" named
   Robert Mensah) is a spelling of that referent's entity.
   Unlinked values can remain literals. An entity exists only where a role
   of an admitted fact binds it or the source context declares it: a
   `referent` qualifier, a span merely mentioned beside a fact's roles (a
   detected or listed name, an identifier), binds the entity the space holds
   under its words or one a role of the same memory creates, and creates
   none, unless its words are the very words a role cites or lie inside a
   composed holder's words, where it names that participant.
7. **Admit and store** checks assertion and reference invariants, binds declared
   predicates when the role shapes match, stamps the pinned schema generation
   and publishes facts and their receipts through the owner transaction. A
   fact two of whose entity-valued roles or circumstances (every filler but
   `about` entities and `referent` mentions) bind one entity from the same
   cited words relates a mention to itself: it is dropped as
   `self_relation`, stores nothing and counts in `refused_facts`. Two
   mentions of one entity cited at different words are a reflexive fact and
   are kept.

An answered question whose answer quote is not found in its window, that is
not a bounded question, or that repeats an earlier question is dropped; it
never refuses the facts. The same compose call proposes up to three contrast
questions: questions on subjects the memory does not mention, so it answers
none of them. A contrast question that is not a bounded question or repeats an
earlier one is dropped. Before the batch commits, the owner's port embeds the
members' answered and contrast questions in one call with the space's read
embedder, and the owner reduces and quantizes each vector at the
statement-vector width. Each answered question's vector carries its cosines at
that width to the memory's contrast questions; contrast questions are never
stored, indexed or searched. The derivation record carries each answered
question, its answer span and its vector with those cosines. Applying it
replaces the memory's prior questions: each question becomes a
generated-question search document and one row of the generation's
answered-question table, sealed like the document and keyed by source memory.
A failed embedding call leaves the questions lexical only. Without a
statement-vector deployment, questions carry no vector.

Each question is also resolved to the in-space entities it names before the
record is written, the way a recall cue's subjects are: the longest spans of
at most four words that name exactly one live entity visible to the memory's
subject, checking the entity mentions the memory's own facts cite first (an
entity those facts create is not yet in the space). At most eight entities per
question. The record carries them, so replay never resolves again. Applying
the record links each question into the generation's answered-question graph:
`question —asks_about→ entity` edges keyed by source memory, an inverted index
entity → (source memory, question) bounded at 1024 questions per entity (a
question past the bound keeps its document and vector), and the implicit
`question —answered_by→ memory` edge of the question's key. Replacing or hard
forgetting the memory's questions removes its edges and postings in the same
transaction; a retired generation drops them with its file. The graph is
internal: question nodes never appear in the public relation or edge model.

The bounded receipt retains detection status, compose candidate dispositions and
admission outcomes. Each compose refusal and field repair names its location
within the provider response, such as `facts[3].time.value`. Repeated repairs
produce separate diagnostics. The owner writes the receipt with the assertion
set and projects it into traced `MEMORY_INSPECT` and derived `ENCODE` responses. A completed compose and admission can accompany unavailable
detection. Every proposed ordinal that reaches admission has a typed disposition.

### Projection and settlement

One committed assertion owns each admitted fact. The exact-space owner
publishes the generation's assertions, receipts, statements, occurrences,
qualified relations, postings and documents in the same transaction after
the derivation WAL barrier. Search and embedding workers consume the committed
projection inputs. Work settlement belongs to the owner and commits with the
set. A repeat of the committed generation returns its recorded result.
Interrupted attempts leave the previous complete set available. Background
schema rebuild progress is reported separately from write settlement.

FORGET and supersession withdraw source contributions using the same
generation-scoped links. Independently supported occurrence reports can
retain their own source-local identities when the canonical source is
withdrawn. See [owner publication and replay](../08_storage/03_write_path.md#assertion-set-publication-and-replay).

In the D29:6 proof case, one source write keeps the civil minute
`2022-11-11T00:06` and the speaker and listener in context. E1, S1 and R1 are
separate assertions tied to that memory and its utterance spans. E1's relative
time resolves to the civil day `[2022-11-10, 2022-11-11)`. S1 preserves its
habitual modality, and R1 preserves schema role order and qualification.
Their IDs identify the source of their projections, and the receipt records
the disposition that produced each ID. This is the expected fixture shape
for source-linked publication.
