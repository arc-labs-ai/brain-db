# 04.05 Frame Layouts

The payload layout for every request and response frame. Frame headers are documented in [`02_wire_format.md`](02_wire_format.md); payload encoding (CBOR + little-endian f32) is in the same file. This file focuses on the structured fields per opcode.

The layouts below describe bodies. Operation requests and each ordinary
operation response frame prefix their bodies with the
[metadata envelope](02_wire_format.md#9-operation-metadata).

## Request Frames

### Shared request field: `act_as`

Tenant-scoped requests carry one shared, **optional** identity field, `act_as`. When present it names the **effective identity** the op runs as, on behalf of the authenticated connection principal; when absent (the common case) the op runs as the connection's own key-bound identity. The full model — the connection-principal-vs-effective-identity distinction, the `can_act_as` grant, and the six invariants R1–R6 — is defined in [`04_handshake.md`](04_handshake.md) §10a. This file only fixes the wire layout.

```rust
struct ActAs {
    namespace: String,                       // effective namespace; must be within the principal's may_act allowlist
    space: String,                           // structured effective-space selector; "" = the key-bound space
    grant: u32,                              // optional (omitted when 0): delegable bits added for this op
}
```

The selector field is named `space`, not `space_id`. `space_id` is the derived 16-byte storage id (`UUIDv5(namespace, space)`) everywhere else in this protocol; the input string that it is derived from is a different value and carries a different name. The server derives `space_id` at request ingress and never parses the string for sub-scopes.

`act_as: Option<ActAs>` appears on **every tenant-scoped request**:

| Family | Requests carrying `act_as` |
|---|---|
| Cognitive | `ENCODE`, `ENCODE_VECTOR_DIRECT`, `RECALL`, `PLAN`, `REASON`, `FORGET`, `LINK`, `UNLINK`, `MEMORY_LIST`, `MEMORY_INSPECT`, `MEMORY_FEEDBACK`, `MEMORY_GET`, `MEMORY_SIMILAR`, `MEMORY_SPEAKERS` |
| Registry | `SPACE_CREATE`, `SPACE_LIST`, `SPACE_DELETE`, `SPACE_STATUS`, `SPACE_STATE`, `RECEIPT_LOOKUP`, `SESSION_CREATE`, `SESSION_LIST`, `SESSION_GET`, `SESSION_DELETE` |
| LLM credential | `LLM_CREDENTIAL_PUT`, `LLM_CREDENTIAL_GET`, `LLM_CREDENTIAL_DELETE`, `LLM_CREDENTIAL_VERIFY` |
| Schema | `SCHEMA_UPLOAD`, `SCHEMA_GET`, `SCHEMA_LIST`, `SCHEMA_VALIDATE`, `SCHEMA_REPLACE`, `SCHEMA_DROP` |
| Entity | `ENTITY_CREATE`, `ENTITY_GET`, `ENTITY_UPDATE`, `ENTITY_RENAME`, `ENTITY_MERGE`, `ENTITY_UNMERGE`, `ENTITY_RESOLVE`, `ENTITY_LIST`, `ENTITY_TOMBSTONE` |
| Statement | `STATEMENT_CREATE`, `STATEMENT_GET`, `STATEMENT_SUPERSEDE`, `STATEMENT_TOMBSTONE`, `STATEMENT_RETRACT`, `STATEMENT_HISTORY`, `STATEMENT_LIST` |
| Relation | `RELATION_CREATE`, `RELATION_GET`, `RELATION_SUPERSEDE`, `RELATION_TOMBSTONE`, `RELATION_LIST_FROM`, `RELATION_LIST_TO`, `RELATION_TRAVERSE` |
| Query / graph | `QUERY_EXPLAIN`, `QUERY_TRACE`, `GRAPH_FETCH`, `MATERIALIZE_PROCEDURAL` |
| Introspection | `GET_CAPABILITIES`, `EXTRACTOR_LIST` |
| Streaming / txn | `SUBSCRIBE`, `TXN_BEGIN`, `TXN_COMMIT`, `TXN_ABORT` |

It is honored only if the connection principal holds `can_act_as` and `act_as.namespace` is within its `may_act` allowlist — otherwise the op is rejected with `ActAsDenied` (see [`07_error_handling.md`](07_error_handling.md) §3.3). Every schema namespace check binds to the effective namespace, and `GET_CAPABILITIES.schema_namespaces` is filtered to the (effective) caller's own namespace for every caller.

`act_as` is **absent** from these frames: the handshake (`HELLO`, `AUTH`), liveness and stream control (`PING`, `CLIENT_PONG`, `BYE`, `CANCEL_STREAM`, `UNSUBSCRIBE`), and `ADMIN_LIST_PENDING_CONTRADICTIONS`, which is gated by the `ADMIN` permission bit.

**Delegated grant.** `ActAs` carries a third, optional key, `grant: u32` (omitted from the CBOR map when `0`, defaulted to `0` when absent, so a two-key selector is byte-identical to the historical form). A delegated op always runs with the fixed `STANDARD_SPACE` mask; `grant` lets the trusted delegator add the **delegable** bits — `SCHEMA_UPLOAD` (`1 << 4`) and `ADMIN` (`1 << 5`) — for that one op: `effective = STANDARD_SPACE | (grant & delegator_permissions & (SCHEMA_UPLOAD | ADMIN))`. A grant naming any other bit (including `ACT_AS`), or a bit the connection principal does not itself hold, is rejected with `ActAsDenied`. Whether a tenant's role allows schema rights is the delegator's decision; Brain only guarantees the delegator can never hand out more than it holds.

### 1. ENCODE_REQ (0x20)

`ENCODE` accepts an utterance, its destination and optional source context.
The write router assigns the memory's kind and salience, applies the dedup
policy and schedules derivation.

```rust
struct EncodeRequest {
    text: String,
    session_id: SessionId,                   // 8 bytes / u64; 0 = the default session
    txn_id: Option<TxnId>,                   // 16 bytes; if part of a transaction
    source_context: Option<SourceContext>,
    act_as: Option<ActAs>,                   // effective identity; None = the connection's own identity
    wait: WaitMode,                          // Ack (default, omitted) | Derived
    allow_duplicates: bool,                  // default false (omitted); opt out of content dedup
}

enum WaitMode {
    Ack = 0,                                 // return on the durable WAL ack; derivation runs async
    Derived = 1,                             // block for async derivation, then return a populated trace
}
```

Fields:

- `text` — the content to encode. UTF-8. Maximum length is 1 MiB (`MAX_TEXT_BYTES`), fixed in the build: there is no config key for it. Text that is longer than that, or empty **after a Unicode-whitespace trim** — so `" "` is empty — is rejected with `InvalidArgument` naming the `text` field.
- `source_context` — optional [source metadata](#11-source-context), carried
  separately from the utterance. The owner stamps `ingested_at`, and each
  assertion may have its own `time`.
- `session_id` — the session to encode into, an opaque client-chosen `u64`. `0` is the default session. A session is a **soft grouping within a space**, never an isolation boundary; see [`../02_data_model/03_sessions.md`](../02_data_model/03_sessions.md).
- For an idempotent retry, reuse the envelope’s `idempotency_key`.
- `txn_id` — if non-None, the encode is buffered as part of the transaction and applied at `TXN_COMMIT`.
- `allow_duplicates` — opt **out** of content dedup. The default (`false`, omitted from the CBOR map) dedupes on `(space_id, session_id, text and normalized creator)`. A repeat with byte-identical text and the same creator returns the existing `memory_id` with `was_deduplicated = true` and writes nothing new. Set `true` to retain a distinct observation with the same text and creator at a different source creation time.
- `wait` — the single write-completion knob. `Ack` (the wire default, omitted) returns as soon as the WAL record is durable; the async derivation stages (auto-edge / succession / extractor / HyPE) run in the background. Use the response `lsn` to identify the write in the SUBSCRIBE lifecycle journal. `Derived` blocks until that derivation completes and returns a populated `trace: EncodeTrace` (§37.1) — the per-stage timeline plus every artifact the write produced. `Derived` is bounded by the shard's trace drain window so a stalled worker cannot hang the call; stragglers are marked `Timeout` and still land in `MEMORY_INSPECT` later.

**API convention:** writes take `wait`; reads take `trace: bool`. They are never both on one op. On a write, waiting and the trace payload are one decision — the only reason to wait for async derivation is to observe it — so one knob controls both. On a read there is no async to wait for, so `trace` is a pure observability toggle with no timing effect.

There is no `kind`, `salience_hint`, `edges` or `deduplicate` field. Kind and salience are router-owned (today every text encode files as `Episodic` at a salience floor of 0.5); edges are derived by the auto-edge and succession stages; dedup is on by default and controlled by `allow_duplicates` above. Explicit edges are written with `LINK`.

#### 1.1 Source context

An absent `source_context` is omitted from the request. When supplied, it is
a CBOR map with the following fields in encoding order.

| Key | Value |
|---|---|
| `created_at` | Source creation time as `CreatedAt`, or null. |
| `creator` | Name of the agent who produced the content, or null. |
| `submitter` | Name of the agent who sent or imported the content, or null. |
| `audience` | Required array of up to 4,096 `{agent, primary}` maps. `agent` is a name and `primary` is a boolean. Only an unambiguous primary addressee can supply an audience citation. |
| `source` | `{id, title, part_of}` with nullable text fields, or null. A source needs `id` or `title`. `part_of` identifies its container. |
| `attachments` | Required array of up to 16 `{text, media_type}` maps. Both fields are text. |
| `lang` | Validated BCP-47 language tag, or null. |
| `region` | Two ASCII letters or three ASCII digits, or null. An identified hemisphere can supply seasonal context. |
| `segments` | Required array of up to 4,096 `{span, created_at, creator}` maps. Segment time and creator are nullable. The span is a nonempty half-open UTF-8 byte range in the utterance. |
| `source_kind` | What kind of content the memory is: `conversation_turn`, `document`, `email`, `note`, `log`, `tool_output`, `instructions`, `narrative` or `form`. Optional; the key is omitted when undeclared. |
| `creator_kind` | What kind of agent the creator is: `person`, `agent`, `service`, `tool` or `device`, lowercase. Optional; the key is omitted when undeclared, which means unknown and is never defaulted. Derivation gives the creator's entity this kind. Any other value refuses the request as a malformed payload. |
| `participants` | Array of up to 64 names of everyone taking part, the creator included or not; repeats collapse. The key is omitted when empty. |
| `audience_group` | Name of a declared group the content addresses as its reader. Optional; omitted when undeclared. |
| `on_behalf_of` | Name of the principal an agent creator acts for. Optional; omitted when undeclared. |
| `organization` | Name of the organization the creator speaks for. Optional; omitted when undeclared. A speaker-group reference ("we", "our") in the memory is that organization when declared, else the speaker's own group. |

Use `[]` for an empty array. Source identities and source reference strings
are nonblank, contain no control characters and occupy at most 256 UTF-8
bytes. `lang` has a 256-byte ceiling, `attachments[].text` a 4,096-byte ceiling,
and `media_type` has a `type/subtype` form. Attachments are outside the
utterance's byte-offset space. Structural and business validation rules are
defined in the [wire format](02_wire_format.md#114-source-context-and-assertion-values).

`CreatedAt` is `{value, precision, zone}`. Its `value` is `{Civil: dt}` or
`{Instant: nanos}` and `zone` is nullable. See the same wire-format section
for the exact date fields, precision discriminants and zone encodings.

### 2. ENCODE_VECTOR_DIRECT_REQ (0x2A)

Admin / bulk-import path — **not** a primary client verb. Brain owns the embedding model; ordinary clients send text via `ENCODE` and let the server embed it. This op exists for bulk or administrative import from deployments running their own (often domain-specific or multi-modal) embedder outside Brain. Because the caller supplies the vector, it also supplies the mechanical fields `ENCODE` does not take.

```rust
struct EncodeVectorDirectRequest {
    text: String,                            // may be empty for multi-modal upstreams
    source_context: Option<SourceContext>,
    // vector: Vec<f32>                      — NOT in the CBOR map; see below
    model_fingerprint: [u8; 16],             // BLAKE3-derived
    session_id: SessionId,
    kind: MemoryKind,
    salience_hint: f32,
    edges: Vec<EdgeRequest>,
    txn_id: Option<TxnId>,                   // an exact space refuses ENCODE_VECTOR_DIRECT with ExactSpaceUnsupported
    deduplicate: bool,
    act_as: Option<ActAs>,
}

struct EdgeRequest {
    target: MemoryId,
    kind: EdgeKind,
    weight: f32,
}
```

The embedding is **excluded from the CBOR map** and rides the trailing raw little-endian `f32` section of the payload at full precision — CBOR would tag each float and round to half-precision. The encode arm appends the floats after the CBOR bytes; the decode arm reads the CBOR prefix and repopulates the vector from whatever trails it. There are therefore no `vector_offset` / `vector_dim` fields: the offset is the length of the CBOR prefix and the dimension is `trailing_len / 4`.

The server validates:

- The decoded vector's length matches the configured embedding dimensionality (384 for the bundled BGE-small model).
- `model_fingerprint` matches the shard's loaded model fingerprint. A mismatch fails the write — the resulting memory would be unsearchable against future text-cued recalls.
- The vector's L2 norm is approximately 1.0 (within epsilon).

When `text` is empty, the content-hash dedup path hashes the vector bytes instead.
The optional source context uses the same validation and time semantics as
`ENCODE`. The opcode requires the `ENCODE` grant. An exact-space request
returns `ExactSpaceUnsupported`.

### 3. RECALL_REQ (0x21)

```rust
struct RecallRequest {
    cue_text: String,                        // the query
    subject_name: String,                    // optional subject ranking hint
    max_results: u32,                        // safety cap on returned items; 0 = server default
    confidence_threshold: f32,               // [0, 1]; least cue cosine the semantic lane keeps
    session_filter: Option<Vec<SessionId>>,  // None = no filter
    age_bound_unix_nanos: Option<u64>,       // inclusive source-time lower bound
    as_of_record_time_unix_nanos: Option<u64>, // bi-temporal time-travel anchor; also the recency reference
    kinds: Vec<MemoryKind>,                  // empty = all kinds
    speaker: Option<String>,
    entity: Option<WireUuid>,
    state: MemoryListStateWire,              // current by default
    salience_floor: f32,                     // [0, 1]; default 0
    include_edges: bool,                     // include each result's memory edges
    include_graph: bool,                     // opt in to bounded memory-to-memory edge expansion
    include_text: bool,                      // include the stored text
    txn_id: Option<TxnId>,                   // read-your-writes against a txn's pending buffer
    trace: bool,                             // opt-in structured RecallTrace on the final frame
    act_as: Option<ActAs>,                   // effective identity; None = the connection's own identity
    scope: RecallScope,                      // Space (default); Namespace is refused
    want: Option<WantWire>,                  // requested claim shape or checked relationship projection
    resolved_cell: Option<ResolvedCell>,    // exact subject and predicate for claim lookup
    claims_cursor: Vec<u8>,                 // continuation for a paged cell answer
    event_operator: Option<EventOperatorWire>, // explicit event mode; omitted by default
}

enum RecallScope { Space, Namespace }
```

Omitting `event_operator` selects passage recall, a declared cell, or a checked relationship projection. Passage recall uses lexical and structured lanes, with bounded graph expansion when `include_graph` is set. A `txn_id` overlays that transaction's buffered writes on the pinned generation snapshot.

A nonblank `subject_name` seeds subject statement ranking. With a blank hint, the server may detect known subject names in the cue. Subject ranking needs a cue. A hint without a cue is accepted and does not change the answer. Inferred slots guide evidence ranking. Cell lookup and event execution require their respective explicit request fields.

Fields:

- `scope` — `Space` is the wire default and reads one exact space generation. `Namespace` is refused. See [`../05_operations/03_read_pipeline.md`](../05_operations/03_read_pipeline.md) §"Recall scope".
- `max_results` — a **safety cap on returned items**, not a ranking knob. A caller-supplied count does not determine the answer's shape. `0` means the server default.
- `confidence_threshold` — the semantic lane keeps a memory only when the cue's cosine to it reaches this value; it does not filter on a memory's `confidence`. Default: 0.0.
- `session_filter` — restrict to specific sessions. `None` means every session in the caller's space.
- `age_bound_unix_nanos` — inclusive lower bound for passage source time.
  The source must supply an instant with `nanos` at or above the bound.
  Event-targeted constraints use the resolved interval of the assertion
  being matched.
- `as_of_record_time_unix_nanos` — bi-temporal **time-travel** anchor. When set, statement/relation results are resolved against the state the substrate believed at record-time `t` (`extracted_at <= t AND (record_invalidated_at IS NULL OR record_invalidated_at > t)`), and `t` also becomes the reference point for the recency-ranking decay. `None` is the current-state default.
- `kinds`, `speaker`, `entity` and `state` restrict memory eligibility before ranking. State accepts `current`, `superseded` and `forgotten`. `forgotten` selects soft-forgotten memories before their restore deadline.
- `salience_floor` — minimum salience for inclusion. Default 0.0.
- `include_edges` — if true, each result carries its memory edges. Default false.
- `include_graph` defaults to true. It enables bounded one-hop graph scoring from the top fused candidates.
- `resolved_cell` — optional caller-declared `(subject, predicate)` address for claim lookup. The server does not infer the cell from `cue_text` or `subject_name`.
- `want` — selects a declared-cell claim shape, passage recall, or an [opt-in checked relationship projection](#32-checked-relationship-projections). Omission selects passage recall.
- `claims_cursor` — pages the declared cell's `Set` answer. The response carries claim rows in `claims` and echoes their address in `cell`.
- `event_operator` — selects the explicit exact-space [event query](#31-explicit-event-operators). Its operands, projection and page size govern that query independently of passage ranking and `max_results`.
- `txn_id` — when set, lane reads include that transaction's buffered writes over the pinned generation snapshot.
- `include_text` — if true, each result carries the memory's stored UTF-8 text, at the cost of one batched read against the per-shard `texts` table. When unset, hit and exchange-member text are empty strings.
- `trace` — opt-in structured observability. When true the **final** response frame carries a populated `trace: RecallTrace` (retriever lanes, filter-chain survivor counts, fusion scores, rerank outcome, total wall-time). Zero-cost when false. Distinct from the debug-only `QUERY_TRACE` op, which returns rendered text.

RECALL executes locally without external model or embedding calls. It can add
the semantic lane by reusing a query vector from the server's cue cache for the
effective namespace and space, current credential epoch and matching vector
space. A cache miss or unavailable cache leaves lexical and structured
discovery. RECALL takes cue text and returns no raw vectors. Use
`ENCODE_VECTOR_DIRECT` (§2) to ingest precomputed vectors.

#### 3.1 Explicit event operators

`event_operator` is a CBOR map with a snake_case `op` tag.

| `op` | Required fields | Optional fields |
|---|---|---|
| `list` | `operand`, `projection` | `cursor`, `page_size` |
| `count_distinct` | `operand`, `projection` | |
| `intersect` | `operands` (2–8), `projection` | `cursor`, `page_size` |
| `time_window` | `operand`, `projection`, `interval` | `cursor`, `page_size` |

Each operand has `entity_ids` and `predicate_ids` arrays with at most 32
distinct IDs apiece. Entity IDs are 16-byte CBOR byte strings and predicate
IDs are `u32` registry IDs. Duplicate IDs collapse in first-occurrence order.
An omitted or empty array leaves that filter unrestricted. A populated entity
array matches any listed participant, and a populated predicate array matches
any listed predicate. A row must satisfy both filters.

`projection` is a map tagged by `kind`. `event_id` projects event identities.
`value` projects canonical entity or typed scalar objects and accepts an
optional `schema_type` (`u32` schema entity-type ID). With `schema_type`, only
entity objects of that exact type match. Every intersection operand uses the
one shared projection.
`interval` carries `start_unix_nanos` and `end_unix_nanos` as `u64` values,
with `start_unix_nanos < end_unix_nanos`. The window includes events whose
promoting assertion supplies a comparable resolved interval that overlaps
the window. Bounds are half-open. See the [event time model](../02_data_model/07_statement.md#event-identity-time-and-distinct-values).

The first page omits `cursor`. An explicit `page_size` is in `1..=1000`.
Omission selects the RECALL default of 50. The server also applies its admitted
page byte and work budgets. A continuation is the opaque CBOR byte string
from `next_cursor` (57 bytes). It binds the original operation and normalized
operands, effective principal and scope, authorization generation, pinned
generation and snapshot/overlay, and last distinct key. Each resume rechecks
current authorization, visibility and key custody. The owning shard retains
up to 32 leases, further limited by read-admission capacity, with a 60-second
idle expiry. The lease ends at the terminal page, expiry, generation close or
invalidation.

Unknown tags or fields, invalid ID encodings, excess distinct filters, and
invalid intervals fail typed payload decoding with `MalformedPayload`.
This includes supplying paging fields to `count_distinct`. Combining an
event operator with `want`, `resolved_cell` or a nonempty `claims_cursor`, or
supplying an out-of-range operand count or page size, yields
`InvalidArgument`. Invalid, stale or
request-mismatched cursors also yield `InvalidArgument`. Revoked authorization
or destroyed key custody yields `PermissionDenied`. Errors use the native
terminal `ERROR` frame, with no passage fallback. See
[native error handling](07_error_handling.md).

#### 3.2 Checked relationship projections

The numeric `want` values `Checked = 4`, `CheckedList = 5` and
`CheckedCount = 6` select a checked relationship read. The cue must ground
against the space's inventory to a relationship or chain with bound operand
roles. The planner preserves the grounded terminal class and event-time
constraints. Known entity or predicate ambiguity can prevent a checked
answer. Use `Checked` for a value or a grounded existence result,
`CheckedList` for distinct typed endpoints and `CheckedCount` for their
exact distinct count after execution exhausts the admitted population.

The native decoder accepts numeric `want` values 0 through 6. Other numeric
selectors fail payload decoding with `MalformedPayload`.

These wants use the same authorization and exact-space snapshot as recall.
They cannot be combined with `resolved_cell`, a nonempty `claims_cursor`
or `event_operator`. An explicit checked proof reserves its required source
memories before ranked context is selected for remaining capacity. The admitted
hit page is bounded by `max_results` and by ten. Neither the passage page nor its
ordering determines list membership or the count. An unsupported,
ambiguous or unfinished proof returns the appropriate
[`checked_answer`](#checked-answer) disposition alongside any available
discovery context.

### 4. PLAN_REQ (0x22)

```rust
struct PlanRequest {
    start: PlanState,
    goal: PlanState,
    budget: PlanBudget,
    strategy_hint: Option<PlanStrategy>,
    session_filter: Option<Vec<SessionId>>,
    txn_id: Option<TxnId>,                   // reads the transaction's snapshot, including its pending writes
    trace: bool,                             // opt-in structured PlanTrace on the final frame
    act_as: Option<ActAs>,                   // effective identity; None = the connection's own identity
}

enum PlanState {
    ByMemoryId(MemoryId),
    ByText(String),                          // server embeds and finds the closest memory
    ByVector { offset: u32, dim: u16 },     // raw section
}

struct PlanBudget {
    max_steps: u32,                          // max plan length
    max_wall_time_ms: u32,                   // wall-clock cap
    max_branches_explored: u32,              // search-space cap
}

enum PlanStrategy {
    Auto = 0,
    AStar = 1,
    Mcts = 2,
    AttractorRollout = 3,
}
```

Notes:

- `start` and `goal` can each be referenced by `MemoryId`, by text (server embeds), or by raw vector.
- `budget` is required; planning is unbounded otherwise.
- `strategy_hint` lets the planner override be controlled; `Auto` is the default.
- `trace` — opt-in structured observability, the read-side counterpart to `ENCODE`'s `wait: derived`. When true the final frame carries a populated `trace: PlanTrace` (every explored node with its direction/depth/parent edge, and the meeting points of the bidirectional search).

### 5. REASON_REQ (0x23)

```rust
struct ReasonRequest {
    observation: ObservationInput,
    depth: u32,                              // max graph traversal depth
    confidence_threshold: f32,               // [0, 1]
    session_filter: Option<Vec<SessionId>>,
    max_inferences: u32,                     // max inference steps to emit
    budget_wall_time_ms: u32,                // wall-clock cap
    txn_id: Option<TxnId>,                   // reads the transaction's snapshot, including its pending writes
    trace: bool,                             // opt-in structured ReasonTrace on the final frame
    act_as: Option<ActAs>,                   // effective identity; None = the connection's own identity
}

enum ObservationInput {
    ByMemoryId(MemoryId),
    ByText(String),
}
```

Fields:

- `observation` — what to reason about. Either an existing memory or new text.
- `depth` — graph traversal depth limit. Default 5.
- `confidence_threshold` — only emit inferences above this confidence.
- `max_inferences` — limit on inference steps. Default 50.
- `budget_wall_time_ms` — wall-clock cap. Default 5000 (5 seconds).
- `trace` — opt-in structured observability. When true the final frame carries a populated `trace: ReasonTrace`: the base candidate set, the walk (considered edges plus each drop reason — edge kind, tombstone, already-visited, confidence, supporting/contradicting caps), the per-memory score breakdown, and whether the centroid was computed.

### 6. FORGET_REQ (0x24)

```rust
struct ForgetRequest {
    memory_id: MemoryId,
    mode: ForgetMode,                        // Soft or Hard
    txn_id: Option<TxnId>,
    act_as: Option<ActAs>,                   // effective identity; None = the connection's own identity
}

enum ForgetMode {
    Soft,                                    // tombstone; recoverable before restore_until
    Hard,                                    // overwrite; unrecoverable
}
```

Notes:

- `mode = Soft` is the default for `FORGET_REQ`; `Hard` requires the agent to have appropriate permissions.
- To retry FORGET idempotently, reuse the request envelope’s `idempotency_key`.

### 7. SUBSCRIBE_REQ (0x30)

```rust
struct SubscribeRequest {
    filter: SubscriptionFilter,
    include_history: bool,                   // start at journal position 0 when no cursor is supplied
    from_cursor: Option<SubscriptionCursor>, // resume strictly after this position
    max_inflight: u32,                       // positive upper bound on a journal read page
    act_as: Option<ActAs>,                   // effective identity; None = the connection's own identity
}

struct SubscriptionFilter {
    session_filter: Option<Vec<SessionId>>,  // None = all sessions
    kinds: Option<Vec<MemoryKind>>,          // None = all kinds
    similar_to: Option<SimilarityFilter>,    // optional similarity match
    spaces: Option<Vec<SpaceId>>,            // scopes the stream to specific spaces; see note below
    memory_ids: Option<Vec<MemoryId>>,       // None = no memory-id restriction; scopes the stream to specific memories
}

struct SimilarityFilter {
    reference_memory_id: MemoryId,
    threshold: f32,                          // cosine similarity threshold
}
```

`from_cursor` is a map with `generation` (CBOR byte string of exactly 16
bytes) and `position` (uint64), or null. The default live start is the
current journal tail. An explicit cursor takes precedence over
`include_history`. The space filter must contain only the effective space ID as a 16-byte CBOR
byte string and have at least one entry. Session, kind, similarity
and memory filters govern ordinary change events and lifecycle, superseded and
restored journal entries; a journal entry is judged by the memory it names.
An empty list filters nothing. Lag records cover the authorized space. See [SUBSCRIBE](../05_operations/05_subscribe.md).

### 8. UNSUBSCRIBE_REQ (0x31)

```rust
struct UnsubscribeRequest {
    target_stream_id: u32,                   // the stream_id of the SUBSCRIBE_REQ to cancel
}
```

Send the unsubscribe on a different stream from the subscription it cancels.
The target is looked up on the same connection. If the connection has no bound
space, the request uses the effective space recorded when the target
subscription was authorized and reserved, including a space selected by
delegated `SUBSCRIBE`. If neither provides a space, the server returns
`SpaceRequired` (0x004D) without changing any subscription. The server emits
the final EOS on the original subscription stream when cancellation completes.

### 9. TXN_BEGIN (0x40)

```rust
struct TxnBeginRequest {
    txn_id: TxnId,                           // client-supplied; 16 bytes
    timeout_seconds: u32,                    // auto-abort after this; default 60, max 300
    act_as: Option<ActAs>,                   // effective identity; binds the whole txn
}
```

Notes:

- The client supplies the `txn_id` (typically UUIDv7).
- The server validates that `txn_id` isn't already in use within the space.
- TXN_BEGIN fixes the transaction's effective identity. TXN_COMMIT and TXN_ABORT may restate it with `act_as`, which routes the request to the selector's namespace shard and resolves the receipt's space. See the [transaction scope rules](../05_operations/04_transactions.md#2-txn_begin).

### 10. TXN_COMMIT (0x41)

```rust
struct TxnCommitRequest {
    txn_id: TxnId,
    act_as: Option<ActAs>,                   // optional; see transaction scope rules
}
```

Omit `act_as` on the wire when unset. A supplied selector follows the
[transaction scope rules](../05_operations/04_transactions.md#2-txn_begin)
and must pass the same ACT_AS, `may_act` and grant checks as TXN_BEGIN.
For an open transaction, a mismatch in the authority or connection from
TXN_BEGIN yields `TxnNotFound`. An authorized commit can replay a durable
receipt by resolving its space and supplying its `txn_id`.

The server applies all buffered operations from this transaction atomically. If commit fails (e.g., a conflict), `ERROR` is returned.

### 11. TXN_ABORT (0x42)

```rust
struct TxnAbortRequest {
    txn_id: TxnId,
    act_as: Option<ActAs>,                   // optional; see transaction scope rules
}
```

Omit `act_as` on the wire when unset. A supplied selector follows the
[transaction scope rules](../05_operations/04_transactions.md#2-txn_begin)
and must pass the same ACT_AS, `may_act` and grant checks as TXN_BEGIN.
A mismatch in the authority or connection from TXN_BEGIN yields
`TxnNotFound`.

All buffered operations are discarded.

### 12. CANCEL_STREAM (0x50)

```rust
struct CancelStreamRequest {
    target_stream_id: u32,                   // the stream to cancel
    reason: CancellationReason,              // optional session
}

enum CancellationReason {
    ClientUnneeded,
    Timeout,
    Other(String),
}
```

The server stops emitting frames on `target_stream_id` and emits a final EOS frame.

### 13. PING (0x10)

```rust
struct PingRequest {
    client_timestamp_unix_nanos: u64,
}
```

### 14. CLIENT_PONG (0x11)

```rust
struct ClientPongRequest {
    server_timestamp_unix_nanos: u64,        // the timestamp from SERVER_PING
    client_timestamp_unix_nanos: u64,        // current client time
}
```

### 15. BYE (0x1F)

```rust
struct ByeRequest {
    reason: Option<String>,                  // optional log session
}
```

### 26. LINK_REQ (0x25) / UNLINK_REQ (0x26)

The explicit edge verbs. `ENCODE` carries no `edges` list; a client that wants a specific edge writes it with `LINK`.

```rust
struct LinkRequest {
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
    weight: f32,
    txn_id: Option<TxnId>,
    act_as: Option<ActAs>,
}

struct UnlinkRequest {
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,                          // (source, target, kind) identifies the edge
    txn_id: Option<TxnId>,
    act_as: Option<ActAs>,
}
```

Both endpoints must resolve within the caller's effective `(namespace, space)`. Both ops publish an `EdgeAdded` / `EdgeRemoved` event on the unified edge feed (§43.3).

### 27. MEMORY_LIST_REQ (0x27)

Keyset-paginated enumeration of the caller's memories. Unlike `RECALL` this is not a ranked retrieval — it is an ordered scan with filters, for operator tooling, exports and UI listings.

```rust
struct MemoryListRequest {
    sort: MemoryListSort,                    // Created = 0
    dir: MemoryListDir,                      // Asc = 0 | Desc = 1
    limit: u32,                              // 1–100
    cursor: Vec<u8>,                         // empty on the first page
    kinds: Vec<MemoryKind>,                  // empty = all kinds
    q: Option<String>,                       // literal lexical query
    state: MemoryListStateWire,              // current (default), superseded, forgotten
    pipeline: Option<MemoryListPipelineWire>, // settled, processing, failed
    speaker: Option<String>,
    entity: Option<WireUuid>,
    session: Option<SessionId>,
    ids: Vec<MemoryId>,                       // empty = all IDs; at most 100
    ingested_from: Option<u64>,              // inclusive Unix nanoseconds
    ingested_to: Option<u64>,                // inclusive Unix nanoseconds
    act_as: Option<ActAs>,
}
```

The scan orders by `ingested_at` (`sort = Created`) and the inclusive
`ingested_from` / `ingested_to` range filters on it. Each item can
independently carry its structured `created_at`. Resume with the opaque
keyset token issued for the same effective scope, order and filters. A
changed order or filter is `InvalidField(cursor)` with a reason beginning
`stale_cursor`.

### MEMORY_GET (0x002B / 0x00AB)

The request has `memory_id` and optional `act_as`. The response contains
`memory` (a list row), `text_len`, `lsn`, `stored_at` (the ingestion time),
optional `supersedes` and `superseded_by`, and a `pipeline` wrapped
in `Known`. Pipeline detail contains `settled`, `halted` and `stages`.
`settled` means the attempt completed all required work; `halted` means it
ended with nothing outstanding and a failed stage. Each stage
record includes `stage`, `state`, `attempt` and nullable `at`. A failed
stage includes `cause`.

### SESSION_GET (0x002C / 0x00AC)

The request has `session_id` and optional `act_as`. The response is one
`SessionView` with `session_id`, `created_at_unix_nanos`,
`last_active_unix_nanos`, optional `title` and exact `memory_count`.

### MEMORY_SIMILAR (0x002D / 0x00AD)

The request has `memory_id`, optional `limit` and `min_score`,
`same_speaker` (default false) and optional `act_as`. The response contains
`items` (each a `memory` list row and cosine `score`) and `incomplete`.
Items form a ranked prefix that fits in the response frame. `incomplete` is
true when the scan leaves rows unvisited or the frame budget cuts the prefix.

### MEMORY_SPEAKERS (0x002E / 0x00AE)

```rust
struct MemorySpeakersRequest {
    limit: u32,                              // 1–100
    cursor: Vec<u8>,                         // empty on the first page
    act_as: Option<ActAs>,
}

struct MemorySpeakersResponse {
    speakers: Vec<String>,
    next_cursor: Vec<u8>,                    // empty when exhausted
}
```

Each name is the creator name of at least one current memory in the
effective space, listed once, in the spelling it was first written with.
A name is exactly what `MEMORY_LIST`'s `speaker` filter accepts. A page
visits at most 1024 speaker rows, so it can be short, or empty, with a
`next_cursor`. Resume with the `next_cursor` verbatim. Any other cursor, or
a `limit` outside 1–100, is `InvalidField` naming the field.

### 28. MEMORY_INSPECT_REQ (0x28)

```rust
struct MemoryInspectRequest {
    memory_id: MemoryId,
    section_limit: Option<u32>,
    as_of: Option<u64>,
    include: Vec<MemoryInspectInclude>,       // optional entries: vector
    act_as: Option<ActAs>,
    trace: bool,                             // defaults to false; omitted when false
    limit: Option<u32>,                       // omitted for the configured maximum
    cursors: Option<InspectCursors>,          // omit to start every collection
}
```

`section_limit` defaults to 50 and accepts 1–200. Engine maxima are 200
each for statements, entities and relations, 256 per link direction, 64
questions, 512 keyword terms, 5 indexing rows and 3 exchange members.
The read returns the available anatomy of one memory. Missing, foreign or
forgotten memories return `MemoryNotFound`. See the
[record-time and section limits](../05_operations/03_read_pipeline.md#memory-inspect-record-time).

`trace = true` requests [scoped inspection diagnostics](#63-memory_inspect_resp-0xa8),
source context and a page of each settled assertion and receipt collection.
The effective caller needs `RECALL`. Each request reads the memory, source
context and settled rows under the same scope and liveness checks.

`limit` applies to each traced collection and is separate from
`section_limit`. Omit it to use the startup setting
`[retrieval].memory_inspect_max_rows` (range 1–64, default 64). A larger
request limit is clamped. Zero, or a limit or cursor with `trace = false`,
return `InvalidArgument`.

`cursors` is an optional CBOR map with optional keys `assertions`,
`detect_findings`, `compose_used`, `compose_unused`, `compose_outcomes`,
`admit_outcomes`, `admit_downgrades` and `admit_diagnostics`. Supply the
corresponding page's `next` value verbatim to resume it. An omitted key
starts that collection at its first row. Each cursor is an opaque 52-byte
CBOR byte string bound to the effective namespace, space, memory,
collection and derivation snapshot. Unsupported, damaged or incorrectly
encoded tokens return `MalformedPayload`. Cursors for another collection
or memory return `InvalidInspectCursor`. If the referenced derivation
snapshot changed, `StaleInspectCursor` tells the client to restart the read.

### Native memory lifecycle frames

All five requests carry `memory_id` and may carry `act_as`. The effective
caller acts in one existing (namespace, space). A missing or foreign memory
returns `MemoryNotFound`. The normal request and response envelopes apply.

| Operation | Request / response | Effective grant | Additional request fields | Response fields |
|---|---|---|---|---|
| MEMORY_HISTORY | 0x0035 / 0x00B5 | RECALL | `limit` (default 50), `cursor?` | `items`, `next_cursor?`, `truncated_before?` |
| MEMORY_RELATED | 0x0036 / 0x00B6 | RECALL | `limit` (default 5), `group?`, `cursor?` | `groups` |
| MEMORY_SUPERSEDE | 0x0037 / 0x00B7 | ENCODE and FORGET | `text`, `session_id`, `source_context?` | `memory_id` (replacement), `superseded_id`, `lsn`, `pending_stages` |
| RESTORE | 0x0038 / 0x00B8 | FORGET | — | `memory_id`, `outcome` (`restored` or `already_active`) |
| REEXTRACT | 0x0039 / 0x00B9 | ENCODE | — | `memory_id`, `outcome` (`queued` or `already_extracted`), `write_lsn` |

Both page limits are integers from 1 through 100. Cursors are opaque. Omit
the request cursor for the first page. The response omits an exhausted
`next_cursor`. A related continuation requires its original `group`.

History entries carry `at` (Unix nanoseconds), `change`, and optional
`object_id`, `by_memory` and `actor`. The change tags are `stored`,
`fact_added`, `fact_superseded`, `fact_retracted`, `relation_added`,
`relation_superseded`, `linked`, `unlinked`, `superseded`, `forgotten`,
`restored` and `reextracted`. The trim watermark `truncated_before` is
expressed in Unix nanoseconds. Each related group carries `group`, `count`,
`count_exact`, `items` and optional `next_cursor`. An item carries a `memory`
list row and `via`, the evidence IDs it shares with the anchor memory (omitted
when empty). Each related memory appears once per group. See the
[history and related read guarantees](../05_operations/03_read_pipeline.md#memory-history-and-related-reads).

ENCODE and MEMORY_SUPERSEDE accept optional `client_request_id` on the
request envelope. It is opaque UTF-8 text of 1–128 bytes. Write replay uses
the envelope's `idempotency_key`. Lifecycle conflicts use the
[typed error detail](07_error_handling.md#named-memory-lifecycle-conflicts).

RESTORE and REEXTRACT take their request identity from the operation key:
the envelope's `idempotency_key`, or the server request ID when the key is
absent. The request is the memory ID and the effective subject in the
exact (namespace, space). A retry with the same key and the same request
returns the recorded response, including `already_active`,
`already_extracted` and an already queued `queued`, with `replayed=true` in
the receipt. The same key with a different request, or with a recorded
response no longer held, is refused with `IdempotencyConflict`. A recorded
response expires with the transaction receipt that recorded it. Bulk
re-extract selectors and an operator restore without a caller record no
response. See the [replay check](../../crates/brain-server/src/shard/space_operations/admin.rs#L128)
and [response store](../../crates/brain-metadata/src/space_txn_receipt.rs#L111).

See the [payload definitions](../../crates/brain-protocol/src/ops/memory.rs#L613),
[request envelope](../../crates/brain-protocol/src/envelope/meta.rs#L75),
[grant mapping](../../crates/brain-ops/src/dispatch.rs#L749), and canonical
corpus examples for [history](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_history.json),
[related](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_related.json),
[supersede](../../crates/brain-protocol/tests/conformance/corpus/req_memory_supersede.json),
[restore](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_restore.json),
and [re-extract](../../crates/brain-protocol/tests/conformance/corpus/resp_memory_reextract.json).

### 28a. MEMORY_FEEDBACK_REQ (0x29)

```rust
struct MemoryFeedbackRequest {
    recall_request_id: Option<RequestId>,    // optional (omitted when absent): the recall being judged
    items: Vec<MemoryFeedbackItem>,          // 1..=64, each naming a distinct memory
    act_as: Option<ActAs>,
}

struct MemoryFeedbackItem {
    memory_id: MemoryId,
    verdict: FeedbackVerdict,                // Used = 0 | NotUsed = 1 | Wrong = 2
    statement_id: Option<StatementId>,       // optional (omitted when absent): the claim the verdict is about
}
```

The caller's verdicts on memories a recall returned. They feed recall ranking in the caller's `(namespace, space)`; they change no memory and no claim. Requires the `ENCODE` permission bit, because the request writes.

- An empty `items`, more than 64 items, or a memory named twice refuses the whole frame as `MalformedPayload`. Nothing is recorded from a refused frame.
- A `verdict` byte outside `0..=2` refuses the whole frame. There is no unknown-verdict fallback: a misread verdict would move ranking the wrong way.
- `Wrong` is a ranking signal, not a correction. The response names the current claims the `Wrong` memories evidence; the caller changes them with `STATEMENT_SUPERSEDE` or `STATEMENT_RETRACT`.
- A repeat of an envelope `idempotency_key` counts once and is answered from the first application's receipt.

### 29. GET_CAPABILITIES_REQ (0x32)

```rust
struct GetCapabilitiesRequest {
    act_as: Option<ActAs>,
}
```

Available to every authenticated client; **not** admin-only. Returns the per-shard feature flags so clients can avoid issuing requests the shard cannot serve.

### 30. GRAPH_FETCH_REQ (0x163)

Paginated export of the caller's whole typed graph — nodes and edges.

```rust
struct GraphFetchRequest {
    limit: u32,                              // 1..=500 rows (nodes + edges) per page
    cursor: Vec<u8>,                         // opaque; empty for the first page
    include_statements: bool,
    include_memories: bool,
    include_memory_edges: bool,
    include_tombstoned: bool,
    validity: ValidityFilterWire,            // relations and statements kept
    act_as: Option<ActAs>,
}
```

`include_memories` and `include_memory_edges` are what let one export carry both layers: the typed graph (entities, statements, relations) and the cognitive layer (memories and the edges between them) in a single node/edge vocabulary.

### 31. MATERIALIZE_PROCEDURAL_REQ (0x164)

Renders the subject's current textual Preference claims in the calling space into a system block ready for LLM prompt injection.

```rust
struct MaterializeProceduralRequest {
    space_id: SpaceId,
    session_filter: Option<Vec<SessionId>>,
    top_k: u32,
    min_confidence: f32,
    categories: Vec<String>,                 // empty = every behaviour category
    act_as: Option<ActAs>,
}
```

### 32. SPACE_CREATE_REQ (0x70) / SPACE_LIST_REQ (0x71) / SPACE_DELETE_REQ (0x72)

The space registry. **Non-admin**, scoped to the caller's `(namespace, space)`. `CREATE` and `DELETE` act on the caller's *effective* space (selected by `act_as`, or the key's bound space); `LIST` enumerates the caller's namespace's spaces.

```rust
struct SpaceCreateRequest {
    metadata: Option<Vec<u8>>,               // opaque caller blob (quota hints, labels)
    act_as: Option<ActAs>,
    extraction: ExtractionMode,
}

struct SpaceListRequest {
    limit: u32,                              // 1..=SPACE_LIST_MAX_LIMIT (1000)
    cursor: Vec<u8>,                         // empty, or the 16-byte space id of the last placement the page before visited
    spaces: Vec<String>,                     // optional, omitted when empty; 1..=SPACE_LIST_MAX_SPACES (200) distinct space strings
    act_as: Option<ActAs>,
}

struct SpaceDeleteRequest {
    act_as: Option<ActAs>,
}
```

`SPACE_CREATE` is idempotent: a create for an existing space returns the existing row with `created = false`, and a retry with the envelope idempotency key that created the space returns the original answer, `created = true`. A space must be created with `SPACE_CREATE` before any memory read or write in it; a read or write in a space never created is refused with `InvalidArgument` (code 64, `0x0040`) and the message "space not found". No write creates a space.

`extraction` accepts `enabled` or `disabled` and defaults to `enabled` when
omitted. The mode is fixed for the lifetime of the space. A replay with a
different mode fails with `InvalidField(extraction)`.

`SPACE_DELETE` is GDPR erasure of the caller's effective space: every row under `(namespace, space)` is removed, hard and immediately. There is no soft mode.

`SPACE_LIST` pages the namespace's space catalog in space id order and visits at most `SPACE_LIST_MAX_SCAN` (2048) placements per page.

With `spaces`, `SPACE_LIST` answers only the named spaces: each string names a space as `act_as.space` does, and is looked up by the id it derives in the caller's namespace. The page holds the named spaces that exist, in space id order, paged by `limit` and `cursor` as the whole listing is; a string naming no space of the caller's namespace is absent from the page, not refused. More than `SPACE_LIST_MAX_SPACES` (200) strings, a string named twice, and a string `act_as.space` refuses (blank, a control character, longer than its byte cap) are refused `InvalidField(spaces)`.

A listed row is read without opening its space: from the resident generation when the space is resident, otherwise from the space's summary in the namespace control store, which an idle generation records when it leaves residency and an open removes before the generation can take a write. Only a space with neither — one whose generation stopped without a close — is opened to read it.

Every registry list (`SPACE_LIST`, `SESSION_LIST`, `ENTITY_TYPE_LIST`, `EXTRACTOR_LIST`) pages the same way: `limit` is required and must be in `1..=1000` (`0` and larger values are refused `InvalidField(limit)`); `cursor` is required, empty on the first page and otherwise the `next_cursor` of the page before; a cursor that does not decode for that list is refused `InvalidField(cursor)`. A non-empty `next_cursor` means rows may follow: a page can be shorter than `limit`, even empty, when its scan budget stops it, so a client pages until `next_cursor` is empty. A cursor is a position inside the caller's own `(namespace, space)` rows, never an authority.

### 33. SESSION_CREATE_REQ (0x73) / SESSION_LIST_REQ (0x74) / SESSION_DELETE_REQ (0x75)

The session registry. **Non-admin**, scoped to the caller's `(namespace, space)`. A session is a conversation/run grouping within a space — soft grouping, never an isolation boundary.

```rust
struct SessionCreateRequest {
    session_id: SessionId,                   // the client's opaque u64
    title: Option<String>,
    act_as: Option<ActAs>,
}

struct SessionListRequest {
    limit: u32,                              // 1..=SESSION_LIST_MAX_LIMIT (1000)
    cursor: Vec<u8>,                         // empty, or last_active (u64 BE) ‖ session_id (u64 BE) of the last session listed
    act_as: Option<ActAs>,
}

struct SessionDeleteRequest {
    session_id: SessionId,
    hard: bool,                              // false (default) = soft, 7-day grace; true = zero immediately
    act_as: Option<ActAs>,
}
```

`SESSION_CREATE` is idempotent. `SESSION_LIST` pages one space's sessions newest-first by `last_active`, ties by `session_id` descending, and reads at most `limit + 1` index entries per page. The default session (`session_id = 0`) is **non-deletable**.

The tenant-facing session registry includes `SESSION_GET`. `SESSION_CREATE` carries the optional `title` and is `act_as`-aware.

### SPACE_STATE (0x007D / 0x00FD)

The request selects the effective space using optional `act_as`. The
response reports counts and logical live bytes in the four store classes,
with the current stats epoch. Census facets are `counts` (`memories`,
`entities`, `relations`, `sessions`, `statements`, `forgotten`) and
`by_kind` (`episodic`, `semantic`, `consolidated`). Each facet value
is `exact` with a count or `unindexed`. The forgotten count covers
soft-forgotten memories whose restore deadline is still in the future.
Records measure encoded memory values,
vectors measure stored embedding bytes, lexical measures indexed UTF-8 text,
and graph measures encoded entity and relation rows. Rebuilding statistics
report `unknown/rebuilding`. Missing or corrupt statistics report
`unknown/unavailable`. See the [CBOR layout](02_wire_format.md#9-operation-metadata).

### SPACE_STATUS (0x0060 / 0x00E0)

Read the effective space's settlement and schema re-derivation progress
using `RECALL`. A fresh space queried with a space-bound key produces this
exchange. The notation shows decoded CBOR items in payload order.
`generation_bytes` denotes the space's actual 32-byte schema ID as a CBOR
byte string.

```text
C → S  0x0060  stream=5  EOS
       RequestEnvelope {}
       {}

S → C  0x00E0  stream=5  EOS
       ResponseEnvelope with receipt.op=0x0060 and outcome.kind="ok"
       {
         "accepted_write_lsn": 0, "settled_through_lsn": 0, "settled": true,
         "quiescent": true,
         "embedding_pending": 0, "extraction_pending": 0, "entity_resolution_pending": 0,
         "statement_indexing_pending": 0, "lexical_publication_pending": 0,
         "statement_vectors_queued": 0, "statement_vectors_in_flight": 0,
         "links_pending": 0, "auto_edges_pending": 0, "temporal_edges_pending": 0,
         "consolidation_pending": 0, "failed_writes": 0,
         "open_references": 0, "ambiguous_references": 0, "unkeyed_references": 0,
         "refused_facts": 0,
         "first_failure": null, "latest_failure": null,
         "schema_rederivation": {
           "schema_generation_id": generation_bytes, "state": "idle", "scan_complete": false,
           "examined": 0, "replaced": 0, "skipped": 0, "pending": 0, "failed": 0
         },
         "processing_lag": 0, "processing_lag_budget": 1024
       }
```

For a selector that resolves to a space that has never been created, the
reply is `ERROR` (0x00FF) with EOS on stream 5. The response envelope's
receipt has `op=0x0060` and `outcome={kind: "refused", code: 64}`.
The following error body has `code=64` and a message beginning `space not found`.

`schema_rederivation` is required. Its `schema_generation_id` identifies the
target. The boolean `scan_complete` says whether the scan has finished.
The `u64` counters `examined`, `replaced`, `skipped`, `pending` and `failed`
belong to that target. `pending` counts eligible queued or in-flight work.
`idle` is the initial system-only baseline. A started rebuild reports
`running` while the scan or its queued work remains outstanding. After the
scan and work drain, the state is `complete` if `failed` is zero and
`failed` otherwise. Read progress and the write settlement fields from
one authorized snapshot. Write settlement and `WAIT_SETTLED` use the write
frontier independently of schema progress.

See [status body encoding](02_wire_format.md#space_status-body-maps),
[settlement semantics](../05_operations/05_subscribe.md#4-settlement-and-repair)
and the [schema activation and rebuild lifecycle](../03_schema/05_versioning.md).

### RECEIPT_LOOKUP (0x007E / 0x00FE)

The request carries optional `act_as` and exactly one lookup selector
under `by`. A completed receipt under the effective space returns
`found` with the original receipt. An admitted, unfinished operation
returns `in_flight`. A missing, expired or out-of-scope receipt returns
`not_found`. The lookup's own receipt is in its response envelope.
See the [CBOR layout](02_wire_format.md#9-operation-metadata).

### 33a. LLM_CREDENTIAL_PUT_REQ (0x76) / GET (0x77) / DELETE (0x78) / VERIFY (0x79)

A namespace's own LLM provider key. **Non-admin**, gated on `LLM_CREDENTIAL`
(bit 7), and keyed off the namespace the caller's API key is bound to — never
off anything in the body, so a key can only ever act on its own tenant's
credential.

```rust
struct LlmCredentialPutRequest {
    kind: String,                            // "openai" or "anthropic"
    provider: String,                        // tenant's label
    base_url: String,                        // API base URL, including any path prefix
    model: String,
    api_key: Option<String>,                 // omitted for a model-only update
    act_as: Option<ActAs>,
}

struct LlmCredentialGetRequest {
    act_as: Option<ActAs>,
}

struct LlmCredentialDeleteRequest {
    act_as: Option<ActAs>,
}

struct LlmCredentialVerifyRequest {
    act_as: Option<ActAs>,
}
```

```rust
struct LlmCredentialPutResponse {
    kind: String,
    provider: String,
    base_url: String,
    model: String,
    fingerprint: String,
    created_at_unix_nanos: u64,
    replaced: bool,
}

struct LlmCredentialView {
    kind: String,
    provider: String,
    base_url: String,
    model: String,
    fingerprint: String,
    created_at_unix_nanos: u64,
    inherited: bool,                         // always false for namespace chat credentials
}

struct LlmCredentialGetResponse {
    credential: Option<LlmCredentialView>,
}

struct LlmCredentialDeleteResponse {
    existed: bool,
}

struct LlmCredentialVerifyResponse {
    outcome: VerifyOutcome,
    provider: String,
    model: String,
    detail: Option<String>,
}
```

All four operations address the authenticated namespace's chat credential.
PUT requires TLS, mTLS, or a loopback peer. When `api_key` is supplied, Brain
seals it, stores the canonical API prefix, and returns `replaced = true` if a
row already existed. The key is never returned. GET returns a display-safe
fingerprint and DELETE reports whether a row was revoked.

An omitted or null `api_key` requests a model-only update. The request must
identify the installed credential's dialect, label and URL. The identity
comparison and model write use one transaction. The update retains the
original sealed key, endpoint, fingerprint and creation timestamp, and reports
`replaced = true`. A missing row or different provider identity or URL requires
a new key (`LlmCredentialBaseUrlKeyRequired`, `0x0068`). The submitted URL must
also pass Brain's URL policy. A supplied empty string is an invalid key.

VERIFY checks a snapshot of the stored row using authenticated `GET <base>/models`.
A 2xx model list confirms the stored model if it contains it, or establishes
its absence if it omits the model and `has_more` is unset or false. An
undecodable list, a list that exceeds the 1 MiB body limit, or a list that
omits the model and sets `has_more: true` triggers one minimal completion.
HTTP 400, 404 or 405 from `/models` also triggers the completion, using
`POST <base>/chat/completions` for OpenAI or `POST <base>/messages` for
Anthropic. The shared provider policy rejects redirects and checks resolved
addresses before connection. One 10-second deadline covers admission and
both requests.

| Wire outcome | Meaning |
|---|---|
| `ok` | A 2xx model list contains the stored model, or the fallback completion returned 2xx. |
| `unauthorized` | Provider HTTP 401 or 403, or the saved key cannot be used as an authentication header. |
| `not_found` | A 2xx model list omits the stored model and has no further page, or the fallback completion returned HTTP 400, 404 or 405. |
| `unreachable` | Other network failures or provider statuses that could not establish the check. |
| `refused_by_policy` | The saved API URL, a resolved address, or an HTTP redirect was refused. |
| `tls_error` | The transport reported a TLS protocol or certificate error. |
| `timeout` | The check or connection deadline elapsed, or the provider replied with HTTP 408 or 504. |
| `rate_limited` | Provider HTTP 429. |

The response identifies the checked provider and model. Optional `detail` is
Brain-authored text drawn from the outcome and contains no provider response
body or transport error text. With no stored chat credential, VERIFY returns
the native `LlmCredentialMissing` error (`0x0066`).

### 34. EXTRACTOR_LIST_REQ (0x124)

```rust
struct ExtractorListRequest {
    limit: u32,                              // 1..=EXTRACTOR_LIST_MAX_LIMIT (1000)
    cursor: Vec<u8>,                         // empty, or the UTF-8 qname of the last extractor the page before visited
    act_as: Option<ActAs>,
}
```

Read-only introspection of the extractors the effective space resolves: its namespace's and the system namespace's, in qualified-name order, a space's own declaration shadowing its namespace's. A page reads at most `EXTRACTOR_LIST_MAX_SCAN` (4096) index entries.

### 36. ADMIN_LIST_PENDING_CONTRADICTIONS_REQ (0x178)

```rust
struct AdminListPendingContradictionsRequest {
    limit: u32,
}
```

The one implemented member of the typed-graph admin range. Lists contradiction audit rows the substrate detected but did not auto-resolve.

## Response Frames

### 37. ENCODE_RESP (0xA0)

```rust
struct EncodeResponse {
    memory_id: MemoryId,                     // the new memory's id (or the existing one, on dedup)
    was_deduplicated: bool,
    salience: f32,                           // the router-assigned salience
    auto_edges_added: u32,
    lsn: u64,                                // WAL LSN; `0` is the "no LSN" sentinel (see below)
    space_id: SpaceId,                       // 16 bytes; echoes the effective space
    session_id: SessionId,                   // echoes the request's session_id
    kind: MemoryKind,                        // the router-assigned kind
    ingested_at: u64,                        // Brain acceptance time in Unix nanoseconds
    edges_out_count: u32,                    // outgoing edges that actually landed
    embedding_model_fp: [u8; 16],
    pending_stages: Vec<StageKind>,          // background stages this write queued
    has_active_schema: bool,
    trace: Option<EncodeTrace>,              // populated only when the request set wait: Derived
}
```

Fields:

- `memory_id` — always returned, even on dedup (returns the existing one's id).
- `ingested_at` — the accepted memory's recorded ingestion stamp. A content dedup hit returns the existing memory's stamp. Source `created_at` can appear on a stage record when the response carries a trace.
- `was_deduplicated` — true when the write collapsed onto an existing row instead of creating one. Dedup is on by default; `allow_duplicates` opts out.
- `salience` — the salience the write router assigned. The client supplies no hint, so this is the only place the value appears.
- `kind` — the kind the write router assigned.
- `auto_edges_added` — count of edges derived during encode. Doesn't include explicit edges written with `LINK`.
- `space_id` — the space the row was attributed to, echoed so the client can verify routing (particularly under `act_as`).
- `edges_out_count` — outgoing edges that actually landed. Edges whose targets are missing are dropped silently, so this counts the survivors.
- `embedding_model_fp` — the embedding-model fingerprint stamped on the row. Identifies the vector space of the stored embedding.
- `pending_stages` — the background stages this write queued. A fresh memory always lists `embedding`: its vector is written after the ack, and meaning reads and similarity edges see it once that stage completes. This list is empty when the write triggered no background work.
- `processing_lag` — the space's memories still queued for embedding and extraction when the write was acknowledged (uint64). Lag is not an error; see [Flow control by processing lag](../05_operations/02_write_pipeline.md#3b-flow-control-by-processing-lag). The SUBSCRIBE lifecycle journal reports progress by `write_lsn`, `member` and `attempt`.
- `has_active_schema` — whether a user schema is declared for the scope the write landed in: the caller's own space when that space declares a document, otherwise its tenant namespace. This is what separates two structurally identical "0 statements, 0 relations" outcomes: *no schema declares matching predicates* (a deployment-configuration story the client can report up front) from *a schema is declared and the extractor found no matching sentence* (a per-memory content story). `true` is the positive claim — a vocabulary is declared and this write is extracted against it. A deployment that declared nothing reports `false`, as does one whose declarations the engine could not read; the reserved `brain` namespace declares built-ins rather than a user schema and reports `false`.
- `trace` — the full synchronous write-analysis trace, populated only when the request set `wait: Derived`, and omitted from the wire map otherwise so the default path pays nothing. The SUBSCRIBE lifecycle journal reports durable progress separately.
- `lsn` — the WAL log-sequence-number at which ENCODE committed. Match it to the journal's `write_lsn` to follow the write, or use it as a SPACE_STATUS watermark. Zero marks a response with no fresh WAL position, such as a fingerprint dedup hit or its idempotency replay.

#### 37.1 `EncodeTrace`

```rust
struct EncodeTrace {
    stages: Vec<EncodeTraceStage>,
    artifacts: EncodeTraceArtifacts,
    total_latency_us: u64,
}

struct EncodeTraceStage {
    name: String,                            // "embed", "wal", "auto_edge", "temporal_edge", "extractor", "hype", ...
    status: EncodeTraceStageStatus,
    latency_us: u64,
    detail: String,
    artifact: Option<EncodeStageArtifact>,
}

enum EncodeTraceStageStatus {
    Ok = 0,
    Skipped = 1,
    Failed = 2,
    Timeout = 3,                             // the stage outran the shard's trace drain window
}

struct EncodeStageArtifact {
    vector: Vec<f32>,
    record: Option<EncodeStageRecord>,
    keyword_fields: Vec<EncodeStageKeywordField>,
    graph: Option<EncodeStageGraph>,
    receipt: Option<DerivationReceiptView>,
}

struct EncodeStageRecord {
    memory_id: MemoryId,
    kind: u8,
    salience: f32,
    ingested_at: u64,
    created_at: Option<CreatedAt>,
    vector_dim: u32,
    text_len: u32,
    lsn: u64,
}

struct EncodeStageKeywordField { field: String, terms: Vec<String> }

struct EncodeStageGraph {
    nodes: Vec<EncodeGraphNode>,             // { id, name, kind, type_qname }
    edges: Vec<EncodeGraphEdge>,             // { source, target, predicate, kind, confidence, event_at_unix_nanos, polarity?, modality? }
}

struct EncodeTraceArtifacts {
    entities: Vec<EncodeTraceEntity>,        // { id, name, type_qname }
    statements: Vec<EncodeTraceStatement>,   // { id, subject_name, predicate, object_name, confidence, event_at_unix_nanos }
    relations: Vec<EncodeTraceRelation>,     // { source_name, predicate, target_name, polarity, modality }
    indexes: Vec<EncodeTraceIndex>,          // { name, status } — e.g. memory_hnsw, memory_text, statement_text
    dedup: EncodeTraceDedup,                 // { was_deduplicated, matched_memory_id }
}
```

An `EncodeStageRecord` carries the memory's recorded `ingested_at` and
omits `created_at` when source time is absent. An absent stage `record` is
omitted. `MEMORY_INSPECT` uses the same record shape.

`Timeout` is not a failure: it means the stage had not reported by the time the shard's trace drain window closed. The stage keeps running, and its result is visible later through `MEMORY_INSPECT` (§63) or the corresponding completion in the lifecycle journal.

Relation entries in stage artifacts retain `polarity` and `modality`. A
relation edge in a mixed graph array carries both. See
[relation qualification](08_typed_graph_frames.md) for the wire values.

#### 37.2 Derivation receipt view

`ENCODE(wait: Derived)` can include `receipt` on the extraction stage's
artifact. Traced `MEMORY_INSPECT` exposes the stored receipt at
`assertion_inspect.receipt`. The default `ENCODE(wait: Ack)` omits the trace.

`DerivationReceiptView` is a CBOR map with a required `schema_generation_id`
(32-byte byte string) and `detect`, `compose` and `admit` fields. Each stage is
`not_run`, a single-key map `{failed: reason}`, or a single-key map
`{completed: data}`. A completed stage can have empty collections. Detection
can be unavailable while compose and admission complete.

| Stage | Completed fields |
|---|---|
| `detect` | `findings` with per-generation `id` (u32), schema label ordinal `label` (u16), utterance byte `span`, and `score`. |
| `compose` | `used` and `unused` finding IDs, `outcomes` by candidate `ordinal` with a decoded or typed rejected outcome, and `opened`, the referring roles decoded facts kept open. |
| `admit` | `outcomes` by candidate `ordinal` with an admitted scoped assertion ID or typed drop reason, `downgrades` by candidate ordinal, structural `slot` and `filler` ordinal with a typed reason, and `diagnostics` for admission findings. |

When a role or circumstance quote cannot be located, the admission diagnostics
carry `slot_quote_not_found` or `slot_quote_ambiguous` and the original quote
field path. A participant value given without a quote that names nothing
the memory or its source says carries `ungrounded_value` at
`facts[i].roles[j].value`, and the fact omits that filler. A fact another
affirmed fact links to with `corrects` or `instead_of` is the corrected or
replaced value; composed as `positive`, it is kept `negative` with the repair
`replaced_value_denied` at `facts[i].polarity`. A role labelled as an agent of the
utterance (`speaker`, `addressee`, `reader`, `speaker_group`, `narrator`) that also
carries a name or a description keeps its fact; the label decides who the role is and
the repair `agent_designation_ignored` names the ignored field
(`facts[i].roles[j].name` or `facts[i].roles[j].description`). A `speaker_group`
keeps a description the memory text itself spells as what kind of group it is
("our ward" → `ward`) and ignores any other; it is the declared organization, else
the known entity the composer cites as that group, else the speaker's own group with
the members the memory identifies, never the speaker alone: at most
`MAX_GROUP_MEMBERS` members, the speaker included, which is `MAX_PARTICIPANTS` (64), the
most participants one utterance may declare; members past it are not listed. A quoted role may carry
`same_as`, the role label of another filler of its fact whose referent its words are
another name of; the words then name no referent of their own, and admission records
them as a stated spelling of the entity that filler bound, under the single-holder and
review rules of stated spellings. A claim naming no single other role, or quoting no
words, is dropped with the repair `same_as_malformed`, and one whose filler bound no
entity with `same_as_no_entity`, both at `facts[i].roles[j].same_as`; the fact is kept. A
claim whose words are the very words its target filler cites names nothing new and is
dropped with `same_as_malformed`, as is a claim whose words an earlier claim of the
fact names another filler by (a restated claim adds nothing); the claim's words are never
a referent of their own. A
fact two of whose entity-valued roles or circumstances bind one entity from the same cited
words is dropped with the typed reason `self_relation` and stores nothing; two mentions of
one entity cited at different words are kept.
Losing a required filler
refuses the fact with the corresponding compose reason and path. A time quote
that cannot be located gets the same diagnostic at `facts[i].time.quote`; the
fact keeps its time without a citation.

A fact time never refuses its fact. A time that fails validation is stored as
its cited text and span with a null value, precision `unknown` and the model's
anchor explanation, and the admission diagnostics name the cause at the time
field: `time_invalid_edtf` (value is not accepted EDTF), `time_precision_mismatch`
(precision or anchor explanation contradicts the value; the path names
`precision`, `anchor` or `value`), `time_duration_mismatch` (a stated duration
disagrees with the range), `time_actual_after_created_at` (an actual fact dated
after its reference time) and `time_unsplit_range` (a planned range crossing
the reference time). The reference time is the covering said-at, else the
memory's recorded ingestion time (`explanation.reference`).
`time_year_from_reference` records that a yearless date took its year from the
reference time (see [wire format](02_wire_format.md)). `time_recurring_point`
records that a repeating fact's time or value named one calendar day, which was
dropped (the time keeps its rule), and `time_invalid_recurrence` that a proposed
rule was not an RFC 5545 rule, which was dropped (the time keeps its value).


The ENCODE receipt uses maps with `rows` (at most 64), `total` and
`returned` (u32). `returned` equals the array length. Inspect uses the same
stage and row variants with [page maps](#63-memory_inspect_resp-0xa8).
`total` counts the complete collection in both operations. Each candidate has a recorded admission disposition, including
typed drops for compose rejections such as `quote_not_found`,
`quote_ambiguous`, `invalid_schema` and `noun_phrase_decomposition`.
`noun_phrase_decomposition` refuses a fact whose whole quote lies inside one quoted
argument of another fact of the same memory and has no wording outside its own quoted
arguments, so the text gives it no predicate of its own, unless two of its quoted
arguments do not overlap and each contains a span detected in an entity label group
(two distinct named referents); its path is the fact's `quote`. A fact that does join two
named referents is admitted only as their association (see the data model's assertion
`nested` and association rules), never with the relation compose proposed for it.
`unsourced_denial` refuses a fact of a `Consolidated` memory that has negative polarity
when no statement its source memories projected denies any of its values (letters and
digits compared in order, as restatement compares values): a summary that narrates a
change over time never denies the earlier value. Its path is the fact's `polarity`.
A rejected compose outcome
has the shape `{"rejected": {"reason": "quote_not_found", "path": "facts[1].quote", "detail": null}}`.
`detail` records what an `invalid_reference` refusal refused and is null for every
other reason; a decoder refuses an `invalid_reference` without a detail and a detail on
any other reason. A role's designation is canonicalized whenever the input alone
determines it (a missing name or description is supplied from the role's own cited
words; a blank, uncited or redundant field is dropped with the `agent_designation_ignored`
diagnostic), and a role is refused only when it has no cited words to designate its
referent by; a role placement could not place is kept open, never refused (see `opened`
below). A refused referring role has
`{"kind": "role", "relation", "slot", "label", "words", "cause"}`: `relation` is the
fact's predicate base form or null, `slot` the role's structural slot, `label` its
reference label (`speaker`, `addressee`, `reader`, `speaker_group`, `narrator`, `named`,
`pro_form`, `described`), `words` the role's spelled words or null when it spelled none,
and `cause` is `uncited` (the role designates an individual, and neither the name or
description its label requires nor its own words are spelled where they may be cited
from). A refused fact link has
`{"kind": "link", "relation", "cause"}` with `cause` `no_window_fact` (the target names
no fact of the compose window) or `no_prior_fact` (no prior fact the follow-up carried);
its path is the fact's `links`. Words are trimmed, nonblank and at most 255 bytes, cut at
a character boundary; a decoder refuses any other text. Every nullable field of a detail
is present; a decoder refuses a missing one.

`opened` is a row map (`rows` of at most 64, `total`, `returned`) in both ENCODE and
inspect, ordered by `ordinal` then `path`. Each row is a referring role a decoded fact
kept because placement could not place it:
`{"ordinal", "path", "slot", "label", "key", "words", "cause"}`. `ordinal` is the
decoded compose row, `path` the role (`facts[i].roles[j]`), `slot` and `label` as for a
refused role, `key` the kind of words its referent waits under — `name`, `description`,
or null when the role is kept as its words and never becomes an entity — and `words`
the key's words, else the role's own words, or null when it had none. A key always
carries its words; a decoder refuses a key with null `words`. `cause` is one of
`no_agent` (an agent of the utterance the source does not declare), `no_identity`
(nothing identifies the role and it declares no identity), `contradicted` (the declared
identity contradicts the role), `no_referent` (no offered entity, name or description
spelled in the memory, its preceding turns or its source) and `no_members` (a plural
referent with an unknown member or none). Ops log "the standby generator tripped" →
`{"ordinal": 0, "path": "facts[0].roles[0]", "slot": "subject", "label": "described",
"key": "description", "words": "standby generator", "cause": "no_identity"}`.
The fact index and any array indexes are zero-based within the compose
response. Paths use schema field names, including forms such as
`facts[1].roles[0].quote` and `facts[3].quote`. The receipt ordinal identifies
the candidate across compose windows.

Admission diagnostic rows include `ordinal`, `kind` and `path`. Stringified
field repairs and normalized quotes carry their field path. A field repaired
more than once contributes one row per repair within the receipt limits.
Owner diagnostics with no compose field carry a null path.

### 38. ENCODE_VECTOR_DIRECT_RESP (0xAA)

Uses the `ENCODE_RESP` shape, with the recorded `ingested_at`. The direct-vector response omits `trace`.

### 39. RECALL_RESP (0xA1)

A successful RECALL returns one frame with EOS and `is_final = true`.

```rust
struct RecallResponseFrame {
    shape: AnswerShapeWire,
    shape_disposition: ShapeDispositionWire,
    empty_reason: Option<EmptyReasonWire>,
    emptied_by_state: Option<ClaimStateWire>,
    cell: Option<ResolvedCell>,
    claims: Vec<ClaimView>,
    claims_next_cursor: Vec<u8>,
    evidence_complete: bool,
    relevance: RecallRelevanceWire,
    memories: Vec<MemoryResult>,
    sets: Vec<SetView>,                      // omitted when empty
    paths: Vec<PathView>,                    // omitted when empty
    is_final: bool,
    cumulative_count: u32,
    estimated_remaining: Option<u32>,
    trace: Option<RecallTrace>,
    event_result: Option<EventResultWire>,
    checked_answer: Option<CheckedAnswerWire>,
    settled_through_lsn: u64,
    accepted_write_lsn: u64,
    degraded: Option<RecallDegradedWire>,
}

struct ResolvedCell { subject: [u8; 16], predicate: String } // subject is a CBOR byte string

struct ClaimView {
    statement_id: [u8; 16],                 // CBOR byte string
    object_label: String,
    object_entity_id: Option<[u8; 16]>,     // CBOR byte string or null
    state: ClaimStateWire,
    polarity: Polarity,                     // "positive" | "negative"
    tier: u8,
    confidence: f32,
    valid_from_unix_nanos: u64,
    valid_to_unix_nanos: u64,
    evidence: Vec<MemoryId>,
}
```

| Field | Wire values and meaning |
|---|---|
| `shape` | Singular=0 (one current claim in force), Set=1 (current claims, paged), Contested=2 (all contesting claims), Scalar=3 (over the filter set), Empty=4 (an empty cell resolution), Passages=5 (ranked memories). |
| `shape_disposition` | NotDeclared=0, Honoured=1, Displaced=2. |
| `empty_reason` | Present for Empty. NoCell=0, NoCurrentClaim=1, NotInForce=2. |
| `emptied_by_state` | Present for NoCurrentClaim. Claim states are Current=0, Superseded=1, Contested=2, Stale=3, Unsupported=4, Retracted=5, Voided=6, Unspecified=255. A contested cell resolves as Contested. |
| `cell` | The resolved subject and predicate, omitted when no cell was declared. |
| `claims` | One row for Singular, one page for Set, all contesting claims for Contested, and an empty array for other shapes. A denied claim (`polarity` `negative`) records a value its subject does not hold: it stays current on record but is never a member of Singular, Set or Contested, and a cell holding only denials resolves Empty. |
| `claims_next_cursor` | Keyset cursor for Set, encoded as an array of unsigned bytes. Empty on the last page or when there is no next page. |
| `evidence_complete` | True exactly when the required read finished, the checked answer was not stopped, and no gap names missing evidence. The required read (the read an answer requirement needs) has no field of its own. A stopped checked answer is visible in `checked_answer` as Incomplete with SourceUnavailable or PageBudget. A gap is a cited memory missing from `memories` (for Passages any dropped candidate; Scalar and Empty have none) or a set in `sets` that is not whole — listed short of the members and occurrences it counts, or holding a member whose identity is not yet known; a traced recall lists each in `trace.resolution.gaps`, and a gap always makes it false. An event query frame is complete exactly when `event_result` is a complete page or a count with no more witnesses. A gap in evidence leaves the answer shape intact. |
| `relevance` | Unjudged=0, Matched=1, NoMatch=2. Whether a Passages answer found anything that answers the cue, judged per memory against the space's own statistics (§13.01 "Relevance: no match"). NoMatch returns no memories. Every other shape is Unjudged. |
| `premise` | Omitted when the recall did not judge it. Whether a Passages answer's evidence holds the cue's premise: `state` Supported=1, Contradicted=2, NoEvidence=3, Contested=4, Unknown=5; `asked` the entities the cue names; `found` the holders holding the support (Supported), the other subjects whose claim excludes the named one (Contradicted `other_subject`), the entities both affirmed and denied (Contested), or the other subjects holding the asked fact (Unknown `other_holder`). `contradiction` (present exactly when Contradicted): OtherSubject=1, another subject holds the asked thing under a relation the schema declares to hold for one subject per object (a relation type of cardinality one-to-one or one-to-many); Value=2, a named subject's single-valued property holds another value; Denied=3, the named subjects' own claims deny the premise in more memories than affirm it. The absence of the named subject's claims never contradicts a premise. `unknown` (present exactly when Unknown): Unresolved=1, ExtractionPending=2, ExtractionFailed=3, ReadFault=4, OtherHolder=5 (no named subject holds a matching fact and other subjects do, under no relation that excludes the named one; `claims` then lists their claims). Only an actual fact bears on a premise: an intent, an arrangement, a duty or a permission neither supports nor denies it, so a premise held only as an intent is NoEvidence. Contested: the answering memories hold actual facts affirming and denying the premise on one element that nothing orders in time (no later `valid_from` ends the other); every memory holding one carries the hit flag `CONTESTED`. |
| `sets` | Omitted when empty. What each holder the cue binds has under the spans the cue binds, read past the hit limit; see `SetView` below. Every member and occurrence the read found is listed while the frame fits one payload beside the response envelope; what does not fit is counted in `total` and `occurrence_total` and marked by `truncation`. |
| `paths` | Omitted when empty. Complete and partial discovery paths, or one complete checked path. A checked path carries its typed terminal answer and one delivered source memory per edge. Its score is zero, and it carries no discovery walk trace. A checked path is omitted as a whole if any edge or source is unavailable or the response cannot fit it. |
| `checked_answer` | The independent typed proof disposition of an opt-in checked relationship read, carried only on the final non-event frame. The outer passage shape and any auxiliary discovery evidence remain available. |
| `trace` | Omitted unless requested. |
| `settled_through_lsn` | The space's settled watermark when the read started: every write at or below it finished processing (meaning, links, facts) and is visible to this read, or ended in a terminal failure that SPACE_STATUS reports. A memory found by text can be newer. |
| `accepted_write_lsn` | The space's newest accepted write when the read started. |
| `degraded` | Omitted when the recall ran whole. One value per frame; when several apply, the one that lost the most information is sent, in the order SemanticUnavailable > SemanticPartial > SlotsPartial > SemanticApproximate > GraphWalk. SemanticUnavailable=0: the cue has no eligible cached query vector, so the answer uses local term, entity and structured matches without the semantic lane. GraphWalk=1: the graph walk of a chain of relations stopped at the deadline before its last relation; the frame's paths include partial ones marked `deadline`. SemanticPartial=2: the semantic lane stopped at the end of its share of the deadline after scoring part of the space, so a memory it did not reach can be missing; every returned memory's rank and score are exact. An index probe that also stopped at its share reports SemanticPartial. SemanticApproximate=3: the semantic lane's candidates came from the space's approximate index, so a memory the index did not offer can be missing; every returned memory was re-read and re-scored exactly. SlotsPartial=4: binding the cue's subject slots against the space's inventory stopped at its share of the deadline or its work allowance before every slot was bound, so a memory reached only through an unbound slot can be missing; every returned memory's rank and score are exact. RECALL never refuses a semantic read because the space is large; a large space is answered, possibly with SemanticPartial or SemanticApproximate. |

When omitted, `shape` decodes as Passages, `shape_disposition` as
NotDeclared, `claims` and `claims_next_cursor` as empty arrays, and
`evidence_complete` as false, `relevance` as Unjudged and `sets` as an empty array. The `estimated_remaining` value may be null.
For Passages, `memories` are the answer. For claim shapes they carry the
answer's evidence.

```rust
struct MemoryResult {
    speaker: Option<String>,                 // null when absent
    memory_id: MemoryId,
    text: String,                            // empty unless include_text = true
    claims: Vec<HitClaim>,                   // at most 6
    matched_question: Option<MatchedQuestion>,
    exchange: Vec<ExchangeMember>,
    similarity_score: f32,                   // raw cosine similarity
    confidence: f32,                         // how strongly it answers the cue, in [0, 1]; 0.5 is the decision point, 0.0 when unjudged
    salience_now: f32,                       // current salience
    kind: MemoryKind,
    space_id: SpaceId,
    session_id: SessionId,
    session_ordinal: Option<u64>,
    lifecycle: MemoryLifecycleWire,
    counts: Known<MemoryRowCounts>,
    pipeline: MemoryPipelineWire,
    ingested_at: u64,                        // Brain acceptance time in Unix nanoseconds
    edges: Option<Vec<EdgeView>>,            // None unless include_edges = true
    contributing_retrievers: Vec<RetrieverName>,  // which lanes surfaced this item
    fused_score: f32,                        // the post-fusion score it was ranked on
    rerank_score: Option<f32>,               // None when rerank is disabled
    salience_initial: f32,
    lsn: u64,
    flags: u32,                              // ACTIVE 0x1, HARD_FORGOTTEN 0x2, PINNED 0x4 stored; STALE 0x8, CONTESTED 0x10 decided per recall
    consolidated_at_unix_nanos: Option<u64>,
    created_at: Option<CreatedAt>,
    promoted_assertion: Option<PromotedAssertionView>,
    edges_out_count: u32,
    edges_in_count: u32,
    graph: Option<GraphEnrichment>,          // typed-graph enrichment; exact-space RECALL leaves it None (include_graph controls memory-edge expansion)
}

struct HitClaim {
    holder: Option<EntityRef>,               // the entity the claim is about or that holds the value; null when unresolved
    subject_text: String,                    // the subject as the citing memory spells it
    relation: ClaimRelation,                 // { label: String, class: RelationClass }
    value: ClaimValue,
    polarity: Polarity,                      // "positive" | "negative"
    modality: Modality,                      // "actual" | "intended" | "possible" | ...
    kind: ClaimKind,                         // "event" | "state"
    event_at_unix_nanos: Option<u64>,        // absolute event time or CBOR null
    currency: ClaimCurrency,                 // "current" | "ended" | "superseded" | "contested"
    sources: ClaimSources,
}

struct EntityRef {
    id: [u8; 16],                            // CBOR byte string
    name: Option<String>,                    // canonical name; null when unnamed
    kind: Option<String>,                    // open coarse kind: "person", "place", "thing", or a user label
}

enum RelationClass {                         // "holding" | {"property": "one" | "many"} | "sense" | "declared"
    Holding,
    Property(PropertyCardinality),
    Sense,
    Declared,
}

enum ClaimValue {                            // a single-key map naming the variant
    Entity { entity: EntityRef, classes: Vec<String> },             // classes: at most 2
    Literal { text: String },
    Quantity { value: String, high: Option<String>, unit: Option<String> }, // exact decimal; a range when `high` is set
    Time { stated: String },                 // ISO 8601 / EDTF stated time
}

struct ClaimSources {
    count: u32,                              // memories citing the claim
    first: Vec<ClaimSource>,                 // exactly min(count, 3)
}

struct ClaimSource { memory_id: MemoryId, session_ordinal: Option<u64> }

struct SetView {
    holder: EntityRef,
    spans: Vec<SetSpan>,                     // every span the cue bound for the holder, in cue order
    members: Vec<SetMember>,                 // members of every span not relaxed
    total: u32,                              // members found; equals members.len() unless truncated
    truncation: Option<SetTruncation>,       // "budget" (total exact) | "deadline" (total a lower bound); null when complete
}

struct SetSpan {
    readings: Vec<SetReading>,               // the ways the span's words bound; a member satisfies any one
    relaxed: bool,                           // omitted after completed counts found no member under stronger conjunctions
    occurrences: Option<SetOccurrences>,     // the holder's occurrences under the span; omitted for holdings and facts
}

struct SetOccurrences {
    occurrences: u32,                        // distinct occurrences, each counted once however often told
    open_ended: u32,                         // repeating happenings told under the span: the count is open-ended when any
    possibly_restated: u32,                  // occurrences only their telling keeps apart from an earlier one
}

struct SetReading {
    label: String,
    kind: SetReadingKind,                    // "relation" | "relation_of" | "class" | "holds"
}

struct SetMember {
    claim: HitClaim,
    role: MemberRole,                        // "object": the holder has it; "subject": it holds the holder
    occurrences: Vec<SetOccurrence>,         // earliest first
    occurrence_total: u32,                   // occurrences the reader may see; at least occurrences.len()
    evidence: MemberEvidence,                // { hit: { rank } } | { quote: { memory_id, text } }
}

struct SetOccurrence {
    memory_id: MemoryId,
    session_ordinal: Option<u64>,
    at_unix_nanos: Option<u64>,              // the claim's event time, else when the memory happened (created_at, zone-less read as UTC), else null
}

struct ExchangeMember {
    memory_id: MemoryId,
    text: String,
    created_at: Option<CreatedAt>,
    promoted_assertion: Option<PromotedAssertionView>,
    ingested_at: u64,
    speaker: Option<String>,
    matched: bool,
}

struct EdgeView { target: MemoryId, kind: EdgeKind, weight: f32 }

struct GraphEnrichment {
    entities: Vec<EnrichedEntity>,           // { id, name, type_qname }
    statements: Vec<EnrichedStatement>,      // { id, subject_name, predicate, object_label, object_entity_id, confidence, polarity, event_at_unix_nanos }
    relations: Vec<EnrichedRelation>,        // { from_name, predicate, to_name, polarity, modality }
}
```

Every hit carries `claims` after `attachments` (or `text` when it has none)
in the encoded map. The array is empty when there is no claim evidence. Each
claim names its holder, relation, value, polarity, modality, kind, currency
and the memories that cite it. The exact-space path projects at most four
distinct claims per memory and can return fewer when its text allowance runs
out.

Every list in `claims` is capped, and a decoder refuses a frame that exceeds
a cap: 6 claims per hit, 3 listed sources per claim, 2 classes per entity
value and 160 bytes per quote. `sets` carries no count cap: the frame payload
bounds it, and a server lists sets, members and occurrences in order while
the frame fits. A
`ClaimSources` whose `first` is not exactly `min(count, 3)` long, a `SetView`
whose `total` is below its member count (or differs from it when
`truncation` is null), a `SetMember` whose `occurrence_total` is below its
listed occurrences, and a member quote citing a memory none of its listed
occurrences is, are refused. A member's `evidence` is `hit` when a page hit
is a memory telling it, else a quote of its first listed occurrence.

Discovery keeps the most constrained conjunction with an admitted member.
The minimum evidence for publishing an optional set is applied after those
constraints are selected. An incomplete count cannot justify relaxing a span.

`matched_question` follows `claims` in the encoded map. Its value
is CBOR null or a map with `ordinal` (uint32), `source` (`hyde` or `turn`),
`text` and `answer_range` (a map with `start` and `end`, uint32 byte offsets
into the memory text, half-open). Traced hits carry the same value. See
[post-ranking question selection](../05_operations/03_read_pipeline.md#matched-question).

`exchange` is required and follows `matched_question`.
Its one to three members appear in session apply order. Exactly one has
`matched: true` and the same memory ID as the hit. An absent speaker is CBOR
null. Total nested text is capped at 2,048 UTF-8 bytes per hit.

Each memory and exchange member carries its own `ingested_at` and omits
[`created_at`](#11-source-context) if the source supplied none. A hit
promoted by an assertion and its matched exchange member carry the same
assertion ID and time metadata. Each may have a different visible text
prefix. Ordinary hits and contextual neighbors omit `promoted_assertion`.
Traced and ordinary responses use the same result fields.

An occurrence match supplies the promotion when present. Otherwise a fitted
statement backed by a verified assertion event posting can supply the
promotion for the hit and its matched exchange member. All verified times
among the fitted statements must agree in bounds, precision, and approximation.

`PromotedAssertionView` is `{assertion_id, time}`. Its scoped identifier
selects the exact assertion from the memory's derivation generation
([identifier encoding](02_wire_format.md#114-source-context-and-assertion-values)).
`time` is null when the promoting assertion has no projected time. A
populated time is `{start, end, precision, approximate, span, anchor, text?}`.
`start` and `end` are `{known: time_point}`, `{uncertain: time_point}`,
`open`, `unknown` or `unresolved`. Known intervals use a common basis and
are half-open. `span` and `anchor` are nullable. An anchor has `target`,
`relation` and `offset` as on the full assertion time, with `offset` null
in this projection. `text` is the exact cited UTF-8 slice and is omitted
if the full slice is outside the visible text, including when
`include_text = false`. Use traced inspect for the assertion's complete
time and zone.

Results never carry raw vectors: there is no `include_vectors` flag, no `vector_offset` / `vector_dim`, and no raw section on a `RECALL_RESP` frame.

For an explicit event query, `event_result` carries the answer on the sole
`RECALL_RESP` frame with EOS and `is_final = true`. `memories`, `claims` and
`claims_next_cursor` are empty, `cell` is absent, and `cumulative_count` is
zero. `shape` and `shape_disposition` carry their default metadata values.
The event result supplies its own shape, count and continuation.
Passage and declared-cell responses omit `event_result`.

`event_result` is a CBOR map tagged by snake_case `status`.

| `status` | Fields and meaning |
|---|---|
| `complete_page` | `values` contains an ordered page of distinct values. Optional `next_cursor` appears only after the server establishes another distinct value in the pinned view. An empty complete page has `values: []` and omits the cursor. |
| `complete_count` | `total` is the exact `u64` distinct count after the scan completes. `witnesses` contains up to eight deterministic source citations sampled from the first eight witnessed distinct keys, with duplicate citations collapsed. `more_witnesses` is true when additional distinct values have witnesses. A complete zero has `total: 0`, `witnesses: []` and `more_witnesses: false`. Use `list` to enumerate the values with evidence. |
| `incomplete` | `reason` is `work_budget_exhausted`, `deadline_exceeded` or `page_budget_exhausted`. The result carries only the tag and reason. This outcome applies when admitted execution cannot establish the complete count or a coherent page. |

Each `values` entry contains `value` and one to eight `witnesses`. The
`value` map has a `kind` tag of `event_id` (`event_id`), `entity` (`entity_id`)
or `scalar` (`value`, a typed `StatementValueWire`). Event and entity IDs are
16-byte CBOR byte strings. A witness contains `memory_id` as the packed `u128`
memory ID and `span: {start, end}` as checked `u32` UTF-8 byte offsets.
Intersection reserves a witness for each operand before filling the sample,
with shared citations represented once. Counts have no continuation for any
outcome. `evidence_complete` is true on a complete page, follows the inverse
of `more_witnesses` on a complete count, and is false on `incomplete`.

##### Checked answer

`checked_answer` is a CBOR map tagged by snake_case `status` and omitted on
ordinary passage, addressed-cell and explicit event responses.

| `status` | Additional fields and meaning |
|---|---|
| `value` | `row` contains the checked value or existence result. |
| `list` | `rows` contains one to ten distinct checked values, with citing sources per value. An exhausted empty list is represented by `absent`. |
| `count` | `count` is the exhaustive distinct `u64` count and `sources` carries its citing memory IDs. A complete empty population has count zero. |
| `absent` | The admitted proof establishes scoped absence under the checked interpretation. |
| `ambiguous` | The interpretation or checked value is ambiguous. |
| `incomplete` | `reason` explains why binding, execution or proof delivery could not complete. |

Each row contains `value` and `sources`. A value map is tagged by `kind` and
contains its payload under `value`: `claim` holds a `ClaimValueWire`,
`boolean` holds a boolean, and `statement` holds a `StatementObjectWire`.
Source IDs use the full packed `u128` memory ID. Across the projection a
complete answer cites up to ten distinct sources, each present in
`memories`. If a required source cannot be delivered, the checked field is
`incomplete`. Size and evidence limits cannot turn an incomplete population
into a smaller complete list, a count or an absence.

The incomplete reasons are `unbound`, `binding_budget`, `unavailable`,
`deadline`, `row_budget`, `work_budget`, `frontier_budget`, `page_budget`,
`source_unavailable`, `unsupported_projection`, `premise_unproven`, and
`execution`. In particular, `page_budget` identifies delivery limits
independently of the planner's ability to establish the projection.

#### 39.1 `RecallTrace`

Diagnostics sample up to 64 analyzed terms (256 UTF-8 bytes each), scorers,
promoted IDs per scorer, score records and graph peer IDs. Each promotion
group names its evidence family and scorer as `family:scorer`. Evidence
families are `claim`, `question`, and `relationship`. The subject scorer
is reported as `claim:subject` when it promotes claim evidence. Seed IDs follow the
pre-graph fused order and contain at most three entries. Score samples follow
the post-graph fused order before weighting. The weighted score is null when
weighting skipped or dropped a candidate. Diversity changes zero-based ranks
without changing scores. Candidates absent from that stage have null ranks.
Graph truncations count each seed walk that leaves unread entries and each
graph-only candidate excluded by the fusion ceiling, independently of sampling.

Returned on the final frame when the request set `trace = true`. It is the read-side counterpart to `ENCODE(wait: derived)`'s `EncodeTrace`, and reports the data the read pipeline already computes internally rather than re-running anything.

```rust
struct RecallTrace {
    occurrence: RecallTraceOccurrence,
    retrievers: Vec<RecallTraceRetriever>,
    space_reads: Vec<RecallTraceSpaceRead>,
    filter_chain: RecallTraceFilterChain,
    rerank: Option<RecallTraceRerank>,
    total_latency_ms: f64,
    plan_micros: Option<u64>,                // omitted when absent; statistics, admission and lowering, before any lane ran
    plan_stats_micros: Option<u64>,          // omitted when absent; the part of plan_micros spent reading the space's statistics
    bind_micros: Option<u64>,                // omitted when absent; the bind stage, the first execution stage: binding the cue's subject slots against the inventory; not part of plan_micros
    fusion: Option<RecallTraceFusion>,
    assembly: RecallTraceAssembly,
    resolution: RecallTraceResolution,
    embed: RecallTraceEmbed,
    diagnostics: RecallTraceDiagnostics,
}

struct RecallTraceOccurrence {
    seeds: u64,                              // seed records read
    admissions: u64,                         // reached memories no lane found, admitted below every lane candidate
    reached: u64,                            // distinct memories the walk and the hop reached; the graph lane's candidate_count
    visited: u64,                            // includes rejected entries
    cap: Option<String>,                     // record_seeds | peers | visited | candidates | hydration | deadline
    hop: RecallTraceHop,
}

struct RecallTraceHop {
    reads: u64,                              // index reads spent, at most 63
    hubs_skipped: u64,                       // bridges more than 8 memories mention
    steps_rejected_by_witness: u64,          // targets whose text witnesses no consistent spelling
    paths: Vec<RecallTraceHopPath>,          // one per reached memory, strongest path_score first
}

struct RecallTraceHopPath {
    seed: MemoryId,
    r1: Option<[u8; 16]>,                    // seed statement binding the entity; absent = mention
    entity: [u8; 16],                        // the bridge entity
    r2: Option<[u8; 16]>,                    // target statement binding the entity; absent = mention or witnessed spelling
    target: MemoryId,
    path_score: f64,                         // seed fused score x cue similarity to the target's evidence
    depth: u8,                               // always 2
    admitted: bool,                          // false when a lane had already found the target
}

struct RecallTraceDiagnostics {
    lexical_terms: Vec<String>,
    scorer_promotions: Vec<RecallTraceScorerPromotion>,
    scores: Vec<RecallTraceScore>,
    graph_seed_ids: Vec<MemoryId>,
    graph_peer_ids: Vec<MemoryId>,
    graph_truncations: u64,
    multihop: Option<MultihopRecallTrace>,
    relevance: Option<RecallTraceRelevance>, // passage recalls only
}
struct RecallTraceRelevance {
    verdict: RecallRelevanceWire,
    memory_scale: Option<RecallTraceCosineScale>,   // question to its own memory / to other memories
    question_scale: Option<RecallTraceCosineScale>, // two questions of one memory / of different memories or a question and its memory's contrast questions
    statement_scale: Option<RecallTraceCosineScale>, // a question to its own memory's statements / to other memories' statements, or a memory's contrast question to its statements
    hits: Vec<RecallTraceHitEvidence>,              // every judged candidate, also when NoMatch returned none
}
struct RecallTraceCosineScale { answering: u32, other: u32, floor: Option<f32> } // floor: least cosine that clears
struct RecallTraceHitEvidence {
    memory_id: MemoryId,
    cosine: Option<f32>, memory: Option<f32>,                   // cue-to-memory cosine and its confidence
    question_cosine: Option<f32>, question: Option<f32>,        // cue-to-closest-question cosine and its confidence
    statement_cosine: Option<f32>, statement: Option<f32>,      // cue-to-closest-statement cosine and its confidence
    terms: Option<f32>,                                         // share of the cue's term weight held
    structured: bool,
    confidence: f32,
}
struct RecallTraceScorerPromotion {
    scorer: String,
    memory_ids: Vec<MemoryId>,
}
struct RecallTraceScore {
    memory_id: MemoryId,
    before_weight: f64,
    after_weight: Option<f64>,
    rank_before_diversity: Option<u32>,
    rank_after_diversity: Option<u32>,
}

struct RecallTraceRetriever {
    name: RetrieverNameWire,
    lane: RecallTraceLane,                   // snake_case; tells apart the statement lanes, `hype` for answered questions
    status: RecallTraceRetrieverStatus,      // Success | Skipped | Timeout | Failure
    status_detail: String,                   // why it was skipped or how it failed
    latency_ms: f64,
    candidate_count: u32,
    candidates: Vec<RecallTraceCandidate>,   // { item_id, kind, text, score }; at most 64 per lane, text cut to 256 bytes
}

struct RecallTraceSpaceRead {
    space: [u8; 16],
    tip: Option<RecallTraceSpaceTip>,
    coverage: RecallTraceCoverage,
    strategy: RecallTraceReadStrategy,
    frames_opened: Option<u64>,
    rows_visited: Option<u64>,               // rows an exact scan visited, or candidates an index probe re-read
    rows_scored: Option<u64>,                // rows whose vector was scored
    rows_dropped_dead: Option<u64>,
    hits: u64,
    latency_micros: u64,
    planned: Option<RecallTraceVectorPlan>,  // the access path planned before the read ran; null when not planned from the space's statistics
}
struct RecallTraceSpaceTip { frames: u64, rows: u64 }
struct RecallTraceVectorPlan {
    path: RecallTraceVectorPath,
    regime: RecallTraceVectorRegime,         // Unfiltered=0, ScanFiltered=1, OverMatches=2, MatchAware=3, Deepened=4
    ef: Option<u32>,                         // probe beam; Ann only
    rows: Option<u64>,                       // committed rows the plan counted: the counted matches for OverMatches and MatchAware, else the space's rows; a transaction's pending writes are scored beside them, not counted
    estimate_micros: Option<u64>,            // whole exact scan (Exact, ExactBounded) or one probe with its re-scores (Ann); null while unmeasured
    share_micros: Option<u64>,               // the part of the remaining time the read may spend; null when it runs to the request deadline
    index_wanted: bool,                      // the plan asked for the space's approximate index to be built
}

struct RecallTraceAssembly {
    graph_only: Vec<MemoryId>,
    statement_sourced: Vec<RecallTraceStatementSource>,
    projector_dropped: Vec<RecallTraceProjectorDrop>,
    order_into_resolution: Vec<MemoryId>,
}
struct RecallTraceStatementSource {
    memory_id: MemoryId,
    statement_id: [u8; 16],                 // CBOR byte string
    fused_rank: u32,                        // zero-based statement position inherited by the memory
    fused_score: f32,
}
struct RecallTraceProjectorDrop { item: RecallTraceDroppedId, cause: RecallTraceProjectorDropCause }
struct RecallTraceDroppedId { kind: RankedItemKindWire, id: u128 }
struct RecallTraceResolution { outcome: RecallTraceResolutionOutcome, gaps: Vec<RecallTraceGap> }
struct RecallTraceGap { item: RecallTraceDroppedId, reason: Option<RecallTraceDropReason> }

struct RecallTraceEmbed {
    cue_latency_ms: f64,
    query_latency_ms: f64,
    query_reused_cue: bool,
    query_hedge_fired: bool,
    query_hedge_won: bool,
    semantic_unavailable: bool,
}

struct RecallTraceFilterChain {
    before: u32, after_salience: u32,
    after_type: u32, after_temporal: u32, after_confidence: u32,
    after_tombstone: u32, after_supersession: u32, after_as_of: u32,
    after_summary: u32, after_limit: u32,
    dropped_by_salience: Vec<RecallTraceDroppedId>,
    dropped_by_type: Vec<MemoryId>,
    dropped_by_temporal: Vec<MemoryId>,
    dropped_by_confidence: Vec<MemoryId>,
    dropped_by_tombstone: Vec<MemoryId>,
    dropped_by_supersession: Vec<RecallTraceDroppedId>,
    dropped_by_as_of: Vec<RecallTraceDroppedId>,
    dropped_by_summary: Vec<RecallTraceDroppedId>,
    dropped_by_limit: Vec<RecallTraceDroppedId>,
}

struct RecallTraceFusion { items: Vec<RecallTraceFusionItem> }  // { memory_id, rrf_score, lane_scores }
struct RecallTraceRerank { applied: bool, candidates: u32, latency_ms: f64, before_order: Vec<MemoryId>, after_order: Vec<MemoryId> }
```

Retriever names are Semantic=0, Lexical=1, Graph=2, Statement=3. The same
enum is used in hit contributions and fusion lane scores. Graph appears only when `include_graph` is set. Candidate kinds and
ranked item kinds are Memory=0, Statement=1, Entity=2, Relation=3. Candidate text is empty for non-memory kinds.

`space_reads` is required and reports semantic read work in first-read order.
On a resident exact-space read, `coverage` is Covered when the semantic lane read everything its path covers and Behind when it stopped at its share; `strategy` is ResidentHnsw for an index probe and Rescore for an exact or exact-bounded scan. A read whose plan came from no space statistics sends `rows_visited` and `planned` as null.
`assembly.statement_sourced` records the statement hit whose fused position the projected memory inherited.
`resolution.gaps` records evidence the caller did not receive; any gap makes the frame's `evidence_complete` false, which can also be false with no gap (see `evidence_complete`). A SetIncomplete gap names a set that is not whole — listed short of the members and occurrences it counts because the read's budget or deadline or the response payload stopped it, or holding a member whose identity is not yet known — and its `item` is the set's holder entity (kind Entity); each such holder appears once.
`embed.query_latency_ms` measures the local query vector cache lookup.
RECALL reports zero `cue_latency_ms` and false `query_reused_cue` and
omits both hedge flags. `semantic_unavailable` is omitted when false and
is set exactly when the frame's `degraded` is SemanticUnavailable.

| Trace enum | Wire values |
|---|---|
| Retriever status | Success=0, Skipped=1, Timeout=2, Failure=3. |
| Space-read coverage | Empty=0, Covered=1, Behind=2, Diverged=3, Unavailable=255 (no resident coverage measurement). |
| Space-read strategy | Rescore=0, CodesThenRescore=1, ResidentHnsw=2, SharedHnsw=3, Mixed=4. |
| Planned vector path | Exact=0 (every row scored exactly), Ann=1 (the approximate index probed, every candidate re-scored exactly), ExactBounded=2 (rows scored exactly until the share ends; the estimate does not fit and no index is ready). |
| Projector drop cause | NotMemoryBacked=0, StatementHasNoEvidenceMemory=1, DuplicateMemory=2, MemoryRowMissing=3, MemoryTombstoned=4, OutOfCallerScope=5. |
| Resolution outcome | NotDeclared=0, Honoured=1, DisplacedContested=2, DisplacedEmptyNoCell=3, DisplacedEmptyNoCurrentClaim=4, DisplacedEmptyNotInForce=5, DisplacedOneCurrentClaim=6, DisplacedMultiValued=7. |
| Evidence gap reason | Filter=0, Exclude=1, Budget=2, Diversity=3, LaneDeclined=4, SetIncomplete=5 (a set the answer lists is not whole; the gap's item is the set's holder entity). |

The filter chain reports both survivor counts **and** the ids dropped at each stage, so "why is this memory not in my results?" is answerable from one response instead of a bisect.

#### 39.2 Bounded diagnostic sections

When traced RECALL produces multihop diagnostics, they appear at
`trace.diagnostics.multihop` on its final frame. The key is omitted when the
projection is absent. `identity` identifies the build, query, effective
namespace and space, generation, records frontier and optional transaction
overlay and frontier of the admitted view. Optional sections are:

| Section | Sampled rows |
|---|---|
| `slots` | Typed subject, relation, answer-type, time and shape resolutions with `unknown`, `ambiguous` or `resolved` status. |
| `clauses` | Typed lane, field, occurrence and query clause kind, with optional normalized labels of at most 256 UTF-8 bytes. An admitted memory-kind filter is reported as `memory_kind`. |
| `lanes` | Admitted work unit, ceiling, consumption and first stop, with statement bucket and read backend when applicable. The optional `lexical_fallback` field gives the typed reason the memory lexical lane used native postings for its full scan. |

Trace lanes, written as snake_case strings in the `lane` field of clause, lane,
disposition and rank rows, are `semantic`, `memory_lexical`,
`statement_lexical`, `statement_vector`, `hype`, `statement_subject`,
`reverse_index`, `typed_graph`, `occurrence_walk`, `coverage` and `hydration`.
`hype` is the answered-question lane: the cue scored against the questions
each memory answers, reported over the `generated_questions` statement bucket.
| `dispositions` | Typed admission or refusal, outcome count and authorized evidence IDs. Scope refusals expose counts only. |
| `ranks` | Available raw, fused and weighted ranks by memory ID. A sampled raw memory lexical rank can identify its scoring backend. |
| `coverage` | The selected window anchor, coverage decision and sampled new evidence IDs. |
| `hydration` | Window outcome, tokens used and sampled citation witnesses. |

The multihop, inspection and extraction receipt projections use named
sections with the following CBOR map shape.

```rust
struct TraceSection<T> {
    observed: u64,
    rows: Vec<T>,
    truncated: bool,
}
```

An omitted section did not run or was unavailable. An executed empty section
has `observed: 0`, `rows: []` and `truncated: false`. The observed counter
includes outcomes beyond the deterministic sample, and `truncated` marks
omitted detail. Each projection has a 64 KiB encoded CBOR allowance across
its sections, up to 64 rows per section and up to eight witnesses per row.
Inspection charges its receipt against the inspection allowance. Counters and
flags use CBOR integers and booleans. Samples contain authorized evidence and
bounded clause labels. Raw prompts and key material are excluded.

### 40. PLAN_RESP (0xA2)

Streaming — one of only two ops with a multi-frame response. Each frame carries one or more plan steps; only the last carries EOS.

```rust
struct PlanResponseFrame {
    steps: Vec<PlanStep>,
    is_final: bool,
    plan_status: Option<PlanStatus>,         // set on final frame
    trace: Option<PlanTrace>,                // set on final frame when the request set trace = true
}

struct PlanStep {
    step_index: u32,
    memory_id: MemoryId,
    text: String,                            // brief description
    transition_kind: TransitionKind,         // how this step relates to the prior
    confidence: f32,
    estimated_distance_to_goal: f32,
}

enum TransitionKind {
    Initial,                                 // start state
    Causal,                                  // followed a CAUSED edge
    Temporal,                                // followed a FOLLOWED_BY or CONTINUED_BY edge
    Similarity,                              // similarity-driven
    Other(String),
}

enum PlanStatus {
    GoalReached,
    BudgetExhausted,
    NoPathFound,
    Cancelled,
}
```

The plan status is set only on the final frame; intermediate frames have `plan_status = None`.

### 41. REASON_RESP (0xA3)

Streaming — the other of the two multi-frame response ops. Each frame carries one inference step; only the last carries EOS.

```rust
struct ReasonResponseFrame {
    inferences: Vec<InferenceStep>,
    is_final: bool,
    reason_status: Option<ReasonStatus>,
    trace: Option<ReasonTrace>,              // set on final frame when the request set trace = true
}

struct InferenceStep {
    step_index: u32,
    claim: String,                           // natural-language description
    supporting_memories: Vec<MemoryId>,
    contradicting_memories: Vec<MemoryId>,
    confidence: f32,
    inference_kind: InferenceKind,
}

enum InferenceKind {
    CausalExplanation,                       // walked CAUSED edges
    EvidenceAccumulation,                    // gathered SUPPORTS/CONTRADICTS
    AnalogicalInference,                     // VSA-based
    Other(String),
}

enum ReasonStatus {
    Complete,
    BudgetExhausted,
    DepthLimitReached,
    Cancelled,
}
```

### 42. FORGET_RESP (0xA4)

```rust
struct ForgetResponse {
    memory_id: MemoryId,
    was_already_forgotten: bool,             // idempotent retry case
    edges_removed: u32,                      // outgoing edges that were cleaned up
    restore_until: Option<u64>,              // Unix nanoseconds, null for hard forget
}
```

### 43. SUBSCRIBE_EVENT (0xB0)

The opening frame of a successful subscription carries only the response
envelope. Subsequent frames carry a push event matching the subscription,
encoded as the body below.

```rust
struct SubscriptionEvent {
    event_type: EventType,
    memory_id: Option<MemoryId>,             // omitted when the event has no known memory
    session_id: SessionId,
    text: String,                            // present for Encoded events
    kind: MemoryKind,
    salience: f32,
    timestamp_unix_nanos: u64,
    lsn: u64,                                // ordinary event WAL position
    graph_payload: Option<GraphEventPayload>, // typed-graph body; None for cognitive events
    edge_payload: Option<EdgeEventPayload>,   // edge-change body; set for EdgeAdded/Removed/Superseded
    journal: Option<SubscriptionJournalEvent>, // present for Lifecycle, Lagged, LiveLagged, Superseded and Restored
}

#[repr(u8)]
enum EventType {
    // Cognitive events.
    Encoded = 0,
    Forgotten = 1,
    Reclaimed = 2,                           // slot reclaimed (rare; only seen with low filter sensitivity)
    KindChanged = 3,

    // Typed-graph events; graph_payload is populated.
    EntityCreated = 16,
    EntityUpdated = 17,
    EntityRenamed = 18,
    EntityMerged = 19,
    EntityUnmerged = 20,
    EntityTombstoned = 21,
    StatementCreated = 22,
    StatementSuperseded = 23,
    StatementTombstoned = 24,
    RelationCreated = 25,
    RelationSuperseded = 26,

    SchemaUpdated = 29,
    RelationTombstoned = 30,                 // appended here to keep prior discriminants stable

    // Unified edge change feed; see §43.3.
    EdgeAdded = 31,
    EdgeRemoved = 32,
    EdgeSuperseded = 33,
    Lifecycle = 34,
    Lagged = 35,
    Superseded = 36,
    Restored = 37,
}
```

Discriminants are explicit and stable. Discriminant `27` is retired and
`28` is unassigned. Clients MUST ignore events with unknown discriminants.

A version-1 subscription starts with a metadata-only `0x00B0` frame with
EOS clear. Each push has EOS clear and carries a bare CBOR event map on
the same stream. For example, a lag signal on stream 7 can resume at
position 19 after missing positions 11 through 18. The key is bound to
space `h'22222222222222222222222222222222'` and the current generation
is `h'11111111111111111111111111111111'`.

```text
C → S  0x0030  stream=7  EOS
       RequestEnvelope {}
       {
         "filter": {
           "session_filter": null, "kinds": null, "similar_to": null,
           "spaces": [h'22222222222222222222222222222222'], "memory_ids": null
         },
         "include_history": false,
         "from_cursor": {"generation": h'11111111111111111111111111111111', "position": 10},
         "max_inflight": 32
       }

S → C  0x00B0  stream=7  EOS clear
       ResponseEnvelope with receipt.op=0x0030 and outcome.kind="ok"

S → C  0x00B0  stream=7  EOS clear
       {
         "event_type": 35, "session_id": 0, "text": "",
         "kind": 0, "salience": 0.0, "timestamp_unix_nanos": 0, "lsn": 0,
         "graph_payload": null, "edge_payload": null,
         "journal": {"type": "lagged", "data": {
           "cursor": {"generation": h'11111111111111111111111111111111', "position": 18},
           "first_missed": 11, "last_missed": 18
         }}
       }
```

A lifecycle event uses the same outer defaults, with `event_type: 34`,
the memory ID at the top level, and this `journal` value for the next retained record.

```text
{"type": "lifecycle", "data": {
  "cursor": {"generation": h'11111111111111111111111111111111', "position": 19},
  "memory_id": 554597137599862185103829565440,
  "write_lsn": 450, "member": 0, "attempt": 0, "state": {"state": "accepted"}
}}
```

For a lifecycle entry with no known memory, omit `memory_id` from both the
outer map and `journal.data`. Both `lagged` and `live_lagged` events omit
`memory_id`.

A superseded notice (`event_type: 36`) and a restored notice (`event_type: 37`)
both repeat the affected memory ID at the top level. Their `journal` values
have the following shape.

```text
{"type": "superseded", "data": {
  "cursor": {"generation": h'11111111111111111111111111111111', "position": 20},
  "memory_id": 554597137599862185103829565440,
  "superseded_by": 554597137599862466578806276096
}}
{"type": "restored", "data": {
  "cursor": {"generation": h'11111111111111111111111111111111', "position": 21},
  "memory_id": 554597137599862185103829565440
}}
```

The `SubscriptionJournalEvent` map uses a snake_case `type` tag and a
`data` map. The payload layouts are defined in
[`ops/subscribe.rs`](../../crates/brain-protocol/src/ops/subscribe.rs#L139).

| `type` | `data` layout | Meaning |
| --- | --- | --- |
| `lifecycle` | `LifecycleEvent { cursor: SubscriptionCursor, memory_id: Option<MemoryId>, write_lsn: u64, member: u32, attempt: u64, state: LifecycleState }` | Records a write pipeline transition or a durable history change. |
| `lagged` | `LaggedEvent { cursor: SubscriptionCursor, first_missed: u64, last_missed: u64 }` | Reports an inclusive range of missed journal positions. |
| `live_lagged` | `LiveLaggedEvent { cursor: SubscriptionCursor, missed: u64 }` | Reports how many live events the subscriber lost. The cursor is the journal position already reached. |
| `superseded` | `SupersededEvent { cursor: SubscriptionCursor, memory_id: MemoryId, superseded_by: MemoryId }` | Identifies the memory replaced and the memory that replaces it. |
| `restored` | `RestoredEvent { cursor: SubscriptionCursor, memory_id: MemoryId }` | Identifies a forgotten memory that became active again. |

`LifecycleState` is itself a map with a snake_case `state` tag. Its fields sit
alongside that tag.

| `state` | Additional fields | Meaning |
| --- | --- | --- |
| `accepted` | — | The pipeline accepted the write. |
| `repair_started` | — | A new attempt began for the same write. |
| `queued` | `obligation: LifecycleObligation` | The obligation is waiting to run. |
| `started` | `obligation: LifecycleObligation` | The obligation started running. |
| `retrying` | `obligation: LifecycleObligation` | The obligation returned to the queue. |
| `completed` | `obligation: LifecycleObligation, count: u64, extracted: ExtractionYield?` | The obligation completed and reported its result count; an extraction completion also carries what it derived and the model tokens it spent. |
| `skipped` | `obligation: LifecycleObligation` | The obligation reached a terminal state without running. |
| `replaced` | `obligation: LifecycleObligation, replacement: LifecycleObligation` | A replacement took over the obligation. |
| `failed` | `stage: LifecycleStage, cause: LifecycleFailureCause` | A stage failed; the write will not settle in this attempt. Independent stages may still drain. |
| `settled` | — | The attempt ended with all required work complete. |
| `halted` | `stage: LifecycleStage, cause: LifecycleFailureCause` | The attempt ended with nothing outstanding and a stage failure recorded. Sent once per such attempt; only an operator repair continues the write. |
| `history_changed` | `ordinal: u16` | Records a durable change at the given memory history ordinal. |

If the request instead names another generation, the server replies on
stream 7 with `ERROR` (0x00FF), EOS, and `InvalidArgument` (code 64).

Ordinary live change frames omit `journal`. The final `0x00B0` frame has
EOS set and an empty payload. See [lifecycle states and payloads](../05_operations/05_subscribe.md#3-lifecycle-events).

#### 43.1 Typed-graph events

For cognitive events (`Encoded`, `Forgotten`, `Reclaimed`, `KindChanged`), `graph_payload` is `None`. The standard fields (`memory_id`, `session_id`, `kind`, `salience`, `text`) carry the event-specific data.

For typed-graph events, omit `memory_id` when the event has no known memory. The typed `GraphEventPayload` carries the event-specific data:

```rust
enum GraphEventPayload {
    EntityCreated(EntityCreatedEvent),       // { entity_id, entity_type_id, canonical_name }
    EntityUpdated(EntityUpdatedEvent),       // { entity_id, entity_type_id, canonical_name: Option, embedding_version_changed }
    EntityRenamed(EntityRenamedEvent),       // { entity_id, old_canonical_name: Option, new_canonical_name: Option, old_moved_to_alias }
    EntityMerged(EntityMergedEvent),         // { survivor, merged, audit_id, confidence, statements_rerouted, relations_rerouted }
    EntityUnmerged(EntityUnmergedEvent),     // { restored_entity_id, from_survivor, audit_id }
    EntityTombstoned(EntityTombstonedEvent), // { entity_id, reason }
    StatementCreated(StatementCreatedEvent), // { statement_id, kind, subject, predicate, confidence, polarity }
    StatementSuperseded(StatementSupersededEvent), // { old_statement_id, new_statement_id, chain_root }
    StatementTombstoned(StatementTombstonedEvent), // { statement_id, reason }
    RelationCreated(RelationCreatedEvent),   // { relation_id, relation_type, from, to }
    RelationSuperseded(RelationSupersededEvent),   // { old_relation_id, new_relation_id }
    RelationTombstoned(RelationTombstonedEvent),   // { relation_id, reason }
    SchemaUpdated(SchemaUpdatedEvent),       // { namespace, from_version, to_version }
}
```

Cognitive event types and typed-graph event types share one envelope on the wire; the optional payload field carries the graph body inline.

#### 43.2 Write progress

SUBSCRIBE reports background write progress only through
`SubscriptionEvent.journal = Lifecycle(LifecycleEvent { cursor, memory_id,
write_lsn, member, attempt, state })`. Scope the subscription to the effective
space and set `filter.memory_ids` to the write's memory ID. Match the lifecycle `write_lsn` to the
write response's `lsn` and stop waiting on `Settled` or `Halted`. Resume the
durable settlement journal with `from_cursor`.
See [lifecycle states and payloads](../05_operations/05_subscribe.md#3-lifecycle-events).

The ENCODE and SUPERSEDE responses list the background stages queued by
the write in `pending_stages: Vec<StageKind>`:

```rust
#[repr(u8)]
enum StageKind {
    AutoEdge = 0,      // `SimilarTo` edges derived from HNSW k-NN of the new memory
    TemporalEdge = 1,  // `FollowedBy` edges from event-time succession on the subject's timeline
    Extractor = 2,     // detect, compose and admit assertions and publish their projections
    Embedding = 3,     // the memory's vector, written after the ack
}
```

#### 43.3 Edge-change events

`EdgeAdded`, `EdgeRemoved` and `EdgeSuperseded` are a **unified** change feed: cognitive `LINK` / `UNLINK` and typed-relation create / supersede / tombstone all flow through these three variants, so a subscriber watching "what edges exist" needs one handler rather than two parallel sets. The `edge_payload` sidecar carries the discriminating detail.

```rust
struct EdgeEventPayload {
    from_kind: u8,                           // node kind of the source
    from_id: Uuid,
    to_kind: u8,
    to_id: Uuid,
    edge_kind_tag: u8,                       // which edge family this is (cognitive edge vs typed relation)
    edge_kind_byte: u8,                      // the EdgeKind discriminant, for cognitive edges
    relation_type_id: Option<u32>,           // the typed relation's type, for relation edges
    weight: f32,
    relation_id: Option<Uuid>,
    superseded_relation_id: Option<Uuid>,    // set on EdgeSuperseded
    origin: u8,                              // what produced the edge (client LINK vs a derivation worker)
}
```

### 44. UNSUBSCRIBE_RESP (0xB1)

```rust
struct UnsubscribeResponse {
    target_stream_id: u32,                   // the stream that was unsubscribed
    final_cursor: Option<SubscriptionCursor>, // last journal position queued or consumed
}
```

The response envelope precedes the body, which carries a nullable
`final_cursor`. Null means no journal position was queued for delivery or
consumed without a frame. The targeted subscription's stream
gets a separate empty EOS frame.

### 45. TXN_BEGIN_RESP (0xC0)

```rust
struct TxnBeginResponse {
    txn_id: TxnId,                           // confirms the client's id
    timeout_seconds: u32,                    // server's chosen timeout (may be different from request)
    started_at_unix_nanos: u64,
}
```

### 46. TXN_COMMIT_RESP (0xC1)

```rust
struct TxnCommitResponse {
    txn_id: TxnId,
    committed_at_unix_nanos: u64,
    operations_applied: u32,                 // count of ops in the txn
}
```

If commit fails, `ERROR` is returned instead, with `code = TransactionConflict` or another specific code.

### 47. TXN_ABORT_RESP (0xC2)

```rust
struct TxnAbortResponse {
    txn_id: TxnId,
    operations_discarded: u32,
}
```

### 48. CANCEL_STREAM_ACK (0xD0)

```rust
struct CancelStreamAck {
    target_stream_id: u32,
    cancelled_at_unix_nanos: u64,
}
```

After this ack, the server emits a final EOS frame on `target_stream_id` if it hasn't already.

### 49. PONG (0x90)

```rust
struct PongResponse {
    client_timestamp_unix_nanos: u64,        // echoed from PING
    server_timestamp_unix_nanos: u64,
}
```

### 50. SERVER_PING (0x91)

Server-initiated keepalive.

```rust
struct ServerPingResponse {
    server_timestamp_unix_nanos: u64,
}
```

The client responds with `CLIENT_PONG`.

### 61. LINK_RESP (0xA5) / UNLINK_RESP (0xA6)

```rust
struct LinkResponse {
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
    weight: f32,
    created_at_unix_nanos: u64,
    already_existed: bool,                   // idempotent retry case
}

struct UnlinkResponse {
    source: MemoryId,
    target: MemoryId,
    kind: EdgeKind,
    removed: bool,                           // false when there was no such edge
}
```

### 62. MEMORY_LIST_RESP (0xA7)

Each request returns one page and an opaque `next_cursor`, empty at
exhaustion. `total` is tagged by `exactness` (`exact`, `estimate` or
`unknown`). Exact and estimated totals carry `value` (uint64).
`scanned_through` is present when the visit budget stops the scan and
reports the last visited creation time in Unix nanoseconds.

```rust
struct MemoryListItem {
    memory_id: MemoryId,
    space_id: SpaceId,
    session_id: SessionId,
    session_ordinal: Option<u64>,
    speaker: Option<String>,
    text: String,
    kind: u8,
    lifecycle: MemoryLifecycleWire,
    ingested_at: u64,
    created_at: Option<CreatedAt>,
    salience_now: f32,
    salience_initial: f32,
    counts: Known<MemoryRowCounts>,
    pipeline: MemoryPipelineWire,
    source: Option<MemorySourceWire>,
}
```

A list item always carries `ingested_at`, the time used for enumeration. It
omits [`created_at`](#11-source-context) when the source supplied none.

### 63. MEMORY_INSPECT_RESP (0xA8)

```rust
struct MemoryInspectResponse {
    memory_id: MemoryId,
    text: String,
    artifact: EncodeStageArtifact,
    links: MemoryInspectSection<MemoryEdgeWire>,
    statements: Option<MemoryInspectSection<InspectStatementWire>>,
    entities: Option<MemoryInspectSection<InspectEntityWire>>,
    relations: Option<MemoryInspectSection<InspectRelationWire>>,
    questions: Option<MemoryInspectSection<InspectQuestionWire>>,
    keywords: Option<MemoryInspectSection<InspectKeywordWire>>,
    indexing: Option<MemoryInspectSection<InspectIndexWire>>,
    exchange: Option<MemoryInspectSection<ExchangeMember>>,
    pending: Vec<MemoryInspectSectionName>,
    source_context: Option<SourceContext>,
    assertion_inspect: Option<AssertionInspectView>,
    diagnostics: Option<MemoryInspectDiagnostics>,
}

struct AssertionInspectView {
    assertions: InspectPage<AssertionInspectRow>,
    receipt: Option<InspectReceiptView>,
}

struct InspectPage<T> {
    rows: Vec<T>,
    total: u32,
    next: Option<InspectCursor>,             // omitted on the final or empty page
}

struct AssertionInspectRow {
    assertion_id: AssertionId,
    schema_generation_id: SchemaGenerationId,
    text: String,
    span: Span,
    kind: AssertionKind,
    predicate: Option<AssertionPredicateView>,
    roles: Vec<AssertionFillerView>,
    circumstances: Vec<AssertionFillerView>,
    polarity: Polarity,
    modality: Modality,
    recurrence: Recurrence,
    property: Option<AssertionPropertyView>, // omitted when absent
    attribution: Vec<AttributionView>,
    links: Vec<AssertionLinkView>,
    nested: bool,
    fallback: AssertionFallbackView,
}

struct AssertionPropertyView {
    name: String,           // normalized property name
    values: PropertyValues, // "one" | "many"
}

struct MemoryInspectSection<T> {
    rows: Vec<T>,
    total: Option<u64>,
    truncated: bool,
}

struct InspectRelationWire {
    id: [u8; 16],
    subject: [u8; 16],
    predicate: String,
    object: [u8; 16],
    valid_from: u64,
    valid_to: Option<u64>,
    state: InspectRelationStateWire,
    polarity: Polarity,                     // "positive" | "negative", also on a relation read from history
}
```

Link rows carry `kind`, `direction`, `peer`, `weight`,
`created_at_unix_nanos` and optional `annotation`. The links section
combines incoming and outgoing rows. For the complete map definitions see
[the native inspect payloads](../../crates/brain-protocol/src/ops/memory.rs#L1155).
A statement row carries its `polarity` (`positive` or `negative`); a
`negative` row is a value the memory denies or replaces, never one its subject
holds. A statement row carries no occurrence; source occurrences are read from
the traced `diagnostics.occurrences` section below.

There is no `found: bool` on this response. An absent, foreign or forgotten memory is `MemoryNotFound`; an absent section is listed in `pending` until it is published.

`diagnostics` is omitted by default. With `trace = true`, the optional
[bounded sections](#392-bounded-diagnostic-sections) cover:

| Section | Sampled rows |
|---|---|
| `occurrences` | Source citation, source-local and canonical occurrence IDs, optional canonical event UUID in `event_id`, kind, optional predicate, optional `created_at` and `promoted_assertion` using the recall shape, and cited mentions with entity IDs, roles and optional extractor provenance. |
| `relationships` | Search-document ID, source citation, subject, predicate, object, polarity, modality and optional event-time bounds. |
| `sieve` | Typed omission counts by projection and reason, such as pending data, missing live citations or an exhausted sample budget. |
| `posting_membership` | Physical membership by backend and key, including speaker, term and typed path postings, with a source citation and term frequency when available. |
| `reader_parity` | Reported backend/index state and records and reader generation/frontier where available. |
| `neighbours` | Authorized previous or next members in stored exchange order, with session and source citation. |
| `derivation_timing` | Recent live stage outcomes and durations for the inspected source revision, plus provider token usage when captured. |

`diagnostics.derivation_timing` is opt-in and may be absent after restart,
eviction, or before work reaches a measured stage. Its `stages` array has at
most one row per stage. Each row carries a snake-case `stage`, a snake-case
`outcome` and an unsigned `elapsed_ns`. Outcomes are `skipped`, `success`,
`cancelled`, `deferred`, `deadline` and `failed`. The optional
`compose_usage` map carries unsigned `input`, `cached_input`, `output` and
`reasoning` token counts for the primary provider calls. The input total
includes cached input and cache-creation tokens. The timing sample is scoped to the authorized memory, with the same trace
budget as the other diagnostics.

Traced inspection projects `source_context` and `assertion_inspect` from
the authorized owner snapshot and omits either key when absent. The
`artifact.record` carries the two memory clocks when a record is present.
Each `InspectPage` returns rows in the collection's stored order. Assertion
rows follow assertion ordinal. `total` counts the full collection, including
rows on previous pages. Take the count of returned rows from the array
length. An absent `next` marks the final page. Use the response's `next`
tokens for collections still being consumed and ignore repeated first pages
for collections already complete.

`InspectReceiptView` uses the [derivation receipt](#372-derivation-receipt-view)
schema generation, stage variants and row encodings. Each completed receipt
collection uses `InspectPage<T>`. This includes admission diagnostics in the
sealed receipt. The separate live-join `diagnostics` remain bounded samples
with observed and returned counts.

The trace has a shared 64 KiB projection budget. Each receipt collection
can spend up to 2 KiB on row encodings. Assertions use the remaining space
after reserving the receipt and bounded diagnostic envelopes. If the next
row cannot fit an otherwise empty page in its collection, the server
returns `InspectRowTooLarge`. The view can be absent while derivation is
pending. A completed empty set has an empty assertion page and its receipt.
A settled failure may return a paged receipt with no assertion rows.

Every row carries the same scoped assertion identity shape as a promoted
hit and its recorded `schema_generation_id` as a 32-byte CBOR byte string.
The receipt provides the set header's schema generation, including for a
completed empty set. While a schema rebuild is running, these IDs describe
the last complete set read from storage. See the
[schema activation and rebuild lifecycle](../03_schema/05_versioning.md).

`text` is the assertion's self-contained restatement. `span` cites the
utterance as a nonempty half-open UTF-8 byte range. `predicate` is null for
an unstructured assertion. Otherwise it is
`{base_form, definition, text, span, lang, resolution, symmetric}`, with
nullable `text` and `span`. `resolution` is `open` or `{declared: predicate_id}`.
`symmetric` is true when the relation holds the same with its participants
swapped.

Each entry in `roles` or `circumstances` has `slot`, `value`, `citation` and
nullable `schema_role`. A qualifier carries `label`, content may carry
`question`, and a reason may carry `purpose`. These three keys are omitted
when absent. The single fact time lives in the `time` circumstance's
typed value. Attribution entries are `{agent, basis, span}` with nullable
`span`. Link entries are `{kind, target}` with a scoped assertion ID as
`target`. `fallback` is `declared`, `open` or
`{unstructured: {created_at}}` with nullable source creation time. The
full [assertion value encodings](02_wire_format.md#114-source-context-and-assertion-values)
and [memory model](../02_data_model/02_memory.md#canonical-assertions) define
their fields and invariants. Missing, foreign and forgotten sources return
`MemoryNotFound`.

### 63a. MEMORY_FEEDBACK_RESP (0xA9)

```rust
struct MemoryFeedbackResponse {
    recorded: u32,                           // items applied
    unknown: Vec<MemoryId>,                  // memories absent from the caller's space; not recorded
    wrong_claims: Vec<StatementId>,          // at most 32 current claims the Wrong memories evidence
    recorded_at_unix_nanos: u64,             // when the feedback was first applied; a repeat answers the same time
}
```

`recorded + unknown.len()` is at most 64, the item ceiling of the request, and `wrong_claims` carries at most 32 claims. A frame outside either bound is refused as `MalformedPayload`. Unary: one frame per request.

### 64. GET_CAPABILITIES_RESP (0xB2)

```rust
struct GetCapabilitiesResponse {
    capabilities: Capabilities,
}

struct Capabilities {
    rerank: bool,                            // true when the shard loaded the cross-encoder
    llm_extractor: bool,
    classifier_extractor: bool,
    pattern_extractor: bool,
    schema_namespaces: Vec<String>,          // filtered to the effective caller's own namespace
    vector_dim: u16,
}
```

`schema_namespaces` is filtered to the effective caller's namespace for **every** caller, including an `act_as`-delegated one. It is an introspection surface, not a directory of other tenants.

### 65. GRAPH_FETCH_RESP (0x1E3)

One frame per request, keyset-paginated: the frame carries one page plus `next_cursor`, and the next page is a fresh request. Not a stream.

```rust
struct GraphFetchResponseFrame {
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    next_cursor: Vec<u8>,
    is_final: bool,
}

struct GraphNode {
    id: [u8; 16],
    kind: u8,
    label: String,
    type_qname: Option<String>,              // declared entity type; None for open types
    entity_kind: Option<String>,             // open entity kind
    state: Option<ClaimStateWire>,           // statement nodes only
}
struct GraphEdge {
    from_id: [u8; 16],
    to_id: [u8; 16],
    kind: u8,
    label: String,                           // readable predicate / open label
    statement: Option<GraphStatementRef>,    // Fact and HasStatement edges only
    relation: Option<RelationIdentity>,      // Relation edges only
    polarity: Option<Polarity>,
    modality: Option<Modality>,
    recurrence: Option<Recurrence>,
}
struct GraphStatementRef { statement_id: [u8; 16], predicate: String, state: ClaimStateWire, polarity: Polarity }

#[repr(u8)]
enum GraphNodeKind { Entity = 0, Statement = 1, Memory = 2 }

#[repr(u8)]
enum GraphEdgeKind {
    Relation = 0, Fact = 1, HasStatement = 2, Mentions = 3,
    // the cognitive edge kinds, carried in the same vocabulary
    Caused = 4, FollowedBy = 5, DerivedFrom = 6, SimilarTo = 7,
    Contradicts = 8, Supports = 9, References = 10, PartOf = 11,
    Supersedes = 12, ContinuedBy = 13,
}
```

A relation edge carries its identity and all three qualifiers; a `Fact` or
`HasStatement` edge carries the statement it projects. Other edge kinds omit
them, and a peer refuses an edge that carries the wrong ones. See the
[typed graph frames](08_typed_graph_frames.md) for relation semantics and
[GRAPH_FETCH](../05_operations/03_read_pipeline.md#graph_fetch--typed-graph-export-not-search)
for the row order and paging.

An entity node whose mentions are all unreadable carries an empty label.

### 66. MATERIALIZE_PROCEDURAL_RESP (0x1E4)

```rust
struct MaterializeProceduralResponse {
    system_block: String,                    // rendered, ready for prompt injection
    statement_ids: Vec<StatementId>,         // provenance: which statements were rendered
    total_candidates: u32,
    trimmed_by_budget: bool,
}
```

`statement_ids` is the provenance trail: every line in `system_block` traces back to a stored statement, so a surprising behaviour in the prompt is attributable to a specific memory.

### 67. SPACE_CREATE_RESP (0xF0) / SPACE_LIST_RESP (0xF1) / SPACE_DELETE_RESP (0xF2)

```rust
struct SpaceCreateResponse {
    space: String,                           // the human-readable structured space string, not the derived id
    created: bool,                           // false when the space already existed; a retry of the creating idempotency key answers true again
    created_at_unix_nanos: u64,
    last_active_unix_nanos: u64,
    memory_count: u64,
    session_count: u32,
}

struct SpaceListResponse {
    spaces: Vec<SpaceView>,                  // { space, created_at, last_active, memory_count, session_count }
    next_cursor: Vec<u8>,                    // empty when the listing is exhausted
    cross_shard_complete: bool,
}

struct SpaceDeleteResponse {
    space: String,
    existed: bool,
    memories_forgotten: u64,
}
```

These responses echo the **space string**, not the derived 16-byte `space_id`: the string is what the caller passed and what it can act on again.

`cross_shard_complete` is `false` whenever the listing covers only the caller-shard's spaces, which is the case. Clients MUST treat `false` as "this listing is partial" rather than as an error or as a complete answer.

### 68. SESSION_CREATE_RESP (0xF3) / SESSION_LIST_RESP (0xF4) / SESSION_DELETE_RESP (0xF5)

```rust
struct SessionCreateResponse {
    space_id: SpaceId,
    session_id: SessionId,
    created: bool,                           // false on an idempotent replay
    created_at_unix_nanos: u64,
    last_active_unix_nanos: u64,
    memory_count: u32,
}

struct SessionListResponse {
    space_id: SpaceId,
    sessions: Vec<SessionView>,              // { session_id, created_at, last_active, title, memory_count }
    next_cursor: Vec<u8>,                    // empty when the listing is exhausted
}

struct SessionDeleteResponse {
    space_id: SpaceId,
    session_id: SessionId,
    existed: bool,
    memories_forgotten: u64,
}
```

### 69. EXTRACTOR_LIST_RESP (0x1A4)

One frame, carrying one page of the listing. Not a stream.

```rust
struct ExtractorListResponseFrame {
    items: Vec<ExtractorListItem>,           // { extractor_id, namespace, name, kind, schema_version, created_at_unix_nanos }
    next_cursor: Vec<u8>,                    // empty when the listing is exhausted
}
```

### 71. ADMIN_LIST_PENDING_CONTRADICTIONS_RESP (0x1F8)

```rust
struct AdminListPendingContradictionsResponse {
    contradictions: Vec<ContradictionAuditView>,
}

struct ContradictionAuditView {
    audit_id: Uuid,
    subject_id: Uuid,
    predicate_id: u32,
    contradicting_statement_ids: Vec<StatementId>,
    detected_at_unix_nanos: u64,
    outcome: u8,
}
```

### 72. ERROR (0xFF)

```rust
struct ErrorResponse {
    code: ErrorCode,
    category: ErrorCategory,
    message: String,
    details: Option<ErrorDetails>,
    retry_after_ms: Option<u32>,             // suggested retry delay
}

enum ErrorCategory {
    Protocol,                                // bad frame, version mismatch, etc.
    Authentication,                          // auth failed
    Authorization,                           // permissions denied
    Validation,                              // invalid argument
    NotFound,                                // memory_id, session_id missing
    Conflict,                                // idempotency, transaction conflict
    ResourceExhausted,                       // out of slots, out of disk, rate-limited
    Internal,                                // server bug
    Unavailable,                             // shard unavailable, server overloaded
    OperatorIntervention,                    // deployment is broken; no retry can clear it
}

struct ErrorDetails {
    field: Option<String>,                   // which field was invalid (for validation errors)
    expected: Option<String>,                // expected value (for validation)
    actual: Option<String>,                  // actual value
    lifecycle_reason: Option<MemoryLifecycleReason>, // omitted outside lifecycle conflicts
}
```

The full list of error codes is in [`07_error_handling.md`](07_error_handling.md).

---

*Continue to [`06_streaming.md`](06_streaming.md) for the streaming model.*
