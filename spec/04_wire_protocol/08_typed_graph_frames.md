# 04.08 Typed-Graph Noun Frames

Request/response body schemas for the typed-graph "noun" opcodes — the entity (`0x0130–0x013F`), statement (`0x0140–0x014F`), and relation (`0x0150–0x015F`) ranges. The opcodes in these ranges create, read, mutate, and expire the typed records that ride on top of Brain's substrate memory model.

Brain's wire protocol — 31-byte header, opcode framing, CRC32C, payload encoding — is covered in [`./02_wire_format.md`](./02_wire_format.md), [`./03_opcodes.md`](./03_opcodes.md), and [`./05_frame_layouts.md`](./05_frame_layouts.md). This file specifies the CBOR field schemas for the noun opcodes and the qualification fields shared with graph and trace projections.

Cross-references:
- [`../02_data_model/06_entity_lifecycle.md`](../02_data_model/06_entity_lifecycle.md) — entity record semantics.
- [`../02_data_model/07_statement.md`](../02_data_model/07_statement.md) — statement record semantics, supersession, contradiction.
- [`../02_data_model/08_relation.md`](../02_data_model/08_relation.md) — relation record semantics, cardinality, symmetry, evidence.
- [`./07_error_handling.md`](./07_error_handling.md) — error code mapping into the ERROR frame and per-field validation rules.

## Conventions that hold across this file

The layouts below describe operation bodies. The request envelope carries the
optional `idempotency_key`. The response envelope carries `server_request_id`
and `receipt`. A replay returns the original answer and original
`server_request_id`, with `replayed=true` in the receipt. See
[`01_design.md`](01_design.md) §16–17.

**Every request in this file carries `act_as: Option<ActAs>`.** The typed-graph noun opcodes are all tenant-scoped, so each one takes the shared effective-identity selector defined in [`./05_frame_layouts.md`](./05_frame_layouts.md) §"Shared request field: `act_as`". It is omitted from the per-struct listings below to keep them readable; its absence from a listing does not mean the frame lacks it.

**Streaming responses are a sequence of one frame shape, not a head plus a typed tail.** A paginated or streamed response emits repeated frames of the same struct, each carrying its own items plus `is_final` (mirroring the EOS flag), with `next_cursor` and the running totals on the frame rather than in a separate terminator message. There are no `*ResponseTail` types.

## Entity frames

Request/response body schemas for every opcode in the `0x0130–0x013F` entity range.

### Common types

Defined once, reused across this section and Brain's [`./05_frame_layouts.md`](./05_frame_layouts.md).

| Wire alias | Rust type | Meaning |
|---|---|---|
| `WireUuid` | `[u8; 16]` | UUIDv7-shaped 128-bit identifier. Used for `EntityId`, `audit_id`, `merge_id`, etc. The all-zeros value `[0u8; 16]` is **reserved** as a sentinel — see "None encoding" below. |
| `EntityTypeId` | `u32` | Raw form of the registry id. `Person` is permanently `1` (seeded at db open); user-declared types from the schema DSL get monotonically-increasing ids ≥ 2. |
| `AttributesBlob` | `Vec<u8>` | Opaque encoded attributes — rkyv-encoded `BTreeMap<String, Value>` validated against the entity type's attribute schema. The wire layer treats it as opaque bytes. |

#### CBOR conventions

All payloads in this section are CBOR maps validated against the per-opcode field schema. Senders use deterministic encoding (RFC 8949 §4.2.1). Receivers reject unknown fields and malformed CBOR.

CBOR validation is mandatory: the server decodes every received payload and validates it against the opcode's field schema, rejecting malformed buffers with `MalformedPayload` (see [`07_error_handling.md`](./07_error_handling.md)).

#### `None` encoding for `WireUuid` fields

A CBOR `null` is avoided for optional `WireUuid` fields. Where a struct field carries an optional `EntityId`, the wire shape uses a bare `WireUuid` and treats `[0u8; 16]` as the sentinel for "absent." UUIDv7 cannot produce the all-zeros value (its first 48 bits are a unix-ms timestamp), so the collision is impossible by construction. Documented per struct below.

### Entity opcode index

| Opcode | Name | Section | Status |
|---|---|---|---|
| `0x0130` | `ENTITY_CREATE` | "ENTITY_CREATE" | implemented  |
| `0x0131` | `ENTITY_GET` | "ENTITY_GET" | implemented  |
| `0x0132` | `ENTITY_UPDATE` | "ENTITY_UPDATE" | implemented  |
| `0x0133` | `ENTITY_RENAME` | "ENTITY_RENAME" | implemented  |
| `0x0134` | `ENTITY_MERGE` | "ENTITY_MERGE" | implemented |
| `0x0135` | `ENTITY_UNMERGE` | "ENTITY_UNMERGE" | implemented |
| `0x0136` | `ENTITY_RESOLVE` | "ENTITY_RESOLVE" | implemented |
| `0x0137` | `ENTITY_LIST` | "ENTITY_LIST" | implemented |
| `0x0138` | `ENTITY_TOMBSTONE` | "ENTITY_TOMBSTONE" | implemented |

Responses occupy `0x01B0–0x01B8` (same low byte with high bit set, matching Brain's `0x2N → 0xAN` convention; see [`./03_opcodes.md`](./03_opcodes.md) §3).

### ENTITY_CREATE (0x0130)

#### Request body — `EntityCreateRequest`

```rust
pub struct EntityCreateRequest {
    pub entity_type_id: u32,        // EntityTypeId raw form
    pub canonical_name: String,     // primary display name (pre-normalization)
    pub aliases: Vec<String>,       // initial aliases (may be empty)
    pub attributes_blob: Vec<u8>,   // opaque attributes; may be empty
    pub session_id: u64,            // the session this row is attributed to; 0 = default session
}
```

Semantics:

1. The server folds `canonical_name` and uses the folded form for the exact-name index. The fold drops every Unicode Default_Ignorable code point (zero-width joiners and spaces, variation selectors, soft hyphens and the like), then applies NFC, trims, lowercases and collapses each run of whitespace to one space. A name that folds to empty, such as one made only of zero-width characters, is refused.
2. A fresh `EntityId` (UUIDv7) is allocated by the server. Clients **must not** supply one.
3. `attributes_blob` is stored verbatim and not interpreted by the wire layer. The schema DSL validates contents before commit.
4. Aliases are stored verbatim; normalized forms feed the alias index.
5. Retry using the same envelope `idempotency_key`. The replay and conflict rules in [`01_design.md`](01_design.md) §16 apply.

Validation rules: see [`./07_error_handling.md`](./07_error_handling.md).

#### Response body — `EntityCreateResponse`

```rust
pub struct EntityCreateResponse {
    pub entity_id: WireUuid,        // freshly allocated EntityId
}
```

#### Error responses

The server returns an ERROR frame (opcode `0x00FF`) with one of:

- `ENTITY_TYPE_MISMATCH` (`0x31`) — `entity_type_id` not registered.
- `DUPLICATE_CANONICAL_NAME` (mapped via substrate `Conflict`) — `(entity_type_id, normalized_name)` already exists.
- `INVALID_ARGUMENT` (substrate `0x40`) — empty / oversized name, oversized attributes, alias-count exceeds cap.
- `IDEMPOTENCY_CONFLICT` (substrate `Conflict`) — same envelope `idempotency_key` with different params.

See [`./07_error_handling.md`](./07_error_handling.md) for the complete mapping.

#### Example

```text
C → S  frame: opcode=0x0130 stream_id=1 EOS
       payload: cbor(RequestEnvelope { idempotency_key: <16 bytes> })
                + cbor(EntityCreateRequest {
           entity_type_id: 1,                 // Person
           canonical_name: "Priya Patel",
           aliases: vec!["Priya", "P. Patel"],
           attributes_blob: vec![],            // none
       })
S → C  frame: opcode=0x01B0 stream_id=1 EOS
       payload: cbor(ResponseEnvelope { server_request_id: <16 bytes>, receipt: <Receipt> })
                + cbor(EntityCreateResponse {
           entity_id: <fresh UUIDv7>,
       })
```

### ENTITY_GET (0x0131)

#### Request body — `EntityGetRequest`

```rust
pub struct EntityGetRequest {
    pub entity_id: WireUuid,
}
```

#### Response body — `EntityGetResponse`

```rust
pub struct EntityGetResponse {
    pub entity: EntityView,
    pub resolved_from: Vec<WireUuid>,         // redirect hops walked to reach `entity`, in order, excluding it
    pub duplicate_candidates: Vec<WireUuid>,  // ≤ 8 live entities a merge proposal pairs with `entity`
}
```

`EntityView` is defined in §"EntityView" below (read-side projection of `brain_core::Entity`).

- **Redirect.** A merged entity's id answers with the surviving entity, multi-hop chains collapsed. For `A → B → C`, `ENTITY_GET(A)` returns `entity = C` and `resolved_from = [A, B]`; a direct hit on a live entity returns `resolved_from = []`.
- **`duplicate_candidates`.** Merge proposals recorded by extraction pair an entity with others in the same `(namespace, space)` that may name the same thing. The list holds the surviving entity's pairs on either side (the candidates proposed for it, then the entities proposed as duplicates of it), distinct, never `entity` itself, at most `MAX_DUPLICATE_CANDIDATES = 8`. An entity that is merged, tombstoned or in another space is left out. A non-empty list invites `ENTITY_MERGE`; a merge or tombstone of either side removes the pair. The read is bounded: at most 8 proposal rows per side and one identity row per id, whatever the size of the space. Each id encodes like `resolved_from` and every other 16-byte id, as a CBOR byte string of exactly 16 bytes (§11 of `02_wire_format.md`); an array of integers is refused.

#### Error responses

- `ENTITY_NOT_FOUND` (`0x30`) — no row with that id, or a row in another `(namespace, space)`; the two are indistinguishable.
- Note: a tombstoned entity is returned with `flags & TOMBSTONED != 0`.

#### No idempotency

`ENTITY_GET` is a read and executes again when the envelope key is repeated.

### ENTITY_UPDATE (0x0132)

#### Request body — `EntityUpdateRequest`

```rust
pub struct EntityUpdateRequest {
    pub entity_id: WireUuid,
    pub canonical_name: String,     // new desired canonical_name
    pub aliases: Vec<String>,       // full desired alias list (NOT a delta)
    pub attributes_blob: Vec<u8>,   // full desired attributes (NOT a delta)
}
```

Semantics:

1. **Replace-not-merge for `aliases` and `attributes_blob`**. The handler reads the current row, replaces these fields, and writes back. Delta-encoded variants are a future option; the shipping shape is full-replace for simplicity.
2. If `canonical_name` differs from the current row's, the handler triggers the rename path internally (the replaced name moves into `aliases`, `embedding_version` advances, and the exact-name index is rewritten).
3. `entity_type` is **not mutable** via `ENTITY_UPDATE`. A future `RETYPE_ENTITY` opcode handles type changes.
4. `updated_at_unix_nanos` is set to the server's clock.
5. Idempotency via the request envelope’s `idempotency_key`.

#### Response body — `EntityUpdateResponse`

```rust
pub struct EntityUpdateResponse {
    pub entity: EntityView,         // post-update view (avoids a follow-up GET)
}
```

#### Error responses

- `ENTITY_NOT_FOUND` (`0x30`)
- `DUPLICATE_CANONICAL_NAME` — if the rename component would collide with an existing entity of the same type.
- `INVALID_ARGUMENT` — empty / oversized fields.
- `IDEMPOTENCY_CONFLICT`.

### ENTITY_RENAME (0x0133)

#### Request body — `EntityRenameRequest`

```rust
pub struct EntityRenameRequest {
    pub entity_id: WireUuid,
    pub new_canonical_name: String,
}
```

Semantics:

1. The rename preserves attributes and existing aliases.
2. The replaced canonical spelling is appended to the alias list (deduplicated by normalized form).
3. `embedding_version` is bumped so the embedding worker re-embeds.

#### Response body — `EntityRenameResponse`

```rust
pub struct EntityRenameResponse {
    pub entity: EntityView,         // post-rename view
}
```

#### Error responses

- `ENTITY_NOT_FOUND` (`0x30`)
- `DUPLICATE_CANONICAL_NAME` — `new_canonical_name` collides under the same type.
- `INVALID_ARGUMENT` — empty name or name too long.

### ENTITY_MERGE (0x0134)

#### Request body — `EntityMergeRequest`

```rust
pub struct EntityMergeRequest {
    pub survivor: WireUuid,         // entity that absorbs the merged
    pub merged: WireUuid,           // entity that gets redirected
    pub confidence: f32,            // [0.0, 1.0]; ≥0.95 = autonomous, [0.7,0.95) = needs review
    pub reason: String,             // human-readable; stored in audit
}
```

Spec semantics: see [`../02_data_model/06_entity_lifecycle.md`](../02_data_model/06_entity_lifecycle.md) §"Entity merge" — `merged.merged_into = Some(survivor)`, aliases / attributes folded with conflict rules, all statements / relations re-routed inside one redb transaction, audit record written, `MERGED` event emitted on SUBSCRIBE.

#### Response body — `EntityMergeResponse`

```rust
pub struct EntityMergeResponse {
    pub audit_id: WireUuid,         // ENTITY_RESOLUTION_AUDIT row id
    pub grace_period_seconds: u64,  // how long UNMERGE can still reverse this
}
```

#### Error responses

- `ENTITY_NOT_FOUND` — either id missing.
- `ENTITY_MERGE_CONFLICT` (`0x33`) — `survivor` and `merged` are the same entity, or `merged` is already merged into a third entity.
- `INVALID_ARGUMENT` — `confidence` outside `[0.0, 1.0]`, `reason` too long.

#### Type and scope constraints

- Cross-type merges (Person ↔ Organization) are rejected: both entities must carry the same entity type, and both must share the owning scope.
- The grace period is returned relative, in seconds (`grace_period_seconds`), not as an absolute timestamp.

### ENTITY_UNMERGE (0x0135)

#### Request body — `EntityUnmergeRequest`

```rust
pub struct EntityUnmergeRequest {
    pub merged_entity: WireUuid,    // the entity that was merged
}
```

Reverses a recent merge by clearing `merged_into`, splitting back the contributed aliases / attributes (from the merge audit's recorded delta), and re-routing statements / relations whose audit trail attributes them to the original merged entity.

Time-bound: only valid within the merge audit's `grace_period_seconds`. After that, the redirect is permanent and `UNMERGE` returns `ENTITY_MERGE_CONFLICT`.

#### Response body — `EntityUnmergeResponse`

```rust
pub struct EntityUnmergeResponse {
    pub restored_entity_id: WireUuid,
}
```

#### Error responses

- `ENTITY_NOT_FOUND` — `merged_entity` doesn't exist or was never merged.
- `ENTITY_MERGE_CONFLICT` — grace period expired, or `survivor` has been merged further since.

### ENTITY_RESOLVE (0x0136)

Exposes the entity resolver over the wire so clients can run resolution without re-implementing the tier ladder.

#### Request body — `EntityResolveRequest`

```rust
pub struct EntityResolveRequest {
    pub candidate_name: String,
    pub resolution_context: String, // surrounding text (≤ 100 chars consumed)
    pub entity_type_hint: u32,      // 0 = no hint; otherwise an EntityTypeId
    pub allow_create: bool,         // if true, tier 5 creates a fresh entity
}
```

#### Response body — `EntityResolveResponse`

```rust
pub struct EntityResolveResponse {
    pub outcome: ResolutionOutcome,
    pub tier: u8,                   // which tier resolved (1..=5, 0 if unresolved)
    pub confidence: f32,
    pub resolved_entity: WireUuid,  // the resolved/created entity; [0;16] when outcome is Ambiguous or NotFound
    pub candidate_ids: Vec<WireUuid>, // present when outcome=Ambiguous; ranked
    pub audit_id: WireUuid,         // [0;16] unless an ambiguity audit was written
}

#[repr(u8)]
pub enum ResolutionOutcome {
    Resolved = 1,                   // exactly one match
    Created = 2,                    // tier 5 created a new entity
    Ambiguous = 3,                  // no one confident match; candidate_ids lists those it may name
    NotFound = 4,                   // all tiers exhausted, allow_create=false
}
```

Tier 1 is an exact name or alias: the candidate's whole spelling, after the
Unicode and case fold name tags use, equals a live entity's canonical name or
alias. A name merged into another entity by an accepted merge resolves to the
survivor. Only tier 1 resolves a candidate by its spelling: spelling similarity
alone never identifies a referent. A candidate whose words are a strict subset
or prefix of a name ("Acme" for "Acme Corp", "Mari" for "Maria") resolves
nothing. With a type hint, tier 2 lists the entities of that type whose names
share at least 0.85 trigram Jaccard with the candidate as `Ambiguous`
`candidate_ids`, best first; it never answers `Resolved`.

When no tier names the candidate as written, its leading words that the
space's memories use too widely to tell apart — each held by at least half of
the space's indexed memories, where the Robertson–Spärck Jones weight is not
positive — are set aside, keeping at least the last word ("the patient" →
"patient"), and the tiers run again on the rest. A rest that is an exact name
or alias resolves at tier 2 with confidence 0.9; a trigram match of the rest is
`Ambiguous` and lists the entities it may name.

`Ambiguous` means the candidate names no one entity on its own;
`candidate_ids` lists every entity it may name, which may be one.

#### Error responses

- `INVALID_ARGUMENT` — empty `candidate_name`, oversized `session`.
- `SCHEMA_NOT_DECLARED` (substrate `0x21` for now; §03-specific code possible) — if no schema declared (resolver currently requires the entity_type registry seeded).

### ENTITY_LIST (0x0137)

Keyset-paginated scan over the effective space's entities, in ascending `(entity_type_id, entity_id)` order. `entity_type_id = 0` lists every type, including assertion entities of open type `0`; a nonzero id lists that type only. The walk reads only the space's `entity_by_type` rows, so a page costs one page. The cursor is `namespace_id(4) ‖ space_id(16) ‖ entity_type_id(4, big-endian) ‖ entity_id(16)` of the last row; a cursor minted for another space is refused.

#### Request body — `EntityListRequest`

```rust
pub struct EntityListRequest {
    pub entity_type_id: u32,        // 0 = no filter
    pub name_prefix: String,        // "" = no filter; normalized server-side
    pub kind: String,               // "" = every kind; otherwise one open kind
    pub mention_count_min: u32,     // 0 = no filter
    pub include_tombstoned: bool,
    pub include_merged: bool,
    pub limit: u32,                 // max results (capped at 1000)
    pub cursor: Vec<u8>,            // opaque continuation token; empty on first page
}
```

`kind` keeps only entities of that open kind (`person`, `organization`, `place`, `thing` or a user detection label). A label key with its schema namespace (`brain:person`) names the same kind. An entity created without labelled evidence has no kind and is listed only without a kind filter. A kind longer than 64 bytes is `INVALID_ARGUMENT`.

#### Response body — `EntityListResponse`

One frame per request, keyset-paginated: the frame carries one page of matches plus `next_cursor`, and the next page is a fresh request. There is no `STREAM_START` / `STREAM_ITEM` / `STREAM_END` envelope — that shape was considered for the typed-graph ops and rejected in favour of the substrate's per-frame model ([`01_design.md`](01_design.md) §14), and no such opcode exists. Per-item shape:

```rust
pub struct EntityListItem {
    pub entity: EntityView,
}

pub struct EntityListResponseFrame {
    pub items: Vec<EntityListItem>, // { entity: EntityView }
    pub next_cursor: Vec<u8>,       // empty if exhausted
    pub cumulative_count: u32,      // items emitted so far across this stream
    pub is_final: bool,
}
```

The frame layout mirrors substrate `RECALL_RESP`, which is likewise a single EOS-bearing frame — see [`./06_streaming.md`](./06_streaming.md) §3.2.

#### Error responses

- `INVALID_ARGUMENT` — `limit` > 1000, malformed cursor, `kind` over 64 bytes.

### ENTITY_TOMBSTONE (0x0138)

#### Request body — `EntityTombstoneRequest`

```rust
pub struct EntityTombstoneRequest {
    pub entity_id: WireUuid,
    pub reason: String,
}
```

Semantics:

1. Sets the `TOMBSTONED` flag bit (see `brain_metadata::tables::knowledge::entity::flags`).
2. Tears down the exact-name + alias + trigram secondary indexes so the resolver never sees the row again.
3. Keeps the primary record for audit / unmerge.
4. Tombstoned entities are **not** auto-collected. A separate GC sweep (off by default) reclaims after a grace period.

#### Response body — `EntityTombstoneResponse`

```rust
pub struct EntityTombstoneResponse {
    pub tombstoned_at_unix_nanos: u64,
}
```

#### Error responses

- `ENTITY_NOT_FOUND` (`0x30`)
- already-tombstoned entities return success (idempotent).

### `EntityView` — shared read-side projection

```rust
pub struct EntityView {
    pub entity_id: WireUuid,
    pub entity_type_id: u32,
    pub kind: Option<String>,               // open kind: referent label key of the creating evidence
    pub canonical_name: Option<String>,     // None = unnamed (no readable mention)
    pub normalized_name: Option<String>,    // server-computed; None exactly when canonical_name is
    pub aliases: Vec<String>,
    pub attributes_blob: Vec<u8>,
    pub mention_count: u32,
    pub created_at_unix_nanos: Option<u64>, // earliest readable mention; None when unnamed
    pub updated_at_unix_nanos: Option<u64>, // latest readable mention; None when unnamed
    pub merged_into: WireUuid,              // [0;16] when not merged
    pub embedding_version: u32,
    pub flags: u32,                         // bit 0 = TOMBSTONED, bit 1 = MERGED, …
}
```

Field semantics mirror `brain_core::Entity`. `kind` is the open, coarse kind of the thing — `person`, `organization`, `place`, `thing` or a user detection label — taken from the labelled evidence that created the entity; it is not a declared type and is `None` for an entity created without labelled evidence. An unnamed entity — one whose every mention is archived or sealed under an erased subject's key — carries `None` names and timestamps, never `""` or `0`; a client choosing a display placeholder chooses it itself. One projection used by `GET`, `UPDATE`, `RENAME`, and `LIST` to avoid divergent response shapes.

#### What `EntityView` deliberately omits

- The raw embedding bytes. Operators that need the embedding reach the entity HNSW via `ENTITY_RESOLVE`, or the audit rows through `GET /v1/audit`.
- Reference counts to specific statements / relations. Use `STATEMENT_LIST` / `RELATION_LIST_FROM`.

### Idempotency cache key (entity ops)

Entity operations use the envelope key scoped to the effective space.
See [`01_design.md`](01_design.md) §16 for request hashing and replay rules.

### Entity-frames implementation note

All entity wire shapes (`ENTITY_CREATE` through `ENTITY_TOMBSTONE`) are implemented with round-trip CBOR conformance tests in the `brain-protocol` crate and dispatched to live handlers in `brain-ops`. Refinements to any shape must update this file before code lands.

## Statement frames

Request/response body schemas for every opcode in the `0x0140–0x014F` statement range. Statements are the typed graph's typed claims about entities (Fact / Preference / Event); see [`../02_data_model/07_statement.md`](../02_data_model/07_statement.md) for the value-type semantics.

### Statement opcode index

| Opcode | Name | Section | Status |
|---|---|---|---|
| `0x0140` | `STATEMENT_CREATE` | "STATEMENT_CREATE" | implemented |
| `0x0141` | `STATEMENT_GET` | "STATEMENT_GET" | implemented |
| `0x0142` | `STATEMENT_SUPERSEDE` | "STATEMENT_SUPERSEDE" | implemented |
| `0x0143` | `STATEMENT_TOMBSTONE` | "STATEMENT_TOMBSTONE" | implemented |
| `0x0144` | `STATEMENT_RETRACT` | "STATEMENT_RETRACT" | implemented |
| `0x0145` | `STATEMENT_HISTORY` | "STATEMENT_HISTORY" | implemented |
| `0x0146` | `STATEMENT_LIST` | "STATEMENT_LIST" | implemented |

Responses live at `0x01C0–0x01C6`.

### Shared statement types

#### `StatementKindWire`

```rust
#[repr(u8)]
pub enum StatementKindWire {
    Fact = 1,
    Preference = 2,
    Event = 3,
}
```

#### `StatementObjectWire` — tagged union mirroring `StatementObject`

```rust
pub enum StatementObjectWire {
    EntityRef(WireUuid),               // EntityId
    Value(StatementValueWire),         // typed literal
    MemoryRef(u128),                   // MemoryId (raw packed form)
    StatementRef(WireUuid),            // meta-statement
}

pub enum StatementValueWire {
    Text(String),
    Integer(i64),
    Float(f64),
    Bool(bool),
    UnixNanos(u64),
    Blob(Vec<u8>),                     // ≤ 64 KiB per blob cap
    Time(String),                      // a stated time in its single ISO 8601 / EDTF form
}
```

`Time` carries a time of day (`"T09:30"`, `"T02:00Z"`), a date, month or year
(`"2026-12-21"`, `"XXXX-03-03"` for an unstated year, `"2026-11"`), a date and
time (`"2026-12-21T10:00"`) or a period of these (`"T10:05/T10:19"`). Two equal
times have one form: a clock reads `hh:mm`, with seconds only when not zero
(`"7:30"`, `"07:30:00"` → `"T07:30"`). A decoder refuses any other string.

The schema DSL enforces object-type constraints per predicate (e.g. `manages` requires `EntityRef<Person>`). The wire layer carries the typed value; semantic validation happens in the handler against the predicate's declared type.

#### `EvidenceRefWire`

```rust
pub enum EvidenceRefWire {
    Inline(Vec<u128>),                 // up to 8 MemoryIds; reject otherwise (caps below)
    Overflow(WireUuid),                // EvidenceOverflowId
}
```

#### `StatementView` — read-side projection

```rust
pub struct StatementView {
    pub statement_id: WireUuid,
    pub kind: StatementKindWire,
    pub subject: WireUuid,             // EntityId or [0;16] for Pending; see flags
    pub subject_pending_audit_id: WireUuid,  // [0;16] unless subject is pending
    pub predicate: String,             // "namespace:name" canonical form
    pub object: StatementObjectWire,
    pub subject_caption: EntityCaptionWire, // the entity subject's name and kind; empty for a pending or memory subject
    pub object_caption: EntityCaptionWire,  // the entity object's name and kind; empty for a non-entity object
    pub polarity: Polarity,            // "positive" affirms the object; "negative" denies it
    pub confidence: f32,
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,
    pub extracted_at_unix_nanos: u64,
    pub schema_version: u32,
    pub valid_from_unix_nanos: u64,    // 0 if None
    pub valid_to_unix_nanos: u64,      // 0 if None
    pub event_at_unix_nanos: u64,      // 0 if None / not an Event
    pub event_time: Option<String>,    // an Event's time as its source states it; omitted when None
    pub version: u32,
    pub superseded_by: WireUuid,       // [0;16] if not superseded
    pub supersedes: WireUuid,          // [0;16] if root of chain
    pub chain_root: WireUuid,
    pub tombstoned: bool,
    pub tombstoned_at_unix_nanos: u64,
    pub tombstone_reason: u8,          // 0=none, 1=SourceMemoryForgotten, 2=UserRequest, 3=SchemaInvalidation, 4=ExtractorRetraction
    pub flags: u32,                    // bit 0 = subject_pending
    pub is_stateful: bool,             // whether this predicate holds a current value that a later statement supersedes
}
```

`StatementView` mirrors `brain_core::Statement`. `polarity` is the claim's
stored polarity as text (`positive` or `negative`); a `negative` claim names a
value its subject does not hold and is never read as the value it states.
Optional fields become "sentinel zero" rather than `Option<T>` for the same sentinel-zero wire reason as `EntityView`.

`event_time` is an Event's time as its source states it, in the `Time` form
above, whether or not it names an instant: the "10:05 deploy" → `"T10:05"`,
errors "for 14 minutes after the 10:05 deploy" → `"T10:05/T10:19"`, a signing
"on March 3" with the year inferred → `"2026-03-03?"`. `event_at_unix_nanos` is
its start when it names one (a known date, or one whose year the reference
supplies); a time of day with no date leaves it `0`. The key is omitted for a
claim that is no Event and for an Event whose source states no time.

`subject_caption` and `object_caption` name the claim's entity endpoints as the
read's own snapshot saw them (see `EntityCaptionWire` under `RelationView`), so
a reader needs no ENTITY_GET per row.

### STATEMENT_CREATE (0x0140)

#### Request — `StatementCreateRequest`

```rust
pub struct StatementCreateRequest {
    pub kind: StatementKindWire,
    pub subject: WireUuid,             // EntityId; resolution by client (use ENTITY_RESOLVE first if unsure)
    pub predicate: String,             // "namespace:name"
    pub object: StatementObjectWire,
    pub confidence: f32,               // [0, 1]
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,             // 0 = user-authored (no extractor)
    pub valid_from_unix_nanos: u64,    // 0 = use extracted_at; Event must pass 0
    pub valid_to_unix_nanos: u64,      // 0 = open-ended
    pub event_at_unix_nanos: u64,      // required for Event kind; 0 for others
    pub schema_version: u32,           // 0 = current
    pub session_id: u64,               // the session this row is attributed to; 0 = default session
}
```

Semantics:

1. Resolve `predicate` (a `"namespace:name"` qname). If the namespace has no active schema, intern the qname with `SchemaOrigin::ImplicitFromWrite` on first use; the resulting statement row carries the `IMPLICIT_PREDICATE` flag. If a schema is active for the namespace, the qname must be declared — unknown qnames produce `PredicateNotInSchema` (0x004B). When a declared predicate carries kind / object-type constraints they are enforced — mismatches produce `StatementObjectTypeMismatch` (0x0141). Implicit predicates carry no constraints.
2. Validate `subject` exists (or is a known Pending audit id).
3. For `Preference` kind: if a current Preference with same `(subject, predicate)` exists, auto-supersede it (no separate `STATEMENT_SUPERSEDE` call required).
4. Allocate `StatementId` (UUIDv7).
5. Write to `statements` + all indexes + tantivy text index inside one redb transaction.
6. Emit `STATEMENT_CREATED` event (see §"SUBSCRIBE events" in [`./09_typed_graph_admin.md`](./09_typed_graph_admin.md)).

#### Response — `StatementCreateResponse`

```rust
pub struct StatementCreateResponse {
    pub statement_id: WireUuid,
    pub auto_superseded: WireUuid,     // [0;16] unless auto-supersession fired
    pub chain_root: WireUuid,
}
```

#### Errors

- `PredicateNotInSchema` (`0x004B`) — strict mode only; predicate qname is not declared in the active schema for the namespace.
- `STATEMENT_OBJECT_TYPE_MISMATCH` (`0x41`) — object type violates a declared predicate's constraint (schema-declared predicates only).
- `STATEMENT_CONTRADICTS_EXISTING` (`0x42`) — for Fact kind, an active contradictory Fact already exists; resolution requires explicit `STATEMENT_SUPERSEDE`.
- `ENTITY_NOT_FOUND` (`0x30`) — `subject` doesn't exist.
- `INVALID_ARGUMENT` — Event kind without `event_at`; Fact / Preference with `event_at`; confidence outside `[0, 1]`; malformed predicate qname.

#### Evidence cap

`EvidenceRefWire::Inline(Vec<u128>)` MUST contain ≤ 8 MemoryIds. Larger evidence sets require pre-writing an `evidence_overflow` row (via the worker-side path) and using `Overflow(EvidenceOverflowId)`.

### STATEMENT_GET (0x0141)

#### Request

```rust
pub struct StatementGetRequest {
    pub statement_id: WireUuid,
    pub follow_supersession: bool,     // true = if superseded, return the current one in the chain
}
```

#### Response

```rust
pub struct StatementGetResponse {
    pub statement: StatementView,
    pub returned_via_supersession: bool,  // true if follow_supersession redirected
}
```

#### Errors

- `STATEMENT_NOT_FOUND` (`0x40`).

### STATEMENT_SUPERSEDE (0x0142)

#### Request

```rust
pub struct StatementSupersedeRequest {
    pub old_statement_id: WireUuid,
    pub new_statement: StatementCreateRequest,  // embedded; the server runs CREATE then links
}
```

Semantics: atomic two-step inside one redb transaction — create the new statement, then link `old.superseded_by = new` and `new.supersedes = old`. `chain_root` computed per [`../02_data_model/07_statement.md`](../02_data_model/07_statement.md). `valid_to` on the old statement is set to `new.extracted_at` (for Fact / Preference kinds).

#### Response

```rust
pub struct StatementSupersedeResponse {
    pub new_statement_id: WireUuid,
    pub chain_root: WireUuid,
    pub version: u32,                  // new statement's version
}
```

#### Errors

- `STATEMENT_NOT_FOUND` — `old_statement_id` missing.
- `INVALID_ARGUMENT` — old is already tombstoned, or kind=`Event` (Events cannot be superseded).
- Any error from the embedded `STATEMENT_CREATE`.

### STATEMENT_TOMBSTONE (0x0143)

#### Request

```rust
pub struct StatementTombstoneRequest {
    pub statement_id: WireUuid,
    pub reason: u8,                    // matches StatementView.tombstone_reason values
    pub reason_message: String,        // ≤ 4 KiB
}
```

#### Response

```rust
pub struct StatementTombstoneResponse {
    pub tombstoned_at_unix_nanos: u64,
}
```

Soft delete. The statement remains queryable via `STATEMENT_HISTORY` and `STATEMENT_GET` for the duration of the configured grace period before hard reclamation (default 7 days, same as memory tombstone grace — see [`../02_data_model/07_statement.md`](../02_data_model/07_statement.md) §"Retract" and [`../02_data_model/02_memory.md`](../02_data_model/02_memory.md) §"Lifecycle").

#### Errors

- `STATEMENT_NOT_FOUND`.
- Already-tombstoned statements return success (idempotent).

### STATEMENT_RETRACT (0x0144)

#### Request

```rust
pub struct StatementRetractRequest {
    pub statement_id: WireUuid,
    pub reason: u8,
    pub reason_message: String,
}
```

Hard delete: tombstone immediately and **zero out** the fields after the grace period. Used for incorrect-extraction or privacy-driven removal. Distinct from `STATEMENT_TOMBSTONE` in that retracted statements are also removed from `STATEMENT_HISTORY` results.

#### Response

```rust
pub struct StatementRetractResponse {
    pub retracted_at_unix_nanos: u64,
    pub will_zero_at_unix_nanos: u64,  // when GC sweep will reclaim
}
```

#### Errors

- `STATEMENT_NOT_FOUND`.
- `Authorization` (substrate) — retraction requires admin permissions per the schema-frames conventions.

### STATEMENT_HISTORY (0x0145)

#### Request

```rust
pub struct StatementHistoryRequest {
    pub anchor_id: WireUuid,           // either StatementId or chain_root
    pub include_tombstoned: bool,
    pub limit: u32,                    // 1..=1000
    pub cursor: Vec<u8>,               // opaque; empty on the first page
}
```

#### Response — streaming, per-item

```rust
pub struct StatementHistoryResponseFrame {
    pub items: Vec<StatementView>,
    pub chain_root: WireUuid,
    pub total_versions: u32,           // full chain length, not the page size
    pub next_cursor: Vec<u8>,          // empty when the chain is exhausted
    pub is_final: bool,
}
```

Returns the chain in `version` order (ascending), a page at a time. Suppresses retracted statements regardless of `include_tombstoned`.

For statement history, statement list and relation list, echo only an opaque
continuation returned for the same request scope and filters. Start with an
empty cursor after a coordinated reset.

Pagination is keyset (seek), keyed on the **immutable `version` number** of the chain — the cursor is the last version returned, and the next page scans strictly past it. Because `version` never mutates, the exhaustive-tiling contract holds: following `next_cursor` to exhaustion yields the union of the chain with each version exactly once, no gap and no duplicate, even when a new version is appended between page fetches. `total_versions` is the full chain length so a client can render progress; a filtered page (`include_tombstoned = false`) may return fewer than `limit` items while `next_cursor` remains non-empty. The cursor is opaque and encodes the `include_tombstoned` toggle; echoing a cursor back with a different toggle is rejected `STALE_CURSOR`, because the resumed page's filtered tiling would otherwise gap or duplicate.

#### Errors

- `STATEMENT_NOT_FOUND` — `anchor_id` doesn't exist.
- `STALE_CURSOR` — the echoed cursor's `include_tombstoned` toggle differs from the request.

### STATEMENT_LIST (0x0146)

Lists statement rows in the effective `(namespace, space)` whose subject is
either a resolved entity ([canonical entity-subject facts](../02_data_model/07_statement.md#canonical-entity-subject-facts))
or literal words (the view's literal flag, bit 2). Each row has a canonical
predicate, an entity or typed scalar object, and at least one checked citation
naming a live memory in scope. Entity- and literal-subject rows follow the same
liveness rule: a row is listed while one cited source memory is active, in
scope and long enough to hold the cited range, and hidden once every cited
source is forgotten
(`crates/brain-metadata/src/statement/list.rs:715-738`,
`StatementMetadata::listed_citations` at
`crates/brain-metadata/src/tables/statement.rs:934-938`). Filing a
literal-subject statement stores the fact's source span as its citation
(`crates/brain-metadata/src/space_derivation/apply_assertions/literal_statement.rs:132-142`).
Listing does not make a literal claim canonical: only entity-subject citations
support, facet, step or link a claim
(`StatementMetadata::canonical_citations` at
`crates/brain-metadata/src/tables/statement.rs:928-932`). Pending and
memory subjects, and occurrence, relationship and generated-question
search documents, occupy no list positions. Use opt-in
[`MEMORY_INSPECT`](05_frame_layouts.md#28-memory_inspect_req-0x28) on the source memory
for bounded samples of cited occurrence and relationship documents and their mention provenance.
The list uses the existing `StatementView.evidence` memory reference projection.

#### Request — `StatementListRequest`

```rust
pub struct StatementListRequest {
    pub subject: WireUuid,             // [0;16] = no filter
    pub predicate: String,             // "" = no filter
    pub kind: u8,                      // 0 = no filter; otherwise matches StatementKindWire
    pub min_confidence: f32,
    pub time_range_start_unix_nanos: u64,
    pub time_range_end_unix_nanos: u64,
    pub only_current: bool,            // true = exclude superseded
    pub include_tombstoned: bool,
    pub limit: u32,                    // 1..=1000
    pub cursor: Vec<u8>,
}
```

Filter semantics:

- `subject != [0;16]` → match `statements_by_subject` index.
- `predicate != ""` → match `statements_by_predicate`.
- `time_range_*`: for Events, matches `event_at`; for Fact / Preference, matches `valid_*` overlap with the range.
- `only_current`: short-circuits to `superseded_by_is_null = true` predicate; equivalent to "current state" queries from [`../02_data_model/07_statement.md`](../02_data_model/07_statement.md).

The server applies list membership and the requested filters before
filling a page, counting rows or advancing the cursor. Skipped rows consume
no result slots. The cursor marks the last returned row when
another matching row exists, and is bound to the effective scope and filter
set. Existing ordering, state, time and access checks apply.

#### Response — `StatementListResponseFrame`

The final frame carries `items: Vec<StatementView>`, `next_cursor: Vec<u8>`,
`cumulative_count: u32` and `is_final: true` with EOS. `cumulative_count`
counts projected rows in this response. A page with no matches succeeds with
empty `items`, an empty `next_cursor` and `cumulative_count: 0`. An empty
cursor marks the end of the list.

#### Errors

- `INVALID_ARGUMENT` — `limit` outside `1..=1000`, malformed or mismatched cursor, malformed predicate or invalid kind byte.
- `ENTITY_NOT_FOUND` — `subject != [0;16]` but no such entity (server short-circuits).
- `PREDICATE_NOT_IN_SCHEMA` — the requested predicate is unknown under an active schema. In schemaless scope an unknown predicate gives an empty page.

Scope and access failures use the existing native
[error envelope](07_error_handling.md).

### Pending subjects on the wire

A statement view with `subject_pending_audit_id != [0;16]` indicates an
unresolved subject. Pending rows are ineligible for subject joins and
`STATEMENT_LIST`. The ambiguity-resolver worker re-scores pending bindings.
Operators can review them through `ADMIN_LIST_MERGE_PROPOSALS` (`0x0170`),
`ADMIN_APPROVE_MERGE` (`0x0171`) and `ADMIN_REJECT_MERGE` (`0x0172`). See
the [ADMIN-gated schemas](09_typed_graph_admin.md#admin-frames).

### Cross-shard / sharding (statements)

`STATEMENT_LIST` enumerates the admitted exact space on its owning shard.
The optional `subject` filter narrows the scan within that space.

## Relation frames

Request/response body schemas for opcodes `0x0150–0x0156` (relation operations). Relation reads describe entity-to-entity edges by one relation identity carrying the relation type, the optional open label, the direction rule and the evidence. See [Relation](../02_data_model/08_relation.md#assertion-projections) for the projection rules.

### Relation opcode index

| Opcode | Name | Section | Status |
|---|---|---|---|
| `0x0150` | `RELATION_CREATE` | "RELATION_CREATE" | implemented |
| `0x0151` | `RELATION_GET` | "RELATION_GET" | implemented |
| `0x0152` | `RELATION_SUPERSEDE` | "RELATION_SUPERSEDE" | implemented |
| `0x0153` | `RELATION_TOMBSTONE` | "RELATION_TOMBSTONE" | implemented |
| `0x0154` | `RELATION_LIST_FROM` | "RELATION_LIST_FROM" | implemented |
| `0x0155` | `RELATION_LIST_TO` | "RELATION_LIST_TO" | implemented |
| `0x0156` | `RELATION_TRAVERSE` | "RELATION_TRAVERSE" | implemented |

Responses live at `0x01D0–0x01D6`.

### Shared relation types

#### Relation qualification

Assertion-derived relation rows carry three CBOR text qualifiers.

| Field | Values |
|---|---|
| `polarity` (`Polarity`) | `positive`, `negative` |
| `modality` (`Modality`) | `actual`, `possible`, `expected`, `intended`, `scheduled`, `desired`, `required`, `permitted`, `counterfactual`, `recommended`, `asked` |
| `recurrence` (`Recurrence`) | `single`, `recurring` |

Relation views and traversal steps carry the qualification of the edge.
A missing qualifier, `null`, or an unknown enum value is invalid on a row
that requires qualification.

#### `RelationPropertiesBlob`

```rust
pub type RelationPropertiesBlob = Vec<u8>;
```

Opaque rkyv-encoded `BTreeMap<String, StatementValueWire>`. Schema enforces the property names and types per relation type — same approach as `EntityAttributes`.

#### `RelationView` — read-side projection

Every relation read — RELATION_LIST_FROM/TO rows, RELATION_GET, traversal
steps and GRAPH_FETCH edges — names a relation by one `RelationIdentity`: its
relation ID, canonical relation type qname, optional `open_label`, whether it
is `symmetric`, and its `evidence`.

A direct open edge has `relation_type: "brain:related_to"` and
`open_label: {text, definition}`. An assertion-projected edge that no
declared relation projection types is typed by the canonical predicate it
states (the predicate its assertion's statement is filed under):
`relation_type: "brain:predicate_<id>"`, the space's relation type for that
predicate, where `<id>` is the predicate's ID (see
[`../03_schema/06_system_schema.md`](../03_schema/06_system_schema.md)). Its
`open_label` carries the predicate sense as `{text, definition}`, plus
`role: {slot, name?}` — the target's participant slot (`object`,
`recipient`, `participant`, `origin`, `destination`, `location` or
`qualifier`) and its name (a qualifier's label, always present for
`qualifier`, or the bound schema role) — and `predicate`, the id of that
canonical predicate. One relation stands for each canonical predicate, role
and entity pair: wordings filed under one predicate share it, and the same
link stated in several memories is one relation evidenced by each.

A `symmetric` relation reads the same from either endpoint: it is listed from
both and traversed either way. A directed relation is listed from
`from_entity` and arrives at `to_entity`. `evidence.count` is the number of
distinct memories behind the relation; `evidence.sources` lists at most 32 of
them in evidence order, each with the assertion of it that projected the
relation when one did.

```rust
pub struct RelationIdentity {
    pub relation_id: WireUuid,
    pub relation_type: String,          // canonical "namespace:name"
    pub open_label: Option<OpenRelationLabel>, // {text, definition, role?, predicate?}
    pub symmetric: bool,
    pub evidence: RelationEvidence,
}

pub struct RelationEvidence {
    pub count: u32,                     // distinct evidencing memories
    pub sources: Vec<RelationSource>,   // ≤ 32
}

pub struct RelationSource {
    pub memory_id: WireMemoryId,        // packed u128, as on ENCODE and MEMORY_INSPECT
    pub assertion_id: Option<AssertionId>, // absent for a directly written relation
}

pub struct RelationView {
    pub identity: RelationIdentity,
    pub chain_root: WireUuid,          // the first version in this relation's supersession chain
    pub polarity: Polarity,
    pub modality: Modality,
    pub recurrence: Recurrence,
    pub from_entity: WireUuid,
    pub to_entity: WireUuid,
    pub from_caption: EntityCaptionWire, // from_entity's name and kind
    pub to_caption: EntityCaptionWire,   // to_entity's name and kind
    pub properties_blob: RelationPropertiesBlob,
    pub extractor_id: u32,
    pub extracted_at_unix_nanos: u64,
    pub confidence: f32,
    pub valid_from_unix_nanos: u64,    // 0 = None
    pub valid_to_unix_nanos: u64,      // 0 = None
    pub version: u32,
    pub superseded_by: WireUuid,       // [0;16] if not superseded
    pub supersedes: WireUuid,          // [0;16] if root of chain
    pub tombstoned: bool,
    pub tombstoned_at_unix_nanos: u64,
}
```

`from_caption` and `to_caption` name the endpoints as the read's own snapshot
saw them, so a reader needs no ENTITY_GET per row. A merged endpoint is named
as its survivor; an endpoint that is gone or outside the read's space has an
empty caption.

```rust
pub struct EntityCaptionWire {
    pub name: Option<String>,          // canonical name; None when no readable mention names it
    pub kind: Option<String>,          // open kind (person, organization, place, thing, a detection label); None when unlabelled
}
```

Relations carry the same `chain_root` / `supersedes` / `superseded_by` triple as statements, so a relation's version chain is walkable in both directions from any member — the same shape, for the same reason.

### RELATION_CREATE (0x0150)

#### Request — `RelationCreateRequest`

```rust
pub struct RelationCreateRequest {
    pub relation_type: String,         // qualified type or open relation surface
    pub definition: Option<String>,    // required for an unmatched relation surface
    pub from_entity: WireUuid,
    pub to_entity: WireUuid,
    pub properties_blob: RelationPropertiesBlob,
    pub evidence: EvidenceRefWire,
    pub extractor_id: u32,             // 0 = user-authored
    pub confidence: f32,
    pub valid_from_unix_nanos: u64,    // 0 = use extracted_at
    pub valid_to_unix_nanos: u64,      // 0 = open-ended
    pub session_id: u64,               // the session this row is attributed to; 0 = default session
}
```

Semantics:

1. Resolve `relation_type` against the active user schema in the calling space.
   A matching declaration takes precedence. An unmatched surface requires a
   `definition` and uses `brain:related_to` without interning a type. The
   relation identity includes an `open_label` map containing `text` (the
   supplied surface) and `definition`. Each field accepts up to 256 UTF-8
   bytes. An open edge is directed: it keeps the supplied endpoint order, is
   listed from `from_entity` and traversed from it, and the same label in the
   other direction is a separate relation. An explicit `brain:related_to`
   without a definition is a symmetric association stored in canonical order.
2. Validate `from_entity` / `to_entity` exist. → `ENTITY_NOT_FOUND`.
3. Validate **type-signature** (schema-declared types only): `from_entity.entity_type` and `to_entity.entity_type` match the relation's declared `from_type` / `to_type`. → `ENTITY_TYPE_MISMATCH`. The generic type accepts either endpoint type.
4. Validate **cardinality**. Only schema-declared types carry an enforceable cardinality contract. For declared `one_to_one` / `one_to_many` / `many_to_one`, the server checks existing edges before inserting; violation → `CardinalityViolation` (0x0065). `brain:related_to` is many-to-many.
5. Allocate `RelationId` (UUIDv7).
6. Write to `relations` + `relations_by_from` + `relations_by_to` indexes inside one redb transaction.
7. Emit `RELATION_CREATED` event.

An authored create stores `polarity = positive`, `modality = actual` and
`recurrence = single`.
`RelationCreateRequest` has no qualification fields.

#### Response — `RelationCreateResponse`

```rust
pub struct RelationCreateResponse {
    pub relation_id: WireUuid,
}
```

#### Errors

- `INVALID_ARGUMENT` for an undeclared relation type without a definition or invalid open label text.
- `ENTITY_NOT_FOUND`, `ENTITY_TYPE_MISMATCH`.
- `CardinalityViolation` (`0x0065`) — write would violate the declared cardinality of a schema-declared relation type.
- `INVALID_ARGUMENT` — malformed `relation_type` qname, malformed `properties_blob`, confidence out of `[0, 1]`.
- `INVALID_ARGUMENT` — `from_entity` equals `to_entity` in an exact space. The server refuses the request before appending it to the WAL and records the refusal in its receipt.

### RELATION_GET (0x0151)

The typed lookup carries these request and response fields.

```rust
pub struct RelationGetRequest {
    pub relation_id: WireUuid,
    pub follow_supersession: bool,
}

pub struct RelationGetResponse {
    pub relation: RelationView,
    pub returned_via_supersession: bool,
}
```

The returned relation carries its qualification, including when
`follow_supersession` selects a different typed row. Read visibility follows
the effective exact-space scope and lifecycle rules for all qualifications.

Errors: substrate `NotFound` (no typed-graph-specific "relation_not_found" code currently — re-uses `MemoryNotFound` per [`./07_error_handling.md`](./07_error_handling.md) Strategy B until that strategy lands).

### RELATION_SUPERSEDE (0x0152)

An open relation replacement uses the stored `brain:related_to` type and the
original endpoint order. Omit `definition`. The replacement inherits the
original open label.


```rust
pub struct RelationSupersedeRequest {
    pub old_relation_id: WireUuid,
    pub new_relation: RelationCreateRequest,   // embedded
}

pub struct RelationSupersedeResponse {
    pub new_relation_id: WireUuid,
    pub version: u32,
}
```

Atomic: create-new + link in one redb txn. Old relation's `valid_to` set to new's `extracted_at`.

### RELATION_TOMBSTONE (0x0153)

```rust
pub struct RelationTombstoneRequest {
    pub relation_id: WireUuid,
    pub reason: String,
}

pub struct RelationTombstoneResponse {
    pub tombstoned_at_unix_nanos: u64,
}
```

Soft delete; behaves like statement tombstone.

### Relation edge filters

Relation lists, `RELATION_TRAVERSE` and `GRAPH_FETCH` select edges with the same filters.

**Validity.** `ValidityFilterWire` is a map tagged by variant:

```rust
pub enum ValidityFilterWire {
    Any,                                            // every edge
    AsOf { at_unix_nanos: u64 },                     // edges valid at this instant
    Window { from_unix_nanos: Option<u64>,           // edges whose validity overlaps
             to_unix_nanos: Option<u64> },           //   [from, to)
}
```

An edge's validity window is `[valid_from, valid_to)` with an absent bound open; a window whose bounds are equal is in force at no instant. RELATION_CREATE and RELATION_SUPERSEDE refuse a stated window with both bounds and `valid_to <= valid_from` as `INVALID_ARGUMENT`; only a displacement records an empty window. An edge with no recorded window holds at every time and passes every filter; an assertion-projected relation carries its statement's window. A `Window` with neither bound, or with `from >= to`, is `INVALID_ARGUMENT`.

**Open label.** A label filter names wording, not a schema type. It matches an edge whose open label has the same stem: the text lowercased with every run of non-alphanumerics folded to `_` (`Moved To`, `moved-to` and `moved to` are one label). A typed edge without an open label never matches a label filter. A blank label, or one over the qname byte cap, is `INVALID_ARGUMENT`.

### RELATION_LIST_FROM (0x0154)

#### Request

```rust
pub struct RelationListFromRequest {
    pub from_entity: WireUuid,
    pub relation_type_filter: String,  // "" = all
    pub label_filter: String,          // "" = all; otherwise one open label
    pub validity: ValidityFilterWire,
    pub include_superseded: bool,
    pub include_tombstoned: bool,
    pub limit: u32,                    // 1..=1000
    pub cursor: Vec<u8>,
}
```

#### Response — `RelationListFromResponseFrame`

The response page carries `items: Vec<RelationView>`, `next_cursor`,
`cumulative_count`, and `is_final`. Each matching row keeps its qualification.
An unfiltered directional list includes matching relations of every
qualification: those the entity is the source of, and the symmetric relations
it takes part in. A relation-type filter selects that type. The label and
validity filters apply inside the keyset walk, so a page holds up to `limit`
matching rows and its cursor resumes after the last row read; the cursor is
bound to every filter and refused under another.

#### Errors

- `ENTITY_NOT_FOUND` — `from_entity` doesn't exist.
- `INVALID_ARGUMENT` — limit / cursor, an empty or unbounded validity window, a blank label.

### RELATION_LIST_TO (0x0155)

`RelationListToResponseFrame` has the same fields as the outgoing response.
The request selects incoming rows by `to_entity` using the reverse index.

### RELATION_TRAVERSE (0x0156)

Graph walk from a starting entity over eligible relations. Default expansion
follows `positive` relations of `actual` modality for either recurrence value,
and `positive` `intended` or `scheduled` relations whose stated start
(`valid_from`) has come by the walk's instant: the `as_of` instant when
`validity` is `AsOf`, else the time of the read. An intended or scheduled event
an extractor dates ("the standup moves to room 4 on Monday") projects its
relations with `valid_from` = the event's resolved start, so they become
walkable once that time passes. A plan with no stated start,
and every other qualified relation, is followed only when
`include_qualified` is true; the walk then follows every relation whatever its
polarity and modality. Every step reports its relation's qualification. The
rule applies in every requested direction and when the request includes
superseded rows.

#### Request

```rust
pub struct RelationTraverseRequest {
    pub start_entity: WireUuid,
    pub relation_types: Vec<String>,   // empty = no relation-type filter
    pub labels: Vec<String>,           // empty = no label filter; else any of these
    pub direction: u8,                 // 0=outgoing, 1=incoming, 2=both
    pub max_depth: u32,                // 1..=5
    pub max_nodes: u32,                // 1..=1000 entities reached besides the start
    pub validity: ValidityFilterWire,  // edges the walk may follow
    pub include_superseded: bool,
    pub include_qualified: bool,       // follow every polarity and modality
}
```

#### Response — `RelationTraverseResponseFrame`

```rust
pub struct RelationTraverseResponseFrame {
    pub paths: Vec<TraversalPathWire>,
    pub nodes: Vec<TraversalNodeWire>, // the start and every entity a path reaches
    pub total_paths: u32,              // == paths.len(); a lower bound when truncated
    pub truncated: bool,               // a bound cut the walk
    pub is_final: bool,
}

pub struct TraversalPathWire {
    pub steps: Vec<TraversalStepWire>,
}

pub struct TraversalStepWire {
    pub identity: RelationIdentity,    // id, type, label, symmetric, evidence
    pub from: WireUuid,                // the entity the walk left
    pub to: WireUuid,                  // the entity the walk reached
    pub direction: StepDirectionWire,  // forward | reverse
    pub polarity: Polarity,
    pub modality: Modality,
    pub recurrence: Recurrence,
    pub depth: u32,                    // 1 = direct neighbour of the start entity
}

pub struct TraversalNodeWire {
    pub entity_id: WireUuid,
    pub name: Option<String>,          // None when no readable mention names it
    pub kind: Option<String>,          // open kind; None without labelled evidence
}
```

The server returns a bounded breadth-first snapshot in one frame. The walk
reaches each entity once, so each path ends at a distinct entity. Steps are
in walk order: a step's `to` is the next step's `from`. `direction` is
`forward` when the walk followed the edge from its stored source to its
stored target and `reverse` when it walked the edge backwards, as an
incoming walk does. A directed relation is followed only from its source on
an outgoing walk and only from its target on an incoming one; a symmetric
relation either way. Each step's `identity` is the relation's
`RelationIdentity`, with its evidence, and carries the step's qualification.
A relation-type filter selects that type; a filter naming only types a
schemaless space does not know reaches nothing.

`truncated` is `true` exactly when a bound cut the walk: `max_nodes`
entities were reached while another was still reachable, or one expansion
read its per-direction row cap (1000) so more edges may exist. `max_depth`
is the question asked and never sets it. `total_paths` counts the paths
returned: exact when `truncated` is `false`, a lower bound otherwise.

#### Errors

- `ENTITY_NOT_FOUND` — `start_entity` missing.
- `INVALID_ARGUMENT` — `max_depth` > 5, `max_nodes` > 1000, more than 256 types or labels, a blank label, an empty or unbounded validity window, unknown relation type in `relation_types` under an active schema.
- `QUERY_TIMEOUT` — wall-time budget exceeded mid-traversal (substrate `Unavailable`).

### Relation-backed graph and trace rows

`GRAPH_FETCH` returns a bounded page from the caller's effective exact
`(namespace, space)`, including when the caller uses `act_as`. A visible
assertion projection has its source assertion and both endpoints in that
same space. A `GraphEdge` with `kind = 0` (`Relation`) carries one of the
following labels and its qualification, even when the edge is ineligible for
default graph expansion.

| Relation label | Identity and origin |
|---|---|
| `RelationIdentity` | The canonical relation type qname, the open label (with role and canonical predicate for a projected edge), `symmetric`, and the evidence: each memory behind the relation with the assertion that projected it, or none for an explicitly authored edge. Each relation is one edge in the direction it reads, also when it is symmetric. |

All relation graph edges carry `polarity`, `modality` and `recurrence`.
Other `GraphEdge` kinds omit the relation label data, origin and qualifiers.
A relation edge with an incomplete label or required origin, or an invalid
qualifier, is malformed. Endpoint IDs keep their native byte-string encoding.

`EnrichedRelation` in recall graph enrichment and relation-backed rows in
traced graph and evidence views preserve the same qualification. This
includes `EncodeGraphEdge` when its kind is `relation` and relationship
evidence rows such as `InspectRelationshipDocument`. Trace scope, evidence
visibility and result bounds still apply.

### Cardinality enforcement on the wire

Relation type declarations carry cardinality rules:

| Cardinality | Server check on CREATE | On SUPERSEDE |
|---|---|---|
| `one_to_one` | reject if either endpoint already has an active relation of this type | reject if new endpoints already have one |
| `one_to_many` (default) | reject if `from_entity` already has an active relation of this type | reject if new `from_entity` already has one |
| `many_to_one` | reject if `to_entity` already has an active relation of this type | symmetric |
| `many_to_many` | no check | no check |

Errors → `CardinalityViolation` (`0x0065`). `ErrorDetails.expected` carries the declared cardinality string; `ErrorDetails.actual` is empty. Cardinality is enforced only on schema-declared relation types; implicit (open-vocabulary) types are always `many_to_many` and never trigger this error.
