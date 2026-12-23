# 02.02 Memory

> **TL;DR.** The Memory record (Brain's central entity), its identifier formats (MemoryId, SpaceId, SessionId, RequestId, ShardId), its three kinds (Episodic / Semantic / Consolidated), and its lifecycle (Active → Tombstoned → Reclaimed). One consolidated chapter for everything about an individual Memory.

The **memory** is Brain's central entity. Every operation is in service of creating, recalling, modifying, or removing memories. This file specifies what a memory *is*, how it is identified, what kinds exist, and how it moves through its lifecycle.

## 1. Conceptual definition

A memory is a single piece of agent-observed or agent-derived content, stored with enough metadata to be retrievable by similarity, by reference, or by traversal of its relationships.

The metaphor: a memory is what an agent would call to mind. Brain stores enough that recall is meaningful — not just the content, but its session, importance, time, relationships, and history.

## 2. The Memory record

A memory has the following logical fields. The on-disk and on-wire encodings are spec'd elsewhere; this is the conceptual record.

```rust
struct Memory {
    // Identity (owner scope)
    id: MemoryId,               // 16 bytes; opaque to clients
    namespace_id: NamespaceId,  // 4 bytes; owning tenant. 0 = reserved `brain` system namespace
    space_id: SpaceId,          // 16 bytes; derived UUIDv5 (see §7.2)

    // Core content
    text: String,               // Source utterance
    vector: [f32; 384],         // L2-normalized embedding; internal
    source_context: Option<SourceContext>,

    // Classification
    kind: MemoryKind,           // Episodic | Semantic | Consolidated
    session_id: SessionId,      // 8 bytes; space-scoped

    // Lifecycle
    state: LifecycleState,      // Active | Tombstoned | Reclaimed
    ingested_at: u64,           // unix_nanoseconds; Brain acceptance time
    updated_at: u64,            // unix_nanoseconds
    forgot_at: Option<u64>,     // None until forgotten

    // Salience
    salience: f32,              // [0.0, 1.0]
    last_accessed_at: u64,      // unix_nanoseconds; updated on RECALL hit
    access_count: u32,          // hit counter; saturating

    // Provenance
    embedding_model_fp: [u8; 16],   // Model fingerprint
    source_request_id: RequestId,   // The request that created it

    // Relations (logical; physical storage may differ)
    edges: Vec<EdgeId>,         // Outgoing edges
}
```

The fields are detailed in subsequent sections of this spec. This file describes the entity as a whole and its core invariants.

**Owner scope (`namespace_id` + `space_id`).** Every memory is owned by exactly one `(namespace, space)` tenant pair. `namespace_id` is the outer wall (the company-level tenant); `space_id` is the inner wall (the app). Both are stamped by the writer from the authenticated connection's scope — a row can never be built without naming its owner. This owner namespace is **distinct** from the qname namespace of any *type* the memory's downstream typed-graph rows reference (a memory owned by `acme` may drive statements about entities declared as `acme:Person`). The reserved `brain` system namespace (`NamespaceId::SYSTEM`, id `0`) owns only seeded system rows; it is read-only to users and is **never** a valid owner of user-written data.

### Source context and time

`ENCODE` and `ENCODE_VECTOR_DIRECT` accept optional `source_context`. Its fields are
`created_at`, `creator`, `submitter`, `audience`, `source`, `attachments`,
`lang`, `region` and `segments`. `creator` produced the content and
`submitter` delivered it. `audience` contains `{agent, primary}` entries.
Only an unambiguous primary addressee can ground a primary audience
citation. `source` identifies the original item by ID or title and can
identify its container through `part_of`. Attachments carry `text` and
`media_type` separately from the utterance. `lang` describes its language,
and `region` can establish the hemisphere for seasonal arithmetic. The
server seals source context under the memory's payload key and carries it
through recovery.

- **Source `created_at`** records when the content was produced, with its
  source precision and optional zone. A wall clock without a known offset
  stays civil. An explicit Unix instant retains its absolute basis. A
  segment can supply its own `created_at` and `creator` over a cited span.
  Agreement among covering segment times supplies the segment time.
  Conflicting covering times leave the reference unresolved.
  With no covering segment time the memory's source creation time applies,
  if supplied.
- **Brain `ingested_at`** is the mandatory audit and timeline stamp in Unix
  nanoseconds, assigned when Brain accepts the write and preserved through
  replay. Missing source time remains absent: `ingested_at` never becomes the
  memory's `created_at`. It is the reference time for a citation that no source
  time covers, so relative expressions in a memory without a said-at still
  resolve. The extraction clock never supplies a reference or assertion time.
- **Assertion `time`** describes when one fact happens or holds. An event
  can fall within an interval, and a state can hold over an interval. Each
  assertion can have its own time with precision, zone, approximation and
  source citation. Open and unknown bounds are distinct.

Every derivation has a reference time for each citation: the said-at (the
covering segment's `created_at`, else the memory's `created_at`), else the
memory's `ingested_at`. Compose receives the memory-wide reference as
`created_at` with `created_at_basis` `said_at` or `ingested_at`, and each
segment's own `created_at`. A relative-time proposal such as “yesterday” or
“last month” resolves against that reference. The stored time retains the
cited expression and any normalized value, with `anchor` null, and its
`explanation.reference` records `said_at` or `ingested_at`. When the time
remains unresolved, `value` is null. Re-derivation and replay read the
recorded `ingested_at`, so they resolve to the same values.

An assertion-relative proposal such as “ten minutes after the backup”
references another assertion. Its stored `TimeAnchor` carries the target's
scoped assertion ID (memory, derivation generation and ordinal), the relation
and any offset. The target must be a different assertion in the same memory
derivation.

See the [native source context layout](../04_wire_protocol/05_frame_layouts.md#11-source-context).

### Canonical assertions

An assertion is one n-ary fact or unstructured fragment derived from one
memory revision under a pinned active schema. `text` is a self-contained
restatement used as a retrieval key. `span` is the nonempty, half-open UTF-8
byte range that cites the original utterance. The utterance stays in the
memory's `text`. Links and projection rows carry the scoped assertion ID
of the source memory, derivation generation and assertion ordinal. The
assertion's schema generation identifies the vocabulary used for admission.

The envelope carries the identity, `text`, `span`, `kind` (`event` or
`state`), optional `predicate`, `roles`, `circumstances`, `polarity`,
`modality`, `recurrence`, optional `property`, ordered `attribution`,
`links`, `nested` and `fallback`. `property` names the property of the
subject whose value the object states — its normalized name (lowercased,
whitespace runs collapsed) and `values`, `one` when the subject holds a single
value of it at a time or `many` when values accumulate — and only an
assertion with a predicate carries it. A predicate records `base_form`, `definition`, optional cited
`text` and `span`, `lang`, `resolution` and `symmetric` — whether the relation
holds the same with its two participants swapped ("friend", "married to"), as
the composer reads the sense; the association sense `related_to` is symmetric.
An open predicate keeps its source-language sense. A declared predicate binds to the active schema's
predicate ID and role shapes. Admission obtains entity evidence and
declared vocabulary from the active schema. A value without grounded
entity identity can remain a literal with a recorded downgrade.

| Role | Meaning and allowed values |
|---|---|
| `subject` | Acting or described referent, as entity, literal or assertion. |
| `object` | Affected referent or value, as entity, literal, quantity or assertion. |
| `recipient` | Recipient or beneficiary, as entity or literal. |
| `participant` | Additional participant, as entity or literal. |
| `content` | At most one literal or assertion describing communicated or embedded content, optionally marked `whether` or `which(slot)`. |
| `origin` | At most one source or prior value, as entity, literal or quantity. |
| `destination` | At most one target or resulting value, as entity, literal or quantity. |
| `qualifiers` | Labelled values with no assigned structural slot. Each entry carries `label` and `value`. |
| `about` | Cited entity referenced by an unstructured assertion. |

| Circumstance | Meaning and allowed values |
|---|---|
| `location` | Physical or logical place, as entity or literal. |
| `time` | At most one typed time value. The expression's `text` and `span` cite the utterance. The value retains EDTF (or an ISO 8601 time of day such as `T09:30` for a clock time stated without a date, whose bounds stay unresolved), `precision`, `zone`, `approximate` and an optional assertion `anchor` with a relation and optional offset. Write-time facts also retain the precision label, the source of the temporal anchor and the reference basis (`said_at` or `ingested_at`) in `explanation`. `UnknownWithinRange` marks a fact bounded by a time interval. A repeating time also carries `rule`, a canonical RFC 5545 recurrence rule (`FREQ=MONTHLY;BYDAY=1MO`); its value is then never one calendar day, only empty, a time of day, a month or year, or the period the rule holds over. |
| `reason` | Cause or purpose, as a literal or assertion with an optional `purpose` flag. |
| `manner` | Means or manner, as literal text. |
| `condition` | When the proposition applies, as a literal or assertion. |
| `quantity` | Exact decimal `value` or inclusive `range`, unit `text` and optional `code`, `property`, optional entity or role `of`, `approximate`, optional `subset_of`, `inferred`, `derived`, and optional component spans for `value`, `unit` and `of`. `subset_of` identifies an assertion and a zero-based quantity position. `inferred` marks a value implied by the source, and `derived` marks one computed from cited values. |

Each filler retains a citation: a source span, creator, primary audience or
inferred provenance. The active schema may specialize each role's name,
value kinds and cardinality within the fixed structural constraints.

`polarity` (`positive` or `negative`) applies to the qualified proposition.
`modality` is one of `actual`, `possible`, `expected`, `intended`,
`scheduled`, `recommended`, `desired`, `required`, `permitted`, `counterfactual` and
`asked`. `asked` marks a proposition the source asks about and does not state; the
composer labels it from the meaning, never from punctuation, and it is stored and
read back like any other modality.
Conditions and recurrence are independent. `recurrence` is `single` or
`recurring`. `nested` marks a proposition the source does not assert on its
own and keeps it distinguishable from the assertion framing it: another
assertion's content (what is said, believed, wanted or asked) or condition,
and a reason given inside nested content. Being a link target does not nest
an assertion; a fact the source states keeps its own assertion when another
assertion gives it as a reason. Content a positive `actual` assertion commits
to is not nested: an agreement, decision, promise, order or granted permission
asserts its content with that content's commitment modality (`intended`,
`scheduled`, `required` or `permitted`), so it projects like any other
assertion of that modality. Content with any other modality (reported as
`actual`, `expected`, `possible`, `desired`, `recommended`, `counterfactual`)
and content of a nested, negative or non-`actual` parent stays nested.

A fact whose whole quote lies inside one quoted argument of another fact and
has no wording of its own (a possessive, compound, modifier or appositive
joining two named referents) states no relation: it is an `open` association
whose predicate is `related_to` ("be associated in a way the source does not
state", language `und`, no text or span) and carries no `property`, whatever
relation the composer proposed. A relational noun ("her friend Tom", "Acme's
CEO Dana Ruiz") is wording of the fact's own and keeps its stated sense.

The attribution chain runs from the claim's origin toward the source
creator. Each step has an `agent` (entity, literal, creator, audience,
source or segment creator), `basis` (`stated`, `observed`, `reported`, `recorded` or
`inferred`) and an optional citation `span`. Each link has a kind and a
scoped assertion target. `corrects` identifies a claim being corrected,
`exception_to` qualifies the target's applicability, `instead_of` records
a substitution, `part_of` identifies the containing fact, and `supports`
points to a claim for which the current assertion supplies evidence.

Admission preserves source-cited text at all three fallback levels.

1. `declared` binds the predicate and the appropriate structural roles to
   declarations in the active schema.
2. `open` preserves the predicate sense and full structural shape. Text,
   slots and cited entities remain queryable, including through generic
   relation projections.
3. `unstructured` has no predicate. It keeps cited literal `content`, can
   reference entities through `about`, and may carry source `created_at`.
   It remains searchable by text and by the available entities and source
   time.

A grounded entity can have a resolved spelling supported by a cited
referent. The entity's existing alias mention records the source memory and
cited span with resolved provenance. The entity's spelling limit applies, and
a spelling that already resolves to another entity in the space enters
entity review. A normalized spelling already recorded for the same entity
reuses its mention row.

Compose refusals and field repair diagnostics carry a bounded path rooted at
the zero-based fact index in that compose response. The same field may appear
in more than one repair diagnostic. The assertion-set WAL stores those paths
with the settled receipt.

The owner publishes a complete assertion set, its stage receipts and its
projections together. Each candidate is accounted for by an admitted row
or a typed disposition. On schema re-derivation, reads keep the last complete
set until the owner atomically publishes its replacement. Forget and
supersession apply the same owner scope to assertions and projections.

## 3. Storage size

A typical memory's storage footprint:

| Component | Size |
|---|---|
| Sealed redb vector (1024 × `f32` before sealing) | 4096 bytes + sealing overhead |
| `slot_metadata` (flags, version, padding) | 64 bytes |
| **Arena slot total (metadata only)** | **64 bytes** |
| `text` | varies; typical 100–2000 bytes |
| Metadata in redb (excl. text and edges) | ~150 bytes |
| Edge entries (avg 5 edges × ~30 bytes) | ~150 bytes |
| HNSW graph entries (avg ~16 edges × 8 bytes) | ~130 bytes |
| **Total per memory (typical)** | **~2.2 KB** |

This is the all-in cost: arena + metadata + edges + index. For 1M memories, ~2.2 GiB on disk.

## 4. The vector

Every memory has exactly one vector. The vector is:

- **Dimensionality:** 384 (set by the embedding model).
- **Element type:** `f32`.
- **Normalization:** unit L2 norm; cosine similarity reduces to dot product.
- **Production:** by the embedding layer from the memory's text.
- **Internal:** clients send text, not vectors. A caller that has already embedded its content can hand Brain the vector directly via `ENCODE_VECTOR_DIRECT`, but that is the exception; the ordinary path is text in, vectors hidden.

**INVARIANT:** Every memory's vector is the embedding of its text under the embedding model identified by the memory's `embedding_model_fp`. If the embedding model changes, the memory's vector becomes stale until re-embedded.

## 5. The text

The text is the human-readable content the agent encoded. It is:

- **Encoding:** UTF-8.
- **Length:** unbounded (subject to a server-side cap, default 1 MiB).
- **Content:** the utterance alone. Source metadata belongs in `source_context`.
- **Persisted:** the utterance is stored verbatim and supplies embedding input,
  keyword input and visible `RECALL` text. All assertion citations use
  half-open UTF-8 byte ranges within the utterance.

The text and the vector are separate rows. Both have their durable home in the metadata store ([10. Metadata + Graph Store](../10_metadata/00_purpose.md) §3): the text in the texts table, the vector in the memory-vectors table as a flat little-endian `f32` run. Very large texts spill to a separate text blob store. The arena holds 64-byte slot metadata only and has no plaintext or ciphertext vector copy — see §13.

## 6. Identity (overview)

A memory has these identity fields:

- **`id` (`MemoryId`)** — the opaque, public identifier. 16 bytes. Used in all client-facing operations. Encodes shard, slot, and version (§7 below).
- **`namespace_id` (`NamespaceId`)** — the owning tenant. 4 bytes. The outer half of the `(namespace, space)` owner scope; `0` is the reserved `brain` system namespace.
- **`space_id` (`SpaceId`)** — the owning agent. 16 bytes, a UUIDv5 derived from the caller's space string under its namespace (§7.2). The inner half of the owner scope; determines which shard the memory lives in.

**INVARIANT:** A memory's `space_id` is immutable for the memory's lifetime. To "move" a memory between spaces, encode a new memory under the destination space's id and forget the original.

**INVARIANT:** A memory's `id` is unique within the cluster — no two memories ever share an id, even if one has been forgotten and reclaimed. Slot ids come from a per-shard monotonic counter and are retired rather than recycled, and the version field in the id discriminates occupants independently of that.

## 7. Identifier formats

Brain uses several identifier types, each with specific format and stability properties.

| Identifier | Size | Format | Scope | Stability |
|---|---|---|---|---|
| `MemoryId` | 16 bytes | Encoded shard + slot + version + reserved | Cluster | Stable until forgotten + reclaimed |
| `NamespaceId` | 4 bytes | Server-interned u32 | Cluster | Permanent (`0` = reserved `brain` system namespace) |
| `SpaceId` | 16 bytes | UUIDv5 derived from `(namespace, space_string)` | Cluster | Permanent |
| `SessionId` | 8 bytes | Client-chosen u64 | Per-space | Permanent within space |
| `RequestId` | 16 bytes | Client-supplied UUIDv7 | Per-agent within idempotency horizon | Bounded TTL |
| `ShardId` (storage) | 16 bytes | UUIDv7 | Cluster | Permanent |
| `ShardId` (runtime) | 2 bytes | u16, mapping table → storage UUID | Cluster | Subject to remapping during cluster ops |

### 7.1 MemoryId

The public identifier of a memory.

```
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|         shard_id (16)         |        slot_id (high 16)      |
+---------------------------------------------------------------+
|                  slot_id (low 32)                             |
+---------------------------------------------------------------+
|                       version (32)                            |
+---------------------------------------------------------------+
|                       reserved (32)                           |
+---------------------------------------------------------------+
```

Total: 128 bits = 16 bytes.

- `shard_id` (16 bits) — the runtime shard identifier (§7.6 below).
- `slot_id` (48 bits) — the slot within the shard's arena.
- `version` (32 bits) — distinguishes successive occupants of one slot id, so a stale handle mismatches rather than resolving to whatever sits there now.
- `reserved` (32 bits) — must be zero; reserved for future use.

**Properties:**

- **Opaque to clients.** Clients treat `MemoryId` as an opaque 16-byte handle. They MUST NOT attempt to extract or interpret subfields.
- **Endianness:** big-endian for the on-the-wire and on-disk representations. The memory representation in Rust is `[u8; 16]`.
- **Equality:** byte-for-byte equality.
- **Ordering:** byte lexicographic ordering. (Note: this is *not* a meaningful ordering for memories — sorting by `MemoryId` produces an arbitrary order, not a temporal one.)

**Stability:** a `MemoryId` is stable from creation until the memory is forgotten *and* reclaimed. After that it resolves to nothing: reclamation deletes the row, and a slot id is never handed to a second memory, so no later occupant can inherit the handle.

**INVARIANT:** A `MemoryId` that previously identified memory M never identifies a different memory. Two mechanisms hold this, and either alone would suffice. Slot ids are minted from a per-shard monotonic counter that only ever advances, so no two memories are issued the same slot id. And the `version` field discriminates occupants of a slot id independently of that, so a handle carrying a stale version mismatches rather than resolving to whatever sits at the slot now.

That redundancy is deliberate. The monotonic counter is what makes stale handles harmless today; the version field is what keeps them harmless if slot ids ever become a reusable resource.

**The zero MemoryId.** The all-zero `MemoryId` (16 bytes of zero) is reserved as the "null" value. It MUST NOT be returned by any operation; clients MAY use it as a sentinel for "no memory".

### 7.2 SpaceId

The identifier for a space. 16 bytes, and **derived, not minted**:

```
SpaceId = UUIDv5( UUIDv5(BRAIN_ROOT_NAMESPACE_UUID, namespace), space_string )
```

A client names a space with a structured string; Brain folds the namespace into the seed and hashes the pair. Three consequences follow from the shape:

- **Namespace isolation holds at the id level**, not only at the row-scope prefix. The same space string under two namespaces resolves to two disjoint ids, so a request from a foreign namespace cannot reach another tenant's space even by naming it exactly.
- **The derivation is frozen.** Changing the root seed or the folding scheme re-keys every space in every deployment, so it is pinned by a golden test.
- **It is non-invertible.** The original space string survives only in the `spaces` registry row, which is why `SPACE_LIST` echoes the string rather than the derived id.

**Properties:**

- **Permanent.** A memory's `SpaceId` never changes.
- **Deterministic.** The same `(namespace, space_string)` always yields the same id, so a client needs no round trip and keeps no handle.
- **Not time-ordered.** A v5 UUID carries no timestamp, so `SpaceId` order is arbitrary. An index keyed on it clusters by hash, not by creation time.

**Do not confuse this with the control plane's space id.** The hosted control plane keys its own records on a UUIDv7 for the same space; that id is the control plane's and must never be used as, or compared against, Brain's derived id.

**The zero SpaceId.** A write's scope is the pair `(namespace_id, space_id)`, and the all-zero space id is byte-identical in every namespace — so it can never be the half that separates tenants. It is therefore reserved rather than a client-reachable value: the admin key mint refuses it, no API key may be bound to it, and no authenticated write lands under it. What carries `SpaceId::NIL` is background work and an unauthenticated connection. Note that the reason is the mint's refusal, not the derivation: a space id alone does not distinguish a foreign namespace, which is why every ownership check compares both halves.

### 7.3 SessionId

A logical scope within a space's memory. A 64-bit unsigned integer.

**Properties:**

- **Space-scoped.** Two different spaces can both have `session_id = 1`; they are unrelated, and neither is resolved through any global table.
- **Client-chosen and opaque.** Brain does not allocate it, does not intern it, maintains no name-to-id map, and never parses it for structure. `SESSION_CREATE` takes the id from the request rather than issuing one.
- **Created by being written to.** `ENCODE` upserts a registry row for whatever id the write carries, in the memory's own transaction. There is no pre-registration step and no capacity limit: the id space is the full `u64`, with no counter to exhaust.

A session has no server-side name at all. `title` is optional display metadata on the registry row, capped at 256 bytes, and nothing resolves through it.

**The default session.** `session_id = 0` is the default session, present implicitly for every space — no row needs to exist for it to be writable. Memories encoded without an explicit session land there, and `SESSION_DELETE` on id `0` is refused, because the default is where un-sessioned writes go.

The full contract, including deletion as a cascade, is in [`03_sessions.md`](03_sessions.md).

### 7.4 RequestId

The client-supplied idempotency token for `ENCODE` and `FORGET`. [UUIDv7](https://datatracker.ietf.org/doc/rfc9562/), 16 bytes. Recommended but not strictly enforced; any 16 bytes are accepted.

**Properties:**

- **Agent-scoped.** Idempotency is checked within a single space's namespace.
- **Bounded TTL.** Stored in the idempotency table for a configurable window (default: **24 hours**). After the TTL, the same `RequestId` may be treated as a new operation.
- **Single-use semantically.** Within the TTL, a duplicate `RequestId` results in the original operation's response being replayed. Different operations submitted with the same `RequestId` is an error.

**Why UUIDv7.** UUIDv7's time-ordering helps the idempotency table — old entries are toward the front of the time-ordered keyspace and easy to expire in batch. Other UUID versions or random tokens work but lose this property. The protocol accepts any 16 bytes; UUIDv7 is the recommendation.

### 7.5 ShardId — two senses

The shard identifier has two senses depending on context. Confusing them is a frequent source of bugs.

**Storage shard ID.** The persistent identifier of a shard, used in:

- Storage filesystem paths: `data/<storage_shard_uuid>/arena.bin`.
- Backup and snapshot metadata.
- Cluster control plane records.

Format: UUIDv7, 16 bytes. **Permanent.** A shard's storage UUID is set when the shard is created and never changes. Even when the shard is moved between nodes, its storage UUID stays the same.

Brain ships single-node. A multi-shard cluster, and the control plane that would renumber shards across one, are **not shipped** — the runtime-to-storage mapping, the epoch generation and the historical-mapping resolution described in the rest of this section are the design for one, not behaviour a deployment exhibits. In a shipped deployment the mapping is fixed for the life of the data directory, and a `MemoryId`'s shard field resolves the same way forever.

**Runtime shard ID.** The compact identifier of a shard, used in:

- The high 16 bits of every `MemoryId`.
- Routing tables.
- Wire-format frames.

Format: 16-bit unsigned integer. **Subject to remapping.** Up to 65,535 shards per cluster (id 0 reserved). The mapping from runtime id → storage UUID is maintained by the cluster control plane.

**The mapping.** A control-plane table:

```
runtime_shard_id | storage_shard_uuid                        | epoch
-----------------+-------------------------------------------+-------
1                | 0190a8e1-0001-7000-8000-000000000001      | 5
2                | 0190a8e1-0001-7000-8000-000000000002      | 5
...
```

The `epoch` field tracks generation; a node sees the table as of some epoch and refuses to operate on later versions until it refreshes. Specified in [16. Sharding + Clustering](../16_sharding/00_purpose.md).

**Why two senses.** The runtime id is small (16 bits) so MemoryIds fit in 16 bytes. The storage UUID is permanent so backups and disaster recovery aren't broken by cluster reorganization.

Mapping between them is a control-plane concern. Clients see only `MemoryId` (which embeds the runtime id at the time the memory was created) and `SpaceId` (from which routing computes the runtime id). They never see the storage UUID directly.

**Implication for stale MemoryIds.** A `MemoryId` was created when its memory's shard had runtime id S. If the shard is later renumbered (due to cluster reorganization), the `MemoryId` still encodes S in its high 16 bits — but S now maps to a different storage UUID.

Resolution: the cluster control plane records the *historical* mapping. A `MemoryId` created at epoch E uses the runtime → storage mapping in effect at epoch E. The router resolves it using the historical mapping, not just the current one.

This is rare in practice (cluster reorganization is infrequent), but the mechanism exists to avoid breaking client-cached `MemoryId`s.

### 7.6 Identifier collisions


By construction, no two memories share a `MemoryId`. The combination of (shard_id, slot_id, version) is unique within the shard, and shard_id is unique within the cluster.

`RequestId` and the storage shard UUID are UUIDv7: collision probability is ~1 in 2^62 within a millisecond, vanishingly small in practice. `SpaceId` is derived rather than random, so two spaces collide only if their `(namespace, space_string)` pairs collide under UUIDv5 — and two identical pairs are, by design, the same space.

Runtime shard id is bounded at 65,535 shards per cluster. This is a soft cap; if you need more, add a separate cluster.

### 7.7 Wire and storage representations

| Identifier | Wire (bytes, big-endian) | Storage (bytes, native) |
|---|---|---|
| `MemoryId` | 16, fixed | 16, fixed |
| `NamespaceId` | 4, fixed | 4, fixed (host endianness) |
| `SpaceId` | 16, fixed | 16, fixed |
| `SessionId` | 8, fixed | 8, fixed (host endianness) |
| `RequestId` | 16, fixed | 16, fixed |
| `ShardId` (storage) | 16, fixed | 16, fixed |
| `ShardId` (runtime) | 2, fixed | 2, fixed (host endianness) |

The wire formats use big-endian byte order. Storage uses host byte order and restore requires the same architecture.

### 7.8 Inspect assertion pages

Traced native [`MEMORY_INSPECT`](../04_wire_protocol/05_frame_layouts.md#63-memory_inspect_resp-0xa8)
returns the memory's published assertions in ordinal order and pages the
row collections from the sealed derivation receipt. Each page carries the
collection total and a continuation when more rows remain. The continuation
is scoped to the memory and its published derivation. A new publication or
source revision requires a fresh inspection. Live-join occurrence,
relationship and posting diagnostics are bounded samples.

## 8. Provenance

Two fields track where a memory came from:

- **`embedding_model_fp`** — fingerprint of the model that produced the vector. 16 bytes (BLAKE3-derived). Used to detect cross-model query attempts.
- **`source_request_id`** — the `request_id` from the `ENCODE` operation that created the memory. Lets clients trace from a write back to the resulting memory id.

**INVARIANT:** A memory's `embedding_model_fp` is set at encode time and is immutable for the lifetime of the memory. If the model changes, the memory must be re-embedded (which produces a new vector but preserves the memory's id and other metadata).

## 9. Salience

A single number in [0, 1]. The full model — initial computation, update on access, decay over time, normalization — is in [`04_salience.md`](04_salience.md).

The high-level summary: every memory starts at 0.5; a cycle in which it was read raises it by ten percent; age lowers it along a half-life curve set by its **kind**, not by its salience. It rests at a floor of 0.05 and is never removed by decay.

## 10. Session

Every memory belongs to exactly one session. The `session_id` field names a session as defined in [`03_sessions.md`](03_sessions.md). Sessions are space-scoped — `session_id` 1 in space A is unrelated to `session_id` 1 in space B, and neither is resolved through any global table.

The default session (`session_id = 0`) is implicitly present for every space. Memories without an explicit session belong to the default.

**INVARIANT:** A memory's `session_id` is fixed at encode. To correct the session, re-encode under the right id and forget the original.

## 11. Memory kinds

Three kinds: `Episodic`, `Semantic`, `Consolidated`. The kind influences how the memory is treated by salience, decay, ranking, and the consolidation worker.

The trichotomy comes from the cognitive-science distinction between [episodic and semantic memory](https://en.wikipedia.org/wiki/Explicit_memory) (Tulving 1972). Brain adds a third kind, `Consolidated`, to represent memories explicitly produced by the consolidation worker — distinct from both raw episodes and pure abstract knowledge.

```rust
enum MemoryKind {
    Episodic = 0,
    Semantic = 1,
    Consolidated = 2,
}
```

Numeric values are stable; persistence uses the integer encoding.

### 11.1 Episodic

A specific event, observation, or experience. Tied to time and (often) place.

**Examples:**

- "User said 'I prefer dark mode' at 14:32 today."
- "Email from Alice arrived at 09:15 mentioning the budget."
- "I (the agent) decided to break up the task into three steps after seeing the failed attempt."
- "The deployment script returned exit code 137."

Each is a single, time-bound observation.

`Episodic` is the **default** kind for `ENCODE`. Most agent observations are episodic; the agent is observing a stream of events and recording them.

**Salience treatment:**

- **Initial salience** — 0.5, the same flat starting value every kind gets ([`04_salience.md`](04_salience.md) §3).
- **Decay** — half-life 30 days, the shortest of the three. Episodic memories fade fastest as they age.

**Consolidation candidate.** Episodic memories are the *input* to consolidation: the worker clusters related ones and writes a `Consolidated` memory linked to each by a `DERIVED_FROM` edge. The sources are **never** removed. Consolidation reads source rows and skips those already tombstoned; it never reads their salience and never tombstones one. A memory leaves only by an explicit `FORGET`.

### 11.2 Semantic

Stable knowledge that's not tied to a specific event.

**Examples:**

- "The user prefers dark mode." (a stable fact, not the specific moment of stating it)
- "Budget approval requires CFO sign-off." (a rule, not a specific approval event)
- "Python uses reference counting plus a generational GC." (general knowledge)

Each is an abstract claim, not tied to a specific observation moment.

**Creation.** A semantic memory is created exactly one way: the agent encodes a memory with `kind = Semantic`, marking it as a stable claim.

There is **no promotion of any kind**. No worker reclassifies a memory, from episodic or from consolidated, on salience or on anything else. A memory's kind is what the writer declared.

**Salience treatment:**

- **Initial salience** — 0.5, as for every kind.
- **Decay** — half-life 365 days, the longest of the three. Semantic memories fade slowly.

Semantic memories are *not* consolidation candidates as input. They are the abstraction layer above what consolidation produces.

### 11.3 Consolidated

A summary or pattern derived from multiple episodic memories by the consolidation worker.

**Examples:**

- "User prefers dark interfaces" (derived from many episodic observations of dark-mode-related interactions).
- "Deployments often fail on Friday afternoons" (derived from a pattern in deployment-event memories).
- "The customer support team escalates X-class issues to engineering" (derived from observations of escalation events).

Each captures a pattern Brain noticed across multiple episodic memories.

**Creation.** `Consolidated` memories are created exclusively by the consolidation worker. Agents do **not** explicitly create consolidated memories — the agent encoding a summary directly should mark it as `Semantic`, not `Consolidated`. The `Consolidated` kind is reserved for Brain's automated outputs.

**The default deployment produces none.** The consolidation worker needs a summarizer backend, and the shipped image sets `[summarizer] backend = "disabled"`; a backend requires a build with the `summarizer-llm` or `summarizer-ollama` feature. A default deployment therefore holds no `Consolidated` memory, and the kind's decay profile and `DERIVED_FROM` provenance describe a path nothing walks until an operator builds for it.

Each `Consolidated` memory has `DERIVED_FROM` edges pointing to its source episodic memories, providing provenance. It inherits the latest said-at among its sources as its own `source_context.created_at` (no other source-context field); when no source states one, it has no said-at and its reference time is its ingestion time.

**Restatement only.** A consolidated memory restates its sources' claims and never decides one. A statement it derives that matches a statement its sources projected (same subject, predicate, kind, polarity, and a value that is equal or, for text, reads the same letters and digits in order) becomes evidence for that statement, which keeps its own value, validity and standing. A relation it derives joins a current source relation with the same type, endpoints and qualification. Anything else it derives projects no statement and no relation, so a summary never supersedes or contests a source value; supersession is decided among the source claims alone. Its assertions, documents and questions are stored and searched as for any memory.

**Salience treatment:**

- **Initial salience** — 0.5, as for every kind.
- **Decay** — half-life 90 days, between episodic and semantic.

**No promotion.** A consolidated memory stays consolidated however often it is read. Nothing watches its salience for a reclassification threshold.

### 11.4 Kind transitions

**A memory's kind does not change.** No transition is reachable.

A memory's kind cannot be reclassified through the wire protocol or the HTTP admin listener. There is no salience-driven promotion path, and no worker rewrites a `kind` byte.

The one thing that happens across kinds is not a transition at all: the consolidation worker leaves each episodic memory episodic and writes a *new* `Consolidated` memory carrying a `DERIVED_FROM` edge to each source.

If reclassification is ever exposed, the shapes that would make sense are episodic to semantic and consolidated to semantic. The reverse directions would not: semantic knowledge degrading to a single episodic event is not a coherent operation, and a consolidated pattern becoming an event is similarly nonsense.

### 11.5 Effect on operations

**RECALL ranking.** Different kinds rank differently when other factors are equal:

- For "What did the user say?" — episodic memories rank higher (recent specific events).
- For "What does the user prefer?" — semantic memories rank higher (stable knowledge).
- For "What patterns has the user shown?" — consolidated memories rank higher.

Brain doesn't auto-detect the question type; the agent's filter parameter (or the planner's heuristics) selects which kind(s) to weight.

**PLAN.** Planning generally prefers semantic and consolidated memories as world-model facts; episodic memories are evidence but typically not the planning state.

**REASON.** Reasoning uses all three kinds: episodic memories as evidence, semantic memories as rules, consolidated memories as patterns.

**FORGET.** Forgetting works the same on all kinds. The mode (soft/hard) is the user's choice; the kind doesn't affect the operation.

`RECALL` uses `kinds` (an empty list selects every kind), optional
`speaker` and `entity`, and `state` (default `current`). Each recall hit
can carry a nullable `matched_question`.
See [recall filters and projection](../05_operations/03_read_pipeline.md#matched-question).

### 11.6 Kind defaults summary

| Kind | Initial salience | Decay half-life | Created by |
|---|---|---|---|
| Episodic | 0.5 | 30 days | Agent (default) |
| Semantic | 0.5 | 365 days | Agent (explicit) |
| Consolidated | 0.5 | 90 days | Consolidation worker only; none in a default deployment |

Kind affects the decay half-life and nothing else about salience. The half-lives are compiled-in constants, not configuration ([`04_salience.md`](04_salience.md) §5.1). The relative ordering — episodic decays fastest, semantic slowest, consolidated in between — is the design choice; the specific numbers are a judgement about how fast each class of memory should fade, not a figure measured against a benchmark.

### 11.7 Why three kinds, not more

Brain considered:

- **One kind.** Lose the distinction; everything is treated equally. Salience alone wouldn't capture the differences in cognitive role.
- **Two kinds (episodic, semantic).** Closer to classical cognitive science. Loses the explicit category for "things Brain noticed", which is what `Consolidated` represents.
- **Many kinds** (working, autobiographical, procedural, declarative, etc.). Most of the additional categories don't have clear operational distinctions in Brain.

Procedural memory is the one candidate with a real operational distinction, and Brain expresses it without a memory kind: textual preferences under user-declared or open predicates hold an agent's standing behaviour, and `MATERIALIZE_PROCEDURAL` renders them as a system-prompt block. It is a statement-level vocabulary, not a fourth memory kind.

The chosen three are two from classical theory plus one operational category for Brain-derived patterns. They map onto distinct decay profiles and distinct creation paths.

### 11.8 Wire and storage representation

| Surface | Representation |
|---|---|
| Wire (CBOR-encoded) | u8 (0=Episodic, 1=Semantic, 2=Consolidated) |
| Storage (redb) | u8 |
| Memory record (in-memory) | enum `MemoryKind` |
| Client (typed) | language-native enum |

The on-the-wire and on-disk values are stable. New kinds (in a future major version) would be added with new numeric values; old readers seeing an unknown kind reject it.

## 12. Edges

A memory carries a list of outgoing edges. Each edge is a typed link to another memory: `(target_memory_id, edge_kind, weight)`. Specified in [`05_edges.md`](05_edges.md).

Edges may be:

- **Explicit** — set by the agent at encode time or via a separate `LINK` operation.
- **Auto-derived** — added by background workers based on similarity, temporal adjacency, or causal patterns.

Incoming edges (other memories pointing at this one) are **not** stored on the memory itself; they are reconstructable from the metadata store's edge index.

## 13. Lifecycle

A memory is born, lives, may be forgotten, and eventually has its slot reclaimed.

### 13.1 The state machine

```
            None        ENCODE              FORGET          reclaim
        (no memory)  ──────────►  Active  ─────────►  Tombstoned  ────►  Reclaimed
                                                           │              (row deleted;
                                                           │               the handle
                                                    restore within        resolves to
                                                    grace, soft only       nothing)
                                                           │
                                                           ▼
                                                        Active
```

Three states: `Active`, `Tombstoned`, `Reclaimed`. A memory's kind never changes (§11.4), so there is no transition within `Active`. The only edge back out of `Tombstoned` is the admin restore path, which is refused for a hard forget and after the grace window.

### 13.2 State definitions

**Active.** The memory is queryable. All `RECALL`, `PLAN`, `REASON` operations may match it.

- Its row, text and vector are present in redb and current.
- HNSW index includes the memory.
- Salience updates and decay apply.

**Tombstoned.** The memory has been forgotten but not yet reclaimed.

- The row survives, with a tombstone timestamp stamped on it and its active flag cleared. For a soft forget the vector and text survive with it.
- The memory is hidden from queries — operations skip tombstoned memories.
- Its HNSW node is marked tombstoned, so the semantic lane already excludes it; the node itself leaves the graph at the next index rebuild.
- Its lexical-index and hypothetical-question rows are dropped, its timeline-index entry is removed, and its deduplication fingerprint is evicted, so a re-encode of the same text does not fold into a dead memory.
- Edges adjacent to it are tagged for cleanup but may still be present.

The tombstone state is **not** brief. It is a grace window, seven days by default, and it exists to be long: a soft forget stays reversible for its whole duration. Reversal is an admin-plane operation on the memory id, and it is refused in exactly two cases — the forget was hard, or the grace window has passed. The state is never observable to client queries. The HTTP admin listener provides no route for listing tombstoned memories.

**Reclaimed.** The grace window has passed and the reclamation worker has reaped the memory. Its `MemoryId` now resolves to nothing.

- The memory's row, its text, and its write-artifact bundle (stored embedding plus derived graph) are deleted.
- Its adjacent edge-index rows go with it; edges pointing at it from the other direction are left to the edge-scrub worker.
- Its undo journal is deleted too, which is what makes the forget irreversible from this point on.

The slot id itself is not recycled. Each `ENCODE` mints a fresh slot id from a monotonic counter, so a reclaimed slot id is simply retired — nothing is ever written there again. `Reclaimed` is therefore terminal for both the memory and its handle.

### 13.3 Lifecycle transitions

**None → Active (creation).** Triggered by `ENCODE`. The transition involves:

1. Embed the text into a vector.
2. Compute initial salience.
3. Reserve a fresh `MemoryId` from the shard's monotonic slot counter. Nothing is written; an id whose write never commits is skipped and the counter moves on.
4. Write a WAL record and group-commit it — the recoverability barrier.
5. Insert the vector into the HNSW index. This happens before the metadata transaction opens, so a failed insert abandons the encode before anything commits.
6. In one redb transaction: write the memory row, its text, its vector, and the idempotency stamp. Commit.
7. Publish the new `MemoryId` and advance the shard's committed watermark.

The memory is `Active` once step 6 commits — that commit, not the WAL fsync, is the barrier the client's acknowledgement waits on. The full sequence is detailed in [08. Storage: Arena & WAL](../08_storage/00_purpose.md) §4.

**Active → Tombstoned (FORGET).** Triggered by `FORGET`. The transition involves:

1. Validate that the `MemoryId` references an active memory the caller owns. The check is made against the stored row's own owner scope, inside the write transaction — a row owned by someone else reads as absent.
2. Write a `FORGET` record to the WAL and group-commit it.
3. Tombstone the memory's HNSW node, and drop its lexical-index and hypothetical-question rows.
4. In one redb transaction: stamp the tombstone timestamp on the row, clear its active flag, remove its timeline-index entry, and evict its deduplication fingerprint. Commit.
5. Publish the forget and advance the committed watermark.

For **soft forget**, the vector and the text are preserved and the cascade writes an undo journal as it strips the memory from dependent statements and relations — which is what lets the whole forget be replayed backwards within grace.

For **hard forget**, the same transaction additionally:

- Sets a hard-forgotten flag on the row. This is what makes the state irreversible and self-describing: the restore path reads this bit and refuses.
- Deletes the text, the stored embedding, and the derived-graph artifacts.

Hard forget writes no undo journal. After commit, a matching occupied arena
slot is marked hard-forgotten under a version check; replay applies the same
metadata flags. No arena vector exists to erase. Sealed payload removal and
encryption-key erasure have separate contracts; deleting a row MUST NOT be
described as guaranteed physical erasure of every historical file copy.

**Tombstoned → Reclaimed (grace expiry).** Triggered by the reclamation worker, not by a new write.

1. The worker finds memories whose tombstone timestamp plus the grace window is in the past.
2. For each eligible memory, reserve its lifecycle, recheck grace and version
   exhaustion, append Reclaim and await WAL durability.
3. In one primary transaction, delete the memory row, scope membership, text,
   write-artifact/vector bundle, adjacent edge-index rows, evidence entries
   and undo journal while recording monotonic slot retirement. Then delete
   its aids in the separate derived-cache transaction. Publish the applied
   watermark only after both phases succeed; interrupted accepted decisions
   complete through restart/replay. See [slot reclamation](../15_background_workers/03_substrate_sweepers.md) §20.
4. The slot id is retired rather than freed — nothing is pushed back for reuse.

After this, the memory is gone and its `MemoryId` resolves to `MemoryNotFound`. Nothing later occupies the slot, so there is no window in which a stale handle could resolve to a different memory.

**Active → Active.** There is no such transition. A memory's kind is fixed at encode and no reachable surface rewrites it (§11.4). What does change while a memory is `Active` is its salience, its access count and its last-accessed time — field updates, not state changes.

### 13.4 Background-driven transitions

**No background path tombstones a memory.** `Active → Tombstoned` has exactly one trigger: a client `FORGET`, or the `SESSION_DELETE` / `SPACE_DELETE` cascades that issue forgets on the client's behalf. No worker removes a memory on its own.

In particular there is **no eviction**. No worker reads a memory's salience to decide whether it should go. Decay clamps at a floor of 0.05 and erases nothing ([`04_salience.md`](04_salience.md) §5.3). A `ForgetReason::Eviction` byte is allocated in the WAL payload's reason enum and is decodable, but nothing produces it.

**Consolidation (creation only).** The consolidation worker does not change any memory's lifecycle. It creates new `Consolidated` memories from existing episodic ones and links each with a `DERIVED_FROM` edge; the sources remain `Active`. It reads source rows only to skip ones already tombstoned, and never tombstones one itself. (In a default deployment it produces nothing at all — §11.3.)

**Reclamation** is the one worker-driven transition, and it acts on state the client already set: the reclamation worker reaps memories whose tombstone timestamp plus the grace window has passed.

### 13.5 State observability

What state is observable from outside:

- **`Active`** — fully visible. All fields readable, all queries return it.
- **`Tombstoned`** — excluded from default RECALL. With `state=forgotten`, RECALL can return soft-forgotten memories before the restore deadline. `MEMORY_LIST` with `state: forgotten` pages the forgotten lifecycle timeline.
- **`Reclaimed`** — the memory is gone and nothing replaces it; querying with its `MemoryId` returns `MemoryNotFound`.

### 13.6 Slot version counter

The `version` field discriminates occupants of a slot id.

**Format.** A 32-bit unsigned integer. Initial value: 1. It advances only when a slot id takes a new occupant.

Because slot ids come from a monotonic counter and are retired rather than recycled, no slot id has a second occupant, and so in practice every live memory carries version 1. The field is nonetheless part of the identifier and is checked on every lookup: a handle whose version does not match the stored one resolves to `MemoryNotFound` rather than to the row. That check is what keeps stale handles harmless without depending on the allocation policy that happens to be in force.

**Saturation.** The value `u32::MAX` marks a slot id as **permanently retired**. Advancing past it would wrap to 0, which Brain forbids — it would silently re-validate stale `MemoryId`s.

**Why 32 bits.** Brain uses 32 bits over 16 (which would saturate too quickly under churn) or 64 (which would expand `MemoryId` beyond 16 bytes).

### 13.7 Boundary cases

**FORGET on a tombstoned memory.** The original `MemoryId` references the tombstoned (or already-reclaimed) memory. Behavior:

- If tombstoned: idempotent. The `FORGET` returns success with `was_already_forgotten = true`.
- If reclaimed: there is no row to find. Returns `MemoryNotFound`.

**RECALL race with FORGET.** A `RECALL` is in flight when `FORGET` arrives for one of the candidate memories. Behavior depends on timing:

- If the `RECALL` already returned the memory: the result is sent; the next `RECALL` won't include this memory (it's tombstoned).
- If the `RECALL` is still scoring candidates: the tombstoned memory is filtered out.

Both outcomes are consistent, and neither needs the two operations to coordinate: the `RECALL` searches one published generation of the index to completion, and the tombstone the `FORGET` sets is applied as a search-time filter. Details are in [14. Concurrency + Publication Model](../14_concurrency/00_purpose.md).

**Crash during ENCODE.** If the server crashes between WAL fsync and full publication of the memory:

- WAL was durably written → recovery replays the encode → memory is published after recovery.
- WAL fsync hadn't completed → the encode is treated as never having happened.

The client, in either case, retries with the same `request_id`. If the encode succeeded pre-crash, the retry is deduplicated and returns the original `MemoryId`. If it didn't succeed, the retry creates the memory.

**Crash during FORGET.** Similar logic: if the WAL `FORGET` record was durable, recovery completes the forget. If not, the memory is still active after recovery; the client's retry will succeed.

### 13.8 Lifecycle timeline

A typical memory's timeline:

```
Time:  0s     0.01s    10s       1h          1d         7d          30d       365d
       │        │        │         │           │          │            │          │
       │        │        │         │           │          │            │          │
       │   ENCODE     RECALL   first decay   decay     salience     salience   salience
       │   acked   →  hits,    cycle visits  visible   boosted or    at half   at ~1/2048
       │              boost    the row       in        decayed per    of its   of initial
       │              queued                 ranking   read activity  initial  (episodic)
       │
       (None state)                              a FORGET may arrive at any point;
                                                 nothing removes the memory without one
        Active state ──────────────────────────────────────────────────────►
                                                                                  Tombstoned ────►
                                                                                                  Reclaimed
```

The timeline above is illustrative — actual durations depend on the workload, the salience trajectory, and the agent's access patterns.

### 13.9 Memory edge cleanup on lifecycle change

When a memory transitions to `Tombstoned`:

- **Outgoing edges** (owned by the memory) are removed from the by-source index.
- **Incoming edges** (where this memory is the target) are left in place and filtered during traversal.

When the memory is `Reclaimed`:

- Its adjacent edge-index rows are deleted with it — its outgoing entries, and the by-target entries that name it.
- Rows elsewhere that name it from the other direction survive the reclamation and are cleaned up by the edge-scrub worker.

The lazy cleanup is a deliberate trade-off. Removing every reference eagerly would mean scanning every other memory's outgoing edges — expensive, and paid inside a forget. Traversal filtering makes a surviving stale row unobservable, so the scan can be a sweeper's problem instead of a write's.

## 14. Mutability

A memory's fields are mutable in different degrees:

| Field | Mutability | When |
|---|---|---|
| `id`, `space_id` | Immutable | Set at encode |
| `text`, `vector` | Immutable | Set at encode |
| `source_context` | Immutable | Set at encode |
| `kind` | Immutable | Set at encode; no reachable surface rewrites it (§11.4) |
| `session_id` | Immutable | Set at encode; the move opcode is unreachable (§10) |
| `state` | Mutable | By forget, by reclamation |
| `salience` | Mutable | By access, by background decay |
| `last_accessed_at`, `access_count` | Mutable | On every access |
| `ingested_at` | Immutable | Assigned by Brain at acceptance |
| `updated_at` | Mutable | On any non-access mutation |
| `forgot_at` | Set once | On `FORGET` |
| `embedding_model_fp` | Immutable | Bound at encode |
| `source_request_id` | Immutable | Set at encode |
| `edges` | Mutable | Edges added/removed over time |

Most mutations happen via specific operations (`ENCODE` updates several fields atomically; access updates salience and timestamps; `FORGET` sets state and `forgot_at`).

## 15. Equality

Two memories are equal iff they have the same `MemoryId`. Other fields can differ — salience, access count and last-accessed time all move over a memory's life — but it is still the same memory.

There is **no** "content equality" notion in the data model. Two memories with identical text but different ids are different memories. (They might have been encoded by different agents, in different sessions, or at different times.)

Deduplication of identical content is handled at encode time, not by data-model equality. See [05. Operations](../05_operations/00_purpose.md) §ENCODE.

## 16. Validation

What makes a memory record valid:

- `id` non-zero, with valid shard/slot/version components.
- `namespace_id` references a registered namespace; user-written memories are never owned by the `brain` system namespace (`0`).
- `space_id` non-zero, and the UUIDv5 derivation of the caller's `(namespace, space_string)` pair (§7.2).
- `text` valid UTF-8, length within configured cap.
- `source_context` satisfies the native field and size constraints when present.
- `vector` exactly 384 elements, L2-normalized by the embedding layer. Brain does not re-check the norm on read; see [`10_failure_modes.md`](10_failure_modes.md) §5.
- `kind` is one of the three valid values.
- `session_id` is any `u64`; a session comes into existence by being written to, so no value is invalid ([`10_failure_modes.md`](10_failure_modes.md) §4).
- `state` is one of the three valid values.
- `ingested_at` ≤ `updated_at`.
- If `state == Tombstoned`, `forgot_at` is `Some` and ≤ current time.
- `salience` in [0, 1].
- `embedding_model_fp` matches the running model's fingerprint, or the memory is unreachable by query ([`10_failure_modes.md`](10_failure_modes.md) §10).
- Edges naming the memory resolve, or are filtered during traversal and swept later (§13.9).

A record violating any of these is corrupted; recovery procedures are in [18. Failure Modes + Recovery](../18_failure_recovery/00_purpose.md) §Data Integrity.

