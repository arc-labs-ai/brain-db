# 10.02 Table Layout

The tables in the metadata store. Each table is a typed B-tree maintained by redb.

## 1. Catalog of tables

| Table name | Key | Value | Purpose |
|---|---|---|---|
| `memories` | `MemoryId` (16 B, BE) | `MemoryMetadata` | Per-memory metadata and optional source context (§9b) |
| `texts` | `MemoryId` | `Vec<u8>` | Utterance content (UTF-8) |
| `memory_vectors` | `MemoryId` | vector bytes | The memory's embedding — its one durable home |
| `memory_artifact_sections` | memory ID + section byte | `MemoryPayload` | Independently sealed write artifacts (§9a) |
| `edges` | `(from, kind, to, disambiguator)` (§3) | `EdgeData` | Forward edges — every edge in Brain, not just memory→memory |
| `edges_reverse` | `(to, kind, from, disambiguator)` | `EdgeData` | The same edges keyed by target |
| `memories_by_space_timeline` | scope-prefixed composite (§4) | `()` | Per-tenant memory timeline in arrival order, for session turns, listing and recall |
| `__memory_succession` | `(namespace, space, subject, lane, session, event instant, encode LSN, memory)` | precision span `[from, until)` | Event-time succession index: the order `FollowedBy` succession links follow |
| `__memory_succession_policy` | `()` (singleton) | `[u8; 13]`: window nanos (u64 BE), minimum weight (f32 bits BE), cross-session byte | The temporal policy the space's succession links were last placed under; a FORGET re-links its neighbours under it. Owner `space_link/succession.rs`. Materialized with the generation's records database and overwritten by each link batch that carries a temporal policy; a scope purge leaves it (it removes `__memory_succession` rows only) |
| `spaces` | `(namespace_id, space_id)` (20 B) | `SpaceMetadata` | Space registry |
| `sessions` | `(namespace_id, space_id, session_id)` (28 B) | `SessionMetadata` | Session registry |
| `session_by_scope` | `(namespace_id, space_id, last_active, session_id)` (36 B) | `()` | Activity ordering index for `SESSION_LIST` |
| `idempotency` | `RequestId` | `IdempotencyEntry` | Replay protection for ENCODE / FORGET and the other idempotent verbs |
| `forget_undo_log` | `MemoryId` | undo record | What a soft FORGET must restore if it is reverted |
| `api_keys` | key hash | key record | Minted credentials: bound `(namespace, space)`, permissions, `may_act` |
| `api_keys_by_space` | `(namespace_id, space_id, key hash)` | `()` | Per-space key listing |
| `namespaces` | `u32` (NamespaceId) | `NamespaceDefinition` | Interned tenant (company) registry; the `brain` system namespace is seeded at id `0` |
| `namespace_by_name` | `&str` | `u32` (NamespaceId) | Namespace name → id reverse lookup (hit once per connection at AUTH) |
| `fingerprints` | content hash | `MemoryId` | Content-dedup index for `ENCODE` |
| `kinds` / `kinds_by_byte` | — | — | Memory-kind registry and its reverse lookup |
| `checkpoints` | `u64` | `CheckpointInfo` | Checkpoint records |
| `next_lsn` | `()` | `u64` | The next WAL LSN (singleton) |
| `slot_versions` | `u64` (slot_id) | `u32` (version) | Per-slot versions, for lazy reclaim |
| `worker_checkpoints` | `(worker_id, item)` | checkpoint | Per-item resume state for backfill and the sweepers |
| `extraction_queue` | `MemoryId` | queue entry | Durable trigger the ExtractorWorker drains |
| `hype_question_vectors` | memory ID (16) + revision (8) + ordinal (1) | vector | Question embedding keyed by 25 bytes |
| `hype_neighborhood_hash` | `MemoryId` | hash | Guards redundant HyPE regeneration |
| `extractor_pipeline_audit` | `MemoryId` (16 B, BE) | `ExtractorPipelineAuditEntry` | Per-memory extraction outcome; the idempotency probe and the durable retry counters ([`05_failure_and_audit.md`](05_failure_and_audit.md) §3) |
| `llm_spend` | `(namespace, stage)` | `u64` micro-USD | Running spend for model-backed stages that write no audit row ([`05_failure_and_audit.md`](05_failure_and_audit.md) §3a) |
| `merge_log` | `(namespace_id, space_id, timestamp_unix_nanos, MergeId)` (44 B) | `MergeRecord` | Entity-merge history; the per-row diff unmerge replays ([`05_failure_and_audit.md`](05_failure_and_audit.md) §5) |
| `active_merge_by_entity` | `(namespace_id, space_id, merged_entity)` (36 B) | `(timestamp_unix_nanos, MergeId)` | The live merge audit of each entity with an active redirect; a merge writes it, an unmerge or space erase removes it ([`05_failure_and_audit.md`](05_failure_and_audit.md) §5) |
| `entity_merge_audit_overflow` | `(namespace_id, space_id, MergeId, chunk)` (40 B) | `MergeAuditOverflow` | Declared overflow for re-routed id lists; no merge writes it, because a merge carries its bounded reroute lists inline ([`05_failure_and_audit.md`](05_failure_and_audit.md) §5.1) |
| `merge_review_queue` | `(namespace_id, space_id, proposal_id)` (36 B) | `MergeReviewProposal` | Merge proposals in the `[0.7, 0.95)` band, awaiting re-check ([`05_failure_and_audit.md`](05_failure_and_audit.md) §5a) |
| `merge_review_by_status` | `(status_byte, namespace_id, space_id, proposal_id)` (37 B) | `()` | Scan-by-status index over the review queue; each status holds one space's proposals contiguously, so an operator listing by status scans only rows it owns |

The typed-graph tables (entities, statements, relations, predicates, entity types, relation types, extractors, schema versions and their secondary indexes and audit tables) are catalogued in §15 and in [`03_substrate_tables.md`](03_substrate_tables.md).

`api_keys` and `api_keys_by_space` appear above for completeness, but they are **not in `metadata.redb`** — they have their own `api_keys.redb` at the data-directory root, because a credential's answer is the same for every shard. `ApiKeyDb::open` materializes both on a fresh file.

**Counting the tables.** A table is one name passed to `TableDefinition::new` or `MultimapTableDefinition::new`. Count the names the definitions in `crates/brain-metadata/src/tables/` pass, leaving out each file's `#[cfg(test)]` module:

```bash
perl -0777 -ne 's/#\[cfg\((?:all\()?test\b[^\]]*\]\s*mod\s+\w+\s*\{.*//s;
  print "$1\n" while /(?:Multimap)?TableDefinition::new\(\s*"([^"]+)"/g' \
  crates/brain-metadata/src/tables/*.rs | sort | uniq -c
```

Each output line is one table; a count above 1 is one table with several definitions. What the count means:

- **Three tables have two definitions.** `memories`, `checkpoints` and `idempotency` each have a typed definition and a raw-archive definition for readers that report a corrupt row, so the module holds three more definitions than tables.
- **Test modules add no table.** The definitions inside `#[cfg(test)]` modules name tables declared outside them.
- **Three tables live in their own files.** `ApiKeyDb` opens `api_keys` and `api_keys_by_space` in `api_keys.redb`, and `LlmCredentialDb` opens `provider_credentials` in `llm_credentials.redb`.
- **`tables/` is not every table in the crate.** Feature modules declare their own tables beside the code that owns them: the per-space `__space_*` tables, the duplicate-entity merge proposals in `entity/duplicates.rs`, the LLM response cache's `llm_responses_sealed` and `llm_response_sealed_ttl` in `llm_cache/scoped.rs`, and others. The same extraction over every `.rs` file under `crates/brain-metadata/src/` counts them too, together with the test-only definitions in test files that a `#[cfg(test)] mod name;` declaration pulls in.

Artifact section reads tolerate a missing section table. Question vectors are stored in the namespace aid cache.

The table count is intentional: each table has a single, focused purpose. Brain does not pack multiple types into one table.

There is **no `agents` table.** The thing a credential binds to is a `(namespace, space)` pair, and what persists about it is the `spaces` registry row plus the key record in `api_keys` — there is no third "agent" entity in between.

The `namespaces` / `namespace_by_name` registry is always present (the `brain` system namespace is interned at id `0` at seed); user `SCHEMA_UPLOAD` interns further namespaces starting at `1`. Every owner of data — memory rows and typed-graph rows alike — carries a `(namespace_id, space_id)` owner scope (§4a).

### Record admission

The redb value names are `brain_metadata::MemoryMetadata` and
`brain_metadata::LlmCredentialRow`. Reads validate the typed archive.

Space placement encodes the state first and requires an exact width of
73, 105 or 121 bytes according to the state. It checks scope identity and
the key binding and the 16-byte records-file identity where required
(`crates/brain-metadata/src/space_placement.rs`). The 119-byte stats control
row begins with state and bank. Its checksum binds the row to its scope
(`crates/brain-metadata/src/space_stats/header.rs`).

The 64-byte records owner comprises four 16-byte values in order: namespace,
space, generation and key binding. A separate `__space_records_file` row
holds the 16-byte records-file identity that the generation manifest and the
placement evidence also name; opening the records refuses any other value. The
manifest `space.json` carries the same identity as `records`
and a CRC-32C `checksum` over the four identity fields. The registration receipt is 105 bytes:
a first-create result byte, the three 16-byte identity fields, a 16-byte
request ID, a 32-byte digest and a little-endian timestamp. Generation
admission checks the owner and opens the typed checkpoint table. Checkpoint
rows use a fixed archive width
(`crates/brain-metadata/src/space_records.rs`,
`crates/brain-metadata/src/space_registration.rs`,
`crates/brain-metadata/src/tables/checkpoint.rs`).

## 2. Memory ID as primary key

Most tables key by `MemoryId`, as its 16 big-endian bytes. **`MemoryId` is not a UUID.** It is a packed `u128`:

| Bytes | Field | Width |
|---|---|---|
| 0..2 | `shard_id` | u16 |
| 2..8 | `slot_id` | u48 |
| 8..12 | `version` | u32 |
| 12..16 | reserved, zero | — |

There is no timestamp anywhere in it. What byte order gives you follows from the layout:

- **Shard-clustered**, because `shard_id` leads. Not space-clustered — a space's memories are scattered across a shard's slot space.
- **Approximately creation-ordered within a shard**, because the leading field is constant there and slots come from a monotonic counter, so a later encode gets a higher slot. "Approximately" and not exactly: the counter is seeded from a boot-time high-water scan, and slot retirement leaves gaps.

A range scan by `MemoryId` approximates write order within a shard. To
read memories accepted within a time range, use the row's Unix-nanosecond
`ingested_at` field or the per-tenant `memories_by_space_timeline` index.

Other identifiers are genuine UUIDv7s: `EntityId`, `StatementId`, `RelationId`, `AuditId`, `MergeId` and `EvidenceOverflowId`. For those, byte order really is time order.

## 3. Edge tables: one logical relation, two physical directions

**One pair of tables holds every edge in Brain.** Cognitive edges (`Memory → Memory`), mention edges (`Memory → Entity`) and typed relations (`Entity → Entity`) are not three storage schemes — both endpoints are keyed as a `NodeRef` and the label as an `EdgeKindRef`, so graph traversal is one BFS and recovery, the change feed and the FORGET cascade each work over one structure.

Edges are stored twice, once in each direction:

- `edges` keyed `(from, kind, to, disambiguator)` → `EdgeData` — forward queries ("what does memory X causally lead to?").
- `edges_reverse` keyed `(to, kind, from, disambiguator)` → `EdgeData` — reverse queries ("what supports memory X?").

The reverse table stores the full `EdgeData` rather than `()`. Storing `()` would make every incoming-edge hit a point lookup back into the forward table; duplicating the value makes an incoming scan a single contiguous range read. The redundancy is under 64 bytes per edge and buys roughly a 2× latency improvement on `walk_incoming` against a high-fan-in node.

The key layout is 51–55 bytes:

```text
  from        NodeRef        17 bytes
  kind        EdgeKindRef    1..5 bytes
  to          NodeRef        17 bytes
  disambig    [u8; 16]       16 bytes  (RelationId for a typed edge; zeros otherwise)
```

The **disambiguator** exists because two typed relations of the same type between the same `(from, to)` pair would otherwise collide on one key. It is `[0; 16]` for builtin and mention edges and the `RelationId` for typed ones, which keeps the prefix scans `edges[(from, *, *)]` and `edges[(from, Typed(rt_id), *)]` cheap while preserving per-relation identity.

**Symmetric builtin kinds auto-mirror.** A logical symmetric edge `A↔B` writes four physical rows — `(A, K, B)` and `(B, K, A)` forward, each mirrored into the reverse table. A self-edge (`A == A`) skips the mirror, since the row is already its own reverse. Auto-mirroring applies **only** to builtin cognitive kinds; typed-relation symmetry is a sidecar property handled a layer up, where the canonicalised endpoint pair is known.

For 1M memories with avg 8 edges each, 8M edges, doubled to 16M index entries. At ~30 bytes per entry, ~500 MB. Significant but bounded.

## 4. Composite keys

Several tables use composite keys for efficient range queries:

- `edges: (from, kind, to, disambiguator)` — listing all edges of a kind from a source is a tight range scan.
- `sessions: (namespace_id, space_id, session_id)` — 28 bytes; one scope's sessions are contiguous.
- `session_by_scope: (namespace_id, space_id, last_active, session_id)` — 36 bytes; a reverse range scan over the 20-byte `(namespace, space)` prefix yields `SESSION_LIST`'s newest-first order without sorting at read time.
- `spaces: (namespace_id, space_id)` — 20 bytes; one namespace's spaces are contiguous, so `SPACE_LIST` is a range scan over the 4-byte namespace prefix.
- `memories_by_space_timeline: (namespace_id, space_id, created_at, memory_id, session_id)` — the per-tenant memory timeline. The key is **52 bytes** (`namespace_id(4) || space_id(16) || created_at(8) || memory_id(16) || session_id(8)`); `created_at` is big-endian so a lexicographic range scan yields chronological order, and `memory_id` disambiguates same-nanosecond writes. The leading `(namespace_id, space_id)` makes each tenant's timeline a contiguous keyspace, so a scan for one `(namespace, space)` can never traverse another tenant's rows.

Scalar key components are encoded **big-endian** precisely so that redb's lexicographic byte order matches logical order — a timestamp written little-endian would sort by its least significant byte and make the range scans above meaningless.

A tombstone must delete the timeline row as well as the memory row, or a forgotten memory keeps surfacing as a temporal predecessor to the next write.

## 4a. Tenant scoping

Every owner of data — memory rows and typed-graph rows (entity, statement, relation) alike — carries a `(namespace_id: u32, space_id: [u8; 16])` owner scope. Two consequences for table layout:

- **Primary tables stay id-keyed.** `memories`, `entities`, `statements`, `relation_metadata` remain keyed by their (globally-unique) id; the owner scope lives on the row **value**. An id-keyed `*_get` therefore does **not** scope-check — the handler filters by the row's stored `namespace_id` / `space_id`.
- **Secondary indexes carry a leading scope prefix.** Every secondary index below is re-keyed with a leading `(namespace_id, space_id)` tuple so a range scan for one `(namespace, space)` can physically never traverse another tenant's rows. The one exception is the shared relation directional edge table, which is not re-keyed (see §20.2/§20.3).

## 5. Value encoding

Values are encoded with **rkyv** (Brain's internal on-disk storage encoding). rkyv is:

- Compact: no per-field tags or alignment overhead.
- Schema-aware: each value type has a defined layout.
- Validated on read: `check_bytes` runs before the value is trusted, and a failure is treated as file corruption rather than a recoverable error.

For variable-length values (text, edge lists), rkyv handles the indirection via offsets within the value blob.

**A read is a deserialization, not a zero-copy view.** rkyv is the on-disk encoding; getting a value out of redb copies the bytes into an aligned buffer and runs `rkyv::from_bytes` into an owned struct. Every value type does this, via one shared `impl_redb_rkyv_value!` macro body or a hand-written twin of it. No read path in the engine calls `rkyv::access`, so no caller ever holds a typed reference into a mapped page, and none of the lifetime care that would require applies here.

That is a deliberate trade, and the consequence worth knowing is the cost model: a metadata read is O(value size) in deserialization work, not O(1) in pointer arithmetic. It is why a filtered search's per-candidate row read is a real cost bounded by HNSW visits rather than a free one ([09.05](../09_indexing/05_filtering.md) §3).

Artifact sections store sealed payloads (§9a).

## 6. Store admission

Store admission validates the typed store identity and scope. A populated store with an absent admission record is refused. The initialization
transaction materializes the catalog atomically. Key and value types must
match their declared table types.

Derived listing and pagination indexes are rebuilt from primary rows when
empty. Follow the [reset procedure](../00_overview/03_versioning.md#reset-procedure)
when changing stored encodings.

## 7. The singleton tables

Some tables have at most one row:

- `next_lsn` — the next LSN counter.
- Any "global config" tables (rare).

Brain uses redb's `()` key type for singletons. Reading is `table.get(&())`, writing is `table.insert(&(), &value)`.

## 8. Index-only tables

Several tables carry `()` as their value: they exist purely so that an ordering or a membership question is a range scan rather than a filter. `session_by_scope` (activity order within a space) and `memories_by_space_timeline` (chronological order within a space) are the substrate examples; the typed-graph layer adds `statements_by_subject`, `entity_by_type` and the rest.

These could be in-memory structures, and are not, for two reasons: they must survive restart without a rebuild pass, and keeping them in the same redb write transaction as the row they index is what makes the index and the data impossible to desynchronise on a crash.

## 9. The texts table

The `texts` table holds the original memory text:

- Key: MemoryId.
- Value: UTF-8 bytes (variable length).

Text is read on demand:
- For RECALL responses (when the client requests the text).
- For consolidation (the worker reads source texts).

Detailed in [`03_substrate_tables.md`](03_substrate_tables.md) § Text Storage.

## 9a. The memory artifact sections

`ARTIFACT_SECTIONS_TABLE` (`memory_artifact_sections`) stores independently
sealed `MemoryPayload` values. The 17-byte key encodes the 16-byte memory ID
followed by the section byte: Record (0), Keywords (1), Graph (2) or
Questions (3). The Questions section carries the committed revision.
Inspection can read sections individually and fetch the embedding separately.
([Section keys](../../crates/brain-metadata/src/tables/memory_artifacts.rs#L64),
[section reader](../../crates/brain-metadata/src/tables/memory_payload.rs#L967).)

Record and Keywords are written on the ENCODE ack transaction. The owner
publishes the Graph section with the assertion generation's projection; the
edge workers add memory edges separately. Exact-space assertion-set
extraction currently writes no Questions section, so no question vectors are
published for it. `MEMORY_INSPECT` returns the sync sections immediately and
lists unfinished sections in `pending`. Traced inspection reads
[assertion and receipt pages](../04_wire_protocol/05_frame_layouts.md#63-memory_inspect_resp-0xa8)
from the published derivation in the authorized records snapshot.

### 9b. Exact-space source metadata

The memory row carries optional sealed `SourceContext` separately from the
utterance. The context preserves structured said-at with its known precision
and zone, typed speaker and listener, document, attachments and locale.
It is opened under the same exact-space and subject authorization as the
source record. The utterance alone supplies embedding and keyword input and
the checked UTF-8 byte spans stored on assertions. The memory's recorded-at
clock is independent of said-at, and absent said-at remains absent in the row
and its read projections. Event time and validity belong to assertion rows.

## 10. Session and space lookup

Two tables serve sessions, and they answer two different questions:

- `sessions`: `(namespace_id, space_id, session_id) → SessionMetadata`. The record, looked up by id.
- `session_by_scope`: `(namespace_id, space_id, last_active, session_id) → ()`. The ordering index, so `SESSION_LIST` is a reverse range scan over the `(namespace, space)` prefix and returns newest-first without sorting at read time.

There is **no name → id lookup table**, because `session_id` is a client-chosen opaque `u64` rather than a server-allocated handle behind a name (see [`../02_data_model/03_sessions.md`](../02_data_model/03_sessions.md) §3). A session's optional `title` is display metadata on the record; nothing resolves through it.

`spaces` is the matching registry one tier up: `(namespace_id, space_id) → SpaceMetadata`, so one namespace's spaces are contiguous and `SPACE_LIST` is a range scan over the 4-byte namespace prefix. The row carries the original structured space string — the 16-byte `space_id` is a non-invertible `UUIDv5` of it, so the registry row is the only place the string survives.

Both registries are **derived, recomputable view state**: every row summarizes memory and graph data that stays authoritative. `SPACE_CREATE` creates the space row before any write; a write upserts the session row and updates both rows' counts in the *same* redb transaction as the memory, so the registry cannot drift from the data on a crash, and WAL recovery replays the same helper. The denormalized counts are display-only and are corrected by the counter-reconciliation worker.

## 11. Idempotency table TTL

The `idempotency` table grows with every ENCODE/FORGET. It's pruned on a TTL — entries older than the configured idempotency window (default 24 hours) are deleted by the maintenance worker.

Pruning is a periodic batch operation, not per-row. The worker scans for expired entries and deletes them in a single transaction. See [15. Background Workers](../15_background_workers/00_purpose.md) §Idempotency Cleanup.

## 12. The api_keys tables

Credentials are persisted, because identity is derived from them on every connection and must survive restart:

- `api_keys`: keyed by the key's hash → the bound `(namespace, space)`, the permission bitfield, the `may_act` allowlist, and the non-authoritative `user` tag stamped onto audit rows.
- `api_keys_by_space`: `(namespace_id, space_id, key hash) → ()` — the listing index, so "which keys exist for this space?" is a range scan rather than a full table walk.

AUTH is one point lookup in `api_keys` plus one in `namespace_by_name`; nothing else on the connection path touches these tables.

## 13. The slot_versions table

When a slot is reclaimed (after FORGET + grace period), its version is incremented. The new version is recorded so that future MemoryIds with the new version know which slot they refer to.

The table maps `slot_id → current_version`. Looked up:

- During ENCODE to allocate a fresh MemoryId for a reclaimed slot.
- During recovery to verify HNSW node IDs match the slot's current state.

## 14. Total table count



## 15. Typed-graph tables

These are **always present**, not conditionally created. Every shard ships with the seeded `brain:` system namespace, so there is always an active schema; declaring a user schema widens the *vocabulary* a write may use, it does not bring storage into existence. The same is true of the derived indexes in §16 — the HNSW corpora and tantivy directories exist from byte zero. Nothing in the storage layer keys off "has a schema been uploaded".

Each primary table stays id-keyed with the owner scope on the row value; each secondary index carries a leading `(namespace_id, space_id)` scope prefix (§4a). The keys below show the prefix explicitly.

| Table | Key | Value | Purpose |
|---|---|---|---|
| `entities` | EntityId | Entity record (rkyv) | Primary entity table (scope on value) |
| `entity_by_canonical_name` | (namespace_id, space_id, entity_type_id, normalized_name) | EntityId | Exact-match resolution |
| `entity_aliases` | (namespace_id, space_id, entity_type_id, normalized_alias, EntityId) | () | Alias resolution |
| `entity_trigrams` | (namespace_id, space_id, entity_type_id, trigram, EntityId) | () | Fuzzy resolution |
| `entity_mentions` | (namespace_id, space_id, EntityId, MemoryId) | MentionMetadata | Reverse: memories mentioning entity |
| `statements` | StatementId | Statement record (rkyv) | Primary statement table (scope on value) |
| `statements_by_subject` | (namespace_id, space_id, EntityId, kind, predicate, is_current, StatementId) | StatementId | Subject-anchored queries |
| `statements_by_predicate` | (namespace_id, space_id, PredicateId, kind, confidence_bucket, StatementId) | StatementId | Predicate-anchored queries |
| `statements_by_object_entity` | (namespace_id, space_id, EntityId, PredicateId, kind, StatementId) | StatementId | Reverse: who has X as object, per relation |
| `statements_by_event_time` | (namespace_id, space_id, event_at, EntityId, StatementId) | StatementId | Time-range Event queries |
| `statements_by_evidence` | (namespace_id, space_id, MemoryId, StatementId) | () | Reverse: statements from memory |
| `statement_chain` | (namespace_id, space_id, chain_root, version) | StatementId | Supersession chain traversal |
| `evidence_overflow` | EvidenceOverflowId | Vec<MemoryId> (rkyv) | Long evidence lists |
| `relation_metadata` | RelationId | Qualified relation sidecar (rkyv) | Primary relation table (scope on value) |
| `relation_by_evidence` | (namespace_id, space_id, MemoryId, RelationId) | () | Reverse: relations from memory |
| `predicates` | PredicateId | Predicate definition | Predicate registry. Extraction resolves only active declarations |
| `entity_types` | EntityTypeId | EntityType definition | Interned entity types |
| `relation_types` | RelationTypeId | RelationType definition | Relation-type registry. Extraction uses only active declarations |
| `extractors` | ExtractorId | ExtractorDefinition | Active extractors |
| `schema_versions` | (namespace_id, space_id, version) | SchemaDocument | Schema history, per scope |
| `extractor_audit` | AuditId | ExtractionAudit | Per-extraction audit |
| `entity_resolution_audit` | AuditId | ResolutionAudit | Per-resolution audit |
| `statement_contradiction_audit` | (subject, predicate_id) | ContradictionAudit | Open Fact-vs-Fact contradictions |
| `merge_log` | (timestamp, merge_id) | MergeRecord | Entity merges |
| `entity_merge_audit_overflow` | AuditId | rerouted-id list | Overflow for a merge that moved many rows |
| `merge_review_queue` / `merge_review_by_status` | (scope, EntityId) / (status, …) | ReviewItem / () | Ambiguous-band resolutions awaiting re-check |
| `entity_by_type` | (namespace_id, space_id, entity_type_id, EntityId) | () | `ENTITY_LIST`, one type or every type of the space |
| `entity_vectors` | EntityId | vector bytes | Durable entity embeddings for tier-3 resolution |
| `entity_types_by_scope` | (namespace_id, space_id, name) | EntityTypeId | Type name → id. `space_id` all-zero is the namespace-wide base; a non-zero space is an overlay only that space resolves. Lookup walks `(ns, space) → (ns, base) → (SYSTEM, base)`, narrowest first |
| `predicates_by_scope` | (qname, space_id) | PredicateId | Predicate name → id, same base/overlay rule. `qname` leads because it already carries the namespace (`"namespace:name"`), and a qname-first key keeps every space's copy of one name a contiguous range, so "is this declared in any space" is a range scan |
| `relation_types_by_scope` | (qname, space_id) | RelationTypeId | As `predicates_by_scope` |
| `extractors_by_scope` | (qname, space_id) | ExtractorId | As `predicates_by_scope` |
| `statements_by_subject_id` / `statements_by_predicate_id` | id-keyed variants | StatementId | Lookups that have the interned id rather than the qname |
| `statement_embed_queue` | StatementId | queue entry | Pending statement embeddings |
| `statement_question_vectors` | StatementId | vectors | Per-statement question embeddings |
| `predicate_embeddings` | `u32` (PredicateId) | vector bytes | Predicate similarity for the supersession ladder |
| `predicate_review_queue` | `&str` (qname) | `u64` | Open-vocabulary predicates awaiting curation. Keyed by the qname, not by an id — a predicate can be queued before it is interned |
| `relation_type_embeddings` | RelationTypeId | vector bytes | Relation-type similarity |
| `predicate_id_high_water` | `()` | `u32` | Singleton allocation mark for predicate ids |
| `relation_type_id_high_water` | `()` | `u32` | Singleton allocation mark for relation-type ids |
| `extractor_id_high_water` | `()` | `u32` | Singleton allocation mark for extractor ids |
| `extractor_audit` | AuditId bytes | `ExtractionAudit` | One extraction call's outcome, cost and outputs |
| `extractor_audit_by_memory` | (memory_id, audit_id) | `()` | Per-memory extraction history |
| `extractor_audit_by_extractor` | (extractor_id, audit_id) | `()` | Per-extractor history |
| `extractor_audit_by_time` | (started_at_unix_nanos, audit_id) | `()` | Global time-ordered history |
| `extractor_pipeline_audit` | MemoryId | PipelineAudit | Per-memory record of which tiers ran and what they produced |
| `schema_active_versions` | (namespace_id, space_id) | u32 | Which stored version is live for a scope. `space_id` all-zero is the namespace base; versions count per scope, so a space's first upload is version 1 even when the base is at 7 |

There are no `predicates_by_qname` / `relation_types_by_qname` / `extractors_by_qname` tables either. Qname resolution goes through the `_by_scope` indexes above, whose key is `(qname, space_id)` — the qname already carries its namespace as `"namespace:name"`, so a separate namespace-prefixed index would be a second copy of the same lookup.

### 15.1 The three high-water marks

`predicate_id_high_water`, `relation_type_id_high_water` and `extractor_id_high_water` are singleton tables (key `()`) holding the next id for their registry. Each registry is keyed on the **bare** id, so one id space is shared by every namespace and space in the store.

A store with no row seeds its mark from the highest id still witnessed **anywhere**, not merely from the highest live registry row — including statements, contradiction records, typed edges, relation metadata and leftover embeddings that may still carry a retired id. That is the point of the mark: without it a retired id could be reissued to the next name interned, and every row still carrying the old number would silently change meaning.

There are no `relations_by_from` / `relations_by_to` tables. A typed relation is an edge, and every edge in Brain lives in the unified `edges` / `edges_reverse` pair (§3) — directional relation queries are prefix scans there, disambiguated by the trailing `RelationId`. The relation's non-edge fields (properties, evidence, validity window, supersession chain) live in `relation_metadata`.

The same composite-key + rkyv-value conventions apply (§4, §5).

### 15.2 Entity resolution and review-verdict tables

Each key leads with `(namespace_id: u32, space_id_bytes: [u8; 16])`, so one space's rows are one contiguous range. `NameTag` is a keyed tag under the space key, never text. A space purge removes every row of these tables for the purged scope. Lifecycle detail is in [`../02_data_model/06_entity_lifecycle.md`](../02_data_model/06_entity_lifecycle.md) §"Distinct verdict" and §"Open references".

| Table | Key | Value | Purpose | Owner | Lifetime |
|---|---|---|---|---|---|
| `entity_distinct` | `(u32, [u8; 16], [u8; 16] entity, [u8; 16] other entity)` | `()` | Review's verdict that two entities are distinct; two rows per pair, one led by each entity | `entity/distinct.rs` | Written by an unmerge and by rejecting a `REFERENCE` proposal; cleared by a `Reviewer` merge of the pair; removed when either entity is collected; kept across soft FORGET |
| `open_reference_keys` | `(u32, [u8; 16], u8 key kind, NameTag, [u8; 16] open EntityId)` | `()` | Key → the open entities waiting under it (multi-valued), read when identity arrives | `open_reference.rs` (definition `tables/open_reference.rs`) | Written when an open entity waits; retired when it is resolved, confirmed or discarded |
| `open_reference_keys_by_entity` | `(u32, [u8; 16], [u8; 16] open EntityId, u8 key kind, NameTag)` | `()` | Reverse of `open_reference_keys`, row for row, so retiring an open entity reads only its keys | `open_reference.rs` | Written and retired with its mirror row |
| `open_reference_ambiguity` | `(u32, [u8; 16], [u8; 16] open EntityId, [u8; 16] candidate EntityId)` | `()` | One row per pending `REFERENCE` proposal of an open entity with a confirmed holder of its key; an entity with a row is an ambiguous reference | `open_reference.rs` | Removed when review decides the proposal or the proposals are dismissed; the last row removed settles the ambiguity |
| `entity_description_keys` | `(u32, [u8; 16], NameTag description tag, [u8; 16] EntityId)` | `()` | The descriptions entities are held under; binds only while one live confirmed entity holds it | `entity/descriptions.rs` (definition `tables/entity.rs`) | Keyed by the described entity: a merge carries it through the redirect, an unmerge returns it; removed on release |
| `entity_description_keys_by_entity` | `(u32, [u8; 16], [u8; 16] EntityId, NameTag description tag)` | `NameTag` (words tag) | Reverse of `entity_description_keys`; the value is the row's key in `entity_description_words` | `entity/descriptions.rs` | Written and released with its mirror row |
| `entity_description_anchors` | `(u32, [u8; 16], [u8; 16] anchor EntityId, [u8; 16] holder EntityId)` | `()` | Holders of descriptions scoped to an anchor entity ("my boss" → the speaker) | `entity/descriptions.rs` | A merge of the anchor re-anchors to the survivor, an unmerge returns it; a row whose holder keeps no such description is dropped when read |
| `entity_description_words` | `(u32, [u8; 16], NameTag words tag, [u8; 16] EntityId, NameTag description tag)` | `()` | Every held description again under its words scoped to no anchor; read only by recall, never by a binding | `entity/descriptions.rs` | Written, re-keyed and released with the description row it mirrors |
| `entity_key_words` | `(u32, [u8; 16], [u8; 16] EntityId, u8 KeyWordsUse, NameTag)` | `KeyWords` | Sealed words behind each keyed tag no mention re-derives: open-entity name keys, description keys, identity tags | `entity/key_words.rs` (definition `tables/entity.rs`) | A space-key rotation re-keys each row; a row whose subject was erased is removed with its tag |
| `entity_stated_aliases` | `(u32, [u8; 16], NameTag subject-name tag, [u8; 16] EntityId)` | `StatedAlias` | Spellings a memory gave an entity on the composer's word alone, with their standing (`Binding` or demoted) | `entity/stated_aliases.rs` (definition `tables/entity.rs`) | Keyed by the resolved entity, redirected by merge and returned by unmerge; removed when promoted to a confirmed alias; re-keyed on rotation |
| `memory_resolution_counts` | `(u32, [u8; 16], [u8; 16] MemoryId)` | `(u32 unkeyed references, u32 refused facts, bool counted)` | What each memory's current publication adds to the space's resolution counts | `space_settlement/memory_resolution.rs` | Written on publish; uncounted on soft FORGET and counted again on restore; removed on hard FORGET, expired restore or discarded source |

`__memory_succession_policy` (§1) is a singleton of the space's records database, outside this scope-keyed set.

## 16. Per-shard non-redb storage

Every shard maintains derived indexes outside `metadata.redb`: two tantivy **directories** (memory text, statement text), **five** HNSW corpora (memory, entity, statement, HyPE question, statement-question), and a separate redb file for the LLM response cache (`llm_responses` + `llm_response_ttl`). These are present from byte zero, not activated by a schema upload.

Only one of the five HNSW corpora has an on-disk form at all, and it is not a file in the shard root: the memory HNSW's snapshot is a triple inside a snapshot bundle directory ([09.03](../09_indexing/03_hnsw_lifecycle.md) §5.1). The other four are **resident only** — `brain_storage::layout` declares `entity.hnsw` and `statement.hnsw` as constants, but nothing writes either path, and there is no name at all for the two question pools.

Two pieces of durable state are **not** per shard, both at the data-directory root. `api_keys.redb` holds the minted credentials (`api_keys`, `api_keys_by_space`), and `llm_credentials.redb` holds every tenant's sealed LLM provider key keyed `(namespace, space, purpose)`: there is one credential per scope and purpose and every shard has to resolve the same one. Its sealing key is `llm_credential_kek` in the same directory unless `[llm.credentials] kek` supplies one. A backup that captures the store without the key file restores nothing usable, and one that captures both together carries the plaintext-equivalent — so they are worth separating deliberately rather than by accident.

```rust
pub const LLM_CREDENTIALS_TABLE:
    TableDefinition<'static, (&str, [u8; 16], u8), LlmCredentialRow> =
    TableDefinition::new("llm_credentials");

pub struct LlmCredentialRow {
    pub kind: ProviderKind,
    pub provider: String,
    pub base_url: String,
    pub model: String,                   // the model the key was registered for
    pub sealed: SealedSecret,            // sealed against namespace, provider and purpose
    pub fingerprint: String,             // display-safe tail; never reconstructable
    pub created_at_unix_nanos: u64,
}
```

Every field except `sealed` is safe to show an operator: the row answers "which key is installed" without the key being readable again. `LlmCredentialRow`'s `Debug` prints shape only, so a credential row cannot put tenant key material into a log line.

`space` is the scope the credential was registered **at** — the space base for one key covering the whole namespace, or a real space to give one team or app its own. Writes land exactly where they name, and reads walk narrowest-first: the caller's space, then the namespace base. So putting a key on the namespace never silently replaces a team's own, and a space that has one shadows the base for itself alone. This is the same asymmetry schema declarations use, and for the same reason — nearly every request names a space, so inferring the scope on a write would turn every ordinary namespace-wide registration into a per-space override.

The LLM cache is **not** migrated across a BYOK boundary. Its key includes a credential-scope component, and rows written before that component existed cannot say which credential paid for them — serving them under per-namespace credentials would be exactly the cross-tenant reuse the scope exists to prevent. A pre-BYOK cache file is refused rather than adopted.

### 16.1 Tantivy indexes

Two tantivy indexes per shard.

#### `memory_text.tantivy/`

Indexes memory text. Fields:
- `text` (TEXT, tokenized, stemmed, indexed for BM25)
- `space_id` (STRING, indexed for filter)
- `kind` (STRING, indexed for filter)
- `created_at` (DATE, indexed for range queries)
- `memory_id` (STORED only, not indexed)

Tokenizer: Brain's analyzer, registered as `default` for both lexical schemas. It applies Unicode NFKC normalisation and removes zero-width joiners; keeps URLs, ticket-style code IDs and dot/underscore-joined identifiers as whole tokens (dotted identifiers also emit their parts); cuts the residue at Unicode word boundaries, applies full Unicode case folding and stems each word in the configured `[retrieval] lexical_language` (`"none"` keeps the folded surface form); turns runs in unsegmented scripts into unstemmed character bigrams; case-folds protected terms and bigrams; and splits any term longer than tantivy's `MAX_TOKEN_LEN` into chunks at UTF-8 boundaries, so no term is dropped for length. There is no stop-word removal.

#### `statements.tantivy/`

Indexes statement text representations. Fields:
- `subject_name` (TEXT, indexed)
- `predicate_name` (STRING, indexed for exact match)
- `object_text` (TEXT, indexed)
- `kind` (STRING, indexed for filter)
- `confidence_bucket` (INT, indexed for range; bucketed in 0.1 increments)
- `extracted_at` (DATE, indexed)
- `statement_id` (STORED only)

When a statement is created, a worker computes its text representation and indexes it. On supersession/tombstone, the worker removes the index entry.

### 16.2 The four non-memory HNSW corpora

All four are 384-dim, **resident only**, and rebuilt at startup from durable redb rows. None writes a file. Their parameters are compiled in, not configurable — `[hnsw]` governs the memory HNSW alone and there is no `[ann]` section ([09.01](../09_indexing/01_hnsw_basics.md) §23.1).

#### Entity HNSW

Used by the entity resolver for its embedding rung. Typically 100–1000× smaller than the memory corpus.

`M=16, ef_construction=100, ef_search=64, ef_search_max=500`, capacity hint 256.

Maintained **on the write path, not by a worker.** There is no entity-embedding worker. The resolver writes the vector into `entity_vectors` at resolve time, so the index's startup is a redb read plus a graph build with zero embedder calls. Re-embedding the canonical name is the fallback for a row whose vector is absent.

#### Statement HNSW

Used by the semantic retriever to find statements similar to a query. Embedded representation: `subject + predicate + object` text.

`M=32, ef_construction=200, ef_search=128, ef_search_max=500`, capacity hint 1024.

Maintained **only** by the `StatementEmbed` worker, which drains the per-shard `statement_embed_queue` table. There is no synchronous write path into this index, no durable statement vector, and no rebuild target for it on `/v1/rebuild`: it is refilled by re-seeding the queue. Without the worker running it stays empty indefinitely.

#### HyPE question pool

Each shard builds its question index once at boot from stored question
vectors whose revision matches the committed Questions revision. A namespace
whose aid cache cannot be opened or read contributes no points and gets one
WARN naming the namespace. An absent vector table contributes no points.
A table read or decode failure during vector iteration refuses shard boot
and identifies the shard. The ready summary records `question_index_points`.
([Index load](../../crates/brain-server/src/shard/mod.rs#L5078),
[boot and summary](../../crates/brain-server/src/shard/mod.rs#L5439),
[namespace opener](../../crates/brain-planner/src/executor/context.rs#L1078).)

`M=16, ef_construction=100, ef_search=64, ef_search_max=500`, capacity hint 4096 — larger than entity's because a memory contributes several questions.

#### Statement-question pool

The per-statement question bridge. Rebuilt from `statement_question_vectors`. Same parameters as the HyPE pool.

Both pools reuse `EntityHnswParams` as their parameter type, and both are reachable on demand as `hype_hnsw` and `statement_question_hnsw` targets on `POST /v1/rebuild?index=<target>&shard=N`.

### 16.3 LLM extractor cache

Separate redb file per shard: `llm_cache.redb`. Kept apart from `metadata.redb` so the heavy cache doesn't bloat the hot metadata file.

| Table | Key | Value | Purpose |
|---|---|---|---|
| `llm_responses` | `([u8; 32] input_hash, u32 extractor_id, u64 model_id, u64 credential_scope)` | `LlmResponse` (rkyv) | Idempotency cache |
| `llm_response_ttl` | `(u64 expiry_unix_secs, [u8; 32] input_hash)` | `()` | TTL index for sweeper |

```rust
pub struct LlmResponse {
    pub response_blob: Vec<u8>,          // rkyv-encoded; opaque to this layer
    pub created_at_unix_nanos: u64,
    pub expires_at_unix_nanos: u64,
    pub token_count: u32,                // per-extractor cost budgeting
    pub model_id: u64,                   // mirrored from the key for fast scans
}
```

`model_id` is the blake3-low-64 of the model identifier string, so a variable-length model name is not embedded in every key.

`credential_scope` is what keeps the cache from spending one tenant's money on another's request. Under BYOK the caller's own provider key pays for the completion, so without a scope component the first tenant to extract a given input would have their paid response handed to every other tenant that hashed to it. The scope confines sharing to callers billing to the same credential. A single-key deployment maps every namespace to the house scope (`0`), where that distinction is vacuous and the cache behaves as a plain one.

It sits **last** on purpose: the sweeper resolves a TTL hint back to its rows by range-scanning the `input_hash` prefix, and appending the component keeps that scan correct where inserting it earlier would break it. Expiry is a property of the row rather than of who paid for it, so every scope's copy of an input expires together.

The key states the **contract** — the inputs a cached extraction is allowed to be a function of. What the cache actually discriminates on is stricter: `input_hash` is a hash of the owning space, the schema version and the fully materialized prompt body, so it also moves with the anchor date, the declared types and kinds, the candidate predicates, the prior entities and the bounded neighbor context. The difference runs the safe way — every input the contract names is inside that hash, so the cache can miss on a change the contract cannot see, but can never serve a response the contract would consider stale. [`../11_extractors/05_idempotency.md`](../11_extractors/05_idempotency.md) §1 states the same distinction from the extractor side.

The TTL index keys expiry in **seconds**, not nanoseconds — second granularity is all eviction needs and it keeps the key smaller. The sweeper walks `range(..=now)` and deletes the cache row along with the index entry.

**There is no size cap and no LRU.** The only thing that removes a cache row is its own TTL: the `LlmCacheSweeper` runs hourly, walks `range(..=now)` over the TTL index and deletes each expired row with its index entry. The TTL is 7 days by default, set per extraction at materialization time and overridable per extractor by a `cache_ttl` in the schema.

So the file grows with extraction volume until the TTL retires rows, and nothing bounds it in the meantime. No config key caps it. The remedy is to delete `llm_cache.redb`: every row is recomputable by re-asking the model, and the cache lives in its own file precisely so it can be discarded without touching `metadata.redb`.

The refusal at §16's BYOK note is enforced the same way: redb types a table by its key and value signatures, so `LlmCacheDb::open` fails with a signature mismatch on a cache file whose key lacks the credential-scope component, and the shard does not start. Deleting the file is the remedy there too.

## 17. Index rebuild

Tantivy and HNSW indexes are derived, so either can be reconstructed on disaster recovery or operator request. They do not reconstruct the same way. A tantivy index is rebuilt wholesale from the authoritative redb tables and takes no part in the WAL's durability story — there is no log position for it to resume from. The memory HNSW does have one: its snapshot records the LSN it was taken at, and recovery replays the WAL past that point rather than rebuilding from scratch.

Both are reached through one admin route, `POST /v1/rebuild?index=<target>&shard=N`, whose targets are exactly `memory_hnsw`, `entity_hnsw`, `hype_hnsw`, `statement_question_hnsw`, `all`, `tantivy_memory` and `tantivy_statement`. `shard` is required; an unknown target answers `400` listing the set. `POST /v1/rebuild-ann?shard=N` is the memory-HNSW alias. Both routes are **synchronous** — they answer `201` with an entry count and elapsed time once the work has finished — so there is no job to poll.

`all` covers the four HNSW targets only; the tantivy targets have their own quiesce → rebuild → swap dance and must be asked for explicitly. There is **no statement-HNSW target**: that corpus is refilled by re-seeding its embed queue (§16.2).

The tantivy statement rebuild:

```
POST /v1/rebuild?index=tantivy_statement&shard=0
  ├─ Open redb `statements` table
  ├─ For each non-tombstoned, non-superseded statement:
  │     compute text repr (joining entities + predicates for the name fields)
  │     add to the rebuild index
  ├─ Commit
```

The server continues to serve from the existing indexes throughout, and a rebuild that fails leaves the existing one serving. What is atomic on completion is the **publish**: the new reader bundle is built in full and then swapped in as one store, so a read sees either the complete old index or the complete new one. The on-disk directory swap underneath it is not atomic, and the reconciliation that covers a crash mid-swap is in [`06_tantivy_layout.md`](06_tantivy_layout.md) §5.

## 18. Entity storage detail

The entity tables introduced in §15 carry additional structure for the resolver pipeline and the merge / unmerge audit trail.

### 18.1 `entities`

```
key:   EntityId (16 bytes)
value: rkyv-serialized Entity (namespace_id, space_id, canonical_name, aliases, type, kind, attributes, mention_count, timestamps, merged_into, embedding_version)
```

The owner `(namespace_id, space_id)` scope is stored on the row value; the primary lookup is id-keyed and does not scope-check (the handler filters by the row's scope).

### 18.2 `entity_by_canonical_name`

```
key:   (namespace_id: u32, space_id: [u8; 16], entity_type_id: u32, normalized_name: String)
value: EntityId
```

Secondary index for tier-1 exact resolution. The leading `(namespace_id, space_id)` makes each tenant's exact-name space private — the same canonical name under two scopes maps to two distinct entity ids.

### 18.3 `entity_aliases`

```
key:   (namespace_id: u32, space_id: [u8; 16], entity_type_id: u32, normalized_alias: String, entity_id: EntityId)
value: () (membership only)
```

Aliases index for tier-1 resolution. Composite key allows the same alias to map to entities of different types; the leading scope keeps it private per tenant.

### 18.4 `entity_trigrams`

```
key:   (namespace_id: u32, space_id: [u8; 16], entity_type_id: u32, trigram: [u8; 3], entity_id: EntityId)
value: ()
```

Trigram index for tier-2 fuzzy resolution. Each entity's canonical_name contributes its trigrams. Similarity scored at query time via index intersection + Jaccard.

### 18.5 `entity_mentions`

```
key:   (namespace_id: u32, space_id: [u8; 16], entity_id: EntityId, memory_id: MemoryId)
value: MentionMetadata (offset in memory text, confidence, extractor_id)
```

Reverse: which memories mention each entity. Used for graph queries and provenance.

### 18.6 `entity_resolution_audit`

```
key:   AuditId (16 bytes)
value: rkyv-serialized ResolutionAudit
```

### 18.6a `statement_contradiction_audit`

```
key:   (subject: [u8; 16], predicate_id: u32)
value: rkyv-serialized ContradictionAudit
```

One open row per `(subject, predicate)` — a re-detection unions the new
ids into the existing open row (stable `audit_id`) rather than fanning
out duplicates. The row is self-contained:

```rust
pub struct ContradictionAudit {
    pub audit_id_bytes: [u8; 16],            // stable UUIDv7
    pub subject_bytes: [u8; 16],
    pub predicate_id: u32,
    pub contradicting_statement_ids: Vec<[u8; 16]>,
    pub detected_at_unix_nanos: u64,
    pub resolved_at_unix_nanos: Option<u64>,
    pub outcome: u8,                         // 0 = Pending, 1 = Resolved
}
```

Liveness is re-checked against `statements` at list time (not via the
single-value `statements_by_subject` index, which cannot enumerate
coexisting current Facts): ids that are no longer current/untombstoned
are pruned, and a row that drops to ≤1 distinct object is lazily flipped
to `Resolved`. Surfaced to operators via `ADMIN_LIST_PENDING_CONTRADICTIONS`
(`0x0178`). Written from `statement_create` when a new Fact disagrees with
an active Fact on the same `(subject, predicate)` — the insert still
proceeds (coexisting Facts are allowed).

### 18.7 `merge_log`

```
key:   (namespace_id: u32, space_id: [u8; 16], timestamp_unix_nanos: u64, merge_id: [u8; 16])
value: MergeRecord
```

`MergeRecord` carries the exact diff a merge applied, which unmerge replays in reverse: every statement chain key the merge moved with its pre-merge version, the relation endpoint reroutes and slot settlements, the contest and currency changes in the survivor's cells, and the class tags moved onto the survivor. Its layout and bounds are in [`05_failure_and_audit.md`](05_failure_and_audit.md) §5.

`active_merge_by_entity` maps `(namespace_id, space_id, merged_entity)` to the `(timestamp_unix_nanos, merge_id)` of that entity's live merge audit, so an unmerge finds the record to reverse without scanning the log. A merge inserts the entry in the same write transaction as its `merge_log` row; an unmerge or a space erase removes it.

The sibling overflow table is keyed per scope. No merge writes it, because a merge carries its reroute lists inline; a space erase removes its scope's rows:

```
ENTITY_MERGE_AUDIT_OVERFLOW
key:   (namespace_id: u32, space_id: [u8; 16], merge_id: [u8; 16], chunk_index: u32)
value: MergeAuditOverflow { rerouted_statement_ids: Vec<[u8; 16]>, rerouted_relation_ids: Vec<[u8; 16]> }
```

### 18.8 Entity embedding HNSW

A per-shard HNSW index, separate from the main memory HNSW:

- **Resident only.** No file is written. `brain_storage::layout` declares an `entity.hnsw` constant, but the index module is in-memory only and the path is never created. The durable form is the `entity_vectors` table.
- Vector dim: 384, the same as memory.
- Parameters: `M=16, ef_construction=100` (lower than memory; entity count is smaller), `ef_search=64, ef_search_max=500`, capacity hint 256. Compiled in, not configurable.
- Rebuilt at startup from `entity_vectors`, falling back to re-embedding `canonical_name` only for a row whose vector is absent. Also on demand via `POST /v1/rebuild?index=entity_hnsw&shard=N`, which reinserts in place so the result is immediately visible on the resolve path.
- Tombstoned entities (`flags::TOMBSTONED`) are skipped by a rebuild, so they leave the index at the next one. As in every Brain HNSW, there is no per-node removal.

### 18.9 Entity storage costs

For a deployment with N entities, each averaging:
- canonical_name: 30 chars
- aliases: 5 × 30 chars = 150 chars
- 5 attributes averaging 50 bytes each = 250 bytes
- embedding: 1536 bytes

Per entity: ~2 KB in the main table. Plus index entries: ~200 bytes per entity across all indexes. Plus HNSW: ~3 KB per entity (vector + HNSW links).

Total: ~5 KB per entity. 100K entities = 500 MB. 1M entities = 5 GB.

This is small relative to memory storage (memories are typically 2 KB of text + 1.6 KB slot = ~4 KB each, with M memories typically >> N entities).

### 18.10 Entity read paths

| Query | Path |
|---|---|
| Get entity by ID | redb `entities` lookup (O(log N) seek) |
| Exact name resolution | `entity_by_canonical_name` or `entity_aliases` lookup |
| Fuzzy resolution | `entity_trigrams` intersection of candidate trigrams, scored |
| Embedding resolution | Entity HNSW search |
| All memories mentioning entity | `entity_mentions` prefix scan |
| All statements with subject = entity | `statements_by_subject` index |
| All relations involving entity | `edges` + `edges_reverse` prefix scans at `(entity, *, *)`, scope-filtered on each relation's sidecar (§20.2) |

### 18.11 Entity write paths

Entity creation (new):
1. Generate EntityId (UUIDv7).
2. Write to `entities`.
3. Write to `entity_by_canonical_name`.
4. Write trigrams to `entity_trigrams`.
5. Write the embedding to `entity_vectors` and insert it into the entity HNSW. This is **on the write path, not asynchronous** — there is no entity-embedding worker, and persisting the vector here is what makes the index's startup a redb read with zero embedder calls.
6. Commit redb transaction.

All steps except 5 are in a single redb transaction (single-writer-per-shard discipline). Step 5 is async; embedding-based resolution may miss this entity for a few seconds.

Entity update (rename, attribute change):
1. Read current entity.
2. Compute delta (which indexes need update).
3. Update `entities`.
4. Update `entity_by_canonical_name` (remove old, add new) if canonical_name changed.
5. Update `entity_trigrams` (remove old set, add new) if canonical_name changed.
6. Queue async re-embedding.

## 19. Statement storage detail

The statement tables introduced in §15 carry the following structure.

### 19.1 `statements` (primary)

```
key:   StatementId.to_bytes() ([u8; 16])
value: StatementMetadata
```

Primary lookup. `StatementMetadata` is the rkyv-archived row carrying every statement field, including the owner `(namespace_id, space_id)` scope. The primary lookup is id-keyed and does not scope-check; the handler filters by the row's scope.

#### The four-timestamp model

`StatementMetadata` carries a **four-timestamp** record (the Zep model):

| Field | Meaning |
|---|---|
| `valid_from_unix_nanos` | Object time start — when the claim *became true in the world*. |
| `valid_to_unix_nanos` | Object time end — when the claim stopped being true. |
| `extracted_at_unix_nanos` | Record time start — when Brain learned the claim. |
| `record_invalidated_at_unix_nanos: Option<u64>` | Record time end — when Brain *unlearned* the claim (typically set on supersede; `None` while the row is the current belief). |

Object time (`valid_from`/`valid_to`) is "what was true in the world"; record time (`extracted_at`/`record_invalidated_at`) is "what Brain believed". Splitting them lets time-travel queries answer "what did Brain believe on date X" without resurrecting tombstones — the row stays in the table with `record_invalidated_at` set, and the planner's `as_of(record_time)` filter selects rows whose record window contains the target time.

`record_invalidated_at` is server-internal — it lands as a field on `StatementMetadata` and as a filter on the planner's filter chain, but no wire op exposes it yet.

### 19.2 `statements_by_subject`

```
key:   (namespace_id: u32, space_id: [u8; 16], subject_entity_bytes: [u8; 16], kind: u8, predicate_id: u32, is_current: u8, statement_id_bytes: [u8; 16])
value: StatementId.to_bytes()
```

Compound key lets "what's Priya's current role?" be a point lookup at `(ns, agent, priya_id, Fact, role_predicate_id, 1, *)`. The trailing `statement_id` keeps the index multi-value (two Set-valued statements sharing `(subject, kind, predicate, is_current)` each get a distinct row instead of colliding); the leading `(namespace_id, space_id)` keeps the scan within one tenant.

`is_current = 1` iff `superseded_by.is_none() && !tombstoned && valid_at(now)`. The bit is **derived** — supersession / tombstone / validity-time-out flips it; the underlying StatementMetadata also has the source-of-truth fields.

### 19.3 `statements_by_predicate`

```
key:   (namespace_id: u32, space_id: [u8; 16], predicate_id: u32, kind: u8, confidence_bucket: u8, statement_id_bytes: [u8; 16])
value: StatementId.to_bytes()
```

`confidence_bucket = floor(confidence * 10).clamp(0, 10)`. The trailing `statement_id` keeps the index multi-value; the leading `(namespace_id, space_id)` keeps the scan within one tenant. Coarse quantisation so the index is dense (11 buckets) but still useful for "all high-confidence Facts with predicate `manages`".

### 19.4 `statements_by_object_entity`

```
key:   (namespace_id: u32, space_id: [u8; 16], object_entity_bytes: [u8; 16], predicate_id: u32, kind: u8, statement_id_bytes: [u8; 16])
value: StatementId.to_bytes()
```

Reverse index for "what statements have X as their object?" (one range over the object prefix) and "who stands in relation P to X?" (one range over `(X, P)`), so a backward step along one relation reads only that relation's rows. Trailing `statement_id` keeps it multi-value; leading scope keeps it per-tenant. Populated only when `object` is the `Entity(...)` variant — `Value` / `Memory` / `Statement` objects skip this index.

### 19.5 `statements_by_event_time`

```
key:   (namespace_id: u32, space_id: [u8; 16], event_at_unix_nanos: u64, subject_entity_bytes: [u8; 16], statement_id_bytes: [u8; 16])
value: StatementId.to_bytes()
```

Time-range queries for Events, scoped per tenant by the leading `(namespace_id, space_id)`. `event_at` only — populated only for `kind == Event`. The compound second-component (subject) disambiguates same-time events about the same subject.

### 19.6 `statements_by_evidence`

```
key:   (namespace_id: u32, space_id: [u8; 16], memory_id_bytes: [u8; 16], statement_id_bytes: [u8; 16])
value: ()
```

Reverse index: "which statements reference memory M as evidence?", scoped per tenant. Used by FORGET cascade: when memory M is forgotten / retracted, Brain finds all dependent statements and decides per-kind whether to tombstone, supersede, or just record provenance loss.

Population: one row per `(MemoryId, StatementId)` pair in `evidence.inline` (or every `MemoryId` reachable from `evidence.Overflow`).

### 19.7 `statement_chain`

```
key:   (namespace_id: u32, space_id: [u8; 16], chain_root_bytes: [u8; 16], version: u32)
value: StatementId.to_bytes()
```

Supersession chain. Prefix-scan `(ns, agent, chain_root, *)` returns the full chain in version order.

### 19.8 `evidence_overflow`

```
key:   EvidenceOverflowId.to_bytes() ([u8; 16])
value: EvidenceOverflow { memory_ids: Vec<[u8; 16]>, extractor_ids: Vec<u32> }
```

For statements with > 8 evidence memories (the inline cap).

### 19.9 Per-create index writes

`statement_create` writes to multiple tables in one redb txn:

```text
For each new Statement S:
  1. STATEMENTS_TABLE.insert(S.id, StatementMetadata::from(S))
  2. STATEMENTS_BY_SUBJECT_TABLE.insert(
         (S.subject_bytes, S.kind, S.predicate_id, is_current_bit), S.id_bytes)
  3. STATEMENTS_BY_PREDICATE_TABLE.insert(
         (S.predicate_id, S.kind, confidence_bucket(S.confidence)), S.id_bytes)
  4. if let Object::Entity(eid) = S.object:
         STATEMENTS_BY_OBJECT_ENTITY_TABLE.insert((eid_bytes, S.kind), S.id_bytes)
  5. if S.kind == Event:
         STATEMENTS_BY_EVENT_TIME_TABLE.insert(
             (S.event_at_unix_nanos, S.subject_bytes), S.id_bytes)
  6. For each mem_id in evidence.inline:
         STATEMENTS_BY_EVIDENCE_TABLE.insert((mem_id_bytes, S.id_bytes), ())
     For overflow_id in evidence.Overflow:
         load EvidenceOverflow; iterate memory_ids; same insertion
  7. STATEMENT_CHAIN_TABLE.insert((S.chain_root_bytes, S.version), S.id_bytes)
```

Total: 7 index writes (plus per-evidence inserts) on a typical create.

### 19.10 Per-supersede index updates

In addition to `statement_create` of the new statement, `statement_supersede` also updates the **old** statement:

```text
old.superseded_by = Some(new.id)
old.valid_to_unix_nanos = new.extracted_at_unix_nanos

Rewrite old in STATEMENTS_TABLE.

Remove old's STATEMENTS_BY_SUBJECT_TABLE entry with is_current=1;
re-insert with is_current=0.
```

Other indexes (`by_predicate`, `by_object_entity`, `by_event_time`, `by_evidence`) don't care about `is_current` and stay unchanged.

### 19.11 Per-tombstone index updates

```text
Set fields:
  tombstoned = true
  tombstoned_at_unix_nanos = now
  tombstone_reason = reason byte

Rewrite in STATEMENTS_TABLE.

Re-insert into STATEMENTS_BY_SUBJECT_TABLE with is_current=0 (flipping
the bit; the lookup for "current state of X" no longer finds this row).
```

Reverse-evidence index entries (§19.6 `statements_by_evidence`) are **preserved** so audit / cascade can still find the tombstoned statement.

### 19.12 Per-retract reclamation

`statement_retract` is the hard-delete variant. It:

1. Tombstones as in §19.11.
2. Schedules zero-out after `RETRACT_GRACE_NANOS` (default 30 days) — handled by the periodic GC worker.
3. At reclamation: remove the row from **all** tables. The retract event is already durably recorded at retract time — the WAL `StatementTombstone` record carries the statement id, the `Retract` reason, and the timestamp, and a `StatementTombstoned` graph event is emitted — so reclamation writes no additional audit row. (`entity_resolution_audit` is the entity-resolution audit log; it carries no discriminator for a statement-lifecycle event, and reclamation is idempotent physical cleanup of an already-audited decision.)

`STATEMENTS_BY_EVIDENCE_TABLE` is also stripped — the dependency is gone since the row no longer exists.

### 19.13 Statement storage costs

For a deployment with M statements averaging:

- Fixed fields (`StatementMetadata`): ~256 bytes.
- `object` (tagged union): 16-64 bytes typical.
- Inline evidence: 0-128 bytes (8 × 16-byte MemoryIds, max).
- Indexes: ~200 bytes per statement across all 6 secondary indexes.

Total: ~500-700 bytes per statement primary row + indexes. 10M statements ≈ 5-7 GB. Plus statement HNSW: ~3 KB per statement (1536-byte vector + HNSW links).

### 19.14 Statement read paths

| Query | Path |
|---|---|
| Get statement by id | `STATEMENTS_TABLE` point lookup (O(log M)). |
| Current state for `(subject, predicate)` | `STATEMENTS_BY_SUBJECT_TABLE` point lookup at `(subject, kind, predicate_id, 1)`. |
| History of a chain | `STATEMENT_CHAIN_TABLE` prefix scan at `(chain_root, *)`. |
| All Facts with predicate X | `STATEMENTS_BY_PREDICATE_TABLE` prefix scan at `(predicate_id, Fact, *)`. |
| What references entity X as object? | `STATEMENTS_BY_OBJECT_ENTITY_TABLE` prefix scan at `(X_bytes, *)`. |
| Events in time range | `STATEMENTS_BY_EVENT_TIME_TABLE` range scan. |
| Statements depending on memory M | `STATEMENTS_BY_EVIDENCE_TABLE` prefix scan at `(M_bytes, *)`. |

### 19.15 Statement write paths summary

| Operation | Tables written |
|---|---|
| `statement_create` | `STATEMENTS` + 6 indexes + chain (7 inserts) + 1 per evidence memory |
| `statement_supersede` | All `statement_create` writes for new + 2 rewrites (old `STATEMENTS` + flip `is_current` in `STATEMENTS_BY_SUBJECT`) |
| `statement_tombstone` | `STATEMENTS` rewrite + flip `is_current` in `STATEMENTS_BY_SUBJECT` (2 writes) |
| `statement_retract` | tombstone-equivalent at write time; reclaim later |

All operations execute inside one redb `WriteTransaction`. Commit makes them atomic — half-completed indexes never observed.

### 19.16 Statement sharding

Statements live on the **subject's** shard. `statement_create` routes to that shard via the routing table.

Cross-shard concerns:
- `statements_by_object_entity` is on the **object** entity's shard. A statement with `subject` on shard A and `object` on shard B writes its `by_object_entity` index entry to shard B's redb, via the existing cross-shard write path (`WriterHandle::route_index_write`).
- Cross-shard joins (e.g. "all statements where subject = X and object = Y") aren't first-class; the query router fans out.

## 20. Relation storage detail

A typed relation is **two** redb tables plus the shared edge pair. There are no
`relations`, `relations_by_from` or `relations_by_to` tables — the directional
index for a relation is the unified `edges` / `edges_reverse` pair of §3, the
same structure cognitive and mention edges use.

| Table | Key | Value |
|---|---|---|
| `relation_metadata` | `RelationId.to_bytes()` (`[u8; 16]`) | `RelationMetadata` |
| `relation_by_evidence` | `(namespace_id: u32, space_id: [u8; 16], memory_id: [u8; 16], relation_id: [u8; 16])` | `()` |

`relation_type_embeddings` (`RelationTypeId.raw()` → 1536 bytes of little-endian
`f32`) is a registry table, catalogued in §15.

### 20.1 `relation_metadata`

The sidecar carries every per-relation field that has no substrate analog:
the owner `(namespace_id, space_id)` scope and the source `session_id`; the
endpoints as `(from_tag, from_bytes)` and `(to_tag, to_bytes)` — a tag plus
sixteen bytes, because an endpoint is a `NodeRef`, not necessarily an entity;
`relation_type_id`; the supersession chain (`chain_root_bytes`, `version`,
`supersedes_bytes`, `superseded_by_bytes`); `confidence`, `extractor_id` and
`extracted_at_unix_nanos`; the validity window (`valid_from_unix_nanos`,
`valid_to_unix_nanos`); `polarity`, `modality`, `evidence_inline`; the optional open
label (text, definition, projected role, canonical predicate id); `tombstoned` with
`tombstoned_at_unix_nanos`; the derived `is_current` and `is_symmetric` bytes;
a `properties_blob`; and a `flags` word for relation status.

An extracted relationship takes its predicate, endpoint types and direction
from the assertion's active schema and ordered roles. Only a resolved
canonical binding with the required endpoints produces a relation projection.
The sidecar and its forward, reverse and evidence rows carry that relation's
identity. Generation-scoped projection links identify the supporting source
assertion. Relation reads and relation-bearing graph views preserve polarity
and modality. Default traversal and recall graph votes require affirmed
actual or habitual relations.

Carrying `from`, `to` and `relation_type_id` on the sidecar is what lets
`relation_get(id)` reconstruct a whole `Relation` without a back-scan over the
edge table.

The lookup is id-keyed and does **not** scope-check. Tenant isolation on this
path comes from filtering the sidecar's own `(namespace_id, space_id)` after
the read.

### 20.2 The directional index is the edge table

A relation's `(from, to, type)` pair lives in `edges` / `edges_reverse`, keyed
`(from, kind, to, disambiguator)` and `(to, kind, from, disambiguator)` with
`kind = EdgeKindRef::Typed(relation_type_id)` and the `RelationId` as the
disambiguator (§3). So:

- "Outgoing relations of entity X" is a prefix scan `edges[(X, *, *)]`, or
  `edges[(X, Typed(rt), *)]` for one type.
- "Incoming relations of entity X" is the same scan on `edges_reverse`.
- The disambiguator is what keeps two relations of the same type between the
  same pair from colliding on one key.

**The edge tables are not scope-prefixed.** They are shared by every tenant on
the shard, so a directional read filters each candidate by its sidecar's owner
scope after the scan. `relation_by_evidence` *is* scope-prefixed, like the other
secondary indexes.

There is also no `is_current` component in the edge key, so a directional scan
cannot terminate on currency: currency is a field on the sidecar and is filtered
after the scan with the scope.

### 20.3 `relation_by_evidence`

The FORGET-cascade reverse index: one row per `(MemoryId, RelationId)` pair in
`RelationMetadata.evidence_inline`, under the tenant's scope prefix. When a
memory is forgotten this index finds every relation that cited it; the cascade
then strips the evidence entry, recomputes confidence, and tombstones with
reason `SourceMemoryForgotten` when the memory was the sole evidence — writing a
`ForgetUndoRecord` first so a soft FORGET stays reversible within grace
([`00_purpose.md`](00_purpose.md) §Reversibility).

Evidence rows are **preserved** across a relation's tombstone, so the cascade
can still reach a tombstoned relation whose evidence is being deleted.

### 20.4 No per-type index

There is no `relations_by_type` table, and none is planned here. "All current
relations of type T" is a scan of the edge table filtered by
`EdgeKindRef::Typed(T)`, which already narrows on the kind component of the key
without a third index to keep consistent.

### 20.5 Storage costs

Per relation:

- `RelationMetadata`: ~200 bytes of fixed fields.
- `properties_blob`: 0 bytes unless the schema declares properties.
- `evidence_inline`: 0–128 bytes (up to 8 × 16-byte `MemoryId`; beyond that an
  overflow row).
- Edge rows: the §3 figure, 51–55 bytes of key per physical row, and a typed
  relation writes forward + reverse.
- `relation_by_evidence`: 52 bytes of key per evidence memory.

### 20.6 Read paths

| Query | Path |
|---|---|
| Get relation by id | `relation_metadata` point lookup, then scope-filter the sidecar |
| Outgoing for entity | `edges` prefix scan at `(entity, *, *)`, scope-filter each sidecar |
| Incoming for entity | `edges_reverse` prefix scan at `(entity, *, *)`, same filter |
| Filtered by type | the same scans at `(entity, Typed(rt), *)` |
| Current only | filtered on the sidecar's `is_current` after the scan |
| Relations citing memory M | `relation_by_evidence` prefix scan at `(ns, space, M, *)` |

### 20.7 Write paths

Every relation write runs inside one redb `WriteTransaction`, so a half-written
index is never observed.

| Operation | Tables written |
|---|---|
| create | `relation_metadata` + the `edges` / `edges_reverse` rows + one `relation_by_evidence` row per evidence memory |
| supersede | the create writes for the new relation, plus a rewrite of the old sidecar (`superseded_by_bytes`, `valid_to_unix_nanos`, `is_current`) |
| tombstone | a sidecar rewrite setting `tombstoned`, `tombstoned_at_unix_nanos` and `is_current` |

Because currency lives on the sidecar rather than in the edge key, supersede and
tombstone are **sidecar rewrites** — they do not delete and re-insert index
rows.

For assertion-owned relations, the owner withdraws or replaces the source's
projection contributions with the canonical set (§21). Separately authored
relation writes follow their own mutation path.

### 20.8 Sharding

Relations are sharded by the source endpoint's entity. A relation whose two
endpoints land on different shards is not supported: the deployment ships
same-shard only, and the cross-shard reverse-index write follows the entity-side
path.

---

*Continue to [`03_substrate_tables.md`](03_substrate_tables.md) for memory metadata, edge, session, idempotency, and text storage details.*

## 21. Exact-space assertion, receipt and projection rows

The records database for one exact-space placement generation materializes
`__space_assertion_sets`. Its key is the source `MemoryId` (16 bytes, big
endian). The value carries the publication LSN and a sealed
`AssertionSetRows` fragment shared with the WAL and checkpoint. The fragment
header fixes the `DerivationKey` (memory ID and checked derivation generation),
source revision and schema generation ID. An assertion's ordinal belongs
to that derivation generation. Each decoded row carries the stored schema
generation ID and is checked for set membership.

Canonical rows hold fact type, evidence spans, reporter, a canonical predicate
ID or cited unresolved predicate, typed slots, polarity, modality, event time
and optional validity. The seal binds the stored set to its exact-space
identity, source and publication. The owner checks subject access and validates
citations against the live utterance on read. The receipt shares the same
header and contains bounded detect findings, compose outcomes and admit
dispositions, including typed drops and slot downgrades. A successfully
settled zero-row set retains its header and receipt. Traced inspection reads
the set and receipt together and reports totals and truncation.

The owner transaction replaces the active set and its statement, event,
occurrence, qualified relation, posting and document contributions together.
Forward links identify projections by source assertion; reverse links identify
the source contributions to withdraw on replacement, FORGET or supersession.
The metadata transaction records settlement with publication. A soft FORGET
can retain a sealed set and publication LSN in `__space_assertion_forget_undo`
under the namespace, space and memory key until grace expiry. A permitted
restore applies the retained rows under the same scope and lifecycle checks.
The records layout is initialized on fresh volumes.

### Occurrence projections

Two tables hold the entity occurrences of the active assertion sets.
`assertion_occurrences_by_origin` maps namespace, space, source memory,
derivation generation, assertion ordinal and witness position to the
witnessed entity ID. It drives withdrawal on replacement, FORGET and
supersession. `assertion_occurrences_by_entity` maps namespace, space,
entity, origin and position to the witness's structural slot tag, absent for
an attribution witness, and its citation: a source span, the creator or the
primary audience. Republishing a set must reproduce identical rows; any
difference is corruption. A lookup scans one entity's prefix in the exact
space, skips witnesses whose source memory is not live and returns at most
64 witnesses.

### Event posting time

The posting codec carries a fixed 56-byte `EventPostingTime` alongside the
existing posting identity. The existing posting key supplies the memory ID.
The time payload has no alignment padding.

| Byte offset | Bytes | Field |
|---|---|---|
| 0 | 8 | Derivation generation, u64 LE |
| 8 | 4 | Assertion ordinal, u32 LE |
| 12 | 24 | Start and end bounds, 12 bytes each |
| 36 | 8 | Quote span, two u32 LE byte offsets |
| 44 | 8 | Anchor ordinals, two u32 LE |
| 52 | 1 | Precision |
| 53 | 1 | Flags for resolved, civil basis, approximate, start present and end present |
| 54 | 1 | Anchor kind |
| 55 | 1 | Reserved, zero |

A civil bound packs an i32 year and a 64-bit remainder containing month,
day, hour, minute, second and nanoseconds in 4/5/5/6/6/30 bits with zero high
bits. An instant bound packs signed i64 seconds and a u32 nanosecond remainder.
The codec validates ranges, interval, precision, anchor consistency and
reserved bits. Open bounds have no value and an untimed posting retains its
assertion identity with an empty time portion. An unrepresentable absolute
time gets a typed `Unsupported` result before publication. Inspect preserves
the canonical unknown or observed-at time. An ordering-only bound cannot
satisfy an event filter that requires a known interval.

The winning event posting supplies its assertion identity and compact time
through fusion to the hit or exchange member. The mapper uses the already
authorized utterance for a permitted quote and needs no per-hit assertion
table lookup or allocation for the packed time. Ordinary memory chronology
uses structured said-at.
